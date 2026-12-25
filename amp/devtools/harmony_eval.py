"""화음 구간 분석 합성 평가 (v0.7.4, 명세 20장). 앱 실행에는 쓰지 않는다.

자료는 모두 합성 모음(amp/devtools/synth.py)이다. 실제 노래의 정확도를 뜻하지 않는다.
- 'dev' 묶음은 문턱값·규칙을 고칠 때 본다. 독립 평가로 적지 않는다
- 'final' 묶음은 씨앗·선율·모음·음량이 다르다. 알고리즘을 다 고친 뒤 한 번만 돌리고, 그 결과로 다시 고치지 않는다
  (다시 고치게 되면 그때의 final은 dev로 돌리고 새 씨앗을 만든다)

지표 (성부 짝은 사례마다 한 번, 전체 구간에서 일대일로 정한다. 프레임마다 유리한 성부로 다시 짝짓지 않는다)
- 프레임 다중 피치 P/R/F1: 성부 이름과 상관없이 50센트 안
- 성부별 피치 정확도: 정답 유성 프레임 중 짝 성부가 50센트 안인 비율. 짝이 없는 정답 성부는 0
- 음표 시작 F1: 짝 성부 안에서 같은 반음, 시작 50ms 안 · 끝 포함: 끝도 max(50ms, 길이의 20%) 안
- 성부 뒤바뀜: 정답 성부를 따라가던 추정 성부가 다른 추정 성부로 바뀐 횟수 (지금 성부가 아직 맞으면 바뀐 것이 아님)
- 단절: 정답이 이어지는데 짝 성부가 60ms 넘게 빈 횟수
- 옥타브 오류율: 짝 성부의 유성 프레임 중 정답과 한 옥타브(±50센트) 어긋난 비율
- 유니즌: 두 정답이 50센트 안인 프레임에서 두 짝 성부가 모두 맞은 비율, 그 가운데 '불확실' 표시가 붙은 비율
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from amp.devtools.synth import SR, VOWELS, breath_noise, envelope, formant_voice, melody_f0

TOL = 50.0
FR = 100
SCALE = (0, 2, 4, 5, 7, 9, 11)  # 장음계 (선율을 만들 때만 쓴다)
ONSET_TOL_S = 0.05


@dataclass
class Case:
    name: str
    split: str
    y: np.ndarray  # 44.1kHz 모노
    refs: list  # 성부마다 (T,) f0, NaN = 무성
    notes: list  # 성부마다 [(시작, 끝, MIDI)]
    tags: tuple = ()
    max_voices: int = 4
    info: dict = field(default_factory=dict)


def _deg(root: int, d: int) -> int:
    return root + 12 * (d // 7) + SCALE[d % 7]


def _rhythm(rng, start: float, end: float, lo: float = 0.3, hi: float = 0.8) -> list[tuple[float, float]]:
    out, t = [], start
    while t < end - lo:
        d = float(rng.uniform(lo, hi))
        b = min(end, t + d)
        if end - b < lo:
            b = end
        out.append((round(t, 2), round(b, 2)))
        t = b
    return out


def _line(rng, spans, root: int, lo_deg: int, hi_deg: int) -> list[int]:
    d = int(rng.integers(lo_deg + 1, hi_deg))
    out = []
    for _ in spans:
        out.append(d)
        step = int(rng.choice([-2, -1, 1, 2]))
        d = d + step if lo_deg <= d + step <= hi_deg else d - step
    return out


def _render(mel, dur, seed, vowel, vib=0.0, vib_hz=5.5, glide=0.05, gap=0.0, bends=()):
    """(소리, 프레임 f0, 정답 음표). gap: 음표 사이에 두는 무성 틈(초)."""
    m = [(a, b - gap if gap and i < len(mel) - 1 else b, p) for i, (a, b, p) in enumerate(mel)]
    f0 = melody_f0(m, dur, SR, vibrato_cents=vib, vibrato_hz=vib_hz, glide_s=0.0 if gap else glide, bends=bends)
    x = formant_voice(f0, SR, seed=seed, vowel=VOWELS[vowel % len(VOWELS)])
    env = envelope(m, dur, SR, 0.02, 0.03) if gap else envelope([(m[0][0], m[-1][1], 0)], dur, SR)
    x = x / (np.sqrt(np.mean(x[f0 > 0] ** 2)) + 1e-12) * 0.1 * env
    n = 1 + int(dur * FR)
    idx = np.clip((np.arange(n) * SR / FR).astype(int), 0, len(f0) - 1)
    f = np.where((f0[idx] > 0) & (env[idx] > 0.05), f0[idx], np.nan)
    return x, f, [(a, b, p) for a, b, p in m]


def _reverb(y, rng, rt60: float, wet_db: float):
    n = int(rt60 * SR)
    ir = rng.standard_normal(n) * 10 ** (-3 * np.arange(n) / n)
    ir[: int(0.01 * SR)] = 0
    wet = np.convolve(y, ir)[: len(y)] if len(y) < 1000 else _fftconv(y, ir)[: len(y)]
    wet *= np.sqrt(np.mean(y ** 2)) / (np.sqrt(np.mean(wet ** 2)) + 1e-12) * 10 ** (wet_db / 20)
    return y + wet


def _fftconv(a, b):
    n = len(a) + len(b) - 1
    N = 1 << int(np.ceil(np.log2(n)))
    return np.fft.irfft(np.fft.rfft(a, N) * np.fft.rfft(b, N), N)[:n]


def _residue(dur, rng, level_db: float):
    """분리하고 남은 반주 비슷한 소리: 감쇠 화음 + 짧은 잡음 (보컬 RMS 기준 level_db)."""
    t = np.arange(int(dur * SR)) / SR
    out = np.zeros_like(t)
    root = float(rng.uniform(110, 170))
    for s in np.arange(0.1, dur, float(rng.uniform(0.5, 0.8))):
        m = t >= s
        for r in (1.0, 1.26, 1.5, 2.0):
            out[m] += np.sin(2 * np.pi * root * r * (t[m] - s)) * np.exp(-(t[m] - s) * 3.0)
        i = int(s * SR)
        k = min(2000, len(t) - i)
        out[i:i + k] += rng.standard_normal(k) * np.exp(-np.arange(k) / 300)
    return out / (np.sqrt(np.mean(out ** 2)) + 1e-12) * 0.1 * 10 ** (level_db / 20)


KINDS = ("두 성부", "세 성부", "네 성부", "성부 교차", "합류·분기", "유니즌", "옥타브", "성부 추가·이탈", "비브라토",
         "포르타멘토", "재발음", "무성 자음", "잔향", "반주 잔여", "음량 차이", "한 성부")
VARIANTS = {"dev": 2, "final": 3}
SEED = {"dev": 7400, "final": 947_100}


def make_case(kind: str, split: str, variant: int) -> Case:
    rng = np.random.default_rng(SEED[split] + 101 * KINDS.index(kind) + variant)
    dur = 5.0
    s0, s1 = 0.3, 4.7
    root = int(rng.integers(55, 61))  # 음계 으뜸음 G3~C4
    v0 = int(rng.integers(0, 4))
    vib_hz = float(rng.uniform(4.8, 6.4))
    light = float(rng.uniform(10, 25))
    spans = _rhythm(rng, s0, s1)
    top = _line(rng, spans, root, 6, 11)
    seeds = [int(x) for x in rng.integers(0, 1 << 30, 6)]
    third = [d - 2 for d in top]
    sixth = [d - 5 for d in top]

    def mel(degs, sp=spans):
        return [(a, b, _deg(root, d)) for (a, b), d in zip(sp, degs)]

    parts = []  # (선율, 이득 dB, _render 인자)
    post = None
    tags = ()
    if kind == "두 성부":
        parts = [(mel(top), 0, {}), (mel(third if variant % 2 == 0 else sixth), -2, {})]
    elif kind == "세 성부":
        parts = [(mel(top), 0, {}), (mel(third), -2, {}), (mel([d - 4 for d in top]), -2, {})]
    elif kind == "네 성부":
        parts = [(mel(top), 0, {}), (mel(third), -2, {}), (mel([d - 4 for d in top]), -2, {}),
                 (mel([d - 9 for d in top]), -1, {})]
    elif kind == "성부 교차":
        n = len(spans)
        up = [int(round(5 + 6 * i / max(1, n - 1))) for i in range(n)]
        dn = [int(round(11 - 6 * i / max(1, n - 1))) for i in range(n)]
        dn = [d - 1 if d == u and variant % 2 else d for u, d in zip(up, dn)]
        parts = [(mel(up), 0, {}), (mel(dn), -1, {})]
        tags = ("crossing",)
    elif kind == "합류·분기":
        k = len(spans)
        low = [d if k // 3 <= i < 2 * k // 3 + 1 else d - 2 for i, d in enumerate(top)]
        parts = [(mel(top), 0, {}), (mel(low), -1, {})]
        tags = ("unison",)
    elif kind == "유니즌":
        parts = [(mel(top), 0, {}), (mel(top), -2, {})]
        tags = ("unison",)
    elif kind == "옥타브":
        parts = [(mel(top), 0 if variant % 2 == 0 else -4, {}), (mel([d - 7 for d in top]), -1, {})]
        tags = ("octave",)
    elif kind == "성부 추가·이탈":
        k = len(spans)
        a, b = max(1, k // 3), max(2, 2 * k // 3)
        parts = [(mel(top), 0, {}), (mel(third)[a:b], -1, {})]
        if variant % 2:
            parts.append((mel([d - 4 for d in top])[b:], -2, {}))
    elif kind == "비브라토":
        parts = [(mel(top), 0, {"vib": float(rng.uniform(45, 70))}),
                 (mel(third), -2, {"vib": float(rng.uniform(40, 60)), "vib_hz": vib_hz * 1.08})]
    elif kind == "포르타멘토":
        parts = [(mel(top), 0, {"glide": 0.2}), (mel(third), -2, {"glide": 0.16})]
    elif kind == "재발음":
        k = len(spans)
        rep = [top[(i // 2) * 2] for i in range(k)]  # 두 음씩 같은 높이
        parts = [(mel(rep), 0, {"gap": 0.05}), (mel([d - 2 for d in rep]), -2, {"gap": 0.05 if variant % 2 else 0.0})]
        tags = ("rearticulation",)
    elif kind == "무성 자음":
        gap = float(rng.uniform(0.09, 0.13))
        parts = [(mel(top), 0, {"gap": gap}), (mel(third), -2, {"gap": gap})]
        post = lambda y: y + 0.6 * breath_noise(dur, [(b - gap, b) for _a, b in spans[:-1]], -20.0, seed=seeds[5] % 1000)  # noqa: E731
    elif kind == "잔향":
        parts = [(mel(top), 0, {}), (mel(third), -2, {})]
        post = lambda y: _reverb(y, rng, 0.9, -9.0)  # noqa: E731
    elif kind == "반주 잔여":
        parts = [(mel(top), 0, {}), (mel(third), -2, {})]
        post = lambda y: y + _residue(dur, rng, -20.0)  # noqa: E731
    elif kind == "음량 차이":
        parts = [(mel(top), 0, {}), (mel(sixth if variant % 2 else third), -10, {})]
    elif kind == "한 성부":
        parts = [(mel(top), 0, {})]
    else:
        raise ValueError(kind)
    y = np.zeros(int(dur * SR))
    refs, notes = [], []
    for i, (m, db, kw) in enumerate(parts):
        kw = {"vib": light, "vib_hz": vib_hz * (1 + 0.04 * i), **kw}
        x, f, nn = _render(m, dur, seeds[i], v0 + i, **kw)
        y += x * 10 ** (db / 20)
        refs.append(f)
        merged = []
        for a, b, p in nn:  # 틈 없이 이어진 같은 높이는 들어서 나눌 근거가 없으므로 정답도 한 음표
            if merged and merged[-1][2] == p and a - merged[-1][1] < 1e-6:
                merged[-1] = (merged[-1][0], b, p)
            else:
                merged.append((a, b, p))
        notes.append(merged)
    if post is not None:
        y = post(y)
    y = 0.5 * y / (np.abs(y).max() + 1e-12)
    return Case(f"{kind} {variant + 1}", split, y.astype(np.float32), refs, notes, tags)


def cases(split: str = "dev") -> list[Case]:
    return [make_case(k, split, v) for k in KINDS for v in range(VARIANTS[split])]


# --- 지표 --------------------------------------------------------------------------------


def _cents(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1200.0 * np.log2(a / b)


def _pad(x, n, fill=np.nan):
    x = np.asarray(x, dtype=float)
    return x[:n] if len(x) >= n else np.r_[x, np.full(n - len(x), fill)]


def _runs(mask):
    d = np.diff(np.r_[0, np.asarray(mask, dtype=np.int8), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def score(voices: list, uncertain, notes: list, case: Case) -> dict:
    """voices: 추정 성부 f0 (0초부터 100fps), uncertain: 성부마다 (T,) 불확실 표시, notes: 성부마다 [(시작, 끝, MIDI)]."""
    from scipy.optimize import linear_sum_assignment

    T = max(len(r) for r in case.refs)
    refs = [_pad(r, T) for r in case.refs]
    est = [_pad(v, T) for v in voices]
    unc = [_pad(u, T, 0.0) > 0 for u in uncertain]
    # 프레임 다중 피치 (성부 이름과 무관)
    tp = fp = fn = 0
    errs = []
    for t in range(T):
        g = [r[t] for r in refs if np.isfinite(r[t])]
        e = [v[t] for v in est if np.isfinite(v[t])]
        if g and e:
            d = np.abs(_cents(np.asarray(e)[:, None], np.asarray(g)[None, :]))
            i, j = linear_sum_assignment(np.where(d <= TOL, d, 1e6))
            ok = d[i, j] <= TOL
            tp += int(ok.sum())
            errs.extend(d[i, j][ok])
            fp += len(e) - int(ok.sum())
            fn += len(g) - int(ok.sum())
        else:
            fp += len(e)
            fn += len(g)
    # 구간 전체에서 일대일 짝
    M = np.zeros((len(refs), len(est)))
    match = np.zeros((len(refs), len(est), T), dtype=bool)
    for i, r in enumerate(refs):
        for j, v in enumerate(est):
            match[i, j] = np.abs(_cents(v, r)) <= TOL
            M[i, j] = match[i, j].sum()
    ri, ej = linear_sum_assignment(-M) if len(est) else ((), ())
    pair = {int(a): int(b) for a, b in zip(ri, ej) if M[a, b] > 0}
    acc_n = acc_d = cut = switches = octv = voiced_est = 0
    on_tp = off_tp = n_ref = 0
    n_est = sum(len(x) for x in notes)
    for i, r in enumerate(refs):
        on = np.isfinite(r)
        acc_d += int(on.sum())
        n_ref += len(case.notes[i])
        j = pair.get(i)
        cur = None
        for t in np.flatnonzero(on):  # 뒤바뀜: 지금 따라가는 성부가 맞지 않고 다른 성부가 맞으면 바뀐 것
            if cur is not None and match[i, cur, t]:
                continue
            who = np.flatnonzero(match[i, :, t]) if len(est) else ()
            if len(who):
                if cur is not None:
                    switches += 1
                cur = int(who[0]) if j not in who else j
        if j is None:
            continue
        acc_n += int(M[i, j])
        c = _cents(est[j], r)
        both = on & np.isfinite(est[j])
        voiced_est += int(both.sum())
        octv += int((np.abs(np.abs(c[both]) - 1200) <= TOL).sum())
        for a, b in _runs(on):
            miss = ~np.isfinite(est[j][a:b])
            cut += sum(1 for x, y in _runs(miss) if y - x > 6 and x > 0 and y < b - a)
        used = set()
        for a, b, p in case.notes[i]:
            best = None
            for k, (ea, eb, ep) in enumerate(notes[j]):
                if k in used or ep != p or abs(ea - a) > ONSET_TOL_S:
                    continue
                if best is None or abs(ea - a) < abs(notes[j][best][0] - a):
                    best = k
            if best is not None:
                used.add(best)
                on_tp += 1
                if abs(notes[j][best][1] - b) <= max(0.05, 0.2 * (b - a)):
                    off_tp += 1
    uni = uni_ok = uni_flag = 0
    for a in range(len(refs)):
        for b in range(a + 1, len(refs)):
            close = np.abs(_cents(refs[a], refs[b])) <= TOL
            uni += int(close.sum())
            ja, jb = pair.get(a), pair.get(b)
            if ja is not None and jb is not None:
                uni_ok += int((close & match[a, ja] & match[b, jb]).sum())
            flagged = np.zeros(T, dtype=bool)
            for u in unc:
                flagged |= u
            uni_flag += int((close & flagged).sum())
    return {"case": case.name, "split": case.split, "tp": tp, "fp": fp, "fn": fn, "cents": errs, "acc_n": acc_n, "acc_d": acc_d,
            "n_ref": n_ref, "n_est": n_est, "on_tp": on_tp, "off_tp": off_tp, "voices_ref": len(refs),
            "voices_est": len(est), "switches": switches, "cuts": cut, "octave": octv, "voiced_est": voiced_est,
            "unison": uni, "unison_ok": uni_ok, "unison_flag": uni_flag}


def _prf(tp, n_est, n_ref):
    p, r = tp / max(1, n_est), tp / max(1, n_ref)
    return round(2 * p * r / max(1e-9, p + r), 3)


def aggregate(rows: list[dict]) -> dict:
    s = {k: sum(r[k] for r in rows) for k in ("tp", "fp", "fn", "acc_n", "acc_d", "n_ref", "n_est", "on_tp", "off_tp", "switches",
                                              "cuts", "octave", "voiced_est", "unison", "unison_ok", "unison_flag")}
    cents = [c for r in rows for c in r["cents"]]
    out = {"cases": len(rows), "precision": round(s["tp"] / max(1, s["tp"] + s["fp"]), 3),
           "recall": round(s["tp"] / max(1, s["tp"] + s["fn"]), 3), "f1": _prf(s["tp"], s["tp"] + s["fp"], s["tp"] + s["fn"]),
           "cents_median": round(float(np.median(cents)), 1) if cents else None,
           "voice_accuracy": round(s["acc_n"] / max(1, s["acc_d"]), 3),
           "note_onset_f1": _prf(s["on_tp"], s["n_est"], s["n_ref"]), "note_onoff_f1": _prf(s["off_tp"], s["n_est"], s["n_ref"]),
           "voice_count_ok": round(float(np.mean([r["voices_ref"] == r["voices_est"] for r in rows])), 3),
           "switches": s["switches"], "cuts": s["cuts"], "octave_error": round(s["octave"] / max(1, s["voiced_est"]), 4)}
    if s["unison"]:
        out["unison_both_ok"] = round(s["unison_ok"] / s["unison"], 3)
        out["unison_flagged"] = round(s["unison_flag"] / s["unison"], 3)
    return out


def evaluate(split: str = "dev", analyze=None, kinds=None, known_count: bool = False) -> list[dict]:
    """analyze(y44, sr, max_voices, expected) → (성부 f0들, 불확실 표시들, 음표들). 비우면 앱이 쓰는 구간 분석을 그대로 부른다."""
    analyze = analyze or app_analyze
    rows = []
    for c in cases(split):
        if kinds and not any(c.name.startswith(k) for k in kinds):
            continue
        v, u, n = analyze(c.y, SR, c.max_voices, len(c.refs) if known_count else None)
        rows.append({**score(v, u, n, c), "kind": c.name.rsplit(" ", 1)[0]})
    return rows


def app_analyze(y, sr, max_voices, expected=None, backend="harmonic_v2"):
    """앱의 구간 분석과 같은 함수 (작업 프로세스 없이 직접)."""
    from amp.devtools.m0tet_local import analyze_array
    from amp.engine.harmony import analysis as HA

    res = analyze_array(y, sr, HA.HarmonySettings(backend=backend, max_voices=max_voices, expected_voices=expected))
    return ([v.f0_hz for v in res.voices], [v.flags for v in res.voices],
            [[(n.start, n.end, n.pitch) for n in v.notes] for v in res.voices])


def table(rows: list[dict]) -> str:
    kinds = list(dict.fromkeys(r["kind"] for r in rows))
    cols = ("precision", "recall", "f1", "voice_accuracy", "note_onset_f1", "note_onoff_f1", "voice_count_ok", "switches", "cuts",
            "octave_error", "unison_both_ok", "unison_flagged")
    lines = ["| 사례 | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for k in kinds + ["전체"]:
        a = aggregate([r for r in rows if k == "전체" or r["kind"] == k])
        lines.append(f"| {k} | " + " | ".join(str(a.get(c, "")) for c in cols) + " |")
    return "\n".join(lines)


def _part(split: str, name: str, known: bool, backend: str) -> list[dict]:
    from functools import partial

    return evaluate(split, partial(app_analyze, backend=backend), [name], known)


def main(argv=None) -> int:
    import argparse
    import os
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    p = argparse.ArgumentParser(description="화음 구간 분석 합성 평가")
    p.add_argument("split", choices=("dev", "final"))
    p.add_argument("--known-count", action="store_true", help="예상 성부 수를 알려 준다 (기본: 자동)")
    p.add_argument("--kind", action="append")
    p.add_argument("--backend", default="harmonic_v2", help="m0tet은 환경 변수 SONATLAS_M0TET_DIR의 폴더로 돌린다")
    p.add_argument("--jobs", type=int, default=1)
    ns = p.parse_args(argv)
    names = [c.name for c in cases(ns.split) if not ns.kind or any(c.name.startswith(k) for k in ns.kind)]
    if ns.jobs > 1:
        os.environ["OMP_NUM_THREADS"] = "1"
    with ProcessPoolExecutor(ns.jobs, mp_context=get_context("spawn")) as ex:
        rows = [r for part in ex.map(_part, *zip(*[(ns.split, n, ns.known_count, ns.backend) for n in names])) for r in part]
    print(table(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
