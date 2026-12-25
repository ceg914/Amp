"""성부 추적 개선안의 새 합성 평가 (v0.7.4.3, 명세 5·9장). 앱 실행에는 쓰지 않는다.

기존 48개(harmony_eval)와 그 채점기는 회귀 기준이라 손대지 않는다. 여기서는 교차·합류·유니즌처럼 성부를 놓치기 쉬운 자리만 따로 만든다.

자료 (모두 합성. 실제 노래의 정확도가 아니며, 사람이 부른 독립 녹음 평가를 대신하지 않는다)
- 성부들은 같은 가사를 부르듯 음마다 같은 모음으로 바꾼다. 가수마다 다른 것은 공명 주파수의 배율(0.9~1.12)과 비브라토·음량·12ms 안팎의 시작 차이뿐이다.
  성부마다 모음을 고정한 기존 자료보다 음색으로 성부를 가리기 어렵다
- 'dev'는 비용과 문턱을 정할 때 본다. 'check'는 씨앗과 음역이 다르며, 코드와 설정을 커밋한 뒤 한 번 돌린다.
  결과를 보고 다시 고치면 그 check는 dev로 돌리고 씨앗을 새로 만든다

채점 규칙 (첫 실행 전에 고정)
- 성부 짝은 사례마다 전체 구간에서 한 번 정한다 (harmony_eval.score와 같다). 프레임마다 다시 짝짓지 않는다
- 만남: 두 정답 성부가 250센트(장2도와 반의반음) 넘게 떨어져 0.1초 넘게 있다가, 그 안으로 다가가 3초 안에 다시 그만큼 떨어지는 자리.
  앞뒤의 위아래가 바뀌면 '교차', 같으면 '되돌아감'(0.15초 이상 가까이 있을 때만). 다가가지 않고 음이 바뀌면서 위아래가 바뀐 것도 교차다. 한쪽이 쉬기만 하고 위아래가 같으면 만남이 아니다
- 만남 창: 떨어져 있던 마지막 0.5초 + 만나는 동안 + 다시 떨어진 첫 0.5초. 창의 배정 정확도는 두 정답 성부의 유성 프레임(서로 50센트 안인 프레임은 뺀다) 중 짝 성부가 50센트 안인 비율
- 만남 유지: 창의 앞부분에서 두 정답을 따라간 추정 성부가 뒷부분에서도 같은 정답을 따라가면 '유지', 서로 바뀌면 '뒤바뀜', 그 밖은 '놓침' (전체 짝과 무관)
- 유니즌 표시: 두 정답이 50센트 안인 프레임이 정답. UNISON·UNISON_GAP 표시나 유니즌 검토 항목이 있는 프레임이 예측. 재현율은 예측을, 정밀도는 정답을 앞뒤 0.1초 넓혀 센다
- 독창 오경고: 정답 성부가 하나인 사례에서 유니즌·옥타브 표시가 0.1초 넘게 이어진 사례의 비율과 분당 초
- 연결 검토 표시 (check를 돌리기 전에 더한 규칙): 앱 검토 목록의 crossing·ambiguous (구간 항목과 음표 사유 모두)가 만남 창(앞뒤 0.5초를 넣은 구간)과 겹치면 그 만남을 알린 것이다.
  재현율은 유지하지 못한 만남(뒤바뀜·놓침) 중 알린 비율, 정밀도는 항목 중 만남 창과 겹친 비율
- 옥타브 오탐: 다른 추정 성부와 12·24반음(±50센트) 떨어진 추정 프레임 중 그 높이의 정답이 없는 비율. 누락: 옥타브 관계인 정답 프레임 중 위 성부를 짝이 놓친 비율
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from amp.devtools import harmony_eval as H
from amp.devtools.synth import SR, VOWELS, envelope, formant_voice, melody_f0
from amp.engine.harmony import tracking as TR

FR = 100
TOL = 50.0
APART, APART_MIN, NEAR_MIN, NEAR_S, WINDOW_S = 250.0, 10, 15, 3.0, 0.5
SPREAD = 10  # 유니즌 표시를 견줄 때 앞뒤로 넓히는 프레임

KINDS = ("계단 교차", "활강 교차", "세 성부 교차", "되돌아감", "합류 후 분기", "합류 후 교차", "지속 유니즌", "조용한 옥타브", "독창", "네 성부", "다섯 성부",
         "긴 쉼 재진입", "잔여 반주 교차", "30초 경계", "무음")
VARIANTS = {"dev": 3, "check": 6}
SEED = {"dev": 43_000, "check": 1_207_430}


@dataclass
class Case(H.Case):
    meets: list = field(default_factory=list)


def _sing(mel, dur, rng, singer: float, vowels, db: float, vib: float, vib_hz: float, glide: float, gap: float):
    """(소리, 프레임 f0, 정답 음표). vowels: 음마다 모음 번호."""
    m = []
    for i, (a, b, p) in enumerate(mel):  # 사람마다 음을 바꾸는 때가 조금씩 다르다
        m.append([a if i == 0 or m[-1][1] < a - 1e-9 else m[-1][1], b + float(np.clip(rng.normal(0, 0.012), -0.03, 0.03)), p])
    m = [(round(a, 3), round(b - (gap if i < len(m) - 1 and m[i + 1][0] - b < 1e-6 else 0.0), 3), p) for i, (a, b, p) in enumerate(m)]
    f0 = melody_f0(m, dur, SR, vibrato_cents=vib, vibrato_hz=vib_hz, glide_s=0.0 if gap else glide)
    t = np.arange(len(f0)) / SR
    seed = int(rng.integers(0, 1 << 30))
    x = np.zeros(len(f0))
    for v in sorted(set(vowels)):
        w = np.zeros(len(f0))
        for i, (a, b, _p) in enumerate(m):
            if vowels[i] == v:
                lo = -1.0 if i == 0 else (m[i - 1][1] + a) / 2
                hi = dur + 1 if i == len(m) - 1 else (b + m[i + 1][0]) / 2
                w += np.clip((t - lo) / 0.03 + 0.5, 0, 1) * np.clip((hi - t) / 0.03 + 0.5, 0, 1)
        y = formant_voice(f0, SR, seed=seed, vowel=tuple(F * singer for F in VOWELS[v]))
        x += np.clip(w, 0, 1) * y / (np.sqrt(np.mean(y[f0 > 0] ** 2)) + 1e-12)
    groups = [[m[0]]]  # 붙은 음은 한 숨으로 부른다
    for n in m[1:]:
        if gap or n[0] - groups[-1][-1][1] > 1e-6:
            groups.append([n])
        else:
            groups[-1].append(n)
    env = envelope([(g[0][0], g[-1][1], 0) for g in groups], dur, SR, 0.03, 0.05)
    n = 1 + int(dur * FR)
    idx = np.clip((np.arange(n) * SR / FR).astype(int), 0, len(f0) - 1)
    f = np.where((f0[idx] > 0) & (env[idx] > 0.05), f0[idx], np.nan)
    notes = []
    for a, b, p in m:  # 틈 없이 이어진 같은 높이는 한 음표다 (들어서 나눌 근거가 없다)
        if notes and notes[-1][2] == p and a - notes[-1][1] < 1e-6:
            notes[-1] = (notes[-1][0], b, p)
        else:
            notes.append((a, b, p))
    return 0.1 * x * env * 10 ** (db / 20), f, notes


def _walk(rng, n: int, lo: int, hi: int) -> list[int]:
    d, out = int(rng.integers(lo, hi + 1)), []
    for _ in range(n):
        out.append(d)
        s = int(rng.choice([-2, -1, 1, 2]))
        d = d + s if lo <= d + s <= hi else d - s
    return out


def _case(kind: str, split: str, variant: int) -> Case:
    rng = np.random.default_rng([SEED[split], KINDS.index(kind), variant])
    dur = 34.0 if kind == "30초 경계" else 6.0
    s0, s1 = 0.3, dur - 0.3
    root = int(rng.integers(53, 59) if split == "dev" else rng.integers(55, 62))
    spans = H._rhythm(rng, s0, s1, 0.32, 0.75)
    n = len(spans)
    mid = int(np.argmin([abs((a + b) / 2 - (30.0 if dur > 10 else dur / 2)) for a, b in spans]))
    vow = [int(x) for x in rng.integers(0, len(VOWELS), n)]
    kw = dict(glide=float(rng.uniform(0.05, 0.12)), gap=0.0)
    parts: list[tuple[list, list, float]] = []  # (선율, 모음, 음량 dB)
    max_voices, noise = 4, None

    def mel(degs, a: int = 0, b: int | None = None):
        return [(s, e, H._deg(root, d)) for (s, e), d in zip(spans[a:b], degs[a:b])], vow[a:b]

    def cross(k: int, reach: int = 3, touch: int = 0):
        """k번째 음 다음에서 위아래가 바뀌는 두 선율. touch: 만나서 같은 음을 함께 부르는 음 수."""
        up, dn = _walk(rng, n, 4, 6), _walk(rng, n, 10, 12)
        for i in range(n):
            d = i - k
            if -reach < d <= 0 and not touch:
                up[i], dn[i] = 7 + d, 8 - d
            elif 0 < d <= reach and not touch:
                up[i], dn[i] = 7 + d, 8 - d
            elif d > reach or (touch and d >= touch):
                up[i], dn[i] = 14 - up[i] + (1 if touch else 0), 15 - dn[i]
            elif touch and 0 <= d < touch:
                up[i] = dn[i] = 7 + (d % 2)
        return up, dn

    def back(k: int, touch: int = 0):
        """다가갔다가 제자리로 돌아가는 두 선율. touch가 0이면 이웃한 두 음을 한 번 더 부른다 (음높이만 보면 교차와 같다)."""
        up, dn = _walk(rng, n, 4, 6), _walk(rng, n, 10, 12)
        for i in range(n):
            if touch and k <= i < k + touch:
                up[i] = dn[i] = 7 + (i - k) % 2
            elif not touch and i in (k, k + 1):
                up[i], dn[i] = 7, 8
        return up, dn

    level = lambda: float(rng.uniform(-3, 0))  # noqa: E731
    if kind in ("계단 교차", "잔여 반주 교차", "30초 경계"):
        up, dn = cross(mid)
        parts = [(*mel(up), level()), (*mel(dn), level())]
        if kind == "잔여 반주 교차":
            noise = H._residue(dur, rng, -20.0)
    elif kind == "활강 교차":  # 음을 길게 끌며 엇갈려 지나간다
        up, dn = cross(mid, 1)
        up[mid], dn[mid], up[mid + 1], dn[mid + 1] = 5, 10, 10, 5
        kw["glide"] = min(0.3, 0.8 * min(b - a for a, b in spans[mid:mid + 2]))
        parts = [(*mel(up), level()), (*mel(dn), level())]
    elif kind == "세 성부 교차":
        up, dn = cross(mid)
        parts = [(*mel(up), level()), (*mel(dn), level()), (*mel([d - 5 for d in _walk(rng, n, 2, 5)]), level())]
    elif kind == "되돌아감":
        up, dn = back(mid)
        parts = [(*mel(up), level()), (*mel(dn), level())]
    elif kind in ("합류 후 분기", "합류 후 교차"):
        k = 1 + variant % 3
        up, dn = back(mid, k) if kind == "합류 후 분기" else cross(mid, 1, k)
        parts = [(*mel(up), level()), (*mel(dn), level())]
    elif kind == "지속 유니즌":
        d = _walk(rng, n, 5, 10)
        parts = [(*mel(d), 0.0), (*mel(d), level())]
    elif kind == "조용한 옥타브":  # 위 성부는 늦게 들어와 먼저 나간다
        d = _walk(rng, n, 2, 7)
        a, b = max(1, n // 4), n - max(1, n // 5)
        parts = [(*mel(d), 0.0), (*mel([x + 7 for x in d], a, b), -9.0 - 2 * (variant % 3))]
    elif kind == "독창":
        parts = [(*mel(_walk(rng, n, 1, 9)), 0.0)]
    elif kind in ("네 성부", "다섯 성부"):
        top = _walk(rng, n, 9, 13)
        offs = (0, -2, -4, -9) if kind == "네 성부" else (0, -2, -4, -7, -11)
        parts = [(*mel([d + o for d in top]), level()) for o in offs]
        max_voices = 5
    elif kind == "긴 쉼 재진입":  # 가운데 성부가 1.5초 넘게 쉬었다가 다른 음으로 돌아온다
        top, low = _walk(rng, n, 9, 12), _walk(rng, n, 1, 3)
        inner = _walk(rng, n, 5, 7)
        a = max(1, mid - 2)
        b = next((i for i in range(a, n - 1) if spans[i][0] - spans[a - 1][1] >= 1.5), n - 1)
        m1, m2 = mel(inner, 0, a), mel(inner, b)
        parts = [(*mel(top), level()), (m1[0] + m2[0], m1[1] + m2[1], level()), (*mel(low), level())]
    elif kind == "무음":
        noise = 0.002 * rng.standard_normal(int(dur * SR))
    else:
        raise ValueError(kind)
    y = np.zeros(int(dur * SR))
    refs, notes = [], []
    singers = rng.permutation(np.linspace(0.9, 1.12, max(2, len(parts))))
    for i, (m, v, db) in enumerate(parts):
        x, f, nn = _sing(m, dur, rng, float(singers[i]), v, db, float(rng.uniform(10, 35)), float(rng.uniform(4.8, 6.4)), **kw)
        y += x
        refs.append(f)
        notes.append(nn)
    if noise is not None:
        y = y + noise
    if parts:
        y = 0.5 * y / (np.abs(y).max() + 1e-12)
    c = Case(f"{kind} {variant + 1}", split, y.astype(np.float32), refs, notes, (), max_voices)
    c.meets = meetings(refs)
    return c


def cases(split: str = "dev", kinds=None) -> list[Case]:
    return [_case(k, split, v) for k in KINDS if not kinds or k in kinds for v in range(1 if k in ("30초 경계", "무음") else VARIANTS[split])]


# --- 만남 ------------------------------------------------------------------------------


def meetings(refs) -> list[dict]:
    """[{a, b, kind: cross/back, start, end, w0, w1}] 프레임 번호. start·end: 마지막으로 멀리 있던 프레임과 다시 멀어진 첫 프레임."""
    out = []
    for i in range(len(refs)):
        for j in range(i + 1, len(refs)):
            d = H._cents(refs[i], refs[j])
            far = np.zeros(len(d), bool)
            for sg in (-1, 1):  # 잠깐 스친 것은 떨어진 것으로 보지 않는다
                for s, e in H._runs(np.nan_to_num(d) * sg > APART):
                    far[s:e] = e - s >= APART_MIN
            apart = np.flatnonzero(far)
            for p, q in zip(apart, apart[1:]):
                if q == p + 1 and d[p] * d[q] > 0:
                    continue
                close = int(np.isfinite(d[p + 1:q]).sum()) >= NEAR_MIN
                flip = d[p] * d[q] < 0
                if not (flip or close) or q - p > NEAR_S * FR + 1:
                    continue
                out.append({"a": i, "b": j, "kind": "cross" if flip else "back", "start": int(p), "end": int(q),
                            "w0": max(0, int(p) - int(WINDOW_S * FR) + 1), "w1": min(len(d), int(q) + int(WINDOW_S * FR))})
    return sorted(out, key=lambda m: m["start"])


# --- 채점 ------------------------------------------------------------------------------


@dataclass
class Out:
    """한 방식의 결과: 성부 f0 (Hz, NaN 무성), 표시 비트, 음표 [(시작, 끝, MIDI)], 구간 검토 항목."""

    f0: list
    flags: list
    notes: list
    items: tuple = ()


def _spread(mask, k: int = SPREAD):
    return np.convolve(mask, np.ones(2 * k + 1), mode="same") > 0


def score(o: Out, c: Case) -> dict:
    from scipy.optimize import linear_sum_assignment

    T = max((len(r) for r in c.refs), default=1 + int(len(c.y) / SR * FR))
    if c.refs:
        row = H.score(o.f0, o.flags, o.notes, c)
    else:  # 정답이 없는 사례: 찾은 것은 모두 오탐이다
        row = {**H.score(o.f0, o.flags, o.notes, Case(c.name, c.split, c.y, [np.full(T, np.nan)], [[]])), "voices_ref": 0}
    refs, est = [H._pad(r, T) for r in c.refs], [H._pad(v, T) for v in o.f0]
    flags = [H._pad(u, T, 0.0).astype(int) for u in o.flags]
    match = np.zeros((len(refs), len(est), T), bool)
    for i, r in enumerate(refs):
        for j, v in enumerate(est):
            match[i, j] = np.abs(H._cents(v, r)) <= TOL
    ri, ej = linear_sum_assignment(-match.sum(axis=2)) if refs and est else ((), ())
    pair = {int(a): int(b) for a, b in zip(ri, ej) if match[a, b].any()}
    meet = {"cross": [0, 0, 0], "back": [0, 0, 0]}  # 유지, 뒤바뀜, 놓침
    win = {"cross": [0, 0], "back": [0, 0]}
    links = [(int(round(i["start"] * FR)), int(round(i["end"] * FR))) for i in o.items if i["kind"] in ("crossing", "ambiguous")]
    link = {"bad": 0, "told": 0, "items": len(links), "near": sum(any(s < m["w1"] and e > m["w0"] for m in c.meets) for s, e in links)}
    for m in c.meets:
        a, b, fr = m["a"], m["b"], np.arange(m["w0"], m["w1"])
        with np.errstate(invalid="ignore"):
            far = ~(np.abs(H._cents(refs[a], refs[b])) <= TOL)[fr]
        for k in (a, b):
            on = np.isfinite(refs[k][fr]) & far
            win[m["kind"]][1] += int(on.sum())
            if k in pair:
                win[m["kind"]][0] += int((match[k, pair[k]][fr] & on).sum())
        who = []
        for s, e in ((m["w0"], m["start"] + 1), (m["end"], m["w1"])):  # 앞뒤에서 저마다 따라간 추정 성부 (겹치지 않게)
            M = match[[a, b], :, s:e].sum(axis=2) if est else np.zeros((2, 0))
            r, q = linear_sum_assignment(-M) if M.size else ((), ())
            who.append({int(x): int(z) for x, z in zip(r, q) if M[x, z] >= 0.5 * (e - s)})
        p, q = who
        if len(p) < 2 or len(q) < 2:
            meet[m["kind"]][2] += 1
        else:
            meet[m["kind"]][0 if p == q else 1 if (p[0], p[1]) == (q[1], q[0]) else 2] += 1
        if len(p) < 2 or p != q:
            link["bad"] += 1
            link["told"] += any(s < m["w1"] and e > m["w0"] for s, e in links)
    want = np.zeros(T, bool)
    for i in range(len(refs)):
        for j in range(i + 1, len(refs)):
            with np.errstate(invalid="ignore"):
                want |= np.abs(H._cents(refs[i], refs[j])) <= TOL
    said, octs = np.zeros(T, bool), np.zeros(T, bool)
    for f in flags:
        said |= (f & (TR.UNISON | TR.UNISON_GAP)) > 0
        octs |= (f & TR.OCTAVE) > 0
    for it in o.items:
        s, e = int(round(it["start"] * FR)), int(round(it["end"] * FR))
        if it["kind"].startswith("unison"):
            said[max(0, s):e] = True
        elif it["kind"].startswith("octave"):
            octs[max(0, s):e] = True
    fp_oct = n_oct = 0
    for j in range(len(est)):
        for k in range(len(est)):
            if j != k:
                with np.errstate(invalid="ignore"):
                    d = H._cents(est[j], est[k])
                    on = (np.abs(d - 1200) <= TOL) | (np.abs(d - 2400) <= TOL)
                n_oct += int(on.sum())
                fp_oct += int((on & ~match[:, j].any(axis=0)).sum()) if refs else int(on.sum())
    miss = n_up = 0
    for i in range(len(refs)):
        for j in range(len(refs)):
            with np.errstate(invalid="ignore"):
                on = np.abs(H._cents(refs[i], refs[j]) - 1200) <= TOL
            n_up += int(on.sum())
            miss += int((on & ~(match[i, pair[i]] if i in pair else np.zeros(T, bool))).sum())
    warn = said | octs
    runs = [e - s for s, e in H._runs(warn) if e - s >= 10]
    return {**row, "kind": c.name.rsplit(" ", 1)[0], "win": win, "meet": meet, "link": link, "uni_want": int(want.sum()), "uni_hit": int((want & _spread(said)).sum()),
            "uni_said": int(said.sum()), "uni_right": int((said & _spread(want)).sum()), "solo": len(refs) == 1, "solo_warn_s": sum(runs) / FR if len(refs) == 1 else 0.0,
            "oct_fp": fp_oct, "oct_est": n_oct, "oct_miss": miss, "oct_ref": n_up, "dur": len(c.y) / SR}


def aggregate(rows: list[dict]) -> dict:
    out = H.aggregate(rows)
    ratio = lambda a, b: round(a / b, 3) if b else None  # noqa: E731
    s = lambda k: sum(r[k] for r in rows)  # noqa: E731
    w = {k: [sum(r["win"][k][i] for r in rows) for i in (0, 1)] for k in ("cross", "back")}
    m = {k: [sum(r["meet"][k][i] for r in rows) for i in (0, 1, 2)] for k in ("cross", "back")}
    lk = {k: sum(r["link"][k] for r in rows) for k in ("bad", "told", "items", "near")}
    solo = [r for r in rows if r["solo"]]
    return {**out, "switches": s("switches"), "cross_window": ratio(*w["cross"]), "cross_frames": w["cross"][1], "back_window": ratio(*w["back"]), "back_frames": w["back"][1],
            "cross_meet": m["cross"], "back_meet": m["back"], "link_recall": f"{lk['told']}/{lk['bad']}", "link_precision": f"{lk['near']}/{lk['items']}",
            "unison_precision": ratio(s("uni_right"), s("uni_said")), "unison_recall": ratio(s("uni_hit"), s("uni_want")),
            "solo_warned": f"{sum(r['solo_warn_s'] > 0 for r in solo)}/{len(solo)}" if solo else "", "solo_warn_s_per_min": ratio(60 * s("solo_warn_s"), sum(r["dur"] for r in solo)),
            "octave_false": ratio(s("oct_fp"), s("oct_est")), "octave_missed": ratio(s("oct_miss"), s("oct_ref"))}


COLS = (("cases", "사례"), ("f1", "피치 F1"), ("voice_accuracy", "성부 배정"), ("note_onset_f1", "시작 F1"), ("note_onoff_f1", "시작·끝 F1"), ("voice_count_ok", "성부 수"),
        ("switches", "뒤바뀜"), ("cross_window", "교차 창"), ("cross_meet", "교차 유지/바뀜/놓침"), ("back_window", "되돌아감 창"), ("back_meet", "되돌아감 유지/바뀜/놓침"),
        ("link_recall", "놓친 만남을 알림"), ("link_precision", "연결 표시가 만남과 겹침"), ("unison_precision", "유니즌 정밀도"), ("unison_recall", "유니즌 재현율"), ("solo_warned", "독창 오경고"), ("octave_false", "옥타브 오탐"), ("octave_missed", "옥타브 누락"))


def table(rows: list[dict]) -> str:
    cell = lambda v: "" if v is None or v == [0, 0, 0] else "/".join(map(str, v)) if isinstance(v, list) else str(v)  # noqa: E731
    lines = ["| 묶음 | " + " | ".join(n for _k, n in COLS) + " |", "|---" * (len(COLS) + 1) + "|"]
    groups = [(k, [r for r in rows if r["kind"] == k]) for k in dict.fromkeys(r["kind"] for r in rows)]
    groups += [(f"정답 {n}성부", [r for r in rows if r["voices_ref"] == n]) for n in sorted({r["voices_ref"] for r in rows})] + [("전체", rows)]
    for name, rs in groups:
        a = aggregate(rs)
        lines.append(f"| {name} | " + " | ".join(cell(a.get(k)) for k, _n in COLS) + " |")
    return "\n".join(lines)


def analyze(backend: str, c: Case, known: bool = False, links: bool = False) -> Out:
    """앱의 구간 분석과 같은 함수 (작업 프로세스 없이 직접). backend: 분석 방식 id 또는 harmony_combine의 열.
    links: v0.7.4.5의 성부 연결 검사까지 더한다 (끄면 v0.7.4.4까지의 표와 같다)."""
    from amp.devtools import harmony_combine as X
    from amp.engine.harmony import links as LK

    r = X.analyze(backend, c.y, SR, c.max_voices, max(1, len(c.refs)) if known else None)
    return as_out(LK.attach(r, LK.find_items(r, c.y, SR)) if links else r)


def as_out(r) -> Out:
    """분석 결과 → 채점기가 읽는 형식. 연결 검사를 한 결과는 화면에 보이는 연결 경고를, 안 한 결과는 이전 표시를 읽는다."""
    from amp.engine.harmony import links as LK

    notes = [(v, n) for v in r.voices for n in v.notes if n.id in v.info]
    links = [{"kind": k, "start": n.start, "end": n.end} for v, n in notes for k in v.info[n.id].reasons if k in ("crossing", "ambiguous")]  # 음표에 붙은 표시. 검사 뒤에도 목록에 남는다
    items = [*LK.base_items(r), *LK.of(r)] if r.links is not None else r.items
    return Out([v.f0_hz for v in r.voices], [v.flags for v in r.voices], [[(n.start, n.end, n.pitch) for n in v.notes] for v in r.voices], [*items, *links])


def octave_and_pitch(r, c: H.Case) -> dict:
    """만남 정답이 없는 사례(harmony_link_eval)에도 쓰는 피치·음표·옥타브·교차 구간 값. 세는 법은 score와 같다. 합계를 낼 수 있게 개수로 준다."""
    T = max((len(x) for x in c.refs), default=0)
    row = score(as_out(r), Case(c.name, c.split, c.y, c.refs, c.notes, meets=meetings([H._pad(x, T) for x in c.refs])))
    return {"win_n": row["win"]["cross"][0], "win_d": row["win"]["cross"][1]} | {k: row[k] for k in ("tp", "fp", "fn", "acc_n", "acc_d", "n_ref", "n_est", "on_tp", "off_tp", "switches", "voices_ref", "voices_est", "octave", "voiced_est",
                                "oct_fp", "oct_est", "oct_miss", "oct_ref", "dur")}


def evaluate(backend: str, split: str = "dev", kinds=None, known: bool = False, only: str = "", links: bool = False) -> list[dict]:
    return [score(analyze(backend, c, known, links), c) for c in cases(split, kinds) if not only or c.name == only]


def evaluate_columns(columns: list[str], split: str, kinds, known: bool, only: str, links: bool) -> list[list[dict]]:
    """한 작업 프로세스에서 여러 열을 이어 분석한다. M0TET 계열은 같은 소리를 한 번만 추론한다."""
    return [evaluate(b, split, kinds, known, only, links) for b in columns]


def deltas(a: list[dict], b: list[dict], rounds: int = 2000) -> str:
    """같은 사례의 B − A와 사례를 다시 뽑아 잰 95% 범위."""
    rng = np.random.default_rng(0)
    pick = [rng.integers(0, len(a), len(a)) for _ in range(rounds)]
    lines = ["| 지표 | A | B | 차이 | 95% 범위 (사례 재추출) | 나아짐/같음/나빠짐 (사례) |", "|---|---|---|---|---|---|"]
    for k, name, sign in (("cross_window", "교차 창 배정", 1), ("switches", "뒤바뀜", -1), ("f1", "피치 F1", 1), ("note_onoff_f1", "음표 시작·끝 F1", 1), ("voice_accuracy", "성부 배정", 1)):
        x, y = aggregate(a)[k], aggregate(b)[k]
        if x is None:
            continue
        d = [q - p for i in pick if (p := aggregate([a[j] for j in i])[k]) is not None and (q := aggregate([b[j] for j in i])[k]) is not None]
        each = [sign * (q - p) for r, s in zip(a, b) if (p := aggregate([r])[k]) is not None and (q := aggregate([s])[k]) is not None]
        lo, hi = np.percentile(d, (2.5, 97.5))
        lines.append(f"| {name} | {x} | {y} | {round(y - x, 3):+} | {lo:+.3f} ~ {hi:+.3f} | {sum(e > 0 for e in each)}/{sum(e == 0 for e in each)}/{sum(e < 0 for e in each)} |")
    return "\n".join(lines)


def main(argv=None) -> int:
    import argparse
    import os
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    p = argparse.ArgumentParser(description="성부 추적 개선안의 새 합성 평가")
    p.add_argument("split", choices=tuple(SEED))
    p.add_argument("--backend", action="append", default=[], help="첫째가 기준(A), 둘째가 개선안(B). harmony_combine의 열 이름(m0tet+paths 등)도 된다")
    p.add_argument("--links", action="store_true", help="v0.7.4.5의 성부 연결 검사까지 더해 채점한다")
    p.add_argument("--kind", action="append")
    p.add_argument("--known-count", action="store_true", help="정답 성부 수를 알려 준다")
    p.add_argument("--jobs", type=int, default=1)
    ns = p.parse_args(argv)
    if any(b.startswith("m0tet") for b in ns.backend) and ns.jobs > 1:
        os.environ["OMP_NUM_THREADS"] = "1"  # 프로세스마다 여러 스레드를 쓰면 서로 밀려 느려진다
    todo = [(k, c) for k in KINDS if not ns.kind or k in ns.kind for c in [f"{k} {v + 1}" for v in range(1 if k in ("30초 경계", "무음") else VARIANTS[ns.split])]]
    got = {}
    with ProcessPoolExecutor(ns.jobs, mp_context=get_context("spawn")) as ex:
        columns = ns.backend or ["harmonic_v2"]
        done = [f.result() for f in [ex.submit(evaluate_columns, columns, ns.split, [k], ns.known_count, c, ns.links) for k, c in todo]]
        for i, b in enumerate(columns):
            got[b] = [r for case in done for r in case[i]]
            print(f"\n### {b} · {ns.split} · 성부 수 {'알려 줌' if ns.known_count else '자동'}\n\n{table(got[b])}", flush=True)
    if len(got) == 2:
        a, b = got.values()
        print(f"\n### {' → '.join(got)}\n\n{deltas(a, b)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
