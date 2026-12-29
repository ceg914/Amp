"""한국어 정렬 후보를 같은 입력에서 견준다 (v0.8.8). 모델을 새로 부르지 않고 저장해 둔 MMS_FA의 출력을 다시 쓴다.

    python docs/eval_v100/ko_align.py dump <작업> --split vnseal --models <폴더> --out <폴더>     # 입력을 모은다 (글자가 들어 있으므로 임시 폴더에만)
    python docs/eval_v100/ko_align.py run <폴더> --splits vdev,vndev --out <파일.json> [--only 이름,…]

견주는 것 (시작과 끝의 시각만 바뀐다. 가사의 글자는 바꾸지 않는다):

- ``지금``: 앱의 기본값 (MMS_FA + 25ms 앞당김). ``앞당김 없음``: 25ms를 뺀 것
- ``발음대로``: 이어 부르는 소리(연음·비음화 등)로 바꾼 로마자로 정렬
- ``닮은 소리``: 노래에서 뭉개지는 자음을 한 소리로 본다 (g·k·c / d·t / b·p / r·l / s·h·j)
- ``길이``: 음절의 시작 확률에 길이의 그럴듯함을 더해 순서대로 놓는다 (단조 구간 정렬). 길이는 목소리가 나는 프레임으로 센다
- ``길이+소리``: 위에 소리가 커지는 자리의 점수를 더한 것
- ``구절``: 쉬는 곳에서 끊은 소리 덩어리에 가사의 줄을 순서대로 나눠 맡기고 그 안에서만 정렬한다. 줄의 점수와 음절 수에 견준 길이로 나눈다
- ``남김 벌점``: 가사로 설명하지 못하고 남긴 목소리에 벌점을 준다

수는 개발 자료(vdev, vndev, 여러 언어)에서만 고른다. vfinal과 vnseal은 이미 열어 본 자료라 회귀 비교일 뿐 독립 검증이 아니다."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent / "eval_v085"), str(HERE.parent / "eval_v080"), str(HERE.parent / "eval_v076")]
LEAD = 0.025


def dump(a) -> int:
    from dataclasses import replace

    import cases8

    sys.modules.setdefault("cases", cases8)
    import evaluate as OLD
    from quick import Runner

    from amp.devtools import voice_lyrics_scores as S
    from amp.engine.harmony import voice_input as VI
    from amp.engine.harmony import voice_lyrics as VLY
    from amp.lyrics import engine as LE
    from amp.lyrics import guard as GD
    from amp.lyrics import pronunciation as PR
    from amp.lyrics import text as tx
    from amp.lyrics.model import LyricsState
    from amp.lyrics.pronunciation import english

    PR.enable_kanji()
    if (path := english.find_installed()) is not None:
        PR.enable_english(path)
    run, seen, calls = Runner(1), [], []

    def spy(cmd, args, *x):
        calls.append(cmd)
        if cmd == "ctc_align":
            with np.load(args["emissions"], allow_pickle=False) as z:
                seen.append({"units": args["units"], "logp": z["logp"], "rms_db": z["rms_db"], "dt": float(z["frame_s"])})
        return run(cmd, args, *x)

    eng, rows = LE.LyricsEngine(spy), []
    for d in sorted(x for x in (a.work / a.split).glob("[0-9]*") if (x / "voices.pkl").exists()):
        vs = pickle.loads((d / "voices.pkl").read_bytes())
        region = OLD.region_of(vs, len(vs[0].wave) / 44100)
        s = OLD.truth_store(d, vs, 44100)
        for i, v in enumerate(vs):
            if not v.lines:
                continue
            lang = v.lines[0][0]
            opt = VLY.Options("", str(a.models / "lyrics_align"), str(d / "cache"), language=lang, model="turbo", device="cpu")
            inp = replace(VI.resolve(region, f"voice_{i}", s, {"voices": {k: f"voice_{k}" for k in range(len(vs))}, "auto": False}), confirmed=True)
            st = PR.sync(GD.set_text(LyricsState(), "\n".join(x[1] for x in v.lines)))
            r = region.with_voice(replace(region.voices[i], lyrics=st, notes=()))
            seen.clear()
            got = VLY.align(inp, r.voices[i], r, opt, engine=eng).lyrics.alignment
            sy = list(st.text.syllables)
            sound = {q.id: "".join(x.reading for x in tx.tokenize_word(p.text).syllables) for q in sy if (p := st.pronunciation.get(q.id)) is not None and p.text}
            true = {sy[g[0]].id: (x.start, sy[g[-1]].id, x.end) for x, g in zip(v.sounds, S.pieces([q.text for q in v.sounds], [q.text for q in sy])) if g}
            app = {q.id: (t.start, t.end) for q in sy if (t := got.timing(q.id)).aligned}
            rows.append({**seen[-1], "scene": d.name, "voice": i, "lang": lang, "zero": inp.axis.song(0.0), "true": true, "app": app, "sound": sound})
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"{a.split}.pkl").write_bytes(pickle.dumps(rows))
    print(a.split, len(rows), "부른 것", {c: calls.count(c) for c in set(calls)})
    return 0


# --- 후보 -----------------------------------------------------------------------------------------


def units_of(row: dict, sound: bool):
    from amp.lyrics import ctc, mms

    read = lambda u: (sound and row["sound"].get(u["id"])) or u.get("reading", "")  # noqa: E731
    return [ctc.Unit(u["id"], tuple(mms.LABEL_INDEX[c] for c in read(u) if c in mms.LABEL_INDEX), int(u.get("line", 0))) for u in row["units"]]


def by_length(logp, units, act, dt, rms, weight: float, spread: float, rise: float, eps: float) -> dict[str, float]:
    """음절 시작의 확률과 길이의 그럴듯함을 함께 가장 크게 하는 순서 있는 시작들.

    한 음절의 길이(목소리가 나는 프레임 수)가 이 노래의 보통 길이에서 멀수록 깎는다: weight × (ln(길이/보통)/spread)²/2, 많아도 weight × 4.5."""
    from amp.lyrics import ctc, mms

    lp = ctc.apply_activity(logp, act, mms.BLANK, mms.STAR)
    cool = np.where(np.arange(logp.shape[1]) == mms.STAR, lp, np.where(lp > ctc.KNEE, ctc.COOL * lp, lp - (1 - ctc.COOL) * ctc.KNEE))
    us = [u for u in units if u.tokens]
    seq, first = [mms.STAR], []
    for u in us:
        first.append(len(seq))
        seq += u.tokens
    seq.append(mms.STAR)
    p = ctc.start_posterior(cool, np.asarray(seq, np.int64), mms.BLANK)[first]
    score = np.log(p + eps)
    if rise:
        up = np.clip(np.concatenate([np.zeros(3), rms[3:] - rms[:-3]])[: score.shape[1]], 0, 12) / 12
        score = score + rise * np.maximum.reduce([up, np.roll(up, -1), np.roll(up, 1)])
    N, T = score.shape
    voiced = np.concatenate([[0], np.cumsum(act[:T])])
    usual = max(2.0, voiced[-1] / max(1, N))
    gap = np.arange(1, T + 1)
    cost = np.minimum(4.5, (np.log(np.maximum(gap, 0.5) / usual) / spread) ** 2 / 2) * weight  # 길이 → 벌
    # 길이는 목소리 프레임으로 센다: 시작 s와 t 사이의 voiced[t]-voiced[s]
    best, back = score[0].copy(), np.zeros((N, T), np.int32)
    t = np.arange(T)
    for k in range(1, N):
        new = np.full(T, -np.inf)
        L = voiced[t][None, :] - voiced[t][:, None]  # (앞 시작, 뒤 시작)
        c = np.where(np.triu(np.ones((T, T), bool), 1), -cost[np.clip(L, 1, T) - 1], -np.inf) if k == 1 else c
        tot = best[:, None] + c
        back[k] = tot.argmax(axis=0)
        new = tot[back[k], t] + score[k]
        best = new
    s, out = int(best.argmax()), {}
    for k in range(N - 1, -1, -1):
        out[us[k].syllable_id] = s * dt
        s = int(back[k][s])
    return out


def phrases(act: np.ndarray, dt: float, rest: float) -> list[tuple[int, int]]:
    """rest초 넘게 쉬는 곳에서 끊은 소리 덩어리 (프레임)."""
    on = np.flatnonzero(act)
    if not len(on):
        return []
    cut = np.flatnonzero(np.diff(on) > max(1, round(rest / dt)))
    return [(int(on[a]), int(on[b]) + 1) for a, b in zip([0, *(cut + 1)], [*cut, len(on) - 1])]


def by_phrase(logp, units, act, dt, rest: float, weight: float):
    """줄마다 이어진 덩어리 몇 개를 맡긴다. 순서를 지키고 겹치지 않는다. 남기는 덩어리에도 벌점을 준다."""
    from amp.lyrics import ctc, mms

    P = phrases(act, dt, rest)
    lines: list[tuple[int, int]] = []
    for i, u in enumerate(units):
        if lines and units[lines[-1][0]].line == u.line:
            lines[-1] = (lines[-1][0], i + 1)
        else:
            lines.append((i, i + 1))
    n, m = len(lines), len(P)
    if n < 2 or m < 2:
        return ctc.align(logp, units, dt=dt, star=mms.STAR, blank=mms.BLANK, active=act)[0]
    size = np.array([b - a for a, b in P], float)
    per = size.sum() / len(units)
    lp = ctc.apply_activity(logp, act, mms.BLANK, mms.STAR)

    def worth(i: int, a: int, b: int) -> float:
        us = units[lines[i][0]:lines[i][1]]
        seq = [mms.STAR, *(t for u in us for t in (u.tokens or (mms.STAR,))), mms.STAR]
        w = lp[P[a][0]:P[b - 1][1]]
        try:
            path = ctc.viterbi(w, np.asarray(seq, np.int64), mms.BLANK)
        except ctc.AlignmentFailed:
            return -1e6
        ext = np.full(2 * len(seq) + 1, mms.BLANK)
        ext[1::2] = seq
        got = w[np.arange(len(w)), ext[path]]
        return float(got.sum()) / len(us) - weight * abs(np.log(size[a:b].sum() / (per * len(us)))) * 3

    best = np.full((n + 1, m + 1), -np.inf)
    best[0] = -weight * np.concatenate([[0], np.cumsum(size)]) / per
    back = {}
    for i in range(n):
        for b in range(1, m + 1):
            c = [(best[i, a] + worth(i, a, b), a) for a in range(max(0, b - 6), b) if best[i, a] > -1e8]
            stay = best[i + 1, b - 1] - weight * size[b - 1] / per
            v, a = max(c, default=(-np.inf, -1))
            best[i + 1, b], back[i + 1, b] = (v, a) if v >= stay else (stay, -1)
    i, b, spans = n, m, []
    while i:
        a = back.get((i, b), -2)
        if a == -2:
            return ctc.align(logp, units, dt=dt, star=mms.STAR, blank=mms.BLANK, active=act)[0]
        if a == -1:
            b -= 1
            continue
        spans.append((*lines[i - 1], P[a][0] * dt, P[b - 1][1] * dt))
        i, b = i - 1, a
    return ctc.align_windows(logp, units, spans[::-1], dt=dt, star=mms.STAR, blank=mms.BLANK, active=act)[0]


def place(row: dict, how: str, opt: dict) -> dict[str, tuple[float, float]]:
    """음절 id → (시작, 끝), 원곡 시각."""
    from amp.lyrics import ctc, mms

    logp, rms, dt = row["logp"].astype(np.float32), row["rms_db"].astype(np.float64), row["dt"]
    act = ctc.activity_mask(rms)
    units = units_of(row, "발음" in how)
    if "닮은" in how:
        logp = ctc.alike(logp, [[mms.LABEL_INDEX[c] for c in g] for g in ctc.ALIKE])
    if "남김" in how:
        logp = logp.copy()
        logp[act[: len(logp)], mms.STAR] -= opt["left"]
        logp[act[: len(logp)], mms.BLANK] -= opt["left"] * opt.get("blank", 0.0)
    res = by_phrase(logp, units, act, dt, opt["rest"], opt["weight"]) if "구절" in how else ctc.align(logp, units, dt=dt, star=mms.STAR, blank=mms.BLANK, active=act)[0]
    if "길이" in how:
        at = by_length(logp, units, act, dt, rms, opt["weight"], opt["spread"], opt.get("rise", 0.0), opt["eps"])
        moved = [ctc.UnitResult(r.syllable_id, at.get(r.syllable_id, r.start), 0, 0, "", "", 0) for r in res]
        det = {r.syllable_id: r.detected_end - r.start for r in res}
        moved = [ctc.UnitResult(r.syllable_id, r.start, 0, 0, "", "", min(r.start + det[r.syllable_id], moved[k + 1].start if k + 1 < len(moved) else 1e9)) for k, r in enumerate(moved)]
        res = ctc._infer_ends(moved, act, dt, None, len(logp) * dt)  # noqa: SLF001
    lead = 0.0 if "없음" in how else LEAD
    return {r.syllable_id: (max(row["zero"], r.start + row["zero"] - lead), r.end + row["zero"] - lead) for r in res}


BASE = {"weight": 0.3, "spread": 0.5, "eps": 1e-2}  # 개발 자료에서 48가지 가운데 가장 나은 것
WAYS = {"지금": {}, "앞당김 없음": {}, "발음대로": {}, "닮은 소리": {}, "길이": BASE, "길이+소리": {**BASE, "rise": 1.0}, "발음대로+닮은 소리+길이": BASE,
        "구절": {"rest": 0.7, "weight": 0.0}, "남김 벌점": {"left": 2.0, "blank": 0.0}}


def job(x):
    row, how, opt = x
    try:
        return place(row, how, opt)
    except Exception as e:  # noqa: BLE001 - 실패도 분모에 남긴다
        return {"!": str(e)}


def table(E: list[tuple[float | None, float | None]]) -> dict:
    s, e = (np.array([np.inf if x[k] is None else abs(x[k]) for x in E]) for k in (0, 1))
    f = s[np.isfinite(s)]
    return {"n": len(s), "missing": int((~np.isfinite(s)).sum()), "in50": int((s <= .05).sum()), "in100": int((s <= .1).sum()), "over1s": int((f > 1).sum()), "end100": int((e <= .1).sum()),
            "p95_s": round(float(np.quantile(f, .95)), 3) if len(f) else None}


def score(rows: list[dict], outs: list[dict]) -> dict:
    E: dict[str, list] = {}
    for row, got in zip(rows, outs):
        for k, (t0, last, t1) in row["true"].items():
            E.setdefault(row["lang"], []).append((None if k not in got else got[k][0] - t0, None if last not in got else got[last][1] - t1))
    return {lang: table(x) for lang, x in sorted(E.items())}


def verdict(base: dict, cand: dict, independent: bool, lang: str = "ko") -> list[str]:
    """기본값이 될 수 없는 까닭들. 비어 있으면 채택할 수 있다. 분모에는 못 찾은 음절도 들어 있다.

    한국어: 1초 초과 비율이 상대 25% 넘게 줄고 시작 ±100ms가 5%p 넘게 올라야 한다. 다른 언어의 시작 ±100ms와 모든 언어의 끝 ±100ms는 2%p 넘게 내리면 안 된다."""
    why = [] if independent else ["독립 자료가 아님"]
    rate = lambda t, k: t[k] / t["n"]  # noqa: E731
    b, c = base[lang], cand[lang]
    late = lambda t: (t["over1s"] + t["missing"]) / t["n"]  # noqa: E731 - 못 찾은 음절로 바꿔 줄일 수 없다
    if b["n"] != c["n"]:
        why.append("분모가 다름")
    if late(b) == 0 or late(c) / late(b) > 0.75:
        why.append(f"1초 초과 {b['over1s']} → {c['over1s']}: 25% 감소에 못 미침")
    if rate(c, "in100") - rate(b, "in100") < 0.05:
        why.append(f"±100ms {b['in100']} → {c['in100']}: 5%p 향상에 못 미침")
    for k in (x for x in base if isinstance(base[x], dict)):
        if k != lang and rate(cand[k], "in100") - rate(base[k], "in100") < -0.02:
            why.append(f"{k} ±100ms가 2%p 넘게 내림")
        if rate(cand[k], "end100") - rate(base[k], "end100") < -0.02:
            why.append(f"{k} 끝 ±100ms가 2%p 넘게 내림")
    return why


def compare(rows: list[dict], ways: dict[str, dict], jobs: int = 3) -> dict:
    with ProcessPoolExecutor(jobs) as ex:
        flat = list(ex.map(job, [(r, w.split("#")[0], o) for w, o in ways.items() for r in rows], chunksize=4))
    n = len(rows)
    return {w: score(rows, flat[i * n:(i + 1) * n]) | {"실패": sum("!" in x for x in flat[i * n:(i + 1) * n])} for i, w in enumerate(ways)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("work", type=Path)
    d.add_argument("--split", required=True)
    d.add_argument("--models", type=Path, required=True)
    d.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("run")
    r.add_argument("folder", type=Path)
    r.add_argument("--splits", required=True)
    r.add_argument("--only", default="")
    r.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.cmd == "dump":
        return dump(a)
    ways = {k: v for k, v in WAYS.items() if not a.only or k in a.only.split(",")}
    res = {}
    for s in a.splits.split(","):
        rows = pickle.loads((a.folder / f"{s}.pkl").read_bytes())
        same = score(rows, [x["app"] for x in rows])
        res[s] = {"앱이 낸 값": same, **compare(rows, ways)}
        for w in ways:
            res[s][w]["기본값이 될 수 없는 까닭"] = verdict(same, res[s][w], independent=False) if w != "지금" else []
        for w, t in res[s].items():
            print(s, w, {k: (f"±50 {x['in50']} ±100 {x['in100']} 끝 {x['end100']} >1s {x['over1s']} /{x['n']}" if isinstance(x, dict) else x) for k, x in t.items()}, flush=True)
    if a.out:
        a.out.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
