"""성부 분리 파형의 채점기 (v0.7.5, 명세 6장). numpy·scipy만 쓴다. 규칙은 결과를 보기 전에 정했다 (docs/eval_v075/rules.md).

- 정답 성부와 추정 슬롯은 구간 전체에서 한 번만 일대일로 짝짓는다. 시간마다 다시 짝짓지 않으므로 중간에 뒤바뀌면 점수가 떨어진다
- 소리가 거의 없는 슬롯은 짝짓기 전에 뺀다. SI-SDR은 추정 음량을 보지 않아, 무음에 가까운 슬롯이 틀린 성부보다 높은 점수(0dB 근처)를 받을 수 있다
- 짝이 없거나 MISS_DB보다 낮은 성부는 '누락'이다. 누락을 FLOOR_DB로 넣은 평균과, 찾은 것만의 평균을 함께 낸다
- 너무 작은 참조는 빼고 그 수를 적는다. 혼합음과 참조가 같은 독창은 개선량을 내지 않는다
"""

from __future__ import annotations

import numpy as np

CAP_DB = 60.0  # SI-SDR을 이 안으로 자른다 (같은 파형이면 무한대가 된다)
SOUND_DB = -40.0  # 혼합음보다 이만큼 넘게 작으면 소리가 없는 것으로 본다 (추정·참조 모두)
ABS_DB = -70.0  # 절대 음량의 아래 한계, dBFS (RMS)
MISS_DB = -10.0  # 짝의 SI-SDR이 이보다 낮으면 누락
FLOOR_DB = -10.0  # 누락에 주는 값
EXTRA_DB = -25.0  # 짝이 없는 슬롯이 혼합음보다 이만큼 아래까지 소리 나면 초과(가짜 성부)
FRAME_S = 0.02
ON_DB, OFF_DB = -40.0, -50.0  # 참조가 소리 내는 프레임·쉬는 프레임 (그 성부의 큰 소리 기준)
DROP_DB = -15.0  # 참조가 소리 내는데 추정이 이만큼 넘게 작은 프레임은 '발성 누락'
SWAP_WIN_S, SWAP_HOP_S, SWAP_MARGIN_DB = 0.5, 0.25, 6.0
COPY_R = 0.95  # 두 슬롯의 상관이 이보다 높으면 같은 소리를 복제한 것
CLICK_RATIO, CLICK_DB = 3.0, -60.0


def db(power: float, ref: float = 1.0) -> float:
    return float(10 * np.log10(max(power, 1e-30) / max(ref, 1e-30)))


def si_sdr(e: np.ndarray, r: np.ndarray) -> float:
    """추정 e, 참조 r → dB. 참조가 0이면 NaN, 추정이 0이면 −CAP_DB."""
    e, r = np.asarray(e, np.float64), np.asarray(r, np.float64)
    e, r = e - e.mean(), r - r.mean()
    rr, ee = float(r @ r), float(e @ e)
    if rr <= 0:
        return float("nan")
    if ee <= 0:
        return -CAP_DB
    t = (float(e @ r) / rr) * r
    n = e - t
    return float(np.clip(db(float(t @ t), float(n @ n)), -CAP_DB, CAP_DB))


def _frames(x: np.ndarray, sr: int) -> np.ndarray:
    """20ms 프레임의 에너지."""
    h = int(round(FRAME_S * sr))
    n = len(x) // h
    return (np.asarray(x[: n * h], np.float64).reshape(n, h) ** 2).mean(1) if n else np.zeros(0)


def _shrink(m: np.ndarray, k: int = 3) -> np.ndarray:
    return np.convolve(m.astype(int), np.ones(2 * k + 1, int), mode="same") == 2 * k + 1 if len(m) > 2 * k else np.zeros(len(m), bool)


def _runs(m: np.ndarray) -> list[tuple[int, int]]:
    d = np.flatnonzero(np.diff(np.r_[False, m, False]))
    return [(int(a), int(b)) for a, b in zip(d[::2], d[1::2])]


def swaps(est: np.ndarray, refs: np.ndarray, pair: dict[int, int], on: np.ndarray, sr: int) -> list[dict]:
    """두 정답 성부가 함께 소리 내는 0.5초 창에서, 서로 바꿔 짝짓는 쪽이 6dB 넘게 맞는 자리. [{a, b, start, end}] 초."""
    w, h, f = int(SWAP_WIN_S * sr), int(SWAP_HOP_S * sr), int(round(FRAME_S * sr))
    L, out = refs.shape[1], []
    starts = np.arange(0, max(0, L - w) + 1, h)
    clip = lambda e, r: max(-30.0, min(30.0, si_sdr(e, r)))  # noqa: E731
    keys = sorted(pair)
    for x, a in enumerate(keys):
        for b in keys[x + 1:]:
            bad = np.zeros(len(starts), bool)
            for k, s in enumerate(starts):
                q = slice(s // f, max(s // f + 1, (s + w) // f))
                if on[a][q].mean() < 0.6 or on[b][q].mean() < 0.6:
                    continue
                z = slice(s, s + w)
                ea, eb, ra, rb = est[pair[a]][z], est[pair[b]][z], refs[a][z], refs[b][z]
                if min((ea.astype(np.float64) ** 2).mean(), (eb.astype(np.float64) ** 2).mean()) <= 1e-14:
                    continue
                bad[k] = clip(ea, rb) + clip(eb, ra) - clip(ea, ra) - clip(eb, rb) > SWAP_MARGIN_DB
            out += [{"a": a, "b": b, "start": float(starts[i] / sr), "end": float((starts[j - 1] + w) / sr)} for i, j in _runs(bad) if j - i >= 2]
    return out


def click(x: np.ndarray, at: int, sr: int) -> float:
    """이음매 표본의 튐. 앞뒤 50ms의 이웃 표본 차이(99.5백분위)에 대한 배수. 너무 작은 소리면 0."""
    k = int(0.05 * sr)
    if not 2 <= at < len(x) - 1:
        return 0.0
    d = np.abs(np.diff(np.asarray(x[max(0, at - k): at + k], np.float64)))
    i = at - 1 - max(0, at - k)
    if db(d[i] ** 2) < CLICK_DB:
        return 0.0
    return float(d[i] / (np.percentile(np.delete(d, i), 99.5) + 1e-12))


def score(est, refs, mix, sr: int, joints=()) -> dict:
    """est (S, L), refs (V, L), mix (L,). joints: 조각을 이어 붙인 표본 번호. 길이가 다르면 ValueError (길이를 맞춰 숨기지 않는다)."""
    from scipy.optimize import linear_sum_assignment

    mix = np.asarray(mix)
    est = np.asarray(est).reshape(-1, len(mix)) if np.size(est) else np.zeros((0, len(mix)))
    refs = np.asarray(refs).reshape(-1, len(mix)) if np.size(refs) else np.zeros((0, len(mix)))
    if not (np.isfinite(est).all() and np.isfinite(refs).all() and np.isfinite(mix).all()):
        raise ValueError("숫자가 아닌 값이 있습니다.")
    P = lambda x: float((np.asarray(x, np.float64) ** 2).mean()) if len(x) else 0.0  # noqa: E731
    pm = P(mix)
    loud = lambda x: db(P(x)) >= ABS_DB and db(P(x), pm) >= SOUND_DB  # noqa: E731
    good = [i for i in range(len(refs)) if loud(refs[i])]
    sounding = [j for j in range(len(est)) if loud(est[j])]
    M = np.array([[si_sdr(est[j], refs[i]) for j in sounding] for i in good]).reshape(len(good), len(sounding))
    ri, ej = linear_sum_assignment(-np.maximum(M, -30.0)) if M.size else ((), ())
    pair, value = {}, {}
    for a, b in zip(ri, ej):
        if M[a, b] >= MISS_DB:
            pair[good[a]], value[good[a]] = sounding[b], float(M[a, b])
    solo = len(good) == 1 and si_sdr(mix, refs[good[0]]) >= 30.0  # 혼합음이 곧 참조다. 잔여 반주가 있는 독창은 개선량을 낸다
    voices = []
    fm = _frames(mix, sr)
    fr = [_frames(r, sr) for r in refs]
    level = [np.percentile(x[x > 0], 95) if (x > 0).any() else 0.0 for x in fr]
    on = [x >= max(v * 10 ** (ON_DB / 10), 1e-9) if v > 0 else np.zeros(len(x), bool) for x, v in zip(fr, level)]
    for i in good:
        base = si_sdr(mix, refs[i])
        got = value.get(i)
        v = {"ref": i, "slot": pair.get(i), "si_sdr": got, "mix": base, "gain": None if solo else (FLOOR_DB if got is None else got) - base,
             "leak_db": None, "drop_n": 0, "drop_d": int(on[i].sum())}
        if got is None:
            v["drop_n"] = v["drop_d"]
        else:
            fe = _frames(est[pair[i]], sr)
            rest = _shrink(fr[i] < level[i] * 10 ** (OFF_DB / 10)) & (fm > pm * 1e-3)
            if rest.sum() * FRAME_S >= 0.2:
                v["leak_db"] = db(fe[rest].sum(), fm[rest].sum())
            v["drop_n"] = int((on[i] & (fe < fr[i] * 10 ** (DROP_DB / 10))).sum())
        voices.append(v)
    used = set(pair.values())
    extra = [j for j in sounding if j not in used and db(P(est[j]), pm) >= EXTRA_DB]
    copies = sum(abs(float(np.corrcoef(est[a], est[b])[0, 1])) >= COPY_R for x, a in enumerate(sounding) for b in sounding[x + 1:])
    clicks = [{"slot": j, "at": int(s), "ratio": round(click(est[j], int(s), sr), 2), "mix": round(click(mix, int(s), sr), 2)} for j in sounding for s in joints]
    return {"voices": voices, "refs": len(refs), "excluded": len(refs) - len(good), "sounding": len(sounding), "missed": len(good) - len(pair), "extra": len(extra),
            "extra_db": max((db(P(est[j]), pm) for j in sounding if j not in used), default=None), "copies": int(copies), "solo": bool(solo),
            "swaps": swaps(est, refs, pair, np.array(on), sr) if len(pair) > 1 else [], "clicks": [c for c in clicks if c["ratio"] >= CLICK_RATIO and c["mix"] < CLICK_RATIO],
            "joints": len(joints) * len(sounding), "residual_db": db(P(mix - est.sum(0)), pm) if pm > 0 and len(est) else None, "dur": len(mix) / sr}


def aggregate(rows: list[dict]) -> dict:
    vs = [v for r in rows for v in r["voices"]]
    got = [v["si_sdr"] for v in vs if v["si_sdr"] is not None]
    gain = [v["gain"] for v in vs if v["gain"] is not None]
    leak = [v["leak_db"] for v in vs if v["leak_db"] is not None]
    mean = lambda x: float(np.mean(x)) if len(x) else float("nan")  # noqa: E731
    d = sum(v["drop_d"] for v in vs)
    res = [r["residual_db"] for r in rows if r["residual_db"] is not None]
    return {"cases": len(rows), "voices": len(vs), "excluded": sum(r["excluded"] for r in rows), "missed": sum(r["missed"] for r in rows), "extra": sum(r["extra"] for r in rows),
            "copies": sum(r["copies"] for r in rows), "si_sdr_all": mean([FLOOR_DB if v["si_sdr"] is None else v["si_sdr"] for v in vs]), "si_sdr_found": mean(got),
            "mix": mean([v["mix"] for v in vs if v["gain"] is not None]), "gain": mean(gain), "worse": sum(g < 0 for g in gain), "gain_n": len(gain),
            "leak_db": float(np.median(leak)) if leak else float("nan"), "leak_n": len(leak), "drop": sum(v["drop_n"] for v in vs) / d if d else float("nan"),
            "swaps": sum(len(r["swaps"]) for r in rows), "swap_s": sum(s["end"] - s["start"] for r in rows for s in r["swaps"]),
            "clicks": sum(len(r["clicks"]) for r in rows), "joints": sum(r["joints"] for r in rows), "residual_db": float(np.median(res)) if res else float("nan")}


COLS = (("cases", "사례", 0), ("voices", "성부", 0), ("si_sdr_all", "SI-SDR (누락 포함)", 1), ("si_sdr_found", "SI-SDR (찾은 것만)", 1), ("mix", "혼합음", 1), ("gain", "개선량", 1),
        ("worse", "나빠진 성부", 0), ("missed", "누락", 0), ("extra", "초과", 0), ("excluded", "제외", 0), ("copies", "복제", 0), ("leak_db", "쉬는 동안 누설(중앙)", 1),
        ("drop", "발성 누락 비율", 3), ("swaps", "뒤바뀜", 0), ("swap_s", "뒤바뀜 초", 1), ("clicks", "이음매 클릭", 0), ("joints", "이음매", 0), ("residual_db", "합산 잔차(중앙)", 1))


def table(groups: list[tuple[str, list[dict]]]) -> str:
    cell = lambda v, d: "-" if v is None or v != v else f"{v:.{d}f}"  # noqa: E731
    lines = ["| 묶음 | " + " | ".join(n for _k, n, _d in COLS) + " |", "|" + "---|" * (len(COLS) + 1)]
    for name, rows in groups:
        if rows:
            a = aggregate(rows)
            lines.append(f"| {name} | " + " | ".join(cell(a[k], d) for k, _n, d in COLS) + " |")
    return "\n".join(lines)


def interval(groups: list[list[dict]], key: str = "gain", rounds: int = 2000) -> tuple[float, float]:
    """곡(사례)을 다시 뽑아 잰 95% 구간. 한 곡 안의 성부·프레임을 독립 표본으로 세지 않는다."""
    if len(groups) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(0)
    v = [aggregate([r for i in rng.integers(0, len(groups), len(groups)) for r in groups[i]])[key] for _ in range(rounds)]
    return tuple(float(x) for x in np.nanpercentile(v, [2.5, 97.5]))
