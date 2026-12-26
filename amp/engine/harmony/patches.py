"""이미 만든 분리 결과(S0)에서 30초 경계의 클릭만 좁게 고치는 계산 (v0.7.5.2). numpy·scipy만 쓴다.

S0의 파형은 '혼합음의 STFT × 마스크'다. 조각이 바뀌는 표본에서 마스크가 갑자기 달라져 파형이 튄다. 조각의 시작, 슬롯 번호, F0, 음표는 그대로 두고
튄 슬롯의 경계 앞뒤 몇 ms만 다시 쓴다.

- L1 mask: 경계 바로 앞과 바로 뒤에서 'S0 ÷ 혼합음'의 마스크를 하나씩 재고, 그 마스크를 경계 너머의 혼합음에 씌워 양쪽을 조금 늘린다. 늘린 두 소리는 같은 혼합음에
  마스크만 다른 것이라 위상이 같다. 더해서 1이 되는 가중치로 넘어간다. 모델을 다시 부르지 않는다
- L1 ar / step: 견줄 방식. 선형 예측으로 늘려 잇기 / 튄 높이를 경사로 나눠 없애기
- L2 aux: 경계를 가운데 둔 짧은 조각을 한 번 더 읽어 [b−reach, b+reach)를 그것으로 바꾼다. 슬롯은 파형이 가장 닮은 것으로 잇는다
- L3 aux + check: 앞쪽과 뒤쪽 S0에 따로 대응시켜 같은 답이 나오고 근거가 뚜렷할 때만 바꾼다. 아니면 보류한다
- S0 배열은 읽기만 한다. 고친 결과는 [from, to) 조각으로 돌려주고, 그 밖의 표본은 S0와 비트까지 같다
- 극성을 뒤집거나, 무음을 넣거나, 표본을 지우거나, 음량을 맞추지 않는다
- 고친 뒤 새 클릭·상쇄·고음 튐이 하나라도 있으면 그 조각을 버리고 S0를 둔다. 적용·보류·실패를 시각·슬롯·이유와 함께 남긴다
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np

from amp.engine.harmony import vespa as V

VERSION = "1"
MASK, AR, STEP, AUX, AUX_CHECKED = "mask", "ar", "step", "aux", "aux_checked"
METHODS = (MASK, AR, STEP, AUX, AUX_CHECKED)
APPLIED, HELD, FAILED, CLEAN = "applied", "held", "failed", "clean"
STATES = {APPLIED: "적용", HELD: "보류", FAILED: "실패", CLEAN: "튀지 않음"}
MAX_REACH_S = 0.1  # 경계에서 이보다 멀리는 고치지 않는다
CLICK_RATIO, CLICK_DB, CLICK_S = 3.0, -60.0, 0.05  # 평가기(voice_sep_score.click)와 같은 값
HOLE_DB, HOLE_S, QUIET_DB = 1.0, 0.005, -60.0  # 평가기(voice_join_eval.holes)와 같은 값
BURST_DB = 3.0  # 고친 자리의 8kHz 위 에너지가 S0와 앞뒤보다 이만큼 넘게 크면 버린다

W_MIX = "원본 보컬에도 같은 자리에 순간음이 있습니다"
W_EDGE = "경계 한쪽의 소리가 너무 짧습니다"
W_EMPTY = "경계 양쪽의 원본 보컬이 모두 쉬고 있어 이을 소리를 만들 수 없습니다"
W_CLICK = "고친 자리에 튐이 남거나 새로 생깁니다"
W_HOLE = "섞는 동안 소리가 줄어듭니다"
W_BURST = "고친 자리의 고음이 커집니다"
W_DIFFER = "보조 조각이 앞쪽과 뒤쪽에서 서로 다른 성부로 이어집니다"
W_WEAK = "보조 조각과 이을 근거가 약합니다 (유니즌·재진입·작은 소리)"
W_PHASE = "보조 조각의 위상·시간·음량이 맞지 않습니다"


@dataclass(frozen=True)
class Setting:
    method: str = MASK
    widths: tuple[int, ...] = (441, 220, 110)  # 섞는 폭, 44.1kHz 표본. 앞의 것부터 해 보고 검사에 걸리면 다음 것
    reach: int = 1024  # 경계에서 고치는 거리, 44.1kHz 표본
    frames: int = 8  # 마스크를 재는 프레임 수
    context: float = 2.0  # 보조 조각이 경계 앞뒤로 읽는 길이(초)

    def __post_init__(self) -> None:
        if self.method not in METHODS or not self.widths or not 0 < self.reach <= MAX_REACH_S * V.RATE or any(not 0 < w <= 2 * self.reach for w in self.widths):
            raise ValueError("국소 보정의 설정이 올바르지 않습니다.")

    def record(self) -> dict:
        return {"version": VERSION, **asdict(self), "widths": list(self.widths)}


@dataclass(frozen=True, eq=False)
class Patch:
    """슬롯 하나의 고친 조각 [start, start + len(y))."""

    slot: int
    at: int
    start: int
    y: np.ndarray
    before: np.ndarray  # 섞기 전 앞쪽 소리 (같은 구간). 검사와 평가에 쓴다
    after: np.ndarray
    mixes: tuple[tuple[int, int], ...]  # 섞은 구간 (시작, 끝)

    @property
    def end(self) -> int:
        return self.start + len(self.y)


@dataclass(frozen=True, eq=False)
class Aux:
    """경계를 가운데 둔 보조 조각. 표본 번호와 샘플레이트는 S0와 같다."""

    start: int
    y: np.ndarray  # (5, L)
    f0: np.ndarray  # (5, T) Hz, 0 = 무성
    times: np.ndarray  # (T,) S0와 같은 초


# --- 검사 -----------------------------------------------------------------------------------------


def db(p: float) -> float:
    return float(10 * np.log10(p + 1e-20))


def click(x: np.ndarray, at: int, sr: int) -> float:
    """표본 at의 튐. 앞뒤 50ms의 이웃 표본 차이(99.5백분위)에 대한 배수."""
    k = int(CLICK_S * sr)
    if not 2 <= at < len(x) - 1:
        return 0.0
    d = np.abs(np.diff(np.asarray(x[max(0, at - k): at + k], np.float64)))
    i = at - 1 - max(0, at - k)
    if db(d[i] ** 2) < CLICK_DB:
        return 0.0
    return float(d[i] / (np.percentile(np.delete(d, i), 99.5) + 1e-12))


def worst_click(x: np.ndarray, mix: np.ndarray, lo: int, hi: int, sr: int, n: int = 24) -> tuple[int, float]:
    """[lo, hi)에서 원본에는 없는 가장 큰 튐 (표본, 배수). 이웃 표본 차이가 큰 n곳을 본다."""
    lo, hi = max(2, lo), min(len(x) - 1, hi)
    if hi <= lo:
        return lo, 0.0
    d = np.abs(np.diff(np.asarray(x[lo - 1: hi], np.float64)))
    best = (lo, 0.0)
    for i in np.argsort(-d)[:n]:
        at = lo + int(i)
        r = click(x, at, sr)
        if r > best[1] and click(mix, at, sr) < CLICK_RATIO:
            best = (at, r)
    return best


def holes(p: Patch, sr: int) -> list[tuple[int, float]]:
    """섞은 구간과 그 둘레의 5ms마다, 섞은 소리가 섞기 전 두 소리 가운데 작은 쪽보다 1dB 넘게 작은 곳 (표본, dB). 1ms씩 옮겨 가며 본다."""
    h, hop, out = int(round(HOLE_S * sr)), max(1, sr // 1000), []
    for a, b in p.mixes:
        for t in range(max(0, a - p.start - h), min(len(p.y) - h, b - p.start) + 1, hop):
            q = slice(t, t + h)
            u, v, m = (db(float(np.square(z[q], dtype=np.float64).mean())) for z in (p.before, p.after, p.y))
            if min(u, v) > QUIET_DB and m < min(u, v) - HOLE_DB:
                out.append((p.start + t, round(m - min(u, v), 2)))
    return out


def high(x: np.ndarray, lo: int, hi: int, sr: int) -> float:
    """[lo, hi)의 256표본 창 가운데 8kHz 위 에너지가 가장 큰 값, dB."""
    lo, hi = max(0, lo), min(len(x), hi)
    if hi - lo < 256:
        return -200.0
    w = np.lib.stride_tricks.sliding_window_view(np.asarray(x[lo:hi], np.float64), 256)[::32]
    k = int(np.ceil(8000 * 256 / sr))
    return db(float((np.abs(np.fft.rfft(w * np.hanning(256)))[:, k:] ** 2).sum(1).max()) / 256)


def judge(p: Patch, x: np.ndarray, s0: np.ndarray, mix: np.ndarray, sr: int) -> str:
    """고친 파형 x (한 슬롯 전체)의 흠. 없으면 ''."""
    m = int(CLICK_S * sr)
    if not np.isfinite(p.y).all():
        return W_CLICK
    at, r = worst_click(x, mix, p.start - m, p.end + m, sr)
    if r >= CLICK_RATIO and (p.start <= at <= p.end or click(s0, at, sr) < CLICK_RATIO):
        return W_CLICK
    if holes(p, sr):
        return W_HOLE
    g = 128
    if high(x, p.start - g, p.end + g, sr) > max(high(s0, p.start - m, p.at, sr), high(s0, p.at, p.end + m, sr), CLICK_DB) + BURST_DB:
        return W_BURST
    return ""


# --- L1 -------------------------------------------------------------------------------------------


def fade(n: int) -> np.ndarray:
    """0에서 1로. 1에서 빼면 상대편의 가중치라 둘을 더하면 언제나 1이다."""
    return np.sin(np.pi / 2 * (np.arange(n) + 0.5) / n) ** 2


def _ramp(lo: int, hi: int, a: int, b: int) -> np.ndarray:
    """[lo, hi)에서 a까지 0, b부터 1."""
    w = np.zeros(hi - lo)
    w[a - lo: b - lo] = fade(b - a)
    w[b - lo:] = 1.0
    return w


def gain(slot: np.ndarray, mix: np.ndarray, starts: list[int], n: int) -> np.ndarray | None:
    """프레임 여러 개에서 잰 슬롯의 마스크 (n/2+1,), 0~1. 혼합음이 쉬면 None."""
    w = np.hanning(n + 1)[:n]
    S, X = (np.fft.rfft(np.stack([z[s:s + n] for s in starts]).astype(np.float64) * w, axis=1) for z in (slot, mix))
    p = (np.abs(X) ** 2).sum(0)
    if db(float(p.sum()) / (len(starts) * n * n / 4)) < QUIET_DB - 10:
        return None
    return np.clip((S * X.conj()).real.sum(0) / (p + 1e-6 * p.max() + 1e-20), 0.0, 1.0)


def shaped(g: np.ndarray, mix: np.ndarray, lo: int, hi: int, n: int) -> np.ndarray:
    """마스크 g를 [lo, hi)의 혼합음에 씌운 소리. 프레임이 [lo, hi)를 모두 덮게 앞뒤를 더 읽는다. 소리 밖은 0이다."""
    hop, w = n // 8, np.hanning(n + 1)[:n]
    a = lo - n
    b = a + n + -(-(hi - lo + n) // hop) * hop
    pad = np.zeros(b - a)
    s, e = max(0, a), min(len(mix), b)
    pad[s - a: e - a] = mix[s:e]
    out, norm = np.zeros(b - a), np.zeros(b - a)
    for t in range(0, b - a - n + 1, hop):
        out[t:t + n] += w * np.fft.irfft(np.fft.rfft(pad[t:t + n] * w) * g, n)
        norm[t:t + n] += w * w
    return out[n: n + hi - lo] / norm[n: n + hi - lo]


def _frame(left: int, right: int, guard: int) -> int:
    """경계 양쪽에 들어가는 창의 길이. 꼬리가 짧으면 줄인다. 512도 안 들어가면 0."""
    return next((n for n in (V.N_FFT, V.N_FFT // 2, V.N_FFT // 4) if min(left, right) >= n + guard), 0)


def _by_mask(x: np.ndarray, mix: np.ndarray, at: int, lo: int, hi: int, st: Setting, guard: int):
    n = _frame(at, len(x) - at, guard)
    if not n:
        return W_EDGE
    hop = V.HOP
    L = [s for s in (at - guard - n - k * hop for k in range(st.frames)) if s >= 0]
    R = [s for s in (at + guard + k * hop for k in range(st.frames)) if s + n <= len(x)]
    gl, gr = gain(x, mix, L, n), gain(x, mix, R, n)
    if gl is None and gr is None:
        return W_EMPTY
    gl, gr = gr if gl is None else gl, gl if gr is None else gr  # 한쪽이 쉬면 그쪽 마스크는 잴 수 없다. 소리가 있는 쪽의 것을 그대로 이어 쓴다
    before, after = shaped(gl, mix, lo, hi, n), shaped(gr, mix, lo, hi, n)
    u = fade(at - lo)  # 경계에 닿기 전에 S0에서 늘린 소리로 넘어가 둔다. 경계의 두 표본이 같은 계산에서 나온다
    before[: at - lo] += (1 - u) * (x[lo:at] - before[: at - lo])
    d = fade(hi - at)
    after[at - lo:] += d * (x[at:hi] - after[at - lo:])
    return before, after


def _burg(x: np.ndarray, order: int) -> np.ndarray:
    f, b, a = x[1:].copy(), x[:-1].copy(), np.array([1.0])
    for _ in range(order):
        k = -2.0 * np.dot(f, b) / (np.dot(f, f) + np.dot(b, b) + 1e-20)
        a = np.r_[a, 0.0] + k * np.r_[a, 0.0][::-1]
        f, b = (f + k * b)[1:], (b + k * f)[:-1]
    return a


def _extend(x: np.ndarray, n: int, order: int = 64) -> np.ndarray:
    from scipy.signal import lfilter, lfiltic

    a = _burg(x.astype(np.float64), min(order, len(x) // 3))
    return lfilter([1.0], a, np.zeros(n), zi=lfiltic([1.0], a, x[::-1][: len(a) - 1]))[0]


def _by_ar(x: np.ndarray, at: int, lo: int, hi: int):
    n = V.N_FFT
    if at < 512 or len(x) - at < 512:
        return W_EDGE
    before, after = x[lo:hi].astype(np.float64), x[lo:hi].astype(np.float64)
    before[at - lo:] = _extend(x[max(0, at - n): at], hi - at)
    after[: at - lo] = _extend(x[at: at + n][::-1], at - lo)[::-1]
    return before, after


def _step(x: np.ndarray, at: int, lo: int, hi: int) -> np.ndarray:
    """튄 높이(양쪽의 기울기로 짐작한 값과의 차이)를 둘로 나눠 앞뒤로 줄여 가며 더한다."""
    y = x[lo:hi].astype(np.float64)
    j = x[at] - x[at - 1] - (float(x[at - 1]) - x[at - 2] + float(x[at + 1]) - x[at]) / 2
    y[: at - lo] += j / 2 * fade(at - lo)
    y[at - lo:] -= j / 2 * fade(hi - at)[::-1]
    return y


# --- L2·L3 ----------------------------------------------------------------------------------------


def _similar(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = a.astype(np.float64), b.astype(np.float64)
    return a @ b.T / np.sqrt(np.outer((a * a).sum(1), (b * b).sum(1)) + 1e-30)


def _pair(q: np.ndarray) -> np.ndarray:
    from scipy.optimize import linear_sum_assignment

    return linear_sum_assignment(-q)[1]


def _pitch(fa: np.ndarray, fb: np.ndarray) -> np.ndarray:
    """(5, 5) 한쪽이라도 유성인 프레임 가운데 F0가 60센트 안으로 맞는 비율."""
    va, vb = fa > 0, fb > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        near = np.abs(1200 * np.log2(fa[:, None] / fb[None])) <= 60.0
    return (near & va[:, None] & vb[None]).sum(-1) / np.maximum((va[:, None] | vb[None]).sum(-1), 1)


def match(s0: np.ndarray, f0: np.ndarray, times: np.ndarray, aux: Aux, at: int, sr: int, mix: np.ndarray) -> tuple[np.ndarray, dict[int, str]]:
    """S0 슬롯 → 보조 슬롯, 그리고 L3가 건드리지 않을 슬롯과 이유."""
    e = aux.start + aux.y.shape[1]
    whole = _pair(_similar(s0[:, aux.start:e], aux.y))
    why: dict[int, str] = {}
    sides = []
    for a, b in ((aux.start, at), (at, e)):
        A, B = s0[:, a:b], aux.y[:, a - aux.start: b - aux.start]
        t = (aux.times >= a / sr) & (aux.times < b / sr)
        near = np.clip(np.searchsorted(times, aux.times[t]), 0, len(times) - 1)
        q = 0.6 * np.clip(_similar(A, B), 0, 1) + 0.4 * _pitch(f0[:, near], aux.f0[:, t])
        floor = float(np.square(mix[a:b], dtype=np.float64).mean()) * 10 ** -3.5 + 1e-12
        loud = [np.square(z, dtype=np.float64).mean(1) > floor for z in (A, B)]
        sides.append((_pair(q), q, loud, A, B))
    for k in range(len(s0)):
        (p, q, (la, lb), A, B), (p2, q2, (ra, rb), C, D) = sides
        if p[k] != p2[k]:
            why[k] = W_DIFFER
            continue
        j = p[k]
        weak = [not (l0[k] and l1[j]) or w[k, j] < 0.5 or w[k, j] - max(np.delete(w[k], j).max(), np.delete(w[:, j], k).max()) < 0.15 for w, (l0, l1) in ((q, (la, lb)), (q2, (ra, rb)))]
        if any(weak):
            why[k] = W_WEAK
        elif not all(_aligned(u[k], v[j]) for u, v in ((A, B), (C, D))):
            why[k] = W_PHASE
        else:
            whole[k] = j
    return whole, why


def _aligned(a: np.ndarray, b: np.ndarray, reach: int = 16) -> bool:
    """두 소리가 같은 극성·같은 표본에서 가장 닮았고 음량 차이가 6dB 안인가."""
    a, b = a.astype(np.float64), b.astype(np.float64)
    c = [float(np.dot(a[reach:-reach], b[reach + k: len(b) - reach + k])) for k in range(-reach, reach + 1)]
    return int(np.argmax(np.abs(c))) == reach and c[reach] > 0 and abs(db(float((a * a).mean())) - db(float((b * b).mean()))) <= 6.0


# --- 고치기 ---------------------------------------------------------------------------------------


def repair(s0: np.ndarray, mix: np.ndarray, bounds: list[int], sr: int, st: Setting, aux: Callable[[int], Aux] | None = None, f0: np.ndarray | None = None,
           times: np.ndarray | None = None) -> tuple[list[Patch], list[dict]]:
    """S0 (5, n)의 경계마다 튄 슬롯만 고친다 → (조각들, 기록). bounds: 조각이 바뀌는 표본. aux: 경계 → 보조 조각 (L2·L3)."""
    out, log = [], []
    scale = sr / V.RATE
    reach, guard = int(round(st.reach * scale)), 0 if sr == V.RATE else 64  # 샘플레이트를 바꾼 파형은 경계가 필터만큼 번져 있다
    for at in bounds:
        got: Aux | None = None
        for k in range(len(s0)):
            x = s0[k]
            r = max((click(x, at + d, sr) for d in (range(-3, 4) if guard else (0,))), default=0.0)
            row = {"at": int(at), "t": round(at / sr, 4), "slot": k, "ratio": round(r, 2), "state": CLEAN, "why": ""}
            log.append(row)
            if r < CLICK_RATIO:
                continue
            row["state"] = HELD
            if max(click(mix, at + d, sr) for d in range(-3, 4)) >= CLICK_RATIO:
                row["why"] = W_MIX
                continue
            lo, hi = max(0, at - reach), min(len(x), at + reach)
            if at - lo < 64 or hi - at < 64:
                row["why"] = W_EDGE
                continue
            if st.method in (AUX, AUX_CHECKED) and got is None:
                got = aux(at)
                pair, why = match(s0, f0, times, got, at, sr, mix)
            if st.method == AUX_CHECKED and k in why:
                row["why"] = why[k]
                continue
            for w in st.widths:
                p = _build(x, mix, at, lo, hi, max(2, int(round(w * scale))), st, guard, None if got is None else got.y[pair[k], lo - got.start: hi - got.start].astype(np.float64))
                if isinstance(p, str):
                    row["why"] = p
                    break
                p = Patch(k, at, lo, p[0].astype(np.float32), p[1], p[2], p[3])
                whole = x.copy()
                whole[lo:hi] = p.y
                bad = judge(p, whole, x, mix, sr)
                row.update(state=FAILED if bad else APPLIED, why=bad, width=w)
                if not bad:
                    row.update({"from": lo, "to": hi, "after": round(click(whole, at, sr), 2)})
                    out.append(p)
                    break
    return out, log


def _build(x, mix, at, lo, hi, w, st: Setting, guard: int, other):
    """(고친 소리, 섞기 전 앞쪽, 뒤쪽, 섞은 구간) 또는 못 하는 이유."""
    s = x[lo:hi].astype(np.float64)
    if st.method == STEP:
        return _step(x, at, lo, hi), s, s, ((lo, hi),)
    if other is not None:  # S0 → 보조 → S0
        w = min(w, at - lo, hi - at)
        g = _ramp(lo, hi, lo, lo + w) * (1 - _ramp(lo, hi, hi - w, hi))
        return s + g * (other - s), s, other, ((lo, lo + w), (hi - w, hi))
    got = _by_mask(x, mix, at, lo, hi, st, guard) if st.method == MASK else _by_ar(x, at, lo, hi)
    if isinstance(got, str):
        return got
    a, b = max(lo, at - w // 2), min(hi, at - w // 2 + w)
    g = _ramp(lo, hi, a, b)
    return got[0] + g * (got[1] - got[0]), *got, ((a, b),)


def applied(s0: np.ndarray, patches: list[Patch]) -> np.ndarray:
    """조각을 끼운 사본. S0는 그대로다."""
    y = s0.copy()
    for p in patches:
        y[p.slot, p.start: p.end] = p.y
    return y
