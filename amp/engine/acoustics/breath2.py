"""호흡 검출 v2 (v0.7.2): 반주가 남은 보컬에서도 숨을 찾는다. numpy·scipy만 쓴다.

v1(breath.py)이 반주 -30dB에서 숨을 모두 놓친 이유 (v0.7.2에서 재현)
- pYIN이 반주의 음정을 노래로 보고 쉬는 구간의 88~100%를 '유성'으로 판정했다
- 무음 기준이 곡 전체 음량의 10% 백분위 + 6dB 하나라서, 반주만큼 올라간 기준이 숨소리를 덮었다
- 전 대역 평탄도는 저음 반주 하나로 0.14 → 0.01이 됐다

방법
1. 0.5~15kHz를 8개 대역으로 나눠, 대역마다 '잡음 같은 세기'(주파수 칸들의 30% 백분위)를 잰다. 음정이 있는 반주·배음은 칸 몇 개에만
   모여 있어 이 값을 거의 올리지 않는다
2. 노래가 나는 프레임: pYIN 유성이면서 둘레 노래 크기보다 18dB 넘게 작지 않은 것만. 작은 반주 음정은 노래로 보지 않는다
3. 대역별 잡음 바닥: 노래가 없는 프레임만으로, 왼쪽 창과 오른쪽 창의 낮은 백분위 가운데 큰 쪽. 바닥이 서서히 오르내려도 따라가고,
   앞뒤가 조용한 '솟은 곳'(숨)은 바닥에 들어가지 않는다
4. 바닥보다 솟은 프레임을 사건으로 묶고, 길이·대역 모양·커지는 속도·앞뒤 노래와의 거리로 나눈다
   - breath_candidate 호흡 후보 · unvoiced 무성 자음 · noise_candidate 잡음(타악기·심벌·효과음 등) · unknown 모름
점수는 규칙을 얼마나 넉넉히 만족하는지(0~1)이며 확률이 아니다 (보정한 적이 없다).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

VERSION = "2"
SR = 32000
HOP = 320
FRAME_RATE = 100.0
WIN = 1600  # 50ms: 화음 반주의 배음 사이 빈칸이 보일 만큼 잘게
BIN_QUANTILE = 0.3  # 대역 안 주파수 칸의 이 백분위를 잡음 세기로 본다 (배음이 있는 칸은 위쪽에 몰린다)
EDGES = (500, 1000, 1600, 2400, 3400, 4800, 6800, 10000, 15000)
CORE = slice(1, 6)  # 1~6.8kHz
KINDS = ("breath_candidate", "unvoiced", "noise_candidate", "unknown")
KIND_LABELS = {"breath_candidate": "호흡 후보", "unvoiced": "무성 자음", "noise_candidate": "잡음 후보", "unknown": "모름"}


@dataclass(frozen=True)
class Breath2Settings:
    vocal_below_db: float = 18.0  # 둘레 노래 크기보다 이만큼 넘게 작은 유성 프레임은 노래로 보지 않는다
    side_window_s: float = 1.6
    wide_window_s: float = 4.0
    floor_quantile: float = 12.0
    rise_db: float = 4.5  # 바닥보다 이만큼 솟으면 사건 (중심 대역 평균)
    low_db: float = 2.5
    min_breath_s: float = 0.12
    max_breath_s: float = 1.3
    min_bands: int = 3
    band_db: float = 3.5
    attach_s: float = 0.03
    consonant_max_s: float = 0.19
    sibilant_db: float = 6.0
    min_peak_pos: float = 0.27  # 세기의 절반이 모이는 자리 (0 = 처음, 1 = 끝). 타악기·잔향은 앞에 몰린다
    min_rise_s: float = 0.03
    max_to_vocal_s: float = 2.0
    max_from_vocal_s: float = 0.8  # 뒤에 노래가 없어도 노래가 끝나고 이만큼 안이면 숨으로 본다 (마지막 날숨)
    hat_gap_s: float = 0.14

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Event:
    start: float
    end: float
    kind: str
    snr_db: float
    level_db: float
    bands: int
    tilt_db: float  # 고역(4.8k~) − 중역(1~3.4k) 세기 차이. 중역이 반주에 가려지면 아래 한계
    rise_s: float
    peak_pos: float
    to_next_s: float | None
    from_prev_s: float | None
    score: float
    reasons: tuple = ()

    def to_dict(self) -> dict:
        d = asdict(self)
        for k, v in d.items():
            if isinstance(v, (float, np.floating)):
                d[k] = round(float(v), 3)
        d["reasons"] = list(self.reasons)
        return d


@dataclass
class Result:
    events: list
    vocal: np.ndarray  # 노래가 나는 프레임
    floor_db: np.ndarray  # (프레임,) 중심 대역 잡음 바닥
    excess_db: np.ndarray  # (프레임,) 바닥보다 솟은 양
    settings: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """작업 프로세스 → 앱. 노래·바닥 수준 프레임은 [시작, 끝) 묶음으로."""
        quiet = ~self.vocal & (self.excess_db < Breath2Settings().low_db)
        return {"events": [e.to_dict() for e in self.events], "vocal": [list(r) for r in _runs(self.vocal)],
                "quiet": [list(r) for r in _runs(quiet)], "settings": self.settings}

    @property
    def breaths(self) -> list:
        return [e for e in self.events if e.kind == "breath_candidate"]


def _runs(mask):
    d = np.diff(np.r_[0, np.asarray(mask, dtype=np.int8), 0])
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def _resample(y: np.ndarray, sr: int) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    if sr == SR:
        return y
    import librosa

    return librosa.resample(y, orig_sr=sr, target_sr=SR, res_type="soxr_hq").astype(np.float32)


def band_levels(y: np.ndarray, sr: int, n: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(대역별 잡음 같은 세기 dB [대역, 프레임], 전체 음량 dB [프레임]). 프레임 i = i/100초 중심."""
    x = _resample(y, sr)
    total = 1 + len(x) // HOP
    p = np.pad(x, (WIN // 2, WIN // 2 + HOP))
    fr = np.lib.stride_tricks.sliding_window_view(p, WIN)[::HOP][:total]
    w = np.hanning(WIN).astype(np.float32)
    freqs = np.fft.rfftfreq(WIN, 1 / SR)
    sel = [np.flatnonzero((freqs >= a) & (freqs < b)) for a, b in zip(EDGES, EDGES[1:])]
    out = np.zeros((len(sel), total), dtype=np.float64)
    lev = np.zeros(total)
    scale = 2.0 / float(np.sum(w ** 2)) / WIN * (WIN / 2)
    for a in range(0, total, 2048):
        X = np.abs(np.fft.rfft(fr[a:a + 2048] * w, axis=1)) ** 2 * scale
        for k, s in enumerate(sel):
            j = int(BIN_QUANTILE * len(s))
            out[k, a:a + 2048] = np.partition(X[:, s], j, axis=1)[:, j] * len(s) / -np.log(1 - BIN_QUANTILE)  # 지수 분포의 백분위 → 평균
        lev[a:a + 2048] = np.mean(fr[a:a + 2048].astype(np.float64) ** 2, axis=1)
    k = np.ones(3) / 3
    out = np.apply_along_axis(lambda v: np.convolve(v, k, "same"), 1, out)
    n = total if n is None else n
    fit = lambda v, fill: v[..., :n] if v.shape[-1] >= n else np.concatenate([v, np.full((*v.shape[:-1], n - v.shape[-1]), fill)], -1)
    return fit(10 * np.log10(out + 1e-12), -120.0), fit(10 * np.log10(lev + 1e-12), -120.0)


def vocal_activity(f0: np.ndarray, level_db: np.ndarray, st: Breath2Settings) -> np.ndarray:
    from scipy.ndimage import percentile_filter

    v = np.isfinite(f0)
    if not v.any():
        return np.zeros(len(f0), dtype=bool)
    ref_all = float(np.percentile(level_db[v], 80))
    x = np.where(v, level_db, -200.0)[::10]  # 0.1초마다
    loc = percentile_filter(x, 90, size=101, mode="nearest")  # 앞뒤 5초에서 큰 유성 크기
    loc = np.interp(np.arange(len(f0)), np.arange(len(x)) * 10, loc)
    ref = np.maximum(loc, ref_all - 20.0)
    act = v & (level_db > ref - st.vocal_below_db)
    for a, b in _runs(~act):  # 짧은 빈칸(40ms 이하)은 노래로 잇는다
        if b - a <= 4 and a > 0 and b < len(act):
            act[a:b] = True
    for a, b in _runs(act):  # 한순간만 노래인 프레임은 버린다
        if b - a < 5:
            act[a:b] = False
    return act


def _side_quantile(x: np.ndarray, free: np.ndarray, lo: int, hi: int, q: float, min_free: int) -> np.ndarray:
    """각 위치 i에서 창 [i+lo, i+hi) 안의 노래 아닌 값들의 q 백분위. 노래 아닌 값이 min_free개보다 적으면 inf."""
    m, size = len(x), hi - lo
    v = np.where(free, x, np.inf)
    pad = np.full(size, np.inf)
    w = np.lib.stride_tricks.sliding_window_view(np.r_[pad, v, pad], size)[size + lo: size + lo + m]
    srt = np.sort(w, axis=1)
    nf = np.isfinite(srt).sum(1)
    k = np.minimum((nf * q / 100).astype(int), np.maximum(nf - 1, 0))
    out = srt[np.arange(m), k]
    out[nf < min_free] = np.inf
    return out


def noise_floor(levels: np.ndarray, vocal: np.ndarray, st: Breath2Settings) -> np.ndarray:
    """대역별 잡음 바닥 dB. 노래 프레임은 빼고, 왼쪽·오른쪽 창의 낮은 백분위 가운데 큰 쪽.

    서서히 커지거나 작아지는 바닥은 한쪽 창의 최솟값이 지금 값과 같아 따라가고, 솟았다 내려오는 숨은 양쪽 모두 낮아 바닥에 들지 않는다."""
    n = levels.shape[1]
    near = np.convolve(vocal.astype(float), np.ones(3), "same") > 0  # 노래 바로 옆 프레임도 뺀다
    step, wstep = 2, 10
    idx, widx = np.arange(0, n, step), np.arange(0, n, wstep)
    w, ww = max(5, int(st.side_window_s * FRAME_RATE / step)), max(9, int(st.wide_window_s * FRAME_RATE / wstep))
    out = np.zeros_like(levels)
    for k in range(levels.shape[0]):
        x, free = levels[k, idx], ~near[idx]
        left = _side_quantile(x, free, -w, 1, st.floor_quantile, 5)
        right = _side_quantile(x, free, 0, w + 1, st.floor_quantile, 5)
        both = np.isfinite(left) & np.isfinite(right)
        fl = np.where(both, np.maximum(left, right), np.minimum(left, right))
        if not np.isfinite(fl).all():
            wide = np.interp(idx, widx, np.nan_to_num(_side_quantile(levels[k, widx], ~near[widx], -ww, ww + 1, st.floor_quantile, 3), posinf=1e9))
            fl = np.where(np.isfinite(fl), fl, np.where(wide < 1e8, wide, np.nan))
        ok = np.isfinite(fl)
        fl = np.interp(np.arange(len(fl)), np.flatnonzero(ok), fl[ok]) if ok.any() else np.full(len(fl), float(np.percentile(levels[k], 5)))
        out[k] = np.interp(np.arange(n), idx, fl)
    return out


def detect(y: np.ndarray, sr: int, f0_hz: np.ndarray, settings: Breath2Settings | None = None) -> Result:
    st = settings or Breath2Settings()
    f0 = np.asarray(f0_hz, dtype=np.float64)
    n = len(f0)
    lv, level = band_levels(y, sr, n)
    vocal = vocal_activity(f0, level, st)
    floor = noise_floor(lv, vocal, st)
    ex = lv - floor
    s = ex[CORE].mean(0)
    s = np.convolve(s, np.ones(3) / 3, "same")
    free = ~vocal
    events = []
    tl, masked = _tilt(lv, floor, ex, (1, 2, 3), (5, 6, 7))
    tl = np.convolve(tl, np.ones(3) / 3, "same")
    hi = s > st.rise_db
    for a, b in _runs(free & (s > st.low_db)):
        if not hi[a:b].any():
            continue
        for c, d in _split(tl, a, b, st):
            ev = _describe(lv, floor, ex, s, tl, masked, vocal, c, d, st)
            if ev is not None:
                events.append(ev)
    core_floor = 10 * np.log10(np.sum(10 ** (floor[CORE] / 10), 0))
    return Result(events, vocal, core_floor, s, st.to_dict())


def _tilt(lv, floor, ex, band_lo, band_hi) -> tuple[np.ndarray, np.ndarray]:
    """프레임별 (고역 − 중역 세기 차이의 아래 한계, 중역이 가려졌는지).

    바닥을 뺀 세기로 견준다. 중역이 바닥에 묻혀 있으면 중역 세기는 '바닥 이하'라고만 알 수 있으므로 바닥을 위 한계로 쓴다."""
    def sub(k):
        return np.maximum(10 ** (lv[k] / 10) - 10 ** (floor[k] / 10), 1e-13)

    hi = 10 * np.log10(np.mean([sub(k) for k in band_hi], 0))
    mid = np.mean([sub(k) for k in band_lo], 0)
    lim = np.mean([10 ** (floor[k] / 10) for k in band_lo], 0) * 0.7
    masked = np.mean([ex[k] for k in band_lo], 0) < 3.0
    return hi - 10 * np.log10(np.where(masked, np.maximum(mid, lim), mid)), masked


def _split(tl, a, b, st) -> list[tuple[int, int]]:
    """치찰음(고역만 솟음)과 숨(중역까지 솟음)이 붙어 있으면 나눈다."""
    sib = tl[a:b] > st.sibilant_db
    sib = np.convolve(sib.astype(float), np.ones(5) / 5, "same") > 0.5
    for c, d in _runs(sib):  # 숨 한가운데 하이햇이 한 번 친 것: 나누지 않는다
        if d - c <= st.hat_gap_s * FRAME_RATE and c >= 5 and len(sib) - d >= 5:
            sib[c:d] = False
    cuts = [a]
    for k in range(1, b - a):
        if sib[k] != sib[k - 1]:
            cuts.append(a + k)
    cuts.append(b)
    parts = [(c, d) for c, d in zip(cuts, cuts[1:]) if d - c >= 3]
    return parts or [(a, b)]


def _describe(lv, floor, ex, s, tl, masked, vocal, a, b, st) -> Event | None:
    peak = float(np.max(s[a:b]))
    if peak < st.rise_db:
        return None
    # 봉우리의 1/4 위인 곳까지로 다듬는다
    th = max(st.low_db, peak * 0.25)
    m = np.flatnonzero(s[a:b] >= th)
    a, b = a + int(m[0]), a + int(m[-1]) + 1
    if b - a < 4:
        return None
    dur = (b - a) / FRAME_RATE
    p = 10 ** (lv[:, a:b] / 10) - 10 ** (floor[:, a:b] / 10)
    p = np.maximum(p, 0)
    env = p[CORE].sum(0)
    env = np.convolve(env, np.ones(3) / 3, "same")
    pk = int(np.argmax(env))
    top = max(float(env[pk]), 1e-15)
    lo_i = np.flatnonzero(env[:pk + 1] <= 0.2 * top)
    hi_i = np.flatnonzero(env[:pk + 1] >= 0.8 * top)
    rise = (int(hi_i[0]) - (int(lo_i[-1]) if len(lo_i) else 0)) / FRAME_RATE if len(hi_i) else 0.0
    cum = np.cumsum(env) / max(env.sum(), 1e-15)
    pos = float(np.searchsorted(cum, 0.5)) / max(1, b - a)
    w = env / max(env.sum(), 1e-15)
    band = (ex[:, a:b] * w).sum(1)
    bands = int(np.sum(band[CORE] > st.band_db))
    tilt = float((tl[a:b] * w).sum())
    hidden = float((masked[a:b] * w).sum()) > 0.5
    nxt = np.flatnonzero(vocal[b:])
    prv = np.flatnonzero(vocal[:a])
    to_next = float(nxt[0]) / FRAME_RATE if len(nxt) else None
    from_prev = float(a - 1 - prv[-1]) / FRAME_RATE if len(prv) else None
    lev = float(10 * np.log10(np.percentile(np.sum(10 ** (lv[:, a:b] / 10), 0), 90) + 1e-15))
    snr = float((s[a:b] * w).sum())
    why = []
    kind = "breath_candidate"
    attached = to_next is not None and to_next <= st.attach_s
    after_voice = from_prev is not None and from_prev <= st.attach_s
    if dur < st.min_breath_s:
        kind = "unvoiced" if attached or after_voice else "noise_candidate"
        why.append(f"{dur * 1000:.0f}ms로 짧음")
    elif attached and dur <= st.consonant_max_s:
        kind = "unvoiced"
        why.append("노래 시작에 붙은 짧은 무성음")
    elif after_voice and dur <= st.consonant_max_s:
        kind = "unvoiced"
        why.append("노래 끝에 붙은 짧은 무성음·잔향")
    elif tilt > st.sibilant_db:
        kind = "unvoiced" if (attached or after_voice) else "noise_candidate"
        why.append(f"고역만 솟음 ({tilt:+.0f}dB): 치찰음·하이햇·심벌 쪽")
    elif dur > st.max_breath_s:
        kind = "unknown"
        why.append(f"{dur:.1f}초로 너무 긺")
    elif bands < (2 if hidden else st.min_bands):
        kind = "unknown"
        why.append(f"솟은 대역이 {bands}개뿐")
    elif rise < st.min_rise_s or pos < st.min_peak_pos:
        kind = "noise_candidate"
        why.append("갑자기 커졌다 줄어드는 모양 (타악기·잔향)")
    elif (to_next is None or to_next > st.max_to_vocal_s) and (from_prev is None or from_prev > st.max_from_vocal_s):
        kind = "unknown"
        why.append("앞뒤 가까이에 노래가 없음")
    g = lambda x, lo, hi: float(np.clip((x - lo) / (hi - lo), 0, 1))
    near = 1.0 if to_next is not None and to_next <= 0.6 else 0.5
    score = 0.35 * g(snr, 3, 15) + 0.2 * g(bands, 2, 5) + 0.15 * g(rise, 0.02, 0.12) + 0.15 * g(dur, 0.1, 0.3) + 0.15 * near
    if kind == "breath_candidate":
        why = [f"바닥보다 {snr:.0f}dB", f"대역 {bands}/5", f"{rise * 1000:.0f}ms 동안 커짐"]
    return Event(a / FRAME_RATE, b / FRAME_RATE, kind, snr, lev, bands, tilt, rise, pos, to_next, from_prev, score, tuple(why))
