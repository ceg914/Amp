"""비브라토 정밀 분석 (v0.7.0 Feature D, 명세 7장). Qt 비의존, 피치 곡선을 바꾸지 않는다.

방법
1. 유성 구간마다 피치를 센트로 바꾸고, 큰 도약(50ms 안에 150센트 넘게)·옥타브 오류 근처를 빼서 조각으로 나눈다
2. 느린 흐름(2Hz 아래, 음높이가 서서히 이동하는 것)과 진동(3~9Hz 띠)을 영위상 필터로 나눈다
3. 진동의 극값(봉우리·골)을 차례로 찾는다. 이웃 극값 사이 = 반주기. 반주기마다 속도 = 1 / (2 × 반주기 시간),
   폭(봉우리-골 차이) = 봉우리 간 폭(peak-to-peak). 한쪽 진폭 = 봉우리 간 폭 / 2
4. 반주기 속도가 대역 안이고 봉우리 간 폭이 기준 이상인 반주기가 4개(2주기) 넘게 이어지면 비브라토 구간
5. 2주기가 안 되거나 주기가 불규칙하면(변동계수 0.35 초과) '불확실'. 폭이 너무 크거나(한쪽 150센트 초과)
   두 높이에 머물렀다 오가는 네모꼴이면(흔들림 RMS가 한쪽 진폭의 0.85배 넘음) '트릴 의심'

폭 정의: extent_cents = 한쪽 진폭(중심에서 위 또는 아래로 벗어난 양), extent_pp_cents = 봉우리 간 폭(최고 − 최저).
두 값을 모두 적는다 (기존 음표 속성 Vibrato.extent_cents도 한쪽 진폭이다).
대역(기본 3~9Hz)과 폭 기준은 설정으로 바꿀 수 있다. 정답 범위로 취급하지 않는다.

v0.7.2 (분석 v2, ``analyze``): 구간을 찾는 규칙은 위(v1, ``analyze_curve``)를 그대로 쓰고, 찾은 구간의 속도·폭만 원본 파형에서
다시 잰 곡선(refine.py)으로 잰다. pYIN은 64ms 창 평균 때문에 빠른 비브라토의 폭을 작게 준다(7.3Hz에서 0.68배).
- 폭: 봉우리·골마다 둘레를 포물선으로 맞춘 값과 양옆 극값을 이은 선의 차이 (중심이 움직여도 폭에 섞이지 않는다)
- 파형으로 잴 수 없으면(배음이 서로 맞지 않음 등) 모델 곡선으로 잰 값을 쓰고 measured_from = "curve"로 적는다
- 모델 곡선으로 잰 속도·폭(curve_rate_hz·curve_extent_cents)도 함께 남긴다
- 네모꼴 판정: 다시 잰 곡선에서 셋째 배수 성분 / 기본 성분이 크면 두 높이를 오가는 트릴로 본다
- v1이 '도약'으로 버리는 넓은 비브라토(한쪽 약 75센트 넘음)는 3주기 이상 고르게 이어질 때만 더 찾는다
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

ANALYSIS_VERSION = "2"


@dataclass(frozen=True)
class VibratoSettings:
    min_rate_hz: float = 3.0
    max_rate_hz: float = 9.0
    min_extent_pp_cents: float = 20.0  # 봉우리 간 폭 하한 (한쪽 10센트)
    min_cycles: float = 2.0
    max_period_cv: float = 0.35
    trill_extent_cents: float = 150.0  # 한쪽 진폭이 이보다 크면 트릴·음 바뀜 의심
    trill_squareness: float = 0.85  # 흔들림 RMS / (백분위 5~95 폭의 절반): 사인 0.72, 두 높이를 오가는 트릴(네모꼴)은 1에 가깝다
    jump_cents: float = 150.0  # 50ms 안에 이보다 크게 뛰면 그 근처는 비브라토로 보지 않는다
    min_run_s: float = 0.35
    wide_jump_cents: float = 320.0  # v2: 넓은 비브라토를 찾을 때의 도약 기준 (50ms)
    wide_min_cycles: float = 3.0
    wide_max_cv: float = 0.2
    square_ratio: float = 0.12  # v2: 셋째 배수 성분 / 기본 성분 (사인 0, 네모꼴 0.33. 20ms 창이 셋째 성분을 조금 줄인다)
    min_measured: float = 0.8  # v2: 구간에서 파형으로 잰 프레임이 이 비율보다 적으면 모델 곡선으로 잰다

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class VibratoSegment:
    start: float
    end: float
    rate_hz: float
    extent_cents: float  # 한쪽 진폭 평균
    extent_pp_cents: float  # 봉우리 간 폭 평균
    max_extent_cents: float  # 한쪽 진폭 최대
    center_midi: float  # 느린 흐름(중심) 평균
    regularity: float  # 1 − 반주기 길이 변동계수 (1에 가까울수록 고름)
    rate_slope_hz_per_s: float  # 속도 변화
    extent_slope_cents_per_s: float  # 폭 변화
    onset_delay_s: float | None  # 유성 구간(또는 음) 시작부터 비브라토 시작까지
    cycles: float
    status: str = "completed"  # completed / uncertain
    reason: str = ""
    cycle_times: list = field(default_factory=list)  # 반주기 가운데 시각
    cycle_rates: list = field(default_factory=list)
    cycle_extents: list = field(default_factory=list)  # 한쪽 진폭
    # v2: 무엇으로 쟀는지. waveform = 원본 파형, curve = 피치 모델 곡선. 이전(v1) 결과에는 이 값들이 없다
    measured_from: str = "curve"
    curve_rate_hz: float | None = None  # 같은 구간을 모델 곡선으로 잰 값
    curve_extent_cents: float | None = None
    spread_cents: float | None = None  # 파형 측정에서 배음 사이 흩어짐 (작을수록 믿을 만함)

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_dict(self) -> dict:
        d = asdict(self)
        d["duration"] = round(self.duration, 3)
        for k in ("start", "end", "rate_hz", "extent_cents", "extent_pp_cents", "max_extent_cents", "center_midi",
                  "regularity", "rate_slope_hz_per_s", "extent_slope_cents_per_s", "cycles"):
            d[k] = round(float(d[k]), 3)
        d["cycle_times"] = [round(float(x), 3) for x in self.cycle_times]
        d["cycle_rates"] = [round(float(x), 2) for x in self.cycle_rates]
        d["cycle_extents"] = [round(float(x), 1) for x in self.cycle_extents]
        for k in ("curve_rate_hz", "curve_extent_cents", "spread_cents"):
            d[k] = None if d[k] is None else round(float(d[k]), 2)
        return d


def _butter(order: int, lo: float | None, hi: float | None, fs: float):
    from scipy.signal import butter

    if lo and hi:
        return butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    if hi:
        return butter(order, hi, btype="lowpass", fs=fs, output="sos")
    return butter(order, lo, btype="highpass", fs=fs, output="sos")


def _filt(sos, x: np.ndarray) -> np.ndarray:
    from scipy.signal import sosfiltfilt

    pad = min(len(x) - 1, 3 * 12)
    return sosfiltfilt(sos, x, padlen=max(0, pad))


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.r_[0, np.asarray(mask, dtype=np.int8), 0])
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def _extrema(x: np.ndarray) -> list[int]:
    """번갈아 나오는 봉우리·골 위치 (평평한 곳은 가운데)."""
    d = np.sign(np.diff(x))
    for i in range(1, len(d)):  # 평평한 곳은 앞 기울기를 잇는다
        if d[i] == 0:
            d[i] = d[i - 1]
    idx = np.flatnonzero(np.diff(d) != 0) + 1
    return idx.tolist()


def _parabolic(x: np.ndarray, i: int) -> tuple[float, float]:
    if 0 < i < len(x) - 1:
        a, b, c = x[i - 1], x[i], x[i + 1]
        den = a - 2 * b + c
        if abs(den) > 1e-12:
            d = 0.5 * (a - c) / den
            return i + d, b - 0.25 * (a - c) * d
    return float(i), float(x[i])


def analyze_curve(f0_hz: np.ndarray, frame_rate: float = 100.0, start_time: float = 0.0,
                  settings: VibratoSettings | None = None, onsets: list[float] | None = None) -> list[VibratoSegment]:
    """f0 곡선(무성 NaN) → 비브라토 구간들. onsets(음 시작 시각들)를 주면 시작 지연을 그 음 시작부터 잰다."""
    st = settings or VibratoSettings()
    f0 = np.asarray(f0_hz, dtype=np.float64)
    fr = float(frame_rate)
    with np.errstate(divide="ignore", invalid="ignore"):
        cents = 1200.0 * np.log2(f0 / 440.0) + 6900.0
    ok = np.isfinite(cents)
    # 큰 도약 근처(앞뒤 60ms)는 뺀다: 음 바뀜·옥타브 오류·성부 교차
    jump = np.zeros(len(cents), dtype=bool)
    w = max(1, int(round(0.05 * fr)))
    for k in range(1, w + 1):
        dd = np.abs(cents[k:] - cents[:-k])
        big = np.where(np.isfinite(dd), dd > st.jump_cents, False)
        jump[k:] |= big
        jump[:-k] |= big
    jump = np.convolve(jump.astype(float), np.ones(2 * w + 1), mode="same") > 0
    usable = ok & ~jump
    out: list[VibratoSegment] = []
    band = _butter(2, st.min_rate_hz * 0.8, min(st.max_rate_hz * 1.2, 0.45 * fr), fr)
    slow = _butter(2, None, min(2.0, st.min_rate_hz * 0.6), fr)
    voiced_runs = runs(ok)
    for a, b in runs(usable):
        if (b - a) / fr < st.min_run_s:
            continue
        x = cents[a:b]
        trend = _filt(slow, x)
        osc = _filt(band, x - trend)
        ext = _extrema(osc)
        if len(ext) < 3:
            continue
        pos = [_parabolic(osc, i) for i in ext]
        half = []  # (가운데 프레임, 반주기 길이 프레임, 봉우리 간 폭)
        for (p0, v0), (p1, v1) in zip(pos, pos[1:]):
            dt = p1 - p0
            if dt <= 0:
                continue
            half.append(((p0 + p1) / 2.0, dt, abs(v1 - v0)))
        good = [(m, dt, pp) for m, dt, pp in half
                if st.min_rate_hz <= fr / (2 * dt) <= st.max_rate_hz and pp >= st.min_extent_pp_cents]
        # 조건을 만족하는 반주기가 이어지는 묶음
        groups, cur = [], []
        for h in half:
            if h in good and (not cur or abs(h[0] - cur[-1][0] - (cur[-1][1] + h[1]) / 2) < 0.75 * (cur[-1][1] + h[1])):
                cur.append(h)
            else:
                if cur:
                    groups.append(cur)
                cur = [h] if h in good else []
        if cur:
            groups.append(cur)
        for g in groups:
            cyc = len(g) / 2.0
            if cyc < 1.0:
                continue
            m = np.array([h[0] for h in g])
            dts = np.array([h[1] for h in g])
            pps = np.array([h[2] for h in g])
            rates = fr / (2 * dts)
            s_fr = m[0] - dts[0] / 2
            e_fr = m[-1] + dts[-1] / 2
            t_mid = start_time + (a + m) / fr
            cv = float(np.std(dts) / np.mean(dts)) if len(dts) > 1 else 1.0
            one = pps / 2.0
            seg_start = start_time + (a + s_fr) / fr
            seg_end = start_time + (a + e_fr) / fr
            status, reason = "completed", ""
            if cyc < st.min_cycles:
                status, reason = "uncertain", f"주기가 {cyc:.1f}개뿐입니다 (기준 {st.min_cycles:.0f}개)."
            elif cv > st.max_period_cv:
                status, reason = "uncertain", f"주기가 고르지 않습니다 (변동계수 {cv:.2f})."
            i0s, i1s = int(max(0, np.floor(s_fr))), int(min(len(x), np.ceil(e_fr)))
            raw = (x - trend)[i0s:i1s]
            half_range = 0.5 * float(np.percentile(raw, 95) - np.percentile(raw, 5)) if len(raw) else 0.0
            square = float(np.sqrt(np.mean((raw - raw.mean()) ** 2)) / max(half_range, 1e-9)) if len(raw) else 0.0
            if float(np.median(one)) > st.trill_extent_cents or square > st.trill_squareness:
                status, reason = "uncertain", "폭이 매우 크거나 두 높이를 오가는 모양이라 트릴·음 바뀜일 수 있습니다."
            rs = np.polyfit(t_mid, rates, 1)[0] if len(g) >= 4 else 0.0
            es = np.polyfit(t_mid, one, 1)[0] if len(g) >= 4 else 0.0
            i0, i1 = a + int(max(0, np.floor(s_fr))), a + int(min(len(x), np.ceil(e_fr)))
            center = float(np.mean(trend[i0 - a:i1 - a])) / 100.0
            run_start = next((ra for ra, rb in voiced_runs if ra <= i0 < rb), a)
            ref = start_time + run_start / fr
            if onsets:
                prev = [o for o in onsets if o <= seg_start + 1e-6]
                if prev:
                    ref = max(ref, prev[-1])
            out.append(VibratoSegment(
                seg_start, seg_end, float(np.mean(rates)), float(np.mean(one)), float(np.mean(pps)), float(np.max(one)),
                center, float(max(0.0, 1.0 - cv)), float(rs), float(es), max(0.0, seg_start - ref), cyc, status, reason,
                t_mid.tolist(), rates.tolist(), one.tolist()))
    return out


# --- v2: 원본 파형으로 폭 재기 -----------------------------------------------------------------------


def _cents(f0) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1200.0 * np.log2(np.asarray(f0, dtype=np.float64) / 440.0) + 6900.0


def _bridge(x: np.ndarray, max_gap: int = 3) -> np.ndarray:
    """짧은 빈칸(30ms 이하)만 잇는다. 재는 데만 쓰고 피치 결과로 저장하지 않는다."""
    ok = np.isfinite(x)
    if ok.all() or not ok.any():
        return x
    y = x.copy()
    i = np.arange(len(x))
    fill = np.interp(i, i[ok], x[ok])
    for a, b in runs(~ok):
        if b - a <= max_gap and a > 0 and b < len(x):
            y[a:b] = fill[a:b]
    return y


def measure(cents: np.ndarray, frame_rate: float, rate_hint: float) -> dict | None:
    """비브라토 구간의 센트 곡선(빈칸 없음)에서 봉우리·골을 찾아 속도와 폭을 잰다. 극값이 3개보다 적으면 None."""
    fr = float(frame_rate)
    x = np.asarray(cents, dtype=np.float64)
    if len(x) < 12 or not np.isfinite(x).all():
        return None
    period = fr / max(rate_hint, 1.0)
    band = _butter(2, max(0.5, rate_hint * 0.45), min(rate_hint * 2.2, 0.45 * fr), fr)
    osc = _filt(band, x - np.polyval(np.polyfit(np.arange(len(x)), x, 1), np.arange(len(x))))
    ext = _extrema(osc)
    ext = [i for i in ext if 0 < i < len(x) - 1]
    if len(ext) < 3:
        return None
    w = max(2, int(round(0.16 * period)))  # 극값 둘레 ±0.16주기를 포물선으로
    pk = []
    for i in ext:
        hi = osc[i] >= osc[max(0, i - 1)] and osc[i] >= osc[min(len(x) - 1, i + 1)]
        a, b = max(0, i - 2 * w), min(len(x), i + 2 * w + 1)
        j = a + int(np.argmax(x[a:b]) if hi else np.argmin(x[a:b])) if b - a > 2 else i
        j = i if abs(j - i) > w else j
        a, b = max(0, j - w), min(len(x), j + w + 1)
        if b - a < 4:
            pk.append((_parabolic(osc, i)[0], float(x[j])))
            continue
        u = np.arange(a, b) - j
        c2, c1, c0 = np.polyfit(u, x[a:b], 2)
        d = float(np.clip(-c1 / (2 * c2), -w, w)) if abs(c2) > 1e-9 and (c2 < 0) == hi else 0.0
        pk.append((_parabolic(osc, i)[0], float(c0 + c1 * d + c2 * d * d)))  # 시각은 걸러 낸 진동에서 (잡음에 덜 흔들림)
    while len(pk) >= 3:  # 너무 가까운 봉우리·골 짝은 잔물결: 함께 빼서 번갈아 나오는 순서를 지킨다
        dt = np.diff([p[0] for p in pk])
        k = int(np.argmin(dt))
        if dt[k] >= 0.35 * float(np.median(dt)) and dt[k] > 0:
            break
        pk = pk[1:] if k == 0 else pk[:-1] if k == len(dt) - 1 else pk[:k] + pk[k + 2:]
    if len(pk) < 3:
        return None
    t = np.array([p[0] for p in pk])
    v = np.array([p[1] for p in pk])
    dt = np.diff(t)
    # 이웃 극값을 이은 선과의 거리 = 그 자리의 봉우리 간 폭 (중심 이동이 상쇄된다)
    base = v[:-2] + (v[2:] - v[:-2]) * (t[1:-1] - t[:-2]) / (t[2:] - t[:-2])
    pp = np.abs(v[1:-1] - base)
    half = np.abs(np.diff(v))
    pp_all = np.r_[half[0], pp, half[-1]] if len(half) >= 2 else half
    rates = fr / (2 * dt)
    # 모양: 구간 전체에 기본 성분 + 2·3배 성분을 함께 맞춰 3배 성분 비율을 본다
    f1 = fr * (len(t) - 1) / (2 * (t[-1] - t[0]))
    n = np.arange(len(x))
    ratio3 = _third_ratio(x, t, n) if f1 * 3 < 0.45 * fr else 0.0
    return {"times": t, "values": v, "rates": rates, "pp": pp_all, "rate": float(f1), "pp_mean": float(np.mean(pp)), "third": ratio3,
            "cv": float(np.std(dt) / np.mean(dt)) if len(dt) > 1 else 1.0}


def _third_ratio(x: np.ndarray, t: np.ndarray, n: np.ndarray) -> float:
    """극값 위치로 정한 위상(반주기 = π)에 cos θ, sin θ, cos 3θ, sin 3θ를 맞춘 3배 성분 / 기본 성분."""
    a, b = int(np.ceil(t[0])), int(np.floor(t[-1]))
    if b - a < 12:
        return 0.0
    k = n[max(0, a):b + 1]
    th = np.interp(k, t, np.arange(len(t)) * np.pi)
    u = (k - k.mean()) / max(1.0, len(k) / 2)
    A = np.stack([np.ones(len(k)), u, u ** 2, np.cos(th), np.sin(th), np.cos(3 * th), np.sin(3 * th)], 1)
    c, *_ = np.linalg.lstsq(A, x[a:b + 1], rcond=None)
    return float(np.hypot(c[5], c[6]) / max(np.hypot(c[3], c[4]), 1e-9))


def _wide_candidates(f0, frame_rate, start_time, st, found) -> list[VibratoSegment]:
    from dataclasses import replace

    wide = replace(st, jump_cents=st.wide_jump_cents, min_cycles=st.wide_min_cycles, max_period_cv=st.wide_max_cv)
    out = []
    for s in analyze_curve(f0, frame_rate, start_time, wide):
        if s.status == "completed" and not any(min(s.end, o.end) > max(s.start, o.start) for o in found if o.status == "completed"):
            out.append(s)
    return out


def analyze(f0_hz: np.ndarray, y16: np.ndarray | None = None, frame_rate: float = 100.0, start_time: float = 0.0,
            settings: VibratoSettings | None = None, onsets: list[float] | None = None, refined=None) -> list[VibratoSegment]:
    """v2. y16(16kHz 소리, 곡 처음부터)이 있으면 찾은 구간의 속도·폭을 파형에서 다시 잰다. 없으면 모델 곡선으로 잰다."""
    from amp.engine.acoustics import refine as RF

    st = settings or VibratoSettings()
    f0 = np.asarray(f0_hz, dtype=np.float64)
    segs = analyze_curve(f0, frame_rate, start_time, st, onsets)
    # 넓은 비브라토는 파형으로 모양을 확인할 수 있을 때만 찾는다 (모델 곡선만으로는 온음 트릴과 가리기 어렵다)
    wide = _wide_candidates(f0, frame_rate, start_time, st, segs) if (y16 is not None or refined is not None) else []
    if wide:
        segs = sorted([s for s in segs if s.status == "completed" or not any(min(s.end, w.end) > max(s.start, w.start) for w in wide)] + wide,
                      key=lambda s: s.start)
    if y16 is not None and refined is None and segs:
        g = f0
        off = int(round(start_time * frame_rate))
        if off:
            g = np.r_[np.full(off, np.nan), f0]
        refined = RF.refine(y16, g, spans=[(s.start - 0.15, s.end + 0.15) for s in segs])
    fine = _cents(refined.f0_hz) if refined is not None else None
    coarse = _cents(f0)
    for s in segs:
        s.curve_rate_hz, s.curve_extent_cents = s.rate_hz, s.extent_cents
        got, src, spread = None, "curve", None
        i0, i1 = int(round(s.start * frame_rate)), int(round(s.end * frame_rate)) + 1
        if fine is not None:
            seg = fine[max(0, i0):i1]
            if len(seg) and np.isfinite(seg).mean() >= st.min_measured:
                got = _measure_span(fine, i0, i1, frame_rate, s.rate_hz)
                if got is not None:
                    src, spread = "waveform", float(np.nanmedian(refined.spread_cents[max(0, i0):i1]))
        if got is None:
            k0 = int(round(start_time * frame_rate))
            got = _measure_span(coarse, i0 - k0, i1 - k0, frame_rate, s.rate_hz)
            if got is not None:
                got["times"] = got["times"] + k0
        if got is None:
            continue
        pp, tt = got["pp"], got["times"] / frame_rate
        s.measured_from, s.spread_cents = src, spread
        s.rate_hz, s.extent_pp_cents = got["rate"], float(np.mean(pp))
        s.extent_cents, s.max_extent_cents = s.extent_pp_cents / 2, float(np.max(pp)) / 2
        s.regularity = float(max(0.0, 1.0 - got["cv"]))
        mid = 0.5 * (tt[1:] + tt[:-1])
        s.cycle_times, s.cycle_rates = mid.tolist(), got["rates"].tolist()
        s.cycle_extents = (0.25 * (pp[1:] + pp[:-1])).tolist()
        if len(mid) >= 4:
            s.rate_slope_hz_per_s = float(np.polyfit(mid, got["rates"], 1)[0])
            s.extent_slope_cents_per_s = float(np.polyfit(mid, s.cycle_extents, 1)[0])
        if src == "curve" and any(s is w for w in wide):
            s.status, s.reason = "uncertain", "폭이 넓은데 파형으로 확인하지 못했습니다 (트릴·음 바뀜일 수 있음)."
        if s.status == "completed" and (got["third"] > st.square_ratio or s.extent_cents > st.trill_extent_cents):
            s.status, s.reason = "uncertain", "두 높이를 오가는 모양이거나 폭이 매우 커 트릴·음 바뀜일 수 있습니다."
    return segs


def _measure_span(cents: np.ndarray, i0: int, i1: int, frame_rate: float, rate: float) -> dict | None:
    """[i0, i1) 안의 극값만 쓴다. 필터 가장자리를 피하려고 앞뒤로 빈칸이 나올 때까지 최대 한 주기를 더 붙여 본다."""
    pad = int(round(frame_rate / max(rate, 1.0)))
    x = _bridge(cents[max(0, i0 - pad):i1 + pad])
    off = max(0, i0 - pad)
    lo, hi = i0 - off, min(i1 - off, len(x))
    a, b = lo, hi
    while a > 0 and np.isfinite(x[a - 1]):
        a -= 1
    while b < len(x) and np.isfinite(x[b]):
        b += 1
    ok = np.isfinite(x[a:b])
    if not ok.all():  # 안쪽에 긴 빈칸: 가장 긴 조각
        best = max(runs(ok), key=lambda r: r[1] - r[0], default=None)
        if best is None or best[1] - best[0] < 0.6 * (hi - lo):
            return None
        a, b = a + best[0], a + best[1]
    m = measure(x[a:b], frame_rate, rate)
    if m is None:
        return None
    m["times"] = m["times"] + a + off
    keep = (m["times"] >= i0 - 1) & (m["times"] <= i1 + 1)
    if keep.sum() < 3:
        return None
    k0, k1 = np.flatnonzero(keep)[[0, -1]]
    m["times"], m["pp"] = m["times"][k0:k1 + 1], m["pp"][k0:k1 + 1]
    m["rates"] = m["rates"][k0:k1]
    dt = np.diff(m["times"])
    m["rate"] = float(frame_rate * len(dt) / (2 * dt.sum()))
    m["cv"] = float(np.std(dt) / np.mean(dt)) if len(dt) > 1 else 1.0
    return m


OVERLAP_SHARE = 0.2
OVERLAP_REASON = "두 목소리가 겹친 구간이라 한 사람의 비브라토가 아닐 수 있습니다."


def mark_overlaps(segments: list[VibratoSegment], overlaps: list[tuple[float, float]]) -> int:
    """다중 보컬 분석에서 두 성부가 함께 소리 낸 구간이 5분의 1을 넘는 비브라토는 '불확실'로 (지우거나 값을 바꾸지 않음). 바꾼 수.

    피치 모델은 한 번에 한 높이만 따라가므로, 겹친 구간에서는 두 목소리를 오가거나 맥놀이가 떨림처럼 보일 수 있다."""
    n = 0
    for s in segments:
        both = sum(max(0.0, min(s.end, b) - max(s.start, a)) for a, b in overlaps)
        if s.status == "completed" and both > OVERLAP_SHARE * max(1e-6, s.end - s.start):
            s.status, s.reason = "uncertain", OVERLAP_REASON
            n += 1
    return n


def summary(segments: list[VibratoSegment]) -> dict:
    ok = [s for s in segments if s.status == "completed"]
    if not ok:
        return {"segments": len(segments), "completed": 0}
    dur = np.array([s.duration for s in ok])
    w = dur / dur.sum()
    return {"segments": len(segments), "completed": len(ok), "total_s": round(float(dur.sum()), 2),
            "rate_hz": round(float(np.sum(w * [s.rate_hz for s in ok])), 2),
            "extent_cents": round(float(np.sum(w * [s.extent_cents for s in ok])), 1),
            "extent_pp_cents": round(float(np.sum(w * [s.extent_pp_cents for s in ok])), 1),
            "onset_delay_s_median": round(float(np.median([s.onset_delay_s for s in ok if s.onset_delay_s is not None]
                                                          or [0.0])), 3)}
