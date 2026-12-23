"""원본 파형에서 피치를 다시 재는 정밀 측정 (v0.7.2). numpy·scipy만 쓴다 (PyTorch 없이, Lite 모드에서도).

왜 필요한가: pYIN은 64ms 창 안의 피치를 평균 낸다. 속도 r의 비브라토는 진폭이 sinc(r × 0.064)배로 줄어든다
(7.3Hz에서 0.68배, 실측 0.66배). 창을 512표본으로 줄이면 이론대로 늘어나는 것을 확인했다. 10센트 눈금도 더해진다.

방법 (곱셈 보정이 아니라 다시 잰다)
1. 피치 모델 곡선(어느 모델이든)을 안내로 쓴다: 배음 h의 위치를 h × f0(t)로 따라가며 기저대역으로 옮긴다(복소 복조)
2. 약 2.5주기(최소 20ms) Hann 창으로 이웃 배음을 걸러 낸다. 창이 짧아 비브라토 진폭이 거의 줄지 않는다
3. 배음마다 위상 변화 → 안내 곡선과의 주파수 차이. 배음의 신호 대 잡음비(배음 사이 빈 곳과 비교)로 가중해 합친다.
   다른 배음과 크게 어긋나는 배음(반주가 섞인 곳)은 가중을 줄인다
4. 고친 곡선을 새 안내로 삼아 3번 되풀이한다 (처음에는 낮은 배음만)
품질: 배음끼리 얼마나 일치하는지(센트)와 쓸 수 있는 배음 수. 품질이 낮은 프레임은 NaN으로 두고 안내 곡선 값을 지어내지 않는다.
무성 구간은 재지 않는다. 안내 곡선의 옥타브가 틀리면 그 옥타브를 따른다 (옥타브를 고치는 방법이 아니다).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

VERSION = "1"
SR = 16000
FRAME_RATE = 100.0
STEP = 40  # 복조 신호를 보는 간격 (2.5ms)
MAX_HARMONICS = 12
MIN_RUN_S = 0.12
AGREE_CENTS = 25.0  # 배음 사이 흩어짐이 이보다 크면 그 프레임은 쓰지 않는다
MIN_SNR_DB = 3.0


@dataclass
class Refined:
    f0_hz: np.ndarray  # 다시 잰 값. 잴 수 없으면 NaN
    spread_cents: np.ndarray  # 배음 사이 흩어짐 (작을수록 믿을 만함)
    harmonics: np.ndarray  # 쓴 배음 수
    frame_rate: float = FRAME_RATE


def _runs(mask):
    d = np.diff(np.r_[0, np.asarray(mask, dtype=np.int8), 0])
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def _smooth(x: np.ndarray, n: int) -> np.ndarray:
    if n <= 1 or len(x) < 3:
        return x
    w = np.hanning(n + 2)[1:-1]
    p = n // 2
    y = np.pad(x, (p, p), mode="edge")
    return np.convolve(y, w / w.sum(), "valid")[: len(x)]


def _demod(y: np.ndarray, phase: np.ndarray, mult: float, win: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """y·exp(−j·mult·phase)를 창으로 걸러 centers 표본 위치에서만 구한다."""
    from scipy.signal import oaconvolve

    z = oaconvolve(y * np.exp(-1j * mult * phase), win, mode="same")
    return z[centers]


def _refine_run(y: np.ndarray, guide: np.ndarray, first: int, iterations: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """이어진 유성 구간 하나. guide = 프레임 first부터의 f0 (모두 유효)."""
    hop = int(SR / FRAME_RATE)
    n = len(guide)
    f_med = float(np.median(guide))
    half = int(max(0.020, 2.5 / f_med) * SR / 2)
    pad = half + 2 * hop
    s0 = first * hop - pad
    s1 = (first + n - 1) * hop + pad + 1
    a, b = max(0, s0), min(len(y), s1)
    seg = np.zeros(s1 - s0)
    seg[a - s0:b - s0] = y[a:b]
    win = np.hanning(2 * half + 1)
    win /= win.sum()
    pos = np.arange(len(seg))
    fpos = pad + np.arange(n) * hop
    centers = np.arange(pad - STEP * 2, pad + (n - 1) * hop + STEP * 2 + 1, STEP)
    centers = centers[(centers >= 0) & (centers < len(seg))]
    curve = np.log2(_smooth(guide, 3))
    H = int(min(MAX_HARMONICS, 0.45 * SR // max(f_med * 1.06, 1.0)))
    H = max(H, 1)
    spread = np.full(n, np.nan)
    used = np.zeros(n)
    out = np.full(n, np.nan)
    for it in range(iterations):
        lf = np.interp(pos, fpos, curve)
        phase = 2 * np.pi * np.cumsum(2.0 ** lf) / SR
        hs = np.arange(1, min(H, 4 if it == 0 else H) + 1)
        Z = np.stack([_demod(seg, phase, h, win, centers) for h in hs])
        # 잡음: 배음 사이(h ± 0.5)의 세기
        N = np.stack([np.abs(_demod(seg, phase, h + 0.5, win, centers)) ** 2 for h in np.r_[0, hs]])
        noise = 0.5 * (N[:-1] + N[1:]) + 1e-16
        k = 9  # 약 20ms로 고르게
        kern = np.ones(k) / k
        noise = np.apply_along_axis(lambda v: np.convolve(v, kern, "same"), 1, noise)
        pw = np.abs(Z) ** 2
        snr = pw / noise
        dphi = np.angle(Z[:, 1:] * np.conj(Z[:, :-1]))
        t_mid = 0.5 * (centers[1:] + centers[:-1])
        f_here = 2.0 ** np.interp(t_mid, fpos, curve)
        dev_hz = dphi / (2 * np.pi * STEP / SR) / hs[:, None]  # 기본 주파수로 환산한 차이
        dev = 1200 * np.log2(np.maximum(f_here + dev_hz, 1.0) / f_here)
        s = np.minimum(snr[:, 1:], snr[:, :-1])
        w = np.clip(s - 10 ** (MIN_SNR_DB / 10), 0, 300.0) * hs[:, None] ** 2
        for _ in range(3):  # 어긋나는 배음 줄이기
            tot = w.sum(0) + 1e-12
            mean = (w * dev).sum(0) / tot
            r = np.abs(dev - mean)
            w = w * np.minimum(1.0, 15.0 / np.maximum(r, 1e-6))
        tot = w.sum(0)
        good = tot > 1e-6
        mean = np.where(good, (w * dev).sum(0) / np.maximum(tot, 1e-12), 0.0)
        sp = np.sqrt((w * (dev - mean) ** 2).sum(0) / np.maximum(tot, 1e-12))
        eff = tot ** 2 / np.maximum((w ** 2).sum(0), 1e-12)
        # 프레임(10ms)마다 앞뒤 5ms를 신뢰도로 가중해 합친다
        idx = np.round((t_mid - pad) / hop).astype(int)
        ok = (idx >= 0) & (idx < n)
        W = np.bincount(idx[ok], tot[ok], n)
        D = np.bincount(idx[ok], (tot * mean)[ok], n)
        Sp = np.bincount(idx[ok], (tot * sp)[ok], n)
        E = np.bincount(idx[ok], (tot * eff)[ok], n)
        have = W > 1e-6
        delta = np.where(have, D / np.maximum(W, 1e-12), 0.0)
        spread = np.where(have, Sp / np.maximum(W, 1e-12), np.nan)
        used = np.where(have, E / np.maximum(W, 1e-12), 0.0)
        limit = 120.0 if it == 0 else 60.0
        curve = curve + np.clip(delta, -limit, limit) / 1200.0
        out = np.where(have, 2.0 ** curve, np.nan)
        if it < iterations - 1:
            curve = _smooth(curve, 3)
    return out, spread, used


def refine(y16: np.ndarray, guide_hz: np.ndarray, iterations: int = 3, spans: list[tuple[float, float]] | None = None) -> Refined:
    """안내 곡선(100fps, 무성 NaN) → 파형에서 다시 잰 곡선. spans를 주면 그 시간(초) 둘레만 잰다 (나머지는 NaN)."""
    g = np.asarray(guide_hz, dtype=np.float64)
    n = len(g)
    y = np.asarray(y16, dtype=np.float64)
    want = np.isfinite(g) & (g > 0)
    if spans is not None:
        m = np.zeros(n, dtype=bool)
        for a, b in spans:
            m[max(0, int(a * FRAME_RATE) - 10):int(b * FRAME_RATE) + 11] = True
        want &= m
    # 이웃 프레임이 반음 넘게 뛰는 곳에서는 끊는다 (음 바뀜·옥타브 튐을 이어 복조하지 않게)
    with np.errstate(divide="ignore", invalid="ignore"):
        jump = np.r_[False, np.abs(1200 * np.log2(g[1:] / g[:-1])) > 150.0]
    f = np.full(n, np.nan)
    sp = np.full(n, np.nan)
    hh = np.zeros(n)
    for a, b in _runs(want):
        cuts = [a, *[i for i in range(a + 1, b) if jump[i]], b]
        for c, d in zip(cuts, cuts[1:]):
            if (d - c) / FRAME_RATE < MIN_RUN_S:
                continue
            f[c:d], sp[c:d], hh[c:d] = _refine_run(y, g[c:d], c, iterations)
    bad = ~(sp <= AGREE_CENTS)
    f[bad] = np.nan
    return Refined(f, sp, hh)
