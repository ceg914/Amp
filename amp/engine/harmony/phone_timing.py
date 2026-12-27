"""음소 경계를 소리에서 재기 (v0.8.0). 재는 것은 하나다: 음절 첫머리의 무성 자음이 끝나고 성대가 울리기 시작한 자리.

- 5ms마다 30ms 창의 자기상관 봉우리(70~900Hz)를 보고 STRONG을 넘으면 유성으로 본다. 25ms보다 짧은 유성 토막은 무성으로 돌린다
- 음절 앞쪽(처음 60% 또는 120ms)에서 시작하는 가장 긴 무성 토막의 끝을 경계로 삼는다. 토막이 25ms보다 짧거나 소리가 없으면 정하지 않는다
- 유성 자음과 모음 사이, 받침과 음절 안쪽 자음은 재지 않는다: 개발 자료에서 유성 자음의 절반 이상이 50ms 넘게 틀렸고, 모음 뒤 무성 자음은
  50ms 안에 든 것이 56~75%였다 (docs/eval_v080/phonemes.md)
- 근거 값은 경계 뒤와 앞의 자기상관 차이다. 맞을 확률이 아니다. 여기서는 가사도 음절 시각도 고치지 않는다"""

from __future__ import annotations

from collections.abc import Callable
from math import gcd

import numpy as np

SR, HOP = 16000, 80
STEP = HOP / SR
WINDOW = int(0.030 * SR)
LOW, HIGH = 70.0, 900.0
STRONG = 0.85
MIN_VOICED, MIN_GAP = 5, 5  # 5ms 단위
BEFORE_S, PART, HEAD_S, AFTER_S = 0.05, 0.6, 0.12, 0.25
QUIET_DB = -70.0  # 파형의 최댓값에 견준 크기. 이보다 작기만 하면 자음이 아니라 빈 자리다


def to16(y: np.ndarray, sr: int) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR:
        from scipy.signal import resample_poly

        g = gcd(int(sr), SR)
        y = resample_poly(y, SR // g, int(sr) // g)
    top = float(np.abs(y).max()) if len(y) else 0.0
    return y / top if top > 0 else y


def voicing(y: np.ndarray, a: int, b: int) -> tuple[np.ndarray, np.ndarray]:
    """프레임 [a, b)의 (자기상관 봉우리, 크기 dB). 프레임 k의 가운데는 k×5ms."""
    lo, hi = int(SR // HIGH), int(SR // LOW)
    half, n = WINDOW // 2, max(0, b - a)
    ac, db = np.zeros(n), np.full(n, -120.0)
    i0 = a * HOP - half
    need = n * HOP + WINDOW + hi
    x = np.zeros(need)
    s, e = max(0, i0), min(len(y), i0 + need)
    if e > s:
        x[s - i0:e - i0] = y[s:e]
    for k in range(n):
        seg = x[k * HOP:k * HOP + WINDOW + hi]
        w = seg[:WINDOW]
        p = float(np.dot(w, w))
        db[k] = 10 * np.log10(p / WINDOW + 1e-12)
        if p < 1e-7 * WINDOW:
            continue
        c = np.correlate(seg, w, "valid")
        q = np.convolve(seg * seg, np.ones(WINDOW), "valid")
        ac[k] = float((c / np.sqrt(q * p + 1e-12))[lo:hi + 1].max())
    return ac, db


def _runs(m: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate([[0], m.astype(int), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True))


def onset(y: np.ndarray, start: float, end: float) -> tuple[float, float, str] | None:
    """y: to16을 거친 파형, 시각 0부터. [start, end)초 음절의 첫 무성 자음이 끝나는 자리 (시각, 근거 값, 설명). 못 찾으면 None."""
    a = max(0, int((start - BEFORE_S) / STEP))
    b = int(min(end, start + max(HEAD_S, PART * (end - start)) + AFTER_S) / STEP)
    ac, db = voicing(y, a, b)
    n = len(ac)
    if not n:
        return None
    ok = ac > STRONG
    for i, j in _runs(ok):
        if j - i < MIN_VOICED and j < n:
            ok[i:j] = False
    limit = (start + max(HEAD_S, PART * (end - start))) / STEP - a
    gaps = [(i, j) for i, j in _runs(~ok) if j - i >= MIN_GAP and j < n and i < limit and (a + j) * STEP > start - 0.01]
    if not gaps:
        return None
    i, j = max(gaps, key=lambda g: g[1] - g[0])
    if float(db[i:max(i + 1, j - WINDOW // 2 // HOP)].max()) < QUIET_DB:  # 끝의 프레임에는 이미 모음이 들어 있다
        return None
    score = float(ac[j:j + 10].mean() - ac[i:j].mean())
    return (a + j) * STEP, score, f"무성 {5 * (j - i)}ms 뒤에 성대가 울리기 시작합니다"


def measure(y: np.ndarray, sr: int, zero: float, spans: dict[str, tuple[float, float]], check: Callable[[], None] | None = None,
            tell: Callable[[float], None] | None = None) -> dict[str, tuple[float, float, str] | None]:
    """음절마다 경계를 잰다. zero: 파형의 첫 표본이 놓이는 원곡 시각(초). 음절의 시각도 원곡 시각이다."""
    x, out = to16(y, sr), {}
    for k, (sid, (a, b)) in enumerate(spans.items()):
        if check is not None:
            check()
        got = onset(x, a - zero, b - zero)
        out[sid] = None if got is None else (got[0] + zero, got[1], got[2])
        if tell is not None and k % 8 == 0:
            tell((k + 1) / len(spans))
    return out
