"""가벼운 신호 특징 (numpy만 사용)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

NO_VOCALS_RATIO_DB = -25.0  # 보컬 에너지가 믹스보다 이만큼 이상 작으면 보컬이 없다고 본다
NO_VOCALS_ACTIVE = 0.03  # 보컬이 들리는 구간이 전체의 3% 미만이면 보컬이 없다고 본다


CHUNK = 400  # 한 번에 보는 토막 수 (20초). 60분 곡을 통째로 float64로 바꾸면 2.5GB를 쓰고 취소가 1.4초 늦었다 (v0.9.5)


def _energy(x: np.ndarray, check: Callable[[], None]) -> float:
    total, step = 0.0, 1 << 20
    for k in range(0, len(x), step):
        check()
        total += float(np.sum(x[k:k + step].astype(np.float64) ** 2))
    return total / max(1, len(x))


def _frame_rms(x: np.ndarray, sr: int, frame_s: float = 0.05, check: Callable[[], None] = lambda: None) -> np.ndarray:
    n = max(1, int(sr * frame_s))
    k = len(x) // n
    if k == 0:
        return np.array([float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))]) if len(x) else np.zeros(1)
    out = np.empty(k)
    for a in range(0, k, CHUNK):
        check()
        b = min(k, a + CHUNK)
        out[a:b] = np.sqrt((x[a * n:b * n].astype(np.float64).reshape(b - a, n) ** 2).mean(axis=1))
    return out


def vocal_presence(vocals: np.ndarray, mix: np.ndarray, sr: int, check: Callable[[], None] = lambda: None) -> dict:
    """분리된 보컬이 실제로 있는지 대략 판단한다. (모노 배열 입력) check: 조금씩 볼 때마다 부른다. 취소됐으면 예외를 던진다."""
    mix_e = _energy(mix, check)
    voc_e = _energy(vocals, check)
    ratio_db = 10 * np.log10((voc_e + 1e-12) / (mix_e + 1e-12))
    vr = _frame_rms(vocals, sr, check=check)
    mr = _frame_rms(mix, sr, check=check)
    ref = float(mr.max()) if mr.size else 0.0
    active = float(np.mean(vr > ref * 10 ** (-30 / 20))) if ref > 0 else 0.0
    present = ratio_db > NO_VOCALS_RATIO_DB and active >= NO_VOCALS_ACTIVE
    return {"ratio_db": round(float(ratio_db), 1), "active_fraction": round(active, 3), "present": bool(present)}
