"""두 결과의 성부 대응 (v0.7.4). Qt 비의존.

성부 번호는 결과마다 다시 매겨지므로, 번호가 다르다고 다른 결과로 보지 않는다. 범위 전체에서 같은 음(기본 50센트 안)으로 겹치는
프레임 수가 가장 많아지는 일대일 대응을 하나 고른다. 프레임마다 다시 짝지으면 성부가 뒤바뀐 것이 숨겨지므로 하지 않는다.
재분석 반영(edits.apply_result)·결과 비교(compare)·평가에서 함께 쓴다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TOL_CENTS = 50.0
MIN_SHARE = 0.3  # 짧은 쪽 유성 프레임의 이만큼은 겹쳐야 같은 성부로 본다
MIN_FRAMES = 10


@dataclass(frozen=True)
class Pair:
    a: int
    b: int
    frames: int  # 같은 음으로 겹친 프레임
    share: float  # 두 성부 중 유성 프레임이 적은 쪽에서 겹친 비율


def cents(f: np.ndarray) -> np.ndarray:
    """Hz → MIDI 센트. 무성은 NaN."""
    f = np.asarray(f, dtype=np.float64)
    out = np.full(f.shape, np.nan)
    ok = np.isfinite(f) & (f > 0)
    out[ok] = 6900.0 + 1200.0 * np.log2(f[ok] / 440.0)
    return out


def agreement(A: np.ndarray, B: np.ndarray, tol: float = TOL_CENTS) -> np.ndarray:
    """(Va, Vb) 같은 음인 프레임 수. A·B는 같은 프레임 격자의 (V, T) Hz."""
    a, b = cents(A), cents(B)
    out = np.zeros((len(a), len(b)), dtype=np.int64)
    for i in range(len(a)):
        for j in range(len(b)):
            with np.errstate(invalid="ignore"):
                out[i, j] = int((np.abs(a[i] - b[j]) <= tol).sum())
    return out


def match_voices(A: np.ndarray, B: np.ndarray, tol: float = TOL_CENTS, min_share: float = MIN_SHARE) -> list[Pair]:
    """일대일 대응. 충분히 겹치지 않는 쌍은 넣지 않는다 (짝 없는 성부로 남음)."""
    if len(A) == 0 or len(B) == 0:
        return []
    from scipy.optimize import linear_sum_assignment

    M = agreement(A, B, tol)
    na, nb = np.isfinite(A).sum(axis=1), np.isfinite(B).sum(axis=1)
    out = []
    for i, j in zip(*linear_sum_assignment(-M)):
        small = max(1, int(min(na[i], nb[j])))
        share = float(M[i, j] / small)
        if M[i, j] >= min(MIN_FRAMES, small) and M[i, j] > 0 and share >= min_share:
            out.append(Pair(int(i), int(j), int(M[i, j]), share))
    return sorted(out, key=lambda p: p.a)
