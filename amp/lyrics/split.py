"""음표를 음절마다 나누는 공통 계산 (v0.7.4.2). 내보내기 정리와 피아노 롤 편집이 함께 쓴다. Qt 비의존."""

from __future__ import annotations

from itertools import pairwise

MIN_PIECE_S = 0.04  # 음절 시각으로 나눌 때 조각의 최소 길이. 이보다 짧아지면 그 시각을 쓰지 않는다


def cuts(a: float, b: float, starts: list[float | None], least: float | None = None) -> list[float] | None:
    """음절 시작 시각(둘째 음절부터)이 음표 안에 차례로 있고 조각이 너무 짧지 않으면 그 시각들. 아니면 None.

    least를 비우면 짧은 음표에서는 최소 길이를 같은 길이 조각의 절반까지 낮춘다 (내보내기 방식)."""
    k = len(starts) + 1
    if least is None:
        least = min(MIN_PIECE_S, 0.5 * (b - a) / k)
    edges = [a, *starts, b]
    if any(t is None for t in starts) or any(y - x < least for x, y in pairwise(edges)):
        return None
    return list(starts)


def equal_cuts(a: float, b: float, k: int) -> list[float]:
    """k조각으로 같은 길이."""
    return [a + (b - a) * j / k for j in range(1, k)]
