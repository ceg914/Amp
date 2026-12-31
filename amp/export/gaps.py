"""파일에 남은 짧은 빈틈 세기. 음표 길이를 그대로 부르는 프로그램(VOX Factory 등)에서는 그 자리에서 소리가 끊긴다. Qt 비의존."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import pairwise

from amp.core import protect as PT

FORMATS = ("midi", "ufdata")
MIN_S, MAX_S = 0.01, 0.30  # 위쪽은 VOX Factory 프리셋이 메우는 길이와 같다
SHOW_N, SHOW_SHARE = 3, 0.05  # 이보다 적으면 알리지 않는다


@dataclass(frozen=True)
class Gaps:
    n: int = 0
    notes: int = 0

    @property
    def many(self) -> bool:
        return self.n >= SHOW_N and self.n >= SHOW_SHARE * self.notes

    def text(self, joining: bool = False) -> str:
        """joining: 이미 짧은 빈틈을 모두 잇는 설정."""
        return (f"음표 {self.notes}개 사이에 0.3초 이하 빈틈이 {self.n}곳 있습니다. 음표 길이를 그대로 부르는 프로그램에서는 그 자리에서 소리가 끊깁니다. "
                + ("직접 고친 음표는 끝을 늘이지 않아서 남은 것입니다." if joining else
                   "VOX Factory 프리셋은 확정한 호흡·쉼표를 뺀 짧은 빈틈을 잇고, 가사가 들어가는 UFData로 저장합니다."))


def count(files: Iterable, joining: bool = False) -> Gaps:
    """MIDI·UFData 파일 가운데 빈틈이 가장 많은 것. 확정한 호흡·쉼표가 든 빈틈은 세지 않는다.

    joining: 이미 짧은 빈틈을 모두 잇는 설정. 그때는 함께 지키기로 고른 호흡·프레이즈 후보도 일부러 남긴 것이므로 세지 않는다."""
    best = Gaps()
    for f in files:
        if f.fmt not in FORMATS:
            continue
        n = total = 0
        for i, t in enumerate(f.tracks):
            keep = [s for s in (f.diffs[i].spans if i < len(f.diffs) else ()) if joining or s.status == PT.CONFIRMED]
            ns = sorted(x[:2] for x in t.notes)
            total += len(ns)
            n += sum(1 for a, b in pairwise(ns) if MIN_S < b[0] - a[1] <= MAX_S + 1e-3 and not any(PT.overlap(a[1], b[0], s.start, s.end) > 0 for s in keep))
        if n > best.n or not best.notes:
            best = Gaps(n, total)
    return best
