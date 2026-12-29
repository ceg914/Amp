"""MusicXML로 적으면 잃는 것과 다른 적는 법의 값 (v0.9.2). Qt 비의존. 파일을 바꾸지 않는다.

악보는 격자에 맞춰 적으므로 짧은 쉼이 사라지고 시각이 어긋난다. 저장한 뒤에 알면 늦으므로 지금 음표로 세 가지 적는 법을 모두 계산해 저장 전에 보인다.

- ``rests``: 음표 사이에 있던 쉼 가운데 악보에서 0칸이 되는 자리
- ``shift_s``: 음표의 시작이 옮겨지는 가장 큰 거리
- ``pulled_s``: OpenUtau에서 읽을 때 가장 큰 어긋남. 그 읽기 코드(소스 edd6c4a, ``MeasureBPM``)는 마디마다 처음 나오는 템포 하나만 그 마디의 처음부터 적용한다"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

REST_S = 0.03  # 이보다 짧은 틈은 이어 부른 것으로 본다


@dataclass(frozen=True)
class Loss:
    way: str
    rests: tuple[tuple[float, float], ...]  # (시작, 길이)
    total: int  # 쉼 전체
    shift_s: float
    pulled_s: float

    @property
    def clean(self) -> bool:
        return not self.rests and self.pulled_s < 0.05


def _pulled(tempo, bar: float, first: int) -> list[tuple[float, float]]:
    """그 프로그램이 읽는 (박, BPM) 목록: 마디마다 처음 나오는 템포 하나만, 그 마디의 처음부터. 첫 마디에는 시작 템포가 적혀 있어 그 마디 안의 변화는 버려진다."""
    start = first * bar
    pts = [(tempo.beat_at(p.time), p.bpm) for p in tempo.points]
    out = {start: next((bpm for b, bpm in reversed(pts) if b <= start + 1e-9), pts[0][1])}
    for b, bpm in pts:
        if b > start + 1e-9:
            out.setdefault((b + 1e-9) // bar * bar, bpm)
    return sorted(out.items())


def _seconds(points: list[tuple[float, float]], beat: float) -> float:
    """첫 변화의 박에서 beat까지의 초."""
    t = 0.0
    for i, (b, bpm) in enumerate(points):
        nxt = points[i + 1][0] if i + 1 < len(points) else float("inf")
        if i and beat <= b:
            break
        t += (min(beat, nxt) - b) * 60.0 / bpm
    return t


def measure(voices: Sequence[Sequence], tempo, options, way: str, from_zero: bool = False) -> Loss:
    """voices: 성부마다 작성기에 넘기는 음표. tempo: 곡의 템포. from_zero: 첫 음이 늦어도 곡의 첫 마디부터 적는 악보 (화음 성부)."""
    from amp.export import formats as F
    from amp.export.common import ExportReport

    tm, div = F.xml_axis(tempo, replace(options, score_time=way))
    lost, total, shift = [], 0, 0.0
    bar, off = F.xml_bar_div(tm, div) / div, []
    grids = [F.xml_grid(notes, tm, options, ExportReport(""), div) for notes in voices]
    first = math.floor(min((g[0][0] for g in grids if g), default=0) / div / bar)
    first = min(0, first) if from_zero else first
    points = _pulled(tm, bar, first)
    base = -tm.time_at(first * bar)  # 받는 쪽은 첫 마디의 처음을 0초로 읽는다
    for notes, grid in zip(voices, grids, strict=True):
        by = {n.id: n for n in notes}
        rows = [(a, b, by[i]) for a, b, _p, _l, _e, i in grid]
        for a, _b, n in rows:
            at = tm.time_at(a / div)
            shift = max(shift, abs(at - n.start))
            off.append(_seconds(points, a / div) - at)
        for (_a0, b0, x), (a1, _b1, y) in zip(rows, rows[1:]):
            gap = y.start - x.end
            if gap > REST_S:
                total += 1
                if a1 <= b0:
                    lost.append((x.end, gap))
    return Loss(way, tuple(sorted(lost)), total, shift, max((abs(x - base) for x in off), default=0.0))


def ways(voices: Sequence[Sequence], tempo, options, from_zero: bool = False) -> tuple[Loss, ...]:
    """지금 고른 적는 법이 맨 앞이다."""
    from amp.export.formats import SCORE_TIMES

    return tuple(measure(voices, tempo, options, w, from_zero) for w in sorted(SCORE_TIMES, key=lambda w: w != options.score_time))


def text(got: Sequence[Loss]) -> str:
    """저장하기 전에 보일 글. 잃는 것이 없으면 빈 글."""
    from amp.export.formats import SCORE_TIMES

    if not got or got[0].clean:
        return ""
    now, out = got[0], []
    if now.rests:
        at, long = max(now.rests, key=lambda x: x[1])
        out.append(f"이렇게 저장하면 쉼 {now.total}곳 가운데 {len(now.rests)}곳이 사라집니다. 가장 긴 것은 {int(at // 60)}:{at % 60:04.1f}의 {long:.2f}초입니다. 음표의 시작은 많아야 {now.shift_s * 1000:.0f}ms 어긋납니다.")
    if now.pulled_s >= 0.05:
        out.append(f"템포가 마디 중간에서 바뀝니다. OpenUtau는 마디마다 템포 하나만 읽습니다. OpenUtau에서 이 악보를 열면 음표가 많아야 {now.pulled_s:.1f}초 밀립니다. 프로젝트와 MuseScore에서는 밀리지 않습니다.")
    for x in got[1:]:
        if len(x.rests) < len(now.rests) or x.pulled_s < now.pulled_s - 0.05:
            out.append(f"· '{SCORE_TIMES[x.way]}': 사라지는 쉼 {len(x.rests)}곳, 어긋남 {x.shift_s * 1000:.0f}ms" + (f", OpenUtau에서 {x.pulled_s:.1f}초 밀림" if x.pulled_s >= 0.05 else ""))
    out.append("· OpenUtau에서 쓸 것이면 USTX로 내보내세요. 쉼과 템포 변화가 모두 남고 1ms 안으로 맞습니다.")
    return "\n".join(out)
