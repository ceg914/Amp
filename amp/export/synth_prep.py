"""보컬 합성 프로그램(VOX Factory 등)에 넣을 음표 정리. 내보낼 때 복사본에만 쓰고 프로젝트 음표는 바꾸지 않는다.

자동 채보 음표를 그대로 보내면 합성 프로그램 피아노 롤에서 다루기 어렵다.
- 목소리가 이어지는데 음표 사이에 50~100ms 빈틈이 있다(자음·피치 흔들림 구간). 합성기는 빈틈마다 소리를 끊는다.
- 한 음절 안에서 피치가 흔들려 생긴 짧은 조각(가사 없음)이 따로 음표가 된다. 합성기는 조각마다 새로 발음한다.
- 음원 0초를 0틱으로 쓰면 곡의 첫 박이 마디선에 오지 않아 모든 음표가 격자에서 어긋나 보인다(BeatTickMap).

순서: 겹침 정리 → 가사 없는 짧은 조각을 이웃에 합침 → 같은 음절·같은 높이로 이어진 음표 합침 → 짧은 빈틈 메움
→ (선택) 박 격자에 맞춤. 가사가 있는 음표(음절 시작)는 없애거나 다른 음표에 합치지 않는다.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import pairwise

from amp.export.common import (
    BeatTickMap,
    ExportNote,
    TickMap,
    audio_start_info,
    tempo_points,
)

GRID_CHOICES = ((0.0, "맞추지 않음"), (0.25, "16분음표"), (0.125, "32분음표"), (0.5, "8분음표"))


@dataclass(frozen=True)
class SynthPrep:
    min_note_s: float = 0.10  # 이보다 짧고 가사가 없는 조각은 이웃 음표에 합친다
    legato_gap_s: float = 0.30  # 이 길이 이하 빈틈은 앞 음표 끝을 다음 음표 시작까지 늘인다
    grid_beats: float = 0.0  # 0 = 격자 맞춤 안 함, 0.25 = 16분음표
    align_bars: bool = True  # 곡의 첫 박을 마디선에 둔다 (음원 0초는 그만큼 뒤로)


@dataclass
class PrepStats:
    before: int = 0
    after: int = 0
    absorbed: int = 0  # 이웃에 합친 짧은 조각
    merged: int = 0  # 같은 음절·같은 높이로 이어 붙인 음표
    gaps_filled: int = 0
    overlaps_trimmed: int = 0
    dropped_same_start: int = 0  # 같은 시각에 시작한 겹친 음 (단성부로 하나만 남김)
    quantized: bool = False
    pushed: int = 0  # 격자 맞춤에서 앞 음표와 같은 칸이 돼 한 칸 밀린 음표
    notes: list[str] = field(default_factory=list)

    def lines(self) -> list[str]:
        out = [f"보컬 합성용 정리: 음표 {self.before}개 → {self.after}개"]
        if self.absorbed:
            out.append(f"가사 없는 짧은 조각 {self.absorbed}개를 이웃 음표에 합침")
        if self.merged:
            out.append(f"같은 높이로 이어진 음표 {self.merged}개를 앞 음표에 이어 붙임 (새 음절이 시작하지 않는 음표만)")
        if self.gaps_filled:
            out.append(f"음표 사이 짧은 빈틈 {self.gaps_filled}곳을 앞 음표를 늘여 메움")
        if self.overlaps_trimmed:
            out.append(f"겹친 음표 {self.overlaps_trimmed}곳에서 앞 음표를 줄임")
        if self.dropped_same_start:
            out.append(f"같은 시각에 시작한 겹친 음 {self.dropped_same_start}개를 뺌(한 트랙에 한 음씩)")
        if self.quantized:
            out.append("박 격자에 맞춤" + (f" (같은 칸이 돼 한 칸 밀린 음표 {self.pushed}개)" if self.pushed else ""))
        return out + self.notes


class _N:
    __slots__ = ("end", "extend", "lyric", "pitch", "src", "start")

    def __init__(self, n: ExportNote) -> None:
        self.src, self.start, self.end, self.pitch, self.lyric, self.extend = n, n.start, n.end, n.pitch, n.lyric, n.extend

    @property
    def dur(self) -> float:
        return self.end - self.start


def _monophonic(ns: list[_N], st: PrepStats) -> list[_N]:
    out: list[_N] = []
    for n in ns:
        if out and abs(n.start - out[-1].start) < 1e-6:  # 같은 시각 시작: 가사 있는 음 > 긴 음 > 높은 음
            a = out[-1]
            keep = max((a, n), key=lambda x: (x.lyric is not None, x.dur, x.pitch))
            out[-1] = keep
            st.dropped_same_start += 1
            continue
        if out and n.start < out[-1].end - 1e-9:
            out[-1].end = n.start
            st.overlaps_trimmed += 1
        out.append(n)
    return out


def _absorb_fragments(ns: list[_N], s: SynthPrep, st: PrepStats) -> list[_N]:
    """가사 없는 짧은 조각을 이어진 이웃에 합친다. 짧은 것부터."""
    def touching(a: _N, b: _N) -> bool:
        return b.start - a.end <= s.legato_gap_s

    while True:
        cand = [i for i, n in enumerate(ns) if n.lyric is None and n.dur < s.min_note_s]
        best = None
        for i in sorted(cand, key=lambda i: ns[i].dur):
            x = ns[i]
            p = ns[i - 1] if i > 0 and touching(ns[i - 1], x) else None
            q = ns[i + 1] if i + 1 < len(ns) and touching(x, ns[i + 1]) else None
            if x.extend and p is not None:
                q = None  # 앞 음절을 이어 부르는 조각은 앞 음표로
            if p is None and q is None:
                continue  # 떨어진 짧은 음표는 그대로 둔다
            if p is not None and (q is None or abs(p.pitch - x.pitch) <= abs(q.pitch - x.pitch)):
                best = (i, "prev")
            else:
                best = (i, "next")
            break
        if best is None:
            return ns
        i, side = best
        x = ns[i]
        if side == "prev":
            p = ns[i - 1]
            p.end = max(p.end, x.end)
            del ns[i]
            # 조각 양쪽이 같은 높이(A-B-A)이고 뒤 음표가 새 음절이 아니면 하나로 잇는다
            if i < len(ns) and ns[i].pitch == p.pitch and ns[i].lyric is None and touching(p, ns[i]):
                p.end = max(p.end, ns[i].end)
                del ns[i]
                st.merged += 1
        else:
            q = ns[i + 1]
            q.start = x.start
            if x.extend and q.lyric is None:
                q.extend = True
            del ns[i]
            if i > 0 and ns[i - 1].pitch == q.pitch and q.lyric is None and touching(ns[i - 1], q):
                ns[i - 1].end = max(ns[i - 1].end, q.end)
                del ns[i]
                st.merged += 1
        st.absorbed += 1


def _merge_same(ns: list[_N], s: SynthPrep, st: PrepStats) -> list[_N]:
    out: list[_N] = []
    for n in ns:
        if (out and n.lyric is None and n.extend and n.pitch == out[-1].pitch
                and n.start - out[-1].end <= s.legato_gap_s):
            out[-1].end = max(out[-1].end, n.end)
            st.merged += 1
            continue
        out.append(n)
    return out


def _fill_gaps(ns: list[_N], s: SynthPrep, st: PrepStats) -> None:
    for a, b in pairwise(ns):
        gap = b.start - a.end
        if 1e-6 < gap <= s.legato_gap_s:
            a.end = b.start
            st.gaps_filled += 1


def _quantize(ns: list[_N], tempo, g: float, st: PrepStats) -> None:
    """시작은 가까운 격자로. 붙어 있던 음표는 붙은 채로, 끝은 가까운 격자(최소 한 칸)."""
    st.quantized = True
    qs_prev = None
    q: list[tuple[float, float]] = []
    touching = [abs(b.start - a.end) < 1e-6 for a, b in pairwise(ns)] + [False]
    for i, n in enumerate(ns):
        qs = round(tempo.beat_at(n.start) / g) * g
        if qs_prev is not None and qs < qs_prev + g - 1e-9:
            qs = qs_prev + g
            st.pushed += 1
        qe = max(round(tempo.beat_at(n.end) / g) * g, qs + g)
        if q:
            ps, pe = q[-1]
            q[-1] = (ps, qs if touching[i - 1] else min(pe, qs))
        q.append((qs, qe))
        qs_prev = qs
    for n, (a, b) in zip(ns, q):
        n.start, n.end = tempo.time_at(a), tempo.time_at(b)


def prepare(notes: list[ExportNote], tempo, s: SynthPrep) -> tuple[list[ExportNote], PrepStats]:
    """정리한 새 음표 목록(시작 순)과 통계. notes·프로젝트는 바꾸지 않는다."""
    st = PrepStats(before=len(notes))
    ns = [_N(n) for n in sorted(notes, key=lambda n: (n.start, n.pitch))]
    ns = _monophonic(ns, st)
    ns = _absorb_fragments(ns, s, st)
    ns = _merge_same(ns, s, st)
    _fill_gaps(ns, s, st)
    if s.grid_beats > 0:
        _quantize(ns, tempo, s.grid_beats, st)
    out = [replace(n.src, start=n.start, end=n.end, extend=n.extend if n.lyric is None else False) for n in ns
           if n.end > n.start]
    st.after = len(out)
    return out, st


def for_export(project, notes: list[ExportNote], options) -> tuple[list[ExportNote], object, list[str]]:
    """내보내기용 (음표, 틱 변환, 보고 줄). options.synth가 없으면 음표 그대로 + 음원 0초 = 0틱."""
    pts, bpb, unit = tempo_points(project)
    s = options.synth
    if s is None:
        return notes, TickMap(pts, unit), []
    tempo = project.score.tempo
    out, st = prepare(notes, tempo, s)
    tm = BeatTickMap(tempo) if s.align_bars else TickMap(pts, unit)
    lines = st.lines()
    if (a := audio_start_info(tm, bpb, unit)) is not None:
        lines.append(a)
    if s.grid_beats > 0:
        lines.append("격자 맞춤은 프로젝트 템포·첫 박 위치가 곡과 맞을 때만 정확합니다(툴바 BPM·첫 박 확인).")
    return out, tm, lines
