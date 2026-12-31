"""보컬 합성 프로그램(VOX Factory 등)에 넣을 음표 정리. 내보낼 때 복사본에만 쓰고 프로젝트 음표는 바꾸지 않는다.

자동 채보 음표를 그대로 보내면 합성 프로그램 피아노 롤에서 다루기 어렵다.
- 목소리가 이어지는데 음표 사이에 50~100ms 빈틈이 있다(자음·피치 흔들림 구간). 합성기는 빈틈마다 소리를 끊는다.
- 한 음절 안에서 피치가 흔들려 생긴 짧은 조각(가사 없음)이 따로 음표가 된다. 합성기는 조각마다 새로 발음한다.
- 음원 0초를 0틱으로 쓰면 곡의 첫 박이 마디선에 오지 않아 모든 음표가 격자에서 어긋나 보인다(BeatTickMap).
- 한 음표에 음절이 둘 이상 붙어 있으면('다에') VOX Factory는 둘째 음절부터 다음 음표에 넣고 그 음표의 가사를 지운다
  (2026-12-08 시험: 608음 곡에서 34개 음표 때문에 다음 음표 36개의 가사가 사라짐). 합성기는 한 음표에 한 음절을 기대한다.

순서: 겹침 정리 → 가사 없는 짧은 조각을 이웃에 합침 → 같은 음절·같은 높이로 이어진 음표 합침 → 짧은 빈틈 메움
→ 음절이 여럿인 음표를 음절마다 나눔 → (선택) 박 격자에 맞춤.
가사가 있는 음표(음절 시작)는 없애거나 다른 음표에 합치지 않는다.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from itertools import pairwise
from typing import TYPE_CHECKING

from amp.export.common import (
    MULTI_SYLLABLE_WARNING,
    BeatTickMap,
    ExportNote,
    TickMap,
    audio_start_info,
    tempo_points,
)
from amp.lyrics.split import cuts as syllable_cuts
from amp.lyrics.split import equal_cuts

if TYPE_CHECKING:
    from amp.export.changes import Change

LEGACY, GUIDED = "legacy", "guided"
METHOD_LABELS = {LEGACY: "기존 방식 (0.7.4.1)", GUIDED: "음절·호흡을 보고 정리"}
STRICT, FLEXIBLE = "strict", "flexible"
LEVEL_LABELS = {STRICT: "Strict: 시작·끝·높이 모두 그대로", FLEXIBLE: "Flexible: 끝만 조금 늘어날 수 있음", LEGACY: "Legacy: 기존 방식"}
EVIDENCE, SAME, LENGTH = "evidence", "same", "length"
JOIN_OFF, JOIN_SHORT, JOIN_ONE = "off", "short", "one"
JOIN_LABELS = {JOIN_OFF: "그대로", JOIN_SHORT: "짧은 조각만 합치기 (실험)", JOIN_ONE: "음절마다 음표 하나 (실험)"}
LINK_LABELS = {EVIDENCE: "소리가 이어질 때만", SAME: "같은 음절은 언제나, 다른 음절은 소리가 이어질 때만", LENGTH: "길이만 보고 모두"}
GRID_CHOICES = ((0.0, "맞추지 않음"), (0.25, "16분음표"), (0.125, "32분음표"), (0.5, "8분음표"))


@dataclass(frozen=True)
class SynthPrep:
    min_note_s: float = 0.10  # 이보다 짧고 가사가 없는 조각은 이웃 음표에 합친다
    legato_gap_s: float = 0.30  # 이 길이 이하 빈틈은 앞 음표 끝을 다음 음표 시작까지 늘인다
    grid_beats: float = 0.0  # 0 = 격자 맞춤 안 함, 0.25 = 16분음표
    align_bars: bool = True  # 곡의 첫 박을 마디선에 둔다 (음원 0초는 그만큼 뒤로)
    split_syllables: bool = True  # 음절이 둘 이상 붙은 음표를 음절마다 나눈다 (한 음표에 한 음절)
    keep_edited: bool = True  # 사용자가 넣거나 고친 음표는 이웃에 합치지 않고 시작도 옮기지 않는다 (끝은 빈틈을 메울 때 늘어날 수 있다)
    # 아래는 v0.7.4.2. method가 legacy면 모두 쓰지 않는다 (0.7.4.1과 같은 출력)
    method: str = LEGACY  # legacy: 길이만 보고 정리 / guided: 음절·발성·보호 구간을 보고 정리 (guided.py)
    edit_level: str = STRICT  # 고친 음표 보호: strict / flexible / legacy
    link: str = EVIDENCE  # 빈틈을 잇는 기준: evidence / same / length
    other_gap_s: float = 0.06  # 다른 음절 사이는 이 길이까지만
    flex_extend_s: float = 0.05  # flexible에서 고친 음표 끝을 늘일 수 있는 길이
    protect_confirmed: bool = True  # 확정한 호흡·쉼표·보호 구간을 지킨다
    protect_breath: bool = False  # 자동으로 찾은 호흡 후보도 지킨다
    protect_phrase: bool = False  # 프레이즈 경계 후보도 지킨다
    split_edited: bool = False  # 고친 음표도 음절마다 나눈다 (사용자가 허락할 때만)
    fit_syllables: bool = False  # 실험: 음표 시작을 정렬된 음절 시작까지 앞당긴다
    by_syllable: bool = False  # 실험: 정렬된 음절을 단위로 음표를 다시 잡는다 (음절마다 나누기를 켰을 때만)
    join: str = JOIN_OFF  # 실험: 한 음절이 여러 음표로 쪼개졌을 때. off / short: 짧은 조각만 합친다 / one: 음절마다 하나로

    @property
    def guided(self) -> bool:
        return self.method == GUIDED


EDITED_STATUS = ("user", "modified")  # ExportNote.status 가운데 사용자가 손댄 것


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
    kept: int = 0  # 합칠 조건이었지만 사용자가 고친 음표라 남긴 것
    split: int = 0  # 음절마다 나눈 음표
    split_added: int = 0  # 나눠서 늘어난 음표
    split_equal: int = 0  # 음절 시각을 쓸 수 없어 같은 길이로 나눈 음표
    recut: int = 0  # 음절 시각에 맞춰 음표를 다시 잡은 음절
    joined: int = 0  # 같은 음절의 긴 음에 합친 조각
    notes: list[str] = field(default_factory=list)
    log: list[Change] = field(default_factory=list)  # guided: 무엇을 왜 바꾸거나 그대로 뒀는지

    def lines(self) -> list[str]:
        out = [f"보컬 합성용 정리: 음표 {self.before}개 → {self.after}개"]
        if self.absorbed:
            out.append(f"가사 없는 짧은 조각 {self.absorbed}개를 이웃 음표에 합침")
        if self.merged:
            out.append(f"같은 높이로 이어진 음표 {self.merged}개를 앞 음표에 이어 붙임 (새 음절이 시작하지 않는 음표만)")
        if self.kept:
            out.append(f"직접 고친 음표 {self.kept}개는 짧거나 이어져 있어도 합치지 않음")
        if self.gaps_filled:
            out.append(f"음표 사이 짧은 빈틈 {self.gaps_filled}곳을 앞 음표를 늘여 메움")
        if self.overlaps_trimmed:
            out.append(f"겹친 음표 {self.overlaps_trimmed}곳에서 앞 음표를 줄임")
        if self.dropped_same_start:
            out.append(f"같은 시각에 시작한 겹친 음 {self.dropped_same_start}개를 뺌(한 트랙에 한 음씩)")
        if self.split:
            how = f"음절 시각으로 {self.split - self.split_equal}개, 같은 길이로 {self.split_equal}개"
            out.append(f"음절이 둘 이상 붙은 음표 {self.split}개를 음절마다 나눔 (음표 {self.split_added}개 늘어남; {how})")
        if self.recut:
            out.append(f"음절 {self.recut}개의 음표를 음절 시각에 맞춰 다시 잡음 (실험)")
        if self.joined:
            out.append(f"한 음절이 쪼개진 조각 {self.joined}개를 그 음절의 긴 음에 합침 (실험)")
        if self.quantized:
            out.append("박 격자에 맞춤" + (f" (같은 칸이 돼 한 칸 밀린 음표 {self.pushed}개)" if self.pushed else ""))
        return out + self.notes


class _N:
    __slots__ = ("end", "extend", "keep", "lyric", "pitch", "src", "start")

    def __init__(self, n: ExportNote, keep: bool = False) -> None:
        self.keep = keep
        self.src, self.start, self.end, self.pitch, self.lyric, self.extend = n, n.start, n.end, n.pitch, n.lyric, n.extend

    @property
    def dur(self) -> float:
        return self.end - self.start


def _monophonic(ns: list[_N], st: PrepStats) -> list[_N]:
    out: list[_N] = []
    for n in ns:
        if out and abs(n.start - out[-1].start) < 1e-6:  # 같은 시각 시작: 가사 있는 음 > 고친 음 > 긴 음 > 높은 음
            a = out[-1]
            keep = max((a, n), key=lambda x: (x.lyric is not None, x.keep, x.dur, x.pitch))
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

    st.kept += sum(1 for n in ns if n.keep and n.lyric is None and n.dur < s.min_note_s)
    while True:
        cand = [i for i, n in enumerate(ns) if n.lyric is None and n.dur < s.min_note_s and not n.keep]
        best = None
        for i in sorted(cand, key=lambda i: ns[i].dur):
            x = ns[i]
            p = ns[i - 1] if i > 0 and touching(ns[i - 1], x) else None
            q = ns[i + 1] if i + 1 < len(ns) and touching(x, ns[i + 1]) else None
            if q is not None and q.keep:
                q = None  # 고친 음표의 시작은 앞당기지 않는다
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
            if i < len(ns) and ns[i].pitch == p.pitch and ns[i].lyric is None and not ns[i].keep and touching(p, ns[i]):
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
            if n.keep:
                st.kept += n.dur >= s.min_note_s  # 짧은 것은 앞에서 셌다
                out.append(n)
                continue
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


def _split_syllables(ns: list[_N], syllables: Mapping[str, tuple[str, float | None]], st: PrepStats) -> list[_N]:
    """음절이 둘 이상 붙은 음표를 음절마다 나눈다. 첫 조각은 음표 시작, 마지막 조각은 음표 끝을 그대로 쓴다."""
    out: list[_N] = []
    for n in ns:
        ids = n.src.syllable_ids
        if n.lyric is None or len(ids) < 2 or any(i not in syllables for i in ids):
            out.append(n)
            continue
        cuts = syllable_cuts(n.start, n.end, [syllables[i][1] for i in ids[1:]])
        if cuts is None:
            st.split_equal += 1
            cuts = equal_cuts(n.start, n.end, len(ids))
        for j, (sid, a, b) in enumerate(zip(ids, [n.start, *cuts], [*cuts, n.end], strict=True)):
            piece = _N(replace(n.src, id=n.src.id if j == 0 else f"{n.src.id}#{j + 1}", lyric=syllables[sid][0],
                               extend=False, syllable_ids=(sid,)))
            piece.start, piece.end = a, b
            out.append(piece)
        st.split += 1
        st.split_added += len(ids) - 1
    return out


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


def prepare(notes: list[ExportNote], tempo, s: SynthPrep,
            syllables: Mapping[str, tuple[str, float | None]] | None = None) -> tuple[list[ExportNote], PrepStats]:
    """정리한 새 음표 목록(시작 순)과 통계. notes·프로젝트는 바꾸지 않는다.

    syllables: 음절 id → (글자, 시작 시각 또는 None). 음절마다 나눌 때 쓴다(없으면 나누지 않음)."""
    st = PrepStats(before=len(notes))
    ns = [_N(n, s.keep_edited and n.status in EDITED_STATUS) for n in sorted(notes, key=lambda n: (n.start, n.pitch))]
    ns = _monophonic(ns, st)
    ns = _absorb_fragments(ns, s, st)
    ns = _merge_same(ns, s, st)
    _fill_gaps(ns, s, st)
    if s.split_syllables and syllables:
        ns = _split_syllables(ns, syllables, st)
    if s.grid_beats > 0:
        _quantize(ns, tempo, s.grid_beats, st)
    out = [replace(n.src, start=n.start, end=n.end, extend=n.extend if n.lyric is None else False) for n in ns
           if n.end > n.start]
    st.after = len(out)
    return out, st


def syllable_map(project) -> dict[str, tuple[str, float | None]]:
    """음절 id → (글자, 정렬된 시작 시각 또는 None)."""
    ly = project.lyrics
    if ly is None or ly.is_empty:
        return {}
    al = ly.alignment
    return {sy.id: (sy.text, al.timing(sy.id).start) for sy in ly.text.syllables}


def for_export(project, notes: list[ExportNote], options, warnings: list[str] | None = None,
               log: list | None = None) -> tuple[list[ExportNote], object, list[str]]:
    """내보내기용 (음표, 틱 변환, 보고 줄). options.synth가 없으면 음표 그대로 + 음원 0초 = 0틱.

    warnings: 내보내기 보고의 경고 목록. 음절마다 나눴으면 '한 음표 가사로 붙였습니다' 경고를 뺀다.
    log: 주면 정리 기록(Change)을 여기에 더한다."""
    pts, bpb, unit = tempo_points(project)
    s = options.synth
    if s is None:
        return notes, TickMap(pts, unit), []
    out, st = run(project, notes, s)
    if log is not None:
        log += st.log
    if st.split and warnings is not None and not any(c.kind == "conflict_split" for c in st.log):
        warnings[:] = [w for w in warnings if MULTI_SYLLABLE_WARNING not in w]
    tempo = project.score.tempo
    tm = BeatTickMap(tempo) if s.align_bars else TickMap(pts, unit)
    lines = st.lines()
    if (a := audio_start_info(tm, bpb, unit)) is not None:
        lines.append(a)
    if s.grid_beats > 0:
        lines.append("격자 맞춤은 프로젝트 템포·첫 박 위치가 곡과 맞을 때만 정확합니다(툴바 BPM·첫 박 확인).")
    return out, tm, lines


def for_plain(project, notes: list[ExportNote], options, warnings: list[str] | None = None, log: list | None = None) -> tuple[list[ExportNote], list[str]]:
    """기존 방식에서 정리를 쓰지 않던 형식(USTX·MusicXML)도 새 방식(guided)이면 정리한다. 시간축은 그 형식의 것을 그대로 쓴다."""
    if options.synth is None or not options.synth.guided:
        return notes, []
    out, _tm, lines = for_export(project, notes, replace(options, synth=replace(options.synth, align_bars=False)), warnings, log)
    return out, lines


def run(project, notes: list[ExportNote], s: SynthPrep) -> tuple[list[ExportNote], PrepStats]:
    """고른 방식으로 정리한 음표와 통계. 프로젝트는 읽기만 한다."""
    tempo = project.score.tempo
    if s.guided:
        from amp.export import guided

        return guided.prepare(notes, tempo, s, guided.Evidence.of(project, s))
    if s.keep_edited and project.analysis is None:  # 자동 결과가 없으면 모든 음표가 'user'라 무엇을 고쳤는지 알 수 없다
        s = replace(s, keep_edited=False)
    return prepare(notes, tempo, s, syllable_map(project) if s.split_syllables else None)
