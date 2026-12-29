"""내보내기 공통: 옵션, 내보낼 음표 고르기, 음표별 가사(멜리스마 연장 포함), 초 ↔ 틱 변환.

원본 분석 결과와 실제 내보낸 데이터가 어떻게 다른지(사용자 수정 포함 여부, 구간, 형식상 빠진 정보)를 ExportReport에 적는다.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from amp.export.synth_prep import SynthPrep

TICKS_PER_BEAT = 480
EXTEND = "+~"  # OpenUtau: 앞 음절을 이어 부르는 음 (OpenUtau MusicXML 가져오기와 같은 표기)


@dataclass(frozen=True)
class ExportOptions:
    source: str = "user"  # user: 사용자 수정 포함(지금 악보) / auto: 자동 분석 원본 / reference: 참조 악보
    range: tuple[float, float] | None = None  # None = 전체, (시작, 끝) = 이 구간에서 시작하는 음표만
    lyrics: bool = True
    pitch: str = "none"  # none / simple / detailed (USTX·MIDI 피치)
    lrc_words: bool = False  # LRC 음절 단위 시각(확장 표기)
    csv_bom: bool = True  # Windows Excel이 UTF-8 한글을 바로 읽게
    transpose: int = 0  # 조옮김(반음). 음표 높이와 피치 곡선을 함께 옮긴다. 보컬 합성 프로그램 가수 음역에 맞출 때
    midi_lyric_encoding: str = "utf-8"  # MIDI 가사 메타 이벤트 인코딩: utf-8 / cp949 (프로그램마다 읽는 인코딩이 다르다)
    extend_lyric: str = "-"  # UFData: 앞 음절을 이어 부르는 음표의 가사 표기 ("-", "+", "" 빈칸)
    midi_extend_lyric: str = ""  # MIDI: 같은 표기. "" = 가사 이벤트를 넣지 않음(이전 동작)
    synth: SynthPrep | None = None  # 보컬 합성용 정리(MIDI·UFData). None = 분석 시각 그대로
    vibrato: str = "none"  # none / params: 분석한 비브라토를 형식의 비브라토 항목·벤드·표로 (amp.export.vibrato)
    vibratos: tuple = ()  # 분석한 비브라토 (amp.export.vibrato.Vibrato, 출력 시각)
    sing_as: str = "text"  # text: 원문 / reading: 발음대로 (amp.export.sung). 음표에 가사를 적는 형식에만 쓴다
    score_time: str = "bars"  # MusicXML: bars = 마디에 맞춘 악보(16분음표 격자, 템포 변화), fine = 같은 악보를 64분음표 격자로 (v0.9.2), clock = 실제 시각(64분음표 격자, 한 템포) (v0.8.5)
    trim_overlaps: bool = False  # MIDI: 같은 높이로 겹친 앞 음표를 뒤 음표 시작에서 끝낸다. 사용자가 목록을 보고 동의한 이번 내보내기에만 켠다


@dataclass
class ExportReport:
    format: str
    path: str = ""
    notes: int = 0
    lyrics: int = 0
    extended: int = 0
    gaps_closed: int = 0
    omitted: list[str] = field(default_factory=list)  # 형식상 담지 못한 정보
    warnings: list[str] = field(default_factory=list)
    info: list[str] = field(default_factory=list)  # 참고: 음역·첫 음 위치 등
    source: str = "user"
    range: tuple[float, float] | None = None
    log: list = field(default_factory=list)  # 음표 정리 기록 (amp.export.changes.Change). 새 방식으로 정리할 때만

    final_ids: tuple[str, ...] | None = None  # 파일에 적은 순서대로 음표 id (정리한 뒤의 음표, 파일을 원래 음표와 견줄 때)
    prepared: tuple = ()  # 작성기에 넘긴 음표 (정리한 뒤, 작성기가 줄이거나 빼기 전). amp.export.guard가 파일과 견준다

    def summary(self) -> str:
        src = {"user": "사용자 수정 포함", "auto": "자동 분석 원본", "reference": "참조 악보"}.get(self.source, self.source)
        rng = "전체" if self.range is None else f"{self.range[0]:.2f}~{self.range[1]:.2f}초"
        lines = [f"{self.format}: 음표 {self.notes}개 ({src}, {rng})"]
        if self.lyrics:
            lines.append(f"가사 {self.lyrics}개" + (f", 이어 부르기 음표 {self.extended}개" if self.extended else ""))
        if self.gaps_closed:
            lines.append(f"멜리스마 음표 사이 빈틈 {self.gaps_closed}곳을 앞 음표를 늘여 메웠습니다(이어 부르기 표기 조건)")
        lines += self.info
        lines += [f"담지 못한 정보: {x}" for x in self.omitted]
        lines += [f"주의: {x}" for x in self.warnings]
        return "\n".join(lines)


MULTI_SYLLABLE_WARNING = "음절이 둘 이상 연결돼 한 음표 가사로 붙였습니다"


@dataclass(frozen=True)
class ExportNote:
    id: str
    start: float
    end: float
    pitch: int
    lyric: str | None = None  # 이 음표에서 시작하는 음절(들)
    extend: bool = False  # 앞 음표의 음절을 이어 부르는 음 (같은 음절의 두 번째 이후 음표)
    syllable_ids: tuple[str, ...] = ()
    status: str = ""  # original / modified / user / reference
    confidence: float | None = None


def pick_notes(project, options: ExportOptions) -> tuple[list[ExportNote], list[str]]:
    """옵션에 맞는 음표와 가사. (음표, 경고)."""
    warnings: list[str] = []
    if options.source == "reference":
        ref = project.reference
        if ref is None:
            raise ValueError("참조 악보가 없습니다.")
        if not ref.alignment.confirmed:
            warnings.append("참조 악보 정렬을 확정하지 않았습니다(미리보기 위치로 내보냄).")
        out = []
        last_lyric_note = None
        for n, a, b in ref.aligned_notes():
            lyric = n.lyric if options.lyrics else None
            ext = bool(options.lyrics and not n.lyric and n.lyric_extend and last_lyric_note is not None)
            out.append(ExportNote(n.id, a, b, n.pitch, lyric, ext, (), "reference"))
            if lyric:
                last_lyric_note = n
        return _transpose(_in_range(out, options.range), options.transpose, warnings), warnings
    if options.source == "auto":
        if project.analysis is None:
            raise ValueError("자동 분석 결과가 없습니다.")
        notes = list(project.analysis.notes)
        status = {n.id: "original" for n in notes}
    else:
        notes = list(project.score.notes())
        status = {n.id: project.note_status(n) for n in notes}
    notes.sort(key=lambda n: (n.start, n.pitch))
    lyric_of: dict[str, list[str]] = {}
    sids_of: dict[str, list[str]] = {}
    extend: set[str] = set()
    ly = project.lyrics
    if options.lyrics and not ly.is_empty:
        by_id = {n.id: n for n in notes}
        al = ly.alignment
        for s in ly.text.syllables:
            linked = sorted((by_id[lk.note_id] for lk in al.links.get(s.id, ()) if lk.note_id in by_id),
                            key=lambda n: n.start)
            if not linked:
                continue
            first = linked[0]
            lyric_of.setdefault(first.id, []).append(s.text)
            sids_of.setdefault(first.id, []).append(s.id)
            for n in linked[1:]:
                extend.add(n.id)
        many = [k for k, v in lyric_of.items() if len(v) > 1]
        if many:
            warnings.append(f"음표 {len(many)}개에 {MULTI_SYLLABLE_WARNING}(예: '{''.join(lyric_of[many[0]])}').")
    out = [ExportNote(n.id, n.start, n.end, n.pitch, "".join(lyric_of[n.id]) if n.id in lyric_of else None,
                      n.id in extend and n.id not in lyric_of, tuple(sids_of.get(n.id, ())), status.get(n.id, ""),
                      n.confidence) for n in notes]
    return _transpose(_in_range(out, options.range), options.transpose, warnings), warnings


def _transpose(notes: list[ExportNote], semitones: int, warnings: list[str]) -> list[ExportNote]:
    if not semitones:
        return notes
    out = [replace(n, pitch=min(127, max(0, n.pitch + semitones))) for n in notes]
    clipped = sum(1 for n in notes if not 0 <= n.pitch + semitones <= 127)
    if clipped:
        warnings.append(f"조옮김 뒤 MIDI 범위(0~127)를 벗어난 음표 {clipped}개를 끝 값으로 맞췄습니다.")
    warnings.append(f"{semitones:+d}반음 조옮김해 내보냈습니다(프로젝트 음표는 그대로).")
    return out


def note_range(pitches_durations) -> dict | None:
    """(음높이, 길이 초) 목록 → 최저·최고음과 주 음역(길이 가중 5~95%: 음표 시간의 90%가 들어가는 범위)."""
    import numpy as np

    pd = [(int(p), max(float(d), 1e-3)) for p, d in pitches_durations]
    if not pd:
        return None
    p = np.array([x[0] for x in pd])
    w = np.array([x[1] for x in pd])
    order = np.argsort(p)
    cw = np.cumsum(w[order]) / w.sum()
    lo = int(p[order][np.searchsorted(cw, 0.05)])
    hi = int(p[order][min(len(p) - 1, np.searchsorted(cw, 0.95))])
    return {"low": int(p.min()), "high": int(p.max()), "core_low": lo, "core_high": hi}


def range_text(r: dict | None, transpose: int = 0) -> str:
    from amp.core.pitch import note_name

    if r is None:
        return "음표 없음"
    def nm(x):
        return f"{note_name(x + transpose)}({x + transpose})"
    return (f"{nm(r['low'])} ~ {nm(r['high'])} · 주 음역 {nm(r['core_low'])} ~ {nm(r['core_high'])} "
            f"(음표 시간의 90%)")


def bar_beat(tick: int, beats_per_bar: int, beat_unit: int = 4) -> str:
    """틱 → '마디 9, 1.43박' (마디·박은 1부터)."""
    beat_ticks = TICKS_PER_BEAT * 4 / max(1, beat_unit)
    beats = tick / beat_ticks
    bar = int(beats // max(1, beats_per_bar))
    return f"마디 {bar + 1}, {beats - bar * beats_per_bar + 1:.2f}박"


def first_note_info(notes: list[ExportNote], tm, beats_per_bar: int, beat_unit: int = 4) -> str | None:
    """첫 음 위치. 음원 0초 = 0틱으로 내보내므로, 받는 프로그램에서 위치가 원곡과 다르면 이 마디를 기준으로 맞춘다."""
    if not notes:
        return None
    first = min(notes, key=lambda n: n.start)
    tk = tm.tick(first.start)
    tail = "" if isinstance(tm, BeatTickMap) else " 음원 0초가 마디 1 시작입니다."
    return f"첫 음: {first.start:.2f}초 = {bar_beat(tk, beats_per_bar, beat_unit)} (틱 {tk}).{tail}"


def _in_range(notes: list[ExportNote], rng) -> list[ExportNote]:
    if rng is None:
        return notes
    a, b = rng
    return [n for n in notes if a <= n.start < b]


class TickMap:
    """초 ↔ 틱 (4분음표 = 480틱). 음원 0초 = 0틱. 템포 변화를 구간별로 적분해 틱을 정확히 계산한다.

    SONATLAS 템포는 시각 기준 (시각, BPM) 점들이다. 첫 점 앞은 첫 BPM을 쓴다. 음표 시작·끝을 각각 절대 시각에서 바로
    틱으로 바꾸므로 반올림 오차가 쌓이지 않는다(최대 0.5틱).
    """

    def __init__(self, tempo_points: list[tuple[float, float]], beat_unit: int = 4) -> None:
        pts = sorted((max(0.0, float(t)), float(b)) for t, b in tempo_points) or [(0.0, 120.0)]
        if pts[0][0] > 0:
            pts.insert(0, (0.0, pts[0][1]))
        merged: list[tuple[float, float]] = []
        for t, b in pts:
            if merged and abs(merged[-1][0] - t) < 1e-9:
                merged[-1] = (t, b)
            elif not merged or abs(merged[-1][1] - b) > 1e-9:
                merged.append((t, b))
        self.points = merged
        self.ticks = [0.0]
        for (t0, b0), (t1, _b1) in zip(merged[:-1], merged[1:]):
            self.ticks.append(self.ticks[-1] + (t1 - t0) * b0 / 60.0 * TICKS_PER_BEAT)

    def tick_float(self, t: float) -> float:
        i = max(0, bisect.bisect_right([p[0] for p in self.points], t) - 1)
        t0, bpm = self.points[i]
        return self.ticks[i] + (t - t0) * bpm / 60.0 * TICKS_PER_BEAT

    def tick(self, t: float) -> int:
        return int(round(self.tick_float(max(0.0, t))))

    def seconds(self, tick: float) -> float:
        i = max(0, bisect.bisect_right(self.ticks, tick) - 1)
        t0, bpm = self.points[i]
        return t0 + (tick - self.ticks[i]) / TICKS_PER_BEAT * 60.0 / bpm

    def tempo_ticks(self) -> list[tuple[int, float]]:
        return [(int(round(tk)), b) for tk, (_t, b) in zip(self.ticks, self.points)]


class BeatTickMap:
    """곡의 첫 박(템포 맵의 박 0)을 마디선에 두는 초 ↔ 틱 변환 (4분음표 = 480틱, 템포 한 박 = 480틱).

    TickMap은 음원 0초를 0틱으로 둬서, 첫 박이 0.15초에 있으면 모든 음표가 박 격자에서 그만큼 어긋나 보인다.
    여기서는 첫 박 앞에 마디 단위 여유(lead)를 두고 박 b를 (b + lead) × 480틱에 놓는다. 음원 0초는 lead보다 조금 앞이다.
    """

    def __init__(self, tempo) -> None:
        self.tempo = tempo
        bar = max(1, int(tempo.beats_per_bar))
        b0 = tempo.beat_at(0.0)
        self.lead_beats = 0 if b0 >= -1e-9 else math.ceil(-b0 / bar - 1e-9) * bar

    def tick_float(self, t: float) -> float:
        return (self.tempo.beat_at(t) + self.lead_beats) * TICKS_PER_BEAT

    def tick(self, t: float) -> int:
        return max(0, round(self.tick_float(t)))

    def seconds(self, tick: float) -> float:
        return self.tempo.time_at(tick / TICKS_PER_BEAT - self.lead_beats)

    def tempo_ticks(self) -> list[tuple[int, float]]:
        pts = self.tempo.points
        out = [(0, float(pts[0].bpm))]
        for p in pts[1:]:
            tk = self.tick(p.time)
            if tk == out[-1][0]:
                out[-1] = (tk, float(p.bpm))
            elif abs(float(p.bpm) - out[-1][1]) > 1e-9:
                out.append((tk, float(p.bpm)))
        return out


def audio_start_info(tm, beats_per_bar: int, beat_unit: int = 4) -> str | None:
    """BeatTickMap일 때 음원 0초가 놓이는 위치 (반주를 같이 놓을 때 기준)."""
    if not isinstance(tm, BeatTickMap) or tm.lead_beats == 0:
        return None
    tk = tm.tick(0.0)
    sec = tk / TICKS_PER_BEAT * 60.0 / tm.tempo.points[0].bpm
    return (f"첫 박을 마디선에 맞췄습니다: 곡의 첫 박 = 마디 {tm.lead_beats // max(1, beats_per_bar) + 1} 시작. "
            f"음원 0초는 {bar_beat(tk, beats_per_bar, beat_unit)} (틱 {tk}, 파일 시작에서 {sec:.3f}초)에 옵니다.")


def tempo_points(project) -> tuple[list[tuple[float, float]], int, int]:
    """프로젝트 템포 (사용자 템포가 있으면 그것). ((시각, BPM) 목록, 박자 분자, 분모)."""
    tm = project.score.tempo
    pts = [(float(p.time), float(p.bpm)) for p in tm.points]
    return pts, int(tm.beats_per_bar), int(getattr(tm, "beat_unit", 4) or 4)
