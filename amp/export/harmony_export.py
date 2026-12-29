"""성부별·다중 트랙 내보내기 (v0.7.4). Qt 비의존.

- 시간축은 한 번만 정하고(``Axis``) 모든 성부·모든 형식·WAV가 함께 쓴다. 성부마다 첫 음표를 0초로 당기지 않는다
    원곡 기준: 음원 0초 = 0초(0틱) · 구간 기준: 고른 구간의 시작 = 0초(0틱)
- 미리보기는 저장할 바이트를 먼저 만들고 그것을 다시 읽어 만든다. 저장은 그 바이트를 그대로 쓴다. 그래서 미리보기와 파일이 다를 수 없다
- 형식마다 기존 단일 보컬 내보내기(ustx·ufdata·formats)의 작성 코드를 성부마다 부른 뒤 트랙을 합친다. 문서에 없는 필드는 넣지 않는다
- '제외' 표시한 음표와 빈 성부는 넣지 않는다. 원본 프로젝트는 바꾸지 않는다
- WAV는 음표·피치로 만든 합성 가이드다. 원래 가수의 성부를 분리한 소리가 아니다
- 파일은 임시 폴더에 모두 쓴 뒤 이름을 바꿔 확정한다. 실패하거나 취소하면 아무것도 남지 않는다
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import shutil
import tempfile
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from amp.audio import voice_guide as VG
from amp.core.errors import AnalysisCancelled, StorageError
from amp.core.fileio import atomic_write_bytes
from amp.core.model import AnalysisResult, PitchCurve, Project, Score
from amp.core.protect import ProtectState
from amp.core.tempo import TempoMap, TempoPoint
from amp.engine.harmony import cautions as CA
from amp.engine.harmony import intervals as IV
from amp.engine.harmony import state as ST
from amp.engine.harmony.analysis import REASONS, VOICING_SCORE
from amp.engine.harmony.match import cents
from amp.export import formats as F
from amp.export import guard as G
from amp.export import score_loss, sung, ufdata, ustx
from amp.export import vibrato as VB
from amp.export.common import BeatTickMap, ExportNote, ExportOptions, ExportReport, pick_notes, tempo_points
from amp.export.files import OutFile, Track, compared, midi_bytes, read_midi, read_ufdata, read_ustx, write_file  # noqa: F401 - 화면·시험이 여기서 가져다 쓴다
from amp.export.synth_prep import SynthPrep, for_export, for_plain
from amp.lyrics import phones as PH
from amp.lyrics.model import LyricsState
from amp.project.layout import sanitize_name

ORIGINAL, REGION = "original", "region"
TIMELINE_LABELS = {ORIGINAL: "원곡 기준 (음원 0초 = 0초)", REGION: "구간 기준 (구간 시작 = 0초)"}
EDITED = "edited"
EXT = {"midi": ".mid", "ustx": ".ustx", "ufdata": ".ufdata", "musicxml": ".musicxml", "json": ".json", "csv": ".csv", "wav": ".wav"}
LABELS = {"midi": "MIDI", "ustx": "USTX (OpenUtau)", "ufdata": "UFData (UtaFormatix)", "musicxml": "MusicXML", "json": "JSON", "csv": "CSV", "wav": "WAV (합성 가이드)"}
CSV_TABLES = {"notes": "음표", "pitch": "프레임별 피치", "activity": "활동 구간", "intervals": "음정 간격", "vibrato": "비브라토", "review": "검토 필요 구간"}
LYRIC_LABELS = {"lrc": "LRC (성부 가사)"}  # 가사만 담는 형식. 한 파일에 한 성부라 언제나 성부마다 따로 만든다 (v0.7.6)
CSV_EXTRA = {"syllables": "음절과 발음"}  # 고를 때만 넣는 표 (v0.7.6). 이전 설정으로 내보내면 파일 목록이 그대로다
MIDI_CHANNELS = tuple(c for c in range(16) if c != 9)  # 10번 채널은 타악기
SCHEMA, SCHEMA_VERSION = "sonatlas.harmony_export", 1
IDENTITY_NOTE = "성부 번호와 이름은 표시용입니다. 실제 가수가 몇 명인지, 누구인지, 다른 구간의 같은 번호 성부와 같은 사람인지는 판정하지 않았습니다."
VOICING_NOTE = "M0TET 모델이 낸 유성 확률입니다. 음높이나 성부가 맞을 확률이 아닙니다."
COMPAT_NOTE = "이 파일을 받는 프로그램에서 직접 열어 확인하지 않았습니다. 형식 문서와 다시 읽기로만 확인했습니다."


@dataclass(frozen=True)
class HarmonyExportOptions:
    voices: tuple[str, ...] = ()  # 성부 id. 비우면 전부
    version: str = EDITED  # edited = 사용자 편집 반영, 아니면 자동 결과 id
    timeline: str = ORIGINAL
    span: tuple[float, float] | None = None  # 구간 안에서 이 범위에 시작하는 음표만
    lyrics: bool = True
    pitch: str = "none"  # none / simple / detailed
    transpose: int = 0
    midi_lyric_encoding: str = "utf-8"
    extend_lyric: str = "-"
    midi_extend_lyric: str = ""
    sing_as: str = sung.TEXT  # 음표에 적는 가사: 원문 / 발음대로
    lrc_words: bool = False  # LRC에 음절 시각도 적는다
    score_time: str = "bars"  # MusicXML: 마디에 맞춘 악보 / 실제 시각 우선 (ExportOptions)
    synth: SynthPrep | None = None
    vibrato: str = "none"  # none / params. 성부마다 자기 피치 곡선에서 잰 것만 쓴다
    csv_tables: tuple[str, ...] = tuple(CSV_TABLES)
    csv_bom: bool = True
    guide_mode: str = "pitch"
    timbre: str = "soft"
    sample_rate: int = 44100

    def base(self) -> ExportOptions:
        return ExportOptions(lyrics=self.lyrics, pitch=self.pitch, csv_bom=self.csv_bom, transpose=self.transpose,
                             midi_lyric_encoding=self.midi_lyric_encoding, extend_lyric=self.extend_lyric,
                             midi_extend_lyric=self.midi_extend_lyric, synth=self.synth, vibrato=self.vibrato, sing_as=self.sing_as, lrc_words=self.lrc_words,
                             score_time=self.score_time)


@dataclass(frozen=True)
class Axis:
    """출력 시각 = 곡 시각 − offset. tempo는 출력 시각 기준."""

    timeline: str
    offset: float
    tempo: TempoMap
    length: float  # WAV 길이(초)


def make_axis(tempo: TempoMap, timeline: str, start: float, end: float, duration: float) -> Axis:
    if timeline == ORIGINAL:
        return Axis(timeline, 0.0, tempo, max(duration, end))
    if timeline != REGION:
        raise ValueError(f"알 수 없는 시간축: {timeline}")
    bpm = 60.0 / tempo.seconds_per_beat_at(start)
    phase = tempo.beat_at(start) % tempo.beats_per_bar  # 구간 시작이 마디의 몇 번째 박인지 지킨다 (마디선·격자가 원곡과 같게)
    pts = (TempoPoint(-phase * 60.0 / bpm, bpm),) + tuple(TempoPoint(p.time - start, p.bpm) for p in tempo.points if p.time > start + 1e-9)
    return Axis(timeline, start, TempoMap(pts, tempo.beats_per_bar, tempo.beat_unit), end - start)


@dataclass(frozen=True)
class VoiceOut:
    voice: ST.Voice
    folder: str  # 파일·폴더 이름 (서로 겹치지 않음)
    project: Project  # 출력 시각으로 옮긴 음표·피치·템포 + 가사
    notes: tuple[ExportNote, ...]  # 출력 시각, 조옮김 적용, 합성용 정리 전
    warnings: tuple[str, ...] = ()  # 범위·제외 음표 (성부 이름 포함)
    vibratos: tuple[VB.Vibrato, ...] = ()  # 이 성부의 곡선에서 잰 비브라토 (출력 시각)
    picked: tuple[str, ...] = ()  # 음표를 고르며 나온 경고 (조옮김·한 음표에 여러 음절). 음절마다 나누면 형식마다 달라진다


@dataclass(frozen=True)
class Prepared:
    region: ST.HarmonyRegion  # 내보낼 내용 (자동 결과를 고르면 그 결과로 만든 구간)
    options: HarmonyExportOptions
    axis: Axis
    span: tuple[float, float]  # 곡 시각
    voices: tuple[VoiceOut, ...]
    skipped: tuple[str, ...] = ()  # 음표가 없어 뺀 성부
    title: str = "SONATLAS"


def _unique(names: list[str]) -> list[str]:
    seen: set[str] = set()
    out = []
    for n in names:
        base = sanitize_name(n)
        c, k = base, 2
        while c.casefold() in seen:  # Windows는 대소문자를 가리지 않는다
            c, k = f"{base} ({k})", k + 1
        seen.add(c.casefold())
        out.append(c)
    return out


def _shift_curve(c: PitchCurve | None, offset: float) -> PitchCurve | None:
    return None if c is None else PitchCurve(c.start_time - offset, c.frame_rate, c.f0_hz, c.confidence)


def _shift_lyrics(ly: LyricsState, offset: float) -> LyricsState:
    """음절 시각을 출력 시각으로. 합성용 정리가 음절 시각에서 음표를 나누므로 음표와 같은 축에 있어야 한다."""
    if not offset or ly.is_empty:
        return ly
    t = {k: replace(x, start=None if x.start is None else x.start - offset, end=None if x.end is None else x.end - offset)
         for k, x in ly.alignment.timings.items()}
    return replace(ly, alignment=replace(ly.alignment, timings=t))


VOICE_CURVE = "harmony-voice-curve"  # 비브라토를 잰 곡선: 화음 분석이 나눈 이 성부의 피치 궤적


def voice_vibratos(v: ST.Voice, span: tuple[float, float], offset: float) -> tuple[VB.Vibrato, ...]:
    """이 성부의 피치 궤적에서만 잰다. 섞인 보컬에서 잰 값을 성부에 나눠 주지 않는다. 겹친 소리라 파형으로 다시 재지 않는다."""
    from amp.engine.acoustics import vibrato as VA

    c = v.curve
    if c is None or len(c.f0_hz) < 20:
        return ()
    segs = VA.analyze(np.asarray(c.f0_hz, dtype=float), None, c.frame_rate, c.start_time, onsets=[n.start for n in v.notes])
    return tuple(VB.in_range(VB.from_segments(segs, offset=offset, model=VOICE_CURVE, version=VA.ANALYSIS_VERSION), (span[0] - offset, span[1] - offset)))


def prepare(region: ST.HarmonyRegion, tempo: TempoMap, options: HarmonyExportOptions, duration: float, title: str = "SONATLAS") -> Prepared:
    """내보낼 성부를 고르고 하나의 시간축으로 옮긴다. duration: 원곡 길이(초)."""
    if options.version != EDITED:
        r = region.result(options.version)
        if r is None:
            raise ValueError("고른 자동 분석 결과가 없습니다.")
        region = ST.region_from_result(region.region_id, r, region.name)
        options = replace(options, voices=())  # 자동 결과의 성부는 작업본 성부와 id가 다르다
    span = (region.start, region.end) if options.span is None else (max(region.start, min(options.span)), min(region.end, max(options.span)))
    if span[1] - span[0] < 0.02:
        raise ValueError("내보낼 범위가 이 화음 구간과 겹치지 않습니다.")
    axis = make_axis(tempo, options.timeline, span[0], span[1], duration)
    wanted = [v for v in region.voices if not options.voices or v.voice_id in options.voices]
    if not wanted:
        raise ValueError("내보낼 성부를 고르세요.")
    out, skipped = [], []
    base = options.base()
    folders = _unique([v.name for v in wanted])
    for v, folder in zip(wanted, folders):
        warn = []
        notes = []
        cut = 0
        for n in region.used_notes(v):
            limit = options.span is not None or options.timeline == REGION
            if limit and not span[0] - 1e-6 <= n.start < span[1]:
                cut += n.end > span[0] and n.start < span[1]
                continue
            notes.append(n.with_(start=max(0.0, n.start - axis.offset), end=n.end - axis.offset))
        if cut:
            warn.append(f"{v.name}: 범위 앞에서 시작해 걸쳐 있는 음표 {cut}개는 넣지 않았습니다.")
        excluded = len(v.notes) - len(region.used_notes(v))
        if excluded:
            warn.append(f"{v.name}: '제외'로 표시한 음표 {excluded}개는 넣지 않았습니다.")
        if not notes:
            skipped.append(v.name)
            continue
        an = AnalysisResult(duration=axis.length, tempo=axis.tempo, notes=(), pitch_curve=_shift_curve(v.curve, axis.offset))
        spans = tuple(s.shifted(-axis.offset) for s in region.protect.spans if s.applies_to(v.voice_id))  # 이 성부에 걸린 것만, 출력 시각으로
        proj = Project(analysis=an, score=Score(axis.tempo, notes), lyrics=_shift_lyrics(v.lyrics, axis.offset), protect=ProtectState(spans))
        picked, w = pick_notes(proj, base)
        status = {n.id: region.note_status(v, n) for n in v.notes}
        picked = [replace(n, status=status.get(n.id, "")) for n in picked]
        vibs = voice_vibratos(v, span, axis.offset) if options.vibrato != VB.NONE else ()
        out.append(VoiceOut(v, folder, proj, tuple(picked), tuple(warn), vibs, tuple(w)))
    if not out:
        raise ValueError("내보낼 음표가 없습니다.")
    return Prepared(region, options, axis, span, tuple(out), tuple(skipped), title)


# --- 보고 ----------------------------------------------------------------------------------


def _report(p: Prepared, fmt: str, voices, extra: list[ExportReport] | None = None) -> ExportReport:
    """extra: 성부마다 만든 보고. 있으면 음표를 고르며 나온 경고는 그쪽 것을 쓴다."""
    rep = ExportReport(LABELS[fmt], source="user" if p.options.version == EDITED else "auto",
                       range=None if p.options.span is None else p.span)
    for v in voices:
        rep.warnings += v.warnings
        if extra is None:
            rep.warnings += [f"{v.voice.name}: {w}" for w in v.picked]
    for r in extra or ():
        rep.lyrics += r.lyrics
        rep.extended += r.extended
        rep.gaps_closed += r.gaps_closed
    rep.info.append(f"시간축: {TIMELINE_LABELS[p.options.timeline]}")
    used = CA.used_results(p.region)
    labels = list(dict.fromkeys(x for r in used if (x := (r.meta.get("input") or {}).get("label"))))
    if labels:
        rep.info.append("화음을 분석한 소리: " + ", ".join(labels))
    rep.warnings += dict.fromkeys(x for r in used for x in CA.of_result(r))
    if p.options.timeline == REGION:
        rep.info.append(f"구간 시작은 원곡 {p.span[0]:.3f}초이고, 그 마디의 {p.axis.tempo.bar_beat(0.0)[1]:.2f}박 자리입니다.")
    if p.skipped and len(voices) == len(p.voices):
        rep.warnings.append("음표가 없어 넣지 않은 성부: " + ", ".join(p.skipped))
    if fmt != "json":
        rep.omitted += _phone_note(p, voices)
    return rep


def _phone_note(p: Prepared, voices) -> list[str]:
    """음소 시각이 있는 프로젝트에서만 나오는 안내. 음소 시각을 담는 것은 JSON과 CSV의 음절표뿐이다."""
    n = sum(any(e.time is not None for e in x.edges) for v in voices for x in v.voice.lyrics.guard.phones.values()) if p.options.lyrics else 0
    return [f"음소 시각 {n}음절 (JSON과 CSV의 '{CSV_EXTRA['syllables']}'에만 담깁니다)"] if n else []


def _phones(p: Prepared, ly, sid: str) -> list[dict]:
    """음절 안에서 시각을 아는 묶음. 경계를 하나도 모르거나 지금의 발음과 맞지 않으면 비운다."""
    if (x := ly.guard.phones.get(sid)) is None or PH.problem(ly, sid) or all(e.time is None for e in x.edges):
        return []
    return [{"symbols": list(q.symbols), "start": round(q.start - p.axis.offset, 4), "end": round(q.end - p.axis.offset, 4), "start_by": q.start_by, "end_by": q.end_by, "locked": x.locked, "confirmed": x.confirmed}
            for q in PH.parts(ly, sid)]


def _merge_reports(rep: ExportReport, named: list[tuple[str, ExportReport]]) -> ExportReport:
    for name, r in named:
        rep.warnings += [f"{name}: {w}" for w in r.warnings]
        rep.info += [f"{name}: {x}" for x in r.info]
        rep.omitted += [x for x in r.omitted if x not in rep.omitted]
    rep.warnings = list(dict.fromkeys(rep.warnings))
    return rep


# --- MIDI ----------------------------------------------------------------------------------


def _overlaps(notes) -> int:
    ns = sorted(notes, key=lambda n: (n.start, n.pitch))
    return sum(1 for a, b in zip(ns, ns[1:]) if b.start < a.end - 1e-6)


@dataclass(frozen=True)
class _Check:
    """원래 음표와 파일을 견줄 때 필요한 것."""

    logs: list[list]
    synth: SynthPrep | None
    tm: object
    default_lyric: str = ""
    grid_limit: bool = False
    ids: list | None = None
    prepared: tuple = ()  # 트랙마다 작성기에 넘긴 음표 (amp.export.guard)
    grids: list | None = None
    tempo: TempoMap | None = None  # 악보의 템포와 4분음표 칸 수 (실제 시각 우선이면 곡의 템포 맵과 다르다)
    div: int = 4


def _guided(p: Prepared) -> SynthPrep | None:
    s = p.options.synth
    return s if s is not None and s.guided else None


def _midi(p: Prepared, voices: tuple[VoiceOut, ...]) -> tuple[bytes, ExportReport, tuple[Track, ...], _Check]:
    o = p.options.base()
    rep = _report(p, "midi", voices, [])
    _pts, bpb, unit = tempo_points(voices[0].project)
    tm = None
    tracks, logs, ids, prepared = [], [], [], []
    bad = 0
    enc = F.lyric_encoding(o)
    for v, ch in zip(voices, MIDI_CHANNELS):
        warn = list(v.picked)
        logs.append([])
        notes, tm, lines = for_export(v.project, list(v.notes), o, warn, logs[-1])
        rep.warnings += [f"{v.voice.name}: {w}" for w in warn]
        rep.info += [f"{v.voice.name}: {x}" for x in lines]
        prepared.append(tuple(notes))
        notes, cut = F.trim_same_pitch(notes)
        ids.append([n.id for n in notes])
        if cut:
            rep.warnings.append(f"{v.voice.name}: 같은 음이 겹친 {cut}곳에서 앞 음표를 줄였습니다.")
        curve = v.project.analysis.pitch_curve if o.pitch != "none" else None
        over = _overlaps(notes) if curve is not None or o.vibrato != VB.NONE else 0
        if over:
            rep.warnings.append(f"{v.voice.name}: 겹친 음표가 {over}쌍 있어 피치 벤드를 넣지 않았습니다 (벤드는 채널의 모든 음을 함께 움직입니다).")
            curve = None
        vo = replace(o, vibratos=v.vibratos, vibrato=VB.NONE if over else o.vibrato)
        one = ExportReport("MIDI", log=logs[-1])
        ev, b = F.midi_events(notes, curve, tm, vo, one, v.voice.name, ch, shape=v.project.analysis.pitch_curve)
        rep.lyrics += one.lyrics
        rep.extended += one.extended
        rep.info += [f"{v.voice.name}: {x}" for x in one.info]
        rep.warnings += [f"{v.voice.name}: {x}" for x in one.warnings]
        bad += b
        tracks.append(ev)
        rep.notes += len(notes)
    if bad:
        rep.warnings.append(f"가사 {bad}개에 {enc.upper()}로 쓸 수 없는 글자가 있어 '?'로 바꿨습니다.")
    rep.info.append(f"성부마다 트랙과 채널을 따로 씁니다 (채널 {', '.join(str(c + 1) for _v, c in zip(voices, MIDI_CHANNELS))}).")
    rep.info.append(f"트랙 이름·가사 인코딩: {enc.upper()}")
    if o.pitch != "none":
        rep.info.append(f"피치 벤드 범위 ±{F.BEND_RANGE}반음 (채널마다 RPN으로 설정, 음표 끝마다 0으로 되돌림)")
    else:
        rep.omitted.append("실제 피치 곡선")
    rep.omitted += ["음표 점수·검토 상태·수정 여부", "발음 표기·IPA"]
    data = midi_bytes(p.title, tm, bpb, unit, tracks, enc)
    return data, rep, read_midi(data, tm, enc), _Check(logs, o.synth, tm, ids=ids, prepared=tuple(prepared))


# --- USTX·UFData ---------------------------------------------------------------------------


def _ustx(p: Prepared, voices) -> tuple[bytes, ExportReport, tuple[Track, ...], _Check]:
    o = replace(p.options.base(), synth=_guided(p))  # 기존 방식의 정리는 USTX에 쓰지 않는다
    doc, reps = None, []
    for i, v in enumerate(voices):
        d, r = ustx.build(v.project, replace(o, vibratos=v.vibratos), p.title, (list(v.notes), list(v.picked)))
        reps.append((v.voice.name, r))
        track = {**d["tracks"][0], "track_name": v.voice.name}
        part = {**d["voice_parts"][0], "name": v.voice.name, "track_no": i}
        if doc is None:
            doc = {**d, "tracks": [track], "voice_parts": [part]}
        else:
            doc["tracks"].append(track)
            doc["voice_parts"].append(part)
    rep = _merge_reports(_report(p, "ustx", voices, [r for _n, r in reps]), reps)
    if p.options.synth is not None and o.synth is None:
        rep.info.append("USTX에는 '보컬 합성용 정리'를 쓰지 않습니다 (같은 음절의 빈틈만 메웁니다).")
    rep.notes = sum(len(x["notes"]) for x in doc["voice_parts"])
    data = ustx.dumps(doc).encode("utf-8")
    tm = ustx.tick_map(voices[0].project)
    return data, rep, read_ustx(data, tm), _Check([r.log for _n, r in reps], o.synth, tm, ustx.DEFAULT_LYRIC, ids=[r.final_ids for _n, r in reps],
                                                  prepared=tuple(r.prepared for _n, r in reps))


def _ufdata(p: Prepared, voices) -> tuple[bytes, ExportReport, tuple[Track, ...], _Check]:
    o = p.options.base()
    doc, reps = None, []
    for v in voices:
        d, r = ufdata.build(v.project, o, p.title, (list(v.notes), list(v.picked)))
        reps.append((v.voice.name, r))
        track = {**d["project"]["tracks"][0], "name": v.voice.name}
        if doc is None:
            doc = d
            doc["project"]["tracks"] = [track]
        else:
            doc["project"]["tracks"].append(track)
    rep = _merge_reports(_report(p, "ufdata", voices, [r for _n, r in reps]), reps)
    rep.notes = sum(len(t["notes"]) for t in doc["project"]["tracks"])
    data = ufdata.dumps(doc).encode("utf-8")
    tm = ufdata.tick_map(voices[0].project, o)
    return data, rep, read_ufdata(data, tm), _Check([r.log for _n, r in reps], o.synth, tm, ids=[r.final_ids for _n, r in reps],
                                                    prepared=tuple(r.prepared for _n, r in reps))


# --- MusicXML ------------------------------------------------------------------------------


def _musicxml(p: Prepared, voices) -> tuple[bytes, ExportReport, tuple[Track, ...], _Check]:
    rep = _report(p, "musicxml", voices)
    o = p.options.base()
    tempo, div = F.xml_axis(p.axis.tempo, o, rep)
    grids, reps, prepared = [], [], []
    for v in voices:
        r = ExportReport("MusicXML")
        notes, lines = for_plain(v.project, list(v.notes), o, r.warnings, r.log)
        r.info += lines
        prepared.append(tuple(notes))
        grids.append(F.xml_grid(notes, tempo, o, r, div))
        reps.append((v.voice.name, r))
    bar = F.xml_bar_div(tempo, div)
    first = min(0, min(math.floor(g[0][0] / bar) for g in grids))  # 마디 1 = 곡의 첫 마디(원곡 기준) 또는 구간이 시작하는 마디
    n_bars = max(math.ceil(g[-1][1] / bar) for g in grids) - first
    parts, tracks = [], []
    for i, (v, g, (_n, r)) in enumerate(zip(voices, grids, reps)):
        parts.append((v.voice.name, F.xml_measures(g, tempo, first, n_bars, r, with_tempo=i == 0, div=div)))
        tracks.append(Track(v.voice.name, tuple((tempo.time_at(a / div), tempo.time_at(b / div), int(k), ly or "") for a, b, k, ly, _e, _id in g)))
        rep.lyrics += r.lyrics
        rep.extended += r.extended
    _merge_reports(rep, reps)
    rep.notes = sum(len(g) for g in grids)
    rep.info.append("모든 성부의 마디 수와 시작 위치를 같게 맞췄습니다.")
    rep.omitted += [*F.xml_omitted(div, o.score_time == "clock"), *(["비브라토 속도·폭"] if p.options.vibrato != VB.NONE else [])]
    return F.xml_document(parts, p.title).encode("utf-8"), rep, tuple(tracks), _Check([r.log for _n, r in reps], _guided(p), BeatTickMap(tempo), grid_limit=True, ids=[[x[5] for x in g] for g in grids],
                                                                                          prepared=tuple(prepared), grids=grids, tempo=tempo, div=div)


# --- JSON·CSV ------------------------------------------------------------------------------


def _note_rows(p: Prepared, v: VoiceOut) -> list[dict]:
    reg = p.region
    by_id = {n.id: n for n in v.voice.notes}
    rows = []
    for x in v.notes:
        n = by_id[x.id]
        i = reg.info(n)
        rows.append({"id": x.id, "voice_id": v.voice.voice_id, "voice": v.voice.name, "start": round(x.start, 4), "end": round(x.end, 4),
                     "song_start": round(n.start, 4), "song_end": round(n.end, 4), "pitch": x.pitch, "lyric": x.lyric, "extend": x.extend,
                     "syllable_ids": list(x.syllable_ids), "status": reg.note_status(v.voice, n), "state": reg.note_state(v.voice, n),
                     "state_label": ST.STATE_LABELS[reg.note_state(v.voice, n)], "rule_score": None if i is None or i.score_kind else i.score,
                     **({"voicing": i.score} if i is not None and i.score_kind else {}),
                     "reasons": [] if i is None else list(i.reasons), "clipped": "" if i is None else i.clipped,
                     "estimated_start": None if i is None else i.est_start, "estimated_end": None if i is None else i.est_end})
    return rows


def _curve_window(p: Prepared, v: VoiceOut):
    """(출력 시각, 곡 시각, f0, 점수) — 내보낼 범위의 프레임만."""
    c = v.voice.curve
    if c is None:
        return np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0)
    t = c.start_time + np.arange(len(c)) / c.frame_rate
    ok = (t >= p.span[0] - 1e-6) & (t <= p.span[1] + 1e-6)
    return t[ok] - p.axis.offset, t[ok], np.asarray(c.f0_hz, dtype=float)[ok], np.asarray(c.confidence, dtype=float)[ok]


def _curve_scores(p: Prepared, v: VoiceOut, c) -> dict:
    """곡선의 점수. 모델의 유성 확률을 규칙 점수 칸에 적지 않는다. 두 방식이 섞인 성부는 뜻이 달라 비워 둔다 (v0.7.4.4)."""
    kind, values = p.region.score_kind(v.voice), [round(float(x), 3) for x in c]
    return {"rule_score": values} if not kind else {"rule_score": None, **({"voicing": values} if kind == VOICING_SCORE else {})}


def _activity(p: Prepared, v: VoiceOut) -> list[tuple[float, float]]:
    t, _s, f, _c = _curve_window(p, v)
    if not len(t):
        return []
    d = np.diff(np.r_[0, np.isfinite(f).astype(np.int8), 0])
    step = 1.0 / v.voice.curve.frame_rate
    return [(round(float(t[a]), 4), round(float(t[b - 1]) + step, 4)) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))]


def _syllables(p: Prepared, v: VoiceOut) -> list[dict]:
    ly = v.voice.lyrics
    known = {n.id for n in v.notes}
    out = []
    for s in ly.text.syllables:
        t = ly.alignment.timing(s.id)
        notes = [x for x in ly.alignment.linked_notes(s.id) if x in known]
        if p.options.span is not None and not notes and not (t.aligned and p.span[0] <= t.start < p.span[1]):
            continue
        e = ly.pronunciation.get(s.id)
        out.append({"id": s.id, "text": s.text, "start": round(t.start - p.axis.offset, 4) if t.aligned else None,
                    "end": round(t.end - p.axis.offset, 4) if t.aligned else None, "notes": notes,
                    "links_confirmed": bool(ly.alignment.links.get(s.id)) and all(k.confirmed for k in ly.alignment.links[s.id]),
                    "pronunciation": None if e is None else {"text": e.text, "ipa": e.ipa, "status": e.status, "source": e.source, "user_edited": e.user_edited},
                    **({"phones": ph} if (ph := _phones(p, ly, s.id)) else {})})
    return out


def _result_meta(r) -> dict:
    m = r.meta
    return {"result_id": r.result_id, "range": [r.start, r.end], "settings": r.settings.to_dict(), "model": m.get("model"), "input": m.get("input"),
            "versions": m.get("versions_code"), "algorithm": (m.get("info") or {}).get("algorithm"), "created": m.get("created"),
            "elapsed_s": m.get("elapsed_s"), "device": m.get("device"), "resources": m.get("resources")}


def _json(p: Prepared, voices) -> tuple[bytes, ExportReport, tuple[Track, ...], None]:
    from amp import __version__

    rep = _report(p, "json", voices)
    vs = []
    for v in voices:
        t, _s, f, c = _curve_window(p, v)
        if p.options.transpose:
            f = f * 2 ** (p.options.transpose / 12)
        rows = _note_rows(p, v)
        syl = _syllables(p, v) if p.options.lyrics else []
        rep.notes += len(rows)
        rep.lyrics += sum(1 for x in rows if x["lyric"])
        vs.append({"voice_id": v.voice.voice_id, "name": v.voice.name, "color": p.region.color(v.voice.voice_id),
                   "sources": [{"result_id": a, "voice_id": b} for a, b in v.voice.sources], "curve_edited": v.voice.curve_edited, "notes": rows,
                   "pitch": {"start": round(float(t[0]), 4) if len(t) else None, "frame_rate": v.voice.curve.frame_rate if v.voice.curve else None,
                             "f0_hz": [round(float(x), 3) if np.isfinite(x) else None for x in f],
                             **_curve_scores(p, v, c)},
                   "activity": [list(x) for x in _activity(p, v)],
                   "lyrics": {"text": v.voice.lyrics.text.text, "syllables": syl} if syl else None})
        if p.options.vibrato != VB.NONE:
            vs[-1]["vibrato"] = {"definitions": VB.DEFINITIONS, "segments": [{**x.record(), "note_ids": VB.notes_of(x, v.notes)} for x in v.vibratos]}
    shown = {v.voice.voice_id for v in voices}
    items = [{**it, "start": round(it["start"] - p.axis.offset, 4), "end": round(it["end"] - p.axis.offset, 4)} for it in review_items(p, shown)]
    doc = {"schema": SCHEMA, "schema_version": SCHEMA_VERSION, "app_version": __version__, "created": _now(), "title": p.title,
           "region": {"region_id": p.region.region_id, "name": p.region.name, "start": p.region.start, "end": p.region.end},
           "version": p.options.version, "timeline": {"kind": p.options.timeline, "offset_s": p.axis.offset, "span": list(p.span),
                                                      "note": "출력 시각 + offset_s = 원곡 시각"},
           "tempo": [{"time": round(t.time, 6), "bpm": t.bpm} for t in p.axis.tempo.points], "beats_per_bar": p.axis.tempo.beats_per_bar,
           "transpose": p.options.transpose, "voices": vs, "review_items": items, "results": [*(_result_meta(r) for r in p.region.results), *({**_result_meta(r), "scope": "voice"} for r in p.region.takes)],
           "notes_on_data": {"rule_score": "SONATLAS 규칙으로 계산한 점수입니다. 확률이 아닙니다.", "identity": IDENTITY_NOTE,
                             "pronunciation": "가사 글자에서 규칙으로 추정한 발음이며 실제 부른 발음을 인식한 값이 아닙니다.",
                             **({"voicing": VOICING_NOTE} if any(p.region.score_kind(v.voice) for v in voices) else {})}}
    data = json.dumps(doc, ensure_ascii=False, indent=1, allow_nan=False, default=F._json_default).encode("utf-8")
    back = json.loads(data.decode("utf-8"))
    tracks = tuple(Track(v["name"], tuple((n["start"], n["end"], n["pitch"], n["lyric"] or "") for n in v["notes"])) for v in back["voices"])
    return data, rep, tracks, None


def review_items(p: Prepared, voices: set[str]) -> list[dict]:
    """검토가 필요한 음표와 구간 (곡 시각)."""
    out = []
    for v in p.region.voices:
        if v.voice_id not in voices:
            continue
        for n in p.region.used_notes(v):
            st = p.region.note_state(v, n)
            if st in (ST.REVIEW, ST.UNCERTAIN, ST.REDO) and p.span[0] - 1e-6 <= n.start < p.span[1]:
                i = p.region.info(n)
                out.append({"kind": "note", "start": n.start, "end": n.end, "voice_ids": [v.voice_id], "note_id": n.id, "state": st,
                            "reasons": [REASONS[k][0] for k in (i.reasons if i else ())]})
    r = p.region.result()
    for it in [*(r.items if r else ()), *CA.region_items(p.region)]:
        if it["end"] > p.span[0] and it["start"] < p.span[1]:
            out.append({"kind": it["kind"], "start": it["start"], "end": it["end"], "voice_ids": list(it.get("voice_ids", ())), "note_id": None,
                        "state": ST.UNCERTAIN if REASONS[it["kind"]][1] >= 2 else ST.REVIEW, "reasons": [REASONS[it["kind"]][0]]})
    return sorted(out, key=lambda x: (x["start"], x["kind"]))


def _csv_bytes(header, rows, bom: bool) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(header)
    w.writerows(rows)
    return buf.getvalue().encode("utf-8-sig" if bom else "utf-8")


def _csv_tables(p: Prepared, voices) -> list[tuple[str, bytes, ExportReport, tuple[Track, ...]]]:
    from amp.engine.acoustics import vibrato as VA

    out = []
    names = {v.voice.voice_id: v.voice.name for v in voices}
    bom = p.options.csv_bom
    model = any(p.region.score_kind(v.voice) for v in voices)  # M0TET 결과가 있을 때만 유성 확률 열을 더한다
    fmt = lambda x, nd=4: "" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"  # noqa: E731
    off = p.axis.offset
    for table in CSV_TABLES:
        if table not in p.options.csv_tables:
            continue
        rep = _report(p, "csv", voices)
        rep.format = f"CSV · {CSV_TABLES[table]}"
        tracks: tuple[Track, ...] = ()
        if table == "notes":
            rows = [r for v in voices for r in _note_rows(p, v)]
            rows.sort(key=lambda r: (r["start"], r["voice"]))
            rep.notes = len(rows)
            data = _csv_bytes(["voice_id", "voice", "note_id", "start_s", "end_s", "duration_s", "song_start_s", "pitch_midi", "lyric", "extend", "status",
                               "state", "rule_score", "reasons", *(["voicing"] if model else [])],
                              [[r["voice_id"], r["voice"], r["id"], fmt(r["start"]), fmt(r["end"]), fmt(r["end"] - r["start"]), fmt(r["song_start"]), r["pitch"],
                                r["lyric"] or "", int(r["extend"]), r["status"], r["state_label"], fmt(r["rule_score"], 3),
                                " / ".join(REASONS[k][0] for k in r["reasons"]), *([fmt(r.get("voicing"), 3)] if model else [])] for r in rows], bom)
            tracks = tuple(Track(v.voice.name, tuple((n.start, n.end, n.pitch, n.lyric or "") for n in v.notes)) for v in voices)
        elif table == "pitch":
            rows = []
            for v in voices:
                t, s, f, c = _curve_window(p, v)
                m = cents(f) / 100 + p.options.transpose
                kind = p.region.score_kind(v.voice)
                rows += [[v.voice.voice_id, v.voice.name, fmt(float(a), 3), fmt(float(b), 3), fmt(float(x) * 2 ** (p.options.transpose / 12), 3), fmt(float(y), 3), "" if kind else fmt(float(z), 3),
                          *([fmt(float(z), 3) if kind == VOICING_SCORE else ""] if model else [])]
                         for a, b, x, y, z in zip(t, s, f, m, c) if np.isfinite(x)]
            data = _csv_bytes(["voice_id", "voice", "time_s", "song_time_s", "f0_hz", "midi", "rule_score", *(["voicing"] if model else [])], rows, bom)
        elif table == "activity":
            data = _csv_bytes(["voice_id", "voice", "start_s", "end_s", "duration_s"],
                              [[v.voice.voice_id, v.voice.name, fmt(a), fmt(b), fmt(b - a)] for v in voices for a, b in _activity(p, v)], bom)
        elif table == "intervals":
            rows = []
            for i, a in enumerate(voices):
                for b in voices[i + 1:]:
                    for s in IV.segments(p.region, a.voice.voice_id, b.voice.voice_id):
                        if p.span[0] - 1e-6 <= s.start < p.span[1]:
                            rows.append([a.voice.name, b.voice.name, fmt(s.start - off), fmt(s.end - off), fmt(s.duration), s.semitones, fmt(s.cents, 1), s.name, int(s.uncertain)])
            rows.sort(key=lambda r: float(r[2]))
            data = _csv_bytes(["voice_a", "voice_b", "start_s", "end_s", "duration_s", "semitones", "cents", "interval", "uncertain"], rows, bom)
        elif table == "vibrato" and p.options.vibrato != VB.NONE:
            rep.info.append("비브라토는 성부 피치 궤적으로만 쟀습니다. extent_cents는 한쪽 진폭, extent_pp_cents는 봉우리 간 폭입니다.")
            data = _csv_bytes(["voice_id", "voice", *VB.COLUMNS, "note_ids"],
                              [[v.voice.voice_id, v.voice.name, *VB.row(x), " ".join(VB.notes_of(x, v.notes))] for v in voices for x in v.vibratos], bom)
        elif table == "vibrato":
            rows = []
            for v in voices:
                t, s, f, _c = _curve_window(p, v)
                if len(f) < 20:
                    continue
                for g in VA.analyze(f, None, v.voice.curve.frame_rate, float(s[0]), onsets=[n.start for n in v.voice.notes]):
                    rows.append([v.voice.name, fmt(g.start - off), fmt(g.end - off), fmt(g.rate_hz, 2), fmt(g.extent_cents, 1), fmt(g.cycles, 1), g.status, g.reason])
            rep.info.append("비브라토는 성부 피치 궤적으로만 쟀습니다 (겹친 소리에서는 파형으로 다시 재지 않습니다).")
            data = _csv_bytes(["voice", "start_s", "end_s", "rate_hz", "extent_cents", "cycles", "status", "reason"], rows, bom)
        else:
            data = _csv_bytes(["start_s", "end_s", "song_start_s", "voices", "kind", "state", "reasons", "note_id"],
                              [[fmt(x["start"] - off), fmt(x["end"] - off), fmt(x["start"]), " / ".join(names[i] for i in x["voice_ids"] if i in names),
                                x["kind"], ST.STATE_LABELS[x["state"]], " / ".join(x["reasons"]), x["note_id"] or ""] for x in review_items(p, set(names))], bom)
        out.append((table, data, rep, tracks))
    if "syllables" in p.options.csv_tables and p.options.lyrics:
        out.append(("syllables", *_syllable_table(p, voices, bom, fmt), ()))
    elif p.options.lyrics and any(e.user_edited for v in voices for e in v.voice.lyrics.pronunciation.values()) and out:
        out[0][2].omitted.append(f"음절별 시각과 발음 (CSV 표에서 '{CSV_EXTRA['syllables']}'을 켜면 들어갑니다)")
    return out


def _syllable_table(p: Prepared, voices, bom: bool, fmt) -> tuple[bytes, ExportReport]:
    """원문·시각·발음·연결을 음절마다 한 줄. 시각이 없는 음절도 빈칸으로 남긴다."""
    rep = _report(p, "csv", voices)
    rep.format = f"CSV · {CSV_EXTRA['syllables']}"
    rows, phones = [], []
    rep.omitted = [x for x in rep.omitted if x not in _phone_note(p, voices)]  # 이 표에는 담긴다
    for v in voices:
        ly = v.voice.lyrics
        for x in _syllables(p, v):
            e = ly.pronunciation.get(x["id"])
            phones.append(" ".join(f"{''.join(q['symbols'])}:{fmt(q['start'])}-{fmt(q['end'])}" for q in x.get("phones", ())))
            a, b = x["start"], x["end"]
            rows.append([v.voice.voice_id, v.voice.name, x["id"], ly.text.index[x["id"]][0] + 1, x["text"], fmt(a), fmt(b),
                         fmt(None if a is None else a + p.axis.offset), "" if e is None else e.text, "" if e is None else e.ipa, "" if e is None else e.language,
                         "" if e is None else e.status, "" if e is None else ("user" if e.user_edited else e.source), int(x["id"] in ly.guard.locks), " ".join(x["notes"])])
    rep.lyrics = len(rows)
    rep.info.append("발음은 가사 글자에서 추정했거나 직접 정한 값입니다. 부른 소리를 들은 결과가 아닙니다.")
    head = ["voice_id", "voice", "syllable_id", "line", "text", "start_s", "end_s", "song_start_s", "pronunciation", "ipa", "language", "pron_status", "pron_source", "locked", "note_ids"]
    if any(phones):
        head, rows = [*head, "phones"], [[*r, q] for r, q in zip(rows, phones)]
        rep.info.append("phones 열에는 시각을 재거나 직접 정한 음소 묶음만 있습니다. 경계를 모르는 음소는 앞뒤와 묶어 적습니다.")
    return _csv_bytes(head, rows, bom), rep


# --- WAV -----------------------------------------------------------------------------------


def _render(p: Prepared, v: VoiceOut) -> np.ndarray:
    sr = p.options.sample_rate
    curve = v.project.analysis.pitch_curve  # 이미 출력 시각
    if p.options.transpose and curve is not None:
        curve = PitchCurve(curve.start_time, curve.frame_rate, curve.f0_hz * 2 ** (p.options.transpose / 12), curve.confidence)
    return VG.render_voice(v.notes, curve, int(round(p.axis.length * sr)), sr, timbre=p.options.timbre, mode=p.options.guide_mode)


def _wav(p: Prepared, voices, mixdown: bool) -> tuple[bytes, ExportReport, tuple[Track, ...]]:
    rep = _report(p, "wav", voices)
    rep.notes = sum(len(v.notes) for v in voices)
    y, cut = VG.mix([_render(p, v) for v in voices], [v.voice.gain_db for v in voices] if mixdown else None)
    rep.info += [VG.NOTICE, f"{VG.TIMBRES[p.options.timbre]}, {VG.MODES[p.options.guide_mode]}, {p.options.sample_rate}Hz 모노 24비트, 길이 {len(y) / p.options.sample_rate:.3f}초"]
    if cut:
        rep.info.append(f"소리가 넘치지 않게 전체를 {cut:.1f}dB 줄였습니다.")
    title = f"{p.title} - {'합성 가이드 믹스' if len(voices) > 1 else voices[0].voice.name + ' 합성 가이드'}"
    tracks = tuple(Track(v.voice.name, tuple((n.start, n.end, n.pitch, n.lyric or "") for n in v.notes)) for v in voices)
    return VG.wav_bytes(y, p.options.sample_rate, title), rep, tracks


# --- 묶기 ----------------------------------------------------------------------------------

_BUILD = {"midi": _midi, "ustx": _ustx, "ufdata": _ufdata, "musicxml": _musicxml, "json": _json}
COMBINED_NAMES = {"midi": "multitrack", "ustx": "multitrack", "ufdata": "multitrack", "musicxml": "score", "json": "harmony", "csv": "harmony", "wav": "guide_mix"}


def build(p: Prepared, fmt: str, voices: tuple[VoiceOut, ...] | None = None, stem: str | None = None) -> list[OutFile]:
    """한 형식의 파일. voices를 비우면 모든 성부를 한 파일(다중 트랙)로 만든다. CSV는 표마다 파일이 하나씩 나온다."""
    if fmt not in EXT and fmt not in LYRIC_LABELS:
        raise ValueError(f"알 수 없는 형식: {fmt}")
    vs = p.voices if voices is None else voices
    if fmt == "lrc":
        return [f for v in vs if _timed(p, v) and (f := _lrc(p, v, stem)).report.lyrics]
    said: list[str] = []
    if fmt in sung.FORMATS:
        vs, said = _sung(p, vs, fmt)
    stem = stem or (COMBINED_NAMES[fmt] if voices is None or len(vs) > 1 else vs[0].folder)
    ids = tuple(v.voice.voice_id for v in vs)
    if fmt == "csv":
        return [OutFile(f"{stem}_{t}.csv", fmt, d, r, tr, ids) for t, d, r, tr in _csv_tables(p, vs)]
    if fmt == "wav":
        d, r, tr = _wav(p, vs, len(vs) > 1)
        return [OutFile(f"{stem}_guide.wav" if len(vs) == 1 else f"{stem}.wav", fmt, d, r, tr, ids)]
    if fmt == "midi" and len(vs) > len(MIDI_CHANNELS):  # 채널이 모자라면 파일을 나눈다
        out = []
        k = len(MIDI_CHANNELS)
        for n, i in enumerate(range(0, len(vs), k), 1):
            d, r, tr, ck = _midi(p, vs[i:i + k])
            r.info += said
            r.warnings.append(f"MIDI 채널이 모자라 성부 {len(vs)}개를 파일 여러 개로 나눴습니다 ({n}번째).")
            out.append(_checked(p, OutFile(f"{stem}{'' if n == 1 else f'_{n}'}.mid", fmt, d, r, tr, ids[i:i + k]), vs[i:i + k], ck))
        return out
    d, r, tr, ck = _BUILD[fmt](p, vs)
    r.info += said
    if fmt != "json":
        r.info.append(COMPAT_NOTE)
    loss = score_loss.ways(ck.prepared, p.axis.tempo, p.options.base(), from_zero=True) if fmt == "musicxml" else ()
    return [_checked(p, OutFile(stem + EXT[fmt], fmt, d, r, tr, ids, loss=loss), vs, ck)]


def _sung(p: Prepared, voices, fmt: str) -> tuple[tuple[VoiceOut, ...], list[str]]:
    """음표에 적을 글자만 바꾼 사본 (가사 표기 '발음대로'). 원문 그대로면 받은 성부를 그대로 돌려준다."""
    out, info = [], []
    for v in voices:
        project, notes, lines, said = sung.apply(v.project, v.notes, p.options.base(), fmt)
        info += [f"{v.voice.name}: {x}" for x in lines]
        out.append(replace(v, project=project, notes=tuple(notes), warnings=(*v.warnings, *(f"{v.voice.name}: {x}" for x in said))) if lines or said else v)
    return tuple(out), info


def _timed(p: Prepared, v: VoiceOut) -> bool:
    return p.options.lyrics and any(t.start is not None for t in v.project.lyrics.alignment.timings.values())


def _lrc(p: Prepared, v: VoiceOut, stem: str | None) -> OutFile:
    """성부 하나의 가사. 시각은 다른 형식과 같은 출력 시각이고, 고른 구간 밖의 줄은 넣지 않는다."""
    span = None if p.options.span is None else (p.span[0] - p.axis.offset, p.span[1] - p.axis.offset)
    f = F.build_lrc(v.project, replace(p.options.base(), range=span), f"{p.title} - {v.voice.name}")
    f.report.warnings = [f"{v.voice.name}: {w}" for w in f.report.warnings]
    f.report.info.append(f"시간축: {TIMELINE_LABELS[p.options.timeline]}")
    f.report.omitted += ["발음 표기·IPA", *_phone_note(p, (v,))]
    return replace(f, path=f"{stem or v.folder}.lrc", voices=(v.voice.voice_id,))


def _checked(p: Prepared, f: OutFile, voices, ck: _Check | None) -> OutFile:
    if ck is None:
        return f
    f.report.log = [c for log in ck.logs for c in log]
    guard = G.Input(ck.prepared, p.options.base(), F.lyric_encoding(p.options.base()), ck.grids, ck.tempo or p.axis.tempo, [v.voice.name for v in voices], ck.div)
    return compared(f, [list(v.notes) for v in voices], [v.project for v in voices], ck.logs, ck.synth, ck.tm, ck.default_lyric, ck.grid_limit, ck.ids, guard)


def build_package(p: Prepared, formats, combined: bool = True, individual: bool = True, progress=None, is_cancelled=None) -> list[OutFile]:
    """여러 형식을 한 번에. 다중 트랙 파일은 맨 위에, 성부별 파일은 성부 폴더에. 마지막은 목록 파일(manifest.json)."""
    report = progress or (lambda f, m: None)
    jobs = [(f, None) for f in formats if combined and f not in LYRIC_LABELS] + [(f, v) for v in p.voices for f in formats if individual or f in LYRIC_LABELS]
    files: list[OutFile] = []
    for i, (fmt, v) in enumerate(jobs):
        if is_cancelled and is_cancelled():
            raise AnalysisCancelled("내보내기를 취소했습니다.")
        report(i / max(1, len(jobs)), f"{(LABELS | LYRIC_LABELS)[fmt]} 만드는 중" + (f" ({v.voice.name})" if v else ""))
        got = build(p, fmt, None if v is None else (v,))
        files += [replace(x, path=f"{v.folder}/{x.path}") for x in got] if v is not None else got
    if not files:
        raise ValueError("시각이 있는 가사가 없어 LRC를 만들 수 없습니다. 가사 시간을 맞추거나 음표에서 시간을 가져오세요.")
    files.append(OutFile("manifest.json", "json", _manifest(p, files), ExportReport("목록")))
    report(1.0, f"파일 {len(files)}개")
    return files


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _manifest(p: Prepared, files: list[OutFile]) -> bytes:
    from amp import __version__

    doc = {"schema": SCHEMA + "_manifest", "schema_version": SCHEMA_VERSION, "app_version": __version__, "created": _now(), "title": p.title,
           "region": {"region_id": p.region.region_id, "name": p.region.name, "start": p.region.start, "end": p.region.end},
           "version": p.options.version, "timeline": p.options.timeline, "timeline_label": TIMELINE_LABELS[p.options.timeline], "offset_s": p.axis.offset,
           "span": list(p.span), "voices": [{"voice_id": v.voice.voice_id, "name": v.voice.name, "folder": v.folder, "notes": len(v.notes)} for v in p.voices],
           "skipped_voices": list(p.skipped),
           "files": [{"path": f.path, "format": f.fmt, "voices": list(f.voices), "notes": f.report.notes, "sha256": hashlib.sha256(f.data).hexdigest(),
                      "warnings": f.report.warnings, "omitted": f.report.omitted} for f in files],
           "about": [IDENTITY_NOTE, COMPAT_NOTE, "WAV 파일은 " + VG.NOTICE + "입니다."]}
    return json.dumps(doc, ensure_ascii=False, indent=1).encode("utf-8")


def write_package(files: list[OutFile], parent: str | os.PathLike, name: str, is_cancelled=None, given: G.Consent | None = None) -> Path:
    """parent 아래 새 폴더에 모두 쓴다. 있던 폴더는 건드리지 않고 이름 뒤에 번호를 붙인다.

    음표나 가사를 잃는 파일이 하나라도 있으면 폴더를 만들지 않는다 (given: 앞 음 줄이기 동의). 도중에 실패해도 일부만 남지 않는다."""
    G.check_files(files, given)
    from amp.core.fileio import storage_error
    from amp.project.layout import unique_folder

    parent = Path(parent)
    tmp = None
    try:
        parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix=".sonatlas-export-", dir=parent))
        for f in files:
            if is_cancelled and is_cancelled():
                raise AnalysisCancelled("내보내기를 취소했습니다.")
            atomic_write_bytes(tmp / f.path, f.data)
        for f in files:  # 이름을 확정하기 전에 디스크에 쓴 것을 다시 읽어 견준다
            if (tmp / f.path).read_bytes() != f.data:
                raise StorageError(f"쓴 내용이 만든 내용과 달라 내보내기를 멈췄습니다: {f.path}")
        final = unique_folder(parent, name)
        os.replace(tmp, final)
    except OSError as e:
        raise storage_error(e, parent) from e
    finally:
        if tmp is not None and tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
    for f in files:
        f.report.path = str(final / f.path)
    return final

