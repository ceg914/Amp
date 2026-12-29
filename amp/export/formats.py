"""MIDI·MusicXML·JSON·CSV·LRC 내보내기.

형식마다 담을 수 있는 정보가 다르다. 담지 못한 정보는 ExportReport.omitted에 적고, 모든 정보는 JSON으로 함께 저장할 수 있다.
- MIDI(mido, SMF type 1): 음표·음높이·시각(틱)·템포 변화·박자표·트랙 이름, 가사는 lyrics 메타 이벤트(UTF-8).
  피치 곡선을 넣으면 피치 벤드(범위 ±12반음, RPN 0)로 넣는다. 음표 신뢰도·발음·멜리스마 판정은 담지 못한다.
- MusicXML 3.1 partwise: 16분음표 격자로 맞춰(양자화) 마디·붙임줄·쉼표로 적는다. 가사는 <lyric>, 멜리스마는 extend·이음줄.
  실제 시각·피치 곡선은 담지 못하고, 16분음표보다 짧은 차이는 잃는다. 이명동음은 올림표(♯)로만 적는다.
- JSON: 피치·음표(상태·신뢰도)·가사·발음·멜리스마·분석 정보 전부.
- CSV: 음표별·음절별 표 두 개 (Windows Excel이 한글을 읽도록 UTF-8 BOM).
- LRC: 가사 줄 시각(선택: 음절 시각 확장 표기 <mm:ss.xx>).
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
from dataclasses import replace
from datetime import datetime, timezone
from xml.sax.saxutils import escape

import numpy as np

from amp.export import guard as G
from amp.export import score_loss, sung
from amp.export import vibrato as VB
from amp.export.common import (
    BeatTickMap,
    ExportNote,
    ExportOptions,
    ExportReport,
    first_note_info,
    note_range,
    pick_notes,
    range_text,
    tempo_points,
)
from amp.export.files import OutFile, Track, compared, midi_bytes, read_midi, read_musicxml, sibling, write_unchecked

SHARP_NAMES = (("C", 0), ("C", 1), ("D", 0), ("D", 1), ("E", 0), ("F", 0), ("F", 1), ("G", 0), ("G", 1), ("A", 0), ("A", 1), ("B", 0))
DIV = 4  # MusicXML divisions: 4분음표 = 4 (16분음표 격자)
FINE_DIV = 16  # 실제 시각 우선(v0.8.5): 64분음표 격자. 120BPM에서 한 칸 31ms
GRID_LABELS = {DIV: "16분음표", FINE_DIV: "64분음표"}
_NAMES = ("whole", "half", "quarter", "eighth", "16th", "32nd", "64th")
SCORE_TIMES = {"bars": "마디에 맞춘 악보", "fine": "마디에 맞추고 잘게 (64분음표)", "clock": "실제 시각 우선 (한 템포)"}
BEND_RANGE = 12


# --- MIDI ----------------------------------------------------------------------------


def trim_same_pitch(notes) -> tuple[list[ExportNote], int]:
    """같은 채널에서 같은 음이 겹치면 앞 음의 note_off가 뒤 음을 끊는다. 앞 음을 뒤 음 시작에서 끝낸다."""
    out: list[ExportNote] = []
    last: dict[int, int] = {}
    cut = 0
    for n in sorted(notes, key=lambda n: (n.start, n.pitch)):
        i = last.get(n.pitch)
        if i is not None and out[i].end > n.start:
            cut += 1
            if n.start - out[i].start < 1e-3:  # 같은 때 시작한 같은 음: 긴 쪽 하나만
                out[i] = replace(out[i], end=max(out[i].end, n.end), lyric=out[i].lyric or n.lyric)
                continue
            out[i] = replace(out[i], end=n.start)
        last[n.pitch] = len(out)
        out.append(n)
    return out, cut


def build_midi(project, options: ExportOptions) -> OutFile:
    from amp.export.synth_prep import for_export

    picked, warnings = pick_notes(project, options)
    project, picked, info, said = sung.apply(project, picked, options, "midi")
    warnings = [*warnings, *said]
    _pts, bpb, unit = tempo_points(project)
    log: list = []
    notes, tm, prep_lines = for_export(project, picked, options, warnings, log)
    prepared = tuple(notes)
    if options.synth is not None and options.synth.guided:  # 기존 방식은 0.7.4.1의 파일을 그대로 지킨다 (겹친 음을 잃는 것은 확인할 것으로 알린다)
        notes, cut = trim_same_pitch(notes)
        if cut:
            warnings = [*warnings, f"같은 음이 겹친 {cut}곳에서 앞 음표를 줄였습니다."]
    elif options.trim_overlaps:  # 사용자가 바뀔 끝 시각을 보고 이번 파일에만 동의했다
        notes, cut = trim_same_pitch(notes)
        if cut:
            warnings = [*warnings, f"동의한 대로 같은 음이 겹친 {cut}곳에서 앞 음표를 줄였습니다."]
    rep = ExportReport("MIDI", notes=len(notes), warnings=list(warnings), source=options.source, range=options.range, log=log)
    rep.info += [*prep_lines, *info]
    curve = project.analysis.pitch_curve if project.analysis is not None else None
    bend = options.pitch != "none" and curve is not None and options.source != "reference"
    enc = lyric_encoding(options)
    ext = options.midi_extend_lyric if options.midi_extend_lyric in ("-", "+") else ""
    ev, bad_lyrics = midi_events(notes, curve if bend else None, tm, options, rep, "Vocal", shape=curve)
    if bad_lyrics:
        rep.warnings.append(f"가사 {bad_lyrics}개에 {enc.upper()}로 쓸 수 없는 글자가 있어 '?'로 바꿨습니다.")
    rep.info += [f"가사 인코딩: {enc.upper()} (lyrics 메타 이벤트)",
                 f"음역: {range_text(note_range((n.pitch, n.end - n.start) for n in notes))}"]
    if (fi := first_note_info(notes, tm, bpb, unit)) is not None:
        rep.info.append(fi)
    data = midi_bytes("SONATLAS", tm, bpb, unit, [ev], enc)
    if rep.extended:
        rep.info.append(f"같은 음절을 이어 부르는 음표 {rep.extended}개의 가사: {ext!r}")
    melisma = "멜리스마 판정" + ("" if ext else " (같은 음절 음표는 가사 없이 이어짐)")
    rep.omitted += ["음표 신뢰도·수정 여부", "발음 표기·IPA", melisma]
    if not bend:
        rep.omitted.append("실제 피치 곡선")
        if options.vibrato == VB.PARAMS and any(c.kind == "vibrato" for c in log):
            rep.warnings.append(f"비브라토를 피치 벤드(±{BEND_RANGE}반음)로 넣었습니다. 재생기에 따라 벤드 범위 설정(RPN)을 무시할 수 있습니다.")
    else:
        rep.warnings.append(f"피치 곡선을 피치 벤드(±{BEND_RANGE}반음, 50ms 간격)로 넣었습니다. 재생기에 따라 벤드 범위 설정(RPN)을 무시할 수 있습니다.")
    return compared(OutFile("", "midi", data, rep, read_midi(data, tm, enc)), [picked], [project], [log], options.synth, tm,
                    ids=[[n.id for n in sorted(notes, key=lambda n: (n.start, n.pitch))]], guard=G.Input([prepared], options, encoding=enc))


def export_midi(project, path: str, options: ExportOptions) -> ExportReport:
    return write_unchecked([build_midi(project, options)], path)


def lyric_encoding(options: ExportOptions) -> str:
    return options.midi_lyric_encoding if options.midi_lyric_encoding in ("utf-8", "cp949") else "utf-8"


def midi_events(notes, curve, tm, options: ExportOptions, rep: ExportReport, name: str, channel: int = 0, shape=None) -> tuple[list, int]:
    """한 트랙의 (틱, 메시지) 목록과 인코딩하지 못한 가사 수. curve가 None이면 피치 벤드를 넣지 않는다.
    shape: 비브라토를 넣을 때 위상을 맞출 곡선. 피치 벤드를 켜면 곡선에 이미 흔들림이 있으므로 비브라토 구간의 간격만 좁힌다.
    벤드 범위 설정(RPN)·벤드·음표는 모두 이 트랙의 채널에만 쓴다."""
    import mido

    enc = lyric_encoding(options)
    ext = options.midi_extend_lyric if options.midi_extend_lyric in ("-", "+") else ""
    raw_name = name.encode(enc, errors="replace").decode("latin-1")  # mido는 메타 텍스트를 latin-1로 쓴다: 가사와 같은 인코딩의 바이트를 넣는다
    ev = [(0, mido.MetaMessage("track_name", name=raw_name))]
    bad_lyrics = 0
    vibs = VB.in_range(options.vibratos, options.range) if options.vibrato == VB.PARAMS and options.source != "reference" else None
    found = VB.on_notes(notes, vibs) if vibs else {}
    if vibs is not None:
        VB.tell(rep, vibs, len(found), {}, f"{'피치 곡선의 벤드를 ' + format(VB.BEND_STEP_S * 1000, '.0f') + 'ms 간격으로 적음' if curve is not None else '측정한 속도·한쪽 진폭의 사인으로 피치 벤드를 적음'}")
        rep.log += [VB.change(x, k, True) for k, xs in found.items() for x in xs]
    if curve is not None or found:  # 피치 벤드 범위 ±12반음 (RPN 0)
        for cc, val in ((101, 0), (100, 0), (6, BEND_RANGE), (38, 0), (101, 127), (100, 127)):
            ev.append((0, mido.Message("control_change", channel=channel, control=cc, value=val)))
    for n in notes:
        on, off = tm.tick(n.start), max(tm.tick(n.end), tm.tick(n.start) + 1)
        text = n.lyric if options.lyrics and n.lyric else (ext if options.lyrics and n.extend and ext else None)
        if text:
            # 고른 인코딩(UTF-8 / CP949)의 바이트를 그대로 넣는다
            raw = text.encode(enc, errors="replace")
            if enc != "utf-8" and raw.decode(enc, errors="replace") != text:
                bad_lyrics += 1
            ev.append((on, mido.MetaMessage("lyrics", text=raw.decode("latin-1"))))
            if n.lyric:
                rep.lyrics += 1
            else:
                rep.extended += 1
        ev.append((on, mido.Message("note_on", channel=channel, note=int(n.pitch), velocity=90)))
        ev.append((off, mido.Message("note_off", channel=channel, note=int(n.pitch), velocity=0)))
        if curve is not None:
            ev += _bends(n, curve, tm, options.transpose, channel, found.get(n.id, ()))
        elif n.id in found:
            ev += _vibrato_bends(n, found[n.id], shape, tm, channel)
    return ev, bad_lyrics


def _vibrato_bends(n, xs, shape, tm, channel: int) -> list:
    """음높이는 음표 그대로 두고 비브라토만 벤드로."""
    import mido

    out = []
    for x in xs:
        t = np.arange(x.start, x.end, VB.BEND_STEP_S)
        for ti, v in zip(t, VB.sine(x, shape, t)):
            out.append((tm.tick(float(ti)), mido.Message("pitchwheel", channel=channel, pitch=int(round(max(-1.0, min(1.0, v / BEND_RANGE)) * 8191)))))
        out.append((min(tm.tick(x.end), max(tm.tick(n.end), tm.tick(n.start) + 1)), mido.Message("pitchwheel", channel=channel, pitch=0)))
    return out


def _bends(n, curve, tm, offset: float = 0.0, channel: int = 0, fine=()) -> list:
    """fine: 간격을 좁혀 적을 비브라토 구간."""
    import mido

    out = []
    fr = curve.frame_rate
    step = max(1, int(round(0.05 * fr)))
    i0 = max(0, int((n.start - curve.start_time) * fr))
    i1 = min(len(curve.f0_hz), int((n.end - curve.start_time) * fr))
    last = None
    at = range(i0, i1, step)
    if fine:
        s = max(1, int(round(VB.BEND_STEP_S * fr)))
        at = sorted(set(at) | {i for x in fine for i in range(max(i0, math.ceil((x.start - curve.start_time) * fr)), min(i1, math.ceil((x.end - curve.start_time) * fr)), s)})
    for i in at:
        f = curve.f0_hz[i]
        if not np.isfinite(f) or f <= 0:
            continue
        semi = 69 + 12 * math.log2(f / 440.0) + offset - n.pitch
        val = int(round(max(-1.0, min(1.0, semi / BEND_RANGE)) * 8191))
        if val != last:
            out.append((tm.tick(curve.start_time + i / fr), mido.Message("pitchwheel", channel=channel, pitch=val)))
            last = val
    out.append((max(tm.tick(n.end), tm.tick(n.start) + 1), mido.Message("pitchwheel", channel=channel, pitch=0)))
    return out


# --- MusicXML ------------------------------------------------------------------------


def note_types(div: int) -> list[tuple[int, str, int]]:
    """(길이 div, 음표 이름, 점) 긴 것부터. 4분음표 = div."""
    out = []
    for i, name in enumerate(_NAMES):
        v = 4 * div >> i
        if v >= 1:
            out += ([(v + v // 2, name, 1)] if i and v >= 2 else []) + [(v, name, 0)]
    return out


def xml_axis(tempo, options: ExportOptions, rep: ExportReport | None = None):
    """악보의 (템포 맵, 4분음표 칸 수). 기본은 곡의 템포와 16분음표 격자다. 잘게(v0.9.2)는 마디와 템포를 그대로 두고 격자만 64분음표로 한다.

    실제 시각 우선이면 첫 템포 하나로 고정하고 64분음표 격자에 적는다. 마디 중간의 템포 변화를 마디 처음으로 당겨 읽는 프로그램에서도 시각이 밀리지 않고
    짧은 쉼이 남는다. 대신 템포가 바뀐 뒤의 마디선은 곡의 마디와 다르다."""
    if options.score_time == "fine":
        if rep is not None:
            rep.info.append("64분음표 격자로 적었습니다. 마디와 템포 변화는 곡과 같습니다.")
        return tempo, FINE_DIV
    if options.score_time != "clock":
        return tempo, DIV
    if rep is not None:
        rep.info.append("실제 시각 우선: 64분음표 격자와 한 템포로 적었습니다."
                        + (" 곡의 템포 변화를 적지 않아, 바뀐 뒤의 마디선은 곡의 마디와 다릅니다." if len(tempo.points) > 1 else ""))
    first = tempo.points[0]
    return type(tempo)((type(first)(first.time, round(first.bpm, 2)),), tempo.beats_per_bar, tempo.beat_unit), FINE_DIV  # 파일에 적는 자릿수로 맞춘다


def _split_value(d: int, div: int = DIV) -> list[int]:
    out = []
    types = note_types(div)
    while d > 0:
        for v, _t, _dot in types:
            if v <= d:
                out.append(v)
                d -= v
                break
    return out


def xml_grid(notes, tempo, options: ExportOptions, rep: ExportReport, div: int = DIV) -> list[list]:
    """음표를 격자(기본 16분음표)의 단성부로: [시작 div, 끝 div, 음높이, 가사, 이어짐, 음표 id]. 박 0 = 0 div."""
    q = []
    cell = GRID_LABELS[div]
    for n in sorted(notes, key=lambda x: (x.start, x.pitch)):
        a = int(round(tempo.beat_at(n.start) * div))
        b = int(round(tempo.beat_at(n.end) * div))
        if b <= a:
            b = a + 1
            rep.warnings.append(f"{n.start:.2f}초 음표가 {cell}보다 짧아 {cell}로 늘렸습니다.")
        q.append([a, b, n.pitch, n.lyric if options.lyrics else None, n.extend and options.lyrics, n.id])
    # 단성부: 겹치면 앞 음표를 줄이고, 같은 자리에서 시작하면 뒤 음표를 버린다
    mono: list[list] = []
    for item in q:
        if mono and item[0] <= mono[-1][0]:
            rep.warnings.append(f"{cell} 격자에서 같은 자리에 시작하는 음표가 있어 하나만 남겼습니다.")
            continue
        if mono and item[0] < mono[-1][1]:
            mono[-1][1] = item[0]
        mono.append(item)
    return mono


def xml_bar_div(tempo, div: int = DIV) -> int:
    """마디 하나의 길이(div)."""
    return int(tempo.beats_per_bar) * div * 4 // int(getattr(tempo, "beat_unit", 4) or 4)


def _xml_tempo(bpm: float) -> str:
    return (f'<direction placement="above"><direction-type><metronome><beat-unit>quarter</beat-unit><per-minute>{bpm:.1f}</per-minute>'
            f'</metronome></direction-type><sound tempo="{bpm:.2f}"/></direction>')


def xml_measures(mono: list[list], tempo, first_bar: int, n_bars: int, rep: ExportReport, with_tempo: bool = True, div: int = DIV) -> str:
    """한 파트의 <measure>들. 여러 성부는 같은 first_bar·n_bars로 불러야 마디가 맞는다.
    with_tempo: 템포는 첫 파트에만 적는다. 변화는 그 자리(16분음표 격자)에 적고, 음표나 쉼표 중간이면 거기서 나눠 붙임줄로 잇는다.
    <offset>으로 적으면 MuseScore 3은 마디 처음에 적용하면서 그 앞 템포까지 지운다 (v0.7.4.1에서 확인)."""
    tm = tempo
    bpb, unit = int(tm.beats_per_bar), int(getattr(tm, "beat_unit", 4) or 4)
    bar_div = xml_bar_div(tm, div)
    types = {v: (t, d) for v, t, d in note_types(div)}
    melisma_open = False
    bars: list[list[str]] = [[] for _ in range(n_bars)]

    def add_rest(bar: int, dur: int) -> None:
        for v in _split_value(dur, div):
            t, dot = types[v]
            bars[bar].append(f"<note><rest/><duration>{v}</duration><voice>1</voice><type>{t}</type>{'<dot/>' * dot}</note>")

    cursor = start = first_bar * bar_div
    points = {int(round(tm.beat_at(p.time) * div)): p.bpm for p in tm.points}
    first_bpm = next((points[d] for d in sorted(points, reverse=True) if d <= start), tm.points[0].bpm if tm.points else 120.0)
    changes = {d: bpm for d, bpm in points.items() if start < d and d != min(points)} if with_tempo else {}

    def step_end(pos: int, limit: int) -> int:
        """pos에서 시작하는 조각이 끝나는 곳: 마디선, 템포 변화, limit 가운데 먼저 오는 것."""
        return min([limit, (pos // bar_div + 1) * bar_div, *(d for d in changes if d > pos)])

    def mark_tempo(pos: int) -> None:
        if pos in changes:
            bars[pos // bar_div - first_bar].append(_xml_tempo(changes[pos]))

    for i, (a, b, pitch, lyric, ext, _id) in enumerate(mono):
        nxt_ext = i + 1 < len(mono) and mono[i + 1][4]
        while cursor < a:  # 쉼표 (마디 경계에서 나눔)
            take = step_end(cursor, a) - cursor
            mark_tempo(cursor)
            add_rest(cursor // bar_div - first_bar, take)
            cursor += take
        pos = a
        pieces = []
        while pos < b:
            for v in _split_value(step_end(pos, b) - pos, div):
                pieces.append((pos, v))
                pos += v
        step, alter = SHARP_NAMES[pitch % 12]
        octave = pitch // 12 - 1
        for k, (at, v) in enumerate(pieces):
            t, dot = types[v]
            xml = [f"<note><pitch><step>{step}</step>" + (f"<alter>{alter}</alter>" if alter else "")
                   + f"<octave>{octave}</octave></pitch><duration>{v}</duration>"]
            if len(pieces) > 1:
                if k > 0:
                    xml.append('<tie type="stop"/>')
                if k < len(pieces) - 1:
                    xml.append('<tie type="start"/>')
            xml.append(f"<voice>1</voice><type>{t}</type>{'<dot/>' * dot}")
            notations = []
            if len(pieces) > 1:
                if k > 0:
                    notations.append('<tied type="stop"/>')
                if k < len(pieces) - 1:
                    notations.append('<tied type="start"/>')
            if k == 0 and nxt_ext and not ext and not melisma_open:
                notations.append('<slur type="start" number="1"/>')
                melisma_open = True
            if k == len(pieces) - 1 and ext and melisma_open and not nxt_ext:
                notations.append('<slur type="stop" number="1"/>')
                melisma_open = False
            elif k == 0 and ext and melisma_open:  # 가운데 음. 이음줄 표시가 없으면 OpenUtau는 새 음절로 읽는다
                notations.append('<slur type="continue" number="1"/>')
            if notations:
                xml.append("<notations>" + "".join(notations) + "</notations>")
            if k == 0 and lyric:
                xml.append(f'<lyric number="1"><syllabic>single</syllabic><text>{escape(lyric)}</text>'
                           + ('<extend type="start"/>' if nxt_ext else "") + "</lyric>")
                rep.lyrics += 1
            elif k == 0 and ext:  # 글자 없는 <lyric><extend/></lyric>는 규격에 맞지만 OpenUtau가 읽다가 멈춘다. 이음줄로만 잇는다
                rep.extended += 1
            xml.append("</note>")
            mark_tempo(at)
            bars[at // bar_div - first_bar].append("".join(xml))
        cursor = b
    while cursor < (first_bar + n_bars) * bar_div:
        take = step_end(cursor, (first_bar + n_bars) * bar_div) - cursor
        mark_tempo(cursor)
        add_rest(cursor // bar_div - first_bar, take)
        cursor += take
    parts = []
    for i, content in enumerate(bars):
        attrs = ""
        if i == 0:
            attrs = (f"<attributes><divisions>{div}</divisions><key><fifths>0</fifths></key>"
                     f"<time><beats>{bpb}</beats><beat-type>{unit}</beat-type></time><clef><sign>G</sign><line>2</line></clef>"
                     f"</attributes>")
            if with_tempo:
                attrs += _xml_tempo(first_bpm)
        parts.append(f'<measure number="{i + 1}">{attrs}{"".join(content)}</measure>')
    return "".join(parts)


def xml_document(parts: list[tuple[str, str]], title: str) -> str:
    """(파트 이름, 마디 XML) 목록 → 문서."""
    plist = "".join(f'<score-part id="P{i}"><part-name>{escape(name)}</part-name>'
                    f'<score-instrument id="P{i}-I1"><instrument-name>Voice</instrument-name></score-instrument>'
                    f'<midi-instrument id="P{i}-I1"><midi-channel>{min(16, i + (i >= 10))}</midi-channel><midi-program>54</midi-program></midi-instrument>'
                    '</score-part>' for i, (name, _m) in enumerate(parts, 1))
    return ('<?xml version="1.0" encoding="UTF-8" standalone="no"?>\n'
            '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN" '
            '"http://www.musicxml.org/dtds/partwise.dtd">\n'
            f'<score-partwise version="3.1"><work><work-title>{escape(title)}</work-title></work>'
            '<identification><encoding><software>SONATLAS</software>'
            f'<encoding-date>{datetime.now().date().isoformat()}</encoding-date></encoding></identification>'
            f'<part-list>{plist}</part-list>'
            + "".join(f'<part id="P{i}">{m}</part>' for i, (_n, m) in enumerate(parts, 1)) + '</score-partwise>\n')


def xml_omitted(div: int = DIV, one_tempo: bool = False) -> list[str]:
    return [f"실제 시각 ({GRID_LABELS[div]} 격자로 맞춤)", *(["곡의 템포 변화"] if one_tempo else []), *XML_OMITTED]


XML_OMITTED = ["피치 곡선", "음표 신뢰도·수정 여부", "발음 표기·IPA", "이명동음 표기 (모두 ♯로 적음)"]


def build_musicxml(project, options: ExportOptions, title: str = "SONATLAS") -> OutFile:
    from amp.export.synth_prep import for_plain

    picked, warnings = pick_notes(project, options)
    project, picked, info, said = sung.apply(project, picked, options, "musicxml")
    rep = ExportReport("MusicXML", warnings=[*warnings, *said], info=info, source=options.source, range=options.range)
    notes, prep_lines = for_plain(project, picked, options, rep.warnings, rep.log)
    rep.notes = len(notes)
    rep.info += prep_lines
    tm, div = xml_axis(project.score.tempo, options, rep)
    bar_div = xml_bar_div(tm, div)
    mono = xml_grid(notes, tm, options, rep, div)
    start_div = min((x[0] for x in mono), default=0)
    first_bar = math.floor(start_div / bar_div)
    end_div = max((x[1] for x in mono), default=bar_div)
    n_bars = max(1, math.ceil(end_div / bar_div) - first_bar)
    xml = xml_document([("Vocal", xml_measures(mono, tm, first_bar, n_bars, rep, div=div))], title)
    data = xml.encode("utf-8")
    rep.omitted += [*xml_omitted(div, options.score_time == "clock"), *(["비브라토 속도·폭"] if options.vibrato != VB.NONE else [])]
    if first_bar < 0 or start_div % bar_div:
        rep.warnings.append("첫 음이 첫 박 앞이거나 마디 중간이라 앞을 쉼표로 채웠습니다(못갖춘마디 표기 아님).")
    rep.warnings = list(dict.fromkeys(rep.warnings))
    f = OutFile("", "musicxml", data, rep, read_musicxml(data, tm.time_at(first_bar * bar_div / div)))
    synth = options.synth if options.synth is not None and options.synth.guided else None
    f = replace(f, loss=score_loss.ways([notes], project.score.tempo, options))
    return compared(f, [picked], [project], [rep.log], synth, BeatTickMap(tm), grid_limit=True,
                    ids=[[x[5] for x in mono]], guard=G.Input([notes], options, grids=[mono], tempo=tm, div=div))


def export_musicxml(project, path: str, options: ExportOptions, title: str = "SONATLAS") -> ExportReport:
    return write_unchecked([build_musicxml(project, options, title)], path)


# --- JSON·CSV·LRC ---------------------------------------------------------------------


def _timing(ly, sid):
    t = ly.alignment.timing(sid)
    return (t.start, t.end) if t.aligned else (None, None)


def build_json(project, options: ExportOptions, extra: dict | None = None) -> OutFile:
    from amp import __version__

    notes, warnings = pick_notes(project, options)
    rep = ExportReport("JSON", notes=len(notes), warnings=list(warnings), source=options.source, range=options.range)
    an = project.analysis
    ly = project.lyrics
    doc = {
        "schema": "sonatlas.export", "schema_version": 1, "app_version": __version__,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "options": {"source": options.source, "range": options.range, "lyrics": options.lyrics, "pitch": options.pitch},
        "audio": {"duration": an.duration if an else None, "fingerprint": an.audio_fingerprint if an else None},
        "tempo": [{"time": p.time, "bpm": p.bpm} for p in project.score.tempo.points],
        "beats_per_bar": project.score.tempo.beats_per_bar,
        "notes": [{"id": n.id, "start": round(n.start, 4), "end": round(n.end, 4), "pitch": n.pitch, "lyric": n.lyric,
                   "extend": n.extend, "syllable_ids": list(n.syllable_ids), "status": n.status, "confidence": n.confidence}
                  for n in notes],
        "analysis": None if an is None else {"created_at": an.created_at, "settings": an.settings, "warnings": list(an.warnings),
                                             "models": {k: {"name": m.name, "version": m.version} for k, m in an.models.items()},
                                             "auto_notes": len(an.notes)},
    }
    if options.pitch != "none" and an is not None and an.pitch_curve is not None:
        c = an.pitch_curve
        doc["pitch_curve"] = {"start_time": c.start_time, "frame_rate": c.frame_rate,
                              "f0_hz": [None if not np.isfinite(v) else round(float(v), 3) for v in c.f0_hz],
                              "confidence": [round(float(v), 3) for v in c.confidence]}
    if not ly.is_empty and options.lyrics:
        sylls = []
        for line in ly.text.lines:
            for w in line.words:
                for s in w.syllables:
                    a, b = _timing(ly, s.id)
                    e = ly.pronunciation.get(s.id)
                    sylls.append({"id": s.id, "text": s.text, "line": line.id, "start": a, "end": b,
                                  "notes": list(ly.alignment.linked_notes(s.id)),
                                  "pronunciation": None if e is None else {"text": e.text, "ipa": e.ipa, "status": e.status,
                                                                           "source": e.source, "user_edited": e.user_edited}})
        doc["lyrics"] = {"text": ly.text.text, "syllables": sylls,
                         "pronunciation_note": "가사 텍스트에서 규칙으로 추정한 발음 (가수의 실제 발음 인식이 아님)"}
    if options.vibrato != VB.NONE:
        vibs = VB.in_range(options.vibratos, options.range)
        doc["vibrato"] = {"definitions": VB.DEFINITIONS, "segments": [{**v.record(), "note_ids": VB.notes_of(v, notes)} for v in vibs]}
        rep.info.append(f"비브라토 분석 {len(vibs)}곳 (불확실 {sum(1 for v in vibs if not v.usable)}곳 포함, 상태를 함께 적음)")
    if extra:
        doc.update(extra)
    data = json.dumps(doc, ensure_ascii=False, indent=1, default=_json_default).encode("utf-8")
    back = json.loads(data)
    return OutFile("", "json", data, rep, (Track("Vocal", tuple((n["start"], n["end"], n["pitch"], n["lyric"] or "") for n in back["notes"])),),
                   originals=(Track("Vocal", tuple((n.start, n.end, n.pitch, n.lyric or "") for n in notes)),))


def export_json(project, path: str, options: ExportOptions, extra: dict | None = None) -> ExportReport:
    return write_unchecked([build_json(project, options, extra)], path)


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, tuple):
        return list(o)
    return str(o)


SYLLABLE_SUFFIX, VIBRATO_SUFFIX = "-syllables", "-vibrato"


def build_csv(project, options: ExportOptions, durations: dict | None = None, groups: dict | None = None) -> list[OutFile]:
    """음표 표와 (가사가 있으면) 음절 표, (고르면) 비브라토 표. 같은 이름에 '-syllables', '-vibrato'를 붙인다."""
    notes, warnings = pick_notes(project, options)
    rep = ExportReport("CSV", notes=len(notes), warnings=list(warnings), source=options.source, range=options.range)
    enc = "utf-8-sig" if options.csv_bom else "utf-8"
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["id", "start_s", "end_s", "duration_s", "pitch_midi", "lyric", "extend", "status", "confidence"])
    for n in notes:
        w.writerow([n.id, f"{n.start:.4f}", f"{n.end:.4f}", f"{n.end - n.start:.4f}", n.pitch, n.lyric or "",
                    int(n.extend), n.status, "" if n.confidence is None else f"{n.confidence:.3f}"])
    files = [OutFile("", "csv", buf.getvalue().encode(enc), rep, (Track("Vocal", tuple((n.start, n.end, n.pitch, n.lyric or "") for n in notes)),))]
    ly = project.lyrics
    if not ly.is_empty and options.lyrics:
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["syllable_id", "text", "start_s", "end_s", "span_s", "voiced_s", "pronunciation", "ipa",
                    "pron_status", "notes", "melisma"])
        for s in ly.text.syllables:
            a, b = _timing(ly, s.id)
            if options.range is not None and (a is None or not (options.range[0] <= a < options.range[1])):
                continue
            e = ly.pronunciation.get(s.id)
            d = (durations or {}).get(s.id)
            g = (groups or {}).get(s.id)
            w.writerow([s.id, s.text, "" if a is None else f"{a:.4f}", "" if b is None else f"{b:.4f}",
                        "" if d is None or d.span is None else f"{d.span:.4f}",
                        "" if d is None or d.voiced is None else f"{d.voiced:.4f}",
                        "" if e is None else e.text, "" if e is None else e.ipa, "" if e is None else e.status,
                        " ".join(ly.alignment.linked_notes(s.id)),
                        "" if g is None else ("melisma" if g.is_melisma else g.kind)])
            rep.lyrics += 1
        files.append(OutFile(SYLLABLE_SUFFIX, "csv", buf.getvalue().encode(enc), ExportReport("CSV · 음절", lyrics=rep.lyrics, source=options.source, range=options.range)))
    if options.vibrato != VB.NONE:
        vibs = VB.in_range(options.vibratos, options.range)
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow([*VB.COLUMNS, "note_ids"])
        w.writerows([*VB.row(v), " ".join(VB.notes_of(v, notes))] for v in vibs)
        files.append(OutFile(VIBRATO_SUFFIX, "csv", buf.getvalue().encode(enc), ExportReport("CSV · 비브라토", source=options.source, range=options.range)))
        rep.info.append(f"비브라토 표: {len(vibs)}곳. extent_cents는 한쪽 진폭, extent_pp_cents는 봉우리 간 폭")
    return files


def export_csv(project, path: str, options: ExportOptions, durations: dict | None = None, groups: dict | None = None) -> ExportReport:
    files = build_csv(project, options, durations, groups)
    rep = write_unchecked(files, path)
    rep.warnings += [f"{'음절' if f.path == SYLLABLE_SUFFIX else '비브라토'} 표: {os.path.basename(sibling(path, f.path))}" for f in files[1:]]
    return rep


def _lrc_time(t: float) -> str:
    m, s = divmod(max(0.0, t), 60)
    return f"{int(m):02d}:{s:05.2f}"


def build_lrc(project, options: ExportOptions, title: str = "") -> OutFile:
    ly = project.lyrics
    rep = ExportReport("LRC", source=options.source, range=options.range)
    if ly.is_empty:
        raise ValueError("가사가 없습니다.")
    lines = []
    if title:
        lines.append(f"[ti:{title}]")
    lines.append("[re:SONATLAS]")
    skipped = 0
    for line in ly.text.lines:
        sylls = [s for w in line.words for s in w.syllables]
        times = [_timing(ly, s.id) for s in sylls]
        aligned = [(s, a) for s, (a, _b) in zip(sylls, times) if a is not None]
        if not aligned:
            skipped += 1
            continue
        start = aligned[0][1]
        if options.range is not None and not (options.range[0] <= start < options.range[1]):
            continue
        if options.lrc_words:
            text = ""
            for w in line.words:
                for s in w.syllables:
                    a, _b = _timing(ly, s.id)
                    text += (f"<{_lrc_time(a)}>" if a is not None else "") + s.text
                text += " "
            lines.append(f"[{_lrc_time(start)}]{text.strip()}")
        else:
            lines.append(f"[{_lrc_time(start)}]{line.text}")
        rep.lyrics += 1
    if skipped:
        rep.warnings.append(f"시각이 없는 가사 줄 {skipped}개는 넣지 않았습니다.")
    rep.omitted += ["음표·음높이", "줄 끝 시각 (LRC는 줄 시작만)"]
    return OutFile("", "lrc", ("\n".join(lines) + "\n").encode("utf-8"), rep)


def export_lrc(project, path: str, options: ExportOptions, title: str = "") -> ExportReport:
    return write_unchecked([build_lrc(project, options, title)], path)
