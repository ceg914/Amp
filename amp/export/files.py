"""만들어 둔 내보내기 파일 (v0.7.4.2). 단일 보컬과 성부별 내보내기가 함께 쓴다. Qt 비의존.

내보내기는 두 단계다: 바이트를 만들고(build) → 그 바이트를 그대로 쓴다(write). 미리보기는 만든 바이트를 다시 읽어 그린다.
그래서 미리보기에서 본 내용과 저장한 파일이 다를 수 없다.
"""

from __future__ import annotations

import io
import json
import os
from dataclasses import dataclass, replace

from amp.core import protect as PT
from amp.core.fileio import atomic_write_bytes
from amp.export.changes import Diff, compare
from amp.export.common import TICKS_PER_BEAT, ExportReport


@dataclass(frozen=True)
class Track:
    """미리보기 한 트랙: 저장할 파일을 다시 읽은 음표 (출력 시각)."""

    name: str
    notes: tuple[tuple[float, float, int, str], ...]  # (시작, 끝, 음높이, 가사)


@dataclass(frozen=True)
class OutFile:
    path: str  # 성부별: 상대 경로. 단일: 고른 파일 이름 끝에 붙는 글자 ('' = 고른 이름 그대로)
    fmt: str
    data: bytes
    report: ExportReport
    tracks: tuple[Track, ...] = ()
    voices: tuple[str, ...] = ()
    originals: tuple[Track, ...] = ()  # 정리하기 전 음표 (tracks와 같은 순서)
    diffs: tuple[Diff, ...] = ()  # 원래 음표와 파일을 견준 결과 (tracks와 같은 순서)


def compared(f: OutFile, notes: list[list], projects: list, logs: list[list], synth, tm, default_lyric: str = "", grid_limit: bool = False,
             ids: list | None = None) -> OutFile:
    """파일을 다시 읽은 음표와 원래 음표를 견준다. notes·projects·logs·ids는 트랙마다 하나씩.

    보호 구간은 정리 방식과 상관없이 검사한다: 기존 방식으로 내보내도 확정한 호흡을 덮으면 알려 준다."""
    if len(f.tracks) != len(notes):
        return f
    level = synth.edit_level if synth is not None and synth.guided else "legacy"
    tol = 1.05 * max(60.0 / bpm for _tk, bpm in tm.tempo_ticks()) / TICKS_PER_BEAT  # 1틱 (가장 느린 템포)
    out = []
    for t, ns, p, log, final in zip(f.tracks, notes, projects, logs, ids or [None] * len(notes), strict=True):
        spans = p.protect.spans if p.protect is not None else ()
        spans = PT.split_apply(spans, True, bool(synth and synth.guided and synth.protect_breath), bool(synth and synth.guided and synth.protect_phrase))
        out.append(compare(ns, t.notes, spans=spans, log=log, tol=tol, edit_level=level, flex_s=synth.flex_extend_s if synth else 0.0,
                           default_lyric=default_lyric, grid_limit=grid_limit, ids=final))
    tracks = tuple(Track(t.name, tuple((n.start, n.end, n.pitch, n.lyric or "") for n in sorted(ns, key=lambda n: (n.start, n.pitch)))) for t, ns in zip(f.tracks, notes, strict=True))
    return replace(f, originals=tracks, diffs=tuple(out))


def write_file(f: OutFile, path: str) -> ExportReport:
    """파일 하나를 고른 자리에 (원자적으로)."""
    atomic_write_bytes(path, f.data)
    f.report.path = path
    return f.report


def sibling(path: str, suffix: str) -> str:
    """곡.csv + '-syllables' → 곡-syllables.csv"""
    if not suffix:
        return path
    root, ext = os.path.splitext(path)
    return f"{root}{suffix}{ext or '.csv'}"


def write_single(files: list[OutFile], path: str) -> ExportReport:
    """단일 보컬 내보내기 한 벌을 고른 이름으로 쓴다 (CSV는 음절 표가 하나 더 있다). 첫 파일의 보고를 돌려준다."""
    for f in files:
        write_file(f, sibling(path, f.path))
    return files[0].report


# --- MIDI ----------------------------------------------------------------------------


def write_track(track, events) -> None:
    order = {"note_off": 0, "pitchwheel": 1, "lyrics": 2, "note_on": 3}
    last = 0
    for t, msg in sorted(events, key=lambda e: (e[0], order.get(e[1].type, 1))):
        track.append(msg.copy(time=max(0, t - last)))
        last = max(last, t)


def midi_bytes(title: str, tm, beats_per_bar: int, beat_unit: int, tracks: list[list], encoding: str = "utf-8") -> bytes:
    """SMF type 1. 첫 트랙 = 이름·템포·박자, 나머지 = (틱, 메시지) 목록마다 트랙 하나. 단일 보컬과 성부별이 같은 코드를 쓴다."""
    import mido

    mid = mido.MidiFile(type=1, ticks_per_beat=TICKS_PER_BEAT)
    meta = mido.MidiTrack()
    mid.tracks.append(meta)
    ev = [(0, mido.MetaMessage("track_name", name=title.encode(encoding, errors="replace").decode("latin-1")))]
    ev += [(tk, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(b))) for tk, b in tm.tempo_ticks()]
    ev.append((0, mido.MetaMessage("time_signature", numerator=beats_per_bar, denominator=beat_unit)))
    write_track(meta, ev)
    for events in tracks:
        tr = mido.MidiTrack()
        mid.tracks.append(tr)
        write_track(tr, events)
    buf = io.BytesIO()
    mid.save(file=buf)
    return buf.getvalue()


def read_midi(data: bytes, tm, encoding: str = "utf-8") -> tuple[Track, ...]:
    """MIDI 바이트 → 트랙별 음표 (초)."""
    import mido

    out = []
    for tr in mido.MidiFile(file=io.BytesIO(data)).tracks:
        t, name, lyric, on, notes = 0, "", None, {}, []
        for m in tr:
            t += m.time
            if m.type == "track_name":
                name = m.name.encode("latin-1").decode(encoding, errors="replace")
            elif m.type == "lyrics":
                lyric = m.text.encode("latin-1").decode(encoding, errors="replace")
            elif m.type == "note_on" and m.velocity > 0:
                on[m.note] = (t, lyric or "")
                lyric = None
            elif m.type in ("note_off", "note_on") and m.note in on:
                a, ly = on.pop(m.note)
                notes.append((tm.seconds(a), tm.seconds(t), int(m.note), ly))
        if notes:
            out.append(Track(name, tuple(sorted(notes))))
    return tuple(out)


# --- USTX·UFData·MusicXML 다시 읽기 -----------------------------------------------------


def read_ustx(data: bytes, tm) -> tuple[Track, ...]:
    import yaml

    back = yaml.safe_load(data.decode("utf-8"))
    names = [t["track_name"] for t in back["tracks"]]
    return tuple(Track(names[x["track_no"]], tuple((tm.seconds(x["position"] + n["position"]),
                                                    tm.seconds(x["position"] + n["position"] + n["duration"]),
                                                    int(n["tone"]), str(n["lyric"])) for n in x["notes"])) for x in back["voice_parts"])


def read_ufdata(data: bytes, tm) -> tuple[Track, ...]:
    back = json.loads(data.decode("utf-8"))
    return tuple(Track(t["name"], tuple((tm.seconds(n["tickOn"]), tm.seconds(n["tickOff"]), int(n["key"]), n["lyric"]) for n in t["notes"]))
                 for t in back["project"]["tracks"])


def read_musicxml(data: bytes, offset: float = 0.0) -> tuple[Track, ...]:
    """마디 1 시작 = offset초로 놓고 읽는다 (악보는 16분음표 격자라 분석 시각과 다르다)."""
    from amp.compare.score_io import parse_musicxml

    ps = parse_musicxml(data)
    names = {p.id: p.name for p in ps.parts}
    return tuple(Track(names.get(k, k), tuple((n.start + offset, n.end + offset, int(n.pitch), n.lyric or "") for n in ns)) for k, ns in ps.notes.items())
