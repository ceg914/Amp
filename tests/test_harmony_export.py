"""v0.7.4 성부별·다중 트랙 내보내기. 기준은 음표를 손으로 만든 구간이고, 파일은 다시 읽어 확인한다."""

import csv
import io
import json
import xml.etree.ElementTree as ET
from dataclasses import replace

import mido
import numpy as np
import pytest
import soundfile as sf
import yaml

from amp.core.errors import AnalysisCancelled
from amp.core.model import Note, PitchCurve
from amp.core.tempo import TempoMap, TempoPoint
from amp.engine.harmony import state as ST
from amp.engine.harmony.analysis import AutoVoice, HarmonySettings, NoteInfo, RegionResult
from amp.export import harmony_export as X
from amp.export.synth_prep import SynthPrep
from amp.lyrics import linking, ops
from amp.lyrics.model import LyricsState

START, END, DUR = 10.0, 14.0, 20.0
TEMPO = TempoMap((TempoPoint(0.2, 120.0), TempoPoint(12.0, 90.0)))


def hz(p):
    return 440.0 * 2 ** ((p - 69) / 12)


def make_region(lyrics=True, names=("윗소리 하나", "Voice 02")):
    """두 성부. 위 성부는 10.5초, 아래 성부는 11.0초에 처음 나온다."""
    g0, T = 1000, 401
    rows = [[(10.5, 11.0, 72), (11.0, 11.75, 74), (12.25, 13.0, 76)], [(11.0, 12.0, 67), (12.25, 13.25, 69)]]
    voices = []
    for k, r in enumerate(rows):
        f = np.full(T, np.nan, np.float32)
        ns, info = [], {}
        for i, (a, b, p) in enumerate(r):
            f[int(a * 100) - g0:int(b * 100) - g0] = hz(p + 0.3)
            n = Note(f"v{k}n{i}", a, b, p, confidence=0.7)
            ns.append(n)
            info[n.id] = NoteInfo(0.7, ("low_score",) if (k, i) == (1, 1) else ())
        voices.append(AutoVoice(f"a{k}", f"Voice {k + 1:02d}", f, np.where(np.isfinite(f), 0.7, 0).astype(np.float32), np.zeros(T, np.uint8), tuple(ns), info))
    r = RegionResult("r1", START, END, g0, tuple(voices), ({"kind": "unassigned", "start": 13.5, "end": 13.7, "voice_ids": []},), HarmonySettings(),
                     {"model": {"id": "harmonic_v2", "name": "시험", "version": "1"}})
    reg = ST.region_from_result("region_001", r)
    vs = [replace(v, name=n) for v, n in zip(reg.voices, names)]
    if lyrics:
        st = ops.apply_text(LyricsState(), "사랑")
        st = linking.link_sequential(st, [s.id for s in st.text.syllables], list(vs[0].notes[:2]))
        st = linking.set_links(st, st.text.syllables[1].id, [vs[0].notes[1].id, vs[0].notes[2].id])
        vs[0] = replace(vs[0], lyrics=st)
    return replace(reg, voices=tuple(vs))


def prep(reg=None, **kw):
    return X.prepare(reg or make_region(), TEMPO, X.HarmonyExportOptions(**kw), DUR, "시험 곡")


def one(p, fmt, **kw):
    return X.build(p, fmt, **kw)[0]


def near(tracks, want, tol):
    assert len(tracks) == len(want)
    for t, w in zip(tracks, want):
        assert len(t.notes) == len(w)
        for (a, b, p, *_), (x, y, q) in zip(t.notes, w):
            assert abs(a - x) < tol and abs(b - y) < tol and p == q


ROWS = [[(10.5, 11.0, 72), (11.0, 11.75, 74), (12.25, 13.0, 76)], [(11.0, 12.0, 67), (12.25, 13.25, 69)]]
SHIFTED = [[(a - 10, b - 10, p) for a, b, p in r] for r in ROWS]


# --- 시간축 -----------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["midi", "ustx", "ufdata", "json"])
@pytest.mark.parametrize("timeline,want", [(X.ORIGINAL, ROWS), (X.REGION, SHIFTED)])
def test_all_voices_share_one_timeline(fmt, timeline, want):
    f = one(prep(timeline=timeline), fmt)
    if fmt == "ustx":  # 이어 부르는 음절은 빈틈을 메운다 (기존 USTX 규칙)
        want = [[want[0][0], want[0][1][:1] + (want[0][2][0],) + want[0][1][2:], want[0][2]], want[1]]
    near(f.tracks, want, 0.002)


def test_region_axis_keeps_bar_position_and_later_tempo():
    ax = X.make_axis(TEMPO, X.REGION, START, END, DUR)
    for t in (10.0, 10.7, 12.0, 13.9):
        assert abs((TEMPO.beat_at(t) - ax.tempo.beat_at(t - 10.0)) % 4) < 1e-6 or abs((TEMPO.beat_at(t) - ax.tempo.beat_at(t - 10.0)) % 4 - 4) < 1e-6
    mid = mido.MidiFile(file=io.BytesIO(one(prep(timeline=X.REGION), "midi").data))
    t, tempos = 0, []
    for m in mid.tracks[0]:
        t += m.time
        if m.type == "set_tempo":
            tempos.append((t, round(mido.tempo2bpm(m.tempo), 2)))
    assert tempos == [(0, 120.0), (4 * 480, 90.0)]


# --- MIDI -------------------------------------------------------------------------------


def test_multitrack_midi_tracks_channels_names(tmp_path):
    mid = mido.MidiFile(file=io.BytesIO(one(prep(), "midi").data))
    assert len(mid.tracks) == 3
    names = [next(m.name for m in t if m.type == "track_name").encode("latin-1").decode("utf-8") for t in mid.tracks]
    assert names == ["시험 곡", "윗소리 하나", "Voice 02"]
    chans = [{m.channel for m in t if not m.is_meta} for t in mid.tracks[1:]]
    assert chans == [{0}, {1}]
    words = [m.text.encode("latin-1").decode("utf-8") for m in mid.tracks[1] if m.type == "lyrics"]
    assert words == ["사", "랑"] and not [m for m in mid.tracks[2] if m.type == "lyrics"]  # 메인·다른 성부 가사를 복제하지 않는다


def test_pitch_bend_is_per_channel_and_reset():
    f = one(prep(pitch="detailed"), "midi")
    mid = mido.MidiFile(file=io.BytesIO(f.data))
    for ch, t in enumerate(mid.tracks[1:]):
        msgs = [m for m in t if not m.is_meta]
        assert {m.channel for m in msgs} == {ch}
        assert [(m.control, m.value) for m in msgs if m.type == "control_change"][:4] == [(101, 0), (100, 0), (6, 12), (38, 0)]
        bends = [m.pitch for m in msgs if m.type == "pitchwheel"]
        assert bends[-1] == 0 and any(abs(b - 0.3 / 12 * 8191) < 3 for b in bends)
        sounding = last = 0
        for m in msgs:
            if m.type == "pitchwheel":
                last = m.pitch
            elif m.type == "note_on":
                sounding += 1
            elif m.type == "note_off":
                sounding -= 1
        assert sounding == 0 and last == 0


def test_overlapping_notes_do_not_get_bends():
    reg = make_region(False)
    v = reg.voices[0]
    extra = Note("x", 10.6, 11.4, 60)
    same = Note("y", 12.5, 13.4, 76)
    reg = reg.with_voice(replace(v, notes=v.notes + (extra, same)))
    f = one(prep(reg, pitch="detailed"), "midi")
    mid = mido.MidiFile(file=io.BytesIO(f.data))
    assert not [m for m in mid.tracks[1] if m.type == "pitchwheel"] and [m for m in mid.tracks[2] if m.type == "pitchwheel"]
    assert any("피치 벤드를 넣지 않았습니다" in w for w in f.report.warnings)
    assert len(f.tracks[0].notes) == 5
    same_pitch = [n for n in f.tracks[0].notes if n[2] == 76]  # 같은 음이 겹치면 앞 음을 줄여 뒤 음이 끊기지 않는다
    assert abs(same_pitch[0][1] - 12.5) < 0.002 and abs(same_pitch[1][1] - 13.4) < 0.002


def test_more_voices_than_channels_makes_more_files():
    reg = make_region(False)
    v = reg.voices[1]
    vs = [replace(v, voice_id=f"x{i}", name=f"성부 {i}", notes=tuple(n.with_(id=f"{n.id}-{i}") for n in v.notes)) for i in range(17)]
    files = X.build(prep(replace(reg, voices=tuple(vs))), "midi")
    assert [f.path for f in files] == ["multitrack.mid", "multitrack_2.mid"]
    for f in files:
        for t in mido.MidiFile(file=io.BytesIO(f.data)).tracks[1:]:
            assert 9 not in {m.channel for m in t if not m.is_meta}
    assert sum(len(f.tracks) for f in files) == 17


# --- USTX·UFData·MusicXML ----------------------------------------------------------------


def test_ustx_tracks_and_parts_match():
    d = yaml.safe_load(one(prep(pitch="simple"), "ustx").data.decode("utf-8"))
    assert [t["track_name"] for t in d["tracks"]] == ["윗소리 하나", "Voice 02"]
    assert [(p["name"], p["track_no"], p["position"]) for p in d["voice_parts"]] == [("윗소리 하나", 0, 0), ("Voice 02", 1, 0)]
    assert [n["lyric"] for n in d["voice_parts"][0]["notes"]] == ["사", "랑", "+~"]


def test_multitrack_formats_add_no_new_fields():
    from amp.core.model import Project, Score
    from amp.export import ufdata, ustx
    from amp.export.common import ExportOptions

    base = Project(score=Score(TEMPO, [Note("a", 1.0, 2.0, 60)]))
    keys = lambda d: {k: keys(v) if isinstance(v, dict) else keys(v[0]) if isinstance(v, list) and v and isinstance(v[0], dict) else None for k, v in d.items()}
    p = prep(pitch="simple")
    assert keys(yaml.safe_load(one(p, "ustx").data)) == keys(ustx.build(base, ExportOptions())[0])
    want = keys(ufdata.build(base, ExportOptions())[0])
    got = keys(json.loads(one(prep(), "ufdata").data))
    assert got == want


def test_ufdata_tracks():
    d = json.loads(one(prep(pitch="simple"), "ufdata").data)
    ts = d["project"]["tracks"]
    assert [t["name"] for t in ts] == ["윗소리 하나", "Voice 02"] and all(t["pitch"]["isAbsolute"] for t in ts)
    assert [n["lyric"] for n in ts[0]["notes"]] == ["사", "랑", "-"] and [n["lyric"] for n in ts[1]["notes"]] == ["", ""]


@pytest.mark.parametrize("timeline", [X.ORIGINAL, X.REGION])
def test_musicxml_parts_have_equal_bars_and_tempo_change(timeline):
    f = one(prep(timeline=timeline), "musicxml")
    root = ET.fromstring(f.data.decode("utf-8"))
    assert [e.text for e in root.iter("part-name")] == ["윗소리 하나", "Voice 02"]
    parts = root.findall("part")
    bars = [[sum(int(d.text) for d in m.iter("duration")) for m in p.findall("measure")] for p in parts]
    assert bars[0] == bars[1] == [16] * len(bars[0])
    first = []
    for p in parts:
        pos, hit = 0, None
        for m in p.findall("measure"):
            for n in m.findall("note"):
                if n.find("pitch") is not None and hit is None:
                    hit = pos
                pos += int(n.find("duration").text)
        first.append(hit)
    assert first[1] - first[0] == 4  # 아래 성부가 0.5초(120BPM에서 한 박) 늦게 나온다
    assert {float(s.get("tempo")) for s in parts[0].iter("sound")} == {120.0, 90.0}
    if timeline == X.ORIGINAL:
        assert abs(first[0] - round(TEMPO.beat_at(10.5) * 4)) <= 1


# --- JSON·CSV ---------------------------------------------------------------------------


def test_json_has_ids_states_and_sources():
    d = json.loads(one(prep(timeline=X.REGION), "json").data)
    v0, v1 = d["voices"]
    assert v0["name"] == "윗소리 하나" and [n["id"] for n in v0["notes"]] == ["v0n0", "v0n1", "v0n2"]
    assert v1["notes"][1]["state"] == ST.UNCERTAIN and v1["notes"][1]["reasons"] == ["low_score"]
    assert v0["notes"][0]["start"] == 0.5 and v0["notes"][0]["song_start"] == 10.5 and d["timeline"]["offset_s"] == 10.0
    assert "확률이 아닙니다" in d["notes_on_data"]["rule_score"] and "누구인지" in d["notes_on_data"]["identity"]
    assert len(v0["pitch"]["f0_hz"]) == 401 and v0["pitch"]["start"] == 0.0
    assert d["results"][0]["model"]["id"] == "harmonic_v2" and v0["lyrics"]["syllables"][0]["text"] == "사"
    assert {x["kind"] for x in d["review_items"]} == {"note", "unassigned"}


def rows_of(f):
    assert f.data.startswith(b"\xef\xbb\xbf")
    return list(csv.DictReader(io.StringIO(f.data.decode("utf-8-sig"))))


def test_csv_tables():
    reg = make_region()
    files = {f.path: rows_of(f) for f in X.build(prep(reg, timeline=X.REGION), "csv")}
    assert set(files) == {f"harmony_{t}.csv" for t in X.CSV_TABLES}
    notes = files["harmony_notes.csv"]
    assert len(notes) == 5 and {r["voice_id"] for r in notes} == {v.voice_id for v in reg.voices}
    assert notes[0]["voice"] == "윗소리 하나" and float(notes[0]["start_s"]) == 0.5 and float(notes[0]["song_start_s"]) == 10.5
    iv = files["harmony_intervals.csv"]
    assert iv[0]["interval"] == "완전5도" and iv[0]["semitones"] == "-7" and iv[-1]["uncertain"] == "1"
    assert len(files["harmony_activity.csv"]) == 4
    assert float(files["harmony_pitch.csv"][0]["midi"]) == pytest.approx(72.3, abs=0.01)
    assert any(r["state"] == "불확실" for r in files["harmony_review.csv"])


# --- WAV --------------------------------------------------------------------------------


@pytest.mark.parametrize("timeline,length,first", [(X.ORIGINAL, 20.0, 10.5), (X.REGION, 4.0, 0.5)])
def test_guide_wav_length_sync_and_label(timeline, length, first):
    p = prep(timeline=timeline, guide_mode="notes", timbre="sine")
    f = one(p, "wav", voices=p.voices[:1])
    y, sr = sf.read(io.BytesIO(f.data))
    assert len(y) == int(length * sr)
    assert abs(np.flatnonzero(np.abs(y) > 0.01)[0] / sr - first) < 0.01
    a = y[int((first + 0.1) * sr):int((first + 0.4) * sr)]
    peak = np.fft.rfftfreq(len(a), 1 / sr)[np.argmax(np.abs(np.fft.rfft(a * np.hanning(len(a)))))]
    assert abs(peak - hz(72)) < 4
    with sf.SoundFile(io.BytesIO(f.data)) as w:
        assert "합성 가이드" in w.title and "원래 가수의 목소리가 아님" in w.comment
    assert f.path.endswith("_guide.wav")


def test_guide_follows_pitch_curve_and_mix_lines_up():
    p = prep(timeline=X.REGION, guide_mode="pitch", timbre="sine")
    y, sr = sf.read(io.BytesIO(one(p, "wav", voices=p.voices[:1]).data))
    a = y[int(0.6 * sr):int(0.9 * sr)]
    peak = np.fft.rfftfreq(len(a) * 8, 1 / sr)[np.argmax(np.abs(np.fft.rfft(a * np.hanning(len(a)), len(a) * 8)))]
    assert abs(1200 * np.log2(peak / hz(72.3))) < 6
    z, _ = sf.read(io.BytesIO(one(p, "wav", voices=p.voices[1:]).data))
    m, _ = sf.read(io.BytesIO(one(p, "wav").data))
    assert len(m) == len(y) == len(z) and np.allclose(m, y + z, atol=2e-3)


@pytest.mark.parametrize("timbre", ["sine", "triangle", "soft"])
def test_guide_has_no_clicks(timbre):
    from amp.audio.voice_guide import render_voice

    y = render_voice([Note("a", 0.1, 0.5, 60), Note("b", 0.5, 0.9, 64)], None, 44100, 44100, timbre=timbre, mode="notes")
    assert y.shape == (44100,) and np.abs(np.diff(y)).max() < 0.08 and y[0] == 0 and abs(y[-1]) < 1e-6


# --- 고르기·보호 -------------------------------------------------------------------------


def test_selected_voice_and_span():
    reg = make_region()
    p = prep(reg, voices=(reg.voices[1].voice_id,))
    assert [v.voice.name for v in p.voices] == ["Voice 02"]
    p = prep(reg, span=(12.0, 13.5), timeline=X.REGION)
    near(one(p, "midi").tracks, [[(0.25, 1.0, 76)], [(0.25, 1.25, 69)]], 0.002)


def test_edited_and_first_automatic_result():
    reg = make_region()
    v = reg.voices[0]
    reg = reg.with_voice(replace(v, notes=(v.notes[0].with_(pitch=79),) + v.notes[1:], name="고친 성부"))
    reg = reg.with_marks({v.notes[2].id: ST.EXCLUDED})
    edited = one(prep(reg), "midi")
    assert edited.tracks[0].notes[0][2] == 79 and len(edited.tracks[0].notes) == 2
    assert any("제외" in w for w in edited.report.warnings)
    auto = one(prep(reg, version="r1"), "midi")
    assert auto.tracks[0].name == "Voice 01" and auto.tracks[0].notes[0][2] == 72 and len(auto.tracks[0].notes) == 3


def test_transpose_moves_everything():
    p = prep(transpose=-12, timeline=X.REGION, guide_mode="pitch", timbre="sine")
    assert one(p, "midi").tracks[0].notes[0][2] == 60
    d = json.loads(one(p, "json").data)
    assert d["voices"][0]["notes"][0]["pitch"] == 60 and max(x for x in d["voices"][0]["pitch"]["f0_hz"] if x) < hz(65)
    y, sr = sf.read(io.BytesIO(one(p, "wav", voices=p.voices[:1]).data))
    a = y[int(0.6 * sr):int(0.9 * sr)]
    assert abs(np.fft.rfftfreq(len(a), 1 / sr)[np.argmax(np.abs(np.fft.rfft(a * np.hanning(len(a)))))] - hz(60.3)) < 4


def test_synth_prep_applies_to_each_voice():
    f = one(prep(synth=SynthPrep(align_bars=False), timeline=X.REGION), "midi")
    assert abs(f.tracks[1].notes[0][1] - 2.25) < 0.002  # 0.25초 빈틈을 메움
    bars = one(prep(synth=SynthPrep(align_bars=True)), "midi")
    assert bars.tracks[1].notes[0][0] - bars.tracks[0].notes[0][0] == pytest.approx(0.5, abs=0.002)


def test_region_and_project_are_unchanged():
    from amp.project import harmony_io

    reg = make_region()
    st = ST.HarmonyState().with_region(reg)
    before = harmony_io.to_members(st)
    X.build_package(prep(reg, pitch="detailed", transpose=3), list(X.EXT))
    assert harmony_io.to_members(st) == before


def test_empty_voice_is_reported():
    from amp.engine.harmony import edits as E

    reg, _ = E.add_voice(make_region(), "빈 성부")
    p = prep(reg)
    assert p.skipped == ("빈 성부",) and any("빈 성부" in w for w in one(p, "midi").report.warnings)


# --- 묶음 --------------------------------------------------------------------------------


def test_package_layout_and_korean_paths(tmp_path):
    reg = make_region(names=("윗소리: 하나?", "윗소리: 하나?"))
    p = prep(reg, pitch="simple")
    files = X.build_package(p, ["midi", "ustx", "ufdata", "musicxml", "json", "csv", "wav"])
    out = X.write_package(files, tmp_path / "내보낸 파일 모음", "시험 곡_구간 1")
    again = X.write_package(files, tmp_path / "내보낸 파일 모음", "시험 곡_구간 1")
    assert out != again and not [x for x in out.parent.iterdir() if x.name.startswith(".")]
    m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert [v["folder"] for v in m["voices"]] == ["윗소리_ 하나_", "윗소리_ 하나_ (2)"]
    import hashlib

    for f in m["files"]:
        assert hashlib.sha256((out / f["path"]).read_bytes()).hexdigest() == f["sha256"]
    names = {x.relative_to(out).as_posix() for x in out.rglob("*") if x.is_file()}
    assert {"multitrack.mid", "multitrack.ustx", "multitrack.ufdata", "score.musicxml", "harmony.json", "guide_mix.wav",
            "윗소리_ 하나_/윗소리_ 하나_.mid", "윗소리_ 하나_ (2)/윗소리_ 하나_ (2)_guide.wav"} <= names
    assert len(names) == len(m["files"]) + 1


def test_individual_files_equal_tracks_of_combined():
    p = prep()
    all_ = one(p, "midi").tracks
    for i, v in enumerate(p.voices):
        assert one(p, "midi", voices=(v,)).tracks[0] == all_[i]


def test_cancel_or_failure_leaves_no_folder(tmp_path, monkeypatch):
    p = prep()
    with pytest.raises(AnalysisCancelled):
        X.build_package(p, ["midi", "json"], is_cancelled=lambda: True)
    files = X.build_package(p, ["midi", "json"])
    calls = iter([False, False, True])
    with pytest.raises(AnalysisCancelled):
        X.write_package(files, tmp_path, "곡", is_cancelled=lambda: next(calls))
    assert list(tmp_path.iterdir()) == []
    real = X.atomic_write_bytes

    def broken(path, data, **kw):
        if str(path).endswith(".json"):
            raise OSError(28, "No space left on device")
        real(path, data, **kw)

    monkeypatch.setattr(X, "atomic_write_bytes", broken)
    from amp.core.errors import StorageError

    with pytest.raises(StorageError, match="공간"):
        X.write_package(files, tmp_path, "곡")
    assert list(tmp_path.iterdir()) == []
