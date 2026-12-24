"""내보내기 전 가사 연결 점검 (v0.7.4.2). 점검이 '빠진다'고 한 음절과 실제 파일에 없는 음절이 같은지까지 본다."""

from dataclasses import replace

import pytest

from amp.export import formats as F
from amp.export import harmony_export as X
from amp.export import lyric_check as LC
from amp.export import ufdata, ustx
from amp.export.common import ExportOptions, pick_notes
from amp.export.synth_prep import GUIDED, SynthPrep
from amp.lyrics.model import NoteLink
from tests.export_songs import region, song
from tests.test_guided_prep import make

NOTES = [("a", 1.0, 1.5, 60), ("b", 1.5, 2.0, 62), ("c", 3.0, 3.5, 64)]


def run(p, fmt="midi", **k):
    o = ExportOptions(**k)
    return LC.for_project(p, pick_notes(p, o)[0], fmt, o)


def found(issues):
    return [(i.kind, i.text) for i in issues]


@pytest.mark.parametrize("fmt", ["midi", "musicxml", "ustx", "ufdata", "json", "csv"])
def test_every_format_reports_the_same_missing_lyrics(fmt):
    p = make(NOTES, [("가", 1.0, ["a"]), ("나", 1.5, []), ("다", 2.3, []), ("라", None, []), ("마", 3.0, ["gone"])])
    got = run(p, fmt)
    assert found(got) == [("unlinked", "나"), ("no_note", "다"), ("dead", "마"), ("unlinked", "라")] and all(i.lost for i in got)
    assert got[0].note_ids == ("b",) and got[0].start == 1.5
    assert run(p, fmt, lyrics=False) == []


def test_clean_lyrics_and_songs_without_lyrics_have_no_issues():
    assert run(make(NOTES, [("가", 1.0, ["a", "b"]), ("다", 3.0, ["c"])])) == [] and run(make(NOTES)) == []


def test_range_ignores_lyrics_elsewhere_but_reports_a_cut_syllable():
    p = make(NOTES, [("가", 1.0, ["a", "b"]), ("다", 3.0, ["c"])])
    assert found(run(p, range=(2.9, 4.0))) == []
    # 가: 첫 음표가 범위 앞이라 이어 부르는 음표만 남는다 → 글자가 빠진다
    got = run(p, range=(1.4, 2.5))
    assert found(got) == [("outside", "가")]
    assert "가" not in str(F.build_midi(p, ExportOptions(range=(1.4, 2.5))).tracks)


def test_order_and_place():
    p = make(NOTES, [("가", 1.0, ["b"]), ("나", 1.5, ["a"]), ("다", 3.0, ["c"])])
    assert found(run(p)) == [("misplaced", "나")]
    p = make(NOTES, [("가", 1.0, ["c"])])
    assert found(run(p)) == [("misplaced", "가")]


def test_several_syllables_on_a_note_unless_it_will_be_split():
    p = make(NOTES, [("가", 1.0, ["a"]), ("나", 1.2, ["a"])])
    got = run(p)
    assert found(got) == [("multi", "가나")] and not got[0].lost
    assert run(p, synth=SynthPrep()) == [] and found(run(p, "ustx", synth=SynthPrep())) == [("multi", "가나")]  # 기존 방식은 USTX를 나누지 않는다
    assert run(p, "ustx", synth=SynthPrep(method=GUIDED)) == []


def test_encoding_and_lrc():
    p = make(NOTES, [("가", 1.0, ["a"]), ("뷁", 1.5, ["b"]), ("é", 3.0, ["c"])])
    assert run(p) == [] and ("encoding", "é") in found(run(p, midi_lyric_encoding="cp949"))
    p = make(NOTES, [("가", 1.0, []), ("나", None, ["a"])])
    assert found(run(p, "lrc")) == [("untimed", "나")]


def test_partly_dead_link():
    p = make(NOTES, [("가", 1.0, ["a", "gone"])])
    assert found(run(p)) == [("part_dead", "가")]


@pytest.mark.parametrize("seed", range(12))
def test_missing_list_matches_the_real_file(seed):
    p = song(seed)
    if seed % 3 == 0:  # 없는 음표를 가리키는 연결도 섞는다
        al = p.lyrics.alignment
        sid = next(iter(al.links))
        p.lyrics = replace(p.lyrics, alignment=al.with_links({sid: [NoteLink("없음")]}))
    o = ExportOptions(range=(2.0, 9.0) if seed % 2 else None)
    issues = LC.for_project(p, pick_notes(p, o)[0], "ustx", o)
    lost = {i.syllable_id for i in issues if i.lost}
    want = [s for s in p.lyrics.text.syllables if s.id not in lost]
    if o.range is not None:
        carried = {i for n in pick_notes(p, o)[0] for i in n.syllable_ids}
        want = [s for s in want if s.id in carried]
        assert all(p.lyrics.alignment.timing(s.id).start is None or not 2.0 <= p.lyrics.alignment.timing(s.id).start < 9.0 or s.id in carried
                   for s in p.lyrics.text.syllables if s.id not in lost)
    text = "".join(s.text for s in want)
    for f in (F.build_midi(p, o), F.build_musicxml(p, o), ustx.build_file(p, o), ufdata.build_file(p, o)):
        got = "".join(n[3] for n in sorted(f.tracks[0].notes) if n[3] not in ("", "-", "+~", "a"))
        gone = "".join(i.text for i in LC.for_files([f]))  # 연결은 멀쩡하지만 형식 한계로 빠진 글자도 빠짐없이 알린다
        assert sorted(got + gone) == sorted(text), f.fmt


def test_lyrics_the_format_cannot_hold_are_reported():
    """같은 높이의 음표가 겹치면 MIDI는 앞 음표를 잃고, MusicXML은 16분음표 자리가 같은 음표를 하나만 남긴다."""
    p = make([("a", 1.0, 1.52, 60), ("b", 1.5, 2.0, 60), ("c", 3.0, 3.03, 64), ("d", 3.04, 3.5, 66)],
             [("가", 1.0, ["a"]), ("나", 1.5, ["b"]), ("다", 3.0, ["c"]), ("라", 3.04, ["d"])])
    o = ExportOptions()
    assert [i.text for i in LC.for_files([F.build_midi(p, o)])] == ["가"]
    assert [i.text for i in LC.for_files([F.build_musicxml(p, o)])] in (["다"], ["라"])
    assert LC.for_files([ustx.build_file(p, o)]) == [] and LC.for_files([ufdata.build_file(p, o)]) == []


def test_harmony_voice_without_links_is_reported_by_name():
    reg, tempo, dur = region(2)
    v = reg.voices[1]
    ly = replace(v.lyrics, alignment=replace(v.lyrics.alignment, links={}))
    reg = reg.with_voice(replace(v, lyrics=ly))
    p = X.prepare(reg, tempo, X.HarmonyExportOptions(), dur)
    for fmt in ("midi", "musicxml", "ustx", "ufdata", "json", "csv"):
        got = [i for i in LC.for_voices(p, fmt) if i.voice == v.name and i.lost]
        assert len(got) == len(v.lyrics.text.syllables), fmt
    assert LC.for_voices(p, "wav") == []
    assert any("연결되지 않은" in x or "음표가 없는" in x for x in LC.summary(LC.for_voices(p, "midi")))
