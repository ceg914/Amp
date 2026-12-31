"""내보내기 전 가사 연결 점검 (v0.7.4.2). 점검이 '빠진다'고 한 음절과 실제 파일에 없는 음절이 같은지까지 본다."""

from dataclasses import replace

import pytest

from amp.core.model import Note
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


# --- USTX 기본 글자와 같은 가사 'a' ----------------------------------------------------------
# USTX는 가사 없는 음표에 'a'를 적는다. 진짜 가사 'a'와 글자가 같아도 빠진 가사로 알리면 안 되고, 기본 글자를 가사로 세어 빠진 것을 가려도 안 된다.

SPLIT = ExportOptions(synth=SynthPrep(method=GUIDED))


def lyrics_in(f):
    return [n[3] for n in sorted(f.tracks[0].notes)]


def lost(f):
    return [(c.text, c.note_ids) for c in f.diffs[0].lost_lyrics]


@pytest.mark.parametrize("sing_as", ["text", "reading"])
@pytest.mark.parametrize(("syl", "want"), [
    ([("got", 1.0, ["a"]), ("a", 1.5, ["b"]), ("cat", 3.0, ["c"])], ["got", "a", "cat"]),  # 'a'가 혼자 한 음표
    ([("ma", 1.0, ["a"]), ("a", 1.25, ["a"]), ("got", 1.5, ["b"]), ("cat", 3.0, ["c"])], ["ma", "a", "got", "cat"]),  # 뒤에 붙음
    ([("got", 1.0, ["a"]), ("a", 1.5, ["b"]), ("cat", 1.75, ["b"]), ("ma", 3.0, ["c"])], ["got", "a", "cat", "ma"]),  # 앞에 붙음
    ([("a", 1.0, ["a"]), ("a", 1.25, ["a"]), ("got", 1.5, ["b"]), ("cat", 3.0, ["c"])], ["a", "a", "got", "cat"]),  # 둘 다 'a'
    ([("a", 1.0, ["a"]), ("got", 1.5, ["b"]), ("a", 1.75, ["b"]), ("cat", 3.0, ["c"])], ["a", "got", "a", "cat"]),  # 혼자인 것과 붙은 것이 이웃함
    ([("ma", 1.0, ["a"]), ("a", 1.25, ["a"])], ["ma", "a", "a", "a"]),  # 뒤의 두 음표는 가사가 없어 기본 글자
])
def test_the_word_a_written_to_ustx_is_not_reported_as_lost(syl, want, sing_as):
    p, o = make(NOTES, syl), replace(SPLIT, sing_as=sing_as)
    f = ustx.build_file(p, o)
    assert lyrics_in(f) == want
    assert lost(f) == [] and LC.for_files([f]) == []
    assert lost(F.build_midi(p, o)) == [] and lost(ufdata.build_file(p, o)) == []


def test_default_letters_never_hide_lyrics_that_are_really_lost():
    """'ma'와 'a'가 붙은 음표가 고친 음표에 가려 빠진다. 남은 음표들의 기본 글자 'a'가 가까이 있어도 'maa'가 모두 빠진 것으로 알린다."""
    p = make([("a", 1.0, 1.5, 60), ("x", 1.0, 1.5, 67), ("b", 1.5, 2.0, 62), ("c", 3.0, 3.5, 64)],
             [("ma", 1.0, ["a"]), ("a", 1.25, ["a"]), ("cat", 3.0, ["c"])], edited=("x",))
    f = ustx.build_file(p, SPLIT)
    assert lyrics_in(f) == ["a", "a", "cat"]  # x와 b의 기본 글자, c의 가사
    assert lost(f) == [("maa", ("a",))] == lost(ufdata.build_file(p, SPLIT))
    assert [(i.kind, i.text) for i in LC.for_files([f])] == [("file", "maa")]


def test_a_default_letter_on_a_piece_of_a_split_note_is_not_a_lyric():
    """b는 앞 음절 'got'을 이어 부르다 'cat'이 시작한다. 앞 음표와 멀어 이어 부르기를 못 쓰면 b의 첫 조각은 기본 글자다."""
    p = make([("d", 1.8, 2.1, 60), ("x", 1.8, 2.1, 67), ("a", 1.0, 1.3, 60), ("b", 2.4, 3.2, 62)],
             [("got", 1.0, ["a", "b"]), ("ma", 1.8, ["d"]), ("a", 1.95, ["d"]), ("cat", 2.8, ["b"])], edited=("x",))
    f = ustx.build_file(p, SPLIT)
    assert lyrics_in(f) == ["got", "a", "a", "cat"]  # got, x와 b 첫 조각의 기본 글자, cat
    assert lost(f) == [("maa", ("d",))] == lost(ufdata.build_file(p, SPLIT))


@pytest.mark.parametrize("seed", range(12))
def test_ustx_and_ufdata_lose_the_same_english_lyrics(seed, monkeypatch):
    """기본 글자가 없는 UFData를 기준으로 견준다. 두 형식은 정리한 음표가 같다."""
    monkeypatch.setattr("tests.export_songs.SYL", ["a", "ma", "got", "a", "cat", "la", "a", "a", "the", "na", "a", "sun", "day", "a"])
    p = song(seed)
    f, g = ustx.build_file(p, SPLIT), ufdata.build_file(p, SPLIT)
    assert any(len(n.syllable_ids) > 1 and "a" in n.lyric for n in pick_notes(p, SPLIT)[0])
    assert lost(f) == lost(g)


def test_harmony_voices_with_the_word_a(monkeypatch):
    monkeypatch.setattr("tests.export_songs.SYL", ["a", "ma", "got", "a", "cat", "la", "a", "a", "the", "na", "a", "sun", "day", "a"])
    reg, tempo, dur = region(2)
    p = X.prepare(reg, tempo, X.HarmonyExportOptions(synth=SynthPrep(method=GUIDED)), dur)
    files = {fmt: next(f for f in X.build_package(p, [fmt], individual=False) if f.fmt == fmt) for fmt in ("ustx", "ufdata")}
    assert len(files["ustx"].diffs) == len(p.voices) > 1
    assert any(len(n.syllable_ids) > 1 and "a" in n.lyric for v in p.voices for n in v.notes if n.lyric)
    texts = {fmt: [[c.text for c in d.lost_lyrics] for d in f.diffs] for fmt, f in files.items()}
    assert texts["ustx"] == texts["ufdata"]


# 가사가 'a'뿐인 음표가 정말 빠진 경우. 고친 음표(x, y)와 같은 때 시작하면 자동 음표는 파일에 들어가지 않는다.

@pytest.mark.parametrize(("syl", "written", "gone"), [
    ([("a", 1.0, ["a"]), ("got", 3.0, ["c"])], ["a", "a", "got"], [("a", ("a",))]),  # 가까이에 기본 글자만 있음
    ([("a", 1.0, ["a"]), ("a", 1.5, ["b"]), ("got", 3.0, ["c"])], ["a", "a", "got"], [("a", ("a",))]),  # 바로 옆 'a'는 제대로 적힘
    ([("a", 1.0, ["a"]), ("ma", 1.5, ["b"]), ("a", 1.75, ["b"]), ("got", 3.0, ["c"])], ["a", "ma", "a", "got"], [("a", ("a",))]),  # 옆 음표에서 나뉜 'a'
    ([("cat", 1.0, ["a"]), ("a", 1.5, ["b"]), ("got", 3.0, ["c"])], ["a", "a", "got"], [("cat", ("a",))]),  # 'a'는 남고 다른 가사가 빠짐
])
def test_the_word_a_that_is_really_lost_is_reported(syl, written, gone):
    p = make([*NOTES, ("x", 1.0, 1.5, 67)], syl, edited=("x",))
    f = ustx.build_file(p, SPLIT)
    assert lyrics_in(f) == written
    assert lost(f) == gone == lost(ufdata.build_file(p, SPLIT))
    assert [(i.kind, i.text, i.note_ids) for i in LC.for_files([f])] == [("file", *g) for g in gone]
    assert lost(ustx.build_file(p, replace(SPLIT, lyrics=False))) == []


def test_a_and_its_neighbour_lost_together_are_both_reported():
    p = make([*NOTES, ("x", 1.0, 1.5, 67), ("y", 1.5, 2.0, 69)], [("a", 1.0, ["a"]), ("cat", 1.5, ["b"]), ("a", 3.0, ["c"])], edited=("x", "y"))
    assert lost(ustx.build_file(p, SPLIT)) == [("a", ("a",)), ("cat", ("b",))]


def covered(notes, every):
    """자동 음표 몇 개를 고친 음표로 가린다 (같은 때 시작, 7반음 위)."""
    return [Note(f"x{i}", n.start, n.end, n.pitch + 7) for i, n in enumerate(notes) if i % every == 0]


@pytest.mark.parametrize("seed", range(12))
def test_random_songs_report_exactly_the_a_notes_that_were_left_out(seed, monkeypatch):
    monkeypatch.setattr("tests.export_songs.SYL", ["a", "ma", "got", "a", "cat", "la", "a", "a", "the", "na", "a", "sun", "day", "a"])
    p = song(seed)
    p.score.replace_notes([], covered(p.score.notes(), 3))
    f = ustx.build_file(p, SPLIT)
    kept = {n.id for n in f.report.prepared}
    alone = [n.id for n in pick_notes(p, SPLIT)[0] if n.lyric == "a"]
    want = [i for i in alone if i not in kept]
    assert want and len(want) < len(alone)
    assert [ids[0] for _t, ids in lost(f) if ids[0] in alone] == want
    letters = lambda x: sorted("".join(t for t, _ids in lost(x)))
    assert letters(f) == letters(ufdata.build_file(p, SPLIT))


def test_each_harmony_voice_reports_its_own_lost_a(monkeypatch):
    monkeypatch.setattr("tests.export_songs.SYL", ["a"] * 14)
    reg, tempo, dur = region(2)
    v = reg.voices[1]
    reg = reg.with_voice(replace(v, notes=tuple(sorted((*v.notes, *covered(v.notes, 3)), key=lambda n: n.start))))
    p = X.prepare(reg, tempo, X.HarmonyExportOptions(synth=SynthPrep(method=GUIDED)), dur)
    files = {fmt: next(f for f in X.build_package(p, [fmt], individual=False) if f.fmt == fmt) for fmt in ("ustx", "ufdata")}
    texts = {fmt: ["".join(c.text for c in d.lost_lyrics) for d in f.diffs] for fmt, f in files.items()}
    assert texts["ustx"] == texts["ufdata"] and texts["ustx"][1] and not texts["ustx"][0]


@pytest.mark.parametrize("synth", [None, SynthPrep(method=GUIDED)])
def test_notes_starting_within_one_tick_do_not_mix_up_their_lyrics(synth):
    """시작이 1틱 안에 몰린 음표는 파일에서 길이와 높이 순서로 다시 놓일 수 있다. 가사 'a'와 이웃 가사를 바꿔 보면 안 된다."""
    p = make([("a", 1.0, 1.5, 67), ("b", 1.0002, 1.5, 60), ("c", 1.0004, 1.5, 55), ("d", 2.0, 2.5, 64)],
             [("a", 1.0, ["a"]), ("cat", 1.0002, ["b"]), ("got", 1.0004, ["c"]), ("a", 2.0, ["d"])])
    f = ustx.build_file(p, ExportOptions(synth=synth))
    assert [n[3] for n in f.tracks[0].notes] == ["a", "cat", "got", "a"]
    assert lost(f) == []


# '가사 연결 변경 N개'도 같은 기준으로 센다. UFData는 기본 글자가 없어 기준이 된다.

def changes(f):
    """요약에 나오는 개수와, 음표마다 무엇이 바뀌었는지."""
    d = f.diffs[0]
    items = [(c.note_ids[0], c.text) for c in d.items if c.kind == "lyric"]
    assert len(items) == d.lyric_changes and f"가사 연결 변경 {len(items)}개" in d.summary()
    return items


@pytest.mark.parametrize(("syl", "want"), [
    ([("a", 1.0, ["a"]), ("got", 3.0, ["c"])], [("a", "'a' → 빠짐")]),  # 가까이에 기본 글자만 있음
    ([("a", 1.0, ["a"]), ("a", 1.5, ["b"]), ("got", 3.0, ["c"])], [("a", "'a' → 빠짐")]),  # 옆 음표의 'a'는 그대로라 세지 않음
    ([("a", 1.0, ["a"]), ("ma", 1.5, ["b"]), ("a", 1.75, ["b"])], [("a", "'a' → 빠짐"), ("b", "'maa' → 'ma' / 'a'")]),
    ([("got", 1.0, ["a"]), ("a", 1.5, ["b"]), ("a", 3.0, ["c"])], [("a", "'got' → 빠짐")]),  # 'a'는 모두 그대로
])
def test_lyric_change_count_includes_the_word_a(syl, want):
    p = make([*NOTES, ("x", 1.0, 1.5, 67)], syl, edited=("x",))
    assert changes(ustx.build_file(p, SPLIT)) == want == changes(ufdata.build_file(p, SPLIT))


def test_default_letters_and_kept_words_are_not_counted_as_lyric_changes():
    p = make(NOTES, [("a", 1.0, ["a"]), ("got", 3.0, ["c"])])  # b는 가사가 없어 기본 글자
    for o in (ExportOptions(), SPLIT, replace(SPLIT, lyrics=False), replace(SPLIT, sing_as="reading")):
        assert changes(ustx.build_file(p, o)) == []


def test_a_note_split_where_the_word_a_begins_is_counted_like_other_words():
    """b는 앞 음절 'got'을 이어 부르다 다음 단어가 시작한다."""
    for word in ("a", "cat"):
        p = make([("a", 1.0, 1.5, 60), ("b", 1.5, 2.5, 62)], [("got", 1.0, ["a", "b"]), (word, 2.0, ["b"])])
        got = [changes(ustx.build_file(p, SPLIT)), changes(ufdata.build_file(p, SPLIT))]
        assert got[0] == got[1] == [("b", f"'{word}' → '이어짐' / '{word}'")]


@pytest.mark.parametrize("synth", [None, SynthPrep(method=GUIDED)])
def test_notes_starting_within_one_tick_are_not_counted_as_lyric_changes(synth):
    p = make([("a", 1.0, 1.5, 67), ("b", 1.0002, 1.5, 60), ("c", 1.0004, 1.5, 55), ("d", 2.0, 2.5, 64)],
             [("a", 1.0, ["a"]), ("cat", 1.0002, ["b"]), ("got", 1.0004, ["c"]), ("a", 2.0, ["d"])])
    assert changes(ustx.build_file(p, ExportOptions(synth=synth))) == []


@pytest.mark.parametrize("seed", range(12))
def test_random_songs_count_the_same_lyric_changes_in_ustx_and_ufdata(seed, monkeypatch):
    monkeypatch.setattr("tests.export_songs.SYL", ["a", "ma", "got", "a", "cat", "la", "a", "a", "the", "na", "a", "sun", "day", "a"])
    p = song(seed)
    p.score.replace_notes([], covered(p.score.notes(), 3))
    got = changes(ustx.build_file(p, SPLIT))
    assert any(t == "'a' → 빠짐" for _i, t in got)
    assert got == changes(ufdata.build_file(p, SPLIT))
