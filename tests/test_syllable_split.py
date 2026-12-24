"""음절마다 음표 나누기 (v0.7.4.2): 피아노 롤 편집 명령의 계획과 내보내기 나누기의 일치."""

from dataclasses import replace

import numpy as np
import pytest

from amp.core.editing import MIN_NOTE_DURATION
from amp.export.common import ExportOptions, pick_notes
from amp.export.synth_prep import GUIDED, SynthPrep, run
from amp.lyrics import ops, split
from amp.lyrics.model import LyricsState, MelismaDecision, NoteLink
from tests.export_songs import song
from tests.test_guided_prep import make


def sids(p):
    return [s.id for s in p.lyrics.text.syllables]


def links(ly, ids):
    return [[(lk.note_id, lk.confirmed) for lk in ly.alignment.links.get(i, ())] for i in ids]


def test_split_at_syllable_starts_keeps_pitch_range_and_confirmed_links():
    p = make([("a", 1.0, 2.0, 60), ("b", 2.0, 2.4, 62)], [("가", 1.0, ["a"]), ("나", 1.4, ["a"]), ("다", 1.7, ["a", "b"])])
    r = split.plan(p.score.notes(), ["a", "b"], p.lyrics)
    assert [(n.start, n.end, n.pitch) for n in r.added] == [(1.0, 1.4, 60), (1.4, 1.7, 60), (1.7, 2.0, 60)]
    assert [n.id for n in r.removed] == ["a"] and r.skipped == (("b", split.NO_SYLLABLE),)
    ids = [n.id for n in r.added]
    assert len(set(ids)) == 3 and not {"a", "b"} & set(ids)
    assert links(r.lyrics, sids(p)) == [[(ids[0], True)], [(ids[1], True)], [(ids[2], True), ("b", True)]]  # 멜리스마 연결은 그대로
    assert {n.origin_ids for n in r.added} == {("a",)}
    assert p.score.get("a") is not None and links(p.lyrics, sids(p))[0] == [("a", True)]  # 원래 것은 그대로


def test_syllable_carried_from_the_previous_note_stays_before_the_new_one():
    p = make([("a", 1.0, 1.5, 60), ("b", 1.5, 2.5, 62)], [("가", 1.0, ["a", "b"]), ("나", 1.9, ["b"])])
    ids = sids(p)
    p.lyrics = replace(p.lyrics, alignment=replace(p.lyrics.alignment, melisma={ids[0]: MelismaDecision("melisma", ("a", "b"))}))
    r = split.plan(p.score.notes(), ["b"], p.lyrics)
    x, y = r.added
    assert (x.end, y.start) == (1.9, 1.9)
    assert links(r.lyrics, ids) == [[("a", True), (x.id, True)], [(y.id, True)]]
    assert r.lyrics.alignment.melisma[ids[0]].note_ids == ("a", x.id)  # 사용자 멜리스마 판정도 앞 조각을 가리킨다


@pytest.mark.parametrize(("starts", "reason"), [((1.0, None), split.NO_TIME), ((1.0, 2.5), split.NO_TIME), ((1.5, 1.2, 1.4), split.NO_TIME)])
def test_unusable_times_are_left_alone_unless_equal_is_chosen(starts, reason):
    p = make([("a", 1.0, 2.0, 60)], [(c, t, ["a"]) for c, t in zip("가나다", starts)])
    r = split.plan(p.score.notes(), ["a"], p.lyrics)
    assert not r.removed and r.skipped == (("a", reason),) and r.lyrics is p.lyrics
    r = split.plan(p.score.notes(), ["a"], p.lyrics, equal=True)
    assert r.equal == 1 and len(r.added) == len(starts) and np.allclose([n.end - n.start for n in r.added], 1.0 / len(starts))


def test_too_short_note_is_not_split_into_nothing():
    p = make([("a", 1.0, 1.05, 60)], [("가", 1.0, ["a"]), ("나", 1.02, ["a"])])
    assert split.plan(p.score.notes(), ["a"], p.lyrics, equal=True).skipped == (("a", split.TOO_SHORT),)


def test_without_lyrics_nothing_happens():
    p = make([("a", 1.0, 2.0, 60)])
    assert split.plan(p.score.notes(), ["a"], LyricsState()).removed == ()


@pytest.mark.parametrize("seed", range(25))
def test_random_songs_keep_sound_and_lyrics(seed):
    p = song(seed)
    notes = p.score.notes()
    r = split.plan(notes, [n.id for n in notes], p.lyrics, equal=bool(seed % 2))
    after = [n for n in notes if n not in r.removed] + list(r.added)
    assert all(n.end - n.start >= MIN_NOTE_DURATION - 1e-9 for n in r.added) and len({n.id for n in after}) == len(after)
    for n in r.removed:  # 조각을 이으면 원래 음표
        ps = [x for x in r.added if x.origin_ids == n.origin_ids and n.start - 1e-9 <= x.start < n.end]
        assert ps[0].start == n.start and ps[-1].end == n.end and all(a.end == b.start for a, b in zip(ps, ps[1:])) and {x.pitch for x in ps} == {n.pitch}
    known = {n.id for n in after}
    old, new = p.lyrics.alignment, r.lyrics.alignment
    assert all(lk.note_id in known for ls in new.links.values() for lk in ls)
    assert {s: len(v) for s, v in old.links.items()} == {s: len(v) for s, v in new.links.items()}
    assert {s: [(x.confirmed, x.source) for x in v] for s, v in old.links.items()} == {s: [(x.confirmed, x.source) for x in v] for s, v in new.links.items()}
    assert r.lyrics.text == p.lyrics.text and new.timings == old.timings and r.lyrics.pronunciation == p.lyrics.pronunciation


def test_same_cuts_as_export():
    """피아노 롤에서 나눈 뒤 내보내기 = 내보낼 때 나누기 (같은 절단 함수)."""
    for k in range(8):
        p = song(k)
        s = SynthPrep(method=GUIDED, legato_gap_s=0, other_gap_s=0, min_note_s=0, split_syllables=True, split_edited=True)
        a, st = run(p, pick_notes(p, ExportOptions())[0], s)
        if st.split_equal:
            continue
        r = split.plan(p.score.notes(), [n.id for n in p.score.notes()], p.lyrics)
        p.score.replace_notes([n.id for n in r.removed], list(r.added))
        p.lyrics = r.lyrics
        b, _ = run(p, pick_notes(p, ExportOptions())[0], replace(s, split_syllables=False))
        assert [(n.start, n.end, n.pitch, n.lyric) for n in a] == [(n.start, n.end, n.pitch, n.lyric) for n in b]


def test_times_edited_later_do_not_change_an_applied_split():
    p = make([("a", 1.0, 2.0, 60)], [("가", 1.0, ["a"]), ("나", 1.5, ["a"])])
    r = split.plan(p.score.notes(), ["a"], p.lyrics)
    ly = ops.set_times(r.lyrics, {sids(p)[1]: (1.6, 1.9)})
    assert [lk.note_id for lk in ly.alignment.links[sids(p)[1]]] == [r.added[1].id]
    assert NoteLink  # 연결 자료형은 그대로 쓴다
