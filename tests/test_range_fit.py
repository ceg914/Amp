"""메인 보컬의 구간 맞추기 계산 (v0.8.7, T133~T136의 계산 부분). 정렬 모델 출력은 합성 값이고 CTC 정렬은 실제 코드다."""

from __future__ import annotations

from dataclasses import replace

import pytest

from amp.core.errors import EditError
from amp.core.model import Note
from amp.lyrics import guard as GD
from amp.lyrics import linking, ops
from amp.lyrics import range_fit as RF
from amp.lyrics.engine import LyricsEngine
from amp.lyrics.model import LyricsState
from tests.test_lyrics import FakeRunner, _req

TRUE = [1.0, 2.0, 3.0, 4.0, 6.0, 7.0]
WRONG = [1.0, 2.0, 2.2, 2.4, 6.0, 7.0]  # 셋째·넷째 음절이 앞으로 몰렸다


def state(starts=WRONG) -> LyricsState:
    st = GD.set_text(LyricsState(), "가나다라 마바")
    from amp.lyrics.model import SyllableTiming

    t = {s.id: SyllableTiming(a, (starts[k + 1] if k + 1 < len(starts) and starts[k + 1] - a < 1.2 else a + 0.5), 0.8, "model", "inferred") for k, (s, a) in enumerate(zip(st.text.syllables, starts))}
    return replace(st, alignment=st.alignment.with_timings(t))


@pytest.fixture
def song(tmp_path):
    st = state()
    run = FakeRunner([s.reading for s in st.text.syllables], TRUE, 9.0)
    return st, [s.id for s in st.text.syllables], run, LyricsEngine(run), _req(tmp_path)


def starts(st, ids):
    return [round(st.alignment.timing(i).start, 1) for i in ids]


def test_t133_range_without_pin_moves_only_the_range(song):
    st, ids, run, eng, req = song
    c = RF.fit(st, req, ids[2:4], {}, 9.0, engine=eng)
    assert [x.id for x in c.changes if x.origin == "range"] == ids[2:4] and "asr" not in run.calls
    new = RF.apply(st, c)
    assert starts(new, ids) == TRUE and new.text is st.text and RF.outside(st, new, ids[2:4]) == []
    assert new.guard is st.guard and new.alignment.links == st.alignment.links


@pytest.mark.parametrize("pins", [{2: 3.02}, {2: 3.02, 3: 4.05}])
def test_t133_one_or_two_pins_are_exact(song, pins):
    st, ids, run, eng, req = song
    c = RF.fit(st, req, ids[2:4], {ids[k]: t for k, t in pins.items()}, 9.0, engine=eng)
    new = RF.apply(st, c)
    for k, t in pins.items():
        got = new.alignment.timing(ids[k])
        assert got.start == t and got.user_edited and got.start_source == "user"
    assert starts(new, ids) == pytest.approx(TRUE, abs=0.1) and RF.outside(st, new, ids[2:4]) == [] and "asr" not in run.calls
    again = RF.fit(new, req, ids[2:4], {ids[2]: 2.9}, 9.0, engine=eng)  # 찍은 자리를 다시 옮길 수 있다
    assert RF.apply(new, again).alignment.timing(ids[2]).start == 2.9


def test_t133_third_pin_is_refused(song):
    st, ids, *_ = song
    with pytest.raises(EditError, match="2개까지"):
        RF.plan(st, ids[:4], {ids[0]: 1.0, ids[1]: 2.0, ids[2]: 3.0}, 0.0, 9.0)


def test_t134_wrong_pin_stays_inside_and_says_so(song):
    """한 음절 넘게 틀린 자리에 찍어도 구간 밖은 움직이지 않는다. 고정한 음절과 부딪히면 이름을 대고 멈춘다."""
    st, ids, _run, eng, req = song
    c = RF.fit(st, req, ids[2:4], {ids[2]: 4.0}, 9.0, engine=eng)  # '다'의 자리에 '라'의 때를 찍었다
    new = RF.apply(st, c)
    assert new.alignment.timing(ids[2]).start == 4.0 and RF.outside(st, new, ids[2:4]) == [] and not RF._inverted(ids, new.alignment.timing)
    fixed = ops.set_times(st, {ids[4]: (6.0, 6.5)})
    with pytest.raises(EditError, match="'마'은"):
        RF.fit(fixed, req, ids[2:4], {ids[3]: 6.4}, 9.0, engine=eng)
    locked = GD.lock(st, [ids[2]])
    with pytest.raises(EditError, match="잠근"):
        RF.plan(locked, ids[2:4], {ids[2]: 3.0}, 0.0, 9.0)


def test_t134_reach_names_every_syllable_that_will_move(song):
    st, ids, _run, eng, req = song
    assert RF.reach(st, ids[2:4], {}, 0.0, 9.0) == ids[2:4]
    wide = RF.reach(st, ids[2:4], {ids[2]: 1.5}, 0.0, 9.0)
    c = RF.fit(st, req, wide, {ids[2]: 1.5}, 9.0, engine=eng)
    assert wide == ids[1:4] and RF.outside(st, RF.apply(st, c), wide) == []


def test_t135_only_the_chosen_ones_and_never_out_of_order(song):
    st, ids, _run, eng, req = song
    c = RF.fit(st, req, ids[2:4], {}, 9.0, engine=eng)
    one = RF.apply(st, c, [ids[3]])
    assert starts(one, ids) == [1.0, 2.0, 2.2, 4.0, 6.0, 7.0]
    with pytest.raises(EditError, match="함께 고르"):
        RF.apply(st, c, [ids[2]])  # '다'만 옮기면 '라'를 넘는다
    with pytest.raises(EditError, match="고르세요"):
        RF.apply(st, c, [])


def test_t135_late_candidate_never_overwrites_an_edit(song):
    st, ids, _run, eng, req = song
    c = RF.fit(st, req, ids[2:4], {}, 9.0, engine=eng)
    edited = ops.set_times(st, {ids[3]: (3.3, 3.6)})
    with pytest.raises(EditError, match="가사가 바뀌었습니다"):
        RF.apply(edited, c)
    far = ops.set_times(st, {ids[5]: (7.2, 7.5)})  # 다른 자리를 고친 것은 괜찮다
    new = RF.apply(far, c)
    assert new.alignment.timing(ids[5]).start == 7.2 and starts(new, ids[2:4]) == [3.0, 4.0]


def test_t136_text_locks_links_and_removed_words_stay(song):
    st, ids, run, eng, req = song
    notes = [Note(f"n{k}", a, a + 0.5, 60 + k) for k, a in enumerate(TRUE)]
    st = linking.auto_link(state(TRUE), notes)
    bad, ids = state(), [s.id for s in st.text.syllables]
    st = replace(st, alignment=st.alignment.with_timings({i: bad.alignment.timing(s.id) for i, s in zip(ids, bad.text.syllables)}))
    st = GD.lock(linking.confirm_links(st, [ids[2]]), [ids[0]])
    c = RF.fit(st, req, ids, {}, 9.0, engine=eng)  # 전부 골라도 잠근 음절은 벽이다
    assert ids[0] not in {x.id for x in c.changes}
    new = RF.apply(st, c, notes=notes, relink=True)
    assert new.text is st.text and new.guard is st.guard and new.pronunciation == st.pronunciation
    assert new.alignment.links[ids[2]] == st.alignment.links[ids[2]] and {lk.note_id for v in new.alignment.links.values() for lk in v} <= {n.id for n in notes}
    same = RF.apply(st, c, notes=notes, relink=False)
    assert same.alignment.links == st.alignment.links and "asr" not in run.calls


def test_no_room_is_an_error_and_changes_nothing(song):
    st, ids, _run, eng, req = song
    tight = ops.set_times(st, {ids[4]: (2.1, 2.4)})  # 직접 정한 음절이 바로 뒤에 있다
    with pytest.raises(EditError, match="자리가"):
        RF.fit(tight, req, ids[2:4], {}, 9.0, engine=eng)
    assert starts(tight, ids[2:4]) == [2.2, 2.4]


def test_suspects_name_the_crowded_place_and_missing_times(song):
    st, ids, run, eng, req = song
    got = RF.suspects(st, req, duration=9.0, engine=eng)
    assert got and set(got[0]["ids"]) & set(ids[2:4]) and "asr" not in run.calls and st.alignment.timing(ids[2]).start == 2.2
    gone = ops.clear_times(st, [ids[4]]) if hasattr(ops, "clear_times") else replace(st, alignment=st.alignment.with_timings({ids[4]: type(st.alignment.timing(ids[4]))()}))
    more = [x for x in RF.suspects(gone, req, duration=9.0, engine=eng) if x["kind"] == "missing"]
    assert len(more) == 1 and more[0]["ids"] == [ids[4]] and more[0]["end"] <= 7.0
    assert RF.suspects(state(TRUE), req, duration=9.0, engine=eng) == []


def test_a_free_neighbour_gives_way_when_a_pin_leaves_no_room(song):
    """시작점과 바로 뒤 음절 사이가 좁으면, 고정하지 않은 뒤 음절까지 넓힌다. 고정했으면 까닭을 알리고 멈춘다."""
    st, ids, _run, eng, req = song
    close = ops.set_times(st, {ids[4]: (4.03, 4.5)}, source="model")
    assert RF.reach(close, ids[2:4], {ids[2]: 3.0, ids[3]: 4.0}, 0.0, 9.0) == ids[2:5]
    fixed = ops.set_times(st, {ids[4]: (4.03, 4.5)})
    with pytest.raises(EditError, match="자리가"):
        RF.reach(fixed, ids[2:4], {ids[2]: 3.0, ids[3]: 4.0}, 0.0, 9.0)
