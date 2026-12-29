"""고른 구간만 다시 맞추기와 직접 정한 시작점 (v0.8.1·v0.8.3, T109·T117~T119). 모델 없이 실제 정렬 계산만 돈다."""

from dataclasses import replace

import pytest

from amp.core.errors import EditError
from amp.engine.harmony import align_risk as AR
from amp.engine.harmony import lyric_plan as LP
from amp.engine.harmony import range_align as RA
from amp.engine.harmony import voice_evidence as VE
from amp.engine.harmony import voice_input as VI
from amp.engine.harmony import voice_lyrics as VLY
from amp.lyrics import engine as LE
from amp.lyrics import guard as GD
from amp.lyrics import ops
from amp.lyrics.model import LyricsState
from tests.test_lyrics import FakeRunner
from tests.test_voice_lyrics import mapping, options, region, sep  # noqa: F401 - 픽스처


def spots(*rows):
    return [RA.Spot(str(i), t, a, b, h) for i, (t, a, b, h) in enumerate(rows)]


ROW = (("가", 1.0, 1.5, False), ("나", 1.5, 2.0, False), ("다", 3.0, 3.5, False), ("라", 3.5, 4.0, False), ("마", 6.0, 6.5, False))


def test_t117_range_stays_between_its_neighbours():
    got, (a, b) = RA.plan(spots(*ROW), ["2", "3"], {}, 0.0, 10.0)
    assert (a, b) == (2, 4) and got == [RA.Window(("2", "3"), 1.5 + RA.MIN_S, 6.0)]
    got, _ = RA.plan(spots(*ROW), ["0"], {}, 0.5, 10.0)
    assert got == [RA.Window(("0",), 0.5, 1.5)]
    got, span = RA.plan(spots(*ROW), ["4"], {}, 0.5, 9.0)
    assert got == [RA.Window(("4",), 3.5 + RA.MIN_S, 9.0)] and span == (4, 5)


def test_t118_pins_split_the_range_and_pull_in_neighbours_out_of_order():
    # '다'를 4.5초로 옮기면 3.5초에 있던 '라'도 함께 다시 놓는다. 앞의 음절은 그대로다
    got, span = RA.plan(spots(*ROW), [], {"2": 4.5}, 0.0, 10.0)
    assert span == (2, 4) and got == [RA.Window(("2", "3"), 4.5, 6.0)]
    # 시작점 둘: 사이와 뒤를 따로 놓는다
    got, span = RA.plan(spots(*ROW), [], {"1": 2.0, "3": 5.0}, 0.0, 10.0)
    assert span == (1, 4) and got == [RA.Window(("1", "2"), 2.0, 5.0), RA.Window(("3",), 5.0, 6.0)]
    # 시작점 앞의 음절이 범위에 들면 시작점까지만
    got, _ = RA.plan(spots(*ROW), ["0", "1", "2"], {"2": 4.0}, 0.0, 10.0)
    assert got == [RA.Window(("0", "1"), 0.0, 4.0), RA.Window(("2", "3"), 4.0, 6.0)]


def test_t118_held_syllables_are_walls():
    row = list(ROW)
    row[3] = ("라", 3.5, 4.0, True)
    got, _ = RA.plan(spots(*row), ["1", "2", "3", "4"], {}, 0.0, 10.0)
    assert got == [RA.Window(("1", "2"), 1.0 + RA.MIN_S, 3.5), RA.Window(("4",), 4.0, 10.0)]
    with pytest.raises(EditError, match="직접 정한 시각"):
        RA.plan(spots(*row), [], {"2": 4.5}, 0.0, 10.0)  # 고정한 '라'(3.5초)보다 뒤로 갈 수 없다
    with pytest.raises(EditError, match="잠근 음절"):
        RA.plan(spots(*row), [], {"3": 3.6}, 0.0, 10.0)
    for bad, why in (({"0": 3.0, "1": 2.0}, "순서"), ({"0": 11.0}, "범위"), ({"9": 1.0}, "지금 가사에 없습니다")):
        with pytest.raises(EditError, match=why):
            RA.plan(spots(*ROW), [], bad, 0.0, 10.0)
    with pytest.raises(EditError, match="들어갈 자리"):
        RA.plan(spots(("가", 1.0, 1.01, True), ("나", 1.02, 1.03, False), ("다", 1.04, 1.1, True)), ["1"], {}, 0.0, 10.0)


def test_widen_joins_touching_suspects_only():
    rows = [AR.Syl(str(i), "가", 0, float(i), i + 0.5) for i in range(6)]
    reasons = [{"kind": AR.RISK, "ids": ["1", "2"]}, {"kind": AR.RISK, "ids": ["3"]}, {"kind": AR.UNSURE, "ids": ["4"]}, {"kind": AR.RISK, "ids": ["5"]}]
    assert RA.widen(rows, reasons, ["2"]) == ["1", "2", "3"]
    assert RA.widen(rows, reasons, ["2"], held={"3"}) == ["1", "2"]


@pytest.fixture
def song(region, sep):  # noqa: F811
    st = GD.set_text(LyricsState(), "가나 다라")
    r = region.with_voice(replace(region.voices[0], lyrics=st))
    return r, VI.resolve(r, r.voices[0].voice_id, sep, mapping(r)), FakeRunner([s.reading for s in st.text.syllables], [1.0, 2.0, 4.0, 5.0], 10.0)


def wrong(d, moves):
    """자동 정렬이 틀린 초안을 흉내 낸다. 소리(모델 출력)는 그대로다."""
    items = tuple({**it, "new": list(moves.get(k, it["new"]))} for k, it in enumerate(d.items))
    ids = [s.id for s in d.lyrics.text.syllables]
    al = d.lyrics.alignment
    al = al.with_timings({ids[k]: replace(al.timing(ids[k]), start=a, end=b) for k, (a, b) in moves.items()})
    risk = {"kind": AR.RISK, "level": VE.HOLD, "start": moves[2][0], "end": moves[3][1], "text": "다라", "ids": [ids[2], ids[3]], "why": "확인 필요"}
    return replace(d, items=items, lyrics=replace(d.lyrics, alignment=al), reasons=(risk,))


def test_t117_only_the_range_moves_and_text_stays(song, tmp_path):
    r, inp, run = song
    v, opt = r.voices[0], options(tmp_path)
    eng = LE.LyricsEngine(run)
    first = wrong(VLY.align(inp, v, r, opt, engine=eng), {2: (12.5, 12.6), 3: (12.7, 12.9)})
    ids = [s.id for s in v.lyrics.text.syllables]
    n = len(run.calls)
    got = RA.run(inp, v, r, opt, ids[2:], over=first, engine=eng)
    assert "asr" not in run.calls and got.lyrics.text == v.lyrics.text and got.info["mode"] == RA.MODE and got.info["from"] == first.draft_id
    now = {i["id"]: i for i in got.items}
    assert [round(now[i]["new"][0], 1) for i in ids] == [11.0, 12.0, 14.0, 15.0]
    assert [now[i]["origin"] for i in ids] == ["auto", "auto", "range", "range"] and now[ids[2]]["before"] == [12.5, 12.6]
    assert set(got.info["changed"]) == set(ids[2:]) and now[ids[0]]["new"] == first.items[0]["new"]
    assert not any(x["kind"] == AR.RISK and set(x["ids"]) & set(ids[2:]) and "확인 필요" == x["why"] for x in got.reasons)  # 앞의 의심은 지우고 새로 잰다
    assert run.calls[n:] == ["emissions", "ctc_align"]  # 그 구간만 짧게 잘라 한 번 더 듣는다. 앞의 계산은 보관한 것을 쓴다


def test_t118_a_user_start_is_exact_and_becomes_a_fixed_point(song, tmp_path):
    r, inp, run = song
    v, opt, eng = r.voices[0], options(tmp_path), LE.LyricsEngine(run)
    first = wrong(VLY.align(inp, v, r, opt, engine=eng), {2: (12.5, 12.6), 3: (12.7, 12.9)})
    ids = [s.id for s in v.lyrics.text.syllables]
    n = len(run.calls)
    got = RA.run(inp, v, r, opt, ids[2:], {ids[2]: 13.95}, over=first, engine=eng)
    assert run.calls[n:] == ["ctc_align"]  # 모델을 다시 돌리지 않는다
    now = {i["id"]: i for i in got.items}
    assert now[ids[2]]["new"][0] == 13.95 and now[ids[2]]["origin"] == "pinned" and now[ids[3]]["new"][0] == pytest.approx(15.0, abs=0.03)
    plan = LP.make(got, r)
    assert "직접 정한 시작점" in plan.row(ids[2]).why[0] and "12.50초" in plan.row(ids[2]).why[0]
    new = LP.apply(plan, r, {ids[2], ids[3]})
    al = new.voices[0].lyrics.alignment
    assert al.timing(ids[2]).user_edited and al.timing(ids[2]).start == 13.95 and not al.timing(ids[3]).user_edited and not al.timing(ids[0]).aligned  # 고른 것만 들어간다
    # 다시 전체를 맞춰도 직접 정한 시작은 그대로다
    again = VLY.align(inp, new.voices[0], new, opt, engine=eng)
    assert ids[2] not in {i["id"] for i in again.items}
    # 앞의 초안 둘은 그대로 남아 견줄 수 있다
    assert first.items[2]["new"] == [12.5, 12.6]


def test_t118_locked_and_edited_syllables_do_not_move(song, tmp_path):
    r, inp, run = song
    v, eng = r.voices[0], LE.LyricsEngine(run)
    ids = [s.id for s in v.lyrics.text.syllables]
    st = ops.set_times(v.lyrics, {ids[2]: (14.2, 14.6)})
    r2 = r.with_voice(replace(v, lyrics=st))
    got = RA.run(inp, r2.voices[0], r2, options(tmp_path), ids, engine=eng)
    assert ids[2] not in {i["id"] for i in got.items} and got.lyrics.alignment.timing(ids[2]) == st.alignment.timing(ids[2])
    with pytest.raises(EditError, match="직접 정했거나 잠근"):
        RA.run(inp, r2.voices[0], r2, options(tmp_path), [], {ids[2]: 13.0}, engine=eng)


def test_t117_nothing_found_changes_nothing(song, tmp_path):
    r, inp, run = song
    v, eng = r.voices[0], LE.LyricsEngine(run)
    with pytest.raises(EditError):
        RA.run(replace(inp), v, r, options(tmp_path), [], {v.lyrics.text.syllables[0].id: 19.99}, engine=eng)


def test_t119_no_path_rewrites_the_words_or_calls_recognition(song, tmp_path):
    """자동 정렬, 구간 정렬, 시작점을 정한 정렬을 넣고 저장했다 다시 열어도 가사의 글자·줄·음절 id는 처음 그대로고 받아쓰기는 한 번도 부르지 않는다 (T119)."""
    from amp.engine.harmony import state as ST
    from amp.project import harmony_io as HIO

    r, inp, run = song
    v, opt, eng = r.voices[0], options(tmp_path), LE.LyricsEngine(run)
    before, ids = v.lyrics.text, [s.id for s in v.lyrics.text.syllables]
    now = r
    for step in (lambda x: VLY.align(inp, x.voices[0], x, opt, engine=eng),
                 lambda x: RA.run(inp, x.voices[0], x, opt, ids[1:3], engine=eng),
                 lambda x: RA.run(inp, x.voices[0], x, opt, ids[2:], {ids[2]: 14.05}, engine=eng)):
        d = step(now)
        plan = LP.make(d, now)
        now = LP.apply(plan, now, {x.key for x in plan.rows})
        assert now.voices[0].lyrics.text == before
    assert "asr" not in run.calls and run.calls
    HIO.save(tmp_path / "h", ST.HarmonyState((now,), now.region_id, 2))
    st = HIO.load(tmp_path / "h", []).regions[0].voices[0].lyrics
    assert st.text == before and st.alignment.timing(ids[2]).start == 14.05 and st.alignment.timing(ids[2]).user_edited
