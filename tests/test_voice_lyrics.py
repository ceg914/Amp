"""성부별 가사의 입력·시간축·초안·반영 (v0.7.6: T61·T63~T69·T74·T75·T78). Qt 없이 돈다. 인식·정렬 모델은 정해진 답을 내는 가짜다.
실제 모델로 하는 확인은 tests/test_voice_lyrics_real.py와 docs/eval_v076에 따로 있다. 여기 결과를 실제 모델 검증으로 세지 않는다."""

import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from amp.core import protect as PT
from amp.core.errors import AmpError, AnalysisTimeout, EditError
from amp.engine.context import AnalysisCancelled, CancelToken
from amp.engine.harmony import edits as E
from amp.engine.harmony import lyric_plan as LP
from amp.engine.harmony import patches as P
from amp.engine.harmony import state as ST
from amp.engine.harmony import voice_evidence as VE
from amp.engine.harmony import voice_input as VI
from amp.engine.harmony import voice_jobs as VJ
from amp.engine.harmony import voice_lyrics as VLY
from amp.lyrics import asr, ctc, draft as DR, engine as LE, guard as GD, linking, mms, ops
from amp.lyrics.asr import AsrError, load_model
from amp.lyrics.model import LyricsState, SyllableTiming
from amp.project import harmony_io as HIO
from amp.project import separation_store as SS
from amp.project import voice_lyrics as VS
from tests.separation_fixture import make
from tests.test_lyrics import FakeRunner
from tests.test_revoice import LOW, TOP, result

SR = 44100
START, END = 10.0, 20.0


def tone(hz, seconds, sr=SR, bright=0.85, level=0.2):
    """배음이 있는 소리. bright가 작으면 입을 다문 소리에 가깝다."""
    t = np.arange(int(seconds * sr)) / sr
    y = sum(bright ** (k - 1) * np.sin(2 * np.pi * hz * k * t) for k in range(1, 25) if hz * k < 0.45 * sr)
    y = level * y / np.abs(y).max()
    r = min(len(y) // 4, int(0.01 * sr))
    y[:r] *= np.linspace(0, 1, r)
    y[-r:] *= np.linspace(1, 0, r)
    return y


def noise(seconds, sr=SR, level=0.03, seed=0):
    return level * np.random.default_rng(seed).standard_normal(int(seconds * sr))


def lay(n, *parts, sr=SR):
    """[(시작 초, 파형)] → 길이 n의 파형."""
    y = np.zeros(n)
    for at, w in parts:
        i = int(round(at * sr))
        y[i:i + len(w)] += w[:n - i]
    return y


@pytest.fixture
def region():
    return ST.region_from_result("region_001", result([TOP, LOW], START, END))


def waves(sr=SR, seconds=10.0, slots=5):
    y = np.zeros((slots, int(seconds * sr)), np.float32)
    y[0] = lay(y.shape[1], *[(a - START, tone(523, b - a, sr)) for a, b, _p in TOP], sr=sr)
    y[1] = lay(y.shape[1], *[(a - START, tone(262, b - a, sr)) for a, b, _p in LOW], sr=sr)
    return y


ROWS = [(0, [(a, b, 523.0) for a, b, _p in TOP]), (1, [(a, b, 262.0) for a, b, _p in LOW])]


@pytest.fixture
def sep(tmp_path):
    return make(tmp_path / "harmony", waves(), offset=int(START * SR), rows=ROWS)


def mapping(region, auto=False, order=(0, 1)):
    return {"voices": {s: region.voices[k].voice_id for k, s in enumerate(order)}, "auto": auto}


def options(tmp_path, **k):
    return VLY.Options(str(tmp_path / "w"), str(tmp_path / "m"), str(tmp_path / "cache"), language="ko", **k)


def seg(text, a, b, words=None, **k):
    """입력 파형의 시각으로 적은 인식 줄."""
    words = words or [(text, a, b)]
    return {"start": a, "end": b, "text": text, "avg_logprob": -0.2, "no_speech_prob": 0.1, "compression_ratio": 1.0, "activity": 0.9,
            "words": [{"text": t, "start": x, "end": y, "probability": 0.9} for t, x, y in words], **k}


# --- T61: 성부마다 자기 소리 -------------------------------------------------------------------


def test_t61_each_voice_uses_its_own_slot_even_after_reordering(region, sep):
    m = mapping(region)
    a, b = (VI.resolve(region, v.voice_id, sep, m) for v in region.voices)
    assert (a.slot, b.slot) == (0, 1) and a.sha256 != b.sha256 and not a.problem and not a.hold
    np.testing.assert_array_equal(a.read(), sep.read(0))
    turned = replace(region, voices=region.voices[::-1])
    for v in turned.voices:
        got = VI.resolve(turned, v.voice_id, sep, m)
        assert got.slot == m_slot(m, v.voice_id) and got.identity == (a if v.voice_id == a.voice_id else b).identity
    assert "슬롯 1" in a.summary() and "S0" in a.summary() and a.voice_name in a.summary()


def m_slot(m, vid):
    return next(k for k, v in m["voices"].items() if v == vid)


def test_t61_no_mixed_vocal_or_guide_when_the_slot_is_missing_or_broken(region, sep):
    v = region.voices[0].voice_id
    for got in (VI.resolve(region, v, None, None), VI.resolve(region, v, sep, {"voices": {}, "auto": False})):
        assert got.problem and got.axis is None and "직접 입력" in got.problem
    p = sep.path(0)
    data = p.read_bytes()
    at = len(data) * 3 // 20  # 소리가 있는 11.5초 근처
    p.write_bytes(data[:at] + bytes(4000) + data[at + 4000:])
    got = VI.resolve(region, v, sep, mapping(region))  # 크기가 같으면 읽을 때 안다
    with pytest.raises(AmpError):
        got.read()
    p.unlink()
    got = VI.resolve(region, v, sep, mapping(region))
    assert "나누지 않은 보컬로 대신하지 않았습니다" in got.problem and got.source == DR.SLOT


def test_t66_uncertain_mapping_must_be_heard_first(region, sep, tmp_path):
    vid = region.voices[0].voice_id
    got = VI.resolve(region, vid, sep, mapping(region, auto=True))
    assert got.hold and "자동" in got.doubts[0]
    with pytest.raises(EditError, match="듣고 확인"):
        VLY.recognize(got, region.voices[0], region, options(tmp_path), engine=LE.LyricsEngine(FakeRunner(segments=[seg("가", 1, 2)])))
    ok = VI.resolve(region, vid, sep, mapping(region, auto=True), confirmed={got.stamp})
    assert not ok.hold and ok.record()["confirmed"]
    other = VI.resolve(region, vid, sep, mapping(region, auto=True, order=(1, 0)), confirmed={got.stamp})
    assert other.hold  # 슬롯을 바꾸면 다시 듣는다
    moved = E.move_notes(region, [region.voices[1].notes[0].id], vid)
    f0 = {x["slot"]: sep.result().voice(x["voice_id"]) for x in sep.result().meta["slots"]}
    got = VI.resolve(moved, vid, sep, mapping(region), f0=f0, first_frame=sep.result().start_frame)
    assert got.hold and "소리는 바뀌지 않습니다" in got.doubts[0]


def test_l1_only_when_chosen_and_has_its_own_identity(region, tmp_path):
    from amp.project import separation_fix as SF

    s = make(tmp_path / "h", waves(), offset=int(START * SR), rows=ROWS)
    y = np.stack([s.read(i) for i in range(5)])
    y[0, 50000:50200] *= 0.5
    f = SF.save(s, [P.Patch(0, 50100, 50000, y[0, 50000:50200], y[0, 50000:50200], y[0, 50000:50200], ())], [], {"version": 1}, y, [], -30.0)
    a = VI.resolve(region, region.voices[0].voice_id, s, mapping(region))
    b = VI.resolve(region, region.voices[0].voice_id, f, mapping(region), wave=VI.L1)
    assert a.wave == "S0" and b.wave == "L1" and a.identity != b.identity and "보정본" in b.label
    np.testing.assert_array_equal(b.read(), y[0])


# --- T65: 시간축 -------------------------------------------------------------------------------


@pytest.mark.parametrize("sr", [44100, 48000])
@pytest.mark.parametrize("offset", [0, 441000, 1234567])
def test_t65_one_conversion_within_a_sample(region, tmp_path, sr, offset):
    s = make(tmp_path / "h", waves(sr)[:, : 5 * sr], sr=sr, offset=offset)
    r = replace(region, start=offset / sr, end=offset / sr + 5)
    a, b = r.start + 1.23456, r.start + 3.98765
    got = VI.resolve(r, r.voices[0].voice_id, s, mapping(r), start=a, end=b)
    ax = got.axis
    assert 0 <= ax.zero - a < 1 / sr and 0 <= ax.end - b < 1 / sr and len(got.read()) == ax.last - ax.first
    for t in (0.0, 0.5, 2.7):
        assert abs(ax.wav(ax.song(t)) - t) < 1e-9 and abs(ax.song(t) - (offset + ax.first) / sr - t) < 1e-9
    import soundfile as sf

    p = got.write(tmp_path)
    y, rate = sf.read(p, dtype="float32")
    assert rate == sr
    np.testing.assert_array_equal(y, s.read(0)[ax.first: ax.last])


def test_t65_partial_audio_is_announced(region, tmp_path):
    s = make(tmp_path / "h", waves()[:, : 4 * SR], offset=int(12 * SR))
    got = VI.resolve(region, region.voices[0].voice_id, s, mapping(region))
    assert (got.start, got.end) == (12.0, 16.0) and "그 안만" in got.notes[0]
    assert VI.resolve(region, region.voices[0].voice_id, s, mapping(region), start=17, end=19).problem
    assert VI.resolve(region, region.voices[0].voice_id, s, mapping(region), start=13, end=13.05).problem


def test_t65_recognised_words_land_on_song_time_once(region, sep, tmp_path):
    inp = VI.resolve(region, region.voices[0].voice_id, sep, mapping(region), start=12.0, end=18.0)
    run = FakeRunner(segments=[seg("가", 1.0, 1.4), seg("나 다", 4.5, 5.2, [("나", 4.5, 4.8), (" 다", 4.8, 5.2)]), seg("라", 0.1, 0.3)])  # 앞 0.5초는 여유 구간이다
    d = VLY.recognize(inp, region.voices[0], region, options(tmp_path, then_align=False), engine=LE.LyricsEngine(run))
    zero = 11.5
    assert d.axis["zero_s"] == pytest.approx(zero)
    got = [(s.text, d.lyrics.alignment.timing(s.id).start) for s in d.lyrics.text.syllables]
    assert got == [("가", pytest.approx(zero + 1.0)), ("나", pytest.approx(zero + 4.5)), ("다", pytest.approx(zero + 4.8))]  # '라'는 고른 범위 밖이다
    assert [s["start"] for s in d.raw["segments"]] == [1.0, 4.5, 0.1]


# --- T63·T65: 인식은 초안만 만든다 --------------------------------------------------------------


def test_t63_recognition_makes_a_draft_and_leaves_the_voice(region, sep, tmp_path):
    v = region.voices[0]
    inp = VI.resolve(region, v.voice_id, sep, mapping(region))
    run = FakeRunner(segments=[seg("사랑해 너를", 1.0, 3.0, [("사랑해", 1.0, 2.0), (" 너를", 2.0, 3.0)])])
    before = VLY.fingerprint(v, region)
    d = VLY.recognize(inp, v, region, options(tmp_path, then_align=False), engine=LE.LyricsEngine(run))
    assert VLY.fingerprint(region.voices[0], region) == before == d.base and region.voices[0].lyrics.is_empty
    assert d.kind == DR.ASR and d.voice_id == v.voice_id and d.input["slot"] == 0 and d.input["sha256"] == inp.sha256
    assert not d.lyrics.alignment.timings and len(d.failed) == 5  # 여러 음절 단어의 안쪽 시각은 나눠 만들지 않는다
    assert [(i["start"], i["end"]) for i in d.items] == [(11.0, 12.0), (12.0, 13.0)]
    VS.put(tmp_path / "h2", d)
    assert DR.to_dict(VS.load(VS.path_of(tmp_path / "h2", d.draft_id))) == DR.to_dict(d)


def test_t65_duplicates_at_the_window_edge_but_not_repeated_lyrics():
    row = lambda *ws: {"text": " ".join(w[0] for w in ws), "start": ws[0][1], "end": ws[-1][2], "review": [], "id": "s", "words": [{"text": t, "start": a, "end": b, "probability": 1} for t, a, b in ws]}
    twice, dropped = VLY.clean_words([row(("사랑", 29.0, 29.6), ("해", 29.6, 30.1)), row(("해", 29.7, 30.2), ("요", 30.2, 30.5))])
    assert [w["text"] for s in twice for w in s["words"]] == ["사랑", "해", "요"] and dropped == ["해"]
    again, dropped = VLY.clean_words([row(("가자", 1, 1.5)), row(("가자", 1.5, 2)), row(("가자", 2.0, 2.5))])
    assert len(again) == 3 and not dropped


def test_t65_word_match_never_guesses():
    ln = ops.make_line("사랑해 너를")
    ok = VLY.match_words(ln, [{"text": "사랑", "start": 1, "end": 2, "probability": 0.5}, {"text": "해", "start": 2, "end": 3, "probability": 0.9}, {"text": " 너를", "start": 3, "end": 4, "probability": 0.8}])
    assert [(i["start"], i["end"], i["probability"]) for i in ok] == [(1, 3, 0.5), (3, 4, 0.8)]
    bad = VLY.match_words(ln, [{"text": "사람", "start": 1, "end": 2, "probability": 0.5}])
    assert [i["start"] for i in bad] == [None, None]


def readings(st):
    return [s.reading for s in st.text.syllables]


def test_recognise_then_align_stays_inside_each_line(region, sep, tmp_path):
    """되풀이한 가사: 줄마다 자기 때 안에서만 찾는다."""
    v = region.voices[0]
    inp = VI.resolve(region, v.voice_id, sep, mapping(region))
    text = ops.make_text("가나\n가나")
    run = FakeRunner([s.reading for s in text.syllables], [1.0, 1.5, 6.0, 6.5], 10.0, segments=[seg("가나", 1.0, 2.0), seg("가나", 6.0, 7.0)])
    d = VLY.recognize(inp, v, region, options(tmp_path), engine=LE.LyricsEngine(run))
    assert [d.lyrics.alignment.timing(s.id).start for s in d.lyrics.text.syllables] == pytest.approx([11.0, 11.5, 16.0, 16.5], abs=0.03)
    assert run.calls == ["asr", "emissions", "ctc_align"] and not d.failed
    gone = FakeRunner([s.reading for s in text.syllables][:2], [1.0, 1.5], 10.0, segments=[seg("가나", 1.0, 2.0)], fail=("emissions", AsrError("model_missing", "없음")))
    d = VLY.recognize(inp, v, region, options(tmp_path / "2"), engine=LE.LyricsEngine(gone))
    assert not d.lyrics.text.is_empty and len(d.failed) == 2 and any("단어 시각만" in w for w in d.warnings)  # 인식 결과는 남는다


# --- T64: 시간 맞추기 --------------------------------------------------------------------------


@pytest.fixture
def words(region):
    v = region.voices[0]
    st = GD.set_text(LyricsState(), "가나 다라")
    return region.with_voice(replace(v, lyrics=st))


def test_t64_alignment_never_runs_whisper_and_keeps_text(words, sep, tmp_path):
    v = words.voices[0]
    st = ops.set_times(v.lyrics, {v.lyrics.text.syllables[1].id: (12.0, 12.4)})
    v = replace(v, lyrics=st)
    r = words.with_voice(v)
    inp = VI.resolve(r, v.voice_id, sep, mapping(r))
    run = FakeRunner(readings(st), [1.0, 2.0, 4.0, 5.0], 10.0)
    d = VLY.align(inp, v, r, options(tmp_path), engine=LE.LyricsEngine(run))
    assert "asr" not in run.calls and d.lyrics.text == st.text
    ids = [s.id for s in st.text.syllables]
    assert {i["id"] for i in d.items} == {ids[0], ids[2], ids[3]}  # 직접 정한 시각은 고정점이고 결과에 없다
    assert [round(i["new"][0], 1) for i in d.items] == [11.0, 14.0, 15.0]
    assert d.lyrics.alignment.timing(ids[1]) == st.alignment.timing(ids[1])
    assert d.raw["times"][ids[0]][0] == pytest.approx(1.0, abs=0.03)
    plan = LP.make(d, r)
    assert plan.defaults == {i["id"] for i in d.items}
    new = LP.apply(plan, r, plan.defaults)
    got = new.voices[0].lyrics
    assert got.text == st.text and got.alignment.timing(ids[1]) == st.alignment.timing(ids[1]) and new.voices[1] is r.voices[1]
    assert {k.note_id for i in ids for k in got.alignment.links.get(i, ())} <= {n.id for n in v.notes}


def test_t64_failed_syllables_stay_empty(region, sep, tmp_path):
    v = region.voices[0]
    st = GD.set_text(LyricsState(), "가나 3 다")
    r = region.with_voice(replace(v, lyrics=st))
    inp = VI.resolve(r, v.voice_id, sep, mapping(r))
    d = VLY.align(inp, r.voices[0], r, options(tmp_path), engine=LE.LyricsEngine(FakeRunner(readings(st), [1.0, 2.0, 4.0, 5.0], 10.0)))
    three = next(s for s in st.text.syllables if s.text == "3")
    assert not three.reading and three.id in d.failed and all(i["id"] != three.id for i in d.items) and any("읽는 법" in w for w in d.warnings)
    with pytest.raises(EditError, match="가사가 없습니다"):
        VLY.align(inp, region.voices[0], region, options(tmp_path))


def test_anchor_times_are_moved_into_the_clip(words, sep, tmp_path):
    """고정점을 곡 시각 그대로 넘기면 자른 소리 밖을 가리킨다."""
    seen = {}
    v = words.voices[0]
    st = ops.set_times(v.lyrics, {v.lyrics.text.syllables[0].id: (11.0, 11.5)})
    r = words.with_voice(replace(v, lyrics=st))
    inp = VI.resolve(r, v.voice_id, sep, mapping(r))
    run = FakeRunner(readings(st), [1.0, 2.0, 4.0, 5.0], 10.0)

    def spy(cmd, args, *a, **k):
        if cmd == "ctc_align":
            seen["anchors"] = args["anchors"]
        return run(cmd, args, *a, **k)

    VLY.align(inp, r.voices[0], r, options(tmp_path), engine=LE.LyricsEngine(spy))
    assert seen["anchors"][0][1:] == pytest.approx([1.0, 1.5])


# --- T67·T75: 합치기 계획 ---------------------------------------------------------------------


def draft(region, rows, vid=None, reasons=(), source=DR.SLOT):
    """[(글, 시작, 끝)] → 음절마다 시각이 있는 인식 초안."""
    lines, times, items = [], {}, []
    for text, a, b in rows:
        ln = ops.make_line(text, "asr")
        lines.append(ln)
        step = (b - a) / len(ln.syllables)
        for i, s in enumerate(ln.syllables):
            times[s.id] = SyllableTiming(a + i * step, a + (i + 1) * step, 0.9, "model", "inferred")
        items += [{"word_id": w.id, "text": w.text, "ids": [s.id for s in w.syllables], "start": None, "end": None, "probability": 0.9, "line_start": a, "line_end": b} for w in ln.words]
    from amp.lyrics.model import Alignment, LyricsText

    vid = region.voices[0].voice_id if vid is None else vid
    return DR.new(DR.ASR, region_id=region.region_id, voice_id=vid, voice_name="v", start=region.start, end=region.end, input={"source": source, "wave": "S0"}, axis={},
                  lyrics=LyricsState(LyricsText("ko", tuple(lines)), Alignment(times)), items=tuple(items), reasons=tuple(reasons))


def kinds(plan):
    return [(r.kind, r.text) for r in plan.rows]


def test_t67_plan_protects_user_work_and_deleted_lyrics(region):
    v = region.voices[0]
    st = GD.set_text(LyricsState(), "가나\n다라\n마바")
    ids = [s.id for s in st.text.syllables]
    st = ops.set_times(st, {i: (11.0 + k, 11.8 + k) for k, i in enumerate(ids)})  # 11~17초
    st = GD.set_text(st, "가나\n마바")  # '다라'(13~14.8초)를 지운다
    st = GD.lock(st, ids[4:])
    r = region.with_voice(replace(v, lyrics=st))
    d = draft(r, [("가나", 11.0, 12.8), ("다라", 13.0, 14.8), ("바마", 15.0, 16.8), ("새줄", 18.0, 19.0)])
    plan = LP.make(d, r)
    assert kinds(plan) == [(LP.SAME, "가나"), (LP.REMOVED, "다라"), (LP.BLOCKED, "바마"), (LP.ADD, "새줄")]
    assert plan.defaults == {plan.rows[3].key}
    new = LP.apply(plan, r, plan.defaults)
    got = new.voices[0].lyrics
    assert [ln.text for ln in got.text.lines] == ["가나", "마바", "새줄"] and got.guard.locks == st.guard.locks and got.guard.applied == (d.draft_id,)
    assert not GD.broken(st, got) and new.voices[1] is r.voices[1]
    again = LP.make(d, new)
    assert not again.defaults and again.rows[3].kind == LP.SAME  # 두 번 넣어도 겹치지 않는다
    with pytest.raises(EditError, match="바꿀 수 없는"):
        LP.apply(plan, r, [plan.rows[2].key])


def test_t67_manual_text_is_a_conflict_and_auto_text_is_a_replacement(region):
    v = region.voices[0]
    d1 = draft(region, [("가나", 11.0, 13.0), ("다라", 14.0, 15.0)])
    r = LP.apply(LP.make(d1, region), region, LP.make(d1, region).defaults)
    st = r.voices[0].lyrics
    first = st.text.lines[0].syllables[0].id
    st = ops.set_times(st, {first: (11.0, 11.9)})
    r = r.with_voice(replace(r.voices[0], lyrics=st))
    d2 = draft(r, [("거너", 11.0, 13.0), ("더러", 14.0, 15.0)])
    plan = LP.make(d2, r)
    assert [x.kind for x in plan.rows] == [LP.CONFLICT, LP.REPLACE] and not plan.defaults and "직접 정한 시각" in plan.rows[0].why[0]
    n = LP.preview(plan, r, [plan.rows[1].key])
    assert n["줄"] == (2, 2) and n["음절"] == (4, 4)
    got = LP.apply(plan, r, [plan.rows[1].key]).voices[0].lyrics
    assert [ln.text for ln in got.text.lines] == ["가나", "더러"] and got.alignment.timing(first).user_edited
    assert v.lyrics.is_empty


def test_t75_stale_plan_is_refused_and_nothing_changes(region):
    d = draft(region, [("가나", 11.0, 13.0)])
    plan = LP.make(d, region)
    v = region.voices[0]
    later = region.with_voice(replace(v, notes=v.notes[1:]))
    with pytest.raises(EditError, match="미리보기를 만든 뒤"):
        LP.apply(plan, later, plan.defaults)
    span = replace(region, protect=region.protect.put(PT.new_span(11.0, 12.0, PT.BREATH)))
    with pytest.raises(EditError, match="미리보기를 만든 뒤"):
        LP.apply(plan, span, plan.defaults)
    other = region.with_voice(replace(region.voices[1], notes=region.voices[1].notes[1:]))
    assert LP.apply(plan, other, plan.defaults).voices[1] is other.voices[1]  # 다른 성부의 편집은 상관없다


def test_t67_protected_spans_locked_voice_and_reasons(region):
    r = replace(region, protect=region.protect.put(PT.new_span(12.0, 12.6, PT.REST)))
    d = draft(r, [("가나", 11.0, 13.0), ("다라", 14.0, 15.0), ("마바", 16.0, 17.0)],
              reasons=[{"kind": VE.LEAK, "level": VE.HOLD, "start": 14.0, "end": 15.0, "text": "다라", "why": "샌 소리"}, {"kind": VE.VOWEL, "level": VE.CHECK, "start": 16.0, "end": 17.0, "text": "마바", "why": "모음"}])
    plan = LP.make(d, r)
    assert [x.default for x in plan.rows] == [False, False, True] and "보호 구간" in plan.rows[0].why[0] and plan.rows[1].why == ("샌 소리",)
    locked = r.with_voice(replace(r.voices[0], locked=True))
    assert all(x.kind == LP.BLOCKED for x in LP.make(d, locked).rows)


def test_drafts_do_not_cross_voices_except_the_common_one(region):
    a, b = (v.voice_id for v in region.voices)
    d = draft(region, [("가나", 11.0, 13.0)], vid=a)
    with pytest.raises(EditError, match="다른 성부의 초안"):
        LP.make(d, region, b)
    c = draft(region, [("가나", 11.0, 13.0)], vid="", source=DR.MIX)
    assert LP.make(c, region, b).voice_id == b and c.common
    gone = replace(region, voices=region.voices[1:])
    with pytest.raises(EditError, match="성부"):
        LP.make(d, gone)


def test_applying_links_only_free_notes(region):
    v = region.voices[0]
    st = GD.set_text(LyricsState(), "하")
    st = linking.set_links(st, st.text.syllables[0].id, [v.notes[0].id])
    st = ops.set_times(st, {st.text.syllables[0].id: (11.0, 11.3)})
    r = region.with_voice(replace(v, lyrics=st))
    d = draft(r, [("가나", 11.4, 13.0)])
    plan = LP.make(d, r)
    got = LP.apply(plan, r, [plan.rows[0].key]).voices[0].lyrics
    owners = [k.note_id for ks in got.alignment.links.values() for k in ks]
    assert owners.count(v.notes[0].id) == 1 and v.notes[1].id in owners


# --- T68·T69: 경계와 재발음 ---------------------------------------------------------------------------


def evidence_of(y0, voiced, others=None, other_voiced=(), sr=SR):
    """파형과 유성 구간으로 근거를 만든다."""
    n = len(y0) * 100 // sr
    db = VE.frame_features(VE._to16(y0, sr))
    o = np.zeros((0, len(db["rms_db"]))) if others is None else np.stack([VE.frame_features(VE._to16(others, sr))["rms_db"]])
    f0 = np.full(len(db["rms_db"]), np.nan)
    of = np.full(o.shape, np.nan)
    for a, b, hz in voiced:
        f0[int(a * 100): int(b * 100)] = hz
    for a, b, hz in other_voiced:
        of[0, int(a * 100): int(b * 100)] = hz
    top = max(np.percentile(db["rms_db"], 95), o.max() if o.size else -200)
    assert n
    return VE.Evidence(0.0, db["rms_db"], db["rms_db"], o, (1,) if o.size else (), f0, of, db["centroid_hz"], db["flatness"], db["hf_ratio"], max(-70.0, top - VE.FLOOR_DB))


def test_t68_consonants_count_as_part_of_the_syllable():
    """앞 자음 100ms + 모음 400ms + 마찰음 120ms. F0가 끊긴 자리는 음절의 끝이 아니다."""
    y = lay(2 * SR, (0.5, noise(0.1)), (0.6, tone(220, 0.4)), (1.0, noise(0.12, seed=1)))
    b = VE.bounds(evidence_of(y, [(0.6, 1.0, 220)]), [("s", 0.55, 1.0)])[0]
    assert b.start == pytest.approx(0.5, abs=0.03) and b.end == pytest.approx(1.12, abs=0.03)
    assert (b.voiced_start, b.voiced_end) == (pytest.approx(0.6, abs=0.02), pytest.approx(1.0, abs=0.02)) and len(b.why) == 2


def test_t95_a_long_final_consonant_stays_and_a_fading_tail_does_not():
    """끝의 갈래 (v0.7.7): 0.2초 마찰음은 음절에 넣고, F0가 이어져도 25dB 넘게 잦아든 꼬리(잔향)와 약한 숨은 넣지 않는다. 음표의 끝에서 자르지 않는다."""
    y = lay(3 * SR, (0.5, tone(220, 0.5)), (1.0, noise(0.2, seed=1)))
    b = VE.bounds(evidence_of(y, [(0.5, 1.0, 220)]), [("s", 0.5, 0.9)])[0]
    assert b.end == pytest.approx(1.2, abs=0.03) and "받침이나 마찰음" in b.why[-1]
    t = np.arange(SR) / SR
    y = lay(3 * SR, (0.5, tone(220, 0.5)), (1.0, tone(220, 1.0) * 10 ** (-200 * t / 20)))  # 1초에 200dB씩, 0.125초에 25dB 작아진다
    ev = evidence_of(y, [(0.5, 2.0, 220)])
    b = VE.bounds(ev, [("s", 0.5, 1.0)])[0]
    assert b.end == pytest.approx(1.13, abs=0.03) and any("잦아든" in w for w in b.why)
    b = VE.bounds(ev, [("s", 0.5, 1.6)])[0]  # 정렬한 끝이 이미 꼬리 안에 있으면 앞으로 당긴다
    assert b.end == pytest.approx(1.13, abs=0.03)
    y = lay(3 * SR, (0.5, tone(220, 0.5)), (1.0, tone(220, 0.1) * 0.02), (1.1, tone(220, 0.3)))
    b = VE.bounds(evidence_of(y, [(0.5, 1.4, 220)]), [("s", 0.5, 1.4)])[0]
    assert b.end == pytest.approx(1.4, abs=0.03)  # 작아졌다가 다시 커지면 꼬리가 아니다


def test_t68_never_crosses_a_neighbour_or_a_confirmed_breath():
    y = lay(3 * SR, (0.5, tone(220, 0.5)), (1.0, noise(0.2)), (1.2, tone(247, 0.5)))
    ev = evidence_of(y, [(0.5, 1.0, 220), (1.2, 1.7, 247)])
    a, b = VE.bounds(ev, [("a", 0.5, 1.0), ("b", 1.1, 1.7)])
    assert a.end <= 1.1 + 1e-6 and b.start >= 1.0 - 1e-6
    a, _b = VE.bounds(ev, [("a", 0.5, 1.0), ("b", 1.2, 1.7)], breaths=[(1.02, 1.2)])
    assert a.end <= 1.02 + 1e-6


def test_t69_restart_is_a_candidate_and_the_note_is_split_only_when_chosen(region, tmp_path):
    v = region.voices[0]
    w = waves()
    w[0] = lay(w.shape[1], (1.0, tone(523, 0.45)), (1.52, tone(523, 0.48)), sr=SR)
    s = make(tmp_path / "h", w, offset=int(START * SR), rows=[(0, [(11.0, 11.45, 523.0), (11.52, 12.0, 523.0)]), ROWS[1]])
    st = GD.set_text(LyricsState(), "아")
    sid = st.text.syllables[0].id
    st = linking.set_links(ops.set_times(st, {sid: (11.0, 12.0)}), sid, [v.notes[0].id])
    r = region.with_voice(replace(v, lyrics=st))
    d = VLY.check_bounds(VI.resolve(r, v.voice_id, s, mapping(r)), r.voices[0], r)
    assert d.kind == DR.BOUNDS and r.voices[0].lyrics is st
    plan = LP.make(d, r)
    cut = [x for x in plan.rows if x.kind == LP.SPLIT]
    assert len(cut) == 1 and cut[0].start == pytest.approx(11.52, abs=0.03) and not plan.defaults
    new = LP.apply(plan, r, [cut[0].key]).voices[0]
    assert len(new.notes) == len(v.notes) + 1 and len(new.lyrics.alignment.links[sid]) == 2 and new.lyrics.alignment.timing(sid) == st.alignment.timing(sid)
    held = r.with_voice(replace(r.voices[0], lyrics=GD.lock(st, [sid])))
    assert all(not x.selectable for x in LP.make(d, held).rows)


def test_t95_start_and_end_are_taken_separately(region):
    """경계 검토의 제안에서 끝만, 또는 시작만 넣는다. 넣지 않은 쪽의 시각과 출처는 그대로다 (v0.7.7)."""
    v = region.voices[0]
    st = GD.set_text(LyricsState(), "가나")
    a, b = [s.id for s in st.text.syllables]
    st = replace(st, alignment=st.alignment.with_timings({a: SyllableTiming(11.0, 11.3, 0.9, "model", "model"), b: SyllableTiming(11.5, 12.0, 0.9, "model", "model")}))
    r = region.with_voice(replace(v, lyrics=st))
    item = lambda i, t, old, new: {"id": i, "text": t, "old": old, "new": new, "why": [], "conflict": [], "splits": [], "notes": None}  # noqa: E731
    d = DR.new(DR.BOUNDS, region_id=r.region_id, voice_id=v.voice_id, voice_name=v.name, start=10.0, end=14.0, input={}, axis={}, base=LP.fingerprint(r.voices[0], r), items=(item(a, "가", [11.0, 11.3], [10.9, 11.4]), item(b, "나", [11.5, 12.0], [11.5, 12.2])))
    for part, want in ((LP.BOTH, (10.9, 11.4)), (LP.START, (10.9, 11.3)), (LP.END, (11.0, 11.4))):
        plan = LP.make(d, r, part=part)
        assert [x.new for x in plan.rows if x.key == a] == [want] and any(x.key == b for x in plan.rows) == (part != LP.START) and not plan.defaults
        t = LP.apply(plan, r, [a]).voices[0].lyrics.alignment.timing(a)
        assert (t.start, t.end) == want and (t.start_source == "boundary", t.end_source == "boundary") == (part != LP.END, part != LP.START)


def test_t69_steady_vibrato_is_not_a_restart():
    t = np.arange(2 * SR) / SR
    y = 0.2 * np.sin(2 * np.pi * 220 * t + 3 * np.sin(2 * np.pi * 5.5 * t)) * (1 + 0.15 * np.sin(2 * np.pi * 5.5 * t))
    assert VE.restarts(evidence_of(y, [(0, 2, 220)]), 0.1, 1.9) == []


def test_t69_first_consonant_is_not_a_restart_but_a_soft_one_inside_is():
    """앞 음절이 커도 첫 자음의 골은 후보가 아니다. 유성이 이어진 골은 작아지기 시작한 자리가 새 음절의 시작이다."""
    n, body = 3 * SR, tone(220, 0.6, level=0.3)
    first = lay(n, (0.2, tone(220, 0.8, level=0.5)), (1.0, 0.1 * tone(220, 0.1)), (1.1, body))
    assert VE.restarts(evidence_of(first, [(0.2, 1.7, 220)]), 1.0, 1.7) == []
    soft = lay(n, (0.2, tone(220, 0.8, level=0.3)), (1.0, 0.25 * tone(220, 0.1, level=0.3)), (1.1, body))
    (at, why), = VE.restarts(evidence_of(soft, [(0.2, 1.7, 220)]), 0.2, 1.7)
    assert at == pytest.approx(1.0, abs=0.04) and "끊깁니다" not in why


def test_t96_a_dip_at_the_end_of_the_note_or_beside_a_breath_is_not_a_restart():
    """v0.7.7: 음표 끝 바로 앞의 골은 다음 음절의 자음이고, 한쪽이 훨씬 작은 골은 숨이나 잔향이다. 가운데의 같은 골은 그대로 짚는다."""
    n = 3 * SR
    y = lay(n, (0.2, tone(220, 0.8, level=0.3)), (1.1, tone(220, 0.8, level=0.3)))
    ev = evidence_of(y, [(0.2, 1.9, 220)])
    assert len(VE.restarts(ev, 0.2, 1.9)) == 1 and VE.restarts(ev, 0.2, 1.14) == []
    tail = lay(n, (0.2, tone(220, 0.8, level=0.3)), (1.1, tone(220, 0.8, level=0.03)))
    assert VE.restarts(evidence_of(tail, [(0.2, 1.0, 220)]), 0.2, 1.9) == []


def test_order_is_kept_when_only_some_times_are_chosen(words):
    v = words.voices[0]
    ids = [s.id for s in v.lyrics.text.syllables]
    st = ops.set_times(v.lyrics, {ids[0]: (11.0, 11.5)})
    st = replace(st, alignment=st.alignment.with_timings({ids[1]: SyllableTiming(12.0, 12.5, 0.9, "model", "inferred")}))
    r = words.with_voice(replace(v, lyrics=st))
    items = ({"id": ids[0 + 1], "text": st.text.syllable(ids[1]).text, "old": [12.0, 12.5], "new": [10.2, 10.6], "raw": [0.2, 0.6, 0.6], "score": 0.9},)
    d = DR.new(DR.ALIGN, region_id=r.region_id, voice_id=v.voice_id, voice_name="v", start=10.0, end=20.0, input={"source": DR.SLOT}, axis={},
               lyrics=replace(st, alignment=st.alignment.with_timings({ids[1]: SyllableTiming(10.2, 10.6, 0.9, "model", "inferred")})), items=items)
    plan = LP.make(d, r)
    with pytest.raises(EditError, match="순서가 뒤집"):
        LP.apply(plan, r, [ids[1]])


# --- T74: 없는 가사와 샌 소리 ------------------------------------------------------------------


def test_reasons_are_separate():
    n = 4 * SR
    loud = tone(330, 1.0, level=0.5)
    pick = lambda ev, a=1.0, b=2.0, t="사랑해": {r["kind"]: r["level"] for r in VE.judge(ev, a, b, t)}  # noqa: E731
    base = [(3.0, tone(220, 0.8, level=0.4))]
    assert pick(evidence_of(lay(n, *base), [(3, 3.8, 220)])) == {VE.SILENCE: VE.HOLD}
    assert pick(evidence_of(lay(n, (1.0, noise(1.0)), *base), [(3, 3.8, 220)])) == {VE.BREATH: VE.HOLD}
    assert pick(evidence_of(lay(n, (1.0, tone(220, 1.0, bright=0.05)), *base), [(1, 2, 220), (3, 3.8, 220)])) == {VE.HUM: VE.HOLD}
    ev = evidence_of(lay(n, (1.0, tone(220, 1.0)), *base), [(1, 2, 220), (3, 3.8, 220)])
    assert pick(ev) == {} and pick(ev, t="아 아") == {VE.VOWEL: VE.CHECK}
    faint = lay(n, (1.0, 0.03 * loud), *base)
    assert pick(evidence_of(faint, [(3, 3.8, 220)], lay(n, (1.0, loud)), [(1, 2, 330)])) == {VE.LEAK: VE.HOLD}
    assert pick(evidence_of(faint, [(1, 2, 330), (3, 3.8, 220)], lay(n, (1.0, loud)), [(1, 2, 330)])) == {VE.LEAK: VE.HOLD}  # 같은 음이 희미하게 따라온다
    both = evidence_of(lay(n, (1.0, tone(220, 1.0, level=0.3)), *base), [(1, 2, 220), (3, 3.8, 220)], lay(n, (1.0, loud)), [(1, 2, 330)])
    assert VE.LEAK not in pick(both)  # 함께 부르는 화음이다


def test_reverb_tail_and_missed_sound():
    tail = tone(220, 1.0, level=0.3) * 10 ** (-45 * np.arange(SR) / SR / 20)
    ev = evidence_of(lay(4 * SR, (0.2, tone(220, 0.8, level=0.4)), (1.0, tail)), [(0.2, 1.0, 220)])
    assert [r["kind"] for r in VE.judge(ev, 1.05, 1.9, "가")] == [VE.REVERB]
    held = evidence_of(lay(4 * SR, (0.2, tone(220, 0.8, level=0.4)), (1.0, tone(220, 1.0, level=0.3))), [(0.2, 1.0, 220)])
    assert VE.judge(held, 1.05, 1.9, "가") == []  # 작아지지 않으면 잔향이라고 하지 않는다
    got = VE.unsung(evidence_of(lay(4 * SR, (0.5, tone(220, 1.0)), (2.0, tone(220, 1.0))), [(0.5, 1.5, 220), (2, 3, 220)]), [(0.5, 1.5)], 0, 4)
    assert [(g["kind"], round(g["start"], 1)) for g in got] == [("missed", 2.0)] and got[0]["text"] == ""


def test_phrases_of_whisper_are_only_flagged(region, sep, tmp_path):
    inp = VI.resolve(region, region.voices[0].voice_id, sep, mapping(region))
    run = FakeRunner(segments=[seg("시청해주셔서 감사합니다", 1.0, 3.0), seg("진짜 가사", 4.0, 5.0)])
    d = VLY.recognize(inp, region.voices[0], region, options(tmp_path, then_align=False), engine=LE.LyricsEngine(run))
    assert len(d.lyrics.text.lines) == 2  # 지우지 않고 표시한다
    plan = LP.make(d, region)
    assert [r.default for r in plan.rows] == [False, True] and plan.rows[0].why


def test_doubtful_lines_stay_in_the_draft_but_are_not_picked(region, sep, tmp_path):
    """단어 확률·정렬 점수·로그확률이 낮은 줄은 지우지 않고, 까닭을 적고, 처음에 고르지 않는다."""
    v = region.voices[0]
    inp = VI.resolve(region, v.voice_id, sep, mapping(region))
    low = seg("가나", 4.0, 5.0)
    low["words"][0]["probability"] = VLY.WORD_MIN - 0.01
    lines = [seg("가나", 1.0, 2.0), low, seg("가나", 6.0, 7.0, avg_logprob=-1.5)]
    d = VLY.recognize(inp, v, region, options(tmp_path, then_align=False), engine=LE.LyricsEngine(FakeRunner(segments=lines)))
    assert len(d.lyrics.text.lines) == 3 and [r.default for r in LP.make(d, region).rows] == [True, False, False]
    assert sorted(r["why"][:5] for r in d.reasons if r["level"] == VE.HOLD) == ["단어 확률", "인식 확신"]
    assert all(r.selectable for r in LP.make(d, region).rows)  # 들어 보고 고를 수는 있다


def test_doubtful_uses_the_aligner_score_and_whole_segments(region):
    text = ops.make_text("가나\n다라")
    a, b = ([s.id for s in ln.syllables] for ln in text.lines)
    t = {i: SyllableTiming(k + 0.0, k + 0.5, VLY.FIT_MIN + (0.01 if i in a else -0.01), "model", "inferred") for k, i in enumerate(a + b)}
    st = replace(LyricsState(), text=text)
    st = replace(st, alignment=st.alignment.with_timings(t))
    items = [{"word_id": w.id, "line_start": 0.0, "line_end": 1.0, "probability": 0.1} for ln in text.lines for w in ln.words]
    got = VLY._doubtful(st, items)
    assert [r["text"] for r in got] == ["다라"] and got[0]["level"] == VE.HOLD  # 인식 조각이 없으면 단어 확률은 보지 않는다
    hand = replace(st, alignment=st.alignment.with_timings({i: replace(x, start_source="user") for i, x in t.items()}))
    assert VLY._doubtful(hand, items) == []


def test_encoder_is_reused_only_for_the_same_window():
    torch = pytest.importorskip("torch")

    class Model:
        def __init__(self):
            self.encoder, self.seen = torch.nn.Linear(3, 2), 0
            real = self.encoder.forward

            def forward(x):
                self.seen += 1
                return real(x)
            self.encoder.forward = forward

    m, stats = Model(), {}
    x, y = torch.ones(1, 3), torch.zeros(1, 3)
    want = [m.encoder(z).clone() for z in (x, x, y, x)]
    m.seen = 0
    asr._encode_once(m, stats)
    assert all(torch.equal(m.encoder(z), w) for z, w in zip((x, x.clone(), y, x), want)) and m.seen == stats["encoder_calls"] == 3
    z = x.clone()
    m.encoder(z)
    z[0, 0] = 5  # 넣은 배열을 나중에 고쳐도 옛 출력을 돌려주지 않는다
    assert not torch.equal(m.encoder(z), want[0])
    whisper = pytest.importorskip("whisper.model")
    m.encoder(x)
    seen = m.seen
    with whisper.disable_sdpa():  # 단어 시각을 잴 때. 계산 방식이 다르면 끝자리가 달라 다시 쓰지 않는다
        m.encoder(x)
        m.encoder(x)
    m.encoder(x)
    assert m.seen == seen + 1
    asr._encode_once(object(), stats)  # 인코더가 없는 모델은 건드리지 않는다


# --- 모델이 없을 때 --------------------------------------------------------------------------------


def test_no_download_without_consent(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import urllib.request

    from amp.engine import worker

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: pytest.fail("내려받으려 했다"))
    monkeypatch.setattr(mms, "download", lambda *a, **k: pytest.fail("내려받으려 했다"))
    with pytest.raises(AsrError) as e:
        load_model("turbo", "cpu", str(tmp_path), allow_download=False)
    assert e.value.code == "model_missing"
    (tmp_path / "large-v3-turbo.pt").write_bytes(b"x" * 1000)
    with pytest.raises(AsrError) as e:
        load_model("turbo", "cpu", str(tmp_path), allow_download=False)
    assert e.value.code == "model_damaged" and (tmp_path / "large-v3-turbo.pt").stat().st_size == 1000
    import soundfile as sf

    sf.write(tmp_path / "v.wav", np.zeros(16000), 16000)
    args = {"input": str(tmp_path / "v.wav"), "out_dir": str(tmp_path), "model_dir": str(tmp_path / "m"), "device": "cpu", "allow_download": False}
    with pytest.raises(AsrError) as e:
        worker.cmd_emissions(args)
    assert e.value.code == "model_missing" and not os.path.exists(mms.model_path(str(tmp_path / "m")))
    Path(mms.model_path(str(tmp_path / "m"))).parent.mkdir(parents=True, exist_ok=True)
    Path(mms.model_path(str(tmp_path / "m"))).write_bytes(b"x")
    with pytest.raises(AsrError) as e:
        worker.cmd_emissions(args)
    assert e.value.code == "model_damaged"


def test_voice_jobs_say_no_download_and_the_main_vocal_is_unchanged(region, sep, tmp_path):
    seen = []

    def run(cmd, args, *a, **k):
        seen.append((cmd, args.get("allow_download")))
        return FakeRunner(segments=[seg("가", 1.0, 2.0)])(cmd, args)

    inp = VI.resolve(region, region.voices[0].voice_id, sep, mapping(region))
    VLY.recognize(inp, region.voices[0], region, options(tmp_path, then_align=False), engine=LE.LyricsEngine(run))
    VLY.recognize(inp, region.voices[0], region, options(tmp_path / "b", then_align=False, allow_download=True), engine=LE.LyricsEngine(run))
    assert seen == [("asr", False), ("asr", None)]


# --- 캐시·취소·지문 ----------------------------------------------------------------------------------


def test_cache_is_split_by_sound_and_reused(region, sep, tmp_path):
    run = FakeRunner(segments=[seg("가", 1.0, 2.0)])
    eng, opt = LE.LyricsEngine(run), options(tmp_path, then_align=False)
    a, b = (VI.resolve(region, v.voice_id, sep, mapping(region)) for v in region.voices)
    for inp in (a, b, a):
        d = VLY.recognize(inp, region.voices[0], region, opt, engine=eng)
    assert run.calls == ["asr", "asr"] and d.info["cached"]
    part = VI.resolve(region, a.voice_id, sep, mapping(region), start=12, end=15)
    assert part.identity != a.identity and part.identity[:32] != a.identity[:32]


def test_cancel_leaves_no_draft(region, sep, tmp_path):
    token = CancelToken()
    run = FakeRunner(segments=[seg("가", 1.0, 2.0)])

    def stop(cmd, args, *a, **k):
        out = run(cmd, args)
        token.cancel()
        return out

    inp = VI.resolve(region, region.voices[0].voice_id, sep, mapping(region))
    with pytest.raises(AnalysisCancelled):
        VLY.recognize(inp, region.voices[0], region, options(tmp_path), token=token, engine=LE.LyricsEngine(stop))


def test_windows_are_cut_on_frames():
    n, dt = 200, 0.02
    lp = np.full((n, len(mms.LABEL_INDEX) + 5), -9.0, np.float32)
    lp[:, mms.BLANK] = -0.05
    for t, ch in ((0.5, "a"), (3.0, "a")):
        lp[int(t / dt), :] = -8
        lp[int(t / dt), mms.LABEL_INDEX[ch]] = -0.05
    units = [ctc.Unit("x", (mms.LABEL_INDEX["a"],), 0), ctc.Unit("y", (mms.LABEL_INDEX["a"],), 1)]
    got, _w = ctc.align_windows(lp, units, [[0, 1, 0.0, 2.0], [1, 2, 2.01, 4.0]], dt=dt, star=mms.STAR, blank=mms.BLANK)
    assert [round(r.start, 2) for r in got] == [0.5, 3.0]
    got, w = ctc.align_windows(lp, units, [[0, 1, 1.0, 1.01], [1, 2, 2.01, 4.0]], dt=dt, star=mms.STAR, blank=mms.BLANK)
    assert [r.syllable_id for r in got] == ["y"] and w  # 한 묶음의 실패가 나머지를 막지 않는다


def test_region_saves_with_applied_lyrics(region, tmp_path):
    d = draft(region, [("가나", 11.0, 13.0)])
    plan = LP.make(d, region)
    r = LP.apply(plan, region, plan.defaults)
    HIO.save(tmp_path / "h", ST.HarmonyState((r,), r.region_id, 2))
    got = HIO.load(tmp_path / "h", []).regions[0].voices[0].lyrics
    assert got.text.text == "가나" and got.guard.applied == (d.draft_id,)
    assert json.loads((tmp_path / "h" / r.region_id / "region.json").read_text(encoding="utf-8"))
    assert SS.listing(tmp_path / "h") == []


# --- T78: 여러 성부를 차례로 -----------------------------------------------------------------


class PerVoice(FakeRunner):
    """넘겨받은 파형의 높이로 성부를 알아보고 다르게 답한다."""

    def __init__(self, before=lambda who: None):
        super().__init__()
        self.before, self.heard = before, []

    def __call__(self, command, args, progress=None, token=None, numba=None):
        if command == "asr":
            import soundfile as sf

            y, sr = sf.read(args["input"], dtype="float32")
            who = "위" if np.argmax(np.abs(np.fft.rfft(y))) * sr / len(y) > 400 else "아래"
            self.heard.append(who)
            self.before(who)
            if token is not None:
                token.raise_if_cancelled()  # 진짜 작업 프로세스도 취소하면 결과를 쓰지 않고 멈춘다
            self.segments = [seg(who, 1.0, 1.8)]
        return super().__call__(command, args, progress, token, numba)


def jobs(region, sep, tmp_path, *order):
    m = mapping(region)
    return [VJ.Job(DR.ASR, VI.resolve(region, region.voices[i].voice_id, sep, m), region, options(tmp_path, then_align=False)) for i in order]


def test_t78_voices_run_one_by_one_and_one_failure_does_not_stop_the_rest(region, sep, tmp_path):
    def before(who):
        if who == "위":
            raise AsrError("oom_ram", "메모리가 부족합니다")

    r, out, said = PerVoice(before), [], []
    VJ.run(jobs(region, sep, tmp_path, 0, 1), tmp_path / "harmony", out, lambda f, m: said.append(m), engine=LE.LyricsEngine(r))
    assert r.heard == ["위", "아래"] and [o.state for o in out] == [VJ.FAILED, VJ.DONE] and out[1].draft.lyrics.text.text == "아래"
    assert [d.voice_id for d in VS.listing(tmp_path / "harmony")] == [region.voices[1].voice_id]
    assert any(m.startswith("[2/2]") for m in said) and "실패" in VJ.summary(out) and "초안 1개" in VJ.summary(out)


@pytest.mark.parametrize("error,state", [(AnalysisTimeout("모델이 90초 동안 돌아오지 않아 끝냈습니다"), VJ.TIMEOUT), (RuntimeError("뜻밖의 오류"), VJ.FAILED), (MemoryError(), VJ.FAILED)])
def test_t84_a_voice_that_hangs_or_breaks_does_not_touch_the_others(region, sep, tmp_path, error, state):
    """앞 성부의 모델이 멈추거나 뜻밖의 오류를 내도 뒤 성부는 끝나고, 앞 성부의 반쪽 초안은 남지 않는다. 다시 하면 그 성부만 새로 듣는다 (v0.7.6.1)."""
    def before(who):
        if who == "위":
            raise error

    r, out = PerVoice(before), []
    VJ.run(jobs(region, sep, tmp_path, 0, 1), tmp_path / "harmony", out, engine=LE.LyricsEngine(r))
    assert r.heard == ["위", "아래"] and [o.state for o in out] == [state, VJ.DONE] and out[0].draft is None
    assert [d.voice_id for d in VS.listing(tmp_path / "harmony")] == [region.voices[1].voice_id] and VJ.LABELS[state] in VJ.summary(out)
    again, out = PerVoice(), []
    VJ.run(jobs(region, sep, tmp_path, 0, 1), tmp_path / "harmony", out, engine=LE.LyricsEngine(again))
    assert again.heard == ["위"] and [o.draft.lyrics.text.text for o in out] == ["위", "아래"]


def test_t78_cancel_keeps_finished_drafts_and_writes_no_half_draft(region, sep, tmp_path):
    token = CancelToken()

    def before(who):
        if who == "아래":
            token.cancel()

    out = []
    with pytest.raises(AnalysisCancelled):
        VJ.run(jobs(region, sep, tmp_path, 0, 1), tmp_path / "harmony", out, token=token, engine=LE.LyricsEngine(PerVoice(before)))
    assert [o.state for o in out] == [VJ.DONE, VJ.CANCELLED]
    got = VS.listing(tmp_path / "harmony")
    assert [d.lyrics.text.text for d in got] == ["위"] and "취소해서 만들지 않은 성부" in VJ.summary(out)
    assert [p.name for p in (tmp_path / "harmony" / VS.DRAFTS).iterdir()] == [f"{got[0].draft_id}.json"]
    out = []  # 다시 하면 끝난 성부는 다시 인식하지 않고, 취소한 성부는 처음부터 한다
    r = PerVoice()
    VJ.run(jobs(region, sep, tmp_path, 0, 1), tmp_path / "harmony", out, engine=LE.LyricsEngine(r))
    assert r.heard == ["아래"] and [o.draft.lyrics.text.text for o in out] == ["위", "아래"]


def test_t78_late_results_are_dropped_when_the_voice_or_the_sound_changed(region, sep, tmp_path):
    out = []
    VJ.run(jobs(region, sep, tmp_path, 0), tmp_path / "harmony", out, wanted=lambda j: "그사이 이 성부를 지웠습니다", engine=LE.LyricsEngine(PerVoice()))
    assert [o.state for o in out] == [VJ.DROPPED] and not VS.listing(tmp_path / "harmony")
    inp = jobs(region, sep, tmp_path, 0)[0].inp
    assert VI.changed(inp) == ""
    meta = sep.folder / SS.META
    d = json.loads(meta.read_text(encoding="utf-8"))
    d["slots"][0]["sha256"] = "0" * 64  # 같은 이름의 결과를 다시 만들었다
    meta.write_text(json.dumps(d), encoding="utf-8")
    assert "다른 것으로 바뀌었습니다" in VI.changed(inp)
    d["slots"][0]["sha256"] = inp.sha256
    meta.write_text(json.dumps(d), encoding="utf-8")
    sep.path(0).unlink()
    assert "없어졌거나" in VI.changed(inp)
