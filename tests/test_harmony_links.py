"""성부 연결 검사·교환 계획·저장 (v0.7.4.5 인수 시험 T15·T16·T18·T19·T24의 화면 없는 부분).

피치 선은 직접 만든다. 분석기를 거치지 않으므로 연결이 맞는지 틀렸는지를 시험이 정할 수 있다."""

import json
from dataclasses import replace

import numpy as np
import pytest

from amp.core.model import PitchCurve
from amp.engine.harmony import analysis as HA
from amp.engine.harmony import edits as E
from amp.engine.harmony import links as LK
from amp.engine.harmony import m0tet as M
from amp.engine.harmony import review as HREV
from amp.engine.harmony import state as ST
from amp.lyrics.model import Alignment, LyricLine, LyricsState, LyricsText, LyricSyllable, LyricWord, NoteLink
from amp.project import harmony_io as HIO

T = 800


def hz(midi):
    return 440.0 * 2 ** ((np.asarray(midi, dtype=float) - 69) / 12)


def line(*parts, vib=0.0, rate=5.5):
    """[(시작 프레임, 끝, MIDI 또는 (처음, 끝) MIDI)] → 피치 선. 빈 곳은 무성."""
    x = np.full(T, np.nan)
    for a, b, p in parts:
        x[a:b] = np.linspace(*p, b - a) if isinstance(p, tuple) else p
    x += vib * np.sin(2 * np.pi * rate * np.arange(T) / 100)
    return hz(x)


def cut(a, b, *at):
    """a·b 두 선이 at 프레임마다 뒤바뀌어 붙은 결과."""
    a, b = a.copy(), b.copy()
    for t in at:
        a[t:], b[t:] = b[t:].copy(), a[t:].copy()
    return a, b


def near(links, t, state=None):
    return [x for x in links if abs(x.at - t) <= 25 and (state is None or x.state == state)]


# 비브라토 폭이 다른 두 사람
HIGH = dict(vib=0.45)
LOW = dict(vib=0.05)


# --- T15·T16: 최소 재현과 대조군 ------------------------------------------------------------------


def test_t15_slot_swap_without_a_crossing_is_found():
    """교차 없이 슬롯이 뒤바뀐 결과. 두 사람은 제자리에서 부르는데 줄만 맞바뀌었다."""
    a, b = line((0, T, 64), **HIGH), line((0, T, 62), **LOW)
    assert not LK.check(np.array([a, b]))
    got = LK.check(np.array(cut(a, b, 400)))
    assert near(got, 400, LK.SUSPECT) and len(got) == 1 and got[0].cause == LK.HOLD and {got[0].a, got[0].b} == {0, 1}


def test_t15_wrong_way_out_of_a_glide_crossing_is_found():
    """미끄러지며 엇갈렸는데 결과는 되튕긴 것처럼 이어 붙었다."""
    up, down = line((0, 350, 60), (350, 450, (60, 67)), (450, T, 67), **HIGH), line((0, 350, 67), (350, 450, (67, 60)), (450, T, 60), **LOW)
    assert near(LK.check(np.array(cut(up, down, 400))), 400, LK.SUSPECT)


def test_t16_correctly_followed_crossing_is_not_called_swapped():
    up, down = line((0, 350, 60), (350, 450, (60, 67)), (450, T, 67), **HIGH), line((0, 350, 67), (350, 450, (67, 60)), (450, T, 60), **LOW)
    assert not [x for x in LK.check(np.array([up, down])) if x.state == LK.SUSPECT]


def test_t16_merge_that_returns_is_at_most_unsure_and_swapped_exit_is_worse():
    """한 음으로 합쳤다가 제자리로 돌아온 두 성부. 맞게 이으면 의심하지 않고, 뒤바꿔 이으면 버릇(비브라토 폭)이 달라져 알린다."""
    a = line((0, 300, 67), (300, 400, 64), (400, T, 67), **HIGH)
    b = line((0, 300, 60), (300, 400, 64), (400, T, 60), **LOW)
    right, wrong = LK.check(np.array([a, b])), LK.check(np.array(cut(a, b, 400)))
    assert not [x for x in right if x.state == LK.SUSPECT]
    assert near(wrong, 400) and max(x.margin for x in near(wrong, 400)) > max([x.margin for x in near(right, 400)], default=-9)


def test_t16_touch_that_turns_back_is_not_called_swapped():
    a = line((0, 300, 67), (300, 380, 63), (380, T, 67), **HIGH)
    b = line((0, 300, 60), (300, 380, 61), (380, T, 60), **LOW)
    assert not [x for x in LK.check(np.array([a, b])) if x.state == LK.SUSPECT]


@pytest.mark.parametrize("tracks", [
    [],
    [line((0, T, 64), **HIGH)],
    [line(), line()],
    [line((0, 300, 72), (300, T, 74), **HIGH), line((0, 300, 60), (300, T, 62), **LOW)],
    [line((0, 200, 67), (500, T, 67), **HIGH), line((0, 200, 60), (500, T, 60), **LOW)],
    [line((0, 200, 64), (200, 400, 65), (400, 600, 67), (600, T, 65)), line((0, 200, 60), (200, 400, 62), (400, 600, 64), (600, T, 62))],
], ids=["성부 없음", "독창", "무음", "정상 옥타브", "긴 쉼", "나란한 3도"])
def test_t16_controls_stay_quiet(tracks):
    assert LK.check(np.array(tracks).reshape(len(tracks), T)) == []


def test_t16_renumbering_all_slots_changes_nothing_but_the_numbers():
    a, b, c = line((0, T, 64), **HIGH), line((0, T, 62), **LOW), line((0, T, 50), vib=0.2)
    x, y = cut(a, b, 400)
    one, two = LK.check(np.array([x, y, c])), LK.check(np.array([c, y, x]))
    to = {0: 2, 1: 1, 2: 0}
    assert one and [(l.at, l.state, l.cause, l.margin, {to[l.a], to[l.b]}) for l in one] == [(l.at, l.state, l.cause, l.margin, {l.a, l.b}) for l in two]


def test_t16_events_of_different_pairs_are_not_merged():
    """같은 때 다른 두 쌍에서 일어난 일은 따로 남는다."""
    links = [LK.Link(0, 1, 400, 395, 405, LK.HOLD, LK.SUSPECT, 3.0), LK.Link(2, 3, 405, 400, 410, LK.HOLD, LK.SUSPECT, 2.0), LK.Link(1, 0, 410, 405, 415, LK.GLIDE, LK.SUSPECT, 1.0)]
    assert [(x.a, x.b, x.at) for x in LK.merge(links)] == [(0, 1, 400), (2, 3, 405)]


# --- 원인 재현: M0TET 결과에는 경고 후보 자체가 없었다 -------------------------------------------------


def region_result(tracks, backend="m0tet"):
    """앱과 같은 함수로 만든 RegionResult (모델 출력 자리에 직접 만든 피치 선을 넣는다)."""
    tracks = [np.asarray(x, dtype=np.float64) for x in tracks]
    settings = HA.HarmonySettings(backend=backend)
    voices = []
    for k, f in enumerate(tracks):
        c = np.where(np.isfinite(f), 0.9, 0.0)
        pairs = HA.clip_notes(HA.voice_notes(f, c, np.zeros(T, np.uint8), [], np.zeros(T), 0, settings), 0.0, T / 100, 0.0, (T - 1) / 100)
        voices.append(HA.AutoVoice(f"v_{k}", f"Voice {k + 1:02d}", f.astype(np.float32), c.astype(np.float32), np.zeros(T, np.uint8), tuple(p[0] for p in pairs), {p[0].id: p[1] for p in pairs}))
    return HA.RegionResult("r_test", 0.0, T / 100, 0, tuple(voices), tuple(HA._count_changes(np.array(tracks), 0)), settings, {})


def swapped_region(*at, backend="m0tet"):
    a, b = line((0, 200, 64), (200, 400, 66), (400, 600, 64), (600, T, 66), **HIGH), line((0, 200, 62), (200, 400, 64), (400, 600, 62), (600, T, 64), **LOW)
    r = region_result(cut(a, b, *at), backend)
    return LK.attach(r, LK.find_items(r, None, 44100))


def test_t15_m0tet_results_carried_no_link_candidate_before_this_step():
    """0/40의 원인: 결과를 만드는 단계가 30초 이음매 말고는 연결을 의심하지 않았고, 음표에 붙는 표시도 늘 0이었다."""
    a, b = line((0, T, 64), **HIGH), line((0, T, 62), **LOW)
    x, y = cut(a, b, 400)
    raw = {"times": np.arange(T) / 100, "f0": np.stack([x, y]).astype(np.float32), "voicing": np.full((2, T), 0.95, np.float32)}
    w = M.window(T * 160, 16000, 0.0, T / 100)
    r = M.to_result(raw, w, HA.HarmonySettings(backend="m0tet", expected_voices=2, max_voices=2))
    assert len(r.voices) == 2 and not [i for i in r.items if i["kind"] in ("crossing", "ambiguous")]
    assert not any(v.flags.any() or any(i.reasons for i in v.info.values()) for v in r.voices)
    found = LK.find_items(r, None, 16000)
    assert [round(i["link"]["at"], 1) for i in found] == [4.0] and found[0]["link"]["state"] == LK.SUSPECT and set(found[0]["voice_ids"]) == {v.voice_id for v in r.voices}


def test_warning_carries_time_pair_reason_source_and_state():
    r = swapped_region(300)
    (it,) = [x for x in LK.of(r) if x["link"]["state"] == LK.SUSPECT]
    k = it["link"]
    assert it["kind"] == "crossing" and it["start"] < k["at"] < it["end"] and abs(k["at"] - 3.0) <= 0.05 and k["source"] == "m0tet" and k["version"] == LK.VERSION
    region = ST.region_from_result("region_001", r)
    (row,) = HREV.link_rows(region)
    assert (row.a, row.b) == tuple(v.voice_id for v in region.voices) and row.suspect and row.open and row.decision == ""
    (item, status), = [x for x in HREV.items_of(region) if HREV.is_link(x[0].key)]
    assert status == "open" and "뒤바뀌어" in item.reason and item.label.startswith("⇄") and region.voices[0].name in item.reason


# --- T18: 구간 교환 계획 ---------------------------------------------------------------------------


def region_of(*at, **kw):
    return ST.region_from_result("region_001", swapped_region(*at, **kw))


def ids(v):
    return {n.id for n in v.notes}


def outside(before, after, lo, hi, split=()):
    """[lo, hi] 밖의 음표와 피치가 그대로인가. split: 나눈 음표 (바깥 조각은 원래 음표의 시간·높이를 물려받아야 한다)."""
    for x, y in zip(before.voices, after.voices, strict=True):
        a, b = ({(n.id, n.start, n.end, n.pitch) for n in v.notes if n.end <= lo + 1e-9 or n.start >= hi - 1e-9} for v in (x, y))
        rest = {k[1:] for k in b - a}
        b &= a
        assert rest == {(n.start, lo, n.pitch) for n in x.notes if n.id in split and n.start < lo} | {(hi, n.end, n.pitch) for n in x.notes if n.id in split and n.end > hi}
        assert a == b
    t = (before.start_frame + np.arange(before.frames)) / before.frame_rate
    keep = (t < lo - 1e-6) | (t > hi + 1e-6)
    np.testing.assert_array_equal(before.matrix()[:, keep], after.matrix()[:, keep])


def test_t18_plan_moves_only_notes_inside_and_reports_the_rest():
    r = region_of(300, 500)
    a, b = r.voices
    plan = E.plan_swap(r, a.voice_id, b.voice_id, 3.0, 5.0)
    assert not plan.blocked and plan.before is r and r.voices == (a, b)  # 계획은 작업본을 바꾸지 않는다
    moved = dict(plan.moved)
    for v, other in ((a, b), (b, a)):
        for n in v.notes:
            if 3.0 - 0.05 <= n.start and n.end <= 5.0 + 0.05:
                assert moved[n.id] == other.voice_id and n.id in ids(plan.region.voice(other.voice_id))
            else:
                assert n.id not in moved and n.id in ids(plan.region.voice(v.voice_id))
    lo, hi = plan.changed
    outside(r, plan.region, lo, hi)
    assert 2.94 <= lo <= 3.0 and 5.0 <= hi <= 5.06
    assert plan.region.results is r.results and plan.region.marks == r.marks


def test_t18_straddling_notes_stay_unless_the_user_allows_a_split():
    r = region_of(300, 500)
    a, b = (v.voice_id for v in r.voices)
    t0 = 3.4  # 음표 한가운데
    plan = E.plan_swap(r, a, b, t0, 5.0)
    stay = {i for i, _v, why in plan.stays if why == E.STRADDLE}
    assert stay and not plan.split and all(i in ids(r.voice(v)) and i in ids(plan.region.voice(v)) for i, v, _w in plan.stays)
    assert "구간 경계에 걸침" in plan.text()
    cut_ = E.plan_swap(r, a, b, t0, 5.0, split=True)
    assert set(cut_.split) == stay and not [x for x in cut_.stays if x[2] == E.STRADDLE]
    total = lambda x: round(sum(n.end - n.start for v in x.voices for n in v.notes), 6)
    assert total(cut_.region) == total(r)  # 나눠도 잃는 시간이 없다
    outside(r, cut_.region, t0, cut_.changed[1], cut_.split)


def test_t18_locked_voice_blocks_and_edited_notes_need_consent():
    r = region_of(300, 500)
    a, b = r.voices
    locked = E.plan_swap(r.with_voice(replace(a, locked=True)), a.voice_id, b.voice_id, 3.0, 5.0)
    assert locked.blocked and a.name in locked.blocked and not locked.moved and locked.region is locked.before
    n = next(n for n in a.notes if n.start >= 3.95 and n.end <= 5.05)
    mine = r.with_voice(replace(a, notes=tuple(x.with_(pitch=x.pitch + 1) if x.id == n.id else x for x in a.notes)))
    plan = E.plan_swap(mine, a.voice_id, b.voice_id, 3.0, 5.0)
    assert (n.id, a.voice_id, E.TOUCHED) in plan.stays and n.id not in dict(plan.moved)
    assert n.id in dict(E.plan_swap(mine, a.voice_id, b.voice_id, 3.0, 5.0, touched=True).moved)
    marked = r.with_marks({n.id: ST.CONFIRMED})
    assert (n.id, a.voice_id, E.TOUCHED) in E.plan_swap(marked, a.voice_id, b.voice_id, 3.0, 5.0).stays


def test_t18_notes_that_would_overlap_a_staying_note_stay_too():
    r = region_of(300, 500)
    a, b = r.voices
    n = next(n for n in a.notes if n.start >= 3.95 and n.end <= 5.05)
    plan = E.plan_swap(r.with_marks({n.id: ST.CONFIRMED}), a.voice_id, b.voice_id, 3.0, 5.0)
    clash = [i for i, _v, why in plan.stays if why == E.CLASH]
    assert clash and all(i in ids(b) for i in clash)
    for v in plan.region.voices:  # 한 성부 안에서 겹치는 음표가 생기지 않는다
        ns = sorted(v.notes, key=lambda x: x.start)
        assert all(p.end <= q.start + E.EDGE_S + 1e-6 for p, q in zip(ns, ns[1:]))


def lyric(*rows):
    """[(글자, [음표 id])] → 어절 하나에 음절 하나씩인 가사."""
    words, links = [], {}
    for k, (text, notes) in enumerate(rows):
        s = LyricSyllable(f"s{k}_{text}", text)
        words.append(LyricWord(f"w{k}_{text}", text, (s,)))
        links[s.id] = tuple(NoteLink(i) for i in notes)
    return LyricsState(LyricsText(lines=(LyricLine("l_" + rows[0][0], " ".join(t for t, _n in rows), tuple(words)),)), Alignment(links=links))


def test_t18_lyrics_follow_whole_words_and_partial_words_are_reported():
    r = region_of(300, 500)
    a, b = r.voices
    inside = [n for n in a.notes if n.start >= 2.95 and n.end <= 5.05]
    before = next(n for n in a.notes if n.end <= 3.05)
    ly = lyric(("가", [before.id]), ("나", [inside[0].id]), ("다", [before.id, inside[-1].id]))
    r = r.with_voice(replace(a, lyrics=ly))
    plan = E.plan_swap(r, a.voice_id, b.voice_id, 3.0, 5.0)
    words = lambda v: [w.text for ln in plan.region.voice(v).lyrics.text.lines for w in ln.words]
    assert (plan.words, plan.partial_words) == (1, 1) and words(a.voice_id) == ["가", "다"] and words(b.voice_id) == ["나"]
    assert "1어절도 함께" in plan.text() and "연결만 끊깁니다" in plan.text()


def test_t18_other_voices_results_protection_and_deletions_are_untouched():
    a, b = line((0, 400, 66), (400, T, 64), **HIGH), line((0, 400, 62), (400, T, 60), **LOW)
    c = line((0, 300, 50), (300, T, 52), vib=0.2)
    res = region_result([*cut(a, b, 400), c])
    r = ST.region_from_result("region_001", LK.attach(res, LK.find_items(res, None, 44100)))
    third = r.voices[2]
    r = ST.mark_deletions(r.with_voice(replace(third, notes=third.notes[1:])), r)
    plan = E.plan_swap(r, r.voices[0].voice_id, r.voices[1].voice_id, 4.0, 8.0)
    assert plan.moved and plan.region.voices[2] is r.voices[2] and plan.region.results is r.results and plan.region.protect is r.protect
    assert ST.deleted_notes(plan.region) == ST.deleted_notes(r) and plan.region.active_result == r.active_result
    np.testing.assert_array_equal([v.f0_hz for v in plan.region.result().voices], [v.f0_hz for v in res.voices])


def test_swapping_back_restores_the_same_notes_and_pitch():
    r = region_of(300, 500)
    a, b = (v.voice_id for v in r.voices)
    once = E.plan_swap(r, a, b, 3.0, 5.0).region
    twice = E.plan_swap(once, a, b, 3.0, 5.0).region
    assert [ids(v) for v in twice.voices] == [ids(v) for v in r.voices]


# --- T19: 결정의 저장·재열기·재분석 --------------------------------------------------------------------


def reopened(region, warnings=None):
    files = dict(HIO.to_members(ST.HarmonyState().with_region(region)))
    return HIO.from_reader(files.__getitem__, warnings if warnings is not None else [], ["region_001"]).regions[0], files


def test_t19_decisions_survive_reopen_without_duplicates():
    r = region_of(300, 500)
    rows = HREV.link_rows(r)
    assert len(rows) == 2
    r = r.with_marks({rows[0].key: HREV.DECISIONS[HREV.KEEP], rows[1].key: HREV.DECISIONS[HREV.HOLD]})
    again, files = reopened(r)
    got = HREV.link_rows(again)
    assert [(x.key, x.decision) for x in got] == [(rows[0].key, "keep"), (rows[1].key, "hold")]
    assert dict(HIO.to_members(ST.HarmonyState().with_region(again))) == files  # 다시 저장해도 같은 파일이다
    body = json.loads(files["region_001/region.json"])
    assert body["links"]["r_test"]["items"] and rows[0].key not in json.dumps(body["links"])  # 자동 결과와 사용자 결정을 따로 둔다
    assert "links" not in json.loads(files["region_001/results/r_test.json"])


def test_t19_same_evidence_keeps_the_decision_and_new_evidence_does_not():
    r = region_of(300)
    (row,) = HREV.link_rows(r)
    r = r.with_marks({row.key: HREV.DECISIONS[HREV.KEEP]})
    same = replace(r, results=(LK.attach(r.results[0], LK.find_items(r.results[0], None, 44100)),))
    assert [x.decision for x in HREV.link_rows(same)] == ["keep"]
    moved = [{**it, "link": {**it["link"], "print": "0" * 10}} for it in LK.of(r.results[0])]
    changed = replace(r, results=(LK.attach(r.results[0], moved),))
    (new,) = HREV.link_rows(changed)
    assert new.decision == "" and new.open and changed.marks[row.key] == HREV.DECISIONS[HREV.KEEP]  # 예전 결정은 지우지 않는다


def test_t19_fingerprint_depends_on_pitch_state_cause_and_source():
    p = LK.fingerprint("m0tet", LK.SUSPECT, LK.HOLD, [6400.0, 6200.4])
    assert p == LK.fingerprint("m0tet", LK.SUSPECT, LK.HOLD, [6400.2, 6200.0])
    assert len({p, LK.fingerprint("harmonic_v2", LK.SUSPECT, LK.HOLD, [6400.0, 6200.4]), LK.fingerprint("m0tet", LK.UNSURE, LK.HOLD, [6400.0, 6200.4]),
                LK.fingerprint("m0tet", LK.SUSPECT, LK.GLIDE, [6400.0, 6200.4]), LK.fingerprint("m0tet", LK.SUSPECT, LK.HOLD, [6400.0, 6300.0])}) == 5


def test_t19_neighbouring_event_after_a_swap_is_told_apart():
    """앞자리의 교환이 다음 경고까지 닿으면 그 자리의 연결도 자동 결과와 반대가 된다. 결정은 대신 내리지 않는다."""
    r = region_of(300, 500)
    one, two = HREV.link_rows(r)
    assert HREV.next_event(r, one) == two.at and HREV.next_event(r, two) == r.end and not HREV.exchanged(r, two)
    new = E.plan_swap(r, one.a, one.b, one.at, two.at).region
    assert HREV.exchanged(new, HREV.link_rows(new)[1]) and HREV.link_rows(new)[1].decision == ""


def test_merged_or_deleted_voice_has_nothing_to_exchange():
    r = region_of(300)
    assert HREV.link_rows(r) and not HREV.link_rows(E.delete_voice(r, r.voices[1].voice_id))


def test_only_the_link_check_replaces_a_stored_result_and_unchecked_never_erases_it():
    r = region_of(300)
    plain = replace(r.results[0], links=None)
    assert r.with_result(plain) is r
    old = replace(r, results=(plain,))
    assert not HREV.link_rows(old) and len(HREV.link_rows(old.with_result(r.results[0]))) == 1
    assert old.with_result(r.results[0]).voices is old.voices


# --- T24: 0.7.4.4까지의 프로젝트 --------------------------------------------------------------------------


def test_t24_region_without_link_check_opens_unchanged_and_says_nothing():
    r = replace(region_of(300), results=(replace(swapped_region(300), links=None),))
    again, files = reopened(r)
    assert again.results[0].links is None and not HREV.link_rows(again) and "links" not in json.loads(files["region_001/region.json"])
    assert dict(HIO.to_members(ST.HarmonyState().with_region(again))) == files


@pytest.mark.parametrize("hurt", [
    lambda d: d.update(items="x"), lambda d: d["items"][0].pop("link"), lambda d: d["items"][0].update(voice_ids=["v_0", "없음"]),
    lambda d: d["items"][0]["link"].update(cause="모름"), lambda d: d["items"][0]["link"].update(at=None), lambda d: d["items"][0].update(voice_ids=5),
])
def test_t24_broken_link_record_is_dropped_but_the_region_and_decisions_stay(hurt):
    r = region_of(300)
    (row,) = HREV.link_rows(r)
    r = r.with_marks({row.key: ST.CONFIRMED})
    _again, files = reopened(r)
    d = json.loads(files["region_001/region.json"])
    hurt(d["links"]["r_test"])
    files["region_001/region.json"] = json.dumps(d).encode()
    got = HIO.from_reader(files.__getitem__, [], ["region_001"]).regions[0]
    assert got.results[0].links is None and got.marks[row.key] == ST.CONFIRMED and [ids(v) for v in got.voices] == [ids(v) for v in r.voices]
    fixed = got.with_result(LK.attach(got.results[0], LK.find_items(got.results[0], None, 44100)))
    assert [x.decision for x in HREV.link_rows(fixed)] == ["keep"]  # 다시 검사하면 결정이 이어진다


def test_failed_check_is_not_silence():
    from amp.engine.harmony import cautions as CA

    r = replace(swapped_region(300), links=None)
    bad = LK.attach(r, [], "시험용 실패")
    assert not LK.checked(bad) and any("뒤바뀐 곳이 없다는 뜻이 아닙니다" in x for x in CA.of_result(bad))
    assert LK.base_items(bad) == list(r.items)


def test_reissue_moves_link_voice_ids_too():
    r = ST.reissue(swapped_region(300))
    assert {x for it in LK.of(r) for x in it["voice_ids"]} == {v.voice_id for v in r.voices}


def test_curve_of_working_copy_is_what_the_comparison_shows():
    r = region_of(300)
    (row,) = HREV.link_rows(r)
    v = r.voice(row.a)
    f = np.array(v.curve.f0_hz)
    f[:] = 220.0
    r = r.with_voice(replace(v, curve=PitchCurve(v.curve.start_time, v.curve.frame_rate, f, v.curve.confidence), curve_edited=True))
    times, m = HREV.pair_midi(r, row.a, row.b, 2.0, 4.0)
    assert len(times) == m.shape[1] == 200 and np.allclose(m[0], 57.0)


# --- 실행 경로 (작업 프로세스, 캐시) ------------------------------------------------------------------


def _run_setup(tmp_path):
    import soundfile as sf

    from amp.devtools import harmony_link_eval as L
    from amp.engine.harmony.analysis import HarmonySettings
    from amp.engine.pitch_runs import PitchInput

    c = L.make("이웃음 만남", "dev", 2)
    p = tmp_path / "만남.wav"
    sf.write(p, c.y, L.SR)
    dur = len(c.y) / L.SR
    return PitchInput(str(p), "original", "", "a" * 64, "", dur), dur, HarmonySettings()


def test_link_check_has_its_own_cache_and_never_reruns_the_analysis(tmp_path):
    from amp.engine.harmony import run as HR
    from amp.engine.worker_client import run_worker

    inp, dur, st = _run_setup(tmp_path)
    asked = []

    def runner(cmd, *a, **k):
        asked.append(cmd)
        return run_worker(cmd, *a, **k)
    first = HR.run_region(inp, 0.0, dur, st, runner, tmp_path / "c")
    assert asked == ["harmony_region"] and LK.of(first)  # 분석과 검사를 한 작업 프로세스에서 끝낸다
    again = HR.run_region(inp, 0.0, dur, st, runner, tmp_path / "c")
    assert asked == ["harmony_region"] and again.meta["reused"] and LK.of(again) == LK.of(first) and again.result_id == first.result_id

    for d in (tmp_path / "c").rglob("links.json"):  # 0.7.4.4까지의 캐시에는 검사 결과가 없다. 분석은 다시 하지 않고 검사만 한다
        d.unlink()
    old = HR.run_region(inp, 0.0, dur, st, runner, tmp_path / "c")
    assert asked == ["harmony_region", "harmony_links"] and LK.of(old) == LK.of(first) and old.result_id == first.result_id


def test_failed_link_check_keeps_the_analysis_and_is_tried_again(tmp_path):
    from amp.engine.harmony import run as HR
    from amp.engine.worker_client import WorkerError, run_worker

    inp, dur, st = _run_setup(tmp_path)

    def broken(cmd, args, *a, **k):
        if cmd == "harmony_links":
            raise WorkerError("internal", "일부러 낸 오류")
        r = run_worker(cmd, args, *a, **k)
        (__import__("pathlib").Path(args["out_dir"]) / "links.json").unlink()
        return r
    r = HR.run_region(inp, 0.0, dur, st, broken, tmp_path / "c")
    assert r.voices and not LK.checked(r) and "일부러 낸 오류" in r.links["failed"]
    ok = HR.run_region(inp, 0.0, dur, st, run_worker, tmp_path / "c")
    assert ok.meta["reused"] and LK.checked(ok) and LK.of(ok) and ok.result_id == r.result_id  # 실패는 캐시에 남지 않는다
