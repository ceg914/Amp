"""'이 성부 다시 채보'와 그 성부에만 반영하기 (v0.7.5: T33, T32의 저장 부분). Qt 없이 돈다."""

import itertools
import json
from dataclasses import replace

import numpy as np
import pytest

from amp.core import protect as PR
from amp.core.errors import EditError
from amp.core.model import Note
from amp.engine.harmony import analysis as HA
from amp.engine.harmony import edits as E
from amp.engine.harmony import revoice as RV
from amp.engine.harmony import state as ST
from amp.engine.settings import AnalysisSettings
from amp.lyrics import linking, ops
from amp.lyrics.model import LyricsState, PronEntry

A4 = 69
_n = itertools.count()


def hz(p):
    return 440.0 * 2 ** ((p - 69) / 12)


def result(voices, start=10.0, end=20.0, **meta):
    """[(시작, 끝, 음높이)] 목록들 → 화음 결과."""
    g0, n = int(start * 100), int((end - start) * 100) + 1
    out = []
    for k, spans in enumerate(voices, 1):
        f = np.full(n, np.nan, np.float32)
        notes = []
        for a, b, p in spans:
            f[int(round(a * 100)) - g0:int(round(b * 100)) - g0] = hz(p)
            notes.append(Note(f"n{next(_n)}", a, b, p))
        out.append(HA.AutoVoice(f"v{next(_n)}", f"Voice {k:02d}", f, np.where(np.isfinite(f), 0.9, 0).astype(np.float32), np.zeros(n, np.uint8), tuple(notes),
                                {x.id: HA.NoteInfo(0.9) for x in notes}))
    return HA.RegionResult(f"r{next(_n)}", start, end, g0, tuple(out), meta=meta)


def take(spans, start=10.0, end=20.0):
    return result([spans], start, end, separation={"id": "sep_x", "slot": 0}, model={"id": RV.MODEL_ID, "name": RV.MODEL_NAME})


TOP = [(11, 12, 72), (12, 13, 74), (14, 15, 76), (16, 17, 77), (18, 19, 79)]
LOW = [(11, 13, 60), (14, 17, 62), (18, 19, 64)]


@pytest.fixture
def region():
    return ST.region_from_result("region_001", result([TOP, LOW]))


def notes(v):
    return [(n.start, n.end, n.pitch) for n in v.notes]


def lyrics_for(voice, text):
    st = ops.apply_text(LyricsState(), text)
    return linking.link_sequential(st, [s.id for s in st.text.syllables], list(voice.notes))


NEW = [(11, 12.1, 72), (12.1, 13, 75), (14, 15, 76), (16, 17, 77), (17.2, 17.8, 81)]  # 74→75로 고치고 81을 새로 찾고 79를 못 찾음


def test_only_the_chosen_voice_changes(region):
    a, b = region.voices
    p = RV.plan(region, a.voice_id, take(NEW), E.PROTECT)
    assert notes(p.region.voices[0]) == NEW
    assert p.region.voices[1] is b and p.region.active_result == region.active_result  # 다른 성부는 같은 객체, 작업본의 바탕도 그대로
    assert p.region.protect is region.protect and len(p.region.voices) == 2
    assert p.counts() == {"유지": 0, "추가": 1, "교체": 4, "제외": 0, "충돌": 0, "지움": 1}
    assert notes(region.voices[0]) == TOP  # 계획만으로는 바뀌지 않는다
    f = p.region.matrix()
    assert np.isclose(f[0][250], hz(75), rtol=1e-4) and np.isnan(f[0][850]) and np.isclose(f[1][850], hz(64), rtol=1e-4)


def test_auto_only_touches_only_overlapped_auto_notes(region):
    p = RV.plan(region, region.voices[0].voice_id, take(NEW), E.AUTO_ONLY)
    assert notes(p.region.voices[0]) == NEW[:4] + [TOP[4]]  # 새로 찾은 81은 넣지 않고, 못 찾은 79는 지우지 않는다
    assert p.outside == 1 and p.vanished == 0
    f = p.region.matrix()[0]
    assert np.isclose(f[850], hz(79), rtol=1e-4) and np.isnan(f[750])  # 79의 궤적은 남고, 넣지 않은 81의 궤적은 들어오지 않는다


def test_separate_is_a_no_op(region):
    p = RV.plan(region, region.voices[0].voice_id, take(NEW), E.SEPARATE)
    assert p.region is region and "바뀌지 않습니다" in p.text()


def test_region_wide_apply_refuses_a_single_voice_result(region):
    for mode in (E.AUTO_ONLY, E.PROTECT, E.REPLACE):
        with pytest.raises(EditError):
            E.apply_result(region, take(NEW), mode)
    assert E.apply_result(region, take(NEW), E.SEPARATE).region.voices == region.voices


def test_locked_voice_is_blocked(region):
    v = replace(region.voices[0], locked=True)
    p = RV.plan(region.with_voice(v), v.voice_id, take(NEW), E.PROTECT)
    assert p.blocked and p.region.voices[0] is v and "잠겨" in p.text()


@pytest.mark.parametrize("mode", [E.AUTO_ONLY, E.PROTECT])
def test_edited_marked_and_deleted_notes_stay(region, mode):
    v = region.voices[0]
    n = v.notes
    edited = replace(v, notes=(n[0].with_(pitch=71), n[1], n[2], n[4]))  # 첫 음을 고치고 77을 지웠다
    r = ST.mark_deletions(region, region.with_voice(edited)).with_marks({n[1].id: ST.CONFIRMED, n[2].id: ST.EXCLUDED})
    p = RV.plan(r, v.voice_id, take(NEW), mode)
    got = p.region.voices[0]
    assert notes(got)[:3] == [(11, 12, 71), (12, 13, 74), (14, 15, 76)]
    assert not any(x[2] == 77 for x in notes(got)) and p.deleted == 1 and p.dropped == 3
    assert p.region.marks[n[1].id] == ST.CONFIRMED and p.region.marks[ST.GONE + n[3].id] == ST.EXCLUDED
    f = p.region.matrix()[0]
    assert np.isclose(f[250], hz(74), rtol=1e-4)  # 지킨 음표 아래의 궤적도 그대로


def test_deletion_in_old_projects_without_marks(region):
    """0.7.4.2까지의 작업본은 지운 음표에 표시가 없다. 출처가 늘기 전에 옮겨 적는다."""
    v = region.voices[0]
    r = region.with_voice(replace(v, notes=v.notes[:3] + v.notes[4:]))
    p = RV.plan(r, v.voice_id, take(NEW), E.PROTECT)
    assert p.deleted == 1 and ST.GONE + v.notes[3].id in p.region.marks
    again = RV.plan(p.region, v.voice_id, take(NEW), E.PROTECT)
    assert again.deleted == 1 and not any(x[2] == 77 for x in notes(again.region.voices[0]))


def test_note_moved_to_another_voice_is_not_added_twice(region):
    a, b = region.voices
    r = E.move_notes(region, [a.notes[3].id], b.voice_id)
    p = RV.plan(r, a.voice_id, take(NEW), E.PROTECT)
    assert not any(x[2] == 77 for x in notes(p.region.voices[0])) and p.dropped == 1
    assert p.region.voices[1] is r.voices[1]


def test_boundary_notes_and_outside_stay(region):
    v = region.voices[0]
    p = RV.plan(region, v.voice_id, take([(12.5, 13, 75), (14, 14.6, 78)], 12.5, 14.6), E.PROTECT)
    got = notes(p.region.voices[0])
    assert (12, 13, 74) in got and (14, 15, 76) in got and (11, 12, 72) in got and (16, 17, 77) in got  # 걸친 음표와 범위 밖은 그대로
    assert (12.5, 13, 75) not in got and p.dropped == 2 or p.blocked
    f0, f1 = region.matrix()[0], p.region.matrix()[0]
    out = np.r_[0:250, 461:len(f0)]
    assert np.array_equal(np.nan_to_num(f0[out]), np.nan_to_num(f1[out]))


def test_confirmed_rest_is_not_filled_and_notes_around_it_stay(region):
    span = PR.new_span(13.2, 13.8, PR.BREATH)
    r = replace(region, protect=region.protect.put(span))
    v = r.voices[0]
    p = RV.plan(r, v.voice_id, take([(12, 14.9, 75), (16, 17, 77)]), E.PROTECT)  # 숨을 덮는 긴 음
    got = notes(p.region.voices[0])
    assert p.guarded == 1 and (12, 13, 74) in got and (14, 15, 76) in got and (12, 14.9, 75) not in got  # 넣지 못한 자리의 음표를 지우지 않는다
    assert p.retained == 2 and (11, 12, 72) not in got and (18, 19, 79) not in got
    only_low = replace(span, voice_ids=(r.voices[1].voice_id,))
    p = RV.plan(replace(region, protect=region.protect.put(only_low)), v.voice_id, take([(12, 14.9, 75)]), E.PROTECT)
    assert p.guarded == 0  # 다른 성부의 확정 구간은 이 성부에 걸리지 않는다


def test_lyrics_and_pronunciation_survive(region):
    v = region.voices[0]
    ly = lyrics_for(v, "가나다라마")
    sid = [s.id for s in ly.text.syllables]
    ly = linking.confirm_links(replace(ly, pronunciation={sid[1]: PronEntry(sid[1], "나", "너", "", "ko", "user")}), [sid[2]])
    r = region.with_voice(replace(v, lyrics=ly))
    p = RV.plan(r, v.voice_id, take([(11, 12.1, 72), (12.1, 13, 75), (14, 14.9, 77), (16, 17, 77), (18, 19, 80)]), E.PROTECT)
    got = p.region.voices[0]
    assert (14, 15, 76) in notes(got) and p.dropped == 1  # 연결을 확정한 음표
    assert got.lyrics.text == ly.text and got.lyrics.pronunciation == ly.pronunciation and p.words == 4
    ids = {n.id: (n.start, n.pitch) for n in got.notes}
    linked = [ids[got.lyrics.alignment.links[s][0].note_id] for s in sid]
    assert linked == [(11, 72), (12.1, 75), (14, 76), (16, 77), (18, 80)]


def test_same_result_twice_and_ids_stay_unique(region):
    t = take(NEW)
    vid = region.voices[0].voice_id
    one = RV.plan(region, vid, t, E.PROTECT).region
    two = RV.plan(one, vid, t, E.PROTECT).region
    assert notes(two.voices[0]) == NEW
    ids = [n.id for v in two.voices for n in v.notes]
    assert len(set(ids)) == len(ids) and len(two.results) == 1 and [x.result_id for x in two.takes] == [t.result_id]  # v0.7.5.1: 재채보 결과는 구간 전체의 결과 목록에 넣지 않는다
    assert all(two.note_status(two.voices[0], n) == "original" for n in two.voices[0].notes)


def test_random_edits_never_lose_protected_notes(region):
    """무작위 편집 200가지: 지킨 음표가 모두 남고, 막힌 자리의 자동 음표도 사라지지 않고, 다른 성부는 그대로다."""
    rng = np.random.default_rng(5)
    for _ in range(200):
        r = region
        v = r.voices[0]
        ns = []
        for n in v.notes:
            k = rng.integers(5)
            if k == 0:
                continue
            ns.append(n.with_(pitch=n.pitch + 1) if k == 1 else n.with_(start=n.start + 0.13) if k == 2 else n)
        r = ST.mark_deletions(r, r.with_voice(replace(v, notes=tuple(ns))))
        r = r.with_marks({n.id: str(rng.choice(ST.MARKS)) for n in ns if rng.random() < 0.3})
        if rng.random() < 0.5:
            a = float(rng.uniform(10, 19))
            r = replace(r, protect=r.protect.put(PR.new_span(a, a + float(rng.uniform(0.1, 0.9)))))
        t, spans = 10.0, []
        while t < 19:
            t += float(rng.uniform(0, 0.8))
            d = float(rng.uniform(0.1, 1.5))
            if t + d < 20:
                spans.append((round(t, 2), round(t + d, 2), int(rng.integers(70, 82))))
            t += d
        for mode in (E.AUTO_ONLY, E.PROTECT):
            v = r.voices[0]
            p = RV.plan(r, v.voice_id, take(spans), mode)
            left = {n.id for n in p.region.voices[0].notes}
            assert all(n.id in left for n in v.notes if r.is_protected(v, n))
            gone = [n for n in v.notes if n.id not in left]
            assert len(gone) == p.removed and p.region.voices[1] is r.voices[1]
            fresh = [n for n in p.region.voices[0].notes if n.id not in {x.id for x in v.notes}]
            assert len(fresh) == p.added
            for n in fresh:
                assert all(min(n.end, s.end) - max(n.start, s.start) <= RV.SPAN_TOL_S + 1e-9 for s in r.protect.confirmed())
            if mode == E.AUTO_ONLY:
                assert p.vanished == 0
            if not p.blocked:
                assert p.kept + p.removed == len(v.notes)


# --- 채보 ---------------------------------------------------------------------------------


@pytest.mark.parametrize("sr,offset", [(44100, 0), (44100, 12345), (48000, 480001), (22050, 7)])
def test_frames_land_on_the_song_grid(sr, offset):
    skip, first = RV.lead(offset, sr)
    assert 0 <= skip <= sr / 100 and abs((offset + skip) / sr - first / 100) <= 0.5 / sr + 1e-12


def test_sung_tones_come_back_at_their_place():
    """합성 음 세 개를 구간만 잘라 채보해도 곡의 시각과 음높이로 나온다."""
    sr, offset = 44100, 44100 * 12 + 333
    t = np.arange(int(4.0 * sr)) / sr
    y = np.zeros(len(t))
    want = [(0.5, 1.3, 60), (1.6, 2.4, 64), (2.7, 3.6, 67)]
    for a, b, p in want:
        m = (t >= a) & (t < b)
        x = t[m] - a
        env = np.minimum(1, np.minimum(x / 0.02, (b - a - x) / 0.03))
        y[m] = env * sum(0.2 / k * np.sin(2 * np.pi * hz(p) * k * x) for k in (1, 2, 3, 4))
    v = RV.analyze(y.astype(np.float32), sr, offset, AnalysisSettings().note_params())
    got = [(n.start - offset / sr, n.end - offset / sr, n.pitch) for n in v.notes]
    assert [g[2] for g in got] == [60, 64, 67]
    assert all(abs(g[0] - w[0]) < 0.06 and abs(g[1] - w[1]) < 0.08 for g, w in zip(got, want))
    assert json.dumps([v.info[n.id].to_dict() for n in v.notes])
