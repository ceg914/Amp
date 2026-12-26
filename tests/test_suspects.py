"""가짜 성부 의심 표시 (v0.7.5.1: T46). 알려 주기만 하고 아무것도 지우지 않는다."""

import copy

import numpy as np

from amp.engine.harmony import suspects as SU
from tests.separation_fixture import f0_result


def slots(**level):
    out = [{"slot": i, "sounding": False, "peak": 0.0, "voiced_s": 0.0, "rms_db": -200.0} for i in range(5)]
    for k, (db, voiced) in level.items():
        out[int(k[1])].update(sounding=True, peak=0.1, voiced_s=voiced, rms_db=db)
    return out


SONG = [(0.0, 4.0, 220.0), (4.0, 8.0, 247.0)]


def test_quiet_octave_and_unison_shadows_are_named_with_both_readings():
    r = f0_result([(0, SONG), (2, [(a, b, 2 * f) for a, b, f in SONG]), (3, SONG)], 0.0, 8.0)
    got = SU.find(slots(s0=(-20, 8), s2=(-35, 8), s3=(-33, 8)), r, 8.0)
    assert set(got) == {2, 3} and "한 옥타브 위" in got[2][0] and "같은 음" in got[3][0]
    assert all("약한 화음일 수도" in x[0] for x in got.values())  # 가짜라고 단정하지 않는다


def test_an_equally_loud_octave_or_a_quiet_third_is_not_a_shadow():
    r = f0_result([(0, SONG), (2, [(a, b, 2 * f) for a, b, f in SONG]), (3, [(a, b, 1.26 * f) for a, b, f in SONG])], 0.0, 8.0)
    assert SU.find(slots(s0=(-20, 8), s2=(-22, 8), s3=(-35, 8)), r, 8.0) == {}


def test_weak_and_brief_slots_are_flagged_by_their_own_level_while_singing():
    r = f0_result([(0, SONG), (2, [(1.0, 1.4, 330.0)]), (3, [(5.0, 7.0, 330.0)])], 0.0, 8.0)
    got = SU.find(slots(s0=(-20, 8), s2=(-43, 0.4), s3=(-26, 2)), r, 8.0)
    assert set(got) == {2} and any("dB 작습니다" not in x and "0.4초" in x for x in got[2])


def test_one_voice_silence_and_a_missing_pitch_result_are_quiet():
    r = f0_result([(0, SONG)], 0.0, 8.0)
    s = slots(s0=(-20, 8))
    assert SU.find(s, r, 8.0) == {} and SU.find(slots(), r, 8.0) == {} and SU.find(s, None, 8.0) == {}
    assert SU.find(slots(s0=(-20, 8), s2=(-50, 8)), None, 8.0)[2]  # 높이를 몰라도 크기는 본다


def test_nothing_is_changed():
    r = f0_result([(0, SONG), (2, SONG)], 0.0, 8.0)
    s = slots(s0=(-20, 8), s2=(-40, 8))
    before, f = copy.deepcopy(s), [v.f0_hz.copy() for v in r.voices]
    SU.find(s, r, 8.0)
    assert s == before and all(np.array_equal(a, v.f0_hz, equal_nan=True) for a, v in zip(f, r.voices))
