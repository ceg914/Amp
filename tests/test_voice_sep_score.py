"""T34: 분리 평가기 자체 시험. 정답·순열·중간 교환·누설·무음의 점수가 예상과 같은지 본다."""

import numpy as np
import pytest

from amp.devtools import voice_sep_score as S

SR = 16000


def tone(hz, dur=4.0, on=None, amp=0.1, seed=0):
    t = np.arange(int(dur * SR)) / SR
    x = amp * sum(np.sin(2 * np.pi * hz * k * t + k + seed) / k for k in (1, 2, 3))
    if on:
        m = np.zeros(len(t))
        for a, b in on:
            m[int(a * SR):int(b * SR)] = 1
        x = x * m
    return x


@pytest.fixture
def two():
    r = np.array([tone(220), tone(331)])
    return r, r.sum(0)


def test_truth_scores_the_cap_and_order_does_not_matter(two):
    r, mix = two
    a, b = S.score(r, r, mix, SR), S.score(np.array([np.zeros(len(mix)), r[1], np.zeros(len(mix)), r[0]]), r, mix, SR)
    for s in (a, b):
        assert [v["si_sdr"] for v in s["voices"]] == [S.CAP_DB, S.CAP_DB]
        assert (s["missed"], s["extra"], s["excluded"], s["copies"], s["swaps"]) == (0, 0, 0, 0, [])
        assert s["residual_db"] < -100
    assert [v["slot"] for v in b["voices"]] == [3, 1]


def test_known_noise_gives_the_known_value(two):
    r, mix = two
    n = tone(977, amp=1.0)
    e = r[0] + n * np.sqrt((r[0] @ r[0]) / (n @ n) / 100)  # 잡음 −20dB, 참조와 직교
    assert S.si_sdr(e, r[0]) == pytest.approx(20.0, abs=0.05)
    assert S.si_sdr(3.7 * e, r[0]) == pytest.approx(20.0, abs=0.05)  # 음량은 점수에 들어가지 않는다


def test_silent_slot_never_wins_the_assignment(two):
    """무음에 가까운 슬롯은 SI-SDR이 0dB 근처라 틀린 슬롯(음수)을 이긴다. 짝짓기 전에 빼야 한다."""
    r, mix = two
    tiny = 1e-9 * np.random.default_rng(0).standard_normal(len(mix))
    s = S.score(np.array([tiny, r[1], np.zeros(len(mix))]), r, mix, SR)
    assert (s["sounding"], s["missed"]) == (1, 1)
    assert s["voices"][0]["si_sdr"] is None and s["voices"][0]["slot"] is None and s["voices"][1]["slot"] == 1
    a = S.aggregate([s])
    assert a["si_sdr_found"] == S.CAP_DB and a["si_sdr_all"] == pytest.approx((S.CAP_DB + S.FLOOR_DB) / 2)
    assert S.si_sdr(np.zeros(len(mix)), r[0]) == -S.CAP_DB and np.isnan(S.si_sdr(r[0], np.zeros(len(mix))))


def test_all_silent_output_misses_every_voice(two):
    r, mix = two
    s = S.score(np.zeros((5, len(mix))), r, mix, SR)
    assert (s["missed"], s["extra"]) == (2, 0) and S.aggregate([s])["si_sdr_all"] == S.FLOOR_DB and S.aggregate([s])["drop"] == 1.0
    assert np.isnan(S.aggregate([s])["si_sdr_found"])


def test_mid_clip_swap_is_not_hidden(two):
    r, mix = two
    h = len(mix) // 2
    e = np.array([np.r_[r[0][:h], r[1][h:]], np.r_[r[1][:h], r[0][h:]]])
    s = S.score(e, r, mix, SR)
    assert all(v["si_sdr"] < 5 for v in s["voices"])
    assert len(s["swaps"]) == 1
    x = s["swaps"][0]
    assert min(abs(x["start"] - 2.0), abs(x["end"] - 2.0)) <= S.SWAP_WIN_S  # 앞이나 뒤 절반
    assert x["end"] - x["start"] == pytest.approx(2.0, abs=S.SWAP_WIN_S)
    assert S.score(r[::-1], r, mix, SR)["swaps"] == []


def test_leak_is_measured_only_while_the_voice_rests():
    r = np.array([tone(220, on=[(0, 2)]), tone(331)])
    mix = r.sum(0)
    e = np.array([r[0] + 0.1 * r[1], r[1]])  # 다른 성부가 −20dB로 샌다
    s = S.score(e, r, mix, SR)
    assert s["voices"][0]["leak_db"] == pytest.approx(-20, abs=0.3) and s["voices"][1]["leak_db"] is None
    assert S.score(r, r, mix, SR)["voices"][0]["leak_db"] < -100


def test_dropped_singing_is_counted():
    r = np.array([tone(220), tone(331)])
    e = r.copy()
    e[0][: SR] = 0
    s = S.score(e, r, r.sum(0), SR)
    assert s["voices"][0]["drop_n"] == 50 and s["voices"][0]["drop_d"] == 200 and s["voices"][1]["drop_n"] == 0


def test_extra_copy_solo_and_silence(two):
    r, mix = two
    s = S.score(np.array([r[0], r[1], 0.3 * r[1]]), r, mix, SR)
    assert (s["extra"], s["copies"]) == (1, 1) and s["voices"][1]["slot"] in (1, 2)
    solo = S.score(np.array([r[0], np.zeros(len(mix))]), r[:1], r[0], SR)
    assert solo["solo"] and solo["voices"][0]["gain"] is None and solo["extra"] == 0
    quiet = S.score(np.zeros((5, len(mix))), np.zeros((0, len(mix))), 1e-3 * np.random.default_rng(0).standard_normal(len(mix)), SR)
    assert (quiet["refs"], quiet["missed"], quiet["extra"]) == (0, 0, 0)
    fake = S.score(r[:1], np.zeros((0, len(mix))), r[0], SR)
    assert fake["extra"] == 1


def test_tiny_reference_is_excluded_and_reported(two):
    r, mix = two
    s = S.score(r, np.array([r[0], r[1], 1e-4 * r[0]]), mix, SR)
    assert s["excluded"] == 1 and len(s["voices"]) == 2


def test_click_at_a_join_and_length_mismatch(two):
    r, mix = two
    e = r.copy()
    e[0][SR:] += 0.2
    s = S.score(e, r, mix, SR, joints=[SR])
    assert [c["slot"] for c in s["clicks"]] == [0] and s["joints"] == 2
    assert S.score(r, r, mix, SR, joints=[SR])["clicks"] == []
    with pytest.raises(ValueError):
        S.score(r[:, :-1], r, mix, SR)
    with pytest.raises(ValueError):
        S.score(np.full((1, len(mix)), np.nan), r, mix, SR)


def test_interval_resamples_songs_not_voices(two):
    r, mix = two
    one = S.score(r, r, mix, SR)
    assert all(np.isnan(S.interval([[one]])))
    lo, hi = S.interval([[one], [one], [one]])
    assert lo == hi
