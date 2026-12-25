"""연결 경고 채점기 (v0.7.4.5 인수 시험 T17, 자료가 겹치지 않는지는 T22)."""

import numpy as np
import pytest

from amp.devtools import harmony_link_eval as L

T = 1000
HI, LO = 440.0, 330.0


def flat(hz):
    return np.full(T, hz)


def swapped(at, back=None):
    """at초부터 두 줄이 뒤바뀐 추정 결과. back이 있으면 그때 되돌아온다."""
    a, b = flat(HI), flat(LO)
    k, m = int(at * 100), T if back is None else int(back * 100)
    a[k:m], b[k:m] = LO, HI
    return [a, b]


REFS = [flat(HI), flat(LO)]


def warn(at, pair=(0, 1), sure=True, start=None, end=None):
    return L.Warn(at, at - 0.05 if start is None else start, at + 0.05 if end is None else end, pair, sure)


def run(est, *ws):
    return L.score(REFS, est, list(ws), T)


def test_a_swap_is_one_event_with_the_pair_that_followed_it():
    swaps, moves = L.events(REFS, swapped(4.0), T)
    assert [(e["est"], e["at"], e["before"]) for e in swaps] == [((0, 1), 400, 399)]
    assert not moves
    assert len(L.events(REFS, swapped(4.0, 7.0), T)[0]) == 2  # 바뀌었다가 돌아온 것은 두 사건


def test_whole_renumbering_is_not_an_event():
    est = REFS[::-1]
    r = run(est)
    assert r["truth"] == 0 and r["fn"] == 0 and r["normal_s"] == pytest.approx(T / 100)


def test_the_right_warning_counts_once():
    r = run(swapped(4.0), warn(4.1))
    assert (r["tp"], r["fp"], r["fn"]) == (1, 0, 0)
    r = run(swapped(4.0), warn(4.1), warn(3.95), warn(4.2))  # 같은 사건에 붙은 나머지는 오경고
    assert (r["tp"], r["fp"], r["fn"]) == (1, 2, 0)
    assert r["calm_fp"] == 0  # 사건 바로 옆이라 정상 구간의 오경고는 아니다


def test_one_warning_cannot_hit_two_events():
    est = swapped(4.0, 4.3)
    r = run(est, warn(4.15, start=0.0, end=10.0))
    assert r["truth"] == 2 and (r["tp"], r["fn"]) == (1, 1)
    assert r["covered_s"] == pytest.approx(T / 100)  # 긴 경고는 덮는 시간으로 드러난다


def test_time_and_pair_must_match():
    assert run(swapped(4.0), warn(4.25))["tp"] == 1
    assert run(swapped(4.0), warn(4.27))["tp"] == 0
    three = [*swapped(4.0), flat(220.0)]
    r = L.score([*REFS, flat(220.0)], three, [warn(4.0, (0, 2))], T)
    assert (r["tp"], r["fp"], r["fn"]) == (0, 1, 1)


def test_false_alarms_are_counted_per_normal_minute():
    r = run(REFS, warn(2.0), warn(6.0, sure=False))
    a = L.aggregate([r])
    assert a["fp"] == 2 and a["sure_fp"] == 1
    assert a["false_per_min"] == pytest.approx(12.0) and a["sure_false_per_min"] == pytest.approx(6.0)
    assert a["precision"] == 0 and a["recall"] is None and a["f1"] is None
    assert L.verdict(a).startswith("산출 불가")


def test_a_detour_through_a_third_voice_still_ends_as_a_swap():
    a, b, c = flat(HI), flat(LO), np.full(T, np.nan)
    b[400:450], c[400:450] = np.nan, LO  # 잠깐 셋째 성부가 아래를 맡고
    a[450:], b[450:] = LO, HI  # 돌아왔을 때는 뒤바뀌어 있다
    swaps, moves = L.events(REFS, [a, b, c], T)
    assert [(e["est"], e["before"], e["at"]) for e in swaps] == [((0, 1), 399, 450)]
    assert len(moves) == 1  # 셋째 성부로 넘어간 것


def test_short_touches_and_unison_are_not_states():
    est = swapped(4.0, 4.08)
    assert L.events(REFS, est, T) == ([], [])
    same = [flat(HI), flat(HI)]
    assert L.events(same, same, T) == ([], [])


def test_goal_needs_all_three():
    row = run(swapped(4.0), warn(4.0))
    assert L.verdict(L.aggregate([row])) == "달성"
    assert "정밀도" in L.verdict(L.aggregate([row, run(REFS, warn(5.0))]))


def test_the_two_splits_share_no_audio_or_melody():
    kinds = ("합류", "독창")
    d = [L.digest(L.make(k, s, v)) for s in L.SEED for k in kinds for v in range(2)]
    assert len({x["audio"] for x in d}) == len({x["notes"] for x in d}) == len(d)
    assert L.digest(L.make("합류", "dev", 0)) == d[0]  # 다시 만들어도 같다


def test_new_sets_do_not_reuse_the_old_ones():
    """T22: 새 자료는 v0.7.4~v0.7.4.4에서 쓴 자료와 소리·음표·선율이 겹치지 않는다 (종류마다 하나씩. 전체 대조는 docs/eval_v0745/overlap.txt)."""
    from amp.devtools import harmony_eval as H
    from amp.devtools import harmony_track_eval as TE

    new = [L.make(k, "dev", 0) for k in ("이웃음 만남", "네 성부")]
    old = [H.make_case(k, "final", 0) for k in H.KINDS[:4]] + [TE._case(k, "check", 0) for k in ("계단 교차", "네 성부")]
    got, = L.overlaps({"새": new, "옛": old})
    assert (got["audio"], got["notes"], got["lines"]) == (0, 0, 0)
    same, = L.overlaps({"새": new, "다시": [L.make("네 성부", "dev", 0)]})
    assert same["audio"] == same["notes"] == 1 and same["lines"] >= 1  # 겹치면 실제로 잡아낸다
