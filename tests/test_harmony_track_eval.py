"""성부 추적 새 평가의 채점기 검사 (v0.7.4.3). 추정 대신 정답을 넣어, 바꾼 만큼만 깎이는지 본다."""

import numpy as np
import pytest

from amp.devtools import harmony_track_eval as T
from amp.engine.harmony import tracking as TR


@pytest.fixture(scope="module")
def case():
    return T.cases("dev", ["세 성부 교차"])[0]


def truth(c, order=None):
    k = list(order or range(len(c.refs)))
    zero = np.zeros(len(c.refs[0]), int)
    return T.Out([c.refs[i].copy() for i in k], [zero.copy() for _ in k], [[(a, b, p) for a, b, p in c.notes[i]] for i in k])


def test_whole_permutation_scores_the_same(case):
    a, b = T.score(truth(case), case), T.score(truth(case, (2, 0, 1)), case)
    a.pop("cents"), b.pop("cents")
    assert a == b and a["acc_n"] == a["acc_d"] and a["switches"] == 0
    assert a["meet"]["cross"] == [1, 0, 0] and a["win"]["cross"][0] == a["win"]["cross"][1] > 100


def test_swapping_halfway_is_penalised_but_pitch_is_not(case):
    o = truth(case)
    m = next(m for m in case.meets if m["kind"] == "cross")
    t = (m["start"] + m["end"]) // 2
    x, y = o.f0[m["a"]], o.f0[m["b"]]
    x[t:], y[t:] = y[t:].copy(), x[t:].copy()
    r = T.score(o, case)
    assert r["fp"] == r["fn"] == 0 and r["meet"]["cross"] == [0, 1, 0] and r["switches"] == 2
    assert r["acc_n"] < 0.9 * r["acc_d"] and r["win"]["cross"][0] < 0.7 * r["win"]["cross"][1]


def test_one_estimate_never_counts_for_two_references():
    c = T.cases("dev", ["지속 유니즌"])[0]
    o = truth(c)
    r = T.score(T.Out(o.f0[:1], o.flags[:1], o.notes[:1]), c)
    assert r["tp"] == int(np.isfinite(c.refs[0]).sum()) and r["fn"] == int(np.isfinite(c.refs[1]).sum())


def test_unison_marks_solo_warnings_and_octaves():
    c = T.cases("dev", ["지속 유니즌"])[0]
    o = truth(c)
    o.flags[0][np.isfinite(c.refs[0])] = TR.UNISON
    r = T.aggregate([T.score(o, c)])
    assert r["unison_recall"] > 0.95 and r["unison_precision"] > 0.95
    solo = T.cases("dev", ["독창"])[0]
    o = truth(solo)
    assert T.aggregate([T.score(o, solo)])["solo_warned"] == "0/1"
    o.items = ({"kind": "unison", "start": 1.0, "end": 2.0},)
    r = T.aggregate([T.score(o, solo)])
    assert r["solo_warned"] == "1/1" and r["unison_precision"] == 0.0
    ghost = truth(solo)
    ghost.f0.append(ghost.f0[0] * 2)
    ghost.flags.append(ghost.flags[0])
    ghost.notes.append([])
    assert T.aggregate([T.score(ghost, solo)])["octave_false"] == 1.0
    two = T.cases("dev", ["조용한 옥타브"])[0]
    o = truth(two)
    assert T.aggregate([T.score(T.Out(o.f0[:1], o.flags[:1], o.notes[:1]), two)])["octave_missed"] == 1.0


def test_silence_counts_everything_found_as_wrong():
    c = T.cases("dev", ["무음"])[0]
    f = np.full(601, np.nan)
    f[100:200] = 220.0
    r = T.score(T.Out([f], [np.zeros(601, int)], [[(1.0, 2.0, 57)]]), c)
    assert (r["tp"], r["fp"], r["fn"], r["n_est"], r["voices_ref"]) == (0, 100, 0, 1, 0)


def test_cases_are_fixed_and_the_two_splits_differ():
    a, b = T.cases("dev", ["계단 교차"])[0], T.cases("dev", ["계단 교차"])[0]
    assert np.array_equal(a.y, b.y) and a.meets == b.meets and [m["kind"] for m in a.meets] == ["cross"]
    c = T.cases("check", ["계단 교차"])[0]
    assert len(a.y) == len(c.y) and not np.array_equal(a.y, c.y) and a.notes != c.notes
    for kind in ("되돌아감", "합류 후 분기"):
        assert all([m["kind"] for m in x.meets] == ["back"] for x in T.cases("dev", [kind]))
