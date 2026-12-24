"""성부가 만나는 자리의 두 경로 비교 (v0.7.4.3, harmonic_v3)."""

import numpy as np
import pytest

from amp.devtools import harmony_eval as H
from amp.devtools import harmony_track_eval as T
from amp.engine.harmony import analysis as HA
from amp.engine.harmony import backends as BK
from amp.engine.harmony import paths as PA
from amp.engine.harmony import run as HR
from amp.engine.harmony import tracking as TR


def tracked(*cents):
    f = np.array([TR._hz(np.asarray(c, float)) for c in cents])
    return TR.Tracked(f, np.where(np.isfinite(f), 0.8, 0.0).astype(np.float32), np.zeros(f.shape, np.uint8), [], [], {"estimated_voices": len(f)})


def glide(a, b, n=300, t0=140, t1=162):
    t = np.arange(n)
    return a + (b - a) * np.clip((t - t0) / (t1 - t0), 0, 1)


@pytest.fixture(scope="module")
def pair():
    c = T.cases("dev", ["계단 교차"])[1]
    return c, *(HA.analyze_array(c.y, T.SR, HA.HarmonySettings(backend=b, max_voices=c.max_voices)) for b in ("harmonic_v2", "harmonic_v3"))


def test_default_backend_and_its_cache_key_are_unchanged():
    assert BK.DEFAULT == "harmonic_v2" == HA.HarmonySettings().backend
    assert set(HR.versions("harmonic_v2")) == {"backend", "candidates", "tracking", "analysis", "notes"} == set(HR.versions("harmonic_v1"))
    assert HR.versions("harmonic_v3")["paths"] == PA.VERSION and "실험" in BK.get("harmonic_v3").name


def test_only_the_owner_of_each_pitch_changes(pair):
    c, a, b = pair
    A, B = (np.array([v.f0_hz for v in r.voices]) for r in (a, b))
    assert A.shape == B.shape and not np.array_equal(A, B, equal_nan=True)
    np.testing.assert_array_equal(np.sort(A, axis=0), np.sort(B, axis=0))


def test_step_crossing_is_followed_and_reported(pair):
    c, a, b = pair
    acc = [T.score(T.Out([v.f0_hz for v in r.voices], [v.flags for v in r.voices], [[(n.start, n.end, n.pitch) for n in v.notes] for v in r.voices], []), c) for r in (a, b)]
    assert acc[0]["meet"]["cross"][1] == 1 and acc[1]["meet"]["cross"] == [1, 0, 0]
    it = next(i for i in b.items if i.get("path", {}).get("chosen") == "swap")
    m = c.meets[0]
    assert it["kind"] == "crossing" and len(it["voice_ids"]) == 2 and m["w0"] / 100 <= it["start"] < it["end"] <= m["w1"] / 100
    assert not any("path" in i for i in a.items)


def test_known_failing_shapes_stay_as_they_are():
    """비브라토, 가까이 왔다가 돌아감: v2가 맞게 이은 자리를 뒤집지 않는다."""
    for c in [H.make_case("비브라토", "dev", v) for v in range(H.VARIANTS["dev"])] + T.cases("dev", ["되돌아감"]):
        a, b = (HA.analyze_array(c.y, T.SR, HA.HarmonySettings(backend=k, max_voices=c.max_voices)) for k in ("harmonic_v2", "harmonic_v3"))
        for x, y in zip(a.voices, b.voices):
            np.testing.assert_array_equal(x.f0_hz, y.f0_hz)


def test_glide_through_another_voice_is_compared_by_direction():
    x, y = glide(6400, 7100), glide(7100, 6400)
    up, down = np.where(np.arange(300) < 151, x, y), np.where(np.arange(300) < 151, y, x)  # v2처럼 아래 선은 늘 아래에 남는다
    ev = PA.glide_events(TR._cents(tracked(up, down).f0_hz))
    assert [e.swap for e in ev] == [True] and abs(ev[0].frame - 151) <= 3
    out, line = PA.apply(tracked(up, down), ev)
    c = TR._cents(out.f0_hz)
    assert np.abs(np.diff(c[0])).max() < 120 and np.abs(np.diff(c[1])).max() < 120 and set(line[:, -1]) == {0, 1}
    assert PA.glide_events(TR._cents(tracked(x, y).f0_hz)) == []  # 이미 맞게 이었으면 비교할 것이 없다


def test_leaps_and_vibrato_are_not_glides():
    t = np.arange(300)
    leap = np.where(t < 150, 6000.0, 7200.0), np.where(t < 150, 7600.0, 6400.0)
    vib = 7000 + 100 * np.sin(2 * np.pi * 5.5 * t / 100), 6700 + 100 * np.sin(2 * np.pi * 6.1 * t / 100)
    for a, b in (leap, vib):
        assert not any(e.swap for e in PA.glide_events(TR._cents(tracked(a, b).f0_hz)))


def test_a_merge_is_never_swapped_but_left_for_review():
    t = np.arange(400)
    a = np.where(t < 150, 6700.0, np.where(t < 230, 6500.0, 6700.0))
    b = np.where(t < 150, 6300.0, np.where(t < 230, np.nan, 6300.0))  # 합친 동안 한 선은 비어 있다
    b[140:150], b[230:240] = 6420.0, 6420.0
    ev = PA.merge_events(TR._cents(tracked(a, b).f0_hz))
    assert len(ev) == 1 and not ev[0].swap and ev[0].review and ev[0].frame <= 150 and ev[0].end >= 230
    out, line = PA.apply(tracked(a, b), ev)
    np.testing.assert_array_equal(line, np.tile([[0], [1]], (1, 400)))
    assert (out.flags[0] & TR.AMBIGUOUS).any() and not (out.flags & TR.CROSSING).any()
    it = PA.items(ev, line, {0: "a", 1: "b"}, 0, 400, 1000, 100.0)
    assert it[0]["kind"] == "ambiguous" and it[0]["text"].startswith("두 성부가 00:1") and it[0]["voice_ids"] == ["a", "b"]


def test_swaps_follow_lines_not_voice_numbers():
    """세 선이 차례로 엇갈리면 두 번째 교환은 지금 그 선을 따라가는 성부에 적용한다."""
    tr = tracked(np.full(300, 6000.0), np.full(300, 6200.0), np.full(300, 6400.0))
    ev = [PA.Event(100, 0, 1, PA.FLAT, 9.0), PA.Event(200, 1, 2, PA.FLAT, 9.0)]
    out, line = PA.apply(tr, ev)
    assert line[:, 50].tolist() == [0, 1, 2] and line[:, 150].tolist() == [1, 0, 2] and line[:, 250].tolist() == [2, 0, 1]
    np.testing.assert_allclose(TR._cents(out.f0_hz)[0, [50, 150, 250]], [6000, 6200, 6400], atol=1e-3)
    assert out.info["paths"]["swapped"] == 2


def test_nothing_to_compare():
    assert PA.compare(tracked(np.full(200, 6000.0)), np.zeros(32000, np.float32)) == []
    e = PA.Event(10, 0, 1, PA.FLAT, PA.SWAP[PA.FLAT] - 0.01)
    assert not e.swap and e.review and not PA.Event(10, 0, 1, PA.FLAT, 0.0).review  # 같거나 작은 차이는 그대로
