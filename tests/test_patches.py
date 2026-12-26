"""T51~T53: 30초 경계의 국소 보정 (v0.7.5.2). 모델 없이 '혼합음 × 마스크'로 만든 가짜 S0를 쓴다. 실제 가중치의 결과는 docs/eval_v0752에 있다."""

import numpy as np
import pytest

from amp.devtools import voice_join_eval as JE
from amp.devtools import voice_sep_score as SC
from amp.engine.harmony import patches as P

SR = 44100
AT = SR + 37


def tone(f: float, n: int, sr: int, ph: float = 0.0, k: int = 8) -> np.ndarray:
    t = np.arange(n) / sr
    return sum(np.sin(2 * np.pi * f * h * t + ph * h) / h for h in range(1, k)) * 0.1


def comb(x: np.ndarray, sr: int, *parts) -> np.ndarray:
    """배음 자리에 마스크를 씌운다. parts: (기본음, 크기)."""
    f = np.fft.rfftfreq(len(x), 1 / sr)
    g = sum(a * np.exp(-0.5 * ((f - f0 * np.maximum(1, np.round(f / f0))) / 15) ** 2) for f0, a in parts)
    return np.fft.irfft(np.fft.rfft(x) * g, len(x))


def scene(sr: int = SR, n: int | None = None, at: int | None = None, left=((220, 0.95),), right=((220, 0.5), (330, 0.2))):
    """(S0 (5, n), 혼합음, 경계). 슬롯 0은 경계에서 마스크가 바뀌고 슬롯 1은 나머지다. 튐이 가장 큰 자리에 경계를 둔다."""
    n = n or 2 * sr
    mix = (tone(220, n, sr) + tone(330, n, sr, 1.0) + 1e-4 * np.random.default_rng(1).standard_normal(n)).astype(np.float32)
    a, b = comb(mix, sr, *left), comb(mix, sr, *right)
    m = at or n // 2
    at = m - 200 + int(np.argmax(np.abs(a - b)[m - 200: m + 200]))
    s0 = np.zeros((5, n), np.float32)
    s0[0] = np.r_[a[:at], b[at:]]
    s0[1] = mix - s0[0]
    return s0, mix, at


def fixed(s0, mix, at, st=P.Setting(widths=(220,)), sr=SR, **k):
    s0.setflags(write=False)
    ps, log = P.repair(s0, mix, [at] if np.isscalar(at) else at, sr, st, **k)
    return P.applied(s0, ps), ps, [r for r in log if r["state"] != P.CLEAN]


def test_the_detectors_are_the_ones_frozen_in_0_7_5_1():
    s0, mix, at = scene()
    for x in (*s0, mix):
        for t in (at - 300, at, at + 1, 1, len(mix) - 1):
            assert P.click(x, t, SR) == SC.click(x, t, SR)
    assert (P.CLICK_RATIO, P.CLICK_DB) == (SC.CLICK_RATIO, SC.CLICK_DB)
    a = np.random.default_rng(0).standard_normal((1, 4000)) * 0.1  # 역상인 두 조각을 섞으면 두 판정기가 같은 자리를 잡는다
    g = P._ramp(0, 4000, 1000, 3000)
    p = P.Patch(0, 2000, 0, (a[0] * (1 - 2 * g)).astype(np.float32), a[0], -a[0], ((1000, 3000),))
    old = JE.holes([{"from": 1000, "to": 3000, "overlap": [0, 4000]}], [{"before": a, "after": -a}], p.y[None])
    got = P.holes(p, SR)
    assert old and {h["at"] for h in old} <= {t for t, _d in got} | {t for h, _d in got for t in range(h - 44, h + 45)}


def test_l1_removes_the_click_without_a_model():
    s0, mix, at = scene()
    assert P.click(s0[0], at, SR) >= 3
    calls = []
    est, ps, log = fixed(s0, mix, at, aux=calls.append)
    assert not calls and [r["state"] for r in log if r["slot"] == 0] == [P.APPLIED]
    assert max(P.click(est[0], t, SR) for t in range(at - 1200, at + 1200)) < 3 and not any(P.holes(p, SR) for p in ps)
    again = fixed(scene()[0], mix, at)[0]
    assert np.array_equal(est, again)  # 같은 입력이면 비트까지 같다


@pytest.mark.parametrize("method", [P.MASK, P.AR, P.STEP])
@pytest.mark.parametrize("sr", [44100, 48000])
def test_samples_outside_the_patch_are_bit_identical(method, sr):
    s0, mix, at = scene(sr)
    was = s0.copy()
    est, ps, _log = fixed(s0, mix, at, P.Setting(method=method, widths=(220,)), sr)
    out = np.ones(est.shape, bool)
    for p in ps:
        assert at - 0.1 * sr <= p.start < at < p.end <= at + 0.1 * sr and p.y.dtype == np.float32
        out[p.slot, p.start:p.end] = False
    assert np.array_equal(est[out], was[out]) and np.array_equal(s0, was) and est.shape == was.shape
    assert method == P.STEP or ps


def test_a_transient_in_the_original_is_left_alone():
    s0, mix, at = scene()
    x = mix.copy()
    x[at:] += np.where(np.arange(len(mix) - at) < 300, 0.6 * np.exp(-np.arange(len(mix) - at) / 60), 0).astype(np.float32)
    s = s0.copy()
    s[0] += x - mix
    assert P.click(x, at, SR) >= 3
    est, ps, log = fixed(s, x, at)
    assert not ps and np.array_equal(est, s) and {r["why"] for r in log} == {P.W_MIX}


def test_silence_on_one_side_and_short_tails():
    s0, mix, at = scene(right=((220, 0.0),))  # 뒤가 이 슬롯에서만 쉰다
    est, ps, _ = fixed(s0, mix, at)
    assert ps and P.click(est[0], at, SR) < 3
    s0, mix, at = scene()
    m, s = mix.copy(), s0.copy()
    m[at + 8:] = 0  # 원본이 경계 바로 뒤에서 쉰다
    s[:, at + 8:] = 0
    for r in fixed(s, m, at)[2]:
        assert r["state"] in (P.APPLIED, P.HELD, P.FAILED)
    for tail in (2, 40, 200, 700, 1500, 3000):  # 마지막 조각이 아주 짧다
        s0, mix, at = scene()
        s, m = s0[:, : at + tail].copy(), mix[: at + tail]
        est, ps, log = fixed(s, m, at)
        assert est.shape == s.shape and np.isfinite(est).all() and all(r["why"] for r in log if r["state"] != P.APPLIED)
        assert not ps or P.click(est[0], at, SR) < 3
    zero = np.zeros((5, SR), np.float32)
    assert fixed(zero, zero[0], SR // 2)[1:] == ([], [])


def aux_of(mix: np.ndarray, at: int, ys, f0s=None) -> P.Aux:
    T = 2 * SR // 256
    return P.Aux(at - SR // 2, np.stack(ys)[:, at - SR // 2: at + SR // 2].astype(np.float32), np.tile(np.array(f0s or [220, 330, 0, 0, 0], float)[:, None], (1, T // 2)),
                 (at - SR // 2 + np.arange(T // 2) * 256) / SR)


def test_l2_reads_one_helper_per_boundary_and_l3_checks_both_sides():
    s0, mix, at = scene(right=((220, 0.5),))
    f0, times = np.tile(np.array([220, 330, 0, 0, 0], float)[:, None], (1, 344)), np.arange(344) * 256 / SR
    zero = np.zeros(len(mix))
    a, b = comb(mix, SR, (220, 0.75)), mix - comb(mix, SR, (220, 0.75))
    calls = []

    def helper(ys, f0s=None):
        def aux(t):
            calls.append(t)
            return aux_of(mix, t, ys, f0s)
        return aux
    k = {"f0": f0, "times": times}
    for m in (P.AUX, P.AUX_CHECKED):  # 보조 조각의 슬롯 순서가 달라도 맞는 것을 쓴다
        calls.clear()
        est, ps, _log = fixed(s0.copy(), mix, at, P.Setting(method=m, widths=(220,)), aux=helper([zero, b, zero, a, zero]), **k)
        assert len(calls) == 1 and [p.slot for p in ps if p.slot == 0] == [0] and P.click(est[0], at, SR) < 3
    half = np.r_[a[:at], b[at:]], np.r_[b[:at], a[at:]]  # 경계에서 두 성부를 바꿔 낸 보조 조각
    st = P.Setting(method=P.AUX_CHECKED, widths=(220,))
    est, ps, log = fixed(s0.copy(), mix, at, st, aux=helper([half[0], half[1], zero, zero, zero]), **k)
    assert not ps and np.array_equal(est, s0) and {r["why"] for r in log} <= {P.W_DIFFER, P.W_WEAK}
    est, ps, log = fixed(s0.copy(), mix, at, st, aux=helper([(a + b) / 2, (a + b) / 2, zero, zero, zero], [220, 220, 0, 0, 0]), times=times,
                         f0=np.tile(np.array([220, 220, 0, 0, 0], float)[:, None], (1, 344)))  # 유니즌: 둘이 똑같다
    assert not ps and {r["why"] for r in log} <= {P.W_DIFFER, P.W_WEAK}
    est, ps, log = fixed(s0.copy(), mix, at, st, aux=helper([-a, b, zero, zero, zero]), **k)  # 슬롯 0만 역상. 멀쩡한 슬롯 1은 고쳐도 된다
    assert all(p.slot != 0 for p in ps) and np.array_equal(est[0], s0[0]) and {r["slot"]: r["state"] for r in log}[0] == P.HELD
    est, ps, log = fixed(s0.copy(), mix, at, st, aux=helper([np.roll(a, 7), b, zero, zero, zero]), **k)  # 7표본 늦다
    assert all(p.slot != 0 for p in ps)


def test_a_patch_with_a_new_flaw_is_thrown_away():
    s0, mix, at = scene()
    good = fixed(s0, mix, at)[1][0]
    lo, hi = good.start, good.end

    def whole(y):
        x = s0[0].copy()
        x[lo:hi] = y
        return x
    from dataclasses import replace

    assert P.judge(good, whole(good.y), s0[0], mix, SR) == ""
    y = good.y.copy()
    y[-30:] += 0.3  # 끝에서 튄다
    assert P.judge(replace(good, y=y), whole(y), s0[0], mix, SR) == P.W_CLICK
    y = good.y.copy()
    c = at - lo
    y[c - 110: c + 110] *= 0.5  # 섞는 자리에서 꺼진다
    assert P.judge(replace(good, y=y), whole(y), s0[0], mix, SR) in (P.W_HOLE, P.W_CLICK)
    n = np.random.default_rng(0).standard_normal(hi - lo) * 0.02 * np.hanning(hi - lo)  # 고음 잡음
    y = (good.y + n).astype(np.float32)
    assert P.judge(replace(good, y=y), whole(y), s0[0], mix, SR) in (P.W_BURST, P.W_CLICK)
    y = good.y.copy()
    y[5] = np.nan
    assert P.judge(replace(good, y=y), whole(y), s0[0], mix, SR) == P.W_CLICK


def test_the_blend_weights_add_up_to_one_and_nothing_is_normalised():
    s0, mix, at = scene()
    p = fixed(s0, mix, at)[1][0]
    d = p.after - p.before
    a, b = p.mixes[0]
    w = (p.y - p.before)[np.abs(d) > 1e-3] / d[np.abs(d) > 1e-3]
    assert -1e-3 < w.min() and w.max() < 1 + 1e-3  # 두 소리의 사이를 벗어나지 않는다
    x = P._ramp(p.start, p.end, a, b)
    assert (x[: a - p.start] == 0).all() and (x[b - p.start:] == 1).all() and (np.diff(x) >= 0).all()
    same = np.sin(np.arange(p.end - p.start) / 30)
    assert np.allclose((1 - x) * same + x * same, same)


@pytest.mark.parametrize("bad", [{"method": "?"}, {"widths": ()}, {"widths": (4097,)}, {"reach": 0}, {"reach": 4411}])
def test_settings_outside_the_limits_are_refused(bad):
    with pytest.raises(ValueError):
        P.Setting(**bad)
