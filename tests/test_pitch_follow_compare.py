"""scripts/pitch_follow_compare.py: 합성한 노래가 원곡 보컬의 피치 곡선을 따랐는지 가린다 (VOX Factory 6차)."""

import importlib.util
import pathlib
import sys

import numpy as np
import pytest
import soundfile as sf

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "pitch_follow_compare.py"
FR = 100  # 곡선 프레임/초


def _load():
    spec = importlib.util.spec_from_file_location("pitch_follow_compare", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclass가 모듈을 찾는다
    spec.loader.exec_module(mod)
    return mod


P = _load()


def _curves(dur=10.0, seed=1):
    """(음표 계단, 원곡 같은 곡선, 같은 음표에 제 비브라토를 넣은 곡선). 무성은 nan."""
    rng = np.random.default_rng(seed)
    n = int(dur * FR)
    step = np.full(n, np.nan)
    ref = np.full(n, np.nan)
    own = np.full(n, np.nan)
    t = 0.5
    while t < dur - 1:
        d = float(rng.choice([0.3, 0.5, 0.8]))
        a, b, p = int(t * FR), int(min(t + d, dur - 0.5) * FR), int(rng.integers(57, 70))
        k = np.arange(b - a) / FR
        step[a:b] = p
        ref[a:b] = (p - 0.8 * np.exp(-k / 0.06)
                    + 0.4 * np.clip((k - 0.2) / 0.2, 0, 1) * np.sin(2 * np.pi * rng.uniform(5, 6.5) * k + rng.uniform(0, 6)))
        own[a:b] = p + 0.35 * np.clip((k - 0.25) / 0.2, 0, 1) * np.sin(2 * np.pi * 6.0 * k)
        t += d + (0.4 if rng.random() < 0.15 else 0.0)
    ref[np.isfinite(ref)] += np.convolve(rng.normal(0, 0.15, n), np.ones(8) / 8, mode="same")[np.isfinite(ref)]
    return step, ref, own


def _render(curve, delay_s=0.0, seed=0):
    """곡선대로 부르는 배음 소리. delay_s만큼 앞에 무음."""
    sr = P.SR
    m = int(len(curve) / FR * sr)
    x = np.arange(m) * FR / sr
    c = np.interp(x, np.arange(len(curve)), np.nan_to_num(curve, nan=0.0))
    on = np.interp(x, np.arange(len(curve)), np.isfinite(curve).astype(float)) > 0.5
    ph = 2 * np.pi * np.cumsum(440 * 2 ** ((c - 69) / 12)) / sr
    y = sum(0.8 ** h * np.sin((h + 1) * ph) for h in range(8)) * on
    y = 0.2 * y * np.convolve(on.astype(float), np.ones(160) / 160, mode="same")
    y = y + np.random.default_rng(seed).normal(0, 0.002, m)
    return np.concatenate([np.zeros(int(delay_s * sr)), y]).astype(np.float32)


@pytest.fixture(scope="module")
def tracks():
    step, ref, own = _curves()
    return {
        "ref": P.track(_render(ref)),
        "follow": P.track(_render(ref, 1.4, seed=2)),
        "own_vibrato": P.track(_render(own, 1.4, seed=3)),
        "flat": P.track(_render(step, 1.4, seed=4)),
        "octave": P.track(_render(ref + 12, 0.7, seed=5)),
    }


def _all_lags(seconds=8.0):
    k = round(seconds / P.HOP * P.SR)
    return range(-k, k + 1)


def test_follower_found_with_delay(tracks):
    r = P.compare(tracks["ref"], tracks["follow"], _all_lags())
    assert r.lag_auto and abs(r.lag_s - 1.4) <= 0.02
    assert r.octave == 0 and r.median_cents < 10 and r.within50 > 0.95
    assert r.detail_corr > 0.9
    assert r.verdict() == "원곡 피치 곡선을 따라 부름"


@pytest.mark.parametrize("name", ["own_vibrato", "flat"])
def test_notes_only_singers_are_told_apart(tracks, name):
    r = P.compare(tracks["ref"], tracks[name], _all_lags())
    assert abs(r.lag_s - 1.4) <= 0.02  # 음표 높이만 맞아도 시간은 맞춘다
    assert r.within100 > 0.95  # 음높이는 대체로 맞는다
    assert r.detail_corr < 0.25  # 잔떨림은 원곡과 따로 논다
    assert r.verdict().startswith("음표 높이만")


def test_octave_difference_reported_and_removed(tracks):
    r = P.compare(tracks["ref"], tracks["octave"], _all_lags())
    assert abs(r.lag_s - 0.7) <= 0.02
    assert r.octave == 1 and r.median_cents < 10
    assert r.verdict() == "원곡 피치 곡선을 따라 부름"


def test_fixed_lag_is_used_as_given(tracks):
    k = round(1.0 / P.HOP * P.SR)  # 실제 1.4초인데 1.0초로 지정
    r = P.compare(tracks["ref"], tracks["follow"], range(k, k + 1))
    assert not r.lag_auto and abs(r.lag_s - 1.0) < 1e-9
    assert r.within50 < 0.6  # 어긋난 지연으로 보면 맞지 않는다


def test_too_little_overlap_is_not_judged():
    ref = P.Track(np.full(50, 60.0), 0.01)
    syn = P.Track(np.full(50, 60.0), 0.01)
    r = P.compare(ref, syn, range(1))
    assert r.verdict().startswith("판정 못 함")


def test_aligned_shifts_and_pads():
    x = np.arange(5.0)
    assert np.array_equal(P.aligned(x, 2, 4)[:3], [2, 3, 4]) and np.isnan(P.aligned(x, 2, 4)[3])
    out = P.aligned(x, -2, 4)
    assert np.isnan(out[:2]).all() and np.array_equal(out[2:], [0, 1])
    assert np.isnan(P.aligned(x, 9, 3)).all()


def test_detail_keeps_vibrato_drops_steps():
    hop = 0.01
    k = np.arange(200) * hop
    steps = np.where(k < 1.0, 60.0, 64.0)
    vib = steps + 0.4 * np.sin(2 * np.pi * 6 * k)
    assert np.nanmax(np.abs(P.detail(steps, hop))) < 1e-9  # 음 바뀜은 남지 않는다
    assert np.nanstd(P.detail(vib, hop)) > 0.2  # 비브라토는 남는다


def test_cli_compare_excerpt_and_unreadable(tmp_path, capsys):
    _step, ref, _own = _curves(dur=8.0, seed=7)
    sf.write(tmp_path / "vocals.wav", _render(ref), P.SR)
    sf.write(tmp_path / "synth.wav", _render(ref, 1.4, seed=8), P.SR)
    vocals, synth = str(tmp_path / "vocals.wav"), str(tmp_path / "synth.wav")

    assert P.main(["compare", vocals, synth, "--start", "2", "--dur", "5", "--max-lag", "3",
                   "--csv", str(tmp_path / "c.csv")]) == 0
    out = capsys.readouterr().out
    assert "지연 +1.40초 (자동)" in out and "판정: 원곡 피치 곡선을 따라 부름" in out
    assert (tmp_path / "c.csv").read_text(encoding="utf-8").startswith("time_s,ref_midi,syn_midi")

    assert P.main(["compare", vocals, synth, "--offset", "1.4"]) == 0
    assert "지연 +1.40초 (지정)" in capsys.readouterr().out

    ex = str(tmp_path / "ex.wav")
    assert P.main(["excerpt", vocals, ex, "--start", "2", "--dur", "3"]) == 0
    assert abs(sf.info(ex).duration - 3.0) < 1e-3
    capsys.readouterr()
    assert P.main(["compare", ex, synth]) == 0  # 발췌본을 원곡으로: 합성은 2 + 1.4초 늦다
    assert "지연 +3.40초 (자동)" in capsys.readouterr().out

    assert P.main(["compare", vocals, str(tmp_path / "none.wav")]) == 1
    assert "읽지 못함" in capsys.readouterr().out
    assert P.main(["compare", str(tmp_path / "none.wav"), synth]) == 1
    assert "원곡 보컬을 읽지 못함" in capsys.readouterr().out
