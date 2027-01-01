"""보컬 리버브 제거 (실험): 모델 확인, 남은 소리 지우기, 길이·시작, 작업 명령.

실제 가중치는 쓰지 않는다. 무작위 가중치의 작은 모델로 경로와 시간축만 본다. 소리가 나아지는지는 이 시험의 범위가 아니다.
"""

import json
import os
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf

from amp.engine.dsp import dereverb as D
from amp.engine.dsp import roformer as R

SR = 44100


def tone(spans, total, freqs=(220.0, 1500.0, 3000.0, 6000.0), amp=0.1):
    """대역마다 소리가 하나씩 있는 음."""
    t = np.arange(int(total * SR)) / SR
    y = np.zeros_like(t)
    for a, b in spans:
        on = (t >= a) & (t < b)
        y[on] += sum(amp * np.sin(2 * np.pi * f * t[on]) for f in freqs)
    return np.stack([y, y]).astype(np.float32)


def ckpt(path, **kw):
    torch = pytest.importorskip("torch")
    pytest.importorskip("librosa")
    torch.manual_seed(0)
    m = R.build_model(R.RoformerConfig(**{**dict(dim=16, depth=1, num_bands=16, heads=2, dim_head=8, mlp_expansion_factor=1, mask_estimator_depth=1, ff_mult=2), **kw}))
    torch.save(m.state_dict(), str(path))
    return str(path)


def config(path, target="noreverb", names=("noreverb", "reverb")):
    path.write_text("model:\n  dim: 16\n  depth: 1\n  num_bands: 16\ntraining:\n  instruments:\n"
                    + "".join(f"  - {n}\n" for n in names) + f"  target_instrument: {target}\ninference:\n  num_overlap: 2\n  chunk_size: 44100\n", encoding="utf-8")
    return str(path)


# --- 뒤에 남은 소리 ------------------------------------------------------------------------


def test_only_a_long_leftover_is_found_and_its_first_tail_is_kept():
    before = tone([(0.5, 2.0), (2.0, 4.0), (4.5, 5.5)], 6.0)
    after = before.copy()
    after[:, int(2.0 * SR):int(4.0 * SR)] *= 10 ** (-12 / 20)  # 모델이 12dB 줄였지만 남은 소리
    (a, b), = D.leftovers(before, after)
    assert 2.1 <= a <= 2.25 and 3.9 <= b <= 4.1  # 150ms로 부드럽게 해서 끝이 0.1초까지 번진다


@pytest.mark.parametrize("length,drop", [(0.2, -12), (2.0, -4)])
def test_short_or_slightly_reduced_sound_is_left_alone(length, drop):
    before = tone([(0.5, 5.5)], 6.0)
    after = before.copy()
    after[:, int(2.0 * SR):int((2.0 + length) * SR)] *= 10 ** (drop / 20)
    assert D.leftovers(before, after) == [] and D.leftovers(before, before) == []


def test_a_voice_left_in_one_band_keeps_the_moment():
    """다른 대역이 크게 줄어도 한 대역의 목소리가 남아 있으면 그 순간은 지우지 않는다."""
    low, high = tone([(0.5, 5.5)], 6.0, (220.0,)), tone([(0.5, 5.5)], 6.0, (1500.0, 3000.0, 6000.0))
    assert D.leftovers(low + high, low + high * 0.05) == []


def test_clean_mutes_the_leftover_but_nothing_else(monkeypatch):
    x = tone([(0.5, 4.0), (4.5, 5.5)], 6.0).T
    y = x.copy()
    y[int(2.0 * SR):int(4.0 * SR)] *= 0.2
    monkeypatch.setattr(D, "dry_vocals", lambda wav, *a: (y.T.copy(), {}))
    out, info = D.clean(x, SR, "m.ckpt", "c.yaml")
    (a, b), = info["silenced"]
    i, j = int(a * SR), int(b * SR)
    assert out.shape == x.shape and not out[i + 2000:j - 2000].any()
    assert np.array_equal(out[:i], y[:i]) and np.array_equal(out[j:], y[j:])
    kept, info = D.clean(x, SR, "m.ckpt", "c.yaml", tidy=False)
    assert np.array_equal(kept, y) and info["silenced"] == []
    masked, _ = D.clean(x, SR, "m.ckpt", "c.yaml", no_vocal=[(1.0, 1.5)])  # 사용자가 정한 보컬 없는 구간
    assert not masked[int(1.05 * SR):int(1.45 * SR)].any() and np.array_equal(masked[:SR], y[:SR])


def test_an_empty_vocal_is_refused_before_loading_the_model():
    with pytest.raises(R.RoformerError) as e:
        D.clean(np.zeros((SR, 2), np.float32), SR, "없는 파일.ckpt")
    assert e.value.code == "no_vocal"


# --- 모델 확인 -----------------------------------------------------------------------------


def test_config_next_to_the_checkpoint_is_found_by_name(tmp_path):
    for n in ("dereverb_x.yaml", "dereverb_x_mono.yaml", "other.yaml"):
        (tmp_path / n).write_text("")
    assert os.path.basename(D.find_config(str(tmp_path / "dereverb_x_sdr_19.17.ckpt"))) == "dereverb_x.yaml"
    assert os.path.basename(D.find_config(str(tmp_path / "dereverb_x_mono_sdr_20.4.ckpt"))) == "dereverb_x_mono.yaml"
    assert D.find_config(str(tmp_path / "vocals.ckpt")) == "" and D.find_config(str(tmp_path / "없음" / "a.ckpt")) == ""


def test_outputs_are_checked_by_config_then_by_known_file_or_name():
    assert D.check_outputs("a.ckpt", "a.yaml", ["NoReverb"], "") == ["noreverb"]
    assert D.check_outputs("a.ckpt", "a.yaml", ["reverb"], "") == ["reverb"]
    assert D.check_outputs("model.ckpt", "", ["vocals"], next(iter(D.KNOWN)) + "0" * 48) == ["noreverb"]
    assert D.check_outputs("DeReverb_v2.ckpt", "", ["vocals"], "") == ["noreverb"]
    for args in (("dereverb.ckpt", "a.yaml", ["vocals"], ""), ("MelBandRoformer.ckpt", "", ["vocals"], ""), ("dereverb.ckpt", "", ["a", "b"], "")):
        with pytest.raises(R.RoformerError) as e:
            D.check_outputs(*args)
        assert e.value.code == "model_config"


def test_a_vocal_separation_model_stops_before_the_long_calculation(tmp_path, monkeypatch):
    path = ckpt(tmp_path / "MelBandRoformer.ckpt")
    monkeypatch.setattr(R, "demix", lambda *a, **k: pytest.fail("계산을 시작했다"))
    with pytest.raises(R.RoformerError, match="리버브 제거 모델인지"):
        D.clean(tone([(0, 1)], 1).T, SR, path, device="cpu")


@pytest.mark.parametrize("sr,ch,target", [(SR, 2, "noreverb"), (48000, 2, "reverb"), (22050, 1, "noreverb")])
def test_length_rate_and_channels_stay(tmp_path, sr, ch, target):
    path = ckpt(tmp_path / "dereverb_t_1.ckpt")
    config(tmp_path / "dereverb_t.yaml", target)
    x = (0.1 * np.random.default_rng(0).standard_normal((int(2.5 * sr), ch))).astype(np.float32)
    seen = []
    y, info = D.clean(x, sr, path, device="cpu", report=lambda f, m: seen.append((f, m)))
    assert y.shape == x.shape and y.dtype == np.float32 and np.isfinite(y).all()
    assert info["config"] == "dereverb_t.yaml" and info["outputs"] == [target] and info["device"] == "cpu"
    assert any("리버브 제거 중" in m for _f, m in seen) and [f for f, _m in seen] == sorted(f for f, _m in seen)


def test_a_model_that_outputs_the_reverb_is_subtracted(tmp_path, monkeypatch):
    path = ckpt(tmp_path / "dereverb_t.ckpt")
    config(tmp_path / "dereverb_t.yaml", "reverb")
    monkeypatch.setattr(R, "demix", lambda fn, mix, *a: (mix * 0.25)[None])
    x = tone([(0, 1)], 1)
    y, _ = D.dry_vocals(x, path, str(tmp_path / "dereverb_t.yaml"), "cpu", lambda f, m: None)
    assert np.allclose(y, x * 0.75, atol=1e-6)


# --- 작업 명령 -----------------------------------------------------------------------------


def worker(args):
    p = subprocess.run([sys.executable, "-m", "amp.engine.worker", "dereverb", "--args-json", json.dumps(args)], capture_output=True, text=True, encoding="utf-8")
    return p.returncode, [json.loads(x) for x in p.stdout.splitlines() if x.startswith("{")]


def test_worker_writes_a_24bit_file_and_leaves_the_input(tmp_path):
    src, out = tmp_path / "보컬.wav", tmp_path / "결과.wav"
    sf.write(src, tone([(0.2, 1.8)], 2.0).T, SR, subtype="PCM_24")
    before = src.read_bytes()
    code, events = worker({"input": str(src), "out": str(out), "checkpoint": ckpt(tmp_path / "dereverb.ckpt"), "device": "cpu"})
    assert code == 0, events
    info = sf.info(str(out))
    assert (info.frames, info.samplerate, info.channels, info.subtype) == (2 * SR, SR, 2, "PCM_24")
    assert src.read_bytes() == before and "silenced" in json.dumps(events[-1])


def test_worker_reports_a_wrong_model_and_writes_nothing(tmp_path):
    src, out = tmp_path / "v.wav", tmp_path / "o.wav"
    sf.write(src, tone([(0.2, 0.8)], 1.0).T, SR)
    bad = tmp_path / "dereverb.ckpt"
    bad.write_bytes(b"x")
    pytest.importorskip("torch")
    code, events = worker({"input": str(src), "out": str(out), "checkpoint": str(bad), "device": "cpu"})
    assert code == 1 and "model_file" in json.dumps(events[-1]) and not out.exists()
