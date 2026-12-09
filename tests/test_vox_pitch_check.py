"""scripts/vox_pitch_check.py: 생성된 오디오가 피치 곡선(C4→E4→G4→C5)을 따랐는지 가린다."""

import importlib.util
import pathlib

import numpy as np
import soundfile as sf

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "vox_pitch_check.py"
SR = 22050


def _load():
    spec = importlib.util.spec_from_file_location("vox_pitch_check", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _voice(path, notes, vibrato=0.3):
    """앞뒤 0.8초 무음, 음마다 1초. 배음과 비브라토가 있는 목소리 비슷한 소리."""
    t = np.arange(int(SR * 1.0)) / SR
    parts = [np.zeros(int(SR * 0.8))]
    phase = 0.0
    for m in notes:
        f = 440.0 * 2 ** ((m - 69 + vibrato * np.sin(2 * np.pi * 5.5 * t)) / 12)
        ph = phase + 2 * np.pi * np.cumsum(f) / SR
        parts.append(sum(0.3 / k * np.sin(k * ph) for k in range(1, 6)))
        phase = ph[-1]
    parts.append(np.zeros(int(SR * 0.8)))
    sf.write(path, np.concatenate(parts).astype(np.float32), SR)
    return str(path)


def test_melody_one_note_and_unclear(tmp_path, capsys):
    mod = _load()
    mel = _voice(tmp_path / "mel.wav", [60, 64, 67, 72])
    flat = _voice(tmp_path / "flat.wav", [60, 60, 60, 60])
    odd = _voice(tmp_path / "odd.wav", [60, 62, 60, 62])
    assert mod.main([mel, flat, odd]) == 0
    out = capsys.readouterr().out.split(str(tmp_path))
    assert "판정: 멜로디 (피치 곡선을 따름)" in out[1] and "C4" in out[1] and "C5" in out[1]
    assert "판정: 한 음 (피치 곡선을 무시)" in out[2]
    assert "판정: 판정 못 함" in out[3]
    a, b, _ps = mod.part_pitches(*__import__("librosa").load(mel, sr=SR))
    assert abs(a - 0.8) < 0.1 and abs(b - 4.8) < 0.1


def test_verdict_needs_every_part():
    mod = _load()
    assert mod.verdict([60.0, 64.2, 66.6, 72.3]) == "멜로디 (피치 곡선을 따름)"
    assert mod.verdict([60.0, None, 60.0, 60.0]) == "판정 못 함"
    assert mod.verdict([60.0, 60.5, 59.6, 60.9]) == "한 음 (피치 곡선을 무시)"
