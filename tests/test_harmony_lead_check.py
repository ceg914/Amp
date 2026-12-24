"""scripts/harmony_lead_check.py: 화음 구간에서 리드 보컬을 떼는 방법 비교 (가짜 화음 정답 시험·실제 구간 시험)."""

import importlib.util
import json
import pathlib
import sys

import numpy as np
import pytest
import soundfile as sf

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "harmony_lead_check.py"
SR = 44100


def _load():
    spec = importlib.util.spec_from_file_location("harmony_lead_check", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclass가 모듈을 찾는다
    spec.loader.exec_module(mod)
    return mod


HL = _load()


def _voice(curve, fr, n, bright):
    """곡선(MIDI, nan = 무음)대로 부르는 포먼트 있는 배음 소리."""
    x = np.arange(n) / SR * fr
    c = np.interp(x, np.arange(len(curve)), np.nan_to_num(curve, nan=0.0))
    on = np.interp(x, np.arange(len(curve)), np.isfinite(curve).astype(float))
    env = np.convolve(on, np.ones(441) / 441, mode="same")
    f = 440 * 2 ** ((c - 69) / 12)
    ph = 2 * np.pi * np.cumsum(f) / SR
    y = np.zeros(n)
    for h in range(1, 25):
        fh = h * f
        amp = np.exp(-((fh - 700) / 500) ** 2) + 0.5 * np.exp(-((fh - 2500) / 700) ** 2) + 0.05
        y += amp / h ** bright * np.sin(h * ph) * (fh < 16000)
    return 0.1 * y * env


def _project(root, solo=15.0, total=25.0, seed=1, status="original"):
    """0~solo초 독창, 그 뒤 장3도 위 화음(같은 크기). stems/vocals.wav와 analysis/notes.json."""
    rng = np.random.default_rng(seed)
    n = int(total * SR)
    notes, t = [], 0.3
    while t < total - 0.8:
        d = float(rng.choice([0.3, 0.45, 0.6, 0.9]))
        notes.append((t, min(t + d, total - 0.4), int(rng.integers(57, 69))))
        t += d + (0.25 if rng.random() < 0.2 else 0.0)
    fr = 1000
    curve = np.full(int(total * fr), np.nan)
    for a, b, p in notes:
        i0, i1 = int(a * fr), int(b * fr)
        k = np.arange(i1 - i0) / fr
        curve[i0:i1] = (p - 0.6 * np.exp(-k / 0.05)
                        + 0.35 * np.clip((k - 0.15) / 0.2, 0, 1) * np.sin(2 * np.pi * 5.6 * k + rng.uniform(0, 6)))
    harm = curve + 4
    harm[:int(solo * fr)] = np.nan
    mix = _voice(curve, fr, n, 0.6) + _voice(harm, fr, n, 0.7)
    (root / "stems").mkdir(parents=True)
    (root / "analysis").mkdir()
    sf.write(root / "stems" / "vocals.wav", np.stack([mix, mix]).T.astype(np.float32), SR)
    edits = [{"id": f"n{i}", "start": a, "end": b, "pitch": p, "status": status} for i, (a, b, p) in enumerate(notes)]
    (root / "analysis" / "notes.json").write_text(json.dumps(
        {"schema": "notes", "schema_version": 2, "analysis": None, "edits": {"notes": edits}}), encoding="utf-8")
    return root


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    return _project(tmp_path_factory.mktemp("proj"))


def test_sections_find_solo_and_harmony(project, capsys):
    assert HL.main(["sections", str(project)]) == 0
    out = capsys.readouterr().out
    assert "음표 " in out and "자동 그대로" in out
    solo, harm = out.split("독창 구간 후보")[1].split("화음 구간 후보")
    assert "--start 0 --dur 15" in solo
    assert "--start 15 --dur 10" in harm


def test_fake_fifth_input_falls_an_octave_mask_recovers(project, tmp_path, capsys):
    out = tmp_path / "fake"
    assert HL.main(["fake", str(project), str(out), "--start", "0", "--dur", "8", "--intervals", "up7",
                    "--pans", "center", "--gain", "0"]) == 0
    text = capsys.readouterr().out
    assert "| 5도 위 +0dB | 가운데 | 배음 마스크 |" in text
    rows = {r["방법"]: r for r in json.loads((out / "fake_results.json").read_text(encoding="utf-8"))}
    assert set(rows) == {"input", "near_note", "mask"}
    assert rows["input"]["옥타브"] > 0.5  # 5도(3:2) 화음: pYIN이 공통 주기(한 옥타브 아래)를 잡는다
    assert rows["mask"]["맞음"] > 0.9 and rows["near_note"]["맞음"] > 0.9
    assert rows["mask"]["SI-SDR"] > rows["input"]["SI-SDR"] + 2
    for r in rows.values():
        parts = [r[k] for k in ("맞음", "화음 쪽", "옥타브", "그 밖", "놓침")]
        assert abs(sum(parts) - 1) < 1e-9
    for name in ("lead_true.wav", "up7_center_mix.wav", "up7_center_mask_lead.wav", "up7_center_mask_rest.wav"):
        assert (out / name).is_file()


def test_real_harmony_window(project, tmp_path, capsys):
    out = tmp_path / "real"
    assert HL.main(["real", str(project), str(out), "--start", "13", "--dur", "10"]) == 0
    text = capsys.readouterr().out
    assert "비교 대상 아님" in text
    rows = {r["방법"]: r for r in json.loads((out / "real_results.json").read_text(encoding="utf-8"))}
    assert rows["input"]["두 소리"]["음표 위"] < 0.3  # 장3도 화음에서 pYIN은 음표를 벗어난다
    assert rows["mask"]["두 소리"]["음표 위"] > 0.9
    assert rows["input"]["한 소리"]["음표 위"] > 0.9  # 독창 부분은 원래도 맞다
    assert rows["input"]["두 소리"]["프레임"] > rows["input"]["한 소리"]["프레임"] > 50
    head = (out / "real_pitch.csv").read_text(encoding="utf-8").splitlines()[0]
    assert head == "time_s,note,input,near_note,mask"


def test_karaoke_outputs_are_scored(project, tmp_path, capsys, monkeypatch):
    calls = []
    monkeypatch.setattr(HL, "load_karaoke", lambda *a: calls.append(a))
    monkeypatch.setattr(HL, "run_karaoke", lambda y, *a: {"vocals": y * 0.5, "minus_vocals": y * 0.5})
    out = tmp_path / "k"
    assert HL.main(["real", str(project), str(out), "--start", "13", "--dur", "4", "--checkpoint", "k.ckpt"]) == 0
    assert calls == [("k.ckpt", None, "auto")]  # 무거운 계산 전에 한 번 확인
    assert "카라오케 모델 출력 'vocals'" in capsys.readouterr().out
    assert (out / "real_karaoke_vocals.wav").is_file() and (out / "real_karaoke_minus_vocals.wav").is_file()


def test_errors_stop_before_work(tmp_path, capsys):
    assert HL.main(["sections", str(tmp_path)]) == 1
    assert "멈춤: 오디오 파일이 없다" in capsys.readouterr().out
    (tmp_path / "stems").mkdir()
    (tmp_path / "stems" / "vocals.wav").write_bytes(b"not audio")
    assert HL.main(["sections", str(tmp_path)]) == 1
    assert "멈춤: 오디오를 읽지 못함" in capsys.readouterr().out
    assert HL.main(["fake", str(tmp_path), str(tmp_path / "o"), "--start", "0", "--dur", "5", "--pans", "left"]) == 1
    assert "모르는 화음·위치 이름: left" in capsys.readouterr().out
    assert not (tmp_path / "o").exists()


def test_read_notes_falls_back_to_analysis(tmp_path):
    (tmp_path / "analysis").mkdir()
    (tmp_path / "analysis" / "notes.json").write_text(json.dumps({
        "analysis": {"notes": [{"id": "a", "start": 1.0, "end": 1.5, "pitch": 60}]}, "edits": {"notes": []}}))
    notes = HL.read_notes(tmp_path)
    assert [(x.start, x.end, x.pitch, x.status) for x in notes] == [(1.0, 1.5, 60, "original")]


def test_near_note_and_fill_gaps():
    nm = np.array([60, 60, 60, 60, 60, 64, 64, np.nan])
    cm = np.array([[60.2, 64.0], [np.nan, np.nan], [np.nan, np.nan], [59.9, 63.0], [62.0, np.nan],
                   [60.0, 64.3], [61.0, np.nan], [60.0, np.nan]])
    nn = HL.near_note(cm, nm)
    assert nn[0] == 60.2 and nn[3] == 59.9 and nn[5] == 64.3
    assert np.isnan(nn[[1, 2, 4, 6, 7]]).all()  # 4: 62는 음표 60에서 2반음 (NEAR 1.5 밖), 6: 61은 64에서 3반음, 7: 음표 밖
    filled = HL.fill_gaps(nn, nm)
    assert np.allclose(filled[[1, 2]], [60.1, 60.0])  # 같은 음표 안의 빈틈은 잇는다
    assert np.isnan(filled[[4, 6, 7]]).all()  # 다른 음표 사이(60→64)와 음표 밖은 잇지 않는다


def test_si_sdr_and_mask_separate_third():
    t = np.arange(SR * 2) / SR
    lead = sum(np.sin(2 * np.pi * h * 220 * t) / h for h in range(1, 12))
    harm = sum(np.sin(2 * np.pi * h * 220 * 2 ** (4 / 12) * t) / h for h in range(1, 12))
    ref = np.stack([lead, lead]).astype(np.float32)
    mix = ref + np.stack([harm, harm]).astype(np.float32)
    assert HL.si_sdr(ref * 3, ref) > 60  # 크기와 상관없다
    lead_est, rest = HL.harmonic_mask(mix, np.full(201, 57.0))
    assert HL.si_sdr(lead_est, ref) > HL.si_sdr(mix, ref) + 8
    assert np.allclose(lead_est + rest, mix, atol=1e-3)  # 마스크와 나머지를 더하면 원래 소리
