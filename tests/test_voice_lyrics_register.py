"""실제 녹음 등록 도구 (docs/eval_v076/real.py, T79). 모델을 부르지 않는다. 짧은 합성음으로 검사와 변환만 본다."""

import importlib.util
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

HERE = Path(__file__).resolve().parents[1] / "docs" / "eval_v076"


@pytest.fixture
def R(monkeypatch):
    monkeypatch.setattr(sys, "path", [str(HERE), *sys.path])
    monkeypatch.delitem(sys.modules, "cases", raising=False)
    spec = importlib.util.spec_from_file_location("eval_v076_real", HERE / "real.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    yield m
    sys.modules.pop("cases", None)


@pytest.fixture
def reg(tmp_path):
    sr = 44100
    rng = np.random.default_rng(1)
    a, b = (np.repeat(rng.random(12) > 0.4, sr // 2) * rng.standard_normal(6 * sr) * 0.1 for _ in range(2))
    for name, y in (("mix", a + b), ("위", a), ("허밍", b)):
        sf.write(tmp_path / f"{name}.wav", y.astype(np.float32), sr, subtype="FLOAT")
    (tmp_path / "줄.csv").write_text("시작,끝,가사\n2.0,3.0,새 노래\n", encoding="utf-8-sig")
    (tmp_path / "음절.csv").write_text("시작,끝,글자,음높이\n2.0,2.3,새,60\n2.3,2.6,노,62 64\n2.6,3.0,래,65\n", encoding="utf-8-sig")
    return {"version": 1, "songs": [{"song": "곡01", "split": "dev", "original": "녹음01", "permission": "직접 만든 소리", "in_training": "no", "mix": "mix.wav", "start": 1.0, "end": 5.0,
                                     "voices": [{"name": "위", "stem": "위.wav", "offset": 0.0, "language": "ko", "lines": "줄.csv", "syllables": "음절.csv"}, {"name": "허밍", "stem": "허밍.wav", "offset": 0.0}]}]}


def test_registered_song_becomes_the_same_truth_the_scorer_reads(R, reg, tmp_path):
    assert R.check(reg, tmp_path) == []
    name = R.build(reg, tmp_path, tmp_path / "작업", "dev")
    d = tmp_path / "작업" / name / "00"
    a, b = pickle.loads((d / "voices.pkl").read_bytes())  # noqa: S301 - 방금 만든 파일
    assert a.lines == [("ko", "새 노래", 1.0, 2.0)] and b.lines == [] and b.empty[0][0] == "hum"  # 구간의 0초부터
    assert [(s.text, s.line, round(s.start, 3), [m[2] for m in s.midi]) for s in a.sounds] == [("새", 0, 1.0, [60]), ("노", 0, 1.3, [62, 64]), ("래", 0, 1.6, [65])]
    mix, sr = sf.read(d / "in.wav", dtype="float32")
    assert len(mix) == len(a.wave) == 4 * sr and np.allclose(mix[:, 0], a.wave + b.wave, atol=1e-6)


@pytest.mark.parametrize(("change", "word"), [
    (lambda s: s.update(permission=" "), "permission"), (lambda s: s.update(split="test"), "split"), (lambda s: s.update(end=60.0), "벗어납니다"),
    (lambda s: s["voices"][0].update(offset=0.012), "ms"), (lambda s: s["voices"][0].update(language="fr"), "language"), (lambda s: s["voices"][0].update(stem="없음.wav"), "읽지 못했습니다")])
def test_bad_registration_is_stopped(R, reg, tmp_path, change, word):
    change(reg["songs"][0])
    assert any(level == "오류" and word in why for level, _w, why in R.check(reg, tmp_path)), R.check(reg, tmp_path)


def test_syllables_must_spell_the_line_and_splits_must_not_share_a_recording(R, reg, tmp_path):
    (tmp_path / "음절.csv").write_text("2.0,2.3,새,60\n2.3,2.6,나,62\n", encoding="utf-8")
    assert any("이어지지 않습니다" in x[2] for x in R.check(reg, tmp_path))
    reg["songs"].append(json.loads(json.dumps(reg["songs"][0])) | {"song": "곡02", "split": "final"})
    assert any("dev와 final에 모두" in x[2] for x in R.check(reg, tmp_path))


def test_voice_without_a_syllable_table_is_scored_by_words_only(R, reg, tmp_path):
    """음절 표가 없는 성부의 정렬까지 채점하면 정답이 없어 도구가 멈춘다."""
    del reg["songs"][0]["voices"][0]["syllables"]
    assert [x[0] for x in R.check(reg, tmp_path)] == ["주의"]
    d = tmp_path / "작업" / R.build(reg, tmp_path, tmp_path / "작업", "dev")
    res = {"map": {}, "drafts": {"T0": {"asr": {"x": 1}, "align": {}, "align_s": 1.0}, "T1": {"asr": {}}}}
    (d / "00" / "result.json").write_text(json.dumps(res), encoding="utf-8")
    R.words_only(d)
    got = json.loads((d / "00" / "result.json").read_text(encoding="utf-8"))["drafts"]
    assert "align" not in got["T0"] and got["T0"]["asr"] == {"x": 1} and set(got) == {"T0", "T1"}


def test_init_keeps_an_existing_file(R, tmp_path):
    R.init(tmp_path / "새 폴더")
    assert json.loads((tmp_path / "새 폴더" / "songs.json").read_text(encoding="utf-8")) == {"version": 1, "songs": []} and (tmp_path / "새 폴더" / ".gitignore").read_text(encoding="utf-8") == "*\n"
    with pytest.raises(SystemExit):
        R.init(tmp_path / "새 폴더")
