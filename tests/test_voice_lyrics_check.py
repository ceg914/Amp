"""성부별 가사 실기기 점검 도구 (T80). 모델 없이 도구 자체를 시험한다. 실제 가중치로 돌린 결과는 docs/eval_v076/device_linux.txt에 있다."""

import json
from pathlib import Path

import numpy as np
import pytest

from amp.core.errors import AnalysisError
from amp.devtools import voice_lyrics_check as LC
from amp.devtools import windows_check as W
from tests.test_lyrics import FakeRunner

ENV = {"torch": "2.0", "cuda": False, "torch_cuda": "", "real_windows": False, "wine": False, "os": "시험", "app": "0", "python": "3", "cpus": 4, "driver": "", "gpu": "", "gpu_free_mb": None, "gpu_total_mb": None}


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setattr(W, "_probe", lambda: {})
    monkeypatch.setattr(LC, "_env", lambda _p: dict(ENV))
    monkeypatch.setattr("amp.engine.worker_client.run_worker", lambda command, args, *rest: Fake()(command, args, *rest))


class Fake(FakeRunner):
    def __init__(self):
        super().__init__(["ga", "na"], [0.1, 0.6], 10.0, segments=[{"start": 1.0, "end": 2.0, "text": "가나", "avg_logprob": -0.2, "words": [{"text": "가나", "start": 1.0, "end": 2.0, "probability": 0.9}]}])


def models(root: Path) -> Path:
    from amp.lyrics import mms

    (root / "whisper").mkdir(parents=True)
    (root / "whisper" / "large-v3-turbo.pt").write_bytes(b"x")
    f = Path(mms.model_path(str(root / "mms")))
    f.parent.mkdir(parents=True, exist_ok=True)
    with open(f, "wb") as h:
        h.truncate(mms.MODEL_SIZE_BYTES)
    return root


def test_runs_every_item_and_marks_cuda_as_not_run(env, tmp_path):
    pytest.importorskip("torch")
    rep = LC.run_all(str(models(tmp_path)), seconds=(10,), repeat=1, log=lambda *_a: None)
    done = [r for r in rep["rows"] if r["device"] == "cpu"]
    assert [r["job"] for r in done] == ["인식", "시간 맞추기"] and all("first_s" in r and not r.get("message") for r in done), done
    assert all(r.get("not_run") for r in rep["rows"] if r["device"] == "cuda")
    state = {c["name"]: c["status"] for c in rep["checks"]}
    assert not [c for c in rep["checks"] if c["status"] == LC.FAIL], [c for c in rep["checks"] if c["status"] == LC.FAIL]
    assert state["둘째 성부에서 취소한 뒤 다시 실행 (CPU)"] == state["모델 없이 직접 입력·연결·저장·내보내기"] == LC.OK
    kept = next(c["detail"] for c in rep["checks"] if c["name"] == "초안 저장과 다시 열기 (CPU)")
    assert state["초안 저장과 다시 열기 (CPU)"] == LC.OK and "초안 0개" not in kept
    assert next(c for c in rep["checks"] if "메모리 부족" in c["name"])["how"] == LC.MOCK  # 모의를 실제로 세지 않는다
    text = LC.text(rep)
    assert "정확도 평가 아님" in text and "실제 Windows" not in text.splitlines()[1] and "CUDA 점검 전체" in text


def test_a_model_that_cannot_load_is_never_counted_as_passed(env, tmp_path, monkeypatch):
    """모델이 열리지 않으면 초안이 하나도 없다. '초안 0개를 다시 읽음'을 통과로 적거나 취소의 문제로 적지 않는다 (Wine에서 드러남)."""
    def dead(command, args, *rest):
        raise AnalysisError("모델을 열지 못했습니다")
    monkeypatch.setattr("amp.engine.worker_client.run_worker", dead)
    rep = LC.run_all(str(models(tmp_path)), seconds=(10,), repeat=1, device="cpu", log=lambda *_a: None)
    by = {c["name"]: c for c in rep["checks"]}
    for name in ("둘째 성부에서 취소한 뒤 다시 실행 (CPU)", "초안 저장과 다시 열기 (CPU)", "첫 성부의 GPU 메모리 부족 (CPU)"):
        assert by[name]["status"] == LC.FAIL and "모델을 열지 못했습니다" in by[name]["detail"], by[name]
    assert by["모델 없이 직접 입력·연결·저장·내보내기"]["status"] == LC.OK


def test_without_weights_it_still_checks_manual_work(env, tmp_path):
    (tmp_path / "빈").mkdir()
    rep = LC.run_all(str(tmp_path / "빈"), seconds=(10,), repeat=1, device="cpu", log=lambda *_a: None)
    assert all(r.get("not_run") for r in rep["rows"]) and "가중치" in LC.text(rep)
    by = {c["name"]: c for c in rep["checks"]}
    assert by["모델 없이 직접 입력·연결·저장·내보내기"]["status"] == LC.OK and not any((tmp_path / "빈").rglob("*"))


def test_missing_weights_stop_in_the_real_worker(tmp_path):
    """진짜 작업 프로세스로. 빈 폴더에서 받지 않고 멈춘다."""
    pytest.importorskip("torch")
    pytest.importorskip("whisper")
    c = LC.LyricsCheck("", "", "turbo", {"asr": False, "mms": False}, (), log=lambda *_a: None)
    c.without_models(tmp_path)
    assert [x["status"] for x in c.checks] == [LC.OK] * 2, c.checks


def test_material_has_two_voices_and_matching_notes(tmp_path):
    s, region, m = LC.world(tmp_path, 10)
    assert [x["sounding"] for x in s.slots] == [True, True, False, False, False] and len(region.voices) == 2
    y = s.read(0)
    n = region.voices[0].notes[3]
    assert np.abs(y[int(n.start * 44100):int(n.end * 44100)]).max() > 0.1 > 1e-6 > np.abs(y[int((n.end + 0.02) * 44100):int((n.end + 0.08) * 44100)]).max()


def test_menu_and_command_line(env, tmp_path, monkeypatch):
    import sys

    sys.path.insert(0, "scripts")
    import addons

    ran, said = [], iter(["k", "0"])
    with monkeypatch.context() as m:  # subprocess.run은 모든 모듈이 함께 쓴다. 여기서만 바꾼다
        m.setattr("builtins.input", lambda *_a: next(said))
        m.setattr(addons.subprocess, "run", lambda cmd, **_k: ran.append(cmd))
        assert addons.menu() == 0 and ran[0][2:] == ["--lyrics-check"]
    out = tmp_path / "결과"
    assert W.main(["--no-probe", "--lyrics-check", "--lyrics-models", str(models(tmp_path / "m")), "--device", "cpu", "--seconds", "10", "--repeat", "1", "--out", str(out)]) == 0
    doc = json.loads(next(out.glob("*.json")).read_text(encoding="utf-8"))
    assert len(doc["lyrics_check"]["rows"]) == 2 and str(tmp_path) not in json.dumps(doc, ensure_ascii=False)
