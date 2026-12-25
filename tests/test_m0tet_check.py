"""v0.7.4.5 인수 시험 T23: 실기기 점검 도구. 실제와 모의를 나눠 적고, 민감한 내용을 남기지 않고, 못 돌린 것은 미실행으로 적는가."""

import json
import os
import sys

import pytest

from amp.core.errors import AnalysisCancelled
from amp.devtools import m0tet_check as C
from amp.devtools import windows_check as W
from amp.engine.worker_client import WorkerError

sys.path.insert(0, "scripts")
REAL = os.environ.get("SONATLAS_M0TET_DIR", "")


def test_scrub_removes_paths_and_names(monkeypatch):
    monkeypatch.setenv("USERNAME", "김가수")
    got = C.scrub({"위치": r"C:\Users\김가수\음악\비밀 노래\보컬.wav", "모델": [r"D:\모델 모음\MelBandRoformer.ckpt", "/home/kim/노래/곡.flac"],
                   "오류": r"FileNotFoundError: 'E:\노래\연습 1\곡.wav' 없음", "공유": r"\\서버\공유\가사.txt", "글": "김가수의 컴퓨터", r"C:\a\b": 3, "수": 1.5, "빈": None})
    text = json.dumps(got, ensure_ascii=False)
    for bad in ("Users", "김가수", "비밀", "보컬.wav", "모음", "kim", "곡.", "서버", "가사", "연습"):
        assert bad not in text, (bad, text)
    assert "MelBandRoformer.ckpt" in text and "FileNotFoundError" in text and "없음" in text and got["수"] == 1.5 and got["빈"] is None
    assert C.scrub("CPU/CUDA 3.1초, 2026/12/25, 44.1/48kHz") == "CPU/CUDA 3.1초, 2026/12/25, 44.1/48kHz"


def test_without_a_model_everything_is_marked_not_run(tmp_path, monkeypatch):
    monkeypatch.setattr(W, "_probe", lambda: {"torch": "2.16.0", "torch_cuda": None, "cuda_available": False})
    monkeypatch.setattr(C, "_child", lambda *_a: pytest.fail("모델이 없는데 실행함"))
    ck = tmp_path / "MelBandRoformer.ckpt"
    ck.write_bytes(b"x" * 100)
    rep = C.run_all(str(tmp_path / "없는 폴더"), ckpt=str(ck), log=lambda *_: None)
    assert [(r["device"], r["seconds"]) for r in rep["rows"]] == [(d, s) for d in ("cpu", "cuda") for s in (10, 30, 60)] and all(r["not_run"] for r in rep["rows"])
    assert {c["status"] for c in rep["checks"] if "점검 전체" in c["name"] or c["name"] in C.MANUAL} == {C.NOT_RUN}
    assert next(c for c in rep["checks"] if c["name"].startswith("기존 PyTorch"))["status"] == C.OK and ck.read_bytes() == b"x" * 100
    text = C.text(rep)
    assert "--m0tet-check" in text and "미실행" in text and "실제 Windows" not in text.splitlines()[1]


def test_access_violation_is_reported_first_and_compared_in_one_diagnostic_process(tmp_path, monkeypatch):
    def crash(*_a, **_k):
        e = WorkerError("crashed", "분석 프로세스가 종료 코드 3221225477로 끝났습니다.")
        e.exit_code = C.ACCESS_VIOLATION
        raise e
    asked = []
    monkeypatch.setattr(C.Check, "analyze", crash)
    monkeypatch.setattr(C, "_child", lambda mode, job, work: asked.append(mode) or {"times": [1.0], "load_s": 0.1})
    env = dict(os.environ)
    c = C.Check("폴더", ("cpu",), (10,), 3, lambda *_: None)
    c.timing(tmp_path, "cpu", 10)
    assert c.rows[0]["exit_code"] == 3221225477 and c.crashed == {"cpu": 1} and asked == []  # 기본 설정이 먼저다
    c.onednn(tmp_path)
    assert asked == ["no_onednn"] and c.checks[-1]["how"] == C.REAL and "앱의 설정은 바꾸지 않았음" in c.checks[-1]["detail"] and dict(os.environ) == env


def test_mock_out_of_memory_is_real_error_handling_and_kept_in_its_own_table(tmp_path):
    pytest.importorskip("torch")
    c = C.Check("", ("cpu",), (10,), 3, lambda *_: None)
    c.errors(tmp_path, False)
    mock = [x for x in c.checks if x["how"] == C.MOCK]
    assert [x["status"] for x in mock] == [C.OK] and "oom_gpu" in mock[0]["detail"]
    env = dict.fromkeys(("app", "os", "torch", "torch_cuda", "driver", "gpu", "python"), "x") | {"real_windows": False, "wine": True, "gpu_free_mb": 1, "gpu_total_mb": 2}
    text = C.text({"env": env, "repeat": 3, "rows": [], "checks": c.checks})
    real, fake = text.split("모의로 일으킨 오류")
    assert "예외를 꾸밈" in fake and "예외를 꾸밈" not in real and "Wine (실제 Windows 아님)" in text


def test_cancel_check_fails_when_cancel_leaves_a_result(tmp_path, monkeypatch):
    def analyze(self, wav, seconds, device, cache, *, token=None, progress=None, **_k):
        progress(0.3, "M0TET 추론 1/2")
        assert token.cancelled
        (cache / "x").mkdir(parents=True)
        (cache / "x" / "result.npz").write_bytes(b"")
        raise AnalysisCancelled("취소")
    monkeypatch.setattr(C.Check, "analyze", analyze)
    c = C.Check("폴더", ("cpu",), (1,), 3, lambda *_: None)
    c.edges(tmp_path, "cpu")
    assert next(x for x in c.checks if x["name"].startswith("분석 취소"))["status"] == C.FAIL


def test_menu_and_command_line_reach_the_check(monkeypatch, tmp_path):
    import addons

    typed, ran = iter(["m", "0"]), []
    with monkeypatch.context() as m:
        m.setattr("builtins.input", lambda _p="": next(typed))
        m.setattr(addons.subprocess, "run", lambda cmd, **_k: ran.append(cmd))
        assert addons.menu() == 0 and ran[0][2:] == ["--m0tet-check"]
    monkeypatch.setattr(C, "run_all", lambda folder, device, seconds, repeat, ckpt: {
        "env": {"real_windows": False, "wine": False, "os": "x", "app": "1", "python": "3", "torch": "", "torch_cuda": "", "driver": "", "gpu": ""}, "repeat": repeat, "seconds": seconds,
        "rows": [{"device": "cpu", "seconds": 10, "error": "m0tet_broken", "exit_code": None, "message": r"C:\Users\someone\linear 폴더가 깨짐"}], "checks": []})
    assert W.main(["--no-probe", "--m0tet-check", "--m0tet", str(tmp_path), "--out", str(tmp_path)]) == 1
    files = [*tmp_path.glob("sonatlas_windows_check_*")]
    assert len(files) == 2 and all("someone" not in f.read_text(encoding="utf-8-sig") and str(tmp_path) not in f.read_text(encoding="utf-8-sig") for f in files)


@pytest.mark.skipif(not REAL, reason="SONATLAS_M0TET_DIR에 M0TET 폴더를 지정하면 실제 가중치로 돌린다")
def test_real_weights_short_run(tmp_path):
    lines = []
    c = C.Check(REAL, ("cpu",), (5,), 1, lines.append)
    c.timing(tmp_path, "cpu", 5)
    r = c.rows[0]
    assert r["used_device"] == "cpu" and r["voices"] == 2 and r["resident_s"]["n"] == 1 and r["ram_peak_mb"] > 100 and r["vram_allocated_mb"] is None, r
    c.broken(tmp_path, "cpu")
    c.without_model(tmp_path, "cpu")
    assert [x["status"] for x in c.checks] == [C.OK, C.OK], c.checks
