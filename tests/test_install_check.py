"""설치 환경 점검 (install_check.py, T91). 모델이 필요한 항목은 여기서 돌리지 않는다. 실제 Windows의 결과가 아니다."""

import json
import os
import sys
from types import SimpleNamespace

import pytest

from amp.devtools import install_check as IC
from amp.devtools import windows_check as W


@pytest.fixture
def none(monkeypatch):
    monkeypatch.setattr("amp.lyrics.asr.model_downloaded", lambda *a: False)
    monkeypatch.setattr("amp.lyrics.mms.is_downloaded", lambda *a: False)


def test_without_models_the_rest_runs_and_the_missing_is_not_a_pass(none):
    rep = IC.run_all(log=lambda *a: None)
    by = {c["name"]: c for c in rep["checks"]}
    assert by["한글·공백 경로의 프로젝트"]["status"] == IC.OK and by["디스크가 가득 찬 저장"]["status"] == IC.OK == by["다른 프로그램이 파일을 잡고 있는 저장"]["status"]
    assert by["디스크가 가득 찬 저장"]["how"] == IC.MOCK
    for n in ("손상된 모델 파일", "바깥 연결 없이 실행", "GPU 메모리 부족 뒤 다시 실행", "새로 설치"):
        assert by[n]["status"] == IC.NOT_RUN, by[n]
    t = IC.text(rep)
    assert t.index("실제로 돌린 항목") < t.index("한글·공백") < t.index("모의로 일으킨 오류") < t.index("디스크가 가득 찬 저장")


def test_a_missing_whisper_is_not_a_failure(tmp_path, monkeypatch):
    """실제 Windows에서 PyTorch와 MMS_FA만 있는 컴퓨터가 'No module named whisper'로 실패를 냈다 (2026-12-30). 볼 수 있는 시간 맞추기는 보고, 인식은 미실행으로 적는다."""
    pytest.importorskip("torch")
    monkeypatch.setitem(sys.modules, "whisper", None)
    c = IC.InstallCheck(str(tmp_path), str(tmp_path), "turbo", {"asr": False, "mms": True}, ("cpu",), lambda *a: None)
    c.damaged(tmp_path)
    by = {x["name"]: x for x in c.checks}
    assert by["손상된 모델 파일"]["status"] == IC.OK and "시간 맞추기가 결과를 내지 않고 멈춤" in by["손상된 모델 파일"]["detail"], by
    assert by["손상된 모델 파일: 가사 인식"]["status"] == IC.NOT_RUN and "openai-whisper" in by["손상된 모델 파일: 가사 인식"]["detail"]


def test_a_gpu_shortage_is_judged_by_what_the_app_should_do():
    """시간 맞추기는 CPU로 끝내고 알리는 것이 정한 동작이라 oom_gpu를 내지 않는다. 앞의 도구는 그것만 기다려 어느 쪽으로 끝나도 실패로 적었다 (2026-12-30).
    CUDA에서 끝나면 모자라지 않은 것이다. 통과로 적지 않는다."""
    note = "GPU 메모리가 부족해 CPU로 다시 계산했습니다."
    for args, want in ((("", "oom_gpu", "", ""), IC.OK), (("시간 맞추기", "", "cpu", note), IC.OK), (("시간 맞추기", "", "cuda", ""), IC.NOT_RUN), (("", "internal", "", ""), IC.FAIL),
                       (("시간 맞추기", "", "cpu", ""), IC.FAIL), (("인식", "", "cpu", note), IC.FAIL), (("시간 맞추기", "", "", note), IC.FAIL)):
        assert IC.shortage(*args)[0] == want, args


def test_after_a_shortage_the_next_run_must_be_on_the_gpu(tmp_path, monkeypatch):
    """모의: 작업을 꾸민다. 모자랄 때 무엇을 했는지와, 비운 뒤에 정말 CUDA에서 돌았는지를 함께 본다."""
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    note, seen = "GPU 메모리가 부족해 CPU로 다시 계산했습니다.", []

    def job(back):
        def go(work, device, name, **k):
            conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
            seen.append(conf)
            info = {"device": "cpu", "note": note} if conf else {"device": back, "note": ""}
            return "시간 맞추기", 1.0, {}, SimpleNamespace(info={"aligner_info": info})
        return go
    for back, want in (("cuda", IC.OK), ("cpu", IC.FAIL)):
        c = IC.InstallCheck("", "", "turbo", {"asr": False, "mms": True}, ("cuda",), lambda *a: None)
        monkeypatch.setattr(c, "_job", job(back))
        c.short(tmp_path, "한도", IC.MOCK, "한도", IC.capped(8192))
        assert [(x["status"], x["how"]) for x in c.checks] == [(want, IC.MOCK)] and c.checks[0]["detail"].startswith("한도 400MB: 메모리 부족을 알리고 CPU로 끝냄"), c.checks
    assert seen == ["per_process_memory_fraction:0.0488", ""] * 2 and "PYTORCH_CUDA_ALLOC_CONF" not in os.environ


def test_choosing_the_cpu_is_not_called_a_missing_gpu(tmp_path):
    c = IC.InstallCheck("", "", "turbo", {}, ("cpu",), lambda *a: None)
    c.switch(tmp_path, "이번에는 CPU만 골랐음")
    assert [(x["status"], x["detail"]) for x in c.checks] == [(IC.NOT_RUN, "이번에는 CPU만 골랐음")] * 3  # 한도를 낮춘 점검이 하나 늘었다


def test_snapshot_keeps_no_names_and_finds_what_changed(tmp_path):
    models, proj = tmp_path / "models", tmp_path / "비밀 노래"
    (models / "whisper").mkdir(parents=True)
    (models / "whisper" / "a.pt").write_bytes(b"x" * 100)
    (proj / "analysis").mkdir(parents=True)
    (proj / "analysis" / "notes.json").write_text("가사", encoding="utf-8")
    a = IC.snapshot([str(proj)], str(models), {"창/크기": "1", "모델 폴더": "D:/개인"})
    assert not any(w in json.dumps(a, ensure_ascii=False) for w in ("비밀", "개인", "notes", "whisper", "가사", "창"))
    assert IC.compare(a, IC.snapshot([str(proj)], str(models), {"창/크기": "2", "모델 폴더": "D:/개인", "새 설정": "1"}))[1]  # 값이 바뀌고 늘어난 것은 괜찮다
    assert not IC.compare(a, IC.snapshot([str(proj)], str(models), {"창/크기": "1"}))[1]
    (proj / "analysis" / "notes.json").write_text("다른 가사", encoding="utf-8")
    lines, ok = IC.compare(a, IC.snapshot([str(proj)], str(models), {"창/크기": "1", "모델 폴더": "D:/개인"}))
    assert not ok and "달라지거나 없어짐 1" in lines[-1]


def test_tally_never_adds_mock_to_real():
    rep = {"features": [{"status": "통과"}, {"status": "실패"}, {"status": "미실행"}], "lyrics_check": {"env": {"real_windows": False, "wine": True}, "rows": [{"device": "cpu"}, {"error": "x"}, {"not_run": "없음"}],
           "checks": [{"name": "a", "how": IC.REAL, "status": IC.OK}, {"name": "b", "how": IC.MOCK, "status": IC.OK}, {"name": "c", "how": IC.MOCK, "status": IC.OK}, {"name": "d", "how": IC.REAL, "status": IC.NOT_RUN}]}}
    t = W.tally(rep)
    assert "Wine (실제 Windows 아님)" in t and "성부별 가사 | 1 / 0 / 1 | 2 / 0 | 1 / 1 / 1" in t and "기능 | 1 / 1 / 1 | - | -" in t and "M0TET | 미실행" in t


def test_menu_offers_the_one_command(monkeypatch):
    from scripts import addons

    assert addons.CHECKS["d"] == ("--diagnose",)
