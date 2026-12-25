"""v0.7.2 기능 점검 도구 (windows_check --run)와 PyTorch 없는 환경."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from amp.devtools import feature_check as F

ROOT = Path(__file__).resolve().parents[1]
BLOCK = '''import importlib.machinery as m
_orig = m.PathFinder.find_spec
_no = {"torch", "torchaudio", "torchcrepe", "torchfcpe", "demucs", "whisper"}
def find_spec(name, path=None, target=None):
    return None if name.split(".")[0] in _no else _orig(name, path, target)
m.PathFinder.find_spec = staticmethod(find_spec)
'''


def test_environment_names_install_kind_and_wine(monkeypatch):
    e = F.environment({"cuda_available": False, "torch": "2.0+cpu"})
    assert e["install"] == "Python 소스" and e["ai_addon"] == "CPU" and e["wine"] is False
    assert F.environment({"cuda_available": True, "torch": "2"})["ai_addon"] == "CUDA"
    assert F.environment(None)["ai_addon"].startswith("없음")
    monkeypatch.setattr(F, "is_wine", lambda: True)
    assert "실제 Windows 아님" in F.environment(None)["system"]


def test_a_failing_check_is_reported_and_does_not_stop_the_rest():
    c = F.Checks(log=lambda _t: None)
    c.run("가", lambda: 1 / 0)
    c.run("나", lambda: (True, "됨", {}))
    c.add("다", F.NOT_RUN)
    assert [r["status"] for r in c.rows] == [F.FAIL, F.PASS, F.NOT_RUN] and "ZeroDivisionError" in c.rows[0]["detail"]
    assert c.counts() == {F.PASS: 1, F.FAIL: 1, F.SKIP: 0, F.NOT_RUN: 1}


def test_runs_without_torch_and_only_copies_the_users_project(tmp_path):
    """PyTorch·외부 모델이 하나도 없는 파이썬(작업 프로세스 포함)에서 pYIN·비브라토·호흡·저장이 돈다.
    사용자 프로젝트는 복사본만 연다."""
    from amp.devtools.synth import SR, sung
    from amp.project import workspace as W
    import soundfile as sf

    (tmp_path / "site").mkdir()
    (tmp_path / "site" / "sitecustomize.py").write_text(BLOCK, encoding="utf-8")
    wav = tmp_path / "내 노래.wav"
    sf.write(wav, sung([(0.2, 1.0, 64)], 1.2), SR)
    mine = W.create_project(wav, tmp_path, "내 프로젝트", audio_info={"duration": 1.2, "sample_rate": SR, "channels": 1}).root
    before = {p.relative_to(mine): (p.stat().st_mtime_ns, p.stat().st_size) for p in mine.rglob("*") if p.is_file()}
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(tmp_path / "site"), str(ROOT)]), "QT_QPA_PLATFORM": "offscreen",
           "XDG_DATA_HOME": str(tmp_path / "data"), "PYTHONIOENCODING": "utf-8"}
    out = tmp_path / "결과"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "windows_check.py"), "--run", "--no-play", "--project", str(mine),
                        "--note", "시험", "--out", str(out)], env=env, capture_output=True, text=True, encoding="utf-8", timeout=280)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]
    rep = json.loads(next(out.glob("*.json")).read_text(encoding="utf-8"))
    st = {x["name"]: x["status"] for x in rep["features"]}
    for k in ("프로젝트 만들기·다시 열기", "피치 pYIN", "비브라토·호흡 분석", "반주가 남은 소리의 호흡", "분석 저장·다시 열기", "사용자 프로젝트 복사본 열기",
              "화음 구간 분석 (2성부)", "화음 저장·다시 열기", "화음 성부 내보내기",
              "합성 프로그램용 내보내기 (음절마다 음표)", "호흡·고친 음표 보호 (0.7.4.2)", "내보내기 프리셋과 프로젝트 설정 (0.7.4.2)",
              "비브라토 내보내기 (0.7.4.2)", "겹친 고친 음표의 저장 차단 (0.7.4.3)", "화음 보호 구간 복구 (0.7.4.3)",
              "교차 경로 비교와 결과 비교 (0.7.4.3, 실험)", "성부 연결 경고와 구간 교환 (0.7.4.5)"):
        assert st[k] == F.PASS, (k, rep["features"])
    assert st["피치 FCPE"] == st["피치 CREPE full"] == st["피치 교차 검증"] == st["RoFormer 분리 (로컬 모델 파일)"] == F.SKIP
    assert st["화음 M0TET"] == F.NOT_RUN  # 연결하지 않은 모델을 되는 것처럼 적지 않는다
    assert st["소리 재생"] == F.NOT_RUN and rep["note"] == "시험" and rep["environment"]["ai_addon"].startswith("없음")
    text = next(out.glob("*.txt")).read_text(encoding="utf-8")
    assert "정확도 평가 아님" in text and "[건너뜀] 피치 FCPE" in text and "메모: 시험" in text
    assert before == {p.relative_to(mine): (p.stat().st_mtime_ns, p.stat().st_size) for p in mine.rglob("*") if p.is_file()}


def test_cross_check_says_the_models_failed_not_that_they_are_missing():
    """설치된 모델이 죽었을 때(예: 접근 위반) '모델이 없어' 건너뛰었다고 적지 않는다."""
    from types import SimpleNamespace

    def dead(*_a, **_k):
        raise RuntimeError("작업 프로세스가 죽음")

    st = [SimpleNamespace(model_id=m, usable=m in ("fcpe", "crepe_tiny"), reason="파일 없음") for m in ("fcpe", "crepe_full", "crepe_tiny")]
    rows = {r["name"]: r for r in F.run_all(st, play=False, log=lambda _t: None, runner=dead)}
    assert rows["피치 FCPE"]["status"] == F.FAIL and rows["피치 CREPE full"]["status"] == F.SKIP
    cross = rows["피치 교차 검증"]
    assert cross["status"] == F.SKIP and "FCPE" in cross["detail"] and "실패" in cross["detail"] and "모델이 없어" not in cross["detail"]


def test_module_run_does_the_same_as_the_script(tmp_path):
    r = subprocess.run([sys.executable, "-m", "amp.devtools.windows_check", "--no-probe", "--out", str(tmp_path)], cwd=ROOT,
                       env={**os.environ, "PYTHONIOENCODING": "utf-8"}, capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert r.returncode == 0 and "결과 파일" in r.stdout and list(tmp_path.glob("*.json"))


def test_device_reason_only_when_cpu_was_not_chosen():
    pytest.importorskip("torch")
    from amp.engine.dsp.pitch_models import device_reason

    assert device_reason("cpu", "cpu") == "" and device_reason("auto", "cuda:0") == ""
    assert "CPU로 계산했습니다" in device_reason("auto", "cpu")


def test_export_checks_of_0742(tmp_path, monkeypatch):
    """보호·프리셋·비브라토 점검이 통과하고, 보호가 고장 나면 실패로 적는다."""
    import soundfile as sf

    from amp.devtools.synth import SR, sung
    from amp.export import guided as G
    from amp.project import workspace as W
    from tests.test_harmony_export import make_region

    (tmp_path / "a").mkdir()
    ok, text, _ = F._protected_export(make_region(), tmp_path / "a")
    assert ok, text
    wav = tmp_path / "x.wav"
    sf.write(wav, sung([(0.2, 1.0, 64)], 1.2), SR)
    folder = W.create_project(wav, tmp_path, "점검", audio_info={"duration": 1.2, "sample_rate": SR, "channels": 1})
    ok, text, _ = F._export_settings(folder)
    assert ok, text
    ok, text, _ = F._vibrato_export()
    assert ok and "없음" in text
    monkeypatch.setattr(G.Evidence, "blocking", lambda *_a: None)  # 엔진이 보호 구간을 보지 않게
    (tmp_path / "b").mkdir()
    assert not F._protected_export(make_region(), tmp_path / "b")[0]
