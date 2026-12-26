"""T35의 준비: 성부 음원 분리 실기기 점검 도구. 실제와 모의를 나눠 적고, 못 돌린 것은 미실행으로 적고, 틀린 결과를 통과로 적지 않는가. 실제 Windows·CUDA 결과가 아니다."""

import json
import os
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from amp.core.errors import AnalysisCancelled
from amp.devtools import voice_sep_check as C
from amp.devtools import windows_check as W
from amp.project import separation_store as SS
from tests.separation_fixture import make

sys.path.insert(0, "scripts")
T, H = os.environ.get("SONATLAS_VESPA_TRANSCRIBER_DIR", ""), os.environ.get("SONATLAS_VESPA_HEAD_DIR", "")


def check(**k):
    return C.SepCheck("채보기", "헤드", ("cpu",), (1,), 3, log=lambda *_: None, **k)


def test_without_the_weights_everything_is_marked_not_run(tmp_path, monkeypatch):
    monkeypatch.setattr(W, "_probe", lambda: {"torch": "2.16.0", "torch_cuda": None, "cuda_available": False})
    monkeypatch.setattr(C.SepCheck, "separate", lambda *_a, **_k: pytest.fail("모델이 없는데 실행함"))
    rep = C.run_all("", str(tmp_path / "없는 폴더"), log=lambda *_: None)
    assert [(r["device"], r["seconds"]) for r in rep["rows"]] == [(d, s) for d in ("cpu", "cuda") for s in (10, 30, 60, 120)] and all("PQ-STFT" in r["not_run"] and "헤드" in r["not_run"] for r in rep["rows"])
    assert {c["status"] for c in rep["checks"] if "점검 전체" in c["name"] or c["name"] in C.MANUAL} == {C.NOT_RUN}
    text = C.text(rep)
    assert "--separation-check" in text and "음질 평가 아님" in text and "실제 Windows" not in text.splitlines()[1]


def test_wrong_results_are_failures(tmp_path, monkeypatch):
    """취소했는데 결과가 남거나, 저장한 길이가 다르거나, 손상본을 실행하면 '통과'로 적지 않는다."""
    c = check()

    def leaves(self, wav, seconds, device, store, *, token=None, progress=None, **_k):
        if token is not None:
            progress(0.3, "성부 음원 분리 1/2")
            assert token.cancelled
            make(store, sr=8000)
            raise AnalysisCancelled("취소")
        return make(store, sr=8000)  # 언제나 같은 짧은 결과

    monkeypatch.setattr(C.SepCheck, "separate", leaves)
    c.edges(tmp_path, "cpu")
    got = {x["name"]: x["status"] for x in c.checks}
    assert len(got) == 12 and set(got.values()) == {C.FAIL}, got

    monkeypatch.setattr(C.shutil, "copytree", lambda s, d, **_k: (d.mkdir(), [(d / n).write_bytes(b"0123456789") for n in ("model.safetensors",)]))
    monkeypatch.setattr(C.SepCheck, "separate", lambda *_a, **_k: NS())
    c = check(linear=str(tmp_path))
    c.broken(tmp_path, "cpu")
    assert [x["status"] for x in c.checks] == [C.FAIL] * 4


def test_reopening_reuses_and_exports_the_stored_waves(tmp_path, monkeypatch):
    def separate(self, wav, seconds, device, store, *, force=True, folders=None, **_k):
        store.mkdir(parents=True, exist_ok=True)
        if force:
            return make(store)
        assert folders == ("", "")
        return SS.listing(store)[0]

    monkeypatch.setattr(C.SepCheck, "separate", separate)
    c = check()
    c.without_model(tmp_path, "cpu")
    assert c.checks[0]["status"] == C.OK and "샘플까지 같음" in c.checks[0]["detail"], c.checks


def test_mock_errors_stay_in_their_own_table(tmp_path):
    pytest.importorskip("torch")
    c = check()
    c.t = c.h = ""
    c.errors(tmp_path, False)
    how = {x["name"]: (x["how"], x["status"]) for x in c.checks}
    assert how["CUDA 메모리 부족 (예외를 꾸밈)"] == (C.MOCK, C.OK) and next(v for k, v in how.items() if k.startswith("디스크 부족"))[0] == C.MOCK
    env = dict.fromkeys(("app", "os", "torch", "torch_cuda", "driver", "gpu", "python", "cpus"), "x") | {"real_windows": False, "wine": True, "gpu_free_mb": 1, "gpu_total_mb": 2}
    real, fake = C.text({"env": env, "repeat": 3, "rows": [], "checks": c.checks}).split("모의로 일으킨 오류")
    assert "예외를 꾸밈" in fake and "예외를 꾸밈" not in real and "Wine (실제 Windows 아님)" in real


def test_other_models_are_marked_not_run_when_they_were_not_chosen(tmp_path):
    c = check(model_files={"checkpoint": str(tmp_path / "없음.ckpt")})
    c.after_others(tmp_path, "cpu")
    assert [(x["name"].split()[0], x["status"]) for x in c.checks] == [("RoFormer", C.NOT_RUN), ("M0TET", C.NOT_RUN)]


def test_menu_and_command_line_reach_the_check(monkeypatch, tmp_path):
    import addons

    typed, ran = iter(["v", "0"]), []
    with monkeypatch.context() as m:
        m.setattr("builtins.input", lambda _p="": next(typed))
        m.setattr(addons.subprocess, "run", lambda cmd, **_k: ran.append(cmd))
        assert addons.menu() == 0 and ran[0][2:] == ["--separation-check"]
    asked = []

    def run_all(t, h, device, seconds, repeat, linear, files):
        asked.append((t, h, device, seconds, repeat))
        return {"env": {"real_windows": False, "wine": False, "os": "x", "app": "1", "python": "3", "torch": "", "torch_cuda": "", "driver": "", "gpu": "", "cpus": 1}, "repeat": repeat,
                "rows": [{"device": "cpu", "seconds": 10, "error": "vespa_broken", "exit_code": None, "message": r"C:\Users\someone\head 폴더가 깨짐"}], "checks": []}

    monkeypatch.setattr(C, "run_all", run_all)
    assert W.main(["--no-probe", "--separation-check", "--vespa-transcriber", "가", "--vespa-head", str(tmp_path), "--device", "cpu", "--seconds", "10", "--repeat", "4", "--out", str(tmp_path)]) == 1
    assert asked == [("가", str(tmp_path), "cpu", [10], 4)]
    files = [*tmp_path.glob("sonatlas_windows_check_*")]
    assert len(files) == 2 and all("someone" not in f.read_text(encoding="utf-8-sig") and str(tmp_path) not in f.read_text(encoding="utf-8-sig") for f in files)
    assert json.loads(next(f for f in files if f.suffix == ".json").read_text(encoding="utf-8"))["separation_check"]["rows"][0]["error"] == "vespa_broken"


@pytest.mark.skipif(not (T and H), reason="SONATLAS_VESPA_TRANSCRIBER_DIR과 SONATLAS_VESPA_HEAD_DIR에 두 폴더를 지정하면 실제 가중치로 돌린다")
def test_real_weights_short_run(tmp_path):
    c = C.SepCheck(T, H, ("cpu",), (5,), 1, log=lambda *_: None)
    c.timing(tmp_path, "cpu", 5)
    r = c.rows[0]
    assert r["used_device"] == "cpu" and r["sounding"] >= 1 and r["ram_peak_mb"] > 100 and r["vram_allocated_mb"] is None and r["output_mb"] > 5, r
    c.broken(tmp_path, "cpu")
    c.without_model(tmp_path, "cpu")
    assert [x["status"] for x in c.checks] == [C.OK, C.OK, C.OK, C.NOT_RUN, C.OK], c.checks
    assert np.isfinite(r["write_s"]["median"])


def test_a_path_in_an_error_line_does_not_count_as_a_started_run():
    """폴더 이름이 '1/'로 끝나면 추론을 시작하기 전의 오류를 '시작했다'로 세어, 강제 종료 점검이 거짓으로 통과했다 (v0.7.5.2)."""
    import json

    line = lambda **k: (json.dumps(k, ensure_ascii=True) + "\n").encode()  # noqa: E731
    assert C.began(line(event="progress", fraction=0.05, message="성부 음원 분리 1/2"))
    assert not C.began(line(event="progress", fraction=0.05, message="오디오 디코딩 완료"))
    assert not C.began(line(event="error", code="internal", message="", detail="/work/old0751/amp/engine/worker.py"))
    assert not C.began(b"/work/old1/amp 1/2\n") and not C.began(b"[1]\n") and not C.began(b"")


def clicked(store, sr=44100):
    """30초 경계 하나에서 튀는 보관 결과. 모델 없이 만든다."""
    from tests.test_separation_fix import make as stored

    return stored(store, sr)[0]


def test_boundary_fix_is_timed_checked_and_calls_no_model(tmp_path, monkeypatch):
    c = check()
    clicked(tmp_path / f"분리 cpu 60 {C.J.OFFICIAL}")
    c.fixing(tmp_path, "cpu", 60)
    assert c.checks[-1]["status"] == C.OK, c.checks
    r = c.fixes[0]
    assert (r["joins"], r["clicked"], r["clicked_after"], r["outside"], r["calls"]) == (1, 1, 0, 0, 0) and r["again_s"]["n"] == 3 and r["applied"] >= 1
    from amp.engine import worker_client
    from amp.engine.harmony import repair as RP
    from amp.project import separation_fix as SF

    real = RP.run
    monkeypatch.setattr(worker_client, "_run_once", lambda *a, **k: None)

    def calls_model(s, *a, **k):
        worker_client.run_worker("harmony_separate", {}, None, None)
        return real(s, *a, **k)
    monkeypatch.setattr(RP, "run", calls_model)
    c.fixing(tmp_path, "cpu", 60)
    assert c.checks[-1]["status"] == C.FAIL and "모델 작업" in c.checks[-1]["detail"]
    monkeypatch.setattr(RP, "run", real)
    monkeypatch.setattr(SF.Fixed, "read", lambda self, i: self.base.read(i) + (i == 1) * 1e-3)
    c.fixing(tmp_path, "cpu", 60)
    assert c.checks[-1]["status"] == C.FAIL


def test_recovery_check_runs_without_a_model_and_fails_when_nothing_comes_back(tmp_path, monkeypatch):
    from amp.project import edit_recovery as ER

    c = check()
    c.recovery(tmp_path / "a")
    assert c.checks[-1]["status"] == C.OK and "4개" in c.checks[-1]["detail"], c.checks
    monkeypatch.setattr(ER, "apply", lambda now, copy, keys: now)
    c.recovery(tmp_path / "b")
    assert c.checks[-1]["status"] == C.FAIL


@pytest.mark.parametrize("cuda", (False, True))
def test_whole_run_reaches_the_end_with_and_without_a_gpu(tmp_path, monkeypatch, cuda):
    """CUDA가 없으면 '미실행' 줄이 먼저 들어간다. 그 줄에는 이은 방식이 없다. 30초를 넘는 점검이 거기서 멈추면 결과 파일이 남지 않는다."""
    from amp.devtools import windows_check as W
    from amp.engine.harmony import vespa as V

    done = []
    monkeypatch.setattr(W, "_probe", lambda: {})
    monkeypatch.setattr(C, "_env", lambda _p: {"torch": "2.16.0", "cuda": cuda, "real_windows": False, "wine": False})
    monkeypatch.setattr(V, "missing_text", lambda _f: "")
    monkeypatch.setattr(C.SepCheck, "timing", lambda self, _w, d, s, m: self.rows.append({"device": d, "seconds": s, "join": m, **({"error": "실패"} if (d, s) == ("cpu", 90) else {})}))
    monkeypatch.setattr(C.SepCheck, "fixing", lambda self, _w, d, s: done.append((d, s)))
    for name in ("edges", "known_click", "after_others", "broken", "errors", "without_model", "recovery"):
        monkeypatch.setattr(C.SepCheck, name, lambda self, *_a, n=name: done.append(n))
    rep = C.run_all("", "", seconds=(10, 60, 90, 120), repeat=1, log=lambda *_: None)
    fixed = [x for x in done if isinstance(x, tuple)]
    assert fixed == [("cpu", 60), ("cpu", 120)] + ([("cuda", 60), ("cuda", 90), ("cuda", 120)] if cuda else [])  # 분리가 실패한 길이는 고칠 것이 없다
    assert done[-1] == "recovery" and sum("not_run" in r for r in rep["rows"]) == (0 if cuda else 4)


def test_a_result_without_clicks_is_measured_on_a_copy_that_is_made_to_click(tmp_path):
    from tests.test_separation_fix import make as stored

    sr, n = 44100, 44100 * 4
    t = np.arange(n) / sr
    waves = np.stack([a * np.sin(2 * np.pi * f * t + 0.7) for a, f in ((0.3, 220.0), (0.2, 331.0), (0.0, 1.0), (0.0, 1.0), (0.0, 1.0))]).astype(np.float32)
    s, _at = stored(tmp_path / f"분리 cpu 60 {C.J.OFFICIAL}", sr, waves, 2 * sr)
    was = {f.name: f.read_bytes() for f in s.folder.iterdir()}
    c = check()
    c.fixing(tmp_path, "cpu", 60)
    real, mock = c.fixes
    assert [(x["how"], x["status"]) for x in c.checks] == [(C.REAL, C.OK), (C.MOCK, C.OK)], c.checks
    assert (real["mock"], real["clicked"], real["applied"]) == (False, 0, 0) and "만든 것이 없습니다" in c.checks[0]["detail"]
    assert (mock["mock"], mock["clicked"], mock["clicked_after"], mock["outside"]) == (True, 1, 0, 0) and mock["applied"] >= 1 and mock["kb"] > 0 and "사본" in c.checks[1]["name"]
    assert {f.name: f.read_bytes() for f in s.folder.iterdir()} == was
