"""v0.9.5 T149~T151: Windows에서 한 번에 돌리는 점검 묶음, GPU 오류 뒤 다시 실행(모의), 긴 음원 시험 도구.

여기서 도는 것은 도구가 맞게 돌고 아무것도 새지 않는지다. 실제 Windows와 CUDA의 결과가 아니다."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from amp.core.model import Note
from amp.devtools import kill_check as KC
from amp.devtools import long_run as LR
from amp.devtools import windows_all as WA
from amp.engine.dsp import separation as sep
from scripts import addons
from tests.test_stability import _install_fake_demucs

ROOT = Path(__file__).resolve().parents[1]
HOME = "C:\\" + "Users"  # 나눠 적는다. 소스 묶음 검사가 시험용 이름을 진짜 개인 폴더로 본다


# --- T149 설치·업그레이드 점검 묶음 ------------------------------------------------------------------

def test_t149_one_zip_without_names_or_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("USERNAME", "홍길동컴")
    files = {"요약.txt": f"프로젝트 {HOME}\\홍길동컴\\Documents\\노래\\a.wav 를 열었습니다", "진단.json": json.dumps({"path": "/home/kim/노래.wav", "n": 3}), "나쁜.log": "mail gildong@example.com"}
    kept, dropped = WA.bundle(files, tmp_path / "a.zip")
    assert kept == ["요약.txt", "진단.json"] and list(dropped) == ["나쁜.log"] and dropped["나쁜.log"] == ["전자우편"]
    with zipfile.ZipFile(tmp_path / "a.zip") as z:
        whole = "".join(z.read(n).decode("utf-8") for n in z.namelist())
    assert "홍길동" not in whole and "gildong" not in whole and "kim" not in whole and "a.wav" not in whole and '"n": 3' in whole
    assert WA.leftovers("이 컴퓨터는 Gildong-PC", ["gildong"]) == ["이름 1"] and WA.leftovers("깨끗한 글", ["gildong"]) == []


def test_t149_a_dead_step_does_not_stop_the_rest(tmp_path, monkeypatch):
    ran = []

    def fake(name, args, cwd, log, limit):
        ran.append((name, args))
        if name == "진단":
            return {"name": name, "code": 0xC0000005, "seconds": 1.0, "tail": ["접근 위반"]}
        out = Path(args[args.index("--out") + 1])
        out.write_text(json.dumps({"version": "x", "system": "시험", "cpus": 4, "songs": [], "failed": []}), encoding="utf-8")
        return {"name": name, "code": 0, "seconds": 2.0, "tail": []}

    monkeypatch.setattr(WA, "_run", fake)
    said = []
    rep, to = WA.run("quick", tmp_path, tests=False, play=False, log=said.append)
    assert [n for n, _a in ran] == ["진단", "긴 음원과 오래 쓰기", "강제 종료와 복구"] and "--diagnose" in ran[0][1] and all("--no-play" in a for _n, a in ran[:2])
    assert [r["code"] for r in rep["steps"]] == [0xC0000005, 0, 0, None]
    with zipfile.ZipFile(to) as z:
        t = z.read("요약.txt").decode("utf-8")
        assert {"요약.txt", "요약.json", "사람이 할 것.txt", "긴 음원.json", "진단.log"} <= set(z.namelist())
    assert "진단: 실패 (끝난 코드 3221225477)" in t and "시험: 미실행" in t and "VOX Factory" in t
    assert any("보내지 않았습니다" in x for x in said)


def test_t149_reachable_from_the_installed_menu_and_the_source_folder(monkeypatch, capsys):
    typed, ran = iter(["a", "AQ", "af", "0"]), []
    monkeypatch.setattr("builtins.input", lambda _p="": next(typed))
    monkeypatch.setattr(addons.subprocess, "run", lambda cmd, **_k: ran.append(cmd))
    assert addons.menu() == 0 and "모두 점검하고 묶음 하나로" in capsys.readouterr().out
    assert [c[2:] for c in ran] == [[], ["--quick"], ["--full"]] and all(Path(c[1]).name == "windows_all.py" and Path(c[1]).is_file() for c in ran)
    bat = (ROOT / "windows_all.bat").read_bytes()
    assert bat.isascii() and b"scripts\\windows_all.py" in bat
    monkeypatch.undo()
    got = subprocess.run([sys.executable, str(ROOT / "scripts/windows_all.py"), "--help"], capture_output=True, text=True, encoding="utf-8", env=os.environ | {"PYTHONIOENCODING": "utf-8"}, check=False)
    assert got.returncode == 0 and "--quick" in got.stdout


def test_t149_the_release_name_and_the_number_in_projects():
    """시험용 판은 화면과 파일 이름에 RC1 같은 말을 붙이고, 프로젝트에는 숫자만 적는다. 숫자가 아니면 옛 저장본을 가르는 코드가 모르는 판으로 본다."""
    import re

    import amp
    from amp.project.take_recovery import _version
    from installer import build_windows as B
    from scripts import source_bundle

    assert re.fullmatch(r"[0-9.]+", amp.__version__) and len(_version(amp.__version__)) >= 3
    assert B.app_version() == (amp.__version__, amp.VERSION_LABEL) and amp.VERSION_LABEL.startswith(amp.__version__)
    head = '__version__ = "0.9.9"\n__stage__ = "{}"  # 말\n'
    assert source_bundle.version_of({"amp/__init__.py": (head.format("RC1").encode(), False, 0)}) == "0.9.9-RC1"
    assert source_bundle.version_of({"amp/__init__.py": (head.format("").encode(), False, 0)}) == "0.9.9"


def test_t149_killed_while_saving_the_project_still_opens(tmp_path):
    """저장과 자동 저장 도중에 실제로 끝낸다. 여기서는 두 번씩만 하고, 많이 하는 것은 windows_all이나 kill_check --trials 60으로 한다."""
    out = tmp_path / "r.json"
    p = subprocess.run([sys.executable, "-m", "amp.devtools.kill_check", "--trials", "2", "--out", str(out)], cwd=ROOT, env=os.environ | {"QT_QPA_PLATFORM": "offscreen", "PYTHONIOENCODING": "utf-8"},
                       capture_output=True, text=True, encoding="utf-8", timeout=240, check=False)
    assert p.returncode == 0, p.stdout[-1500:] + p.stderr[-1500:]
    d = json.loads(out.read_text(encoding="utf-8"))
    assert {k: (r["trials"], sum(r["found"].values()), r["bad"]) for k, r in d["kinds"].items()} == {"save": (2, 2, []), "autosave": (2, 2, [])}
    assert str(tmp_path) not in out.read_text(encoding="utf-8") and len(KC.lines(d)) == 2


def test_t149_the_kill_check_sees_a_broken_save():
    """어긋난 저장을 통과로 세지 않는다: 두 값이 다른 저장의 것, 옮기지 않은 음표가 바뀜, 음표가 빠짐."""
    was = [Note(f"n{k}", 0.05 * k, 0.05 * k + 0.04, 60) for k in range(5)]
    st = KC.states(6)
    left = lambda a, c, drop=0, other=60: [Note(n.id, n.start, n.end, {"n0": a, "n1": c}.get(n.id, other)) for n in was[: len(was) - drop]]  # noqa: E731
    assert KC.judge(left(*st[5]), was, 5) == "마지막으로 마친 것" and KC.judge(left(*st[6]), was, 5) == "쓰던 것"
    assert KC.judge(left(st[5][0], st[6][1] + 1), was, 5) == KC.judge(left(*st[5], drop=1), was, 5) == KC.judge(left(*st[5], other=61), was, 5) == KC.judge(left(*st[3]), was, 5) == ""
    assert "어긋난 것 1개: 3: 다시 열리지 않음" in KC.line("save", {"trials": 4, "found": {"쓰던 것": 3}, "bad": ["3: 다시 열리지 않음"]})


# --- T150 GPU 오류 뒤 다시 실행 (모의) -----------------------------------------------------------------

def test_t150_mock_after_a_gpu_error_the_same_app_can_run_again(monkeypatch):
    """모의: 실제 CUDA가 아니다. 메모리가 모자라면 CPU로 넘어가고, 메모리가 돌아오면 다음 실행은 다시 GPU를 쓴다. 실제 것은 windows_check --diagnose가 잰다."""
    torch = pytest.importorskip("torch")
    used, full = [], [True]

    def apply_model(model, x, device=None, **kw):
        used.append(device)
        if device == "cuda" and full[0]:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return torch.full((1, 4, *x.shape[1:]), 0.25)

    _install_fake_demucs(monkeypatch, apply_model)
    monkeypatch.setattr(sep, "choose_device", lambda requested: ("cpu", "") if requested == "cpu" else ("cuda", ""))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    x = np.zeros((2, 4410), np.float32)
    runs = []
    for want, busy in (("auto", True), ("auto", False), ("cpu", False), ("auto", False)):
        full[0] = busy
        sources, info = sep._run_demucs("htdemucs", x, want, lambda f, m: None)
        runs.append((info["device"], bool(info.get("note")), float(sources["vocals"].flat[0])))
    assert used == ["cuda", "cpu", "cuda", "cpu", "cuda"]
    assert [r[0] for r in runs] == ["cpu", "cuda", "cpu", "cuda"] and [r[1] for r in runs][0] and len({r[2] for r in runs}) == 1


def test_t150_mock_the_lyrics_model_that_does_not_fit_falls_back_to_the_cpu(monkeypatch, tmp_path):
    """모의. 정렬 모델을 GPU에 올리는 도중에 모자라면 'internal' 오류로 끝났다 (2026-12-30에 찾음). 계산하다 모자란 때와 같이 CPU로 끝내고 알린다. 다른 오류는 그대로 낸다."""
    torch = pytest.importorskip("torch")
    from amp.engine import worker as W
    from amp.engine.dsp import separation as SEP
    from amp.lyrics import mms

    loads, error = [], [torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 20.00 MiB")]

    def load(_dir, device):
        loads.append(device)
        if device == "cuda" and error[0] is not None:
            raise error[0]
        return torch.nn.Identity()
    monkeypatch.setattr(mms, "load", load)
    monkeypatch.setattr(mms, "is_downloaded", lambda _d: True)
    monkeypatch.setattr(mms, "emissions", lambda model, y, device, tell: np.zeros((50, len(mms.LABELS)), np.float32))
    monkeypatch.setattr(W, "_vocals_16k", lambda _p: np.zeros(16000, np.float32))
    monkeypatch.setattr(SEP, "choose_device", lambda _d: ("cuda", ""))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    args = {"input": "", "model_dir": "", "out_dir": str(tmp_path), "device": "cuda"}
    first = W.cmd_emissions(args)
    error[0] = None
    again = W.cmd_emissions(args)
    assert loads == ["cuda", "cpu", "cuda"]
    assert first["device"] == "cpu" and "메모리가 부족" in first["note"] and again["device"] == "cuda" and again["note"] == ""
    error[0] = RuntimeError("size mismatch")
    with pytest.raises(RuntimeError, match="size mismatch"):
        W.cmd_emissions(args)


# --- T151 긴 음원 ------------------------------------------------------------------------------------

def test_t151_the_long_run_tool_drives_the_real_window(tmp_path):
    """6초 곡으로 모든 단계를 한 번. 5·30·60분은 같은 도구로 따로 돌린다 (docs/eval_v100/stability.md)."""
    out = tmp_path / "r.json"
    env = os.environ | {"QT_QPA_PLATFORM": "offscreen", "PYTHONIOENCODING": "utf-8", "HOME": str(tmp_path / "home")}
    p = subprocess.run([sys.executable, "-m", "amp.devtools.long_run", "--minutes", "0.1", "--full", "--opens", "4", "--soak", "0.15", "--no-play", "--out", str(out)], cwd=ROOT, env=env,
                       capture_output=True, text=True, encoding="utf-8", timeout=240, check=False)
    assert p.returncode == 0, p.stdout[-1500:] + p.stderr[-1500:]
    d = json.loads(out.read_text(encoding="utf-8"))
    s = d["songs"][0]
    assert s["edits_restored"] and s["save"]["ok"] and s["close"]["files_held"] == 0 and len(s["cancel"]) == 4 and all(c.get("children_after", 0) == 0 for c in s["cancel"]) and s["notes"] == 10
    assert d["reopen"]["times"] == 4 and d["reopen"]["files_held"] == 0 and d["soak"]["notes_unchanged"] and d["soak"]["slow"] == [] and d["app_errors"] == [] and d["failed"] == []
    assert s["ui_seek"]["n"] >= 20 and s["ui_edit"]["n"] >= 10  # 동작마다 잰다. 실제 Windows에서 찾아가기 스무 번이 멈춤 하나로 합쳐졌다 (2026-12-30)
    assert isinstance(d["stalls"], list) and not any("write_song" in json.dumps(r["where"]) for r in d["stalls"])  # 도구가 음원을 만드는 동안은 앱의 멈춤이 아니다
    assert str(tmp_path) not in out.read_text(encoding="utf-8")  # 경로를 적지 않는다
    assert "긴 음원과 오래 쓰기" in p.stdout and "0.1분" in LR.text(d)


def test_t151_a_long_stall_names_the_function_it_was_in():
    """0.3초를 막으면 그 함수의 이름이 남고, 도구가 스스로 멈춘 동안(quiet)은 남지 않는다."""
    import time

    bench = type("B", (), {"_last": time.perf_counter(), "t0": time.perf_counter()})()
    w = LR.Watch(bench)
    w.start()

    def slow_part():
        time.sleep(0.35)
    for quiet in (False, True):
        w.quiet, since = quiet, bench._last
        slow_part()
        bench._last = time.perf_counter()
        w.note((bench._last - since) * 1000, since)
    w.done.set()
    assert len(w.rows) == 1 and w.rows[0]["ms"] >= 340 and "slow_part" in w.rows[0]["where"][0]["stack"] and "/" not in w.rows[0]["where"][0]["stack"].split(" < ")[0]


def test_t151_cancel_is_heard_while_reading_long_stems(tmp_path):
    """v0.9.5: 분리 결과를 읽고 보컬이 있는지 보는 동안에는 취소를 보지 않아, 30·60분 곡에서 취소가 1.4초 걸렸다."""
    import soundfile as sf

    from amp.engine import features, stems

    sr, x = 8000, (np.random.default_rng(0).standard_normal((3_000_000, 2)) * 0.1).astype(np.float32)
    for n in stems.STEM_NAMES:
        sf.write(tmp_path / f"{n}.wav", x, sr, subtype="PCM_24")
    m = type("M", (), {"files": {n: {"path": f"{n}.wav"} for n in stems.STEM_NAMES}})
    seen = []
    got = stems.load(tmp_path, m, lambda: seen.append(1))
    assert len(seen) == 6 and got["vocals"].samples.flags["C_CONTIGUOUS"]  # 1,048,576프레임마다
    np.testing.assert_array_equal(got["vocals"].samples, sf.read(tmp_path / "vocals.wav", dtype="float32", always_2d=True)[0])

    class Stop(Exception):
        pass

    def after(k):
        left = [k]

        def check():
            left[0] -= 1
            if left[0] < 0:
                raise Stop
        return check

    with pytest.raises(Stop):
        stems.load(tmp_path, m, after(2))
    with pytest.raises(Stop):
        features.vocal_presence(x[:, 0], x[:, 1], sr, after(3))
    assert features.vocal_presence(x[:, 0], x[:, 1], sr) == features.vocal_presence(x[:, 0], x[:, 1], sr, lambda: None)


def test_t151_trend_drops_the_warm_up_and_keeps_the_slope():
    rows = [{"t_s": 10.0 * k, "rss_mb": 500.0 + (200 if k < 30 else 0) + k * 10 / 360} for k in range(240)]  # 40분. 앞 5분은 높다가 내려오고 그 뒤로 시간마다 10MB씩 는다
    got = LR.trend(rows)
    assert got["dropped_s"] == pytest.approx(597.5, abs=5) and got["per_hour"] == pytest.approx(10.0, abs=0.1) and got["max"] > 700
    assert LR.trend(rows[:3]) == {"points": 3, "reason": "점이 모자람"}


@pytest.mark.skipif(os.name != "nt" and not sys.platform.startswith("linux"), reason="Windows와 리눅스에서만 잰다")
def test_t151_resources_are_measured_on_this_system():
    r = LR.resources()
    assert "error" not in r and r["rss_mb"] > 10 and r["threads"] >= 1 and r["handles"] > 0 and r["peak_mb"] >= r["rss_mb"] * 0.9
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        assert LR.resources()["children"] >= r["children"] + 1
    finally:
        p.kill()
        p.wait()
