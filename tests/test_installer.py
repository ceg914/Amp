"""Windows 설치 파일(installer/, scripts/addons.py): 재료 목록·이름·안내 문구가 앱과 맞는지. Setup.exe 자체는 만들지 않는다."""

from __future__ import annotations

import ast
import importlib.util
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from amp.core import install_hints as H

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[name] = mod  # dataclass가 모듈을 찾는다
    spec.loader.exec_module(mod)
    return mod


addons = _load("sonatlas_addons", ROOT / "scripts" / "addons.py")
build = _load("sonatlas_build_windows", ROOT / "installer" / "build_windows.py")
NSI = (ROOT / "installer" / "sonatlas.nsi").read_text(encoding="utf-8")


def _locked() -> dict[str, str]:
    lines = [ln for ln in (ROOT / "installer" / "windows-lock.txt").read_text(encoding="utf-8").splitlines() if ln and ln[0] != "#"]
    rows = [re.fullmatch(r"([a-z0-9-]+)==(\S+) --hash=sha256:[0-9a-f]{64}", ln) for ln in lines]
    assert all(rows), "모든 줄에 버전과 해시가 있어야 한다"
    return {m.group(1): m.group(2) for m in rows}


def test_lock_covers_requirements_and_leaves_out_unused_qt():
    from packaging.requirements import Requirement

    locked = _locked()
    for ln in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        if ln.strip() and not ln.startswith("#"):
            r = Requirement(ln)
            assert r.specifier.contains(locked[build.norm(r.name)]), ln
    assert not build.LEFT_OUT & set(locked) and build.VC_RUNTIME in locked
    assert not {"torch", "demucs", "openai-whisper", "torchcrepe"} & set(locked)  # PyTorch·모델은 Setup에 넣지 않는다


def test_kept_qt_modules_cover_what_the_app_imports():
    """앱이 새 Qt 모듈을 쓰면 QT_MODULES에도 넣어야 한다. 빠지면 Setup 판에서만 실행되지 않는다."""
    used: set[str] = set()
    for p in (ROOT / "amp").rglob("*.py"):
        for n in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if isinstance(n, ast.ImportFrom) and n.module and n.module.startswith("PySide6."):
                used.add(n.module.split(".")[1])
            elif isinstance(n, ast.ImportFrom) and n.module == "PySide6":
                used |= {a.name for a in n.names if a.name.startswith("Qt")}
            elif isinstance(n, ast.Import):
                used |= {a.name.split(".")[1] for a in n.names if a.name.startswith("PySide6.")}
    assert used and used <= set(build.QT_MODULES), used - set(build.QT_MODULES)


def test_build_requires_files_the_app_needs_at_run_time():
    # librosa는 실행 중에 __init__.pyi를 읽는다. 용량을 줄이려고 지웠다가 분석이 되지 않던 것을 Wine 시험에서 찾았다
    assert "lib/librosa/__init__.pyi" in build.MUST_HAVE and "runtime/msvcp140.dll" in build.MUST_HAVE
    for f in build.MUST_HAVE:
        if f.startswith("app/") and f != "app/bundled.txt":
            assert (ROOT / f[4:]).is_file(), f


def test_build_folder_paths_do_not_ship(tmp_path):
    """pip이 direct_url.json에 적는 휠의 폴더 (본인 PC에서 지으면 Windows 사용자 이름)가 설치 파일에 들어가지 않는다."""
    home = tmp_path / "사용자 홍길동" / "cache"
    stage = tmp_path / "stage"
    info = stage / "lib" / "mido-1.3.3.dist-info"
    info.mkdir(parents=True)
    url = (home / "wheels" / "mido-1.3.3-py3-none-any.whl").as_uri()
    (info / "direct_url.json").write_text(json.dumps({"url": url}), encoding="utf-8")
    (info / "METADATA").write_text("Name: mido\n", encoding="utf-8")
    keep = "mido/__init__.py,sha256=aa,10\nmido-1.3.3.dist-info/METADATA,sha256=bb,11\n"
    (info / "RECORD").write_text(keep + "mido-1.3.3.dist-info/direct_url.json,sha256=cc,99\n", encoding="utf-8")
    with pytest.raises(SystemExit) as e:  # 지우기 전에는 검사가 막는다 (퍼센트로 바뀐 한글 경로도)
        build.check_no_build_paths(stage, [home])
    assert "lib/mido-1.3.3.dist-info/direct_url.json" in str(e.value) and "홍길동" not in str(e.value)
    assert build.drop_direct_urls(stage / "lib") == 1
    assert not (info / "direct_url.json").exists() and (info / "RECORD").read_text(encoding="utf-8") == keep
    build.check_no_build_paths(stage, [home])
    (stage / "launcher.exe").write_bytes(b"MZ\0" + str(home).encode("utf-16-le"))  # 실행 파일 안의 넓은 글자도 본다
    with pytest.raises(SystemExit):
        build.check_no_build_paths(stage, [home])


def test_names_match_between_launcher_app_and_setup():
    from amp.app.main import APP_USER_MODEL_ID, ICON_PATH

    c = (ROOT / "installer" / "launcher.c").read_text(encoding="utf-8")
    assert re.search(r'#define APP_ID L"([^"]+)"', c).group(1) == APP_USER_MODEL_ID
    assert Path(ICON_PATH) == build.ICON and build.ICON.is_file()
    assert {a.key: a.name for a in addons.ADDONS} == H.ADDON_NAMES
    keys = re.findall(r'!insertmacro ADDON "([a-z_]+)"', NSI)
    assert keys and set(keys) <= set(addons.BY_KEY)
    for a in addons.ADDONS:
        assert (ROOT / "scripts" / a.script).is_file() and set(a.needs) <= set(addons.BY_KEY)


def test_setup_and_uninstall_only_delete_program_folders():
    removed = re.findall(r'^\s*RMDir\s+/r\s+(?:/REBOOTOK\s+)?"([^"]+)"', NSI, re.MULTILINE)
    assert removed and set(removed) <= {rf"$INSTDIR\{d}" for d in ("app", "lib", "licenses", "runtime")}
    assert "Software\\SONATLAS\"" not in NSI.replace("HKCU\\Software\\SONATLAS에", "")  # 앱 설정(QSettings) 키는 지우지 않는다
    assert re.search(r"!define REG_SETUP \"Software\\SONATLAS-Setup\"", NSI)
    for n in ("AppData", "LOCALAPPDATA\\SONATLAS", "DOCUMENTS"):
        assert n not in NSI


def test_plan_installs_missing_prerequisite_first():
    order = [a.key for a in addons.plan(["lyrics", "pitch"], is_installed=lambda a: False)]
    assert order == ["separation", "lyrics", "pitch"]
    assert [a.key for a in addons.plan(["lyrics"], is_installed=lambda a: True)] == ["lyrics"]
    assert [a.key for a in addons.plan(["pron_japanese"], is_installed=lambda a: False)] == ["pron_japanese"]
    assert [a.key for a in addons.plan(["lyrics", "separation"], is_installed=lambda a: True)] == ["separation", "lyrics"]


def test_menu_input_and_commands():
    assert addons.parse_choice("1 2") == (["separation", "lyrics"], None)
    assert addons.parse_choice("1 CU126") == (["separation"], "cu126")
    assert addons.parse_choice("1,1") == (["separation"], None)
    assert addons.parse_choice("9") is None and addons.parse_choice("cu126") is None and addons.parse_choice("x") is None
    cmd = addons.command(addons.BY_KEY["separation"], "cu130", "py")
    assert cmd[0] == "py" and cmd[1].endswith("install_separation.py") and cmd[-2:] == ["--build", "cu130"]
    assert "--build" not in addons.command(addons.BY_KEY["lyrics"], "cu130", "py")


def test_menu_runs_checks(monkeypatch, capsys):
    typed, ran = iter(["g", "t", "TS", "0"]), []
    monkeypatch.setattr("builtins.input", lambda _p="": next(typed))
    monkeypatch.setattr(addons.subprocess, "run", lambda cmd, **_k: ran.append(cmd))
    assert addons.menu() == 0
    assert [c[2:] for c in ran] == [[], ["--run"], ["--run", "--separate"]]
    assert all(c[1].endswith("windows_check.py") for c in ran) and "기능 점검" in capsys.readouterr().out


def test_failed_prerequisite_skips_dependents_and_reports(capsys, monkeypatch):
    monkeypatch.setattr(addons, "installed", lambda a, *_: False)
    monkeypatch.setattr(addons, "plan", lambda keys: [addons.BY_KEY["separation"], addons.BY_KEY["lyrics"]])
    ran = []
    assert addons.install(["lyrics"], run=lambda cmd, env: ran.append(cmd) or SimpleNamespace(returncode=1)) is False
    assert len(ran) == 1  # 가사 인식은 시도하지 않는다
    out = capsys.readouterr().out
    assert "보컬 분리: 실패" in out and "가사 인식: 실패" in out
    with pytest.raises(SystemExit):
        addons.main(["--install", "없는것"])


def test_hints_for_setup_install(tmp_path):
    assert H.located("separation", "nt", is_bundled=True) == "도움말 메뉴의 '추가 기능 설치 > 보컬 분리' 항목"
    assert H.script("run", "nt", is_bundled=True) == "SONATLAS Setup"
    assert H.located("separation", "nt", is_bundled=False) == "저장소 폴더의 install_separation.bat"
    assert not H.bundled() and H.launcher() is None  # 저장소에는 표시 파일이 없다
    app = tmp_path / "app"
    app.mkdir()
    (app / H.BUNDLE_MARK).write_text("x")
    assert H.bundled(app) and H.launcher(app) is None
    (tmp_path / "SONATLAS.exe").write_text("x")
    assert H.launcher(app) == str(tmp_path / "SONATLAS.exe")


def test_missing_package_message_for_setup_install(tmp_path):
    from amp.__main__ import help_message

    (tmp_path / "bundled.txt").write_text("x")
    msg = help_message(["librosa"], repo_root=str(tmp_path))
    assert "librosa" in msg and "SONATLAS Setup을 다시 실행" in msg and "pip" not in msg
