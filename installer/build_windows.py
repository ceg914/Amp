"""Windows용 SONATLAS-Setup.exe를 만든다 (리눅스에서 실행).

    sudo apt-get install nsis gcc-mingw-w64-x86-64
    pip install pefile packaging
    python installer/build_windows.py --out dist

만드는 방법
- runtime\\ : python.org와 같은 공식 CPython (NuGet 'python' 패키지, 해시 고정). pip이 들어 있어 추가 기능을 나중에 설치할 수 있다.
- lib\\     : requirements.txt의 패키지 (windows-lock.txt로 버전·해시 고정). PySide6는 앱이 쓰는 부분만 남긴다.
- app\\     : 커밋된 amp·scripts·설치 목록. 작업 폴더에 커밋하지 않은 변경이 있으면 멈춘다 (--allow-dirty로 넘어감).
- SONATLAS.exe : launcher.c. runtime\\python.exe -m amp 를 켠다.
추가 기능은 runtime\\Lib\\site-packages에 설치된다. lib와 나눠 두었으므로 새 판을 덮어 설치해도 남는다.
PyTorch·모델 파일은 넣지 않는다.
"""

from __future__ import annotations

import argparse
import compileall
import hashlib
import re
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from email.parser import Parser
from itertools import chain
from pathlib import Path
from urllib.parse import quote

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LOCK = HERE / "windows-lock.txt"
ICON = ROOT / "amp" / "app" / "theme" / "icons" / "sonatlas.ico"

PYTHON_VERSION = "3.13.17"
PYTHON_SHA256 = "dce409744b088f94c6e37ba41f8100c384c27e029e843237364c602d30d475e5"
PYTHON_URL = f"https://api.nuget.org/v3-flatcontainer/python/{PYTHON_VERSION}/python.{PYTHON_VERSION}.nupkg"
PY_MINOR = ".".join(PYTHON_VERSION.split(".")[:2])
PLATFORM_ARGS = ["--only-binary=:all:", "--platform", "win_amd64", "--python-version", PY_MINOR, "--implementation", "cp",
                 "--abi", "cp" + PY_MINOR.replace(".", ""), "--abi", "abi3", "--abi", "none"]
MARKER_ENV = {"os_name": "nt", "sys_platform": "win32", "platform_system": "Windows", "platform_machine": "AMD64",
              "python_version": PY_MINOR, "python_full_version": PYTHON_VERSION, "implementation_name": "cpython",
              "platform_python_implementation": "CPython", "extra": ""}
LEFT_OUT = {"pyside6-webengine", "pyside6-pdf"}  # 앱이 쓰지 않는 큰 부분
# Visual C++ 런타임. numba는 msvcp140, PyTorch는 vcruntime140_threads까지 요구하는데 새 PC에는 없을 수 있다.
# python.exe 옆에 두면 모든 확장 모듈이 찾는다. Python에 든 vcruntime140과 같은 판이어야 한다
VC_RUNTIME = "msvc-runtime"
VC_DLLS = ("concrt140", "msvcp140", "msvcp140_1", "msvcp140_2", "msvcp140_atomic_wait", "msvcp140_codecvt_ids", "vcomp140",
           "vcruntime140_threads")

# 앱이 쓰는 Qt 모듈과 플러그인. 여기서 DLL 의존을 따라가 필요한 것만 남긴다 (tests/test_installer.py가 앱의 import와 비교)
QT_MODULES = ("QtCore", "QtGui", "QtWidgets", "QtMultimedia", "QtNetwork", "QtSvg")
QT_PLUGINS = ("platforms/qwindows.dll", "platforms/qoffscreen.dll", "styles/qmodernwindowsstyle.dll", "iconengines/qsvgicon.dll",
              "imageformats/qico.dll", "imageformats/qjpeg.dll", "imageformats/qsvg.dll",
              "multimedia/ffmpegmediaplugin.dll", "multimedia/windowsmediaplugin.dll")
PRUNE_RUNTIME = ("include", "libs", "Lib/idlelib", "Lib/turtledemo", "Lib/ensurepip", "Lib/venv", "Lib/test")
# 없어도 되는 연결: numba의 병렬 처리 방식 후보 (TBB가 없으면 다른 방식을 쓴다)
OPTIONAL_IMPORTS = {("tbb12.dll", "lib/numba/np/ufunc/tbbpool")}
# 설치 폴더에 꼭 있어야 하는 파일 (git에 등록하지 않은 새 파일은 app에 들어가지 않는다)
MUST_HAVE = ("app/amp/__main__.py", "app/amp/engine/worker.py", "app/amp/app/theme/icons/sonatlas.ico", "app/scripts/addons.py",
             "app/scripts/install_separation.py", "app/scripts/install_lyrics.py", "app/scripts/install_pitch.py",
             "app/scripts/windows_check.py", "app/amp/devtools/feature_check.py", "app/amp/devtools/acoustic_cases.py",
             "app/amp/engine/acoustics/refine.py", "app/amp/engine/acoustics/breath2.py", "app/requirements-separation.txt", "app/requirements-lyrics.txt", "app/bundled.txt",
             "runtime/python.exe", "runtime/Lib/site-packages/sonatlas.pth", "runtime/Lib/site-packages/pip/__main__.py",
             "runtime/msvcp140.dll", "lib/librosa/__init__.pyi", "lib/PySide6/plugins/platforms/qwindows.dll", "licenses/THIRD_PARTY_NOTICES.txt")
TEST_DIRS_OF = ("numpy", "scipy", "sklearn", "numba", "llvmlite", "joblib")
# Windows에 원래 있는 DLL (Windows 10 1809 이상). 이 밖의 DLL이 설치 폴더 안에 없으면 빌드를 멈춘다
SYSTEM_DLLS = {
    "advapi32", "authz", "avrt", "bcrypt", "bcryptprimitives", "cabinet", "cfgmgr32", "combase", "comctl32",
    "comdlg32", "crypt32", "cryptbase", "d3d11", "d3d12", "d3d9", "dbghelp", "dnsapi", "dwmapi", "dwrite", "dxgi",
    "dxva2", "evr", "gdi32", "icuuc", "imm32", "iphlpapi", "kernel32", "mf", "mfplat", "mfreadwrite", "mpr", "mscms",
    "msi", "msvcrt", "ncrypt", "netapi32", "normaliz", "ntdll", "ole32", "oleaut32", "pdh", "powrprof", "propsys",
    "psapi", "rpcrt4", "secur32", "setupapi", "shell32", "shlwapi", "ucrtbase", "uiautomationcore", "user32",
    "userenv", "uxtheme", "version", "winhttp", "winmm", "wintrust", "ws2_32", "wtsapi32",
}


def run(cmd: list, **kw) -> None:
    print("  $", " ".join(map(str, cmd))[:220], flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def app_version() -> tuple[str, str]:
    """(숫자만 있는 버전, 화면에 보이는 이름). 정식판이 아니면 이름에 'RC1' 같은 말이 붙는다 (v0.9.9)."""
    s = (ROOT / "amp" / "__init__.py").read_text(encoding="utf-8")
    number, stage = (re.search(rf'^{k} = "([^"]*)"', s, re.MULTILINE).group(1) for k in ("__version__", "__stage__"))
    return number, f"{number} {stage}".strip()


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


# --- 재료 받기 ------------------------------------------------------------------------------------


def fetch_python(cache: Path) -> Path:
    dst = cache / f"python.{PYTHON_VERSION}.nupkg"
    if not dst.exists() or sha256(dst) != PYTHON_SHA256:
        print("Python 받는 중:", PYTHON_URL)
        with urllib.request.urlopen(PYTHON_URL) as r, open(dst, "wb") as f:
            shutil.copyfileobj(r, f)
    got = sha256(dst)
    if got != PYTHON_SHA256:
        raise SystemExit(f"Python 패키지 해시가 다릅니다: {got}")
    return dst


def fetch_wheels(cache: Path) -> list[Path]:
    d = cache / "wheels"
    d.mkdir(parents=True, exist_ok=True)
    run([sys.executable, "-m", "pip", "download", "-q", "--no-deps", "--require-hashes", "-d", d, *PLATFORM_ARGS, "-r", LOCK])
    want = {(norm(m.group(1)), m.group(2)) for ln in LOCK.read_text(encoding="utf-8").splitlines()
            if (m := re.match(r"([A-Za-z0-9_.-]+)==(\S+)", ln))}
    out = [w for w in sorted(d.glob("*.whl")) if (norm(w.name.split("-")[0]), w.name.split("-")[1]) in want]
    if len(out) != len(want):
        raise SystemExit(f"휠 {len(want)}개가 필요한데 {len(out)}개만 있습니다.")
    return out


def update_lock(cache: Path) -> None:
    d = cache / "lock"
    shutil.rmtree(d, ignore_errors=True)
    run([sys.executable, "-m", "pip", "download", "-q", "-d", d, *PLATFORM_ARGS, "-r", ROOT / "requirements.txt", VC_RUNTIME])
    rows = sorted((norm(md["Name"]), md["Version"], sha256(w)) for w in d.glob("*.whl") if norm((md := metadata(w))["Name"]) not in LEFT_OUT)
    head = [ln for ln in LOCK.read_text(encoding="utf-8").splitlines() if ln.startswith("#")]
    LOCK.write_text("\n".join(head + [f"{n}=={v} --hash=sha256:{h}" for n, v, h in rows]) + "\n", encoding="utf-8")
    check_requirements([w for w in d.glob("*.whl") if norm(metadata(w)["Name"]) not in LEFT_OUT])
    print(f"{LOCK}: {len(rows)}개")


def metadata(wheel: Path):
    with zipfile.ZipFile(wheel) as z:
        name = next(n for n in z.namelist() if n.count("/") == 1 and n.endswith(".dist-info/METADATA"))
        return Parser().parsestr(z.read(name).decode("utf-8"))


def check_requirements(wheels: list[Path]) -> None:
    """pip은 --platform을 줘도 'platform_system == "Windows"' 같은 조건을 지금 컴퓨터(리눅스) 기준으로 읽는다.
    Windows에서만 필요한 패키지가 빠지지 않았는지 Windows 기준으로 다시 확인한다."""
    from packaging.requirements import Requirement

    have = {norm(md["Name"]): md["Version"] for md in map(metadata, wheels)}
    top = [ln for ln in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
    bad = []
    for who, line in chain((("requirements.txt", r) for r in top),
                           ((md["Name"], r) for md in map(metadata, wheels) for r in md.get_all("Requires-Dist") or [])):
        r = Requirement(line)
        if (r.marker and not r.marker.evaluate(MARKER_ENV)) or norm(r.name) in LEFT_OUT:
            continue
        v = have.get(norm(r.name))
        if v is None or not r.specifier.contains(v, prereleases=True):
            bad.append(f"{who} → {line} (있는 것: {v})")
    if bad:
        raise SystemExit("Windows에서 필요한 패키지가 빠졌습니다:\n  " + "\n  ".join(bad))


# --- 설치 폴더 꾸미기 --------------------------------------------------------------------------------


def stage_runtime(nupkg: Path, stage: Path) -> None:
    dst = stage / "runtime"
    with zipfile.ZipFile(nupkg) as z:
        for i in z.infolist():
            if i.filename.startswith("tools/") and not i.is_dir():
                p = dst / i.filename[len("tools/"):]
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(z.read(i))
    for rel in PRUNE_RUNTIME:
        shutil.rmtree(dst / rel, ignore_errors=True)
    # site-packages 뒤에 lib와 app을 붙인다. 추가 기능이 더 새 판을 설치하면 그쪽이 먼저 쓰인다
    (dst / "Lib" / "site-packages" / "sonatlas.pth").write_text("..\\..\\..\\lib\n..\\..\\..\\app\n", encoding="ascii")


def stage_vc_runtime(wheel: Path, stage: Path) -> None:
    dst = stage / "runtime"
    with zipfile.ZipFile(wheel) as z:
        files = {n.rsplit("/", 1)[-1]: n for n in z.namelist() if "/data/Scripts/" in n}
        if hashlib.sha256(z.read(files["vcruntime140.dll"])).hexdigest() != sha256(dst / "vcruntime140.dll"):
            raise SystemExit("Python에 든 Visual C++ 런타임과 msvc-runtime의 판이 다릅니다. windows-lock.txt와 PYTHON_VERSION을 맞추세요.")
        for name in VC_DLLS:
            (dst / f"{name}.dll").write_bytes(z.read(files[f"{name}.dll"]))


def stage_lib(wheels: list[Path], stage: Path) -> None:
    dst = stage / "lib"
    run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--no-index", "--no-compile", "--no-warn-script-location",
         "--target", dst, *PLATFORM_ARGS, *(w for w in wheels if norm(w.name.split("-")[0]) != VC_RUNTIME)])
    shutil.rmtree(dst / "bin", ignore_errors=True)
    prune_pyside(dst)
    for pkg in TEST_DIRS_OF:
        for t in sorted((dst / pkg).rglob("tests"), key=lambda p: len(p.parts)):
            shutil.rmtree(t, ignore_errors=True)
    # .pyi는 지우지 않는다: librosa가 실행 중에 __init__.pyi를 읽어 하위 모듈을 찾는다 (lazy_loader.attach_stub)
    for p in chain(dst.rglob("*.lib"), dst.rglob("*.pdb")):
        p.unlink()
    drop_direct_urls(dst)


def drop_direct_urls(lib: Path) -> int:
    """pip은 파일로 설치한 패키지마다 그 파일이 있던 폴더를 direct_url.json에 적는다. 본인 PC에서 지으면 사용자 이름이 배포된다. 지운 수를 돌려준다."""
    found = sorted(lib.glob("*.dist-info/direct_url.json"))
    for p in found:
        p.unlink()
        record = p.with_name("RECORD")
        if record.is_file():
            lines = record.read_text(encoding="utf-8").splitlines(keepends=True)
            record.write_text("".join(ln for ln in lines if not ln.startswith(f"{p.parent.name}/direct_url.json,")), encoding="utf-8", newline="")
    return len(found)


def check_no_build_paths(stage: Path, folders: list[Path]) -> None:
    """설치 폴더의 어느 파일에도 지은 컴퓨터의 폴더 경로가 없어야 한다. 있으면 멈춘다. 경로는 화면에 옮기지 않고 파일 이름만 적는다."""
    needles = set()
    for d in folders:
        for text in (str(d), d.as_posix(), str(d).replace("\\", "\\\\"), quote(d.as_posix(), safe="/:")):
            needles |= {text.encode("utf-8"), text.encode("utf-16-le")}
    bad = []
    for p in sorted(stage.rglob("*")):
        if p.is_file():
            data = p.read_bytes()
            if any(n in data for n in needles):
                bad.append(p.relative_to(stage).as_posix())
    if bad:
        raise SystemExit("지은 컴퓨터의 폴더 경로가 들어간 파일이 있습니다: " + ", ".join(bad[:10]) + (f" 밖 {len(bad) - 10}개" if len(bad) > 10 else ""))


def pe_imports(path: Path) -> set[str]:
    import pefile

    pe = pefile.PE(str(path), fast_load=True)
    pe.parse_data_directories([pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_IMPORT"],
                               pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT"]])
    out = {e.dll.decode().lower() for a in ("DIRECTORY_ENTRY_IMPORT", "DIRECTORY_ENTRY_DELAY_IMPORT") for e in getattr(pe, a, [])}
    pe.close()
    return out


def prune_pyside(lib: Path) -> None:
    ps, sh = lib / "PySide6", lib / "shiboken6"
    have = {p.name.lower(): p for d in (sh, ps) for p in d.iterdir() if p.suffix.lower() in (".dll", ".pyd")}
    keep: set[Path] = set()
    todo = [ps / f"{m}.pyd" for m in QT_MODULES] + [ps / "plugins" / p for p in QT_PLUGINS]
    while todo:
        p = todo.pop()
        if p not in keep:
            keep.add(p)
            todo += [have[n] for n in pe_imports(p) if n in have]
    for p in sorted(ps.rglob("*"), reverse=True):
        if p.is_dir():
            if not any(p.iterdir()):
                p.rmdir()
        elif p not in keep and not (p.parent == ps and p.suffix == ".py"):
            p.unlink()
    (sh / "vcamp140.dll").unlink(missing_ok=True)  # C++ AMP: 아무도 쓰지 않고 d3dcompiler_47.dll이 있어야 열린다


def check_dlls(stage: Path) -> None:
    """모든 .pyd·.dll이 부르는 DLL을 찾을 수 있는지: 같은 폴더, 패키지 옆 *.libs, runtime, shiboken6(PySide6가 등록), Windows."""
    runtime = {p.name.lower() for p in (stage / "runtime").glob("*.dll")}
    lib = stage / "lib"
    shiboken = {p.name.lower() for p in (lib / "shiboken6").glob("*.dll")}
    missing: dict[str, str] = {}
    for p in chain(lib.rglob("*.pyd"), lib.rglob("*.dll"), (stage / "runtime").rglob("*.pyd")):
        near = {q.name.lower() for q in p.parent.glob("*.dll")}
        rel = p.relative_to(stage)
        if rel.parts[0] == "lib":
            near |= {q.name.lower() for q in (lib / f"{rel.parts[1]}.libs").glob("*.dll")}
            if rel.parts[1] == "PySide6":
                near |= shiboken | {q.name.lower() for q in (lib / "PySide6").glob("*.dll")}
        for n in pe_imports(p) - near - runtime:
            if any(n == o and rel.as_posix().startswith(w) for o, w in OPTIONAL_IMPORTS):
                continue
            if not n.startswith(("api-ms-win-", "ext-ms-win-")) and n.removesuffix(".dll") not in SYSTEM_DLLS:
                missing.setdefault(n, str(rel))
    if missing:
        raise SystemExit("찾을 수 없는 DLL: " + ", ".join(f"{n} ({w})" for n, w in sorted(missing.items())))


def stage_app(stage: Path, version: str, allow_dirty: bool) -> str:
    dirty = git("status", "--porcelain", "--", "amp", "scripts", "installer", "requirements.txt", "requirements-lyrics.txt",
                "requirements-separation.txt", "README.md")
    if dirty and not allow_dirty:
        raise SystemExit("커밋하지 않은 변경이 있습니다. 커밋한 뒤 빌드하거나 --allow-dirty를 쓰세요.\n" + dirty)
    commit = git("rev-parse", "--short", "HEAD") + ("+dirty" if dirty else "")
    dst = stage / "app"
    for rel in git("-c", "core.quotepath=off", "ls-files", "amp", "scripts/*.py", "requirements.txt", "requirements-lyrics.txt",
                   "requirements-separation.txt", "README.md").splitlines():
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, dst / rel)
    (dst / "bundled.txt").write_text(f"SONATLAS {version} ({commit})\nSetup.exe로 설치한 판이라는 표시입니다. 지우지 마세요.\n", encoding="utf-8")
    return commit


def stage_licenses(wheels: list[Path], stage: Path) -> None:
    dst = stage / "licenses"
    dst.mkdir()
    shutil.copyfile(stage / "runtime" / "LICENSE.txt", dst / f"Python-{PYTHON_VERSION}.txt")
    for name in ("LGPL-3", "GPL-3"):
        shutil.copyfile(f"/usr/share/common-licenses/{name}", dst / f"{name}.txt")
    lines = ["SONATLAS Setup에 함께 들어 있는 제3자 소프트웨어", "",
             f"Python {PYTHON_VERSION} — PSF License (Python-{PYTHON_VERSION}.txt). https://www.python.org/", "",
             "Qt와 PySide6·shiboken6 — LGPL-3.0으로 사용합니다 (LGPL-3.txt, GPL-3.txt).",
             "  고치지 않은 공식 휠에서 앱이 쓰는 파일만 넣었습니다. lib\\PySide6와 lib\\shiboken6의 파일을 같은 판의 다른 빌드로 바꿔 쓸 수 있습니다.",
             "  소스: https://download.qt.io/official_releases/QtForPython/ · https://download.qt.io/official_releases/qt/",
             "  Qt Multimedia에 든 FFmpeg — LGPL-2.1 이상. https://ffmpeg.org/", ""]
    for w in wheels:
        md = metadata(w)
        lic = md["License-Expression"] or next((c.split(" :: ")[-1] for c in md.get_all("Classifier") or [] if c.startswith("License")), None) \
            or (md["License"] or "").strip().splitlines()[:1]
        lic = lic if isinstance(lic, str) else (lic[0] if lic else "패키지 안 라이선스 파일 참고")
        lines.append(f"{md['Name']} {md['Version']} — {lic[:100]}")
        with zipfile.ZipFile(w) as z:
            for i in z.infolist():
                base = i.filename.rsplit("/", 1)[-1]
                if ".dist-info/" in i.filename and re.match(r"(?i)(licen[cs]e|copying|notice|authors)", base) and not i.is_dir():
                    out = dst / norm(md["Name"]) / base
                    out.parent.mkdir(exist_ok=True)
                    out.write_bytes(z.read(i))
    lines += ["", "앱에 든 글꼴(Pretendard, JetBrains Mono: OFL-1.1)과 아이콘(Lucide: ISC)의 라이선스는 app\\amp\\app\\theme에 있습니다."]
    (dst / "THIRD_PARTY_NOTICES.txt").write_text("\r\n".join(lines) + "\r\n", encoding="utf-8-sig", newline="")


def compile_python(stage: Path) -> None:
    """미리 컴파일해 첫 실행을 빠르게 한다. .pyc 형식은 3.13 안에서 같다. 해시 방식이라 파일 시각과 상관없다."""
    if f"{sys.version_info[0]}.{sys.version_info[1]}" != PY_MINOR:
        print(f"주의: Python {PY_MINOR}이 아니어서 미리 컴파일하지 않습니다 (첫 실행이 느려질 뿐입니다).")
        return
    from py_compile import PycInvalidationMode

    for d in ("runtime/Lib", "lib", "app"):
        compileall.compile_dir(str(stage / d), quiet=2, force=True, stripdir=str(stage), workers=0,
                               invalidation_mode=PycInvalidationMode.CHECKED_HASH if d == "runtime/Lib" else PycInvalidationMode.UNCHECKED_HASH)


def build_launcher(work: Path, stage: Path, version: str, number: str) -> None:
    comma = ",".join((number.split(".") + ["0"] * 4)[:4])
    rc = (HERE / "launcher.rc.in").read_text(encoding="utf-8").replace("@ICON@", ICON.as_posix())
    (work / "launcher.rc").write_text(rc.replace("@VERSION_COMMA@", comma).replace("@VERSION@", version), encoding="utf-8")
    shutil.copyfile(HERE / "launcher.manifest", work / "launcher.manifest")
    run(["x86_64-w64-mingw32-windres", "launcher.rc", "-O", "coff", "-o", "launcher.res"], cwd=work)
    run(["x86_64-w64-mingw32-gcc", "-Wall", "-Wextra", "-Werror", "-O2", "-s", "-municode", "-mwindows", "-static", "-finput-charset=UTF-8",
         "-o", stage / "SONATLAS.exe", HERE / "launcher.c", work / "launcher.res", "-lole32", "-lshell32", "-luuid"])


def tree_kb(d: Path) -> int:
    return sum(p.stat().st_size for p in d.rglob("*") if p.is_file()) // 1024


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="dist")
    ap.add_argument("--work", default="build/windows")
    ap.add_argument("--cache", default="build/cache")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--fast", action="store_true", help="압축을 약하게 (시험용. 파일이 커지고 1분 안에 끝남)")
    ap.add_argument("--stage-only", action="store_true", help="Setup.exe는 만들지 않고 설치 폴더 내용만")
    ap.add_argument("--update-lock", action="store_true", help="windows-lock.txt를 최신 버전으로 다시 씀")
    a = ap.parse_args(argv)
    work, out, cache = Path(a.work).resolve(), Path(a.out).resolve(), Path(a.cache).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    if a.update_lock:
        update_lock(cache)
        return 0
    stage = work / "stage"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    out.mkdir(parents=True, exist_ok=True)
    number, version = app_version()
    nupkg, wheels = fetch_python(cache), fetch_wheels(cache)
    check_requirements(wheels)
    stage_runtime(nupkg, stage)
    stage_vc_runtime(next(w for w in wheels if norm(w.name.split("-")[0]) == VC_RUNTIME), stage)
    stage_lib(wheels, stage)
    commit = stage_app(stage, version, a.allow_dirty)
    stage_licenses(wheels, stage)
    lacking = [f for f in MUST_HAVE if not (stage / f).is_file()]
    if lacking:
        raise SystemExit("설치 폴더에 빠진 파일이 있습니다 (새 파일이면 git add 하세요): " + ", ".join(lacking))
    check_dlls(stage)
    compile_python(stage)
    build_launcher(work, stage, version, number)
    check_no_build_paths(stage, [cache, work, ROOT])
    for d in sorted(stage.iterdir()):
        print(f"  {d.name}: {(tree_kb(d) if d.is_dir() else d.stat().st_size // 1024) / 1024:.1f}MB")
    if a.stage_only:
        return 0
    exe = out / f"SONATLAS-{version.replace(' ', '-')}-Setup.exe"
    defs = {"VERSION": version, "VERSION4": ".".join((number.split(".") + ["0"] * 4)[:4]), "STAGE": stage, "OUTFILE": exe, "ICON": ICON, "SIDEBAR": HERE / "sidebar.bmp",
            "PYMINOR": PY_MINOR, "SIZE_KB": tree_kb(stage)}
    if a.fast:
        defs["FAST"] = 1
    run(["makensis", "-V2", "-WX", "-INPUTCHARSET", "UTF8", *(f"-D{k}={v}" for k, v in defs.items()), HERE / "sonatlas.nsi"])
    print(f"{exe}  {exe.stat().st_size / 2**20:.1f}MB  커밋 {commit}\nSHA-256 {sha256(exe)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
