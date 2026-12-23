"""설치 안내 문구. Windows는 .bat, 크롬북·리눅스는 셸 스크립트, Setup으로 설치한 판은 앱 안의 메뉴를 알려 준다.

표준 라이브러리만 쓴다.
"""

from __future__ import annotations

import os
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[2]
# Setup.exe로 설치한 판에만 있는 표시 파일 (installer/build_windows.py가 만든다)
BUNDLE_MARK = "bundled.txt"

_WINDOWS = {"run": "run.bat", "separation": "install_separation.bat", "lyrics": "install_lyrics.bat",
            "pitch": "install_pitch.bat", "pron": "install_lyrics.bat --dictionaries-only",
            "pron_japanese": "install_lyrics.bat --dictionaries-only --japanese"}
_POSIX = {"run": "./run.sh", "separation": "./install_chromebook.sh --separation",
          "lyrics": "./install_chromebook.sh --lyrics", "pitch": "./install_chromebook.sh --pitch",
          "pron": "./install_chromebook.sh --pron", "pron_japanese": "./install_chromebook.sh --pron --japanese"}
# Setup 판: 이름은 scripts/addons.py의 항목 이름과 같다
ADDON_NAMES = {"separation": "보컬 분리", "lyrics": "가사 인식", "pitch": "외부 피치 모델", "pron": "발음 사전",
               "pron_japanese": "일본어 한자 읽기"}
ADDONS_MENU = "추가 기능 설치"


def bundled(root: Path | None = None) -> bool:
    """Setup.exe로 설치한 판인지."""
    return ((root or APP_ROOT) / BUNDLE_MARK).is_file()


def launcher(root: Path | None = None) -> str | None:
    """Setup 판의 SONATLAS.exe 경로. 없으면 None."""
    root = root or APP_ROOT
    exe = root.parent / "SONATLAS.exe"
    return str(exe) if bundled(root) and exe.is_file() else None


def script(kind: str, os_name: str | None = None, is_bundled: bool | None = None) -> str:
    """kind: run / separation / lyrics / pitch / pron / pron_japanese. 뒤에 '을'·'으로'가 붙는 명사구를 돌려준다.

    리눅스에서는 리눅스 명령을 먼저, Windows 파일 이름을 괄호로 함께 적는다."""
    if bundled() if is_bundled is None else is_bundled:
        return "SONATLAS Setup" if kind == "run" else f"'{ADDONS_MENU} > {ADDON_NAMES[kind]}' 항목"
    if (os_name or os.name) == "nt":
        return _WINDOWS[kind]
    return f"{_POSIX[kind]} (Windows는 {_WINDOWS[kind]})"


def located(kind: str, os_name: str | None = None, is_bundled: bool | None = None) -> str:
    """script()에 어디에 있는지까지 붙인 문구."""
    b = bundled() if is_bundled is None else is_bundled
    where = ("" if kind == "run" else "도움말 메뉴의 ") if b else "저장소 폴더의 "
    return where + script(kind, os_name, b)
