"""추가 기능 설치 창 (Setup.exe로 설치한 판). 기존 install_*.py를 그대로 불러 지금 Python에 설치한다.

    SONATLAS.exe --addons                                  메뉴
    SONATLAS.exe --addons --install separation,lyrics      고른 것만 설치 (Setup.exe가 부름)
    SONATLAS.exe --addons --install separation --build cu126

필요한 앞 단계(가사 인식·피치 모델은 PyTorch)는 알아서 먼저 설치한다. 표준 라이브러리만 쓴다.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass

HERE = os.path.dirname(os.path.abspath(__file__))
BUILDS = ("cu126", "cu130", "cu132", "cpu")
FREE_GB = 8  # PyTorch GPU판: 내려받는 파일(최대 약 2.6GB) + 설치된 파일


@dataclass(frozen=True)
class Addon:
    key: str
    name: str  # amp/core/install_hints.py의 ADDON_NAMES와 같다
    about: str
    script: str
    args: tuple[str, ...] = ()
    modules: tuple[str, ...] = ()  # 모두 있으면 설치된 것
    needs: tuple[str, ...] = ()


ADDONS = (
    Addon("separation", "보컬 분리", "PyTorch·Demucs. GPU에 맞춰 약 0.6~2.6GB를 받음", "install_separation.py", (), ("torch", "demucs")),
    Addon("lyrics", "가사 인식", "OpenAI Whisper·영어 발음 사전 (인식 모델은 처음 쓸 때 약 1.5GB)", "install_lyrics.py", (),
          ("whisper", "cmudict"), ("separation",)),
    Addon("pitch", "외부 피치 모델", "CREPE·FCPE 가중치, 약 110MB (실험 기능)", "install_pitch.py", (), ("torchcrepe", "torchfcpe"),
          ("separation",)),
    Addon("pron", "발음 사전", "영어 발음 사전만. PyTorch 없이 설치", "install_lyrics.py", ("--dictionaries-only",), ("cmudict",)),
    Addon("pron_japanese", "일본어 한자 읽기", "MeCab·UniDic, 설치 약 250MB", "install_lyrics.py", ("--dictionaries-only", "--japanese"),
          ("fugashi", "unidic_lite")),
)
BY_KEY = {a.key: a for a in ADDONS}


def installed(addon: Addon, find_spec=importlib.util.find_spec) -> bool:
    importlib.invalidate_caches()
    return all(find_spec(m) is not None for m in addon.modules)


def plan(keys: list[str], is_installed=installed) -> list[Addon]:
    """설치할 순서. 아직 없는 앞 단계를 먼저 넣고, 직접 고른 것은 이미 있어도 다시 설치한다(판 바꾸기·고치기)."""
    out: list[Addon] = []
    for key in keys:
        a = BY_KEY[key]
        for need in a.needs:
            if BY_KEY[need] not in out and not is_installed(BY_KEY[need]):
                out.append(BY_KEY[need])
        if a not in out:
            out.append(a)
    return sorted(out, key=lambda a: bool(a.needs))  # 앞 단계(needs 없음)가 먼저


def command(addon: Addon, build: str | None = None, python: str = sys.executable) -> list[str]:
    cmd = [python, os.path.join(HERE, addon.script), *addon.args]
    if build and addon.key == "separation":
        cmd += ["--build", build]
    return cmd


def run_env(env: dict | None = None) -> dict:
    e = dict(os.environ if env is None else env)
    e.update(PIP_DISABLE_PIP_VERSION_CHECK="1", PIP_NO_WARN_SCRIPT_LOCATION="1", PIP_ROOT_USER_ACTION="ignore")
    return e


def install(keys: list[str], build: str | None = None, run=subprocess.run) -> bool:
    todo = plan(keys)
    if any(a.key == "separation" for a in todo):
        free = shutil.disk_usage(sys.prefix).free / 2**30
        if free < FREE_GB:
            print(f"[SONATLAS] 디스크 여유 공간이 {free:.1f}GB입니다. PyTorch GPU판은 {FREE_GB}GB쯤 있어야 안전합니다.")
    failed: list[Addon] = []
    for a in todo:
        if any(BY_KEY[n] in failed for n in a.needs):
            print(f"\n[SONATLAS] {a.name}: 앞 단계가 실패해 건너뜁니다.")
            failed.append(a)
            continue
        print(f"\n===== {a.name} 설치 =====", flush=True)
        if run(command(a, build), env=run_env()).returncode != 0:
            failed.append(a)
    print()
    for a in todo:
        print(f"[SONATLAS] {a.name}: {'실패' if a in failed else '완료'}")
    if failed:
        print("[SONATLAS] 위쪽 오류를 확인한 뒤 '추가 기능 설치'에서 다시 시도하세요. SONATLAS의 나머지 기능은 그대로 쓸 수 있습니다.")
    else:
        print("[SONATLAS] SONATLAS가 켜져 있으면 다시 시작하세요.")
    return not failed


def parse_choice(text: str) -> tuple[list[str], str | None] | None:
    """'1', '1 2', '1 cu126' → (항목, PyTorch 빌드). 알 수 없는 입력이면 None."""
    keys: list[str] = []
    build = None
    for tok in text.replace(",", " ").split():
        if tok.isdigit() and 1 <= int(tok) <= len(ADDONS):
            keys.append(ADDONS[int(tok) - 1].key)
        elif tok.lower() in BUILDS:
            build = tok.lower()
        else:
            return None
    return (list(dict.fromkeys(keys)), build) if keys else None


def pause(text: str) -> None:
    try:
        input(text)
    except EOFError:
        pass


CHECKS = {"g": (), "t": ("--run",), "ts": ("--run", "--separate"), "m": ("--m0tet-check",), "v": ("--separation-check",), "k": ("--lyrics-check",), "d": ("--diagnose",)}  # 점검 도구 (결과 파일 위치는 도구가 알려 준다)
ALL = {"a": (), "aq": ("--quick",), "af": ("--full",)}  # 모두 하고 묶음 하나로 (v0.9.5)


def menu() -> int:
    while True:
        print("\nSONATLAS 추가 기능 설치")
        for i, a in enumerate(ADDONS, 1):
            print(f"  {i}. {a.name} [{'설치됨' if installed(a) else '없음'}]  {a.about}")
        print("  g. GPU 점검   t. 기능 점검(합성 소리로 피치·비브라토·호흡·저장·재생)   ts. 분리까지")
        print("  m. M0TET 점검(모델 관리에서 고른 폴더로 CPU·GPU 시간, 메모리, 취소, 오류 처리. 몇 분 걸림)")
        print("  v. 성부 음원 분리 점검(모델 관리에서 고른 두 폴더로 시간, 메모리, 연속 실행, 취소, WAV 다시 읽기. 몇 분 걸림)")
        print("  k. 성부별 가사 점검(받아 둔 Whisper·MMS_FA로 인식·시간 맞추기의 시간, 메모리, 취소. 내려받지 않음. 몇 분 걸림)")
        print("  d. 한 번에 진단(위의 점검과 저장 실패, 손상된 모델, 오프라인, 장치 전환까지. 보고서 하나. 10~30분 걸림)")
        print("  a. 모두 점검하고 묶음 하나로(진단, 5·30분 음원, 열고 닫기 30번. 1시간 안팎)   aq. 맛보기(10분 안팎)   af. 60분 음원까지(3시간 안팎)   0. 끝내기")
        print("번호를 입력하세요. 여러 개는 띄어 씁니다(예: 1 2). GPU 자동 감지가 틀리면 1 cu126처럼 직접 고릅니다"
              f"({'·'.join(BUILDS)}).")
        try:
            text = input("> ").strip()
        except EOFError:
            return 0
        if text in ("0", "q", "Q"):
            return 0
        if text.lower() in CHECKS:
            subprocess.run([sys.executable, os.path.join(HERE, "windows_check.py"), *CHECKS[text.lower()]], check=False)
            continue
        if text.lower() in ALL:
            subprocess.run([sys.executable, os.path.join(HERE, "windows_all.py"), *ALL[text.lower()]], check=False)
            continue
        choice = parse_choice(text)
        if choice is None:
            print("알 수 없는 입력입니다.")
            continue
        install(*choice)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--install", metavar="항목,항목", help="메뉴 없이 설치: " + ", ".join(BY_KEY))
    ap.add_argument("--build", choices=BUILDS, help="PyTorch 빌드를 직접 고름")
    ap.add_argument("--no-pause", action="store_true", help="실패해도 Enter를 기다리지 않음")
    args = ap.parse_args(argv)
    if not args.install:
        return menu()
    keys = [k.strip() for k in args.install.split(",") if k.strip()]
    unknown = [k for k in keys if k not in BY_KEY]
    if unknown or not keys:
        ap.error("알 수 없는 항목: " + ", ".join(unknown))
    ok = install(keys, args.build)
    if not ok and not args.no_pause:
        pause("\nEnter를 누르면 창을 닫습니다.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
