"""Windows에서 할 점검을 한 번에 하고 결과를 묶음 하나로 만든다 (v0.9.5, T149~T152).

    windows_all.bat                 보통: 진단, 짧은 곡과 5분·30분 곡, 열고 닫기 30번, 이어서 10분. 1시간 안팎
    windows_all.bat --quick         맛보기: 10분 안팎
    windows_all.bat --full          60분 곡까지, 이어서 60분. 3시간 안팎. 빈 자리 6GB가 필요하다

설치한 판에서는 '도움말 > 추가 기능 설치…'에서 a를 고른다. 순서는 ① 장치와 기능 진단(windows_check --diagnose) ② 긴 음원과 오래 쓰기(long_run)
③ 저장 도중 강제 종료와 복구(kill_check) ④ 시험(소스 묶음에 tests가 있고 pytest가 있을 때만) ⑤ 묶기다. 하나가 실패해도 다음을 이어서 한다.

- 모델을 내려받지 않는다. 설정, 프로젝트, 설치한 판을 바꾸지 않는다. 모두 합성음과 임시 폴더에서 한다
- 묶기 전에 경로, 사용자 이름, 컴퓨터 이름을 지우고, 지운 뒤에 한 번 더 찾아본다. 남아 있으면 그 파일을 묶지 않는다
- 보내지 않는다. 만든 묶음을 열어 보고 직접 전한다"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PLANS = {  # 진단의 구간 길이·반복, 곡 길이(분), 열고 닫기, 이어서 쓰기(분), 저장 도중 강제 종료(번, 저장과 자동 저장 따로)
    "quick": (["10"], "1", ["0.3"], "5", "2", "5"),
    "normal": (["10", "30"], "3", ["0.3", "5", "30"], "30", "10", "30"),
    "full": (["10", "30"], "3", ["0.3", "5", "30", "60"], "30", "60", "60"),
}
BY_HAND = """사람이 할 것 (묶음의 '사람이 할 것.txt'에 답을 적어 함께 전해 주세요)

[ ] 새로 설치: 가상 컴퓨터나 다른 사용자 계정에서 Setup.exe를 실행하고 앱을 켠다. 표준 사용자 계정이면 더 좋다.   결과:
[ ] 덮어 설치: 먼저 windows_check.bat --snapshot 앞.json --project "프로젝트 사본", 설치한 뒤 --compare 앞.json --project "프로젝트 사본".   결과:
[ ] 스피커로 재생: 노래를 열어 재생, 구간 반복, 0.5배속.   결과:
[ ] OpenUtau: USTX를 열어 음표, 쉼, 가사, 템포를 본다. OpenUtau 판:   결과:
[ ] VOX Factory: UFData나 MIDI를 가져와 음표와 가사를 본다. VOX Factory 판:   결과:
[ ] 화면 배율(설정 > 디스플레이) 125%, 150%에서 잘리는 글이나 가려진 단추가 있는가.   결과:
[ ] 랜선이나 Wi-Fi를 끊고 앱을 켜서 노래 열기, 분석, 저장.   결과:
"""


def _run(name: str, args: list[str], cwd: Path, log, limit: float) -> dict:
    """하위 프로세스로 돌리고 (끝난 코드, 초, 끝의 글)을 남긴다. 접근 위반처럼 통째로 죽어도 다음으로 간다."""
    from amp.devtools.gpu_check import _no_window
    from amp.engine.worker_client import worker_env

    log(f"\n[{name}] 시작")
    t = time.monotonic()
    out = cwd / f"{name}.log"
    try:
        with open(out, "w", encoding="utf-8", errors="replace") as f:
            code = subprocess.run([sys.executable, *args], cwd=cwd, stdout=f, stderr=subprocess.STDOUT, timeout=limit, env=worker_env() | {"PYTHONIOENCODING": "utf-8"}, **_no_window()).returncode
    except subprocess.TimeoutExpired:
        code = "시간 초과"
    except OSError as e:
        code = f"실행하지 못함: {e}"
    tail = out.read_text(encoding="utf-8", errors="replace").splitlines()[-400:] if out.exists() else []
    r = {"name": name, "code": code if not isinstance(code, int) or code >= 0 or os.name != "nt" else code & 0xFFFFFFFF, "seconds": round(time.monotonic() - t, 1), "tail": tail}
    log(f"[{name}] 끝: {r['code']} ({r['seconds']:.0f}초)")
    return r


def _names() -> list[str]:
    """지운 뒤에도 남아 있으면 안 되는 말."""
    got = {os.environ.get(k, "") for k in ("USERNAME", "USER", "COMPUTERNAME", "HOSTNAME")} | {platform.node(), Path.home().name}
    return [n for n in got if len(n) >= 3 and n.lower() not in ("root", "user", "runner", "users", "home", "administrator")]


def leftovers(text: str, names: list[str] | None = None) -> list[str]:
    """비식별이 되지 않은 자리의 종류."""
    out = [f"이름 {i + 1}" for i, n in enumerate(_names() if names is None else names) if re.search(rf"(?<![A-Za-z0-9_]){re.escape(n)}(?![A-Za-z0-9_])", text, re.IGNORECASE)]
    if re.search(r"[A-Za-z]:\\+Users\\+[^<\\]", text) or re.search(r"/(?:home|Users)/[^<\s/]", text):
        out.append("사용자 폴더")
    if re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", text):
        out.append("전자우편")
    return out


def bundle(files: dict[str, str], to: Path, names: list[str] | None = None) -> tuple[list[str], dict[str, list[str]]]:
    """지우고, 다시 찾아보고, 깨끗한 것만 묶는다. (묶은 이름, 뺀 이름과 까닭)"""
    from amp.devtools.m0tet_check import scrub

    kept, dropped = [], {}
    with zipfile.ZipFile(to, "w", zipfile.ZIP_DEFLATED) as z:
        for name, text in files.items():
            if name.endswith(".json"):
                clean = json.dumps(scrub(json.loads(text)), ensure_ascii=False, indent=1)
            else:
                clean = scrub(text)
            if why := leftovers(clean, names):
                dropped[name] = why
                continue
            z.writestr(name, clean)
            kept.append(name)
    return kept, dropped


def text(rep: dict) -> str:
    from amp.devtools import long_run as LR

    s, g = rep["system"], rep["system"]["gpu"] or {}
    card = f"{g['name']}, 드라이버 {g['driver']}, {g['total_mb']}MB" if g.get("name") else "없음"
    out = [f"SONATLAS {rep['version']} Windows 점검 묶음 ({rep['plan']})", "",
           f"- 환경: {s['system']} {s['release']} {s['build']} · CPU {s['cpus']}개 · {'Wine (실제 Windows 아님)' if s['wine'] else 'Wine 아님'} · {s['install']}",
           f"- 처리 장치: {s['device']} · GPU {card} · PyTorch {g.get('torch') or '없음'}, CUDA {'쓸 수 있음' if g.get('cuda') else '쓸 수 없음'}",
           f"- 시작 {rep['started']} · {rep['minutes']}분 걸림", ""]
    for r in rep["steps"]:
        out.append(f"- {r['name']}: {'통과' if r['code'] == 0 else '미실행: ' + r['why'] if r['code'] is None else '실패 (끝난 코드 ' + str(r['code']) + ')'}{'' if r['code'] is None else ' · ' + format(r['seconds'], '.0f') + '초'}")
        out += [f"    {x}" for x in r.get("lines", ())]
    if rep.get("long_run"):
        out += ["", LR.text(rep["long_run"])]
    return "\n".join([*out, "", BY_HAND])


def _tests(work: Path, log, limit: float) -> dict:
    name = "시험"
    if not (ROOT / "tests").is_dir():
        return {"name": name, "code": None, "why": "이 판에는 tests 폴더가 없습니다. 소스 묶음에서 돌리면 함께 합니다"}
    if subprocess.run([sys.executable, "-c", "import pytest, pytestqt"], capture_output=True, check=False).returncode:
        return {"name": name, "code": None, "why": "pytest와 pytest-qt가 없습니다. pip install -r requirements-dev.txt"}
    r = _run(name, ["-m", "pytest", "-q", "-p", "no:cacheprovider", f"--rootdir={ROOT}", str(ROOT / "tests")], work, log, limit)
    r["lines"] = [x for x in r["tail"] if re.search(r"\b(passed|failed)\b", x) or x.startswith(("FAILED", "ERROR"))][-40:]
    return r


def run(plan: str, out: Path, tests: bool = True, play: bool = True, note: str = "", device: str = "auto", log=print) -> tuple[dict, Path]:
    from amp import VERSION_LABEL
    from amp.devtools import kill_check as KC
    from amp.devtools.feature_check import environment

    env, t0 = environment(), time.monotonic()
    seconds, repeat, minutes, opens, soak, kills = PLANS[plan]
    rep: dict = {"schema": "sonatlas.windows_all", "version": VERSION_LABEL, "plan": plan, "note": note, "started": datetime.now().astimezone().isoformat(timespec="seconds"),
                 "system": {"system": platform.system(), "release": platform.release() if os.name == "nt" else "", "build": platform.version() if os.name == "nt" else "", "cpus": os.cpu_count(),
                            "wine": env["wine"], "install": env["install"], "device": device, "gpu": None}, "steps": []}
    files: dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="SONATLAS 한 번에 ", ignore_cleanup_errors=True) as tmp:
        d = Path(tmp)
        rep["steps"].append(_run("진단", [str(ROOT / "scripts" / "windows_check.py"), "--diagnose", "--seconds", *seconds, "--repeat", repeat, "--device", device, "--out", str(d / "진단 결과"),
                                          *([] if play else ["--no-play"])], d, log, 5400))
        for p in sorted((d / "진단 결과").glob("*")) if (d / "진단 결과").is_dir() else []:
            files[f"진단{p.suffix}"] = p.read_text(encoding="utf-8-sig")
        if "진단.json" in files:
            got = json.loads(files["진단.json"])
            smi, torch = got.get("nvidia_smi") or [], got.get("torch_probe") or {}
            rep["system"]["gpu"] = {"name": smi[2] if len(smi) > 2 else None, "driver": smi[3] if len(smi) > 3 else None, "total_mb": smi[1] if len(smi) > 1 else None,
                                    "torch": torch.get("torch"), "cuda": bool(torch.get("cuda_available"))}
            rows = [*(got.get("features") or []), *(c for k in ("m0tet_check", "separation_check", "lyrics_check", "install_check") for c in (got.get(k) or {}).get("checks", ()))]
            count = {s: sum(r["status"] == s for r in rows) for s in dict.fromkeys(r["status"] for r in rows)}
            rep["steps"][-1]["lines"] = [" · ".join(f"{k} {v}" for k, v in count.items()), *(f"실패: {r['name']}: {r.get('detail', '')}"[:200] for r in rows if r["status"] == "실패")]
        lr = d / "긴 음원.json"
        rep["steps"].append(_run("긴 음원과 오래 쓰기", ["-m", "amp.devtools.long_run", "--minutes", *minutes, "--opens", opens, "--soak", soak, "--out", str(lr), *([] if play else ["--no-play"])],
                                 d, log, 3600 * 6))
        if lr.is_file():
            files["긴 음원.json"] = lr.read_text(encoding="utf-8")
            rep["long_run"] = json.loads(files["긴 음원.json"])
        kc = d / "강제 종료와 복구.json"
        rep["steps"].append(_run("강제 종료와 복구", ["-m", "amp.devtools.kill_check", "--trials", kills, "--out", str(kc)], d, log, 3600))
        if kc.is_file():
            files[kc.name] = kc.read_text(encoding="utf-8")
            rep["steps"][-1]["lines"] = KC.lines(json.loads(files[kc.name]))
        rep["steps"].append(_tests(d, log, 5400) if tests else {"name": "시험", "code": None, "why": "--no-tests"})
        for r in rep["steps"]:
            files[f"{r['name']}.log"] = "\n".join(r.pop("tail", []))
    rep["minutes"] = round((time.monotonic() - t0) / 60, 1)
    summary = text(rep)
    rep.pop("long_run", None)
    files = {"요약.txt": summary, "요약.json": json.dumps(rep, ensure_ascii=False), "사람이 할 것.txt": BY_HAND, **files}
    out.mkdir(parents=True, exist_ok=True)
    to = out / f"sonatlas_windows_결과_{datetime.now():%Y%m%d_%H%M%S}.zip"
    kept, dropped = bundle(files, to)
    log("\n" + summary)
    log(f"결과 묶음: {to}\n넣은 것 {len(kept)}개: {', '.join(kept)}")
    for name, why in dropped.items():
        log(f"넣지 않은 것: {name} ({', '.join(why)}이 남아 있음)")
    log("이 묶음은 어디로도 보내지 않았습니다. 열어 본 뒤 직접 전해 주세요.")
    return rep, to


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Windows에서 할 점검을 한 번에 하고 결과를 묶는다.")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--quick", action="store_const", const="quick", dest="plan", help="맛보기. 10분 안팎")
    g.add_argument("--full", action="store_const", const="full", dest="plan", help="60분 곡과 60분 연속까지. 3시간 안팎, 빈 자리 6GB")
    ap.add_argument("--no-tests", action="store_true")
    ap.add_argument("--no-play", action="store_true", help="소리를 내지 않음")
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--note", default="", help="메모 (예: 0.8.5 위에 덮어 설치)")
    ap.add_argument("--out", type=Path, default=Path("."))
    ns = ap.parse_args(argv)
    rep, _to = run(ns.plan or "normal", ns.out, not ns.no_tests, not ns.no_play, ns.note, ns.device, lambda *a: print(*a, flush=True))
    return int(any(r["code"] not in (0, None) for r in rep["steps"]))


if __name__ == "__main__":
    sys.exit(main())
