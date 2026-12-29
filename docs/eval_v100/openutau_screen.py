"""T148: 내보낸 파일을 OpenUtau의 화면에서 연다 (v0.9.2). 읽기 코드만 부르는 docs/eval_v080/external과 다르다.

    python docs/eval_v100/openutau_screen.py --app <OpenUtau 실행 파일이 있는 폴더> --out <폴더> 파일…

가상 화면(Xvfb)에 실제 앱을 띄우고 파일마다 전체 화면을 찍어 창 제목과 함께 적는다. 음표의 자리와 가사는 찍은 그림을 사람이 본다. 자동으로 통과 판정을 하지 않는다.
OpenUtau는 하나만 떠 있을 수 있어 파일마다 켜고 끈다. 설정과 기록은 --out 안의 임시 홈에만 남는다."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def main() -> int:
    a = argparse.ArgumentParser()
    a.add_argument("--app", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--display", type=int, default=81)
    a.add_argument("--wait", type=float, default=12.0)
    a.add_argument("files", nargs="+", type=Path)
    a = a.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    home = a.out / "home"
    home.mkdir(exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("XDG_")} | {"DISPLAY": f":{a.display}", "HOME": str(home.resolve()), "LANG": "en_US.UTF-8", "DOTNET_CLI_TELEMETRY_OPTOUT": "1"}
    x = subprocess.Popen(["Xvfb", env["DISPLAY"], "-screen", "0", "1440x900x24", "-nolisten", "tcp"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.0)
    rows = []
    try:
        for f in a.files:
            app = subprocess.Popen(["./OpenUtau", str(f.resolve())], cwd=a.app, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
            try:
                time.sleep(a.wait)
                got = subprocess.run(["xdotool", "search", "--name", "."], env=env, capture_output=True, text=True).stdout.split()
                names = [subprocess.run(["xdotool", "getwindowname", w], env=env, capture_output=True, text=True).stdout.strip() for w in got]
                shot = a.out / f"{f.stem}.png"
                subprocess.run(["import", "-window", "root", str(shot)], env=env, check=True)
                rows.append({"file": f.name, "alive": app.poll() is None, "windows": sorted({n for n in names if n}), "shot": shot.name})
            finally:
                if app.poll() is None:
                    os.killpg(app.pid, signal.SIGTERM)
                    app.wait(20)
            time.sleep(1.0)
    finally:
        x.terminate()
        x.wait(10)
    (a.out / "screens.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in rows:
        print(r["file"], "켜짐" if r["alive"] else "꺼짐", r["windows"])
    return 0 if all(r["alive"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
