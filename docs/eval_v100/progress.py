"""진행 기록(PROGRESS_STATE.json)을 원자적으로 고친다. 쓰다가 멈춰도 앞의 기록이 남는다.

    python docs/eval_v100/progress.py show
    python docs/eval_v100/progress.py stage v0.8.6 '{"status": "진행 중", "next": "..."}'   그 단계의 칸을 덮어 쓴다 (주지 않은 칸은 그대로)
    python docs/eval_v100/progress.py begin v0.8.6 | end v0.8.6                                  시작·종료 시각 (사용량 보고서가 읽는다)
    python docs/eval_v100/progress.py run v0.8.6 -- 명령…                                     명령을 돌리고 종료 코드와 걸린 시간을 적는다
    python docs/eval_v100/progress.py check        기록한 커밋이 지금 이력에 있는지, 적은 파일이 있는지 견준다"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

FILE = Path(__file__).with_name("PROGRESS_STATE.json")
ROOT = FILE.parents[2]


def load() -> dict:
    return json.loads(FILE.read_text(encoding="utf-8")) if FILE.exists() else {"schema": 1, "stages": {}}


def save(d: dict) -> None:
    d["updated"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    fd, tmp = tempfile.mkstemp(dir=FILE.parent, prefix=".progress-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False, indent=1)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, FILE)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def git(*a: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True, check=False).stdout.strip()


def check(d: dict) -> list[str]:
    out = []
    for name, s in d["stages"].items():
        for c in s.get("commits", []):
            if subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor", c, "HEAD"], capture_output=True, check=False).returncode:
                out.append(f"{name}: 커밋 {c}이(가) 지금 이력에 없습니다")
        out += [f"{name}: {f} 파일이 없습니다" for f in s.get("files", []) if not (ROOT / f).exists()]
    return out


def main(argv: list[str]) -> int:
    d = load()
    if argv[:1] == ["stage"]:
        s = d["stages"].setdefault(argv[1], {})
        s.update(json.loads(argv[2]))
        s["head"] = git("rev-parse", "--short", "HEAD")
        save(d)
    elif argv[:1] in (["begin"], ["end"]):
        s = d["stages"].setdefault(argv[1], {})
        s.setdefault("times", []).append([argv[0], argv[2] if len(argv) > 2 else datetime.now(timezone.utc).isoformat(timespec="seconds")])
        save(d)
    elif argv[:1] == ["run"]:
        cmd = argv[argv.index("--") + 1:]
        t0 = time.monotonic()
        code = subprocess.run(cmd, check=False).returncode
        d = load()  # 도는 동안 다른 단계가 적었을 수 있다
        shown = [os.path.basename(c) if os.path.isabs(c) else c for c in cmd]  # 이 컴퓨터의 폴더 이름을 남기지 않는다
        d["stages"].setdefault(argv[1], {}).setdefault("runs", []).append(
            {"cmd": " ".join(shown)[:300], "exit": code, "seconds": round(time.monotonic() - t0, 1), "head": git("rev-parse", "--short", "HEAD"), "at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        save(d)
        return code
    elif argv[:1] == ["set"]:
        d.update(json.loads(argv[1]))
        save(d)
    elif argv[:1] == ["check"]:
        bad = check(d)
        print("\n".join(bad) or "기록과 지금 저장소가 맞습니다")
        return bool(bad)
    else:
        print(json.dumps(d, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
