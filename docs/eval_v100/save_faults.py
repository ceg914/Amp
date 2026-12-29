"""자동 저장 도중의 강제 종료와 가득 찬 디스크 (v0.9.5, T152). 흉내가 아니라 실제로 일으킨다. 모두 이 스크립트가 띄운 프로세스와 임시 폴더의 사본에서만 한다.

    QT_QPA_PLATFORM=offscreen python docs/eval_v100/save_faults.py kill --trials 40
    QT_QPA_PLATFORM=offscreen python docs/eval_v100/save_faults.py full --small <작은 파일 시스템의 빈 폴더>     예: mount -t tmpfs -o size=6m tmpfs <폴더>

kill: 저장하지 않은 편집을 쉬지 않고 자동 저장하는 앱을 아무 때나 SIGKILL로 끝낸다. 마지막 저장본이 그대로이고, 남은 자동 저장본에서 원래 프로젝트와 마지막 편집을 찾을 수 있어야 한다.
full: 디스크를 끝까지 채운 뒤 저장과 자동 저장을 한다. 저장본이 그대로이고 까닭을 알리며, 자리를 만들면 다시 저장돼야 한다.
사용자가 저장하는 도중의 강제 종료는 docs/eval_v085/crash_save.py가 본다. 전원이 꺼지는 것은 어느 쪽도 흉내 내지 못한다."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))


OPENING = ("id", "modified", "last_path", "copied_from")  # 복사한 프로젝트를 처음 열 때 새 번호를 받으며 바뀌는 것


def bench(work: Path):
    from amp.devtools.long_run import Bench

    work.mkdir(parents=True, exist_ok=True)
    return Bench(work, False, lambda *_a: None)


def make(b, work: Path) -> Path:
    """2초짜리 합성 노래와 음표 40개로 저장한 프로젝트."""
    from amp.core.model import Note
    from amp.devtools.long_run import write_song

    src = work / "음원"
    src.mkdir()
    b.create(write_song(src, 0.05)[0], "시험 프로젝트")
    b.w.doc._push([], [Note(f"n{k}", 0.05 * k, 0.05 * k + 0.04, 60) for k in range(40)], "음표")
    assert b.w.save()
    return Path(b.w.session.folder.root)


def tree(root: Path) -> dict[str, str]:
    """작업 내용이 든 파일의 지문. 여는 것만으로 바뀌는 것(잠근 사람, 복사본의 새 번호와 연 때)은 뺀다."""
    out = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*")) if p.is_file() and p.name not in ("project.json", "project.json.bak", ".sonatlas.owner.json", ".sonatlas.lock")}
    meta = json.loads((root / "project.json").read_text(encoding="utf-8"))
    return out | {f"project.json {k}": json.dumps(v, sort_keys=True) for k, v in meta.items() if k not in OPENING}


def child(root: Path, work: Path) -> None:
    b = bench(work)
    b.open(root, False)
    print("READY", flush=True)
    for k in range(1, 100_000):
        b.w.doc.move_notes(["n0"], 0.0, 1 if k % 2 else -1)
        b.w.doc.move_notes(["n1"], 0.0, 1 if (k // 2) % 2 else -1)
        b.w.autosave.save_now()
        print(f"SAVED {k} {b.w.doc.score.get('n0').pitch} {b.w.doc.score.get('n1').pitch}", flush=True)


def kill(trials: int) -> int:
    from amp.app.autosave import AutosaveManager
    from amp.storage.project_file import load_project

    rnd, got, bad = random.Random(95), Counter(), []
    with tempfile.TemporaryDirectory(prefix="자동 저장 ") as tmp:
        d = Path(tmp)
        b = bench(d / "make")
        made = make(b, d)
        b.close()
        for n in range(trials):
            root, work = d / f"사본 {n}", d / f"w{n}"
            shutil.copytree(made, root)
            before = tree(root)
            p = subprocess.Popen([sys.executable, str(HERE), "child", "--root", str(root), "--work", str(work)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            while (line := p.stdout.readline()) and not line.startswith("READY"):
                pass
            time.sleep(rnd.uniform(0.0, 0.5))
            p.send_signal(signal.SIGKILL)
            rest = [x.split() for x in p.stdout.read().splitlines() if x.startswith("SAVED ")]
            p.wait()
            done = int(rest[-1][1]) if rest else 0
            if tree(root) != before:
                bad.append(f"{n}: 저장본이 달라짐")
            found = AutosaveManager.find_orphans(str(work / "recovery"))
            if not found:
                got["자동 저장 전"] += 1
                if done:
                    bad.append(f"{n}: {done}번째까지 자동 저장했는데 남은 것이 없음")
                continue
            e = found[0]
            if e.original_path != str(root):
                bad.append(f"{n}: 원래 프로젝트를 모름 ({e.original_path})")
            pr = load_project(e.project_path)
            now = tuple(next(x.pitch for x in pr.score.notes() if x.id == i) for i in ("n0", "n1"))
            state = [(60, 60)]
            for k in range(1, done + 2):
                a, c = state[-1]
                state.append((a + (1 if k % 2 else -1), c + (1 if (k // 2) % 2 else -1)))
            if now == state[done]:
                got["마지막 자동 저장"] += 1
            elif now == state[done + 1]:
                got["쓰던 자동 저장"] += 1
            else:
                bad.append(f"{n}: 편집이 섞임 {now}")
            shutil.rmtree(root)
            shutil.rmtree(work, ignore_errors=True)
    print(f"자동 저장 중 강제 종료 {trials}번: {dict(got)}")
    print("\n".join(["어긋난 것:", *bad]) if bad else "저장본은 모두 그대로, 원래 프로젝트를 모두 찾음. 어긋난 것 없음")
    return int(bool(bad))


def full(small: Path) -> int:
    ok = lambda name, x: (print(("통과" if x else "실패"), name), rows.append(bool(x)))  # noqa: E731
    rows: list[bool] = []
    b = bench(small / "w")
    root = make(b, small)
    said, why = [], []
    b.w._show_error = lambda title, msg, details="": said.append((title, msg))
    b.w.session.error.disconnect()
    b.w.session.error.connect(lambda t, m, _d: said.append((t, m)))
    b.w.autosave.failed.connect(why.append)
    before = tree(root)
    b.w.doc.move_notes(["n0"], 0.0, 7)
    fill = small / "채움"
    with open(fill, "wb", buffering=0) as f:
        try:
            while True:
                f.write(b"\\0" * 4096)
        except OSError:
            pass
    ok(f"디스크가 실제로 가득 참 (남은 {shutil.disk_usage(small).free}바이트)", shutil.disk_usage(small).free < 4096)
    ok("저장이 실패로 끝남", b.w.save() is False)
    ok("까닭을 알림", bool(said) and "공간" in said[0][1])
    ok("마지막 저장본이 한 바이트도 달라지지 않음", tree(root) == before)
    ok("쓰다 만 임시 파일이 없음", not [p for p in root.rglob("*") if ".tmp" in p.name])
    ok("화면의 편집이 그대로이고 저장하지 않은 것으로 남음", b.w.doc.is_dirty and b.w.doc.score.get("n0").pitch == 67)
    b.w.autosave._on_timer()
    ok("자동 저장도 실패를 알림", bool(why) and "공간" in why[0])
    fill.unlink()
    b.w.autosave._on_timer()
    ok("자리를 만들면 자동 저장이 됨", Path(b.w.autosave.project_path).is_file() and len(why) == 1)
    ok("자리를 만들면 저장이 됨", b.w.save() is True and not b.w.doc.is_dirty)
    b.close()
    b.open(root, False)
    ok("다시 열면 고친 음표가 있음", b.w.doc.score.get("n0").pitch == 67)
    b.close()
    return int(not all(rows))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("kill", "full", "child"))
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--small", type=Path)
    ap.add_argument("--root", type=Path)
    ap.add_argument("--work", type=Path)
    a = ap.parse_args()
    if a.what == "child":
        child(a.root, a.work)
    r = kill(a.trials) if a.what == "kill" else full(a.small)
    sys.stdout.flush()
    os._exit(r)


if __name__ == "__main__":
    main()
