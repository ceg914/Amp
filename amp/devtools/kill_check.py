"""저장과 자동 저장 도중에 앱을 강제로 끝내고 다시 연다 (v0.9.9). 흉내가 아니라 실제로 끝낸다.

    python -m amp.devtools.kill_check --trials 30 --out 결과.json

스스로 만든 2초짜리 합성 노래와 임시 폴더의 사본에서만 하고, 끝내는 것은 이 도구가 띄운 프로세스뿐이다. 사용자의 프로젝트, 설정, 복구 폴더는 쓰지 않는다.
- 저장: 음표를 옮기고 저장하기를 쉬지 않는 앱을 아무 때나 끝낸다. 다시 열었을 때 마지막으로 마친 저장이나 그다음 저장이 통째로 있어야 한다
- 자동 저장: 저장하지 않은 편집을 쉬지 않고 자동 저장하는 앱을 끝낸다. 저장본이 그대로이고, 남은 자동 저장본에서 원래 프로젝트와 마지막 편집을 찾을 수 있어야 한다
리눅스에서는 SIGKILL, Windows에서는 TerminateProcess다. 전원이 꺼지는 것은 흉내 내지 못한다."""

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

OPENING = ("id", "modified", "last_path", "copied_from")  # 복사한 프로젝트를 처음 열 때 새 번호를 받으며 바뀌는 것
MOVED = ("n0", "n1")
KINDS = {"save": "저장", "autosave": "자동 저장"}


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


def child(kind: str, root: Path, work: Path) -> None:
    b = bench(work)
    b.open(root, False)
    print(f"READY {os.getpid()}", flush=True)
    for k in range(1, 100_000):
        b.w.doc.move_notes(["n0"], 0.0, 1 if k % 2 else -1)
        b.w.doc.move_notes(["n1"], 0.0, 1 if (k // 2) % 2 else -1)
        if kind == "save":
            assert b.w.save()
        else:
            b.w.autosave.save_now()
        print(f"SAVED {k}", flush=True)


def states(upto: int) -> list[tuple[int, int]]:
    """k번 고친 뒤의 두 음높이."""
    out = [(60, 60)]
    for k in range(1, upto + 1):
        a, c = out[-1]
        out.append((a + (1 if k % 2 else -1), c + (1 if (k // 2) % 2 else -1)))
    return out


def judge(notes: list, was: list, done: int) -> str:
    """남은 음표가 몇 번째 것인가. 옮기지 않은 음표가 하나라도 다르거나 두 값이 섞였으면 빈 글."""
    pitch = {n.id: n.pitch for n in notes}
    rest = lambda ns: [(n.id, n.start, n.end, n.pitch) for n in ns if n.id not in MOVED]  # noqa: E731
    if rest(notes) != rest(was) or [(n.id, n.start, n.end) for n in notes] != [(n.id, n.start, n.end) for n in was]:
        return ""
    st, now = states(done + 1), tuple(pitch[i] for i in MOVED)
    return "마지막으로 마친 것" if now == st[done] else "쓰던 것" if now == st[done + 1] else ""


def once(kind: str, made: Path, was: list, d: Path, n: int, rnd: random.Random) -> tuple[str, list[str]]:
    """한 번 끝내고 다시 본다. (남은 것, 어긋난 것)"""
    from amp.app.autosave import AutosaveManager
    from amp.engine.worker_client import worker_env
    from amp.project.workspace import open_folder
    from amp.storage.project_file import load_project

    root, work, bad = d / f"사본 {n}", d / f"w{n}", []
    shutil.copytree(made, root)
    before = tree(root)
    env = worker_env() | {"QT_QPA_PLATFORM": "offscreen", "PYTHONIOENCODING": "utf-8", "PYTHONPATH": str(Path(__file__).resolve().parents[2])}
    p = subprocess.Popen([sys.executable, "-m", "amp.devtools.kill_check", "--child", kind, "--root", str(root), "--work", str(work)], env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                         text=True, encoding="utf-8")
    while (line := p.stdout.readline()) and not line.startswith("READY"):
        pass
    if not line:
        p.wait()
        return "", ["앱이 뜨지 않음"]
    time.sleep(rnd.uniform(0.0, 0.5))
    os.kill(int(line.split()[1]), getattr(signal, "SIGKILL", signal.SIGTERM))  # Windows의 .venv는 python.exe가 진짜 파이썬을 따로 띄운다. 앱인 쪽을 끝낸다. Windows에서는 TerminateProcess다
    rest = [x.split() for x in p.stdout.read().splitlines() if x.startswith("SAVED ")]
    p.wait()
    done = int(rest[-1][1]) if rest else 0
    if kind == "save":
        try:
            notes = open_folder(root)[0].load_project()[0].score.notes()
        except Exception as e:  # noqa: BLE001 - 어떤 까닭이든 다시 열리지 않으면 유실이다
            return "", [f"다시 열리지 않음 ({type(e).__name__}, 저장 {done}번 뒤)"]
        what = judge(notes, was, done)
        return what, bad if what else [f"저장이 섞이거나 다름 (저장 {done}번 뒤)"]
    if tree(root) != before:
        bad.append("저장본이 달라짐")
    found = AutosaveManager.find_orphans(str(work / "recovery"))
    if not found:
        return "자동 저장 전", bad + ([f"{done}번 자동 저장했는데 남은 것이 없음"] if done else [])
    same = lambda x: os.path.normcase(os.path.realpath(x))  # noqa: E731 - Windows의 임시 폴더는 짧은 이름(8.3)으로 오기도 한다
    if same(found[0].original_path) != same(root):
        bad.append("원래 프로젝트를 모름")
    what = judge(load_project(found[0].project_path).score.notes(), was, done)
    return what, bad if what else [*bad, f"자동 저장이 섞이거나 다름 ({done}번 뒤)"]


def run(trials: int, kinds=tuple(KINDS), log=print) -> dict:
    from amp import VERSION_LABEL

    rep: dict = {"schema": "sonatlas.kill_check", "version": VERSION_LABEL, "how": "TerminateProcess" if os.name == "nt" else "SIGKILL", "kinds": {}}
    with tempfile.TemporaryDirectory(prefix="강제 종료 ", ignore_cleanup_errors=True) as tmp:
        d = Path(tmp)
        b = bench(d / "make")
        made = make(b, d)
        was = b.w.doc.score.notes()
        b.close()
        for kind in kinds:
            rnd, got, bad = random.Random(95), Counter(), []
            for n in range(trials):
                sub = d / f"{kind} {n}"
                sub.mkdir()
                what, wrong = once(kind, made, was, sub, n, rnd)
                got[what] += bool(what)
                bad += [f"{n}: {x}" for x in wrong]
                shutil.rmtree(sub, ignore_errors=True)
            rep["kinds"][kind] = {"trials": trials, "found": {k: v for k, v in got.items() if v}, "bad": bad}
            log(line(kind, rep["kinds"][kind]))
    return rep


def line(kind: str, r: dict) -> str:
    left = ", ".join(f"{k} {v}번" for k, v in r["found"].items()) or "없음"
    return f"{KINDS[kind]} 도중 강제 종료 {r['trials']}번: 남은 것 {left}. " + (f"어긋난 것 {len(r['bad'])}개: " + " / ".join(r["bad"][:5]) if r["bad"] else "어긋난 것 없음")


def lines(rep: dict) -> list[str]:
    return [line(k, r) for k, r in rep.get("kinds", {}).items()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="저장 도중 강제 종료와 복구 점검. 합성음과 임시 폴더만 쓴다.")
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--child", choices=tuple(KINDS), help=argparse.SUPPRESS)
    ap.add_argument("--root", type=Path, help=argparse.SUPPRESS)
    ap.add_argument("--work", type=Path, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.child:
        child(a.child, a.root, a.work)
    rep = run(a.trials)
    if a.out:
        a.out.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    return int(any(r["bad"] for r in rep["kinds"].values()))


if __name__ == "__main__":
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    r = main()
    sys.stdout.flush()
    os._exit(r)
