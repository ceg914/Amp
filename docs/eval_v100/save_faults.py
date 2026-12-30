"""자동 저장 도중의 강제 종료와 가득 찬 디스크 (v0.9.5, T152). 흉내가 아니라 실제로 일으킨다. 모두 이 스크립트가 띄운 프로세스와 임시 폴더의 사본에서만 한다.

    QT_QPA_PLATFORM=offscreen python docs/eval_v100/save_faults.py kill --trials 40
    QT_QPA_PLATFORM=offscreen python docs/eval_v100/save_faults.py full --small <작은 파일 시스템의 빈 폴더>     예: mount -t tmpfs -o size=6m tmpfs <폴더>

kill: 저장과 자동 저장 도중에 앱을 강제로 끝낸다. Windows에서도 돌게 amp/devtools/kill_check.py로 옮겼고 여기서는 그것을 부른다.
full: 디스크를 끝까지 채운 뒤 저장과 자동 저장을 한다. 저장본이 그대로이고 까닭을 알리며, 자리를 만들면 다시 저장돼야 한다.
음소와 가사까지 넣은 프로젝트의 강제 종료는 docs/eval_v085/crash_save.py가 본다. 전원이 꺼지는 것은 어느 쪽도 흉내 내지 못한다."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))


from amp.devtools.kill_check import bench, make, tree  # noqa: E402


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
    ap.add_argument("what", choices=("kill", "full"))
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--small", type=Path)
    a = ap.parse_args()
    if a.what == "kill":
        from amp.devtools import kill_check

        r = kill_check.main(["--trials", str(a.trials)])
    else:
        r = full(a.small)
    sys.stdout.flush()
    os._exit(r)


if __name__ == "__main__":
    main()
