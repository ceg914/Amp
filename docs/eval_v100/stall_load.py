"""화면 멈춤 시험(180~400ms)이 부하에서 넘는 까닭을 가른다 (v0.9.5, T152). 시험의 한도는 바꾸지 않는다.

    QT_QPA_PLATFORM=offscreen python docs/eval_v100/stall_load.py [--times 40] [--load 0 4 8] [--out 결과.json]

화면 스레드를 250ms 재우고, 멈춤 기록기가 적은 값(기록)과 실제로 잠든 시간(실제)을 함께 잰다. 부하는 xz로 난수를 압축하는 프로세스 수다. 이 스크립트가 띄운 것만 끈다."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def one(w, wait) -> tuple[float, float]:
    from PySide6.QtCore import QTimer

    mon = w.ui_stalls
    w.act_zoom_fit.trigger()
    n, real = len(mon.records), []

    def block() -> None:
        t = time.perf_counter()
        time.sleep(0.25)
        real.append((time.perf_counter() - t) * 1000)

    QTimer.singleShot(0, block)
    t = time.perf_counter()
    while time.perf_counter() - t < 5 and not (real and any(r.duration_ms > 150 for r in list(mon.records)[n:])):
        wait(20)
    wait(120)
    got = [r.duration_ms for r in list(mon.records)[n:]]
    return max(got, default=float("nan")), real[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--times", type=int, default=40)
    ap.add_argument("--load", type=int, nargs="+", default=[0, 4, 8])
    ap.add_argument("--level", default="-6", help="xz의 세기. -9e는 프로세스마다 메모리 약 700MB")
    ap.add_argument("--sync", action="store_true", help="쓴 것을 바로 디스크에 내려 설치 파일을 만드는 때처럼 디스크도 바쁘게 한다")
    ap.add_argument("--fresh", action="store_true", help="시험처럼 매번 새 창에서 잰다")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    from PySide6.QtCore import QSettings
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from amp.app.main_window import MainWindow

    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        QSettings.setDefaultFormat(QSettings.Format.IniFormat)
        QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, tmp)
        app = QApplication([])

        def fresh(k: int) -> MainWindow:
            w = MainWindow(recovery_dir=f"{tmp}/r{k}", projects_root=tmp + "/p")
            w.show()
            return w

        def sample(k: int) -> tuple[float, float]:
            """시험과 같은 차례: 새 창을 띄우고 바로 전체 보기를 누른 뒤 화면을 막는다. 창의 첫 그리기도 같은 멈춤에 들어간다."""
            w = fresh(k) if a.fresh else old
            try:
                return one(w, QTest.qWait)
            finally:
                if a.fresh:
                    w.close()
                    w.deleteLater()
                    QTest.qWait(20)

        old = None if a.fresh else fresh(0)
        QTest.qWait(500)
        for load in a.load:
            cmd = f"while :; do head -c 40000000 /dev/urandom | xz {a.level} -T1 > {tmp}/xz$$; {'sync -d ' + tmp + '/xz$$;' if a.sync else ''} done"
            jobs = [subprocess.Popen(["bash", "-c", cmd], start_new_session=True) for _ in range(load)]
            try:
                QTest.qWait(1500)
                got = np.array([sample(k) for k in range(a.times)])
            finally:
                import os
                import signal

                for j in jobs:
                    os.killpg(j.pid, signal.SIGKILL)
                    j.wait()
            rec, real = got[:, 0], got[:, 1]
            rows.append({"load": load, "times": a.times, "recorded_ms": {"p50": round(float(np.median(rec)), 1), "p95": round(float(np.percentile(rec, 95)), 1), "max": round(float(rec.max()), 1)},
                         "slept_ms": {"p50": round(float(np.median(real)), 1), "p95": round(float(np.percentile(real, 95)), 1), "max": round(float(real.max()), 1)},
                         "recorded_minus_slept_max": round(float((rec - real).max()), 1), "outside_180_400": int(((rec < 180) | (rec > 400)).sum())})
            print(rows[-1], flush=True)
    if a.out:
        a.out.write_text(json.dumps({"cpus": __import__("os").cpu_count(), "limit_ms": [180, 400], "fresh_window": a.fresh, "xz": a.level, "sync": a.sync, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
