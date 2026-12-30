"""긴 음원과 오래 쓰기 점검 (v0.9.5, T151·T152). 실제 메인 창을 지금 화면에 띄우고 스스로 누른다.

    python -m amp.devtools.long_run --minutes 0.3 5 30 60 --opens 30 --soak 60 --out 결과.json
    python -m amp.devtools.long_run --minutes 0.3 --opens 5 --soak 3 --out 결과.json      맛보기 (10분 안팎)

길이마다 만들기, 외부 분리 결과 가져오기, 재생, 찾아가기, 구간 반복, 확대·이동, 고치기·저장, 분석 취소 두 번과 다시 실행, 닫기를 한다.
이어서 열기·닫기를 되풀이하고, 가장 긴 곡을 정한 시간만큼 재생하며 계속 만진다.

- 음원은 스스로 만든 합성음이고 임시 폴더에만 둔다. 설정·복구·프로젝트 폴더도 임시로 바꾼다. 사용자의 설정과 프로젝트를 읽거나 쓰지 않는다. 내려받지 않는다
- 화면 지연은 10ms마다 울리는 타이머가 늦은 만큼이다. 사람이 느끼는 지연과 같지 않다
- 메모리 추세는 앞의 4분의 1(많아야 10분)을 버리고 직선을 맞춘 기울기다. 판정하지 않고 값만 적는다
- 화면이 0.25초 넘게 멈추면 그때 돌던 함수의 이름을 적는다 (stalls)
- 결과에는 이름과 경로를 적지 않는다"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import os
import platform
import sys
import tempfile
import threading
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np

TICK_MS = 10
MB = 2 ** 20


# --- 프로세스의 자원 --------------------------------------------------------------------------------

def _linux(pid: int) -> dict:
    out = {}
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        k, _, v = line.partition(":")
        if k in ("VmRSS", "VmHWM"):
            out["rss_mb" if k == "VmRSS" else "peak_mb"] = round(int(v.split()[0]) / 1024, 1)
        elif k == "Threads":
            out["threads"] = int(v)
    out["handles"] = len(os.listdir(f"/proc/{pid}/fd"))
    kids = 0
    for p in os.listdir("/proc"):
        if p.isdigit():
            with contextlib.suppress(OSError):
                kids += Path(f"/proc/{p}/stat").read_text().rsplit(")", 1)[1].split()[1] == str(pid)
    out["children"] = kids
    return out


def _windows(pid: int) -> dict:
    import ctypes
    from ctypes import wintypes as W

    class PMC(ctypes.Structure):
        _fields_ = [("cb", W.DWORD), ("faults", W.DWORD), *((n, ctypes.c_size_t) for n in ("peak_ws", "ws", "a", "b", "c", "d", "pagefile", "peak_pagefile", "private"))]

    class ENTRY(ctypes.Structure):
        _fields_ = [("size", W.DWORD), ("usage", W.DWORD), ("pid", W.DWORD), ("heap", ctypes.c_size_t), ("module", W.DWORD), ("threads", W.DWORD), ("parent", W.DWORD),
                    ("base", W.LONG), ("flags", W.DWORD), ("exe", W.WCHAR * 260)]

    k32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
    k32.GetCurrentProcess.restype = k32.CreateToolhelp32Snapshot.restype = W.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [W.HANDLE, ctypes.POINTER(PMC), W.DWORD]
    k32.GetProcessHandleCount.argtypes = [W.HANDLE, ctypes.POINTER(W.DWORD)]
    k32.Process32FirstW.argtypes = k32.Process32NextW.argtypes = [W.HANDLE, ctypes.POINTER(ENTRY)]
    k32.CloseHandle.argtypes = [W.HANDLE]
    me, m, n = k32.GetCurrentProcess(), PMC(), W.DWORD()
    m.cb = ctypes.sizeof(PMC)
    psapi.GetProcessMemoryInfo(me, ctypes.byref(m), m.cb)
    k32.GetProcessHandleCount(me, ctypes.byref(n))
    out = {"rss_mb": round(m.ws / MB, 1), "peak_mb": round(m.peak_ws / MB, 1), "private_mb": round(m.private / MB, 1), "handles": int(n.value), "threads": 0, "children": 0}
    snap, e = k32.CreateToolhelp32Snapshot(2, 0), ENTRY()
    e.size = ctypes.sizeof(ENTRY)
    ok = k32.Process32FirstW(snap, ctypes.byref(e))
    while ok:
        if e.pid == pid:
            out["threads"] = int(e.threads)
        out["children"] += e.parent == pid
        ok = k32.Process32NextW(snap, ctypes.byref(e))
    k32.CloseHandle(snap)
    return out


def resources() -> dict:
    """이 프로세스의 상주 메모리, 스레드, 자식 프로세스, 열린 파일(핸들) 수. 재지 못한 것은 빼고 돌려준다."""
    try:
        return (_windows if os.name == "nt" else _linux)(os.getpid())
    except Exception as e:  # noqa: BLE001 - 재지 못해도 시험은 이어 간다
        return {"error": type(e).__name__, "threads": threading.active_count()}


def vram_mb() -> float | None:
    from amp.devtools.gpu_check import nvidia_smi

    got = nvidia_smi("memory.used")
    with contextlib.suppress(Exception):
        return float(got[0].split()[0]) if got else None
    return None


def held(root: Path) -> int:
    """프로젝트를 닫은 뒤에도 이 프로세스가 잡고 있는 그 폴더의 파일 수. Windows에서는 폴더 이름을 바꿔 보고 못 바꾸면 1."""
    if os.name == "nt":
        other = root.with_name(root.name + " 확인")
        try:
            root.rename(other)
            other.rename(root)
        except OSError:
            return 1
        return 0
    n = 0
    for f in os.listdir("/proc/self/fd"):
        with contextlib.suppress(OSError):
            n += os.readlink(f"/proc/self/fd/{f}").startswith(str(root))
    return n


# --- 소리 -----------------------------------------------------------------------------------------

def write_song(folder: Path, minutes: float) -> tuple[Path, Path, Path, float]:
    """(섞은 소리, 보컬, 반주, 초). 12초짜리 합성 노래를 이어 붙인다. 44.1kHz 16비트 스테레오."""
    import soundfile as sf

    from amp.devtools.feature_check import test_audio

    v, sr = test_audio()
    v = np.clip(v * 0.6, -0.7, 0.7)
    t = np.arange(len(v)) / sr
    b = 0.12 * np.sin(2 * np.pi * 110 * t) * (0.6 + 0.4 * np.cos(2 * np.pi * 2 * t)) + 0.02 * np.random.default_rng(3).standard_normal(len(v))
    n, paths = int(round(minutes * 60 * sr)), [folder / f"{k}.wav" for k in ("섞은 소리", "보컬", "반주")]
    for p, y in zip(paths, (v + b, v, b), strict=True):
        block = np.stack([y, y], 1).astype(np.float32)
        with sf.SoundFile(str(p), "w", sr, 2, "PCM_16") as f:
            left = n
            while left > 0:
                f.write(block[:left])
                left -= len(block)
    return (*paths, n / sr)


# --- 창 -------------------------------------------------------------------------------------------

class Slow(Exception):
    """정한 시간 안에 끝나지 않았다."""


class Watch(threading.Thread):
    """화면이 오래 멈추면 그동안 메인 스레드가 어디에 있었는지 적는다 (v0.9.9). 파일 이름과 함수 이름만 적고 값은 적지 않는다.

    멈춘 길이는 Bench의 시계가 잰 것을 받는다. 이 스레드는 그 사이에 본 자리만 댄다. 멈춘 까닭을 좁히는 단서다.
    파이썬이 잠금을 쥔 채 멈추면 들여다볼 수 없어 '보지 못함'으로 남고, Qt 안에서 멈추면 Qt를 부른 자리까지만 보인다."""

    EVERY, OVER_MS, KEEP = 0.04, 250.0, 60

    def __init__(self, bench) -> None:
        super().__init__(daemon=True)
        self.bench, self.main, self.rows, self.done = bench, threading.get_ident(), [], threading.Event()
        self.seen: deque = deque(maxlen=2000)
        self.quiet = False  # 음원을 만드는 동안. 앱이 멈춘 것이 아니다

    def run(self) -> None:
        while not self.done.wait(self.EVERY):
            now = time.perf_counter()
            if not self.quiet and now - self.bench._last > 2 * self.EVERY:  # noqa: SLF001
                self.seen.append((now, self.where()))

    def where(self) -> str:
        f, out = sys._current_frames().get(self.main), []  # noqa: SLF001
        while f is not None:
            name = f.f_code.co_filename.replace("\\", "/")
            if "/amp/" in name or not out:
                out.append(f"{name.rsplit('/amp/', 1)[1] if '/amp/' in name else name.rsplit('/', 1)[-1]}:{f.f_code.co_name}")
            f = f.f_back
        return " < ".join(out[:6])

    def note(self, ms: float, since: float) -> None:
        """시계가 ms만큼 늦었다. since는 그 앞에 울린 때."""
        got = Counter(where for t, where in list(self.seen) if t > since)
        self.seen.clear()
        if ms < self.OVER_MS or self.quiet:
            return
        self.rows.append({"ms": round(ms, 1), "at_s": round(time.perf_counter() - self.bench.t0, 1), "where": [{"stack": k, "seen": n} for k, n in got.most_common(3)] or "보지 못함"})
        self.rows = sorted(self.rows, key=lambda r: -r["ms"])[:self.KEEP]


class Bench:
    def __init__(self, work: Path, play: bool, log=print) -> None:
        from PySide6.QtCore import QSettings, Qt, QTimer
        from PySide6.QtWidgets import QApplication, QMessageBox

        self.log, self.work, self.play = log, work, play
        QSettings.setDefaultFormat(QSettings.Format.IniFormat)
        QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(work / "settings"))
        QApplication.setOrganizationName("SONATLAS-long-run")
        QApplication.setApplicationName("SONATLAS-long-run")
        self.app = QApplication.instance() or QApplication(["long_run"])
        from amp.app import main_window as MW
        from amp.app.theme import apply_theme

        apply_theme(self.app)
        yes = QMessageBox.StandardButton
        QMessageBox.question = staticmethod(lambda *a, **k: yes.Yes)
        QMessageBox.warning = QMessageBox.information = staticmethod(lambda *a, **k: yes.Ok)
        self.errors: list[str] = []
        MW.MainWindow._show_error = lambda w, title, msg, details="": self.errors.append(title)

        class Keep:  # 다시 분석한 결과를 어떻게 반영할지 묻는 창: 늘 '고친 것 유지'
            DialogCode, mode = MW.ReanalysisDialog.DialogCode, MW.KEEP_EDITS

            def __init__(self, *a) -> None:
                pass

            def exec(self):
                return self.DialogCode.Accepted

        MW.ReanalysisDialog = Keep
        self.w = MW.MainWindow(recovery_dir=str(work / "recovery"), projects_root=str(work / "projects"))
        self.w.resize(1500, 900)
        self.w.show()
        self.gaps: list[float] = []
        self.series: list[dict] = []
        self.t0 = self._last = time.perf_counter()
        self.watch = Watch(self)
        self.timer = QTimer()
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.setInterval(TICK_MS)
        self.timer.timeout.connect(self._tick)
        self.timer.start()
        self.watch.start()

    def _tick(self) -> None:
        now = time.perf_counter()
        late, since = max(0.0, (now - self._last) * 1000 - TICK_MS), self._last
        self.gaps.append(late)
        self._last = now
        if late >= 2 * TICK_MS:
            self.watch.note(late, since)

    def _late(self) -> None:
        """화면이 방금 돌았는데 시계가 아직 울리지 못했으면 지금 적는다. 실제 Windows에서 짧은 기다림 안에 시계가 울리지 못해 음표 고치기 열 번이 멈춤 하나로 합쳐졌다 (v0.9.9)."""
        if time.perf_counter() - self._last > TICK_MS / 1000:
            self._tick()

    def wait(self, seconds: float) -> None:
        from PySide6.QtCore import QEventLoop, QTimer

        loop = QEventLoop()
        QTimer.singleShot(int(seconds * 1000), loop.quit)
        loop.exec()
        self._late()

    def until(self, ok, timeout: float, what: str) -> float:
        """ok()가 참이 될 때까지 걸린 ms."""
        from PySide6.QtCore import QEventLoop, QTimer

        t, loop, timer = time.perf_counter(), QEventLoop(), QTimer()
        timer.setInterval(2)
        timer.timeout.connect(lambda: loop.quit() if ok() or time.perf_counter() - t > timeout else None)
        if not ok():
            timer.start()
            loop.exec()
            timer.stop()
            self._late()
        if not ok():
            raise Slow(f"{what}: {timeout:.0f}초 안에 끝나지 않음")
        return (time.perf_counter() - t) * 1000

    def take_gaps(self) -> dict:
        g, self.gaps = np.array(self.gaps or [0.0]), []
        return {"n": len(g), "p50_ms": round(float(np.percentile(g, 50)), 1), "p95_ms": round(float(np.percentile(g, 95)), 1), "p99_ms": round(float(np.percentile(g, 99)), 1),
                "max_ms": round(float(g.max()), 1), "over_100ms": int((g >= 100).sum()), "over_400ms": int((g >= 400).sum())}

    def sample(self, where: str) -> dict:
        r = {"t_s": round(time.perf_counter() - self.t0, 1), "at": where, **resources()}
        self.series.append(r)
        return r

    # --- 동작 -------------------------------------------------------------------------------------

    def settled(self) -> bool:
        s = self.w.session
        return s.audio is not None and not s.busy and self.w.runner.active_count == 0

    def create(self, mix: Path, name: str) -> float:
        s = self.w.session
        self.w.doc.mark_saved(self.w.doc.file_path or "")
        t = time.perf_counter()
        s.create_from_audio(str(mix), name, "copy")
        self.until(lambda: s.folder is not None and s.folder.name == name and self.settled(), 600, "음원 열기")
        return (time.perf_counter() - t) * 1000

    def open(self, root: Path, stems: bool) -> float:
        s, t = self.w.session, time.perf_counter()
        if self.w.open_project(str(root)) is False:
            raise Slow("프로젝트를 열지 못함")
        self.until(lambda: self.settled() and (not stems or bool(s.stems)), 600, "프로젝트 열기")
        return (time.perf_counter() - t) * 1000

    def close(self) -> dict:
        """프로젝트를 닫고 남은 것."""
        s = self.w.session
        root, t = s.folder.root, time.perf_counter()
        self.w.doc.mark_saved(self.w.doc.file_path or "")
        s.close()
        ms = (time.perf_counter() - t) * 1000
        self.until(lambda: not s.busy and self.w.runner.active_count == 0, 120, "닫은 뒤 정리")  # 뒤에서 돌던 검토도 끝나야 소리를 놓는다
        idle = (time.perf_counter() - t) * 1000
        self.wait(0.5)
        gc.collect()
        return {"close_ms": round(ms, 1), "idle_ms": round(idle, 1), "files_held": held(root), **self.sample("닫음")}

    def seek(self, to: float, playing: bool) -> float:
        p = self.w.player
        t = time.perf_counter()
        self.w.seek(to)
        if playing:
            self.until(lambda: p.state.value == "playing" and to + 0.005 < p.position() < to + 10, 10, "찾아가기")  # 그 자리에서 소리가 다시 나아간다
        else:
            self.app.processEvents()
        return (time.perf_counter() - t) * 1000

    def look(self, at: float, span: float) -> None:
        """그 자리를 span초 폭으로 보이고 조금씩 민다."""
        self.w.zoom_to_span(max(0.0, at - span / 2), at + span / 2)
        bar = self.w.view.horizontalScrollBar()
        for _ in range(6):
            bar.setValue(bar.value() + 60)
            self.wait(0.03)

    def edit(self, k: int) -> None:
        """음표 셋을 옮기고 되돌리고 다시 하고 되돌린다. 끝나면 처음과 같다."""
        d = self.w.doc
        ids = [n.id for n in d.score.notes()][k % max(1, len(d.score) - 3):][:3]
        if not ids:
            return
        self.w.view.roll.select_ids(ids)
        d.move_notes(ids, 0.0, 1)
        self.wait(0.02)
        d.undo_stack.undo()
        d.undo_stack.redo()
        d.undo_stack.undo()

    def cancel_analysis(self, after: float) -> dict:
        s = self.w.session
        s.run_analysis(self.settings())
        self.until(lambda: s.busy, 30, "분석 시작")
        self.wait(after)
        if not s.busy:
            return {"finished_before_cancel": True}
        during, t = resources().get("children"), time.perf_counter()
        s.cancel_analysis()
        self.until(lambda: not s.busy, 120, "분석 취소")
        ms = round((time.perf_counter() - t) * 1000, 1)
        self.wait(0.3)
        return {"after_s": after, "cancel_ms": ms, "children_during": during, "children_after": resources().get("children")}

    def settings(self):
        from amp.engine.settings import AnalysisSettings

        return AnalysisSettings(separation="htdemucs" if self.w.session.manifest is not None else "none", device="auto")


def _rng(k: int) -> np.random.Generator:
    return np.random.default_rng(1000 + k)


def one_song(b: Bench, minutes: float, full: bool, log) -> tuple[dict, Path]:
    """한 길이의 곡 하나. full이면 분석을 끝까지 한 번 한다."""
    from amp.core.model import Note

    d, rng = {"minutes": minutes}, _rng(int(minutes * 10))
    src = Path(tempfile.mkdtemp(prefix="song ", dir=b.work))
    b.watch.quiet = True
    mix, vocal, inst, dur = write_song(src, minutes)
    b.wait(0.2)  # 음원을 만드느라 이 도구가 멈춘 시간은 앱의 지연이 아니다
    b.take_gaps()
    b.watch.quiet = False
    d["create_ms"] = round(b.create(mix, f"곡 {minutes:g}분"), 1)
    root = b.w.session.folder.root
    d["after_create"], d["ui_create"] = b.sample("만듦"), b.take_gaps()
    t = time.perf_counter()
    b.w.session.import_stems(str(vocal), str(inst), "합성")
    b.until(lambda: b.settled() and "vocals" in b.w.session.stems, 1200, "분리 결과 가져오기")
    d["import_stems_s"] = round(time.perf_counter() - t, 1)
    for p in (mix, vocal, inst):
        p.unlink()
    src.rmdir()
    d["after_stems"], d["ui_stems"] = b.sample("분리 결과"), b.take_gaps()
    count = int(dur * 2) - 2
    b.w.doc._push([], [Note(f"L{k}", 0.25 + 0.5 * k, 0.65 + 0.5 * k, 55 + (k * 5) % 14) for k in range(count)], "시험 음표")
    b.wait(0.5)
    d["notes"], d["ui_notes"] = count, b.take_gaps()

    p = b.w.player
    if b.play:
        b.w.seek(0.0)
        t = time.perf_counter()
        p.play()
        b.until(lambda: p.position() > 0.01, 15, "재생 시작")
        d["play_start_ms"] = round((time.perf_counter() - t) * 1000, 1)
    seeks = []
    for x in rng.uniform(0, max(0.5, dur - 4), 20):
        seeks.append(b.seek(float(x), b.play) or 0.0)
        b.wait(0.02)  # 사람이 누르는 것처럼 사이에 화면이 돈다. 없으면 스무 번이 멈춤 하나로 재어진다
    d["seek_ms"] = {"p50": round(float(np.percentile(seeks, 50)), 1), "p95": round(float(np.percentile(seeks, 95)), 1), "max": round(max(seeks), 1)}
    d["ui_seek"] = b.take_gaps()
    if b.play:
        out = 0
        for x in rng.uniform(1, max(1.5, dur - 5), 5):
            b.w.listening.set_region(float(x), float(x) + 0.8, enable=True)
            b.seek(float(x), True)
            for _ in range(12):
                b.wait(0.1)
                out += not (x - 0.05 <= p.position() <= x + 0.85)
            b.w.listening.clear_region()
        d["loop"] = {"loops": 5, "samples": 60, "outside": out}
        d["ui_loop"] = b.take_gaps()
    for x in rng.uniform(0, dur, 12):
        b.look(float(x), float(rng.choice([4, 20, 120])))
    b.w.view.zoom_to_fit()
    b.wait(0.3)
    d["ui_zoom"] = b.take_gaps()
    p.stop()
    before = [(n.id, n.start, n.end, n.pitch) for n in b.w.doc.score.notes()]
    for k in range(10):
        b.edit(k * 37)
    d["edits_restored"], d["ui_edit"] = before == [(n.id, n.start, n.end, n.pitch) for n in b.w.doc.score.notes()], b.take_gaps()
    t = time.perf_counter()
    ok = b.w.save()
    d["save"] = {"ok": bool(ok), "ms": round((time.perf_counter() - t) * 1000, 1)}
    b.w.doc.move_notes([before[0][0]], 0.0, 1)
    t = time.perf_counter()
    b.w.autosave.save_now()
    d["autosave_ms"], d["ui_save"] = round((time.perf_counter() - t) * 1000, 1), b.take_gaps()
    b.w.doc.undo_stack.undo()
    d["cancel"] = [b.cancel_analysis(a) for a in (0.3, 1.0, 1.7, 4.0)]
    d["ui_cancel"] = b.take_gaps()
    if full:
        t = time.perf_counter()
        b.w.session.run_analysis(b.settings())
        b.until(lambda: not b.w.session.busy and time.perf_counter() - t > 0.5, 3600, "분석")
        b.wait(1.0)
        d["analysis_after_cancel"] = {"seconds": round(time.perf_counter() - t, 1), "notes": len(b.w.doc.project.analysis.notes) if b.w.doc.project.analysis else 0}
        d["ui_analysis"] = b.take_gaps()
        # 앞서 분석한 곡은 피치를 다시 재지 않아 분리 결과 읽기, 음표 찾기, 파형 준비에 바로 닿는다. 그 자리마다 취소해 본다
        d["cancel_again"] = [b.cancel_analysis(round(k * minutes, 2)) for k in (0.02, 0.05, 0.08, 0.11, 0.14)]
        b.wait(1.0)
        d["after_again"] = resources()
        d["ui_again"] = b.take_gaps()
    b.w.save()
    d["close"] = b.close()
    log(f"{minutes:g}분: 만들기 {d['create_ms'] / 1000:.1f}초, 찾아가기 P95 {d['seek_ms']['p95']}ms, 취소 {[c.get('cancel_ms') for c in d['cancel']]}ms, 닫은 뒤 {d['close'].get('rss_mb')}MB")
    return d, root


def trend(series: list[dict], key: str = "rss_mb") -> dict:
    """앞의 4분의 1(많아야 10분)을 버린 기울기와 앞뒤 가운뎃값."""
    pts = [(r["t_s"], r[key]) for r in series if key in r]
    if len(pts) < 8:
        return {"points": len(pts), "reason": "점이 모자람"}
    t0, t1 = pts[0][0], pts[-1][0]
    cut = t0 + min(600.0, (t1 - t0) / 4)
    warm = np.array([p for p in pts if p[0] >= cut])
    slope = float(np.polyfit(warm[:, 0], warm[:, 1], 1)[0]) * 3600
    third = max(1, len(warm) // 3)
    return {"points": len(warm), "dropped_s": round(cut - t0, 1), "per_hour": round(slope, 2), "first_median": round(float(np.median(warm[:third, 1])), 1),
            "last_median": round(float(np.median(warm[-third:, 1])), 1), "max": round(float(max(p[1] for p in pts)), 1)}


def reopen(b: Bench, roots: list[Path], times: int, log) -> dict:
    rows = []
    b.take_gaps()
    for k in range(times):
        ms = b.open(roots[k % len(roots)], True)
        b.w.view.zoom_to_fit()
        b.wait(0.2)
        got = b.close()
        rows.append({"open_ms": round(ms, 1), **{x: got.get(x) for x in ("close_ms", "files_held", "rss_mb", "threads", "children", "handles")}})
    r = {"times": len(rows), "rows": rows, "ui": b.take_gaps(), "files_held": sum(x["files_held"] for x in rows)}
    late = rows[len(rows) // 4:]
    for k in ("rss_mb", "threads", "children", "handles"):
        if len(late) >= 4 and all(x.get(k) is not None for x in late):
            r[k] = {"first": late[0][k], "last": late[-1][k], "per_open": round(float(np.polyfit(range(len(late)), [x[k] for x in late], 1)[0]), 3)}
    log(f"열고 닫기 {len(rows)}번: 메모리 {r.get('rss_mb')}, 남은 파일 {r['files_held']}")
    return r


def soak(b: Bench, root: Path, minutes: float, log, stop=lambda: False) -> dict:
    """가장 긴 곡을 재생하며 계속 만진다. 3초마다 한 가지, 10초마다 자원, 5분마다 저장, 10분마다 분석을 켰다 취소."""
    d: dict = {"asked_min": minutes, "actions": {}}
    b.open(root, True)
    b.take_gaps()
    p, dur = b.w.player, b.w.session.audio.duration
    start = time.perf_counter()
    mark, series, windows, cancels, errors, seeks = len(b.series), b.series, [], [], [], []
    before = [(n.id, n.start, n.end, n.pitch) for n in b.w.doc.score.notes()]
    nxt = {"sample": 0.0, "window": 600.0, "save": 300.0, "analysis": 420.0}
    names, k = ["seek", "zoom", "edit", "scroll", "loop", "track", "panel"], 0
    rng = _rng(7)
    if b.play:
        p.play()
    while (now := time.perf_counter() - start) < minutes * 60 and not stop():
        act = names[k % len(names)]
        k += 1
        d["actions"][act] = d["actions"].get(act, 0) + 1
        x = float(rng.uniform(0, max(0.5, dur - 6)))
        try:
            if b.play and p.state.value != "playing":
                p.play()
            if act == "seek":
                seeks.append(b.seek(x, b.play))
            elif act == "zoom":
                b.look(p.position(), float(rng.choice([3, 10, 60, 600])))
            elif act == "edit":
                b.edit(k * 13)
            elif act == "scroll":
                b.w.reveal_time(x)
            elif act == "loop":
                b.w.listening.set_region(x, x + 1.0, enable=True)
                b.seek(x, b.play)
                b.wait(1.5)
                b.w.listening.clear_region()
            elif act == "track":
                b.w.player.set_track_states({n: {"mute": (i + k) % 3 == 0} for i, n in enumerate(list(b.w.player.tracks))})
            else:
                b.w.right_tabs.setCurrentIndex(k % max(1, b.w.right_tabs.count()))
            if now >= nxt["save"]:
                nxt["save"] += 300
                b.w.doc.move_notes([before[0][0]], 0.0, 1)
                b.w.autosave.save_now()
                b.w.doc.undo_stack.undo()
                b.w.save()
                d["actions"]["save"] = d["actions"].get("save", 0) + 1
            if now >= nxt["analysis"]:
                nxt["analysis"] += 600
                cancels.append(b.cancel_analysis(5.0))
        except Slow as e:
            errors.append(str(e))
        if now >= nxt["sample"]:
            nxt["sample"] = now + 10
            b.sample("오래 쓰기")
        if now >= nxt["window"]:
            nxt["window"] += 600
            windows.append(b.take_gaps())
            log(f"{now / 60:.0f}분: {series[-1].get('rss_mb')}MB, 지연 P95 {windows[-1]['p95_ms']}ms 최대 {windows[-1]['max_ms']}ms")
        b.wait(2.0)
    p.stop()
    windows.append(b.take_gaps())
    mine = series[mark:]
    d |= {"done_min": round((time.perf_counter() - start) / 60, 2), "windows_10min": windows, "cancel": cancels, "slow": errors, "app_errors": list(b.errors),
          "seek_ms": {"n": len(seeks), "p95": round(float(np.percentile(seeks, 95)), 1), "max": round(max(seeks), 1)} if seeks else None,
          "notes_unchanged": before == [(n.id, n.start, n.end, n.pitch) for n in b.w.doc.score.notes()],
          "rss_mb": trend(mine), "threads": trend(mine, "threads"), "handles": trend(mine, "handles"), "children_max": max([*(r.get("children", 0) for r in mine), *(c.get("children_during", 0) for c in cancels)], default=0), "vram_mb": vram_mb()}
    b.w.save()
    d["close"] = b.close()
    log(f"오래 쓰기 {d['done_min']}분: 메모리 {d['rss_mb']}")
    return d


def run(minutes: list[float], opens: int, soak_min: float, out: Path | None, play: bool = True, full: list[float] | None = None, work: str | None = None, log=print) -> dict:
    from amp import VERSION_LABEL

    rep: dict = {"schema": "sonatlas.long_run", "version": VERSION_LABEL, "system": platform.system(), "release": platform.release() if platform.system() != "Linux" else "", "cpus": os.cpu_count(),
                 "platform_plugin": os.environ.get("QT_QPA_PLATFORM", ""), "tick_ms": TICK_MS, "play": play, "vram_mb": vram_mb(), "songs": [], "reopen": None, "soak": None, "failed": []}
    from amp.devtools.feature_check import is_wine

    rep["wine"] = is_wine()

    def keep() -> None:
        if out is not None:
            tmp = out.with_suffix(".tmp")
            tmp.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(tmp, out)

    with tempfile.TemporaryDirectory(prefix="SONATLAS 오래 쓰기 ", dir=work, ignore_cleanup_errors=True) as tmp:
        b = Bench(Path(tmp), play, log)
        b.wait(1.0)
        rep["start"], rep["ui_idle"] = b.sample("켬"), b.take_gaps()
        roots: dict[float, Path] = {}
        for m in minutes:
            try:
                got, roots[m] = one_song(b, m, m in (full if full is not None else [x for x in minutes if x <= 5]), log)
                rep["songs"].append(got)
            except Slow as e:
                rep["failed"].append({"minutes": m, "why": str(e)})
                log(f"{m:g}분: {e}")
            keep()
        if roots and opens:
            rep["reopen"] = reopen(b, [r for m, r in sorted(roots.items()) if m <= 5] or list(roots.values()), opens, log)
            keep()
        if roots and soak_min:
            rep["soak"] = soak(b, roots[max(roots)], soak_min, log)
        b.watch.done.set()
        rep["app_errors"], rep["stalls"], rep["series"] = list(b.errors), b.watch.rows, b.series
        keep()
        b.w.doc.mark_saved(b.w.doc.file_path or "")
        t = time.perf_counter()
        b.w.close()
        b.app.processEvents()
        rep["quit_ms"] = round((time.perf_counter() - t) * 1000, 1)
        keep()
    return rep


def text(rep: dict) -> str:
    out = [f"긴 음원과 오래 쓰기: SONATLAS {rep['version']}, {rep['system']}{' (Wine, 실제 Windows 아님)' if rep.get('wine') else ''}, CPU {rep['cpus']}개"]
    for s in rep["songs"]:
        out.append(f"- {s['minutes']:g}분 (음표 {s['notes']}개): 만들기 {s['create_ms'] / 1000:.1f}초 · 찾아가기 P95 {s['seek_ms']['p95']}ms · 확대·이동 중 지연 P95 {s['ui_zoom']['p95_ms']}ms, 최대 {s['ui_zoom']['max_ms']}ms · "
                   f"저장 {s['save']['ms']:.0f}ms · 분석 취소 {'·'.join(str(c.get('cancel_ms', '끝난 뒤')) for c in s['cancel'] + s.get('cancel_again', []))}ms · 최대 메모리 {max(s[k].get('peak_mb', 0) for k in ('after_create', 'after_stems', 'close')):.0f}MB · 닫은 뒤 {s['close'].get('rss_mb')}MB, 잡고 있는 파일 {s['close']['files_held']}개")
    if r := rep.get("reopen"):
        out.append(f"- 열고 닫기 {r['times']}번: 닫은 뒤 메모리 {r.get('rss_mb')}, 스레드 {r.get('threads')}, 잡고 있는 파일 {r['files_held']}개")
    if s := rep.get("soak"):
        out.append(f"- 이어서 {s['done_min']}분 (목표 {s['asked_min']:g}분): 메모리 {s['rss_mb']}, 자식 프로세스 최대 {s['children_max']}개, 10분마다 지연 P95 {[w['p95_ms'] for w in s['windows_10min']]}ms, 최대 {max(w['max_ms'] for w in s['windows_10min'])}ms, 늦은 동작 {len(s['slow'])}번, 분석 취소 {len(s['cancel'])}번 최대 {max((c.get('cancel_ms', 0) for c in s['cancel']), default=0)}ms")
    if w := rep.get("stalls"):
        first = w[0]["where"] if isinstance(w[0]["where"], str) else w[0]["where"][0]["stack"]
        out.append(f"- 화면이 0.25초 넘게 멈춘 것 {len(w)}{'번 이상' if len(w) >= Watch.KEEP else '번'}. 가장 긴 것 {w[0]['ms']:.0f}ms, 그때 있던 자리: {first}")
    out += [f"- 끝내지 못한 것: {f['minutes']:g}분 ({f['why']})" for f in rep["failed"]]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="긴 음원과 오래 쓰기 점검. 합성음과 임시 폴더만 쓴다.")
    ap.add_argument("--minutes", type=float, nargs="+", default=[0.3, 5.0])
    ap.add_argument("--full", type=float, nargs="*", default=None, help="분석을 끝까지 할 길이 (쓰지 않으면 5분 이하)")
    ap.add_argument("--opens", type=int, default=30)
    ap.add_argument("--soak", type=float, default=0.0, metavar="분")
    ap.add_argument("--no-play", action="store_true")
    ap.add_argument("--work", default=None, help="임시 폴더를 만들 곳 (60분 음원은 약 5GB)")
    ap.add_argument("--out", type=Path, default=Path("sonatlas_long_run.json"))
    ns = ap.parse_args(argv)
    rep = run(ns.minutes, ns.opens, ns.soak, ns.out, not ns.no_play, ns.full, ns.work, lambda *a: print(*a, flush=True))
    print(text(rep))
    return int(bool(rep["failed"] or rep["app_errors"]))


if __name__ == "__main__":
    sys.exit(main())
