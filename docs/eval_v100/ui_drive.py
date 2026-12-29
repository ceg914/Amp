"""앱을 진짜 창으로 띄우고, 마우스와 키보드를 X 서버를 거쳐 눌러 과제를 끝까지 해 본다 (v0.9.0의 개선 전후 비교).

    DISPLAY=:91 QT_QPA_PLATFORM=xcb PYTHONPATH=<소스 폴더> python ui_drive.py <과제,과제> <결과 폴더> <시험 음원>

- 누르는 일은 xdotool이 한다. 단추가 화면 밖에 있거나 다른 것에 가려 있으면 누르지 못한 것으로 적고, 그때만 단축키로 돌아간다
- 과제마다 클릭 수, 키 입력 수, 뜬 대화상자 수, 걸린 시간, 화면 지연(P95, 최대)을 잰다
- **기계가 누른 시간이다. 처음 쓰는 사람이 걸리는 시간이 아니다**
- 결과에는 가사, 노래 이름, 폴더 이름을 적지 않는다. 화면 사진은 시험용 합성 노래일 때만 쓴다"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

from PySide6.QtCore import QEvent, QObject, QPoint, Qt, QTimer
from PySide6.QtGui import QWindow
from PySide6.QtWidgets import QApplication, QDialog, QToolButton, QWidget

TICK_MS = 10


class Stuck(Exception):
    """과제를 이어 갈 수 없다."""


class Drive(QObject):
    def __init__(self, app: QApplication, out: Path) -> None:
        super().__init__()
        self.app, self.out = app, out
        out.mkdir(parents=True, exist_ok=True)
        self.clicks = self.keys = self.modals = 0
        self.titles: list[str] = []
        self.gaps: list[float] = []
        self.notes: list[str] = []
        self.rows: list[dict] = []
        self.quiet = False
        self._last = time.perf_counter()
        self._gen = self._until = None
        self._deadline = 0.0
        app.installEventFilter(self)
        self.tick = QTimer(self)
        self.tick.setTimerType(Qt.TimerType.PreciseTimer)
        self.tick.setInterval(TICK_MS)
        self.tick.timeout.connect(self._on_tick)
        self.tick.start()

    # --- 세기 ---------------------------------------------------------------------------------

    def eventFilter(self, obj, ev) -> bool:  # noqa: N802
        t = ev.type()
        if t == QEvent.Type.MouseButtonPress and isinstance(obj, QWindow):
            self.clicks += 1
        elif t == QEvent.Type.KeyPress and isinstance(obj, QWindow) and not ev.isAutoRepeat():
            self.keys += 1
        elif t == QEvent.Type.Show and isinstance(obj, QDialog) and obj.isModal() and not ev.spontaneous():
            self.modals += 1
            self.titles.append(obj.windowTitle())
        return False

    def _on_tick(self) -> None:
        now = time.perf_counter()
        if not self.quiet:
            self.gaps.append(max(0.0, (now - self._last) * 1000 - TICK_MS))
        self._last = now
        if self._gen is None:
            return
        if self._until is not None:
            try:
                ok = self._until()
            except RuntimeError:  # 기다리던 위젯이 닫혔다
                ok = True
            if not ok and now < self._deadline:
                return
            if not ok:
                self._step(Stuck("기다리던 일이 일어나지 않음"))
                return
        self._step(None)

    def _step(self, error: Exception | None) -> None:
        gen = self._gen
        self._until = None
        try:
            got = gen.throw(error) if error is not None else next(gen)
        except StopIteration:
            self._gen = None
            return
        except Exception:  # noqa: BLE001 - 실패도 결과다
            self._gen = None
            self.failed = traceback.format_exc()
            return
        cond, limit = got if isinstance(got, tuple) else (None, got)
        end = time.perf_counter() + limit
        self._deadline = end
        self._until = cond if cond is not None else (lambda: time.perf_counter() >= end)

    # --- 과제 ---------------------------------------------------------------------------------

    def run(self, name: str, gen) -> dict:
        """과제 하나를 끝까지 돌린다. 앱의 이벤트 루프 안에서 부른다."""
        start = (self.clicks, self.keys, self.modals, len(self.titles))
        self.gaps, self.failed, self.notes = [], "", []
        t0 = time.perf_counter()
        self._gen = gen
        while self._gen is not None:
            self.app.processEvents()
            time.sleep(0.001)
        g = sorted(self.gaps) or [0.0]
        row = {"task": name, "ok": not self.failed, "clicks": self.clicks - start[0], "keys": self.keys - start[1], "modals": self.modals - start[2],
               "dialogs": self.titles[start[3]:], "seconds": round(time.perf_counter() - t0, 2), "lag_p95_ms": round(g[int(0.95 * (len(g) - 1))], 1), "lag_max_ms": round(g[-1], 1),
               "notes": list(self.notes)}
        if self.failed:
            row["error"] = self.failed.strip().splitlines()[-1][:200]
            (self.out / f"{name}.trace.txt").write_text(self.failed, encoding="utf-8")
        self.rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        return row

    # --- 손 ------------------------------------------------------------------------------------

    def xdo(self, *args) -> None:
        subprocess.Popen(["xdotool", *map(str, args)])  # 기다리지 않는다. 기다리면 앱이 멈춘 것으로 잰다

    def at(self, w: QWidget, pos: QPoint | None = None) -> QPoint | None:
        """위젯에서 누를 수 있는 점 (화면 좌표). 보이지 않거나 가려 있거나 화면 밖이면 None."""
        if w is None or not w.isVisible():
            return None
        if pos is None:
            r = w.visibleRegion().boundingRect()
            if r.width() < 6 or r.height() < 6:
                return None
            pos = r.center()
        g = w.mapToGlobal(pos)
        if not self.app.primaryScreen().geometry().contains(g):
            return None
        hit = self.app.widgetAt(g)
        return g if hit is not None and (hit is w or w.isAncestorOf(hit) or hit.isAncestorOf(w)) else None

    def _px(self, g: QPoint) -> tuple[int, int]:
        k = self.app.devicePixelRatio()
        return int(g.x() * k), int(g.y() * k)

    def click(self, w: QWidget, pos: QPoint | None = None, times: int = 1, button: int = 1, mods: str = "") -> bool:
        g = self.at(w, pos)
        if g is None:
            return False
        x, y = self._px(g)
        down, up = (["keydown", mods], ["keyup", mods]) if mods else ([], [])
        self.xdo("mousemove", x, y, *down, "click", *(["--repeat", times, "--delay", 60] if times > 1 else []), button, *up)
        return True

    def drag(self, w: QWidget, a: QPoint, b: QPoint, mods: str = "") -> bool:
        ga, gb = self.at(w, a), w.mapToGlobal(b)
        if ga is None:
            return False
        (x0, y0), (x1, y1) = self._px(ga), self._px(gb)
        steps = []
        for k in range(1, 7):
            steps += ["mousemove", int(x0 + (x1 - x0) * k / 6), int(y0 + (y1 - y0) * k / 6), "sleep", "0.03"]
        down, up = (["keydown", mods], ["keyup", mods]) if mods else ([], [])
        self.xdo("mousemove", x0, y0, "sleep", "0.03", *down, "mousedown", 1, *steps, "mouseup", 1, *up)
        return True

    def key(self, *combo: str) -> None:
        self.xdo("key", *combo)

    def type(self, text: str) -> None:
        self.xdo("type", "--delay", "8", text)

    def shot(self, name: str):
        """화면 사진. 찍는 동안의 멈춤은 재지 않는다."""
        self.quiet = True
        subprocess.run(["import", "-window", "root", str(self.out / f"{name}.png")], check=False)
        self._last = time.perf_counter()
        self.quiet = False

    def note(self, text: str) -> None:
        self.notes.append(text)

    # --- 자주 하는 일 ---------------------------------------------------------------------------

    def modal(self, title: str = ""):
        w = self.app.activeModalWidget()
        return w if w is not None and w.isVisible() and title in w.windowTitle() else None

    def button(self, root: QWidget, text: str):
        """글자로 찾은 단추 (보이는 것만)."""
        from PySide6.QtWidgets import QAbstractButton

        return next((b for b in root.findChildren(QAbstractButton) if b.isVisible() and text in b.text().replace("&", "")), None)

    def tool(self, bar, action) -> QToolButton | None:
        w = bar.widgetForAction(action)
        return w if w is not None else next((b for b in bar.findChildren(QToolButton) if b.defaultAction() is action), None)

    def press(self, w: QWidget | None, name: str, fallback: str = ""):
        """단추를 누른다. 누를 수 없으면 적어 두고 단축키로 한다."""
        if w is not None and w.isEnabled() and self.click(w):
            return True
        why = "없음" if w is None else "꺼져 있음" if not w.isEnabled() else "화면 밖이거나 가려 있음"
        self.note(f"누를 수 없음: {name} ({why})" + (f" → {fallback}" if fallback else ""))
        if not fallback:
            raise Stuck(f"{name}: {why}")
        self.key(fallback)
        return False

    def menu(self, w, *path: str):
        """메뉴 막대에서 글자를 따라 내려가 누른다."""
        bar = w.menuBar()
        top = next(a for a in bar.actions() if path[0] in a.text().replace("&", ""))
        g = bar.mapToGlobal(bar.actionGeometry(top).center())
        self.xdo("mousemove", *self._px(g), "click", 1)
        m = top.menu()
        yield (lambda: m.isVisible()), 3
        for text in path[1:]:
            a = next((a for a in m.actions() if text in a.text().replace("&", "")), None)
            if a is None or not a.isEnabled():
                self.key("Escape", "Escape")
                raise Stuck(f"메뉴 '{text}': " + ("없음" if a is None else "꺼져 있음"))
            g = m.mapToGlobal(m.actionGeometry(a).center())
            sub = a.menu()
            self.xdo("mousemove", *self._px(g), "click", 1)
            if sub is not None:
                yield (lambda s=sub: s.isVisible()), 3
                m = sub
        yield 0.1


def launch(paths: list[str] | None = None):
    """amp.app.main의 순서대로 앱을 만든다. (앱, 창)"""
    from amp import APP_DISPLAY_NAME, APP_NAME, ORGANIZATION, __version__
    from amp.app import main as M

    QApplication.setOrganizationName(ORGANIZATION)
    QApplication.setApplicationName(APP_NAME)
    QApplication.setApplicationDisplayName(APP_DISPLAY_NAME)
    QApplication.setApplicationVersion(__version__)
    app = QApplication(sys.argv[:1])
    from amp.app.main_window import MainWindow
    from amp.app.theme import apply_theme

    M.install_excepthook(M.setup_logging())
    apply_theme(app)
    w = MainWindow()
    w.show()
    QTimer.singleShot(0, w.check_recovery)
    return app, w


def finish(d: Drive, where: str) -> None:
    import amp

    screen = d.app.primaryScreen()
    size = screen.geometry()
    body = {"version": amp.__version__, "how": "Linux, Xvfb의 xcb 창, xdotool로 누름 (실제 Windows가 아님)", "screen": [round(size.width() * screen.devicePixelRatio()), round(size.height() * screen.devicePixelRatio())],
            "scale": screen.devicePixelRatio(), "tasks": d.rows}
    tmp = d.out / (where + ".part")
    tmp.write_text(json.dumps(body, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, d.out / where)
