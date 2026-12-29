"""화면 크기와 배율마다 창이 들어가는지, 가려진 단추와 잘린 글이 있는지 센다 (T143). 화면은 offscreen이다. 실제 Windows 화면이 아니다.

    PYTHONPATH=<소스 폴더> python ui_fit.py <시험 프로젝트 폴더> <결과.json> [--shots 폴더] [--only 1366x768@125]

- 1366×768, 1920×1080, 2560×1440 × 100·125·150·200%. Qt는 물리 화면을 배율로 나눈 논리 크기를 받는다 (150%인 1366×768은 911×512)
- 논리 크기가 1093×614보다 작으면 '최소 크기 미만'으로 적고, 들어가지 않아도 스크롤이나 넘침 메뉴로 닿는지만 본다 (rules.md)
- 작업 표시줄 몫으로 아래 48을 뺀다
- 가려짐: 보이는 단추·상자인데 창 안에서 한 점도 드러나지 않고, 스크롤로도 닿을 수 없는 것
- 잘림: 한 줄 글의 폭이 그 자리보다 넓은 것 (줄임표로 줄이고 도움말에 전체를 둔 것은 뺀다)"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TITLE = 31  # Windows 100%의 제목 줄
SIZES, SCALES, BAR, FLOOR = ((1366, 768), (1920, 1080), (2560, 1440)), (100, 125, 150, 200), 48, (1093, 614)


def one(project: str, w: int, h: int, scale: int, shots: str) -> dict:
    from PySide6.QtCore import QPoint, QRect, QSettings, QSize, Qt
    from PySide6.QtWidgets import (QAbstractButton, QAbstractScrollArea, QApplication, QCheckBox, QComboBox, QGroupBox, QLabel, QLineEdit, QMessageBox, QPushButton,
                                   QRadioButton, QScrollArea, QTabBar, QToolBar, QToolButton)

    home = Path(os.environ["HOME"])
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(home / "ini"))
    from amp.app import theme
    from amp.app.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    getattr(theme, "apply", getattr(theme, "apply_theme", lambda _a: None))(app)
    for k in ("question", "warning", "information"):
        setattr(QMessageBox, k, staticmethod(lambda *a, **q: QMessageBox.StandardButton.No))

    def settle(n=30):
        import time

        for _ in range(n):
            app.processEvents()
            time.sleep(0.01)

    from PySide6.QtGui import QScreen

    whole = QScreen.availableGeometry
    QScreen.availableGeometry = lambda s: whole(s).adjusted(0, 0, 0, -BAR)  # offscreen에는 작업 표시줄이 없다. Windows처럼 뺀 자리를 앱에 알려 준다

    win = MainWindow(recovery_dir=str(home / "rec"), autosave_interval_ms=3_600_000, projects_root=str(home / "projects"))
    win.show()
    settle()
    area = app.primaryScreen().availableGeometry()
    fits0 = win.width() <= area.width() and win.height() <= area.height()

    def path(x):
        out = []
        while x is not None and x is not win:
            out.append(x.objectName() or type(x).__name__)
            x = x.parentWidget()
        return "/".join(reversed(out[:4]))

    def scrollable(x):
        p = x.parentWidget()
        while p is not None and p is not win:
            if isinstance(p, QScrollArea) and p.widget() is not None and p.widget().isAncestorOf(x):
                left, port = p.viewport().mapTo(win, QPoint(0, 0)), p.viewport().size()
                if left.x() + port.width() > area.width() + 1 or left.y() + min(port.height(), 60) > area.height():
                    return False  # 스크롤 상자 자체가 화면 밖에 걸쳐 있다
                sb = p.horizontalScrollBar()
                right = x.mapTo(p.widget(), QPoint(x.width(), 0)).x()
                return right <= p.viewport().width() + 1 or (sb.maximum() > 0 and p.horizontalScrollBarPolicy() != Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            p = p.parentWidget()
        return False

    def look():
        hidden, clipped = [], []
        frame = QRect(QPoint(0, 0), QSize(min(win.width(), area.width()), min(win.height(), area.height())))
        for x in win.findChildren(QAbstractButton) + win.findChildren(QComboBox) + win.findChildren(QLineEdit):
            if not x.isVisible() or x.parentWidget() is None or isinstance(x.parentWidget(), (QTabBar, QComboBox, QAbstractScrollArea)) or x.objectName() in ("qt_toolbar_ext_button", "qt_menubar_ext_button"):
                continue
            r = QRect(x.mapTo(win, QPoint(0, 0)), x.size()).intersected(frame)
            shown = not x.visibleRegion().isEmpty() and r.width() > 4 and r.height() > 4
            if not shown and not scrollable(x):
                hidden.append(f"{path(x)}: {getattr(x, 'text', lambda: '')()[:24] or x.toolTip()[:24]}")
        for bar in win.findChildren(QToolBar):
            if not bar.isVisible():
                continue
            for a in bar.actions():
                b = bar.widgetForAction(a)
                if b is not None and a.isVisible() and not a.isSeparator() and not b.isVisible() and (a.text() or b.toolTip()):
                    hidden.append(f"넘침 {bar.objectName() or bar.windowTitle()}: {(a.text() or b.toolTip() or type(b).__name__)[:24]}")
        for x in win.findChildren(QLabel) + win.findChildren(QPushButton) + win.findChildren(QCheckBox) + win.findChildren(QRadioButton) + win.findChildren(QToolButton) + win.findChildren(QGroupBox):
            if not x.isVisible() or x.visibleRegion().isEmpty() or getattr(x, "elides", False) or (isinstance(x, QLabel) and (x.wordWrap() or x.pixmap().width() or x.textFormat() == Qt.TextFormat.RichText)):
                continue
            text = x.title() if isinstance(x, QGroupBox) else x.text()
            if not text or (isinstance(x, QToolButton) and x.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonIconOnly):
                continue
            need = max(x.fontMetrics().horizontalAdvance(t.replace("&", "")) for t in text.split("\n"))
            if need > x.width() + 1:
                clipped.append(f"{path(x)}: {text[:30]} ({need}>{x.width()})")
        return hidden, clipped

    win.open_project(project)
    for _ in range(600):
        settle(1)
        if win.session.audio is not None and not win.session.busy:
            break
    settle(40)
    out = {"screen": f"{w}x{h}", "scale": scale, "logical": [area.width(), area.height() + BAR], "below_floor": round(w * 100 / scale) < FLOOR[0] or round(h * 100 / scale) < FLOOR[1],
           "window_first": [win.width(), win.height()], "minimum": [win.minimumSizeHint().width(), win.minimumSizeHint().height()], "fits": fits0, "tabs": {}}
    tabs = getattr(win, "right_tabs", None)
    names = [tabs.tabText(i) for i in range(tabs.count())]
    for i, name in enumerate(names):
        tabs.setCurrentIndex(i)
        settle(8)
        hid, cl = look()
        out["tabs"][name] = {"hidden": sorted(set(hid)), "clipped": sorted(set(cl))}
        if shots:
            Path(shots).mkdir(parents=True, exist_ok=True)
            win.grab().save(str(Path(shots) / f"fit_{w}x{h}_{scale}_{i}.png"))
    if (box := getattr(win, "range_fit", None)) is not None:  # v0.8.7: 구간 맞추기 줄을 연 채로도 본다
        wide = win.width()
        if box.open():
            settle(12)
            hid, cl = look()
            out["tabs"]["구간 맞추기"] = {"hidden": sorted(set(hid)), "clipped": sorted(set(cl))}
            out["range_bar"] = {"window_before_after": [wide, win.width()], "roll_height": win.view.height()}
            if shots:
                win.grab().save(str(Path(shots) / f"fit_{w}x{h}_{scale}_bar.png"))
            box.close()
    out["fits"] = fits0 and win.width() <= area.width() and win.height() + TITLE <= area.height()  # 켰을 때와 모두 본 뒤, 제목 줄까지
    out["window_last"] = [win.width(), win.height()]
    out["roll"] = [win.view.width(), win.view.height()]
    out["hidden"] = sorted({x for t in out["tabs"].values() for x in t["hidden"]})
    out["clipped"] = sorted({x for t in out["tabs"].values() for x in t["clipped"]})
    del out["tabs"]
    win.doc.mark_saved(win.doc.file_path or "")
    win.close()
    return out


def spawn(a, w, h, scale) -> dict:
    with tempfile.TemporaryDirectory(prefix="uifit_") as d:
        home = Path(d)
        (home / "screen.json").write_text(json.dumps({"synchronousWindowSystemEvents": False, "windowFrameMargins": False, "screens": [
            {"name": "s", "x": 0, "y": 0, "width": round(w * 100 / scale), "height": round(h * 100 / scale), "logicalDpi": 96, "logicalBaseDpi": 96, "dpr": scale / 100}]}))
        env = os.environ | {"HOME": d, "XDG_DATA_HOME": f"{d}/data", "XDG_CONFIG_HOME": f"{d}/cfg", "QT_QPA_PLATFORM": f"offscreen:configfile={home / 'screen.json'}", "OMP_NUM_THREADS": "1",
                            "PYTHONIOENCODING": "utf-8", "HF_HUB_OFFLINE": "1"}
        import shutil

        shutil.copytree(a.project, home / "p")
        r = subprocess.run([sys.executable, __file__, str(home / "p"), a.out, "--child", f"{w}x{h}@{scale}", *(["--shots", a.shots] if a.shots else [])], env=env, capture_output=True, text=True,
                           encoding="utf-8", timeout=240)
        for line in reversed(r.stdout.splitlines()):
            if line.startswith("{"):
                return json.loads(line)
        return {"screen": f"{w}x{h}", "scale": scale, "failed": r.stderr[-800:]}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("project")
    p.add_argument("out")
    p.add_argument("--shots", default="")
    p.add_argument("--only")
    p.add_argument("--child")
    p.add_argument("--jobs", type=int, default=2)
    a = p.parse_args()
    if a.child:
        wh, _, s = a.child.partition("@")
        w, h = map(int, wh.split("x"))
        print(json.dumps(one(a.project, w, h, int(s), a.shots), ensure_ascii=False))
        return 0
    todo = [(w, h, s) for w, h in SIZES for s in SCALES if not a.only or a.only == f"{w}x{h}@{s}"]
    with ThreadPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(lambda t: spawn(a, *t), todo))
    Path(a.out).write_text(json.dumps({"display": "offscreen (실제 Windows 아님)", "rows": rows}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for r in rows:
        print(r["screen"], r["scale"], "실패 " + r["failed"][-300:] if "failed" in r else f"논리 {r['logical']} 창 {r['window_first']} 최소 {r['minimum']} 들어감 {r['fits']} 가려짐 {len(r['hidden'])} 잘림 {len(r['clipped'])}" + (" (최소 크기 미만)" if r["below_floor"] else ""))
    return any("failed" in r for r in rows)


if __name__ == "__main__":
    sys.exit(main())
