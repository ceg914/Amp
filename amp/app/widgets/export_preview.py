"""내보내기 미리보기와 변경 내역 (v0.7.4.2). 메인 보컬 창과 화음 성부 창이 함께 쓴다.

'처리 후'는 저장할 파일을 다시 읽은 음표다. '원본'은 정리하기 전 음표다. 시각은 파일 안의 시각이고, 곡으로 옮길 때만 offset을 더한다.
"""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QButtonGroup, QComboBox, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QScrollArea, QStackedWidget, QTabWidget, QVBoxLayout, QWidget

from amp.app import theme
from amp.app.theme import tokens as T
from amp.app.widgets.harmony_panel import button, fill, fmt_time, hint, row_data, table
from amp.app.widgets.protect_lane import COLORS as SPAN_COLORS
from amp.core import protect as PT
from amp.export import guard as GD
from amp.export.changes import CHANGED, CONFLICT, EXPRESSION, KEPT
from amp.export.lyric_check import Issue

ORIGINAL, PROCESSED, OVERLAY, DIFFERENCE = "original", "processed", "overlay", "difference"
MODES = {ORIGINAL: ("원본", "정리하기 전 음표"), PROCESSED: ("처리 후", "저장할 파일을 다시 읽은 음표"),
         OVERLAY: ("겹쳐 보기", "원본(빈 테두리) 위에 처리 후 음표"), DIFFERENCE: ("차이", "바뀐 음표만 색으로")}
LYRIC = "lyric"
GROUPS = {"": "모두", CHANGED: "바뀐 것", KEPT: "지킨 것", CONFLICT: "확인할 것", LYRIC: "가사", EXPRESSION: "비브라토"}
KIND_COLORS = {"split": T.ACCENT, "merged": "#7FA6E0", "absorbed": "#7FA6E0", "deleted": T.ERROR, "dropped": T.ERROR, "length": T.ACCENT_2,
               "gap_filled": T.ACCENT_2, "trimmed": T.ACCENT_2, "moved": "#E3A86B", "shifted": "#E3A86B", "quantized": "#D2A066", "fitted": "#D2A066",
               "lyric": "#DC8FA6", "pitch": T.WARNING, "added": T.SUCCESS, "vibrato": T.TEXT}
LEGEND = (("split", "나눔"), ("merged", "합침"), ("deleted", "빠짐"), ("length", "길이"), ("moved", "이동"), ("quantized", "격자"), ("lyric", "가사"))
MAX_ROWS = 3000


def change_color(kind: str) -> str:
    return T.WARNING if kind.startswith("conflict") else KIND_COLORS.get(kind, T.TEXT_2)


class ComparePreview(QWidget):
    """원본과 처리 후 음표. 휠로 확대, 끌어서 이동, 두 번 클릭하면 전체. 눌러서 곡의 그 자리로 간다."""

    timeClicked = Signal(float)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(170)
        self.setAccessibleName("내보내기 미리보기")
        self.setToolTip("휠: 확대 · 끌기: 이동 · 두 번 클릭: 전체 보기 · 클릭: 피아노 롤의 그 자리로")
        self.mode = PROCESSED
        self.tracks: list = []
        self.originals: list = []
        self.diffs: list = []
        self.colors: list[str] = []
        self.length = 1.0
        self.view = (0.0, 1.0)
        self.mark: tuple[float, float] | None = None
        self._press: tuple[float, tuple[float, float]] | None = None
        self._dragged = False

    def set_tracks(self, tracks, colors, length: float, originals=(), diffs=()) -> None:
        old = self.length
        self.tracks, self.colors, self.originals, self.diffs = list(tracks), list(colors), list(originals), list(diffs)
        self.length = max([length, 0.1, *(n[1] for t in [*self.tracks, *self.originals] for n in t.notes)])
        if abs(self.length - old) > 0.5 or self.view[1] > self.length:
            self.view = (0.0, self.length)
        self.mark = None
        self.update()

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        self.update()

    def focus_on(self, a: float, b: float) -> None:
        """[a, b]를 가운데 두고 표시한다."""
        w = min(self.length, max(4.0, (b - a) * 3)) if self.view[1] - self.view[0] > 20 else self.view[1] - self.view[0]
        s = min(max(0.0, (a + b) / 2 - w / 2), max(0.0, self.length - w))
        self.view, self.mark = (s, s + w), (a, max(b, a + 0.01))
        self.update()

    # --- 마우스 -----------------------------------------------------------------------

    def _x(self, t: float) -> float:
        a, b = self.view
        return 6 + (self.width() - 12) * (t - a) / (b - a)

    def _t(self, x: float) -> float:
        a, b = self.view
        return a + (b - a) * (x - 6) / max(1, self.width() - 12)

    def wheelEvent(self, e) -> None:  # noqa: N802
        a, b = self.view
        t = self._t(e.position().x())
        k = 0.8 ** (e.angleDelta().y() / 120.0)
        w = min(self.length, max(0.5, (b - a) * k))
        s = min(max(0.0, t - (t - a) * w / (b - a)), self.length - w)
        self.view = (s, s + w)
        self.update()
        e.accept()

    def mousePressEvent(self, e) -> None:  # noqa: N802
        if e.button() == Qt.MouseButton.LeftButton:
            self._press, self._dragged = (e.position().x(), self.view), False

    def mouseMoveEvent(self, e) -> None:  # noqa: N802
        if self._press is None:
            return
        dx = e.position().x() - self._press[0]
        if abs(dx) > 4:
            self._dragged = True
        if self._dragged:
            a, b = self._press[1]
            d = min(max(-dx * (b - a) / max(1, self.width() - 12), -a), self.length - b)
            self.view = (a + d, b + d)
            self.update()

    def mouseReleaseEvent(self, e) -> None:  # noqa: N802
        if self._press is not None and not self._dragged:
            self.timeClicked.emit(min(self.length, max(0.0, self._t(e.position().x()))))
        self._press = None

    def mouseDoubleClickEvent(self, _e) -> None:  # noqa: N802
        self.view, self._press = (0.0, self.length), None
        self.update()

    # --- 그리기 -----------------------------------------------------------------------

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(T.BG_PRIMARY))
        p.setFont(theme.mono_font(8))
        notes = [n for t in [*self.tracks, *self.originals] for n in t.notes]
        h = self.height() - 22
        p.setPen(QColor(T.TEXT_2))
        if not notes:
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "이 파일에는 그릴 음표가 없습니다")
            return
        lo, hi = min(n[2] for n in notes) - 1, max(n[2] for n in notes) + 2
        a, b = self.view
        self._spans(p, h)
        step = next((s for s in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300) if (self.width() - 12) * s / (b - a) >= 60), 600)
        t = step * int(a / step)
        while t <= b:
            if t >= a:
                x = int(self._x(t))
                p.setPen(QColor(T.BORDER))
                p.drawLine(x, 0, x, h)
                p.setPen(QColor(T.TEXT_2))
                p.drawText(x + 2, h + 16, f"{t:g}s")
            t += step
        p.setClipRect(QRectF(0, 0, self.width(), h))
        row = h / (hi - lo)

        def rect(n) -> QRectF:
            x0, x1 = self._x(n[0]), self._x(n[1])
            return QRectF(x0, h * (hi - n[2] - 1) / (hi - lo), max(1.5, x1 - x0), max(2.0, row - 1))

        def draw(n, fill_c: QColor | None, line: QColor, label: bool) -> None:
            if n[1] < a or n[0] > b:
                return
            r = rect(n)
            if fill_c is not None:
                p.fillRect(r, fill_c)
            p.setPen(line)
            p.drawRect(r)
            if label and n[3] and r.width() > 12:
                p.setPen(QColor(T.TEXT))
                p.setFont(theme.ui_font(8))
                p.drawText(r.adjusted(2, -2, 0, 2), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, n[3])

        mode = self.mode if self.originals else PROCESSED
        for i in range(max(len(self.tracks), len(self.originals))):
            c = QColor(self.colors[i % len(self.colors)] if self.colors else T.ACCENT)
            soft = QColor(c)
            soft.setAlpha(150)
            src = self.originals[i].notes if i < len(self.originals) else ()
            out = self.tracks[i].notes if i < len(self.tracks) else ()
            if mode == ORIGINAL:
                for n in src:
                    draw(n, soft, c, True)
            elif mode == PROCESSED:
                for n in out:
                    draw(n, soft, c, True)
            elif mode == OVERLAY:
                soft.setAlpha(110)
                for n in out:
                    draw(n, soft, c, False)
                for n in src:
                    draw(n, None, QColor(T.TEXT), True)
            else:
                dim, dimline = QColor(T.BG_RAISED), QColor(T.BORDER)
                for n in out:
                    draw(n, dim, dimline, False)
        if mode == DIFFERENCE:
            self._differences(p, rect, a, b)
        if mode != ORIGINAL:
            self._waves(p, rect, a, b)
        if self.mark is not None:
            x0, x1 = self._x(self.mark[0]), self._x(self.mark[1])
            p.setPen(QPen(QColor(T.TEXT), 1, Qt.PenStyle.DashLine))
            p.drawRect(QRectF(x0 - 2, 1, max(5.0, x1 - x0 + 4), h - 2))

    def _spans(self, p: QPainter, h: float) -> None:
        for d in self.diffs:
            for s in d.spans:
                if s.end >= self.view[0] and s.start <= self.view[1]:
                    c = QColor(SPAN_COLORS.get(s.kind, T.ACCENT_2))
                    c.setAlpha(60 if s.status == PT.CONFIRMED else 30)
                    p.fillRect(QRectF(self._x(s.start), 0, max(2.0, self._x(s.end) - self._x(s.start)), h), c)

    def _differences(self, p: QPainter, rect, a: float, b: float) -> None:
        for d in self.diffs:
            for c in d.items:
                if c.group in (KEPT, EXPRESSION) or c.end < a or c.start > b:
                    continue
                col = QColor(change_color(c.kind))
                pitch = d.pitches.get(c.note_ids[0]) if c.note_ids else None
                p.setPen(QPen(col, 2 if c.group == CONFLICT else 1))
                if pitch is None:  # 음표에 붙지 않는 것 (보호 구간 침범 등): 위쪽 표시
                    x0, x1 = self._x(c.start), self._x(c.end)
                    p.fillRect(QRectF(x0, 0, max(3.0, x1 - x0), 4), col)
                    continue
                r = rect((c.start, max(c.end, c.start + 0.004), pitch, ""))
                if c.kind in ("deleted", "dropped"):
                    p.drawRect(r)
                    p.drawLine(r.topLeft(), r.bottomRight())
                    p.drawLine(r.bottomLeft(), r.topRight())
                elif c.kind == "lyric":
                    p.setBrush(col)
                    p.drawEllipse(QPointF(r.left() + 4, r.top() - 3), 2.5, 2.5)
                    p.setBrush(Qt.BrushStyle.NoBrush)
                else:
                    col.setAlpha(170)
                    p.fillRect(r, col)


    def _waves(self, p: QPainter, rect, a: float, b: float) -> None:
        """비브라토를 적은 자리에 물결. 모양은 표시일 뿐 실제 속도·폭이 아니다."""
        p.setPen(QPen(QColor(change_color("vibrato")), 1.2))
        for d in self.diffs:
            for c in d.items:
                pitch = d.pitches.get(c.note_ids[0]) if c.kind == "vibrato" and c.note_ids else None
                if pitch is None or c.end < a or c.start > b:
                    continue
                r = rect((c.start, c.end, pitch, ""))
                n = max(2, int(r.width() / 2))
                p.drawPolyline([QPointF(r.left() + r.width() * i / n, r.center().y() + min(3.0, r.height() / 3) * (1 if i % 4 == 1 else -1 if i % 4 == 3 else 0))
                                for i in range(n + 1)])


class ExportReview(QWidget):
    """미리보기 + 요약과 경고 + 변경 내역. 항목을 고르면 미리보기가 그 자리를 보여 주고, 피아노 롤로 옮겨 갈 수 있다."""

    jump = Signal(float, float, list, str)  # 파일 시각 시작·끝, 음표 id, 성부 이름

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self.modes = {}
        self._group = QButtonGroup(self)
        for k, (label, tip) in MODES.items():
            b = self.modes[k] = QPushButton(label)
            b.setCheckable(True)
            b.setAutoDefault(False)
            b.setToolTip(tip)
            self._group.addButton(b)
            b.clicked.connect(lambda _on=False, k=k: self.preview.set_mode(k))
            row.addWidget(b)
        self.modes[PROCESSED].setChecked(True)
        self.legend = QLabel("  ".join(f'<span style="color:{KIND_COLORS[k]}">■</span> {v}' for k, v in LEGEND)
                             + f'  <span style="color:{T.WARNING}">■</span> 확인할 것')
        self.legend.setProperty("role", "secondary")
        row.addStretch(1)
        row.addWidget(self.legend)
        lay.addLayout(row)
        self.preview = ComparePreview()
        self.preview.timeClicked.connect(lambda t: self.jump.emit(t, t, [], ""))
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setFont(theme.mono_font())
        self.stack = QStackedWidget()
        self.stack.addWidget(self.preview)
        self.stack.addWidget(self.text)
        lay.addWidget(self.stack, 3)
        self.tabs = QTabWidget()
        self.report = hint("")
        self.report.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.report.setAlignment(Qt.AlignmentFlag.AlignTop)
        sc = QScrollArea()
        sc.setWidget(self.report)
        sc.setWidgetResizable(True)
        self.tabs.addTab(sc, "요약과 경고")
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(4, 4, 4, 4)
        bar = QHBoxLayout()
        self.filter = QComboBox()
        for k, label in GROUPS.items():
            self.filter.addItem(label, k)
        self.filter.currentIndexChanged.connect(self._fill)
        self.go = button("피아노 롤에서 보기", "고른 항목의 자리로 피아노 롤을 옮기고 음표를 고릅니다")
        self.go.setAutoDefault(False)
        self.go.clicked.connect(self._go)
        bar.addWidget(self.filter)
        bar.addStretch(1)
        bar.addWidget(self.go)
        v.addLayout(bar)
        self.table = table(("시각", "종류", "내용", "성부"), stretch=2)
        self.table.itemSelectionChanged.connect(self._picked)
        self.table.itemDoubleClicked.connect(lambda _it: self._go())
        v.addWidget(self.table)
        self.tabs.addTab(page, "변경 내역")
        self.changes_head = QLabel("9 · 변경 사항과 경고")
        lay.addWidget(self.changes_head)
        lay.addWidget(self.tabs, 2)
        self._rows: list[tuple] = []  # (묶음, 시작, 끝, 종류, 내용, 성부, 음표 id)
        self.offset = 0.0

    def clear(self) -> None:
        self.preview.set_tracks([], [], 1.0)
        self.report.setText("")
        self._rows = []
        self._fill()

    def show_file(self, f, colors, length: float, issues: Sequence[Issue] = (), offset: float = 0.0, quantized: bool = False) -> None:
        self.offset = offset
        self.preview.set_tracks(f.tracks, colors, length, f.originals, f.diffs)
        for k in (ORIGINAL, OVERLAY, DIFFERENCE):
            self.modes[k].setEnabled(bool(f.originals))
        if f.fmt in ("csv", "lrc") and not f.tracks:
            text = f.data[:60_000].decode("utf-8-sig", errors="replace")
            self.text.setPlainText(text + ("\n…" if len(f.data) > 60_000 else ""))
            self.stack.setCurrentWidget(self.text)
        else:
            self.stack.setCurrentWidget(self.preview)
        rows = [(LYRIC, i.start, i.end, i.label, f"'{i.text}'", i.voice, list(i.note_ids)) for i in issues]
        rows += [(CONFLICT, b.start, b.end, b.label, b.text + (f" · {b.cut_text()}" if b.cut is not None else ""), b.voice, list(b.note_ids)) for b in f.blocks]
        lines = [f"저장 전에 확인: {x}" for x in GD.summary(f.blocks)]
        for i, d in enumerate(f.diffs):
            voice = f.tracks[i].name if len(f.diffs) > 1 else ""
            lines += ([f"[{voice}]"] if voice else []) + d.summary(quantized)
            rows += [(c.group, c.start, c.end, c.label, c.text, voice, list(c.note_ids)) for c in d.items]
        rows.sort(key=lambda r: (r[0] != LYRIC, r[1] is None, r[1] or 0.0))
        self._rows = rows
        self.report.setText("\n".join(([*lines, ""] if lines else []) + [f.report.summary()]))
        n = sum(1 for r in rows if r[0] in (CONFLICT, LYRIC))
        self.tabs.setTabText(1, f"변경 내역 ({len(rows)})" + (f" · 확인할 것 {n}" if n else ""))
        self._fill()

    def _fill(self, *_a) -> None:
        want = self.filter.currentData()
        shown = [i for i, r in enumerate(self._rows) if not want or r[0] == want][:MAX_ROWS]
        fill(self.table, [(fmt_time(r[1] + self.offset) if r[1] is not None else "—", r[3], r[4], r[5]) for r in (self._rows[i] for i in shown)], shown)
        self.go.setEnabled(False)

    def _current(self) -> tuple | None:
        i = row_data(self.table)
        return self._rows[i] if i is not None and i < len(self._rows) else None

    def _picked(self) -> None:
        r = self._current()
        self.go.setEnabled(r is not None and r[1] is not None)
        if r is not None and r[1] is not None:
            self.preview.focus_on(r[1], r[2])

    def _go(self) -> None:
        r = self._current()
        if r is not None and r[1] is not None:
            self.jump.emit(r[1], r[2], r[6], r[5])
