"""성부 연결 경고를 확인하는 상자 (v0.7.4.5): 지금 연결과 교환했을 때를 나란히 보여 주고, 유지·교환·보류를 받는다.

두 성부는 색과 선 모양(실선·파선), 선 끝의 이름으로 구별한다. 색만 보고 가려야 하는 곳은 없다.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QGridLayout, QGroupBox, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from amp.app import theme
from amp.app.widgets.harmony_panel import button

HEIGHT = 118  # 비교 그림
PREV_LINK, NEXT_LINK, LOOP_LINK = "Ctrl+Shift+PgUp", "Ctrl+Shift+PgDown", "Ctrl+Shift+L"


def runs(y: np.ndarray, jump: float = 6.0) -> list[tuple[int, int]]:
    """이어 그릴 조각. 무성에서 끊고, 한 프레임에 jump반음보다 크게 뛰면 끊는다."""
    ok = np.isfinite(y)
    out, a = [], None
    for i in range(len(y) + 1):
        cut = i == len(y) or not ok[i] or (a is not None and i > a and abs(y[i] - y[i - 1]) > jump)
        if cut and a is not None:
            out.append((a, i))
            a = None
        if i < len(y) and ok[i] and a is None:
            a = i
    return out


class LinkCompare(QWidget):
    """왼쪽 '지금 연결', 오른쪽 '교환하면'. 세로선이 경고한 자리다."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.data = None
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(HEIGHT)

    def sizeHint(self) -> QSize:
        return QSize(360, HEIGHT)

    def set_data(self, times, now, new, marks: tuple[float, ...], names: tuple[str, str], colors: tuple[str, str], titles=("지금 연결", "교환하면")) -> None:
        """now·new: (2, T) MIDI 높이. marks: 세로선을 그릴 시각."""
        self.data = (np.asarray(times, dtype=float), np.asarray(now, dtype=float), np.asarray(new, dtype=float), marks, names, colors, titles)
        self.setAccessibleName(f"{names[0]} 실선, {names[1]} 파선. {titles[0]}과 {titles[1]} 비교")
        self.setToolTip(f"실선 {names[0]} · 파선 {names[1]}")
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.fillRect(self.rect(), theme.BG)
        if self.data is None:
            return
        times, now, new, marks, names, colors, titles = self.data
        seen = np.concatenate([now.ravel(), new.ravel()])
        seen = seen[np.isfinite(seen)]
        lo, hi = (float(seen.min()), float(seen.max())) if len(seen) else (59.0, 61.0)
        if hi - lo < 4:
            lo, hi = (lo + hi) / 2 - 2, (lo + hi) / 2 + 2
        half = (self.width() - 8) / 2
        for k, (title, ys) in enumerate(((titles[0], now), (titles[1], new))):
            self._half(p, QRectF(k * (half + 8), 0, half, self.height()), title, times, ys, marks, names, colors, lo, hi)

    @staticmethod
    def _half(p: QPainter, box: QRectF, title: str, times, ys, marks, names, colors, lo: float, hi: float) -> None:
        p.setPen(QPen(theme.BORDER, 1.0))
        p.setBrush(theme.SURFACE)
        p.drawRoundedRect(box.adjusted(0.5, 0.5, -0.5, -0.5), 4, 4)
        p.setFont(theme.mono_font(9))
        p.setPen(theme.TEXT)
        p.drawText(box.adjusted(8, 3, -8, 0), Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft, title)
        if len(times) < 2:
            return
        area = box.adjusted(8, 22, -24, -10)
        x = area.left() + (times - times[0]) / max(times[-1] - times[0], 1e-6) * area.width()
        pen = QPen(theme.LYRIC_WARN, 1.0, Qt.PenStyle.DashDotLine)
        p.setPen(pen)
        for t in marks:
            if times[0] <= t <= times[-1]:
                at = area.left() + (t - times[0]) / max(times[-1] - times[0], 1e-6) * area.width()
                p.drawLine(QPointF(at, area.top() - 4), QPointF(at, area.bottom() + 4))
        ends = []
        for i, (y, color, style) in enumerate(zip(ys, colors, (Qt.PenStyle.SolidLine, Qt.PenStyle.DashLine), strict=True)):
            v = area.bottom() - (y - lo) / (hi - lo) * area.height()
            pen = QPen(QColor(color), 2.0, style)
            p.setPen(pen)
            last = None
            for a, b in runs(y):
                p.drawPolyline(QPolygonF([QPointF(x[j], v[j]) for j in range(a, b)]) if b - a > 1 else QPolygonF([QPointF(x[a], v[a]), QPointF(x[a] + 1, v[a])]))
                last = QPointF(x[b - 1], v[b - 1])
            if last is not None:
                ends.append([last.y(), str(names[i]).rsplit(" ", 1)[-1][:3], color])
        ends.sort()
        if len(ends) == 2 and ends[1][0] - ends[0][0] < 12:  # 이름이 겹치지 않게 벌린다
            mid = (ends[0][0] + ends[1][0]) / 2
            ends[0][0], ends[1][0] = mid - 6, mid + 6
        for y, tag, color in ends:
            p.setPen(QColor(color))
            p.drawText(QRectF(area.right() + 3, y - 8, 22, 16), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, tag)


class LinkBox(QGroupBox):
    """검토 목록 아래에 붙는다. 연결 경고를 골랐을 때만 보인다."""

    actionRequested = Signal(str)  # keep / swap / hold / prev / next / loop

    def __init__(self, parent=None) -> None:
        super().__init__("성부 연결 확인", parent)
        lay = QVBoxLayout(self)
        self.head = QLabel("")
        self.head.setWordWrap(True)
        lay.addWidget(self.head)
        self.compare = LinkCompare()
        lay.addWidget(self.compare)
        self.note = QLabel("")
        self.note.setWordWrap(True)
        self.note.setProperty("role", "secondary")
        lay.addWidget(self.note)
        self.caution = QLabel("경고는 절반 넘게 틀립니다 (합성 자료로 잰 값). 들어 보고 정하세요.")  # 근거: docs/eval_v0745/final_auto.md
        self.caution.setWordWrap(True)
        self.caution.setProperty("role", "secondary")
        lay.addWidget(self.caution)
        self.buttons = {}
        row, nav = QHBoxLayout(), QGridLayout()
        for key, text, tip in (("keep", "유지", "지금 연결이 맞다고 정합니다. 음표는 바뀌지 않습니다"),
                               ("swap", "교환…", "이 자리부터 두 성부를 바꿉니다. 옮길 음표와 남는 음표를 먼저 보여 줍니다"),
                               ("hold", "보류", "나중에 다시 볼 것으로 남깁니다")):
            b = self.buttons[key] = button(text, tip, primary=key == "swap")
            row.addWidget(b)
        lay.addLayout(row)
        for i, (key, text, tip) in enumerate((("prev", "◀ 이전 경고", f"앞쪽의 남은 연결 경고로 ({PREV_LINK})"), ("next", "다음 경고 ▶", f"뒤쪽의 남은 연결 경고로 ({NEXT_LINK})"),
                                              ("loop", "이 자리 반복", f"경고한 자리의 앞뒤를 반복해서 들려줍니다 ({LOOP_LINK})"))):
            b = self.buttons[key] = button(text, tip)
            nav.addWidget(b, 0, i)
        lay.addLayout(nav)
        for key, b in self.buttons.items():
            b.clicked.connect(lambda _c=False, k=key: self.actionRequested.emit(k))
        self.hide()


# 상태 → (표식, 이름). 결정한 경고는 결정의 표식을 쓴다
SIGNS = {"suspect": ("⇄", "뒤바뀜 의심"), "unsure": ("?⇄", "연결 불확실"), "keep": ("✓", "유지"), "swapped": ("✔", "교환·수정함"), "hold": ("↻", "보류"), "ignored": ("–", "무시")}


def sign(row) -> tuple[str, str]:
    """review.LinkRow의 표식과 이름."""
    return SIGNS[row.decision or row.item["link"]["state"]]


class LinkLane(QWidget):
    """성부 피아노 롤 위의 경고 줄. 시간축은 피아노 롤과 같다. 누르면 그 경고를 고르고, 두 번 누르면 그 자리를 반복해서 들려준다."""

    chosen = Signal(str)
    loopRequested = Signal(str)
    menuRequested = Signal(str, object)

    def __init__(self, timeline, parent=None) -> None:
        super().__init__(parent)
        self.timeline = timeline
        self.rows: tuple = ()
        self.current = ""
        self.setFixedHeight(22)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)
        self.setAccessibleName("성부 연결 경고")
        timeline.changed.connect(self.update)

    def set_rows(self, rows, current: str = "") -> None:
        self.rows, self.current = tuple(rows), current
        self.update()

    def row_at(self, x: float):
        near = [(abs(self.timeline.time_to_x(r.at) - x), i) for i, r in enumerate(self.rows)]
        hit = [(d, i) for d, i in near if d <= 12]
        if hit:
            return self.rows[min(hit)[1]]
        return next((r for box, r in getattr(self, "_boxes", ()) if box.left() <= x <= box.right()), None)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), theme.SURFACE)
        p.setPen(QPen(theme.BORDER, 1))
        p.drawLine(0, self.height() - 1, self.width(), self.height() - 1)
        p.setFont(theme.ui_font(10))
        fm = p.fontMetrics()
        self._boxes = []
        shown = [r for r in self.rows if -40 < self.timeline.time_to_x(r.at) < self.width() + 10]
        for i, r in enumerate(shown):
            x = self.timeline.time_to_x(r.at)
            room = (self.timeline.time_to_x(shown[i + 1].at) if i + 1 < len(shown) else self.width() + 200) - x - 4
            mark, name = sign(r)
            text = next((t for t in (f"{mark} {name}", mark) if fm.horizontalAdvance(t) + 8 <= room), mark)
            box = QRectF(x, 2, min(max(room, 16), fm.horizontalAdvance(text) + 8), self.height() - 5)
            self._boxes.append((box, r))
            color = theme.LYRIC_WARN if r.open and r.suspect else theme.TEXT if r.open else theme.TEXT_DIM
            on = r.key == self.current
            if on:
                p.fillRect(box, theme.SURFACE_RAISED)
            p.setPen(QPen(theme.ACCENT if on else color, 2.0 if on else 1.0, Qt.PenStyle.SolidLine if r.suspect else Qt.PenStyle.DashLine))
            p.drawRect(box)
            p.setPen(color)
            p.drawText(box.adjusted(4, 0, 0, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)

    def mouseMoveEvent(self, event) -> None:
        r = self.row_at(event.position().x())
        self.setToolTip(f"{r.item['text']}\n{sign(r)[1]}. 누르면 확인 상자를 엽니다" if r is not None else "")
        self.setCursor(Qt.CursorShape.PointingHandCursor if r is not None else Qt.CursorShape.ArrowCursor)

    def mousePressEvent(self, event) -> None:
        r = self.row_at(event.position().x())
        if r is not None and event.button() == Qt.MouseButton.LeftButton:
            self.chosen.emit(r.key)

    def mouseDoubleClickEvent(self, event) -> None:
        r = self.row_at(event.position().x())
        if r is not None:
            self.loopRequested.emit(r.key)

    def contextMenuEvent(self, event) -> None:
        r = self.row_at(event.pos().x())
        if r is not None:
            self.menuRequested.emit(r.key, event.globalPos())
