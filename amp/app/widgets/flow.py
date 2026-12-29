"""폭이 모자라면 다음 줄로 넘기는 가로 배치 (v0.9.0). 좁은 창에서 단추가 창 밖으로 밀리거나 창을 넓히지 않게 한다."""

from __future__ import annotations

from PySide6.QtCore import QMargins, QPoint, QRect, QSize, Qt
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import QLabel, QLayout, QWidget


class ElideLabel(QLabel):
    """폭이 모자라면 끝을 …로 줄인다. 글 전체는 말풍선과 접근성 이름에 있다."""

    elides = True

    def setText(self, text: str) -> None:  # noqa: N802
        super().setText(text)
        self.setAccessibleName(text)

    def paintEvent(self, ev) -> None:  # noqa: N802
        if self.fontMetrics().horizontalAdvance(self.text()) <= self.contentsRect().width():
            super().paintEvent(ev)
            return
        p = QPainter(self)
        p.setPen(self.palette().color(self.foregroundRole()))
        p.drawText(self.contentsRect(), int(self.alignment()), self.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideRight, self.contentsRect().width()))


class FlowLayout(QLayout):
    def __init__(self, parent: QWidget | None = None, gap: int = 6) -> None:
        super().__init__(parent)
        self._items: list = []
        self._fill: dict[int, int] = {}  # 항목 순번 → 최소 폭. 줄에 남는 폭을 이 항목이 가져간다
        self._gap = gap
        self.setContentsMargins(QMargins(0, 0, 0, 0))

    def addItem(self, item) -> None:  # noqa: N802
        self._items.append(item)

    def add(self, *widgets: QWidget) -> None:
        for w in widgets:
            self.addWidget(w)

    def add_fill(self, w: QWidget, least: int) -> None:
        self.addWidget(w)
        self._fill[len(self._items) - 1] = least

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, i: int):  # noqa: N802
        return self._items[i] if 0 <= i < len(self._items) else None

    def takeAt(self, i: int):  # noqa: N802
        return self._items.pop(i) if 0 <= i < len(self._items) else None

    def expandingDirections(self) -> Qt.Orientation:  # noqa: N802
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        return self._place(QRect(0, 0, width, 0), False)

    def setGeometry(self, rect: QRect) -> None:  # noqa: N802
        super().setGeometry(rect)
        self._place(rect, True)

    def _size(self, k: int, item) -> QSize:
        s = item.sizeHint().expandedTo(item.minimumSize())
        return QSize(self._fill[k], s.height()) if k in self._fill else s

    def sizeHint(self) -> QSize:  # noqa: N802
        rows = [self._size(k, it) for k, it in enumerate(self._items) if not it.isEmpty()]
        return QSize(sum(s.width() for s in rows) + self._gap * max(0, len(rows) - 1), max((s.height() for s in rows), default=0))

    def minimumSize(self) -> QSize:  # noqa: N802
        rows = [self._size(k, it) for k, it in enumerate(self._items) if not it.isEmpty()]
        return QSize(max((s.width() for s in rows), default=0), max((s.height() for s in rows), default=0))

    def _place(self, rect: QRect, really: bool) -> int:
        lines: list[list] = [[]]
        used = 0
        for k, it in enumerate(self._items):
            if it.isEmpty():
                continue
            s = self._size(k, it)
            if lines[-1] and used + self._gap + s.width() > rect.width():
                lines.append([])
                used = 0
            used += s.width() + (self._gap if lines[-1] else 0)
            lines[-1].append((k, it, s))
        y = rect.y()
        for line in lines:
            if not line:
                continue
            h = max(s.height() for _k, _i, s in line)
            spare = rect.width() - sum(s.width() for _k, _i, s in line) - self._gap * (len(line) - 1)
            fills = sum(k in self._fill for k, _i, _s in line)
            x = rect.x()
            for k, it, s in line:
                w = min(s.width(), rect.width()) + (max(0, spare) // fills if k in self._fill else 0)
                if really:
                    it.setGeometry(QRect(QPoint(x, y + (h - s.height()) // 2), QSize(w, s.height())))
                x += w + self._gap
            y += h + self._gap
        return max(0, y - rect.y() - self._gap)
