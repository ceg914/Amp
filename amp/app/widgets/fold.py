"""접었다 펴는 묶음 (v0.9.0). 자주 쓰지 않는 설정을 숨기지 않고 접어 둔다. 접힌 채로도 처음 값과 다른 것이 있으면 제목에 적는다."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QSizePolicy, QToolButton, QVBoxLayout, QWidget


class Fold(QWidget):
    toggled = Signal(bool)

    def __init__(self, title: str, tip: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.title, self.mark = title, ""
        self.header = QToolButton()
        self.header.setObjectName("fold")
        self.header.setCheckable(True)
        self.header.setToolTip(tip)
        self.header.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.header.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.content = QWidget()
        self.body = QVBoxLayout(self.content)
        self.body.setContentsMargins(0, 4, 0, 0)
        self.body.setSpacing(8)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.header)
        lay.addWidget(self.content)
        self.content.hide()
        self.header.toggled.connect(self._show)
        self._text()

    def _text(self) -> None:
        self.header.setText(f"{'▾' if self.is_open else '▸'} {self.title}" + (f"   · {self.mark}" if self.mark else ""))
        self.header.setAccessibleName(f"{self.title} {'펼침' if self.is_open else '접힘'}" + (f", {self.mark}" if self.mark else ""))

    def _show(self, on: bool) -> None:
        self.content.setVisible(on)
        self._text()
        self.toggled.emit(on)

    @property
    def is_open(self) -> bool:
        return self.header.isChecked()

    def set_open(self, on: bool) -> None:
        self.header.setChecked(bool(on))

    def set_mark(self, text: str) -> None:
        if text != self.mark:
            self.mark = text
            self._text()


def scrollable(panel: QWidget) -> None:
    """패널의 내용을 그대로 스크롤 안에 넣는다. 낮은 창에서 아래쪽 단추가 창 밖으로 밀리거나 창의 최소 높이를 키우지 않게 한다."""
    from PySide6.QtWidgets import QFrame, QScrollArea

    lay = panel.layout()
    if lay is None or isinstance(panel, QScrollArea):
        return
    inner = QWidget()
    inner.setObjectName(panel.objectName())
    inner.setLayout(lay)
    area = QScrollArea(panel)
    area.setObjectName("panel_scroll")
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.Shape.NoFrame)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    area.setWidget(inner)
    outer = QVBoxLayout(panel)
    outer.setContentsMargins(0, 0, 0, 0)
    outer.addWidget(area)
    panel.setMinimumWidth(max(panel.minimumWidth(), inner.minimumSizeHint().width() + 12))


def renumber(widgets) -> None:
    """'3 · 제목'의 번호를 지금 보이는 것끼리 1부터 다시 매긴다. 접힌 구역 때문에 3 다음이 6으로 보이지 않게 한다."""
    k = 0
    for w in widgets:
        if w.isHidden():
            continue
        k += 1
        old = w.title() if hasattr(w, "title") else w.text()
        new = f"{k} · {old.split(' · ', 1)[-1]}"
        w.setTitle(new) if hasattr(w, "setTitle") else w.setText(new)
