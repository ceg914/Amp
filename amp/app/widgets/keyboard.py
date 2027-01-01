"""피아노 롤 왼쪽 건반. 피아노 롤의 세로 스크롤·확대를 그대로 따라간다.

도(C)에만 이름을 적어 두고, 건반이나 피아노 롤에 마우스를 올리면 그 줄의 건반을 칠하고 이름을 띄운다.
"""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from amp.app import theme
from amp.app.pianoroll.mapping import PITCH_MAX, PITCH_MIN, PianoRollMapper
from amp.app.pianoroll.view import PianoRollView
from amp.core.pitch import is_black_key, note_name

KEYBOARD_WIDTH = 64
HOVER_MIN_HEIGHT = 16.0  # 세로로 줄여 건반이 얇아져도 이름은 읽히게 한다


class PianoKeyboard(QWidget):
    def __init__(self, view: PianoRollView, mapper: PianoRollMapper, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._view = view
        self._mapper = mapper
        self.setFixedWidth(KEYBOARD_WIDTH)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
        view.verticalScrollBar().valueChanged.connect(self.update)
        view.verticalScrollBar().rangeChanged.connect(lambda *_: self.update())
        self._hover_y = -1.0  # 음높이가 아니라 위치를 기억해야 마우스를 둔 채 스크롤해도 맞는다
        self.setMouseTracking(True)
        view.hoverYChanged.connect(self._set_hover_y)

    def hover_pitch(self) -> int | None:
        """마우스가 놓인 줄의 음높이. 건반과 피아노 롤을 벗어났으면 None."""
        y = self._hover_y + self._view.mapToScene(0, 0).y()
        return self._mapper.y_to_pitch(y) if self._hover_y >= 0 and 0 <= y < self._mapper.scene_height else None

    def _set_hover_y(self, y: float) -> None:
        if y != self._hover_y:
            self._hover_y = y
            self.update()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        self._set_hover_y(event.position().y())
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._set_hover_y(-1.0)
        super().leaveEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        m = self._mapper
        # 피아노 롤 뷰는 테두리가 없으므로(NoFrame) 뷰포트 위쪽 = 이 위젯 위쪽이다
        top = self._view.mapToScene(0, 0).y()
        p.fillRect(self.rect(), theme.BG)
        p_top = min(PITCH_MAX, m.y_to_pitch(top))
        p_bot = max(PITCH_MIN, m.y_to_pitch(top + self.height()))
        font = p.font()
        font.setPixelSize(max(8, min(11, int(m.row_height - 2))))
        p.setFont(font)
        for pitch in range(p_bot, p_top + 1):
            y = m.pitch_to_y(pitch) - top
            r = QRectF(0, y, self.width(), m.row_height)
            black = is_black_key(pitch)
            p.fillRect(r, QColor(25, 25, 28) if black else QColor(225, 225, 228))
            p.setPen(QPen(QColor(120, 120, 125), 1))
            p.drawLine(r.bottomLeft(), r.bottomRight())
            if pitch % 12 == 0 and m.row_height >= 8:
                p.setPen(QColor(40, 40, 45))
                p.drawText(r.adjusted(0, 0, -4, 0), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, note_name(pitch))
        pitch = self.hover_pitch()
        if pitch is not None:
            h = max(m.row_height, HOVER_MIN_HEIGHT)
            y = m.pitch_to_y(pitch) - top + (m.row_height - h) / 2
            r = QRectF(0, min(max(y, 0.0), self.height() - h), self.width(), h)
            p.fillRect(r, theme.ACCENT)
            font.setPixelSize(12)
            font.setBold(True)
            p.setFont(font)
            p.setPen(theme.BG)
            p.drawText(r.adjusted(0, 0, -4, 0), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, note_name(pitch))
