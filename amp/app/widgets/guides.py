"""시간 줄에 겹쳐 그리는 전후 표시 (v0.7.2 음절 시간 제안 미리보기). 파형·스펙트로그램·가사 줄이 같은 그림을 쓴다.

바꾸기 전은 점선, 바꾼 뒤는 실선이다. 위아래 자리와 글자('전'/'후')로도 구분해 색만으로 알 필요가 없다.
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen

from amp.app import theme

Span = tuple[float, float]


def paint(p: QPainter, timeline, height: float, guides: list[tuple[Span, Span]], labels: bool = True) -> None:
    """guides: [(바꾸기 전 (시작, 끝), 바꾼 뒤 (시작, 끝)), …]"""
    if not guides:
        return
    p.save()
    p.setFont(theme.ui_font(9))
    for before, after in guides:
        for row, (span, name) in enumerate(((before, "전"), (after, "후"))):
            col = QColor(theme.TEXT) if row == 0 else QColor(theme.ACCENT)
            xa, xb = timeline.time_to_x(span[0]), timeline.time_to_x(span[1])
            p.setPen(QPen(col, 1.4, Qt.PenStyle.DotLine if row == 0 else Qt.PenStyle.SolidLine))
            for x in (xa, xb):
                p.drawLine(QPointF(x, 0), QPointF(x, height))
            y = 4.0 + row * 5.0
            p.drawLine(QPointF(xa, y), QPointF(xb, y))
            if labels:
                box = QRectF(xa + 2, 12.0 + row * 14.0, 16, 13)
                p.fillRect(box, QColor(18, 17, 22, 200))
                p.setPen(col)
                p.drawText(box, Qt.AlignmentFlag.AlignCenter, name)
    p.restore()
