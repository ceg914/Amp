"""보호 구간 레인 (v0.7.4.2): 내보내기 정리가 건드리지 않을 호흡·쉼표·프레이즈 경계를 시간 막대로 보여 주고 고친다.

파형·피아노 롤과 같은 ``TimelineState`` 를 쓴다. 목록은 컨트롤러가 넣어 주고, 레인은 편집 요청만 보낸다 (놓을 때 한 번 = 실행 취소 한 단계).

조작
- 빈 곳 끌기: 호흡 추가 / Shift+끌기: 쉼표 추가 · 막대 끝 끌기: 시작·끝 옮기기
- 클릭: 고르기 (Ctrl: 여럿) / 더블클릭: 반복 듣기 / Enter: 확정 / Delete: 지우기(자동 후보는 제외) / 오른쪽 클릭: 메뉴

모양(색만으로 구분하지 않음): 확정 = 채움 + 실선, 후보 = 점선 테두리, 제외 = 가는 선 + ×. 글자는 종류의 첫 글자.
"""

from __future__ import annotations

from collections.abc import Iterable

from PySide6.QtCore import QEvent, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QKeyEvent, QMouseEvent, QPainter, QPen, QWheelEvent
from PySide6.QtWidgets import QSizePolicy, QToolTip, QWidget

from amp.app import theme
from amp.app.theme import tokens as T
from amp.app.timeline import TimelineState
from amp.core import protect as PT

EDGE_PX = 5.0
MIN_DRAG_PX = 4.0
KEYS = (Qt.Key.Key_Delete, Qt.Key.Key_Backspace, Qt.Key.Key_Return, Qt.Key.Key_Enter)
SHORT = {PT.BREATH: "호흡", PT.REST: "쉼표", PT.PHRASE: "경계", PT.CUSTOM: "보호"}
COLORS = {PT.BREATH: QColor(T.ACCENT_2), PT.REST: QColor(T.WARNING), PT.PHRASE: QColor(T.ACCENT), PT.CUSTOM: QColor(T.TEXT)}


def tooltip(s: PT.Span) -> str:
    src = "직접 만듦" if s.source == PT.USER else f"자동 분석 {s.source}"
    return (f"{s.label}\n{s.start:.3f}~{s.end:.3f}초 ({s.duration * 1000:.0f}ms)\n출처: {src}"
            + ("\n시각이나 종류를 고침" if s.user_edited and s.source != PT.USER else ""))


class ProtectLane(QWidget):
    addRequested = Signal(float, float, str)
    timesChanged = Signal(str, float, float)
    loopRequested = Signal(float, float)
    actionRequested = Signal(str, list)  # confirm / delete, 구간 id 목록
    menuRequested = Signal(object, float, object)  # 고른 id 목록, 시각, 화면 위치
    selectionChanged = Signal(list)

    def __init__(self, timeline: TimelineState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.timeline = timeline
        self.spans: tuple[PT.Span, ...] = ()
        self.selected: list[str] = []
        self._drag: tuple[str, str, float] | None = None  # (구간 id 또는 'new', 'start'/'end', 처음 시각)
        self._t = 0.0
        self._kind = PT.BREATH
        self.setFixedHeight(26)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setAccessibleName("보호 구간")
        timeline.changed.connect(self.update)

    def set_spans(self, spans: Iterable[PT.Span]) -> None:
        self.spans = tuple(spans)
        ids = {s.span_id for s in self.spans}
        self.selected = [i for i in self.selected if i in ids]
        self._drag = None
        self.update()

    def select(self, ids: list[str]) -> None:
        self.selected = list(ids)
        self.update()

    # --- 자리 ----------------------------------------------------------------------

    def _times(self, s: PT.Span) -> tuple[float, float]:
        if self._drag is not None and self._drag[0] == s.span_id:
            return (self._t, s.end) if self._drag[1] == "start" else (s.start, self._t)
        return s.start, s.end

    def span_at(self, x: float) -> PT.Span | None:
        """그 자리의 구간. 겹치면 확정 > 후보 > 제외, 그다음 짧은 것."""
        t, pad = self.timeline.x_to_time(x), 3.0 / max(1e-6, self.timeline.px_per_sec)
        hit = [s for s in self.spans if s.start - pad <= t <= s.end + pad]
        return min(hit, key=lambda s: (PT.STATUSES.index(s.status), s.duration), default=None)

    def edge_at(self, x: float) -> tuple[PT.Span, str] | None:
        best, dist = None, EDGE_PX + 0.01
        for s in self.spans:
            if s.status == PT.EXCLUDED:
                continue
            for edge, t in (("start", s.start), ("end", s.end)):
                d = abs(self.timeline.time_to_x(t) - x) + (0.0 if s.span_id in self.selected else 0.5)
                if d < dist:
                    best, dist = (s, edge), d
        return best

    # --- 그리기 --------------------------------------------------------------------

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.fillRect(self.rect(), theme.SURFACE)
        p.setPen(QPen(theme.BORDER, 1))
        p.drawLine(0, 0, self.width(), 0)
        p.setFont(theme.ui_font(11))
        fm = p.fontMetrics()
        if not self.spans and self._drag is None:
            p.setPen(theme.TEXT_DIM)
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "보호 구간 없음. 빈 곳을 끌면 호흡, Shift+끌기는 쉼표를 넣습니다")
        for s in sorted(self.spans, key=lambda s: -PT.STATUSES.index(s.status)):
            self._draw(p, fm, s, *self._times(s))
        if self._drag is not None and self._drag[0] == "new":
            a, b = sorted((self._drag[2], self._t))
            self._draw(p, fm, PT.Span("", a, b, self._kind), a, b)

    def _draw(self, p: QPainter, fm, s: PT.Span, a: float, b: float) -> None:
        x0, x1 = self.timeline.time_to_x(a), self.timeline.time_to_x(b)
        if x1 < -2 or x0 > self.width() + 2:
            return
        r = QRectF(x0, 4, max(2.0, x1 - x0), self.height() - 8)
        c = QColor(COLORS[s.kind])
        sel = s.span_id in self.selected
        if s.status == PT.CONFIRMED:
            fill = QColor(c)
            fill.setAlpha(110)
            p.fillRect(r, fill)
        pen = QPen(theme.TEXT if sel else (theme.TEXT_DIM if s.status == PT.EXCLUDED else c), 2.0 if sel else 1.0)
        pen.setStyle({PT.CONFIRMED: Qt.PenStyle.SolidLine, PT.CANDIDATE: Qt.PenStyle.DashLine, PT.EXCLUDED: Qt.PenStyle.DotLine}[s.status])
        p.setPen(pen)
        p.drawRect(r)
        text = {PT.CONFIRMED: "", PT.CANDIDATE: "? ", PT.EXCLUDED: "× "}[s.status] + SHORT[s.kind]
        for t in (text, text.strip()[:1]):
            if r.width() >= fm.horizontalAdvance(t) + 4:
                p.setPen(theme.TEXT_DIM if s.status == PT.EXCLUDED else theme.TEXT)
                p.drawText(r, Qt.AlignmentFlag.AlignCenter, t)
                break

    # --- 마우스·키보드 ---------------------------------------------------------------

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton:
            return
        x = event.position().x()
        edge = self.edge_at(x)
        s = edge[0] if edge is not None else self.span_at(x)
        if s is not None:
            if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
                self.selected = [i for i in self.selected if i != s.span_id] if s.span_id in self.selected else [*self.selected, s.span_id]
                edge = None
            elif s.span_id not in self.selected:
                self.selected = [s.span_id]
            self.selectionChanged.emit(list(self.selected))
            if edge is not None:
                self._t = s.start if edge[1] == "start" else s.end
                self._drag = (s.span_id, edge[1], self._t)
        else:
            self.selected = []
            self.selectionChanged.emit([])
            self._t = max(0.0, self.timeline.x_to_time(x))
            self._kind = PT.REST if event.modifiers() & Qt.KeyboardModifier.ShiftModifier else PT.BREATH
            self._drag = ("new", "end", self._t)
        self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        x = event.position().x()
        if self._drag is None:
            self.setCursor(Qt.CursorShape.SizeHorCursor if self.edge_at(x) is not None else Qt.CursorShape.ArrowCursor)
            s = self.span_at(x)
            self.setToolTip(tooltip(s) if s is not None else "빈 곳 끌기: 호흡 추가 · Shift+끌기: 쉼표 추가")
            return
        t = max(0.0, self.timeline.x_to_time(x))
        sid, edge, first = self._drag
        if sid != "new":
            s = next(s for s in self.spans if s.span_id == sid)
            t = min(t, s.end - PT.MIN_SPAN_S) if edge == "start" else max(t, s.start + PT.MIN_SPAN_S)
        self._t = t
        QToolTip.showText(event.globalPosition().toPoint(), f"{first:.3f} → {t:.3f}초 ({(t - first) * 1000:+.0f}ms)", self)
        self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._drag is None:
            return
        (sid, edge, first), t = self._drag, self._t
        self._drag = None
        QToolTip.hideText()
        self.update()
        if abs(t - first) * self.timeline.px_per_sec < (MIN_DRAG_PX if sid == "new" else 0.5):
            return
        if sid == "new":
            self.addRequested.emit(min(first, t), max(first, t), self._kind)
        else:
            s = next(s for s in self.spans if s.span_id == sid)
            self.timesChanged.emit(sid, t if edge == "start" else s.start, t if edge == "end" else s.end)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._drag = None
        s = self.span_at(event.position().x())
        if s is not None:
            self.loopRequested.emit(s.start, s.end)

    def contextMenuEvent(self, event) -> None:  # noqa: N802
        x = float(event.pos().x())
        s = self.span_at(x)
        if s is not None and s.span_id not in self.selected:
            self.selected = [s.span_id]
            self.selectionChanged.emit(list(self.selected))
            self.update()
        self.menuRequested.emit(list(self.selected) if s is not None else [], self.timeline.x_to_time(x), event.globalPos())

    def event(self, e) -> bool:
        # 창의 Delete 단축키(음표 삭제)보다 먼저 받는다: 레인에서 고른 구간을 지우려다 음표를 지우지 않게
        if e.type() == QEvent.Type.ShortcutOverride and self.selected and e.key() in KEYS:
            e.accept()
            return True
        return super().event(e)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        if self.selected and event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.actionRequested.emit("delete", list(self.selected))
        elif self.selected and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.actionRequested.emit("confirm", list(self.selected))
        else:
            super().keyPressEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        delta = event.angleDelta().y() or event.angleDelta().x()
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.timeline.zoomRequested.emit(1.25 if delta > 0 else 0.8, self.timeline.x_to_time(event.position().x()))
        else:
            self.timeline.scrollRequested.emit(-float(delta))
        event.accept()
