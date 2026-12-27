"""음소 레인 (v0.8.0): 가사 레인 아래에서, 가로로 충분히 확대했을 때만 음절 안의 음소를 보여 주고 경계를 고친다.

- 시각을 아는 묶음마다 막대 하나. 묶음 안에 음소가 여럿이면 그 사이를 재지 못한 것이고, 막대에 '·'로 이어 적는다 (똑같이 나눠 그리지 않는다)
- 경계 모양: 실선 = 소리에서 잼, 굵은 선 = 직접 정함, 음절의 경계는 그리지 않는다. 확정은 ✓, 잠금은 ■, 지금 가사와 맞지 않는 기록은 ↻
- 경계 끌기: 이웃 경계와 음절 밖으로는 나가지 않는다 / 더블클릭: 그 묶음 반복 / 오른쪽 클릭: 경계 넣기·지우기, 확정, 잠금, 되돌리기
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QMenu, QSizePolicy, QToolTip, QWidget

from amp.app import theme
from amp.lyrics import phones as PH

ZOOM = 220.0  # 1초가 이만큼(px) 넘게 보일 때만 그린다. 그보다 좁으면 글자를 읽을 수 없다
EDGE_PX = 5.0
HEIGHT = 34


class PhoneLane(QWidget):
    edgeMoved = Signal(str, int, float)  # 음절 id, 경계 번호, 시각
    actionRequested = Signal(str, list, int, float)  # 종류, 음절 id들, 경계 번호, 시각
    loopRequested = Signal(float, float)
    chosen = Signal(str)

    def __init__(self, doc, timeline, parent=None) -> None:
        super().__init__(parent)
        self.doc, self.timeline = doc, timeline
        self.wanted = True  # 가사 레인을 보이는 성부이고 '음소'를 켰다
        self.current = ""
        self._rows: list[PH.Part] = []
        self._bad: dict[str, str] = {}
        self._why: dict[str, str] = {}
        self._drag: tuple[str, int, float] | None = None
        self.setFixedHeight(HEIGHT)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)
        timeline.changed.connect(self.sync)
        doc.lyricsChanged.connect(self.refresh)
        doc.projectReset.connect(self.refresh)
        self.refresh()

    # --- 무엇을 보일까 ------------------------------------------------------------------

    def refresh(self) -> None:
        ly = self.doc.lyrics
        self._rows, self._bad, self._why = [], {}, {}
        for s in ly.text.syllables:
            got = PH.parts(ly, s.id)
            self._rows += got
            bad = PH.problem(ly, s.id)
            if bad:
                self._bad[s.id] = bad
            if not got:
                self._why[s.id] = PH.symbols_of(ly, s.id)[1] or PH.NO_TIME
        if self.current not in ly.text.index:
            self.current = ""
        self.sync()

    def sync(self) -> None:
        self.setVisible(self.wanted and self.timeline.px_per_sec >= ZOOM and bool(self._rows))
        self.update()

    def set_wanted(self, on: bool) -> None:
        self.wanted = on
        self.sync()

    def rows(self) -> list[PH.Part]:
        return list(self._rows)

    def _part_at(self, x: float) -> PH.Part | None:
        t = self.timeline.x_to_time(x)
        return next((p for p in self._rows if p.start <= t < p.end), None)

    def _edge_at(self, x: float) -> tuple[str, int] | None:
        best = None
        for p in self._rows:
            if p.first:
                d = abs(self.timeline.time_to_x(p.start) - x)
                if d <= EDGE_PX and (best is None or d < best[0]):
                    best = (d, p.syllable_id, p.first - 1)
        return best[1:] if best else None

    # --- 그리기 -----------------------------------------------------------------------

    def paintEvent(self, _event) -> None:  # noqa: N802
        q = QPainter(self)
        q.fillRect(self.rect(), theme.SURFACE)
        q.setPen(QPen(theme.BORDER, 1))
        q.drawLine(0, 0, self.width(), 0)
        q.setFont(theme.ui_font(11))
        fm, phones, w = q.fontMetrics(), self.doc.lyrics.guard.phones, self.width()
        for p in self._rows:
            a, b = p.start, p.end
            if self._drag is not None and self._drag[0] == p.syllable_id:
                a = self._drag[2] if p.first == self._drag[1] + 1 else a
                b = self._drag[2] if p.first + len(p.symbols) == self._drag[1] + 1 else b
            xa, xb = self.timeline.time_to_x(a), self.timeline.time_to_x(b)
            if xb < -20 or xa > w + 20:
                continue
            r = QRectF(xa, 5, max(2.0, xb - xa), HEIGHT - 10)
            rec, bad = phones.get(p.syllable_id), p.syllable_id in self._bad
            fill = QColor(theme.SURFACE_RAISED if p.single else theme.SURFACE)
            q.setBrush(fill.lighter(125) if p.syllable_id == self.current else fill)
            q.setPen(QPen(theme.LYRIC_WARN if bad else theme.BORDER, 1.0, Qt.PenStyle.SolidLine if p.single else Qt.PenStyle.DotLine))
            q.drawRect(r)
            if p.first:
                q.setPen(QPen(theme.TEXT if p.start_by == PH.USER else theme.ACCENT, 2.6 if p.start_by == PH.USER else 1.4))
                q.drawLine(QPointF(xa, 2), QPointF(xa, HEIGHT - 2))
            text = "·".join(p.symbols)
            if not p.first and rec is not None:
                text += "↻" if bad else "■" if rec.locked else "✓" if rec.confirmed else ""
            if r.width() >= fm.horizontalAdvance(text[:1]) + 2:
                q.setPen(theme.LYRIC_WARN if bad else theme.TEXT if p.single else theme.TEXT_DIM)
                q.drawText(r, Qt.AlignmentFlag.AlignCenter, fm.elidedText(text, Qt.TextElideMode.ElideRight, int(r.width())))

    def tip(self, p: PH.Part) -> str:
        ly = self.doc.lyrics
        rec, symbols = PH.of(ly, p.syllable_id), PH.symbols_of(ly, p.syllable_id)[0]
        out = [f"'{ly.text.syllable(p.syllable_id).text}' [{' '.join(p.symbols)}]  {p.start:.3f}s ~ {p.end:.3f}s ({(p.end - p.start) * 1000:.0f}ms)",
               f"시작: {PH.BY[p.start_by]} · 끝: {PH.BY[p.end_by]}"]
        if p.first and rec is not None and rec.edges[p.first - 1].why:
            out.append(f"근거: {rec.edges[p.first - 1].why} (값 {rec.edges[p.first - 1].score:.2f}, 맞을 확률이 아님)")
        if p.syllable_id in self._bad:
            out.append("확인: " + self._bad[p.syllable_id])
        elif not p.single:
            out += dict.fromkeys("나누지 않음: " + PH.why_blank(symbols, k, rec is not None) for k in range(p.first, p.first + len(p.symbols) - 1))
        out.append("발음: " + (PH.origin_of(ly, p.syllable_id) or "모름") + ". 글자에서 정한 발음이고 실제로 부른 소리를 들은 것이 아닙니다")
        return "\n".join(out)

    # --- 마우스 -----------------------------------------------------------------------

    def mousePressEvent(self, event) -> None:  # noqa: N802
        x = event.position().x()
        edge, part = self._edge_at(x), self._part_at(x)
        sid = edge[0] if edge else part.syllable_id if part else ""
        if sid:
            self.current = sid
            self.chosen.emit(sid)
        if event.button() == Qt.MouseButton.RightButton:
            if sid:
                self.menu(sid, edge, self.timeline.x_to_time(x)).exec(event.globalPosition().toPoint())
            return
        if event.button() == Qt.MouseButton.LeftButton and edge is not None:
            rec = PH.of(self.doc.lyrics, edge[0])
            if rec is not None and not rec.locked:
                self._drag = (*edge, rec.edges[edge[1]].time)
        self.update()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        x = event.position().x()
        if self._drag is None:
            edge, part = self._edge_at(x), self._part_at(x)
            self.setCursor(Qt.CursorShape.SizeHorCursor if edge else Qt.CursorShape.ArrowCursor)
            self.setToolTip(self.tip(part) if part else "")
            return
        sid, k, _t = self._drag
        lo, hi = PH.room(self.doc.lyrics, sid, k)
        t = min(max(self.timeline.x_to_time(x), lo), hi)
        was = PH.of(self.doc.lyrics, sid).edges[k].time
        self._drag = (sid, k, t)
        QToolTip.showText(event.globalPosition().toPoint(), f"{t:.3f}s (처음 {was:.3f}s, {(t - was) * 1000:+.0f}ms)", self)
        self.update()

    def mouseReleaseEvent(self, _event) -> None:  # noqa: N802
        if self._drag is None:
            return
        (sid, k, t), self._drag = self._drag, None
        QToolTip.hideText()
        if abs(t - PH.of(self.doc.lyrics, sid).edges[k].time) > 5e-4:
            self.edgeMoved.emit(sid, k, t)
        self.update()

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        p = self._part_at(event.position().x())
        if p is not None:
            self.loopRequested.emit(p.start, p.end)

    def wheelEvent(self, event) -> None:  # noqa: N802
        delta = event.angleDelta().y() or event.angleDelta().x()
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.timeline.zoomRequested.emit(1.25 if delta > 0 else 0.8, self.timeline.x_to_time(event.position().x()))
        else:
            self.timeline.scrollRequested.emit(-float(delta))
        event.accept()

    def menu(self, sid: str, edge: tuple[str, int] | None, t: float) -> QMenu:
        """그 자리에서 할 수 있는 것. 시험에서도 부른다."""
        ly, m = self.doc.lyrics, QMenu(self)
        symbols, rec = PH.symbols_of(ly, sid)[0], PH.of(ly, sid)
        locked = rec is not None and rec.locked

        def add(text: str, kind: str, k: int = -1, on: bool = True) -> None:
            a = m.addAction(text)
            a.setEnabled(on)
            a.triggered.connect(lambda: self.actionRequested.emit(kind, [sid], k, t))

        part = next((p for p in self._rows if p.syllable_id == sid and p.start <= t < p.end), None)
        if part is not None:
            m.addAction("이 묶음 반복").triggered.connect(lambda: self.loopRequested.emit(part.start, part.end))
        for k in range(part.first, part.first + len(part.symbols) - 1) if part is not None and edge is None and sid not in self._bad else ():
            lo, hi = PH.room(ly, sid, k)
            add(f"여기에 {symbols[k]} | {symbols[k + 1]} 경계 넣기", "phone_set", k, not locked and lo <= t <= hi)
        if edge is not None:
            add(f"{symbols[edge[1]]} | {symbols[edge[1] + 1]} 경계 지우기" if edge[1] + 1 < len(symbols) else "경계 지우기", "phone_clear", edge[1], not locked)
        m.addSeparator()
        add("이 음절의 음소 시각 재기", "phone_measure", on=not PH.held(rec))
        add("음소 경계 확정", "phone_confirm", on=rec is not None and not rec.confirmed and sid not in self._bad)
        add("음소 경계 잠금 풀기" if locked else "음소 경계 잠금", "phone_lock")
        add("잰 값으로 되돌리기", "phone_restore", on=rec is not None and not locked)
        return m
