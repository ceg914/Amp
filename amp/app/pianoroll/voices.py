"""화음 성부용 피아노 롤 (v0.7.4). 편집 방법은 보컬 피아노 롤과 같고, 성부 색·음표 상태·겹쳐 보기·구간 경계를 더 그린다."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QLineF, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QMenu, QStyle, QStyleOptionGraphicsItem

from amp.app import theme
from amp.app.pianoroll.items import NoteItem
from amp.app.pianoroll.scene import PianoRollScene
from amp.app.pianoroll.view import PianoRollView
from amp.engine.harmony import state as ST
from amp.engine.harmony.analysis import REASONS

# 상태마다 채움 진하기, 테두리(색 이름, 굵기, 선), 무늬, 글자 표식. 색만으로 구분하지 않는다
_P, _B = Qt.PenStyle, Qt.BrushStyle
STATE_STYLE = {
    ST.AUTO: (225, ("edge", 1.0, _P.SolidLine), None, ""),
    ST.REVIEW: (200, ("warn", 1.4, _P.DashLine), _B.BDiagPattern, "?"),
    ST.UNCERTAIN: (95, ("warn", 1.6, _P.DotLine), _B.DiagCrossPattern, "??"),
    ST.EDITED: (205, ("text", 1.2, _P.DashLine), None, ""),
    ST.CONFIRMED: (240, ("bright", 1.8, _P.SolidLine), None, "✓"),
    ST.IGNORED: (150, ("edge", 1.0, _P.SolidLine), None, "–"),
    ST.EXCLUDED: (28, ("dim", 1.0, _P.DashLine), None, "×"),
    ST.REDO: (95, ("warn", 1.6, _P.DashDotLine), _B.HorPattern, "↻"),
}


@dataclass(frozen=True)
class Ghost:
    """편집할 수 없는 겹쳐 보기 한 층 (다른 성부, 원래 보컬 음표, 비교 결과)."""

    key: str
    tag: str  # 음표 안에 쓰는 짧은 표식 (성부 번호 등)
    color: str
    notes: tuple[tuple[float, float, int], ...]
    curve: tuple | None = None  # (시작 프레임, 프레임률, MIDI 배열)
    dashed: bool = False


class VoiceNoteItem(NoteItem):
    color = QColor(theme.ACCENT)
    state = ST.AUTO

    def set_look(self, color: QColor, state: str, tip: str, score: str = "규칙 점수(확률 아님)") -> None:
        self.color, self.state, self._extra, self._score = QColor(color), state, tip, score
        self.setToolTip(self._tooltip())
        self.update()

    def _tooltip(self) -> str:
        extra = getattr(self, "_extra", "")
        return super()._tooltip().replace("신뢰도", getattr(self, "_score", "규칙 점수(확률 아님)")) + (f"\n{extra}" if extra else "")

    def paint(self, painter: QPainter, option: QStyleOptionGraphicsItem, widget=None) -> None:
        r = self.rect()
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        alpha, (edge, width, line), pattern, mark = STATE_STYLE.get(self.state, STATE_STYLE[ST.AUTO])
        fill = QColor(self.color)
        if selected:
            fill = fill.lighter(118)
        fill.setAlpha(110 if self.status == "user" and self.state == ST.EDITED else alpha)
        colors = {"edge": self.color.darker(190), "warn": theme.LYRIC_WARN, "text": theme.TEXT, "dim": theme.TEXT_DIM, "bright": self.color.lighter(150)}
        pen = QPen(theme.NOTE_SELECTED_BORDER, 2.0) if selected else QPen(colors[edge], width, line)
        pen.setCosmetic(True)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        radius = min(3.0, r.height() / 3)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(fill))
        painter.drawRoundedRect(r, radius, radius)
        if pattern is not None:
            hatch = QColor(theme.BG)
            hatch.setAlpha(150)
            painter.setBrush(QBrush(hatch, pattern))
            painter.drawRoundedRect(r, radius, radius)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(r, radius, radius)
        h = r.height()
        if self.state == ST.EXCLUDED:
            painter.drawLine(QPointF(r.left(), r.center().y()), QPointF(r.right(), r.center().y()))
        if r.width() > 10 and h >= 7:
            ink = QPen(theme.TEXT, 1.2)
            ink.setCosmetic(True)
            s = min(5.0, h / 2)
            if self.status == "modified":  # 보컬 피아노 롤과 같은 표식: 고친 음표 삼각, 추가한 음표 +
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QBrush(theme.TEXT))
                painter.drawPolygon(QPolygonF([QPointF(r.right() - s - 1, r.top() + 1), QPointF(r.right() - 1, r.top() + 1), QPointF(r.right() - 1, r.top() + 1 + s)]))
            elif self.status == "user":
                painter.setPen(ink)
                cx, cy = r.right() - 3 - s / 2, r.top() + h / 2
                painter.drawLine(QPointF(cx - s / 2, cy), QPointF(cx + s / 2, cy))
                painter.drawLine(QPointF(cx, cy - s / 2), QPointF(cx, cy + s / 2))
            if mark and r.width() >= 14 and h >= 10:
                font = theme.mono_font(max(8, min(11, int(h - 5))))
                font.setBold(True)
                painter.setFont(font)
                dark = self.color.lightness() > 120 and alpha > 180
                painter.setPen(theme.BG if dark else theme.TEXT)
                painter.drawText(r.adjusted(4, 0, -2, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, mark)
        if selected and r.width() > 8:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(theme.TEXT))
            painter.drawRect(QRectF(r.left(), r.top() + h * 0.2, 3.0, h * 0.6))
            painter.drawRect(QRectF(r.right() - 3.0, r.top() + h * 0.2, 3.0, h * 0.6))


def note_tip(doc, note) -> str:
    """음표 상태·이유·잘림 설명."""
    state, info = doc.note_state(note), doc.note_info(note)
    v = doc.voice()
    lines = [f"{v.name if v else ''} · {ST.STATE_LABELS[state]}"]
    if info is not None:
        if info.reasons:
            lines.append("이유: " + ", ".join(REASONS[k][0] for k in info.reasons))
        if info.clipped:
            where = {"start": "앞", "end": "뒤", "both": "앞뒤"}[info.clipped]
            est = [f"{name} {t:.2f}초" for name, t in (("시작", info.est_start), ("끝", info.est_end)) if t is not None]
            lines.append(f"고른 구간의 경계에서 {where}이 잘린 음" + (f" (원래 {', '.join(est)}로 추정)" if est else ""))
    return "\n".join(lines)


class VoiceScene(PianoRollScene):
    item_class = VoiceNoteItem

    def __init__(self, doc, mapper, parent=None) -> None:
        self.voice_color = QColor(theme.ACCENT)
        self.ghosts: tuple[Ghost, ...] = ()
        self.region_items: tuple[dict, ...] = ()  # 음표가 없는 검토 구간
        super().__init__(doc, mapper, parent)

    def _look(self, item: VoiceNoteItem) -> None:
        info = self.doc.note_info(item.note)
        item.set_look(self.voice_color, self.doc.note_state(item.note), note_tip(self.doc, item.note),
                      *(("유성 확률(음높이가 맞을 확률 아님)",) if info is not None and info.score_kind else ()))

    def _add_item(self, note):
        item = super()._add_item(note)
        self._look(item)
        return item

    def _on_notes_replaced(self, removed_ids: list, added: list) -> None:
        super()._on_notes_replaced(removed_ids, added)
        for n in added:
            if n.id in self.items_by_id:
                self._look(self.items_by_id[n.id])

    def refresh_looks(self, color: str | None = None) -> None:
        """표시(확정·제외 등)나 색이 바뀌었을 때 음표 모양만 다시."""
        if color:
            self.voice_color = QColor(color)
            self.curve_item.color = QColor(color).lighter(135)
            self.curve_item.update()
        for item in self.items_by_id.values():
            item.sync(status=self.doc.note_status(item.note))
            self._look(item)
        self.update()

    def set_ghosts(self, ghosts) -> None:
        self.ghosts = tuple(ghosts)
        self.overlay_curves.set_layers({g.key: (*g.curve, g.color) for g in self.ghosts if g.curve is not None})
        self.invalidate(self.sceneRect(), PianoRollScene.SceneLayer.BackgroundLayer)

    def set_region_items(self, items) -> None:
        self.region_items = tuple(items)
        self.invalidate(self.sceneRect(), PianoRollScene.SceneLayer.BackgroundLayer)

    def drawBackground(self, painter: QPainter, rect: QRectF) -> None:  # noqa: N802
        super().drawBackground(painter, rect)
        m = self.mapper
        region = self.doc.region()
        if region is not None:  # 분석하지 않은 바깥쪽: 어둡게 + 경계선
            x0, x1 = m.time_to_x(region.start), m.time_to_x(region.end)
            shade = QColor(0, 0, 0, 110)
            if rect.left() < x0:
                painter.fillRect(QRectF(rect.left(), rect.top(), min(x0, rect.right()) - rect.left(), rect.height()), shade)
            if rect.right() > x1:
                painter.fillRect(QRectF(max(x1, rect.left()), rect.top(), rect.right() - max(x1, rect.left()), rect.height()), shade)
            pen = QPen(theme.TEXT_DIM, 1.2, Qt.PenStyle.DashDotLine)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.drawLines([QLineF(x, rect.top(), x, rect.bottom()) for x in (x0, x1)])
        t0, t1 = m.x_to_time(rect.left()), m.x_to_time(rect.right())
        warn = QColor(theme.LYRIC_WARN)
        for it in self.region_items:
            if it["end"] < t0 or it["start"] > t1:
                continue
            c = QColor(warn)
            link = it.get("link")
            if link is not None:  # 성부 연결 경고: 옅은 띠와 그 자리의 세로선 (의심은 실선, 불확실은 점선). 이름은 위의 '연결' 줄에 있다
                pen = QPen(warn, 1.4, Qt.PenStyle.SolidLine if link["state"] == "suspect" else Qt.PenStyle.DotLine)
                pen.setCosmetic(True)
                painter.setPen(pen)
                painter.drawLine(QLineF(m.time_to_x(link["at"]), rect.top(), m.time_to_x(link["at"]), rect.bottom()))
            c.setAlpha(60 if link is None else 34)
            painter.fillRect(QRectF(m.time_to_x(it["start"]), rect.top(), max(2.0, m.time_to_x(it["end"] - it["start"])), rect.height()), QBrush(c, Qt.BrushStyle.FDiagPattern))
        painter.setFont(theme.mono_font(8))
        for g in self.ghosts:
            color = QColor(g.color)
            fill = QColor(g.color)
            fill.setAlpha(46)
            line = QColor(color)
            line.setAlpha(170)
            pen = QPen(line, 1.1, Qt.PenStyle.DashLine if g.dashed else Qt.PenStyle.SolidLine)
            pen.setCosmetic(True)
            for a, b, pitch in g.notes:
                if b < t0 or a > t1:
                    continue
                r = QRectF(m.time_to_x(a), m.pitch_to_y(pitch) + 2, max(m.time_to_x(b - a), 2.0), m.row_height - 4)
                painter.fillRect(r, fill)
                painter.setPen(pen)
                painter.drawRect(r)
                if g.tag and r.width() >= 14 and m.row_height >= 12:
                    painter.setPen(color)
                    painter.drawText(r.adjusted(2, -1, 0, 1), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, g.tag)

    def drawForeground(self, painter: QPainter, rect: QRectF) -> None:  # noqa: N802
        super().drawForeground(painter, rect)
        m = self.mapper
        for item in self.items_by_id.values():
            info = self.doc.note_info(item.note)
            if info is None or not info.clipped or not item.isVisible():
                continue
            r = item.rect()
            if r.right() < rect.left() - 400 or r.left() > rect.right() + 400:
                continue
            pen = QPen(self.voice_color, 1.2, Qt.PenStyle.DotLine)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            if info.est_start is not None and info.est_start < item.note.start - 0.005:
                x = m.time_to_x(info.est_start)
                painter.drawRect(QRectF(x, r.top() + 2, r.left() - x, r.height() - 4))
            if info.est_end is not None and info.est_end > item.note.end + 0.005:
                painter.drawRect(QRectF(r.right(), r.top() + 2, m.time_to_x(info.est_end) - r.right(), r.height() - 4))


class VoiceView(PianoRollView):
    """성부 하나를 편집하는 뷰. 여러 뷰를 함께 보일 때는 마우스가 올라온 뷰가 시간축의 주인이 된다."""

    scene_class = VoiceScene
    entered = Signal(object)  # 마우스가 올라옴
    chosen = Signal(object)  # 이 성부를 편집하려고 누름

    def __init__(self, doc, timeline, ctl, parent=None) -> None:
        self.ctl = ctl
        super().__init__(doc, timeline, parent)
        self.timeline_owner = False

    def enterEvent(self, event) -> None:  # noqa: N802
        self.entered.emit(self)
        super().enterEvent(event)

    def focusInEvent(self, event) -> None:  # noqa: N802
        self.chosen.emit(self)
        super().focusInEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        self.chosen.emit(self)
        super().mousePressEvent(event)

    def contextMenuEvent(self, event) -> None:  # noqa: N802
        self.chosen.emit(self)
        item = self._note_item_at(QPointF(event.pos()))
        if item is not None and not item.isSelected():
            self.roll.select_ids([item.note.id])
        scene_pos = self.mapToScene(event.pos())
        menu = QMenu(self)
        self.ctl.fill_menu(menu, self, item.note if item is not None else None, scene_pos)
        menu.exec(event.globalPos())


class ReadOnlyView(PianoRollView):
    """원래 보컬 피아노 롤을 나란히 보기 위한 뷰. 편집하지 않는다 (보컬 편집은 화음 모드를 끄고 한다)."""

    entered = Signal(object)

    def enterEvent(self, event) -> None:  # noqa: N802
        self.entered.emit(self)
        super().enterEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        self._emit_hover(event.position())

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        event.accept()

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        event.accept()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        event.ignore()

    def contextMenuEvent(self, event) -> None:  # noqa: N802
        event.accept()


class SideView(ReadOnlyView):
    """비교하는 결과 한쪽의 모든 성부를 색으로 겹쳐 보여 주는 뷰 (v0.7.4.3). 음표는 모두 Ghost라 고칠 수 없다."""

    scene_class = VoiceScene

    def center_on_content(self) -> None:
        pitches = sorted(p for g in self.roll.ghosts for _a, _b, p in g.notes)
        self.center_on_pitch((pitches[0] + pitches[-1]) / 2 if pitches else 60)


def curve_layer(curve) -> tuple | None:
    if curve is None:
        return None
    f = np.asarray(curve.f0_hz, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        midi = np.where(np.isfinite(f) & (f > 0), 69 + 12 * np.log2(f / 440.0), np.nan)
    return int(round(curve.start_time * curve.frame_rate)), curve.frame_rate, midi
