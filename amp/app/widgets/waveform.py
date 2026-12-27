"""파형 표시. 화면 폭만큼만 요약값을 계산하고 결과를 픽스맵으로 캐시한다."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QLineF, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPen, QPixmap, QWheelEvent
from PySide6.QtWidgets import QSizePolicy, QWidget

from amp.app import theme
from amp.app.timeline import TimelineState
from amp.app.widgets import guides as G
from amp.audio.peaks import WaveformPeaks


DRAG_SELECT_PX = 4


class WaveformView(QWidget):
    """누르면 그 위치로 이동, 끌면 그 구간을 반복 구간으로 고른다(regionSelected)."""

    seekRequested = Signal(float)
    regionSelected = Signal(float, float)

    def __init__(self, timeline: TimelineState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.timeline = timeline
        self._peaks: WaveformPeaks | None = None
        self._playhead = 0.0
        self._cache: QPixmap | None = None
        self._cache_key: tuple | None = None
        self._color = theme.WAVE
        self._label = ""
        self._voice: tuple | None = None  # v0.7.6: 트랙 대신 보일 성부 파형 (WaveformPeaks, 첫 샘플의 시각, 색, 이름)
        self.region: tuple[float, float] | None = None
        self.guides: list = []
        self._press_x: float | None = None
        self._drag_x: float | None = None
        self.setMinimumHeight(60)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(90)
        timeline.changed.connect(self.update)

    def set_peaks(self, peaks: WaveformPeaks | None, color=None, label: str = "") -> None:
        """표시할 트랙의 파형. 다른 트랙으로 바꿔도 같은 시간축이라 재생 위치·정렬이 그대로다."""
        self._peaks = peaks
        if color is not None:
            self._color = color
        self._label = label
        self._cache_key = None
        self.update()

    @property
    def shows_voice(self) -> bool:
        return self._voice is not None

    def set_voice(self, peaks: WaveformPeaks | None, start: float = 0.0, color=None, label: str = "") -> None:
        """성부 하나의 분리 파형을 같은 시간축에 보인다. None이면 트랙 파형으로 돌아간다."""
        new = None if peaks is None else (peaks, start, color, label)
        if new != self._voice:
            self._voice, self._cache_key = new, None
            self.update()

    def set_region(self, region) -> None:
        self.region = tuple(region) if region else None
        self.update()

    def set_playhead(self, t: float) -> None:
        old_x = self.timeline.time_to_x(self._playhead)
        self._playhead = t
        new_x = self.timeline.time_to_x(t)
        h = self.height()
        self.update(int(old_x) - 2, 0, 5, h)
        self.update(int(new_x) - 2, 0, 5, h)

    def _render(self) -> QPixmap:
        dpr = self.devicePixelRatioF()
        w, h = self.width(), self.height()
        peaks, start, color, label = self._voice or (self._peaks, 0.0, self._color, self._label)
        key = (w, h, dpr, self.timeline.px_per_sec, self.timeline.scroll_x, id(peaks), start, color.name(), label)
        if self._cache is not None and self._cache_key == key:
            return self._cache
        pm = QPixmap(int(w * dpr), int(h * dpr))
        pm.setDevicePixelRatio(dpr)
        pm.fill(theme.WAVE_BG)
        p = QPainter(pm)
        mid = h / 2
        p.setPen(QPen(theme.GRID_BEAT, 1))
        p.drawLine(QLineF(0, mid, w, mid))
        if peaks is not None and w > 0:
            cols = int(w * dpr)
            t0 = self.timeline.x_to_time(0)
            t1 = self.timeline.x_to_time(w)
            mins, maxs = peaks.columns(t0 - start, t1 - start, cols)
            valid = np.flatnonzero(~np.isnan(mins))
            if valid.size:
                xs = valid / dpr
                y_top = mid - maxs[valid] * (mid - 2)
                y_bot = mid - mins[valid] * (mid - 2)
                p.setPen(QPen(color, 1.0 / dpr))
                p.drawLines([QLineF(x, a, x, b + 0.5) for x, a, b in zip(xs.tolist(), y_top.tolist(), y_bot.tolist())])
        else:
            p.setPen(theme.TEXT_DIM)
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "오디오 파일을 열면 파형이 표시됩니다 (Ctrl+O)")
        if label and peaks is not None:
            p.setPen(color)
            p.drawText(8, 16, label)
        p.end()
        self._cache, self._cache_key = pm, key
        return pm

    def set_guides(self, guides: list) -> None:
        """음절 시간 제안의 전후 표시 (widgets.guides). 빈 목록이면 지운다."""
        if guides != self.guides:
            self.guides = list(guides)
            self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.drawPixmap(0, 0, self._render())
        band = None
        if self._press_x is not None and self._drag_x is not None:
            band = (min(self._press_x, self._drag_x), max(self._press_x, self._drag_x))
        elif self.region is not None:
            band = tuple(self.timeline.time_to_x(t) for t in self.region)
        if band is not None:
            p.fillRect(QRectF(band[0], 0, band[1] - band[0], self.height()), QColor(173, 150, 245, 50))
        G.paint(p, self.timeline, self.height(), self.guides)
        x = self.timeline.time_to_x(self._playhead)
        p.setPen(QPen(theme.PLAYHEAD, 1.5))
        p.drawLine(QPointF(x, 0), QPointF(x, self.height()))

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._peaks is not None:
            self._press_x = event.position().x()
            self._drag_x = None
            self.seekRequested.emit(max(0.0, self.timeline.x_to_time(self._press_x)))

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.buttons() & Qt.MouseButton.LeftButton and self._press_x is not None:
            x = event.position().x()
            if self._drag_x is not None or abs(x - self._press_x) >= DRAG_SELECT_PX:
                self._drag_x = x
                self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._press_x is not None:
            if self._drag_x is not None:
                a, b = sorted((self.timeline.x_to_time(self._press_x), self.timeline.x_to_time(self._drag_x)))
                self.regionSelected.emit(max(0.0, a), max(0.0, b))
            self._press_x = self._drag_x = None
            self.update()

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        delta = event.angleDelta().y() or event.angleDelta().x()
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.timeline.zoomRequested.emit(1.25 if delta > 0 else 0.8, self.timeline.x_to_time(event.position().x()))
        else:
            self.timeline.scrollRequested.emit(-float(delta))
        event.accept()
