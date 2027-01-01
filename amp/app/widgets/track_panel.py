"""좌측 프로젝트·트랙 패널 (명세 6.2).

프로젝트 정보(이름·원본 저장 방식·원본 상태)와 Original / Vocals / Instrumental 트랙 세 줄을 보여 준다.
트랙마다 솔로(개별 재생)·음소거·음량·내보내기·파일 위치 열기·분리 상태가 있다.
v0.6.6: 분리한 악기 소리(드럼·베이스·기타·피아노·나머지)가 있으면 그 아래에 악기 트랙 줄을 보인다(악기 소리 컨트롤러가 관리).
"""

from __future__ import annotations

import re
import unicodedata

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from amp.app.theme import tokens as T
from amp.app.theme.icons import icon

TRACK_LABELS = {"original": "Original", "vocals": "Vocals", "instrumental": "Instrumental"}
TRACK_HINTS = {"original": "원본", "vocals": "보컬", "instrumental": "반주"}
# v0.6.6 악기 트랙 (재생기 트랙 이름 = inst_<악기>). 반주에 이미 들어 있는 소리라 기본은 음소거
INSTRUMENT_LABELS = {"inst_drums": "Drums", "inst_bass": "Bass", "inst_guitar": "Guitar", "inst_piano": "Piano",
                     "inst_other": "Other"}
INSTRUMENT_HINTS = {"inst_drums": "드럼", "inst_bass": "베이스", "inst_guitar": "기타", "inst_piano": "피아노",
                    "inst_other": "나머지"}
ROW_LABELS = {**TRACK_LABELS, **INSTRUMENT_LABELS}
ROW_HINTS = {**TRACK_HINTS, **INSTRUMENT_HINTS}


class _Swatch(QWidget):
    def __init__(self, color: str, parent=None) -> None:
        super().__init__(parent)
        self._color = QColor(color)
        self.setFixedSize(4, 34)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.fillRect(self.rect(), self._color)


def _tool(name: str, tip: str, checkable: bool = False) -> QToolButton:
    b = QToolButton()
    b.setIcon(icon(name, size=16))
    b.setIconSize(QSize(16, 16))
    b.setToolTip(tip)
    b.setCheckable(checkable)
    b.setAutoRaise(False)
    b.setFixedSize(28, 26)
    return b


def breakable(text: str) -> str:
    """빈칸 없이 긴 경로와 파일 이름에 보이지 않는 줄바꿈 자리를 넣는다. 구분 기호 뒤에 먼저 넣고, 그래도 긴 토막은 글자마다 넣는다."""
    def cut(m: re.Match) -> str:
        parts = re.findall(r"[^\\/_.\-]*[\\/_.\-]+|[^\\/_.\-]+", m[0])
        return "\u200b".join(p if len(p) <= 12 else "".join(c if unicodedata.category(c)[0] == "M" else "\u200b" + c for c in p) for p in parts)
    return re.sub(r"\S{13,}", cut, unicodedata.normalize("NFC", text))  # macOS에서 온 이름은 자모가 나뉘어 있다


class PathLabel(QLabel):
    """긴 경로가 들어와도 패널보다 넓어지지 않는 글. Windows 경로는 \\에서 줄이 바뀌지 않아, 패널 내용이 밀리고 단추가 잘렸다."""

    def __init__(self, text: str = "") -> None:
        super().__init__()
        self.setWordWrap(True)
        self.setText(text)

    def setText(self, text: str) -> None:  # noqa: N802
        self._text = text
        super().setText(breakable(text))

    def text(self) -> str:
        return self._text


class TrackRow(QFrame):
    soloToggled = Signal(str, bool)
    muteToggled = Signal(str, bool)
    volumeChanged = Signal(str, float)
    exportRequested = Signal(str)
    revealRequested = Signal(str)
    selected = Signal(str)

    def __init__(self, name: str, parent=None) -> None:
        super().__init__(parent)
        self.name = name
        self.setObjectName("trackRow")
        self.setProperty("selected", False)
        self.setProperty("available", True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        title = QLabel(ROW_LABELS[name])
        title.setObjectName("panelTitle")
        self.info = PathLabel()
        self.info.setProperty("role", "secondary")
        self.status = QLabel()
        self.status.setProperty("role", "secondary")

        self.solo = _tool("headphones", f"{ROW_HINTS[name]}만 듣기 (솔로)", checkable=True)
        self.mute = _tool("volume-x", "음소거" + (" (악기 트랙은 반주에 이미 들어 있어 처음에는 음소거)"
                                                  if name in INSTRUMENT_LABELS else ""), checkable=True)
        self.export = _tool("download", f"{ROW_HINTS[name]} 내보내기 (WAV/MP3)")
        self.reveal = _tool("folder-open", "파일 위치 열기")
        self.volume = QSlider(Qt.Orientation.Horizontal)
        self.volume.setRange(0, 150)
        self.volume.setValue(100)
        self.volume.setToolTip("음량 100%")
        self.volume.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        self.solo.toggled.connect(lambda on: self.soloToggled.emit(self.name, on))
        self.mute.toggled.connect(lambda on: self.muteToggled.emit(self.name, on))
        self.volume.valueChanged.connect(self._on_volume)
        self.export.clicked.connect(lambda: self.exportRequested.emit(self.name))
        self.reveal.clicked.connect(lambda: self.revealRequested.emit(self.name))

        head = QHBoxLayout()
        head.setSpacing(6)
        head.addWidget(title)
        head.addStretch(1)
        head.addWidget(self.status)
        controls = QHBoxLayout()
        controls.setSpacing(4)
        for w in (self.solo, self.mute):
            controls.addWidget(w)
        controls.addWidget(self.volume, 1)
        for w in (self.export, self.reveal):
            controls.addWidget(w)
        body = QVBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(4)
        body.addLayout(head)
        body.addWidget(self.info)
        body.addLayout(controls)
        outer = QHBoxLayout(self)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(8)
        outer.addWidget(_Swatch(T.TRACK_COLORS.get(name, T.TEXT_2)))
        outer.addLayout(body, 1)

    def _on_volume(self, v: int) -> None:
        self.volume.setToolTip(f"음량 {v}%")
        self.volumeChanged.emit(self.name, v / 100.0)

    def set_available(self, available: bool, info: str, status: str, state: str) -> None:
        """state: ok / warn / error / muted (상태는 색과 함께 문구로도 보여 준다)."""
        self.setProperty("available", available)
        for w in (self.solo, self.mute, self.volume, self.export):
            w.setEnabled(available)
        self.reveal.setEnabled(available)
        self.info.setText(info)
        self.setToolTip(info)
        self.status.setText(status)
        self.status.setProperty("state", state)
        self._repolish()

    def set_selected(self, selected: bool) -> None:
        self.setProperty("selected", selected)
        self._repolish()

    def set_compact(self, on: bool) -> None:
        """낮은 창: 파일 이름과 길이는 말풍선으로 옮겨 세 줄이 함께 보이게 한다 (v0.9.0)."""
        self.info.setVisible(not on)
        self.layout().setContentsMargins(8, *((4, 8, 4) if on else (8, 8, 8)))

    def set_controls(self, solo: bool, mute: bool, gain: float) -> None:
        for w, v in ((self.solo, solo), (self.mute, mute)):
            w.blockSignals(True)
            w.setChecked(v)
            w.blockSignals(False)
        self.volume.blockSignals(True)
        self.volume.setValue(int(round(gain * 100)))
        self.volume.blockSignals(False)

    def _repolish(self) -> None:
        for w in (self, self.status, self.info):
            w.style().unpolish(w)
            w.style().polish(w)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.property("available"):
            self.selected.emit(self.name)
        super().mousePressEvent(event)


def _group_mute(tip: str) -> QToolButton:
    b = QToolButton()
    b.setText(" 음소거")
    b.setIcon(icon("volume-x", size=14))
    b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
    b.setCheckable(True)
    b.setToolTip(tip)
    return b


class TrackPanel(QWidget):
    # v0.6.7 묶음 음소거: "all"(전부) / "main"(원본·보컬·반주) / "inst"(악기). 켜면 그 묶음이 들리지 않고, 끄면 전 상태로
    groupMuteToggled = Signal(str, bool)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("panel")
        self.setMinimumWidth(240)
        self.project_name = PathLabel("프로젝트 없음")
        self.project_name.setObjectName("panelTitle")
        self.project_info = PathLabel("오디오를 열면 프로젝트 폴더가 만들어집니다.")
        self.project_info.setProperty("role", "secondary")
        self.original_state = QLabel()
        self.original_state.setWordWrap(True)
        self.open_folder = QToolButton()
        self.open_folder.setText(" 폴더 열기")
        self.open_folder.setIcon(icon("folder-open", size=16))
        self.open_folder.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.relink = QToolButton()
        self.relink.setText(" 원본 다시 연결")
        self.relink.setIcon(icon("link", size=16))
        self.relink.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.relink.hide()

        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)
        header = QLabel("프로젝트")
        header.setProperty("role", "secondary")
        top = QHBoxLayout()  # v0.9.0: 폴더 단추를 제목 줄로 올려 트랙이 보일 자리를 넓힌다
        top.addWidget(header)
        top.addStretch(1)
        top.addWidget(self.open_folder)
        lay.addLayout(top)
        lay.addWidget(self.project_name)
        lay.addWidget(self.project_info)
        lay.addWidget(self.original_state)
        lay.addWidget(self.relink, 0, Qt.AlignmentFlag.AlignLeft)
        self._guide_at = lay.count()
        tracks_title = QLabel("트랙")
        tracks_title.setProperty("role", "secondary")
        self.mute_all = _group_mute("모든 트랙 음소거 (솔로도 끔). 다시 누르면 전 상태로 돌아갑니다")
        self.mute_all.setText(" 전부 음소거")
        head = QHBoxLayout()
        head.addWidget(tracks_title)
        head.addStretch(1)
        head.addWidget(self.mute_all)
        lay.addLayout(head)
        # 트랙 줄은 스크롤 영역에 둔다 (악기 트랙까지 여덟 줄이면 창 높이를 넘을 수 있다)
        holder = QWidget()
        holder.setObjectName("panel")  # 스크롤 안쪽은 창 바탕색으로 칠해진다. 이름을 주어 패널과 같은 색이 되게 한다
        rows_lay = QVBoxLayout(holder)
        rows_lay.setContentsMargins(0, 0, 0, 0)
        rows_lay.setSpacing(8)
        main_title = QLabel("원본·분리 트랙")
        main_title.setProperty("role", "secondary")
        self.mute_main = _group_mute("Original·Vocals·Instrumental 음소거 (솔로도 끔). 다시 누르면 전 상태로")
        main_head = QHBoxLayout()
        main_head.addWidget(main_title)
        main_head.addStretch(1)
        main_head.addWidget(self.mute_main)
        rows_lay.addLayout(main_head)
        self.rows = {name: TrackRow(name) for name in TRACK_LABELS}
        for row in self.rows.values():
            rows_lay.addWidget(row)
            row.selected.connect(self.select)
        self.inst_title = QWidget()
        inst_head = QHBoxLayout(self.inst_title)
        inst_head.setContentsMargins(0, 4, 0, 0)
        inst_label = QLabel("악기 (반주에 이미 들어 있어 처음에는 음소거)")
        inst_label.setProperty("role", "secondary")
        inst_label.setWordWrap(True)
        self.mute_inst = _group_mute("악기 트랙 음소거 (솔로도 끔). 다시 누르면 전 상태로")
        inst_head.addWidget(inst_label, 1)
        inst_head.addWidget(self.mute_inst)
        rows_lay.addWidget(self.inst_title)
        self.overlap_note = QLabel("")  # v0.7.0 반주·원본과 악기 트랙이 함께 들릴 때 안내 (믹서는 바꾸지 않음)
        self.overlap_note.setProperty("role", "warning")
        self.overlap_note.setWordWrap(True)
        self.overlap_note.hide()
        rows_lay.addWidget(self.overlap_note)
        self.inst_rows = {name: TrackRow(name) for name in INSTRUMENT_LABELS}
        for row in self.inst_rows.values():
            rows_lay.addWidget(row)
            row.selected.connect(self.select)
        rows_lay.addStretch(1)
        self._rows_lay = rows_lay
        for group, b in (("all", self.mute_all), ("main", self.mute_main), ("inst", self.mute_inst)):
            b.toggled.connect(lambda on, g=group: self.groupMuteToggled.emit(g, on))
        self.set_instruments(())
        scroll = QScrollArea()
        scroll.setWidget(holder)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        lay.addWidget(scroll, 1)
        self.selected_track = "original"
        self.select("original")

    COMPACT = 620  # 이보다 낮으면 트랙 줄과 프로젝트 정보를 줄인다

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        short = self.height() < self.COMPACT
        if short != getattr(self, "_short", False):
            self._short = short
            self.project_info.setVisible(not short)
            self.project_name.setToolTip(self.project_info.text() if short else "")
            for row in (*self.rows.values(), *self.inst_rows.values()):
                row.set_compact(short)

    def add_guide(self, widget: QWidget) -> None:
        """프로젝트 정보와 트랙 사이에 안내 상자를 넣는다 (v0.9.0)."""
        self.layout().insertWidget(self._guide_at, widget)

    def add_section(self, widget: QWidget) -> None:
        """트랙 줄 아래에 다른 목록을 붙인다 (v0.7.4 화음 성부)."""
        self._rows_lay.insertWidget(self._rows_lay.count() - 1, widget)

    def select(self, name: str) -> None:
        self.selected_track = name
        for n, row in {**self.rows, **self.inst_rows}.items():
            row.set_selected(n == name)

    def group_rows(self, group: str) -> dict:
        """묶음에 든 줄 중 지금 쓸 수 있는 것 (보이고 오디오가 있는 줄)."""
        rows = {"main": self.rows, "inst": self.inst_rows, "all": {**self.rows, **self.inst_rows}}[group]
        return {n: r for n, r in rows.items() if not r.isHidden() and r.property("available")}

    def set_group_checked(self, group: str, on: bool) -> None:
        b = {"all": self.mute_all, "main": self.mute_main, "inst": self.mute_inst}[group]
        if b.isChecked() != on:
            b.blockSignals(True)
            b.setChecked(on)
            b.blockSignals(False)

    def set_overlap_notice(self, text: str) -> None:
        self.overlap_note.setText(text)
        self.overlap_note.setVisible(bool(text))

    def set_instruments(self, names) -> None:
        """보일 악기 트랙 (재생기 트랙 이름). 분리한 악기만 보인다."""
        names = set(names)
        for n, row in self.inst_rows.items():
            row.setVisible(n in names)
        self.inst_title.setVisible(bool(names))
