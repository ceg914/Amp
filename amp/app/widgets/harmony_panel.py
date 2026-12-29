"""화음 화면의 패널 (v0.7.4): 왼쪽 성부 목록, 오른쪽 '화음' 탭의 네 쪽(구간 분석·성부·음정·비교·가사).

위젯은 값을 보여 주고 신호만 보낸다. 상태를 바꾸는 일은 HarmonyController가 한다.
"""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QMouseEvent, QPainter, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QFrame, QGridLayout, QGroupBox, QHBoxLayout,
                               QHeaderView, QLabel, QMenu, QPlainTextEdit, QPushButton, QScrollArea, QSizePolicy, QSlider, QSpinBox, QTableWidget, QTableWidgetItem,
                               QToolButton, QVBoxLayout, QWidget)

from amp.app import theme
from amp.app.theme.icons import icon
from amp.app.widgets.rows import pick_row
from amp.audio import voice_guide as VG
from amp.engine.harmony import backends as BK
from amp.engine.harmony import cautions as CA
from amp.engine.harmony import state as ST
from amp.engine.harmony.analysis import HarmonySettings
from amp.engine.harmony.m0tet import DEVICES
from amp.lyrics import guard, pronunciation, raw

SENSITIVITY = {"low": "낮음 (약한 성부를 덜 찾음)", "normal": "보통", "high": "높음 (약한 성부도 찾음, 잘못 찾는 음이 늘 수 있음)"}
STRENGTH = {"weak": "약함 (자주 끊음)", "normal": "보통", "strong": "강함 (빈틈을 넘어 잇기)"}
LISTEN = {"with": "원곡과 함께", "only": "가이드만"}
PREV_DIFF, NEXT_DIFF, END_DIFF = "Alt+PgUp", "Alt+PgDown", "Alt+End"
MARK_BUTTONS = ((ST.CONFIRMED, "✓ 확정", "자동 추정이 맞다고 정합니다. 다시 분석해도 바뀌지 않습니다."),
                (ST.IGNORED, "– 무시", "검토 목록에서 뺍니다. 음표는 그대로 씁니다."),
                (ST.EXCLUDED, "× 제외", "내보내기와 가이드 소리에서 뺍니다. 음표는 남습니다."),
                (ST.REDO, "↻ 재분석 필요", "나중에 다시 분석할 음으로 표시합니다. 다시 분석하면 바뀔 수 있습니다."),
                (None, "표시 지우기", ""))


def hint(text: str = "") -> QLabel:
    lab = QLabel(text)
    lab.setProperty("role", "secondary")
    lab.setWordWrap(True)
    return lab


def warn_label() -> QLabel:
    lab = QLabel("")
    lab.setProperty("role", "warning")
    lab.setWordWrap(True)
    lab.hide()
    return lab


def set_warning(lab: QLabel, text: str) -> None:
    lab.setText(text)
    lab.setVisible(bool(text))


def button(text: str, tip: str = "", primary: bool = False) -> QPushButton:
    b = QPushButton(text)
    if tip:
        b.setToolTip(tip)
    if primary:
        b.setProperty("primary", True)
    return b


def swatch(color: str, size: int = 12) -> QIcon:
    pm = QPixmap(size, size)
    pm.fill(QColor(color))
    return QIcon(pm)


def table(headers: tuple[str, ...], stretch: int = -1) -> QTableWidget:
    t = QTableWidget(0, len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    t.verticalHeader().setVisible(False)
    t.horizontalHeader().setSectionResizeMode(stretch if stretch >= 0 else len(headers) - 1, QHeaderView.ResizeMode.Stretch)
    t.setWordWrap(False)
    return t


def fill(t: QTableWidget, rows: list[tuple], data: list | None = None) -> None:
    """표를 채운다. 채우는 동안 열 너비를 다시 재지 않는다 (행이 많을 때 멈추지 않게)."""
    t.blockSignals(True)
    t.setUpdatesEnabled(False)
    t.setRowCount(len(rows))
    for r, row in enumerate(rows):
        for c, v in enumerate(row):
            cell = QTableWidgetItem(str(v))
            cell.setToolTip(str(v))
            if c == 0 and data is not None:
                cell.setData(Qt.ItemDataRole.UserRole, data[r])
            t.setItem(r, c, cell)
    t.setUpdatesEnabled(True)
    t.blockSignals(False)
    for c in range(t.columnCount()):
        if t.horizontalHeader().sectionResizeMode(c) is not QHeaderView.ResizeMode.Stretch:
            t.resizeColumnToContents(c)


def row_data(t: QTableWidget):
    it = t.item(t.currentRow(), 0)
    return it.data(Qt.ItemDataRole.UserRole) if it is not None else None


def fmt_time(t: float) -> str:
    m, s = divmod(max(0.0, float(t)), 60)
    return f"{int(m)}:{s:05.2f}"


# --- 왼쪽: 성부 목록 ------------------------------------------------------------------------


class _Bar(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.color = QColor(theme.ACCENT)
        self.setFixedWidth(4)

    def paintEvent(self, _event) -> None:  # noqa: N802
        QPainter(self).fillRect(self.rect(), self.color)


def _tool(name: str, tip: str) -> QToolButton:
    b = QToolButton()
    b.setIcon(icon(name, size=15))
    b.setIconSize(QSize(15, 15))
    b.setToolTip(tip)
    b.setCheckable(True)
    b.setFixedSize(26, 24)
    return b


class VoiceRow(QFrame):
    changed = Signal(str, dict)  # 성부 id, 바뀐 필드
    chosen = Signal(str)
    colorRequested = Signal(str)

    def __init__(self, vid: str, parent=None) -> None:
        super().__init__(parent)
        self.vid = vid
        self.setObjectName("trackRow")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.bar = _Bar()
        self.title = QLabel()
        self.title.setObjectName("panelTitle")
        self.info = QLabel()
        self.info.setProperty("role", "secondary")
        self.color = QToolButton()
        self.color.setFixedSize(26, 24)
        self.color.setToolTip("성부 색 바꾸기")
        self.eye = _tool("eye", "피아노 롤에 보이기")
        self.lock = _tool("lock", "편집 잠금: 이 성부의 음표를 고치지 못하게 하고, 다시 분석해도 바꾸지 않습니다")
        self.solo = _tool("headphones", "가이드에서 이 성부만 듣기 (솔로). 합성 가이드 소리에만 적용됩니다")
        self.mute = _tool("volume-x", "가이드에서 이 성부 끄기 (음소거). 합성 가이드 소리에만 적용됩니다")
        self.gain = QSlider(Qt.Orientation.Horizontal)
        self.gain.setRange(-36, int(ST.MAX_GAIN_DB))
        head = QHBoxLayout()
        head.addWidget(self.title, 1)
        head.addWidget(self.info)
        ctl = QHBoxLayout()
        ctl.setSpacing(4)
        for w in (self.color, self.eye, self.lock, self.solo, self.mute):
            ctl.addWidget(w)
        ctl.addWidget(self.gain, 1)
        body = QVBoxLayout()
        body.setSpacing(4)
        body.addLayout(head)
        body.addLayout(ctl)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(8, 6, 8, 6)
        lay.addWidget(self.bar)
        lay.addLayout(body, 1)
        self.eye.toggled.connect(lambda on: self.changed.emit(self.vid, {"visible": on}))
        self.lock.toggled.connect(lambda on: self.changed.emit(self.vid, {"locked": on}))
        self.solo.toggled.connect(lambda on: self.changed.emit(self.vid, {"solo": on}))
        self.mute.toggled.connect(lambda on: self.changed.emit(self.vid, {"mute": on}))
        self.gain.valueChanged.connect(self._gain)
        self.color.clicked.connect(lambda: self.colorRequested.emit(self.vid))

    def _gain(self, v: int) -> None:
        self.gain.setToolTip(f"가이드 음량 {v:+d} dB")
        self.changed.emit(self.vid, {"gain_db": float(v)})

    def set_voice(self, v: ST.Voice, color: str, active: bool, doubtful: int) -> None:
        self.title.setText(v.name)
        self.info.setText(f"음표 {len(v.notes)}" + (f" · 검토 {doubtful}" if doubtful else ""))
        self.bar.color = QColor(color)
        self.bar.update()
        self.color.setIcon(swatch(color, 14))
        for b, on in ((self.eye, v.visible), (self.lock, v.locked), (self.solo, v.solo), (self.mute, v.mute)):
            b.blockSignals(True)
            b.setChecked(on)
            b.blockSignals(False)
        self.eye.setIcon(icon("eye" if v.visible else "eye-off", size=15))
        self.gain.blockSignals(True)
        self.gain.setValue(int(round(v.gain_db)))
        self.gain.setToolTip(f"가이드 음량 {v.gain_db:+.0f} dB")
        self.gain.blockSignals(False)
        if self.property("selected") != active:
            self.setProperty("selected", active)
            self.style().unpolish(self)
            self.style().polish(self)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.chosen.emit(self.vid)
        super().mousePressEvent(event)


class VoiceList(QWidget):
    """왼쪽 트랙 패널 아래의 성부 목록."""

    voiceChanged = Signal(str, dict)
    voiceChosen = Signal(str)
    colorRequested = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.title = QLabel("화음 성부")
        self.title.setProperty("role", "secondary")
        self.title.setWordWrap(True)
        self.rows: dict[str, VoiceRow] = {}
        self._lay = QVBoxLayout(self)
        self._lay.setContentsMargins(0, 8, 0, 0)
        self._lay.setSpacing(6)
        self._lay.addWidget(self.title)

    def set_region(self, region: ST.HarmonyRegion | None, active: str, doubtful: dict[str, int]) -> None:
        self.setVisible(region is not None)
        voices = region.voices if region is not None else ()
        ids = [v.voice_id for v in voices]
        if ids != list(self.rows):
            for r in self.rows.values():
                self._lay.removeWidget(r)
                r.hide()
                r.deleteLater()
            self.rows = {}
            for vid in ids:
                r = self.rows[vid] = VoiceRow(vid, self)
                r.changed.connect(self.voiceChanged.emit)
                r.chosen.connect(self.voiceChosen.emit)
                r.colorRequested.connect(self.colorRequested.emit)
                self._lay.addWidget(r)
        if region is not None:
            self.title.setText(f"화음 성부 · {region.name} (소리 단추는 합성 가이드에 적용)")
        for v in voices:
            self.rows[v.voice_id].set_voice(v, region.color(v.voice_id), v.voice_id == active, doubtful.get(v.voice_id, 0))


# --- 오른쪽: 구간 분석 ----------------------------------------------------------------------


def _page(*widgets) -> tuple[QWidget, QVBoxLayout]:
    """스크롤되는 쪽 하나."""
    outer, inner = QWidget(), QWidget()
    lay = QVBoxLayout(inner)
    lay.setContentsMargins(10, 10, 10, 10)
    lay.setSpacing(8)
    sc = QScrollArea()
    sc.setWidget(inner)
    sc.setWidgetResizable(True)
    sc.setFrameShape(QFrame.Shape.NoFrame)
    sc.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    ol = QVBoxLayout(outer)
    ol.setContentsMargins(0, 0, 0, 0)
    ol.addWidget(sc)
    return outer, lay


class AnalyzePage(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        page, lay = _page()
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.addWidget(page)
        lay.addWidget(hint("고른 구간만 여러 성부로 나눠 채보합니다. 보컬을 다시 분리하지 않습니다. 성부 번호는 표시용이며, 가수가 몇 명인지·누구인지는 "
                           "판정하지 않습니다."))
        self.region = QComboBox()
        self.region.setToolTip("분석해 둔 화음 구간")
        self.delete_region = button("구간 삭제…")
        r = QHBoxLayout()
        r.addWidget(self.region, 1)
        r.addWidget(self.delete_region)
        lay.addLayout(r)
        self.edit = button("성부 피아노 롤 열기 (Ctrl+Shift+V)")
        self.edit.setCheckable(True)
        lay.addWidget(self.edit)
        self.stale = warn_label()
        lay.addWidget(self.stale)

        box = QGroupBox("분석할 구간")
        g = QGridLayout(box)
        self.start, self.end = self._spin(), self._spin()
        self.use_loop = button("반복 구간", "켜 둔 반복 구간(파형에서 끌어서 정한 구간)의 시간을 넣습니다")
        self.use_notes = button("고른 음표", "피아노 롤에서 고른 음표의 처음과 끝을 넣습니다")
        self.use_region = button("이 구간 전체", "지금 화음 구간의 처음과 끝을 넣습니다")
        g.addWidget(QLabel("시작"), 0, 0)
        g.addWidget(self.start, 0, 1)
        g.addWidget(QLabel("끝"), 0, 2)
        g.addWidget(self.end, 0, 3)
        rr = QHBoxLayout()
        for b in (self.use_loop, self.use_notes, self.use_region):
            rr.addWidget(b)
        g.addLayout(rr, 1, 0, 1, 4)
        self.source = hint("")
        g.addWidget(self.source, 2, 0, 1, 4)
        self.no_vocals = warn_label()
        g.addWidget(self.no_vocals, 3, 0, 1, 4)
        lay.addWidget(box)

        box = QGroupBox("설정")
        f = QFormLayout(box)
        self.backend = QComboBox()
        self._shown = ""
        self.ready: tuple[str, ...] = ()  # 폴더와 패키지까지 확인된 모델 (set_model_state)
        for b in BK.BACKENDS.values():
            self.backend.addItem(b.name, b.backend_id)
        self.count = QComboBox()
        self.count.addItem("자동", None)
        for n in (2, 3, 4, 5):
            self.count.addItem(f"{n}성부", n)
        self.count.setToolTip("성부 수를 알면 정해 주세요. 정해도 들리지 않는 음을 만들어 넣지는 않습니다.")
        self.max_voices = QSpinBox()
        self.max_voices.setRange(1, 5)
        self.sensitivity, self.strength, self.device = QComboBox(), QComboBox(), QComboBox()
        for c, items in ((self.sensitivity, SENSITIVITY), (self.strength, STRENGTH)):
            for k, label in items.items():
                c.addItem(label, k)
        for k, label in DEVICES.items():
            self.device.addItem(label, k)
        for label, w in (("분석 방식", self.backend), ("성부 수", self.count), ("최대 성부", self.max_voices), ("민감도", self.sensitivity),
                         ("추적 강도", self.strength), ("장치", self.device)):
            f.addRow(label, w)
        self.backend_note = hint("")
        f.addRow(self.backend_note)
        self.limits = hint("한계: " + CA.LIMITS)
        f.addRow(self.limits)
        self.model_state = hint("")  # 지금 고른 방식의 준비 상태와, 고를 수 없는 모델의 이유 (set_model_state)
        f.addRow("모델 상태", self.model_state)
        self.model_settings = button("모델 설정 열기…", "모델 관리 창에서 받아 둔 모델 폴더를 정하거나 상태를 확인합니다. 이 프로그램이 모델을 내려받지는 않습니다")
        f.addRow("", self.model_settings)
        lay.addWidget(box)

        self.run_new = button("새 구간으로 분석", "고른 구간을 새 화음 구간으로 만듭니다", primary=True)
        self.run_again = button("이 구간 다시 분석…", "결과를 바로 덮어쓰지 않고, 어떻게 반영할지 먼저 묻습니다")
        self.force = QCheckBox("저장해 둔 결과를 쓰지 않고 다시 계산")
        r = QHBoxLayout()
        r.addWidget(self.run_new)
        r.addWidget(self.run_again)
        lay.addLayout(r)
        self.compare_same = button("같은 구간 비교", "이 화음 구간 전체를 위에서 고른 분석 방식으로 다시 분석해 따로 보관하고, 작업본의 바탕이 된 결과와 견줍니다. 작업본은 바뀌지 않습니다")
        lay.addWidget(self.compare_same)
        lay.addWidget(self.force)
        self.status = hint("")
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(self.status)

        box = QGroupBox("보관한 자동 결과")
        v = QVBoxLayout(box)
        self.results = QComboBox()
        self.apply_result = button("작업본에 반영…", "고른 결과를 작업본에 넣습니다. 방식을 고르고 바뀌는 내용을 먼저 봅니다")
        self.result_info = hint("")
        self.result_info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        v.addWidget(self.results)
        v.addWidget(self.apply_result)
        self.check_links = button("성부 연결 검사", "작업본의 바탕이 된 결과에서 두 성부가 뒤바뀌었을 수 있는 자리를 찾아 검토 목록에 올립니다. 다시 분석하지 않고, 음표도 바꾸지 않습니다")
        v.addWidget(self.check_links)
        self.link_info = hint("")
        v.addWidget(self.link_info)
        v.addWidget(self.result_info)
        lay.addWidget(box)
        lay.addStretch(1)
        self.backend.currentIndexChanged.connect(self._sync)
        self.count.currentIndexChanged.connect(self._sync)
        self.set_settings(HarmonySettings())
        self.set_model_state({})

    @staticmethod
    def _spin() -> QDoubleSpinBox:
        s = QDoubleSpinBox()
        s.setRange(0.0, 99999.0)
        s.setDecimals(2)
        s.setSingleStep(0.1)
        s.setSuffix(" s")
        s.setFont(theme.mono_font())
        return s

    def _sync(self, *_a) -> None:
        """백엔드가 받지 않는 설정은 끄고 이유를 말풍선에 적는다."""
        b = BK.BACKENDS[self.backend.currentData()]
        for w, name in ((self.count, "expected_voices"), (self.max_voices, "max_voices"), (self.sensitivity, "sensitivity"), (self.strength, "strength"),
                        (self.device, "device")):
            why = b.why_disabled(name)
            w.setEnabled(not why)
            w.setProperty("why", why)
            if name != "expected_voices":
                w.setToolTip(why)
        if "device" not in b.settings:
            self.device.setCurrentIndex(self.device.findData("cpu"))
        elif self._shown != b.backend_id:
            self.device.setCurrentIndex(self.device.findData("auto"))
        self._shown = b.backend_id
        self.limits.setText("한계: " + (CA.LIMITS if b.usable else CA.MODEL_LIMITS))
        for i in range(self.count.count()):
            n = self.count.itemData(i)
            self.count.model().item(i).setEnabled(("auto_count" in b.settings) if n is None else n <= b.max_voices)
        if not self.count.model().item(self.count.currentIndex()).isEnabled():
            self.count.setCurrentIndex(self.count.findData(2))
        self.max_voices.setMaximum(b.max_voices)
        if self.count.currentData() is not None:
            self.max_voices.setEnabled(False)
            self.max_voices.setToolTip("성부 수를 정했으면 최대 성부는 쓰지 않습니다.")
        feats = " · ".join(BK.FEATURE_LABELS[k] for k in b.features)
        lacks = [BK.FEATURE_LABELS[k] for k in ("voice_slots", "confidence") if k not in b.features]
        lic = f"라이선스: 코드 {b.code_license}" + (f", 가중치 {b.weights_license}" if b.weights_license else ", 가중치 없음")
        off = [w.property("why") for w in (self.sensitivity, self.strength, self.device) if w.property("why")]
        self.backend_note.setText("\n".join(x for x in (f"하는 일: {feats}", "없는 것: " + " · ".join(lacks) if lacks else "", b.note, lic, *off) if x))

    def run_options(self) -> dict:
        """결과에 남는 설정이 아니라 이번 실행에만 쓰는 선택. 장치는 고를 수 있는 방식(M0TET)에만 넘긴다."""
        return {"device": self.device.currentData()} if "device" in BK.BACKENDS[self.backend.currentData()].settings else {}

    def settings(self) -> HarmonySettings:
        n = self.count.currentData()
        return HarmonySettings(self.backend.currentData(), n, max(self.max_voices.value(), n or 1), self.sensitivity.currentData(),
                               self.strength.currentData()).normalized()

    def set_settings(self, s: HarmonySettings) -> None:
        if s.backend in BK.BACKENDS and BK.BACKENDS[s.backend].ready(self.ready):
            self.backend.setCurrentIndex(self.backend.findData(s.backend))
        self.max_voices.setValue(s.max_voices)
        self.count.setCurrentIndex(max(0, self.count.findData(s.expected_voices)))
        self.sensitivity.setCurrentIndex(max(0, self.sensitivity.findData(s.sensitivity)))
        self.strength.setCurrentIndex(max(0, self.strength.findData(s.strength)))
        self._sync()

    def set_model_state(self, reasons: dict[str, str], ready=()) -> None:
        """reasons: 모델 파일이 필요한 방식의 id → 지금 상태의 설명. ready: 실행할 수 있는 방식의 id. 나머지는 고를 수 없게 한다."""
        self.ready = tuple(ready)
        lines = ["✓ 내장 방식은 모델 파일 없이 바로 쓸 수 있습니다."]
        for b in BK.BACKENDS.values():
            if not b.usable:
                ok, why = b.ready(self.ready), reasons.get(b.backend_id) or b.note
                lines.append(f"{'✓' if ok else '✕'} {b.name}: {'실행할 수 있음' if ok else '미연결'}. {why} 코드 {b.code_license}, 가중치 {b.weights_license}.")
                i = self.backend.findData(b.backend_id)
                self.backend.setItemText(i, b.name + ("" if ok else f" — {BK.STATE_LABELS[b.state]}"))
                self.backend.model().item(i).setEnabled(ok)
                self.backend.setItemData(i, why, Qt.ItemDataRole.ToolTipRole)
        self.model_state.setText("\n".join(lines))

    def span(self) -> tuple[float, float]:
        return self.start.value(), self.end.value()

    def set_span(self, a: float, b: float) -> None:
        self.start.setValue(a)
        self.end.setValue(b)


# --- 오른쪽: 성부 --------------------------------------------------------------------------


class VoicesPage(QWidget):
    actionRequested = Signal(str)  # add / rename / delete / split / move / merge / swap
    markRequested = Signal(object)  # ST.MARKS 또는 None
    guideChanged = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        page, lay = _page()
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.addWidget(page)
        box = QGroupBox("고른 음표")
        v = QVBoxLayout(box)
        self.note_info = hint("음표를 고르면 상태와 이유를 보여 줍니다.")
        self.note_info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        v.addWidget(self.note_info)
        g = QGridLayout()
        self.marks = {}
        for i, (key, text, tip) in enumerate(MARK_BUTTONS):
            b = self.marks[key] = button(text, tip)
            b.clicked.connect(lambda _c=False, k=key: self.markRequested.emit(k))
            g.addWidget(b, i // 3, i % 3)
        v.addLayout(g)
        self.target = QComboBox()
        r = QHBoxLayout()
        r.addWidget(self.target, 1)
        self.buttons = {}
        r.addWidget(self._act("move", "로 옮기기", "고른 음표를 이 성부로 옮깁니다. 피치와, 음표가 모두 옮겨지는 어절의 가사도 함께 옮깁니다"))
        v.addLayout(r)
        v.addWidget(self._act("split", "새 성부로 나누기", "고른 음표를 새 성부로 뗍니다"))
        lay.addWidget(box)

        box = QGroupBox("성부 관리")
        g = QGridLayout(box)
        for i, (key, text, tip) in enumerate((
                ("add", "빈 성부 추가", ""), ("rename", "이름 바꾸기…", ""), ("delete", "성부 삭제…", "이 성부의 음표·가사가 작업본에서 빠집니다. 실행 취소할 수 있습니다"),
                ("merge", "다른 성부와 합치기…", "겹침·중복을 먼저 보여 줍니다. 같은 음도 지우지 않습니다"),
                ("link", "다른 구간의 성부와 잇기…", "다른 화음 구간에서 고른 성부와 같은 이름·색을 씁니다. 음표는 합치지 않습니다"),
                ("swap", "구간에서 서로 바꾸기…", "반복 구간에서 두 성부의 음표·피치·가사를 바꿉니다"))):
            g.addWidget(self._act(key, text, tip), i // 2, i % 2)
        lay.addWidget(box)

        box = QGroupBox("가이드 소리")
        v = QVBoxLayout(box)
        note = QLabel(f"{VG.NOTICE}. 성부를 실제로 분리한 소리가 아닙니다.")
        note.setWordWrap(True)
        note.setProperty("role", "warning")
        v.addWidget(note)
        self.guide = QCheckBox("가이드 켜기 (재생할 때 함께 들림)")
        self.click = QCheckBox("박자 소리(메트로놈)도 넣기")
        self.click.setToolTip("화음 구간 안에서 프로젝트 템포의 박마다 짧은 소리를 냅니다")
        v.addWidget(self.guide)
        v.addWidget(self.click)
        f = QFormLayout()
        self.listen, self.timbre, self.mode = QComboBox(), QComboBox(), QComboBox()
        for c, items in ((self.listen, LISTEN), (self.timbre, VG.TIMBRES), (self.mode, VG.MODES)):
            for k, label in items.items():
                c.addItem(label, k)
        self.mode.setCurrentIndex(self.mode.findData("pitch"))
        f.addRow("듣기", self.listen)
        f.addRow("음색", self.timbre)
        f.addRow("높이", self.mode)
        v.addLayout(f)
        self.guide_status = hint("")
        v.addWidget(self.guide_status)
        lay.addWidget(box)
        lay.addStretch(1)
        for w in (self.guide, self.click):
            w.toggled.connect(lambda _on: self.guideChanged.emit())
        for w in (self.listen, self.timbre, self.mode):
            w.currentIndexChanged.connect(lambda _i: self.guideChanged.emit())

    def _act(self, key: str, text: str, tip: str) -> QPushButton:
        b = self.buttons[key] = button(text, tip)
        b.clicked.connect(lambda: self.actionRequested.emit(key))
        return b


# --- 오른쪽: 음정·비교 -----------------------------------------------------------------------


class IntervalPage(QWidget):
    changed = Signal()
    rowActivated = Signal(float, float)
    compareRequested = Signal()
    endRequested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        self.selected = hint("음표 두 개를 고르면 두 음의 간격을 보여 줍니다.")
        lay.addWidget(self.selected)
        r = QHBoxLayout()
        self.a, self.b = QComboBox(), QComboBox()
        r.addWidget(self.a, 1)
        r.addWidget(QLabel("↔"))
        r.addWidget(self.b, 1)
        lay.addLayout(r)
        self.segments = table(("시각", "음정", "센트", "길이", "상태"), stretch=1)
        lay.addWidget(self.segments, 2)
        self.dist = hint("")
        lay.addWidget(self.dist)
        lay.addWidget(hint("조성이나 화음 이름은 판정하지 않습니다."))
        box = QGroupBox("결과 A/B 비교")
        v = QVBoxLayout(box)
        r = QHBoxLayout()
        self.side_a, self.side_b = QComboBox(), QComboBox()
        r.addWidget(QLabel("A"))
        r.addWidget(self.side_a, 1)
        r.addWidget(QLabel("B"))
        r.addWidget(self.side_b, 1)
        v.addLayout(r)
        r = QHBoxLayout()
        self.compare = button("비교")
        self.overlay = QCheckBox("B를 피아노 롤에 점선으로 겹쳐 보기")
        r.addWidget(self.compare)
        r.addWidget(self.overlay, 1)
        v.addLayout(r)
        self.result = hint("")
        self.result.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        v.addWidget(self.result)
        self.stale = warn_label()
        v.addWidget(self.stale)
        r = QHBoxLayout()
        self.prev, self.next = button("◀ 이전 차이", f"앞 차이로 ({PREV_DIFF})"), button("다음 차이 ▶", f"다음 차이로 ({NEXT_DIFF})")
        self.both = QCheckBox("두 결과를 나란히 보기")
        self.both.setToolTip("가운데에 A와 B의 피아노 롤을 위아래로 보여 줍니다. 보기만 하고 고치지 않습니다")
        self.end = button("비교 끝내기", f"비교 표시를 지웁니다 ({END_DIFF}). 결과와 작업본은 그대로입니다")
        for x in (self.prev, self.next, self.end):
            r.addWidget(x)
        v.addLayout(r)
        v.addWidget(self.both)
        self.diffs = table(("시각", "길이", "차이", "성부"))
        v.addWidget(self.diffs, 1)
        self.detail = hint("")
        v.addWidget(self.detail)
        self.end.clicked.connect(self.endRequested.emit)
        self.prev.clicked.connect(lambda: self.step(-1))
        self.next.clicked.connect(lambda: self.step(1))
        lay.addWidget(box, 3)
        self.a.currentIndexChanged.connect(lambda _i: self.changed.emit())
        self.b.currentIndexChanged.connect(lambda _i: self.changed.emit())
        self.overlay.toggled.connect(lambda _o: self.compareRequested.emit())
        self.compare.clicked.connect(self.compareRequested.emit)
        for t in (self.segments, self.diffs):
            t.itemSelectionChanged.connect(lambda t=t: row_data(t) and self.rowActivated.emit(*row_data(t)[:2]))
        self.diffs.itemSelectionChanged.connect(lambda: self.detail.setText((row_data(self.diffs) or (0, 0, ""))[2]))
        self.set_running(False)

    def step(self, by: int) -> bool:
        """차이 목록에서 앞뒤로 옮긴다. 끝에서는 멈춘다."""
        n, now = self.diffs.rowCount(), self.diffs.currentRow()
        row = 0 if now < 0 and by > 0 else n - 1 if now < 0 else now + by
        if not 0 <= row < n:
            return False
        pick_row(self.diffs, row)
        self.diffs.scrollToItem(self.diffs.item(row, 0))
        return True

    def set_running(self, on: bool) -> None:
        for x in (self.prev, self.next, self.end, self.both, self.diffs):
            x.setEnabled(on)
        if not on:
            fill(self.diffs, [])
            self.result.setText("")
            self.detail.setText("")
            set_warning(self.stale, "")
            self.both.setChecked(False)


# --- 오른쪽: 가사 --------------------------------------------------------------------------


def editor_text(text: str) -> str:
    """글자 상자에 넣었다가 다시 읽은 모양 (줄바꿈은 모두 \\n, 붙임 공백은 보통 공백이 된다)."""
    return text.replace("\r\n", "\n").replace("\r", "\n").replace("\u2028", "\n").replace("\u2029", "\n").replace("\xa0", " ")


PAGE_ACTIONS = (  # (열쇠, 글, 설명). 열쇠는 가사 레인의 메뉴와 같은 명령이다
    ("link_sequential", "선택 음절 연결", "고른 음절을 피아노 롤에서 고른 음표에 잇습니다. 음절이 하나면 고른 음표 모두에, 여럿이면 앞에서부터 하나씩 잇습니다"),
    ("unlink", "연결 해제", "고른 음절의 음표 연결을 지웁니다. 글자와 시각은 그대로입니다"),
    ("mel_set", "멜리스마로 묶기", "음절 하나를 고른 음표 여러 개에 이어 한 음절로 늘여 부른 것으로 정합니다. 글자를 되풀이하지 않습니다"),
    ("split_at", "재발음 위치에서 나누기", "고른 음절이 앞 음절의 음표 중간에서 시작하면 그 자리에서 음표를 나눕니다"),
    ("pron", "발음 고치기…", "고른 음절의 소리를 직접 적습니다. 원문은 그대로입니다"),
    ("pron_confirm", "발음 고정", "지금 발음을 그대로 정합니다. 다시 계산해도 바뀌지 않습니다"),
    ("confirm", "연결 확정", "자동으로 이은 음표가 맞다고 정합니다"),
    ("times_from_notes", "음표 시간 가져오기", "이은 음표의 시작과 끝을 음절 시각으로 씁니다"),
    ("lock", "잠금", "글자·시각·발음·연결을 모두 잠급니다. 풀기 전에는 어떤 명령으로도 바뀌지 않습니다"),
    ("loop", "이 자리 반복", "고른 음절의 자리를 반복해서 듣습니다"))


PHONE_ACTIONS = (
    ("phone_measure", "음소 시각 재기", "고른 음절(고르지 않으면 모두)에서 자음에서 모음으로, 모음에서 받침으로 바뀌는 자리를 성부의 소리에서 잽니다. 자리가 뚜렷하지 않거나 자주 틀리는 유형은 비워 둡니다. 가사와 음절 시각은 바꾸지 않습니다"),
    ("phone_confirm", "음소 확정", "고른 음절의 음소 경계가 맞다고 정합니다. 다시 재도 바뀌지 않습니다"),
    ("phone_lock", "음소 잠금", "고른 음절의 음소 경계를 잠그거나 풉니다"),
    ("phone_restore", "잰 값으로", "직접 옮긴 음소 경계를 마지막에 잰 값으로 되돌립니다. 잠근 것은 그대로입니다"))


class LyricsPage(QWidget):
    applyRequested = Signal(str)
    copyRequested = Signal()
    copyVoiceRequested = Signal()
    actionRequested = Signal(str)
    syllablesSelected = Signal(list)
    pronunciationRequested = Signal(str)
    waveToggled = Signal(bool)
    phoneRequested = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        page, lay = _page()
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.addWidget(page)
        self.title = QLabel("성부를 고르세요")
        self.title.setObjectName("panelTitle")
        lay.addWidget(self.title)
        lay.addWidget(hint("성부마다 가사가 따로입니다. 직접 넣거나 복사하고, 소리에서 인식하려면 '가사 인식' 쪽을 쓰세요."))
        self.text = QPlainTextEdit()
        self.text.setPlaceholderText("이 성부의 가사")
        self.text.setFixedHeight(110)
        lay.addWidget(self.text)
        self.apply = button("적용", primary=True)
        lay.addWidget(self.apply)
        r = QHBoxLayout()
        self.copy_main = button("메인 가사에서 복사…", "이 구간에 걸친 메인 가사를 이 성부로 복사합니다. 복사한 뒤에는 서로 영향을 주지 않습니다")
        self.copy_voice = button("다른 성부에서 복사…", "다른 성부의 가사를 이 성부로 복사합니다. 처음에는 원문만 복사하도록 되어 있습니다")
        r.addWidget(self.copy_main)
        r.addWidget(self.copy_voice)
        lay.addLayout(r)
        r = QHBoxLayout()
        self.only_check = QCheckBox("확인할 음절만")
        self.only_check.setToolTip("시각·음표·발음이 비었거나 다시 봐야 하는 음절만 보입니다. 잠근 음절은 빼고 셉니다")
        self.show_wave = QCheckBox("위 파형에 이 성부의 소리")
        self.show_wave.setToolTip("이 쪽을 여는 동안 맨 위 파형을 이 성부에 이은 분리 파형으로 보여 줍니다. 재생하는 소리는 바꾸지 않습니다")
        self.show_wave.setChecked(True)
        r.addWidget(self.only_check)
        r.addWidget(self.show_wave)
        lay.addLayout(r)
        self.syllables = table(("음절", "시작", "끝", "음표", "발음", "상태"), stretch=4)
        self.syllables.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.syllables.setMinimumHeight(180)
        self.syllables.setToolTip("상태: ○ 자동  ◇ 고침  ◆ 직접 입력  ● 확정  ■ 잠금  ! 확인할 것이 있음")
        lay.addWidget(self.syllables, 1)
        self.detail = hint("")
        self.detail.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(self.detail)
        g = QGridLayout()
        self.buttons = {}
        for i, (key, text, tip) in enumerate(PAGE_ACTIONS):
            b = self.buttons[key] = button(text, tip)
            b.clicked.connect(lambda _c=False, k=key: self.actionRequested.emit("link" if k == "link_sequential" else k))
            g.addWidget(b, i // 2, i % 2)
        lay.addLayout(g)
        self.pron_menu = QMenu(self)
        self.more = QToolButton()
        self.more.setText("발음 후보·언어·사전 ▾")
        self.more.setToolTip("다르게 읽을 수 있는 소리, 말의 언어, 다시 계산과 발음 사전")
        self.more.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.more.setMenu(self.pron_menu)
        self.more.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        lay.addWidget(self.more)
        self.dict_note = warn_label()
        lay.addWidget(self.dict_note)
        self.show_phones = QCheckBox("확대하면 음소 보이기")
        self.show_phones.setToolTip("피아노 롤을 충분히 확대했을 때 가사 아래에 음소 줄을 보입니다. 경계를 끌어 옮기고, 더블클릭하면 그 자리를 반복합니다")
        lay.addWidget(self.show_phones)
        g = QGridLayout()
        self.phone_buttons = {}
        for i, (key, text, tip) in enumerate(PHONE_ACTIONS):
            b = self.phone_buttons[key] = button(text, tip)
            b.clicked.connect(lambda _c=False, k=key: self.phoneRequested.emit(k))
            g.addWidget(b, i // 2, i % 2)
        lay.addLayout(g)
        self.phone_state = hint("")
        lay.addWidget(self.phone_state)
        self.apply.clicked.connect(lambda: self.applyRequested.emit(self.text.toPlainText()))
        self.copy_main.clicked.connect(self.copyRequested.emit)
        self.copy_voice.clicked.connect(self.copyVoiceRequested.emit)
        self.show_wave.toggled.connect(self.waveToggled.emit)
        self.only_check.toggled.connect(lambda _on: self._filter())
        self.syllables.itemSelectionChanged.connect(self._on_selected)
        self.syllables.cellDoubleClicked.connect(lambda _r, _c: self.actionRequested.emit("pron"))
        self._shown_text = ""
        self._why: dict[str, list[str]] = {}
        self._lyrics = None

    def _on_selected(self) -> None:
        self._show_detail()
        self.syllablesSelected.emit(self.selected())

    def selected(self) -> list[str]:
        rows = sorted({i.row() for i in self.syllables.selectedIndexes()})
        return [self.syllables.item(r, 0).data(Qt.ItemDataRole.UserRole) for r in rows]

    def select(self, ids: list[str]) -> None:
        t = self.syllables
        t.blockSignals(True)
        t.clearSelection()
        mode = t.selectionMode()
        t.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection)
        for r in range(t.rowCount()):
            if t.item(r, 0).data(Qt.ItemDataRole.UserRole) in ids:
                t.selectRow(r)
        t.setSelectionMode(mode)
        t.blockSignals(False)
        self._show_detail()

    def _filter(self) -> None:
        for r in range(self.syllables.rowCount()):
            sid = self.syllables.item(r, 0).data(Qt.ItemDataRole.UserRole)
            self.syllables.setRowHidden(r, self.only_check.isChecked() and sid not in self._why)

    def _show_detail(self) -> None:
        """고른 음절 하나의 원문·발음·까닭. 여럿이면 수만 적는다."""
        ids, ly = [i for i in self.selected() if self._lyrics is not None and i in self._lyrics.text.index], self._lyrics
        locked = bool(ids) and all(i in ly.guard.locks for i in ids)
        self.buttons["lock"].setText("잠금 풀기" if locked else "잠금")
        if len(ids) != 1:
            self.detail.setText(f"음절 {len(ids)}개를 골랐습니다." if ids else "")
            return
        sid, e = ids[0], ly.pronunciation.get(ids[0])
        span, src = raw.spans(ly).get(sid), raw.original(ly)
        typed = src[span[0]:span[1]] if span is not None else ""
        text = ly.text.syllable(sid).text
        lines = [f"원문 '{typed or text}'" + (f" (분석용 '{text}')" if typed and typed != text else "") + f" · {guard.LABELS[guard.state_of(ly, sid)]}"]
        if e is not None:
            lang = pronunciation.LANG_NAMES.get(e.language, "")
            lines.append(f"발음 [{e.text or '비어 있음'}]" + (f" /{e.ipa}/" if e.ipa else "") + (f" · {lang}" if lang else "") + (" · 직접 정함" if e.user_edited else f" · {', '.join(e.rules)}" if e.rules else ""))
            if e.user_edited and e.auto_text and e.auto_text != e.text:
                lines.append(f"자동 발음은 [{e.auto_text}]")
            lines += list(e.notes)
        lines += ["확인: " + x for x in self._why.get(sid, ())]
        self.detail.setText("\n".join(lines))

    def set_lyrics(self, name: str, lyrics, keep_editor: bool, why: dict[str, list[str]] | None = None) -> None:
        """keep_editor: 적용하지 않은 글이 편집기에 있으면 그대로 둔다. why: 음절 id → 확인할 까닭."""
        self.title.setText(f"{name} 가사")
        self._why, self._lyrics = why or {}, lyrics
        text = editor_text(raw.original(lyrics))
        if not (keep_editor and self.text.toPlainText() != self._shown_text):
            self.text.setPlainText(text)
        self._shown_text = text
        rows, data = [], []
        for s in lyrics.text.syllables:
            t = lyrics.alignment.timing(s.id)
            links = lyrics.alignment.links.get(s.id, ())
            mark = "✓" if links and all(lk.confirmed for lk in links) else ""
            state = guard.MARKS[guard.state_of(lyrics, s.id)]
            rows.append((s.text, fmt_time(t.start) if t.aligned else "—", fmt_time(t.end) if t.aligned else "—",
                         f"{len(links)}개 {mark}".strip() if links else "—", pronunciation.marked_text(lyrics.pronunciation.get(s.id)), state + (" !" if s.id in self._why else "")))
            data.append(s.id)
        keep = self.selected()
        fill(self.syllables, rows, data)
        for r, sid in enumerate(data):
            it = self.syllables.item(r, 5)
            it.setToolTip("\n".join([guard.LABELS[guard.state_of(lyrics, sid)], *guard.touched(lyrics, sid), *("확인: " + x for x in self._why.get(sid, ()))]))
        self.only_check.setText(f"확인할 음절만 ({len(self._why)})")
        self._filter()
        self.select(keep)
