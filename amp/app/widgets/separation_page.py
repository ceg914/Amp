"""오른쪽 '화음' 탭의 '음원 분리' 쪽 (v0.7.5). 위젯은 값을 보여 주고 신호만 보낸다. 상태를 바꾸는 일은 SeparationController가 한다.

여기서 다루는 소리는 모델이 추정한 파형이다. '성부' 쪽의 합성 가이드(음표로 만든 소리)와 이름·단추·저장 자리를 나눠 둔다.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFormLayout, QFrame, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QSlider, QToolButton, QVBoxLayout, QWidget)

from amp.app import theme
from amp.app.theme.icons import icon
from amp.app.widgets.harmony_panel import AnalyzePage, _Bar, _page, _tool, button, hint, table, warn_label
from amp.engine.harmony.m0tet import DEVICES

OFF, VOICES, SUM, INPUT = "off", "voices", "sum", "input"
LISTEN = {OFF: "원래 재생 (분리한 소리 끄기)", VOICES: "분리한 성부 (솔로·음소거·레벨 적용)", SUM: "분리한 성부의 합 (모든 슬롯, 저장된 크기 그대로)", INPUT: "분리에 쓴 보컬 (비교용)"}
MIN_DB, MAX_DB = -36, 12
KINDS = {"link": "연결 의심", "join": "30초 경계", "short_join": "짧은 끝 조각", "model": "두 모델이 다름"}


class SlotWave(QWidget):
    """슬롯 하나의 파형. 의심 구간을 칠하고, 누르면 그 자리로 간다."""

    seekRequested = Signal(float)

    def __init__(self) -> None:
        super().__init__()
        self.setFixedHeight(34)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.env, self.doubts = None, ()
        self.start, self.end, self.t = 0.0, 1.0, -1.0
        self.color = QColor(theme.ACCENT)

    def set_wave(self, env, start: float, end: float, doubts, color: str) -> None:
        self.env, self.start, self.end, self.doubts, self.color = env, start, end, tuple(doubts), QColor(color)
        self.update()

    def set_playhead(self, t: float) -> None:
        if t != self.t:
            self.t = t
            self.update()

    def _x(self, t: float) -> float:
        return (t - self.start) / max(1e-9, self.end - self.start) * self.width()

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.fillRect(self.rect(), theme.WAVE_BG)
        warn = QColor(theme.LYRIC_WARN)
        warn.setAlpha(70)
        for a, b in self.doubts:
            x = self._x(a)
            p.fillRect(QRectF(x, 0, max(2.0, self._x(b) - x), self.height()), warn)
        mid = self.height() / 2
        if self.env is not None and len(self.env[0]):
            lo, hi = self.env
            top = max(1e-6, float(max(np.abs(lo).max(), np.abs(hi).max())))
            n, w = len(lo), self.width()
            p.setPen(self.color)
            for x in range(w):
                a, b = int(x * n / w), max(int(x * n / w) + 1, int((x + 1) * n / w))
                y0, y1 = mid - hi[a:b].max() / top * (mid - 2), mid - lo[a:b].min() / top * (mid - 2)
                p.drawLine(x, int(y0), x, int(y1))
        else:
            p.setPen(theme.TEXT_DIM)
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "파형을 읽지 못했습니다" if self.env is not None else "파형을 읽는 중…")
        if self.start <= self.t <= self.end:
            p.setPen(theme.PLAYHEAD)
            x = int(self._x(self.t))
            p.drawLine(x, 0, x, self.height())

    def mousePressEvent(self, e: QMouseEvent) -> None:  # noqa: N802
        if e.button() == Qt.MouseButton.LeftButton:
            self.seekRequested.emit(self.start + e.position().x() / max(1, self.width()) * (self.end - self.start))
        super().mousePressEvent(e)


class SlotRow(QFrame):
    """원시 슬롯 하나 ↔ 편집 성부 ↔ 저장할 WAV."""

    chosen = Signal(int)
    mapped = Signal(int, str)
    mixed = Signal(int, dict)  # 듣기에만 쓰는 솔로·음소거·레벨
    exportRequested = Signal(int)

    def __init__(self, slot: int, parent=None) -> None:
        super().__init__(parent)
        self.slot = slot
        self.setObjectName("trackRow")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.bar = _Bar()
        self.title = QLabel(f"슬롯 {slot + 1}")
        self.title.setObjectName("panelTitle")
        self.voice = QComboBox()
        self.voice.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.voice.setMinimumContentsLength(8)
        self.voice.setToolTip("이 슬롯과 이어 둘 작업본 성부. 듣는 이름과 색, 내보낼 파일 번호, '다시 채보'를 반영할 곳이 여기서 정해집니다. 저장된 파형은 바뀌지 않습니다")
        self.info = QLabel()
        self.info.setProperty("role", "secondary")
        self.info.setWordWrap(True)
        self.wave = SlotWave()
        self.solo = _tool("headphones", "분리한 성부 가운데 이 슬롯만 듣기 (솔로)")
        self.mute = _tool("volume-x", "이 슬롯 끄기 (음소거)")
        self.gain = QSlider(Qt.Orientation.Horizontal)
        self.gain.setRange(MIN_DB, MAX_DB)
        self.save = QToolButton()
        self.save.setIcon(icon("download", size=15))
        self.save.setFixedSize(26, 24)
        self.save.setToolTip("이 성부의 분리 WAV 내보내기…")
        self.swapped = warn_label()
        self.suspect = warn_label()
        self._show_gain(0)
        head = QHBoxLayout()
        head.addWidget(self.title)
        head.addWidget(QLabel("→"))
        head.addWidget(self.voice, 1)
        ctl = QHBoxLayout()
        ctl.setSpacing(4)
        for w in (self.solo, self.mute):
            ctl.addWidget(w)
        ctl.addWidget(self.gain, 1)
        ctl.addWidget(self.save)
        body = QVBoxLayout()
        body.setSpacing(4)
        body.addLayout(head)
        body.addWidget(self.info)
        body.addWidget(self.wave)
        body.addLayout(ctl)
        body.addWidget(self.swapped)
        body.addWidget(self.suspect)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(8, 6, 8, 6)
        lay.addWidget(self.bar)
        lay.addLayout(body, 1)
        self.voice.activated.connect(lambda _i: self.mapped.emit(self.slot, self.voice.currentData() or ""))
        self.solo.toggled.connect(lambda on: self.mixed.emit(self.slot, {"solo": on}))
        self.mute.toggled.connect(lambda on: self.mixed.emit(self.slot, {"mute": on}))
        self.gain.valueChanged.connect(self._on_gain)
        self.save.clicked.connect(lambda: self.exportRequested.emit(self.slot))

    def _show_gain(self, v: int) -> None:
        self.gain.setToolTip(f"듣는 크기 {v:+d} dB (저장하는 파일에는 적용하지 않습니다)")

    def _on_gain(self, v: int) -> None:
        self._show_gain(v)
        self.mixed.emit(self.slot, {"gain_db": float(v)})

    def set_state(self, voices: list[tuple[str, str]], vid: str, color: str, info: str, swapped: str, selected: bool, suspect: str = "") -> None:
        self.voice.blockSignals(True)
        self.voice.clear()
        self.voice.addItem("이어 두지 않음" if voices else "작업본 성부 없음", "")
        for v, name in voices:
            self.voice.addItem(name, v)
        self.voice.setCurrentIndex(max(0, self.voice.findData(vid)))
        self.voice.setEnabled(bool(voices))
        self.voice.blockSignals(False)
        self.info.setText(info)
        self.bar.color = QColor(color)
        self.bar.update()
        self.swapped.setText(swapped)
        self.swapped.setVisible(bool(swapped))
        self.suspect.setText(suspect)
        self.suspect.setVisible(bool(suspect))
        if self.property("selected") != selected:
            self.setProperty("selected", selected)
            self.style().unpolish(self)
            self.style().polish(self)

    def set_mix(self, mix: dict) -> None:
        for b, on in ((self.solo, mix["solo"]), (self.mute, mix["mute"])):
            b.blockSignals(True)
            b.setChecked(on)
            b.blockSignals(False)
        self.gain.blockSignals(True)
        self.gain.setValue(int(round(mix["gain_db"])))
        self.gain.blockSignals(False)
        self._show_gain(self.gain.value())

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.chosen.emit(self.slot)
        super().mousePressEvent(event)


class SeparationPage(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        page, lay = _page()
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.addWidget(page)
        lay.addWidget(hint("고른 구간의 보컬을 성부별 파형으로 나눕니다 (실험 기능). 모델이 추정한 소리이며, 가수별 원래 녹음이나 음표로 만든 합성 가이드가 아닙니다. "
                           "슬롯 번호는 가수나 메인·코러스 역할을 뜻하지 않습니다."))
        box = QGroupBox("성부 음원 분리")
        g = QGridLayout(box)
        self.start, self.end = AnalyzePage._spin(), AnalyzePage._spin()
        self.use_region = button("화음 구간", "지금 화음 구간의 처음과 끝을 넣습니다")
        self.use_loop = button("반복 구간", "켜 둔 반복 구간의 시간을 넣습니다")
        for i, w in enumerate((QLabel("시작"), self.start, QLabel("끝"), self.end)):
            g.addWidget(w, 0, i)
        r = QHBoxLayout()
        r.addWidget(self.use_region)
        r.addWidget(self.use_loop)
        g.addLayout(r, 1, 0, 1, 4)
        self.source = hint("")
        g.addWidget(self.source, 2, 0, 1, 4)
        self.source_warning = warn_label()
        g.addWidget(self.source_warning, 3, 0, 1, 4)
        f = QFormLayout()
        self.device = QComboBox()
        for k, label in DEVICES.items():
            self.device.addItem(label, k)
        f.addRow("장치", self.device)
        self.join_hint = hint("30초마다 나눠 분리한 뒤 그대로 이어 붙입니다. 이은 자리에서 딱 소리가 날 수 있습니다. 쉬는 곳에서 30초 이하로 나눠 따로 분리하면 이은 자리가 생기지 않습니다. "
                              "분리한 뒤에 아래의 [30초 경계 클릭 고치기]로 보정본을 따로 만들 수도 있습니다 (실험).")
        f.addRow("30초 경계", self.join_hint)
        self.form = f
        self.model_state = hint("")
        f.addRow("모델 상태", self.model_state)
        self.model_settings = button("모델 설정 열기…", "모델 관리 창에서 받아 둔 두 폴더를 정합니다. 이 프로그램이 모델을 내려받지는 않습니다")
        f.addRow("", self.model_settings)
        self.size = hint("")
        f.addRow("보관 용량", self.size)
        g.addLayout(f, 4, 0, 1, 4)
        self.force = QCheckBox("보관해 둔 결과를 쓰지 않고 다시 분리")
        g.addWidget(self.force, 5, 0, 1, 4)
        r = QHBoxLayout()
        self.run = button("성부 음원 분리", "고른 구간을 성부별 파형으로 나눠 프로젝트에 보관합니다. 음표·가사·기존 보컬 파일은 바꾸지 않습니다", primary=True)
        self.cancel = button("취소")
        r.addWidget(self.run, 1)
        r.addWidget(self.cancel)
        g.addLayout(r, 6, 0, 1, 4)
        self.status = hint("")
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        g.addWidget(self.status, 7, 0, 1, 4)
        lay.addWidget(box)

        self.result_box = box = QGroupBox("분리한 결과")
        v = self._rows_lay = QVBoxLayout(box)
        r = QHBoxLayout()
        self.results = QComboBox()
        self.results.setToolTip("이 프로젝트에 보관한 분리 결과. 지금 화음 구간과 겹치는 것이 먼저 나옵니다")
        self.remove = button("지우기…", "고른 분리 결과의 파일을 프로젝트에서 지웁니다")
        r.addWidget(self.results, 1)
        r.addWidget(self.remove)
        v.addLayout(r)
        self.info = hint("")
        self.info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        v.addWidget(self.info)
        self.stale = warn_label()
        v.addWidget(self.stale)
        self.fix_box = QWidget()
        fv = QVBoxLayout(self.fix_box)
        fv.setContentsMargins(0, 0, 0, 0)
        self.fix = button("30초 경계 클릭 고치기 (실험)", "조각을 이은 자리에서 튀는 슬롯만 앞뒤 23ms 안에서 다시 써 보정본을 따로 만듭니다. 원본 파형·음표·가사는 바꾸지 않고 모델도 다시 돌리지 않습니다. "
                          "합성 음원에서만 확인한 기능이라 들어 보고 고르세요")
        fv.addWidget(self.fix)
        self.fix_state = hint("")
        self.fix_state.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        fv.addWidget(self.fix_state)
        v.addWidget(self.fix_box)
        self.map_state = hint("")
        v.addWidget(self.map_state)
        self.rows: dict[int, SlotRow] = {}
        self.rows_box = QVBoxLayout()
        self.rows_box.setSpacing(6)
        v.addLayout(self.rows_box)
        self.quiet = hint("")
        v.addWidget(self.quiet)
        self.show_quiet = QCheckBox("숨긴 슬롯도 보기")
        self.show_quiet.setToolTip("소리가 거의 없다고 보아 목록에서 뺀 슬롯을 다시 보여 줍니다. 파형은 지우지 않았습니다")
        v.addWidget(self.show_quiet)
        lay.addWidget(box)

        self.listen_box = box = QGroupBox("듣기")
        v = QVBoxLayout(box)
        self.listen = QComboBox()
        for k, label in LISTEN.items():
            self.listen.addItem(label, k)
        self.listen.setToolTip("재생 위치를 바꾸지 않고 소리만 바꿉니다")
        v.addWidget(self.listen)
        r = QHBoxLayout()
        self.other = QComboBox()
        self.other.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.other.setMinimumContentsLength(12)
        self.other.setToolTip("같은 시간을 담은 다른 분리 결과. 두 결과를 같은 자리에서 번갈아 들을 때 고릅니다. 결과 하나만큼 메모리를 더 씁니다")
        self.swap = QCheckBox("B 듣기")
        self.swap.setToolTip("재생 위치를 그대로 두고 A(위에서 고른 결과)와 B를 바꿔 듣습니다. 솔로·음소거·레벨은 음높이로 맞춘 슬롯에 똑같이 적용합니다")
        r.addWidget(QLabel("B"))
        r.addWidget(self.other, 1)
        r.addWidget(self.swap)
        v.addLayout(r)
        r = QHBoxLayout()
        self.level = QCheckBox("듣는 크기 맞추기")
        self.level.setToolTip("성부마다 듣는 크기를 분리에 쓴 보컬에 맞춥니다. '분리한 성부'를 들을 때만 쓰고, 저장하는 파일에는 적용하지 않습니다")
        self.loop = button("이 구간 반복", "분리한 구간을 반복해서 재생합니다")
        r.addWidget(self.level)
        r.addWidget(self.loop)
        v.addLayout(r)
        self.listen_status = hint("")
        v.addWidget(self.listen_status)
        lay.addWidget(box)

        self.doubt_box = box = QGroupBox("들어 볼 자리")
        v = QVBoxLayout(box)
        v.addWidget(hint("모델 내부 F0로 찾은 추정 경고입니다. 맞는 자리에도 자주 뜨고, 놓친 자리도 있을 수 있습니다. 이 경고로 파형이나 음표를 자동으로 바꾸지 않습니다."))
        self.doubts = table(("시각", "종류", "슬롯", "내용"))
        self.doubts.setMinimumHeight(110)
        v.addWidget(self.doubts)
        self.linear = QCheckBox("M0TET linear와 다른 자리도 보기")
        v.addWidget(self.linear)
        self.loop_doubt = button("고른 자리 반복")
        v.addWidget(self.loop_doubt)
        lay.addWidget(box)

        self.revoice_box = box = QGroupBox("다시 채보")
        v = QVBoxLayout(box)
        r = QHBoxLayout()
        self.revoice = button("이 성부 다시 채보", "고른 슬롯의 분리 파형을 단일 보컬 피치 분석(pYIN)과 음표 검출로 채보합니다. 작업본은 바꾸지 않습니다")
        self.apply = button("작업본에 반영…", "이어 둔 성부 하나에만 반영합니다. 바뀌는 음표 수를 먼저 보여 줍니다")
        r.addWidget(self.revoice)
        r.addWidget(self.apply)
        v.addLayout(r)
        self.compare = table(("출처", "음표", "소리 낸 시간", "작업본과 같은 음표", "작업본과 같은 높이"), stretch=0)
        self.compare.setMinimumHeight(110)
        v.addWidget(self.compare)
        self.compare_roll = button("피아노 롤에서 A/B 비교", "작업본의 이 성부(A)와 다시 채보한 결과(B)를 '음정·비교' 쪽에서 견줍니다. 다시 채보하기 전이면 모델 내부 F0를 B로 씁니다")
        v.addWidget(self.compare_roll)
        self.revoice_status = hint("")
        v.addWidget(self.revoice_status)
        v.addWidget(hint("어느 쪽이 맞는지는 판정하지 않습니다. 세 결과는 피치를 찾는 방법도 서로 다릅니다."))
        lay.addWidget(box)

        self.export = button("분리한 성부 WAV 내보내기…", "모델이 추정한 성부 파형을 WAV로 저장합니다. 음표로 만든 합성 가이드는 '화음 성부 내보내기'에 있습니다")
        lay.addWidget(self.export)
        lay.addStretch(1)
        for b in (self.result_box, self.listen_box, self.doubt_box, self.revoice_box, self.export):
            b.setEnabled(False)

    def span(self) -> tuple[float, float]:
        return self.start.value(), self.end.value()

    def set_span(self, a: float, b: float) -> None:
        self.start.setValue(a)
        self.end.setValue(b)

    def set_slots(self, slots: list[int]) -> list[SlotRow]:
        """보일 슬롯의 줄을 맞춘다. 새로 만든 줄을 돌려준다."""
        if slots == list(self.rows):
            return []
        for r in self.rows.values():
            self.rows_box.removeWidget(r)
            r.hide()
            r.deleteLater()
        self.rows = {i: SlotRow(i, self) for i in slots}
        for r in self.rows.values():
            self.rows_box.addWidget(r)
        return list(self.rows.values())
