"""내보내기 창의 비브라토 선택 (v0.7.4.2). 고른 형식에서 실제로 어떻게 들어가는지 한 줄로 알려 준다."""

from __future__ import annotations

from collections.abc import Iterable

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QComboBox, QVBoxLayout, QWidget

from amp.app.widgets.harmony_panel import hint
from amp.export.vibrato import BEND_STEP_S, NONE, PARAMS


def describe(fmt: str, pitch: bool) -> str:
    """형식 하나에서 비브라토가 들어가는 방법. pitch: 피치 곡선을 함께 넣는지."""
    if fmt == "ustx":
        return "USTX: 음표의 비브라토로 적음" + (". 그만큼 피치 곡선에서 흔들림을 덜어 내 두 번 들어가지 않게 함" if pitch else "")
    if fmt == "midi":
        return f"MIDI: 피치 곡선의 벤드를 비브라토 구간만 {BEND_STEP_S * 1000:.0f}ms 간격으로 적음" if pitch else "MIDI: 측정한 속도·폭의 사인으로 피치 벤드를 적음"
    if fmt == "ufdata":
        return "UFData: 비브라토 항목이 없음. " + ("피치 곡선 안의 흔들림으로만 들어감" if pitch else "피치 곡선을 켜야 들어감")
    if fmt == "json":
        return "JSON: 측정값(속도·한쪽 진폭·봉우리 간 폭·상태·측정 방식)을 적음"
    if fmt == "csv":
        return "CSV: 비브라토 표를 따로 만듦"
    if fmt in ("musicxml", "lrc"):
        return f"{'MusicXML' if fmt == 'musicxml' else 'LRC'}: 들어가지 않음"
    return ""


class VibratoChoice(QWidget):
    changed = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.combo = QComboBox()
        self.combo.addItem("넣지 않음", NONE)
        self.combo.addItem("분석한 비브라토 넣기", PARAMS)
        self.combo.setToolTip("확실한 구간만 넣습니다. '불확실'로 표시된 구간은 JSON·CSV에 상태와 함께 적기만 합니다")
        self.about = hint("")
        lay.addWidget(self.combo)
        lay.addWidget(self.about)
        self.combo.currentIndexChanged.connect(lambda _i: self.changed.emit())

    def value(self) -> str:
        return self.combo.currentData()

    def set_value(self, v: str) -> None:
        self.combo.setCurrentIndex(max(0, self.combo.findData(v)))

    def show_for(self, formats: Iterable[str], pitch: bool, found: str) -> None:
        """found: 분석한 비브라토 수 같은 설명."""
        if self.value() == NONE:
            self.about.setText(found)
            return
        self.about.setText("\n".join([found, *filter(None, (describe(f, pitch) for f in formats))]))
