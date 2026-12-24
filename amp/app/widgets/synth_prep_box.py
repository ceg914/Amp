"""보컬 합성용 정리 설정 묶음 (v0.7.4.1). 단일 보컬 내보내기 창과 화음 성부 내보내기 창이 같은 설정·설명·기본값을 쓰게 한다."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QCheckBox, QComboBox, QFormLayout, QGroupBox, QSpinBox

from amp.export.synth_prep import GRID_CHOICES, SynthPrep

PREP_FORMATS = ("midi", "ufdata")  # 정리를 쓰는 형식


class SynthPrepBox(QGroupBox):
    changed = Signal()

    def __init__(self, title: str, on: bool, parent=None) -> None:
        super().__init__(title, parent)
        self.setCheckable(True)
        self.setChecked(on)
        self.setToolTip("내보내는 복사본만 정리합니다. 프로젝트 음표는 바뀌지 않습니다.")
        f = QFormLayout(self)
        self.gap = QSpinBox()
        self.gap.setRange(0, 1000)
        self.gap.setSingleStep(50)
        self.gap.setValue(int(SynthPrep.legato_gap_s * 1000))
        self.gap.setSuffix(" ms 이하")
        self.gap.setToolTip("음표 사이 빈틈이 이 길이 이하면 앞 음표 끝을 다음 음표 시작까지 늘여 붙입니다. 0 = 메우지 않음.")
        self.minimum = QSpinBox()
        self.minimum.setRange(0, 300)
        self.minimum.setSingleStep(10)
        self.minimum.setValue(int(SynthPrep.min_note_s * 1000))
        self.minimum.setSuffix(" ms 미만")
        self.minimum.setToolTip("가사가 없는 이 길이 미만 음표(피치 흔들림 조각)를 이어진 이웃 음표에 합칩니다. "
                                "가사가 있는 음표는 합치지 않습니다. 0 = 합치지 않음.")
        self.grid = QComboBox()
        for v, label in GRID_CHOICES:
            self.grid.addItem(label, v)
        self.grid.setToolTip("음표 시작·끝을 박 격자에 맞춥니다. 프로젝트 템포·첫 박이 곡과 맞지 않으면 음표가 밀립니다.")
        self.bars = QCheckBox("곡의 첫 박을 마디선에 맞추기")
        self.bars.setToolTip("끄면 음원 0초가 0틱(마디 1 시작)입니다. 켜면 음표가 박 격자에 맞게 보이고, "
                             "음원 0초 위치는 내보낸 뒤 알려 드립니다.")
        self.split = QCheckBox("음절마다 음표 나누기 (한 음표에 한 음절)")
        self.split.setToolTip("음절이 둘 이상 붙은 음표('다에')를 음절 시각에서 나눕니다(시각이 없으면 같은 길이로). "
                              "VOX Factory는 남는 음절을 다음 음표에 넣어 그 음표의 가사를 지웁니다.")
        self.keep = QCheckBox("직접 고친 음표는 합치지 않기")
        self.keep.setToolTip("피아노 롤에서 넣거나 고친 음표는 짧아도 이웃에 합치지 않고 시작과 높이를 그대로 둡니다. "
                             "빈틈을 메우느라 끝이 늘어날 수는 있습니다. 자동 분석 결과가 없는 프로젝트에서는 쓰지 않습니다.")
        for c in (self.bars, self.split, self.keep):
            c.setChecked(True)
        f.addRow("빈틈 메우기", self.gap)
        f.addRow("짧은 조각 합치기", self.minimum)
        f.addRow("박 격자 맞춤", self.grid)
        for c in (self.bars, self.split, self.keep):
            f.addRow("", c)
        for sig in (self.toggled, self.gap.valueChanged, self.minimum.valueChanged, self.grid.currentIndexChanged, self.bars.toggled, self.split.toggled,
                    self.keep.toggled):
            sig.connect(lambda *_a: self.changed.emit())

    def options(self) -> SynthPrep:
        """켜짐 여부와 상관없이 지금 값."""
        return SynthPrep(min_note_s=self.minimum.value() / 1000.0, legato_gap_s=self.gap.value() / 1000.0, grid_beats=float(self.grid.currentData()),
                         align_bars=self.bars.isChecked(), split_syllables=self.split.isChecked(), keep_edited=self.keep.isChecked())
