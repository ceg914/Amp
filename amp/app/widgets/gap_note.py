"""내보낼 MIDI·UFData에 짧은 빈틈이 많이 남으면 알린다. 메인 보컬 창과 화음 성부 창이 함께 쓴다."""

from __future__ import annotations

from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from amp.app.widgets.preset_bar import PresetBar
from amp.app.widgets.synth_prep_box import SynthPrepBox
from amp.export import gaps
from amp.export import synth_prep as SP
from amp.export.presets import VOX


class GapNote(QWidget):
    """단추는 설정만 바꾼다. 빈틈이 적거나 다른 형식이면 보이지 않는다.

    이미 길이만 보고 모두 잇는 설정이면 남은 빈틈은 직접 고친 음표 뒤의 것이다. 그때는 그 끝을 늘일지 묻는다."""

    def __init__(self, presets: PresetBar, prep: SynthPrepBox) -> None:
        super().__init__()
        self.presets, self.prep = presets, prep
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.label = QLabel()
        self.label.setWordWrap(True)
        self.label.setProperty("role", "warning")
        lay.addWidget(self.label)
        row = QHBoxLayout()
        self.button, self.stretch = QPushButton("VOX Factory 프리셋으로 바꾸기"), QPushButton("고친 음표의 끝도 늘이기")
        self.button.clicked.connect(lambda _c=False: presets.use(VOX))
        self.stretch.clicked.connect(lambda _c=False: self._stretch())
        for b in (self.button, self.stretch):
            b.setAutoDefault(False)
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)
        self.show_files(())

    def _stretch(self) -> None:
        self.prep.level.setCurrentIndex(self.prep.level.findData(SP.FLEXIBLE))
        self.prep.flex.setValue(round(gaps.MAX_S * 1000))

    def _joining(self) -> bool:
        s = self.prep.options()
        return self.prep.isChecked() and s.guided and s.link == SP.LENGTH and min(s.legato_gap_s, s.other_gap_s) >= gaps.MAX_S

    def show_files(self, files) -> None:
        joining = self._joining()
        g = gaps.count(files, joining)
        self.label.setText("⚠ " + g.text(joining) if g.many else "")
        self.button.setVisible(not joining)
        self.stretch.setVisible(joining)
        self.setVisible(g.many)
