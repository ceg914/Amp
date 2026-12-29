"""내보내기 창의 'MusicXML 박자' (v0.8.5): 마디에 맞춘 악보 / 실제 시각 우선. 메인 보컬 창과 화음 성부 창이 함께 쓴다."""

from __future__ import annotations

from PySide6.QtWidgets import QComboBox

from amp.export.formats import SCORE_TIMES


class ScoreTime(QComboBox):
    def __init__(self) -> None:
        super().__init__()
        for k, label in SCORE_TIMES.items():
            self.addItem(label, k)
        self.setToolTip("마디에 맞춘 악보: 곡의 마디와 템포 변화를 그대로 적고, 음표는 16분음표 격자에 맞춥니다. 0.1초 안팎의 짧은 쉼은 사라질 수 있습니다.\n"
                        "실제 시각 우선: 첫 템포 하나로 고정하고 64분음표 격자에 적습니다. 짧은 쉼이 남고, 마디 중간의 템포 변화를 마디 처음으로 당겨 읽는\n"
                        "프로그램(OpenUtau의 MusicXML 읽기)에서도 시각이 밀리지 않습니다. 템포가 바뀌는 곡은 바뀐 뒤의 마디선이 곡과 다릅니다.")
