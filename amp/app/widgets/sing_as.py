"""내보내기 창의 '음표에 적는 가사' (v0.7.6): 원문 그대로 / 발음대로. 메인 보컬 창과 화음 성부 창이 함께 쓴다."""

from __future__ import annotations

from PySide6.QtWidgets import QComboBox

from amp.export import sung


class SingAs(QComboBox):
    def __init__(self) -> None:
        super().__init__()
        for k, label in sung.LABELS.items():
            self.addItem(label, k)
        self.setToolTip(sung.ABOUT + "\n한국어는 한글 발음, 일본어는 히라가나로 적습니다. 영어 단어 표기('+')는 USTX에만 씁니다.\nJSON과 CSV는 원문과 발음을 따로 담으므로 바뀌지 않습니다.")
