"""내보내기 창의 'MusicXML 박자' (v0.8.5): 마디에 맞춘 악보 / 실제 시각 우선. 메인 보컬 창과 화음 성부 창이 함께 쓴다."""

from __future__ import annotations

from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from amp.export import score_loss as SL
from amp.export.formats import SCORE_TIMES


class ScoreTime(QComboBox):
    def __init__(self) -> None:
        super().__init__()
        for k, label in SCORE_TIMES.items():
            self.addItem(label, k)
        self.setToolTip("마디에 맞춘 악보: 곡의 마디와 템포 변화를 그대로 적고, 음표는 16분음표 격자에 맞춥니다. 0.1초 안팎의 짧은 쉼은 사라질 수 있습니다.\n"
                        "마디에 맞추고 잘게: 마디와 템포 변화를 그대로 두고 64분음표 격자에 적습니다. 짧은 쉼이 남는 대신 악보가 촘촘해집니다.\n"
                        "실제 시각 우선: 첫 템포 하나로 고정하고 64분음표 격자에 적습니다. 짧은 쉼이 남고, 마디 중간의 템포 변화를 마디 처음으로 당겨 읽는\n"
                        "프로그램(OpenUtau의 MusicXML 읽기)에서도 시각이 밀리지 않습니다. 템포가 바뀌는 곡은 바뀐 뒤의 마디선이 곡과 다릅니다.")


class LossNote(QWidget):
    """저장하면 사라지는 쉼과 시각의 어긋남, 다른 적는 법의 값 (v0.9.2). 단추는 '박자'의 선택만 바꾼다. 잃는 것이 없으면 보이지 않는다."""

    def __init__(self, choice: ScoreTime) -> None:
        super().__init__()
        self.choice, self.got = choice, ()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.label = QLabel()
        self.label.setWordWrap(True)
        self.label.setProperty("role", "warning")
        lay.addWidget(self.label)
        row = QHBoxLayout()
        self.buttons = {}
        for way, name in (("fine", "잘게 적기"), ("clock", "실제 시각으로 적기")):
            b = QPushButton(name)
            b.clicked.connect(lambda _c=False, w=way: choice.setCurrentIndex(choice.findData(w)))
            row.addWidget(b)
            self.buttons[way] = b
        row.addStretch(1)
        lay.addLayout(row)
        self.show_loss(())

    def show_loss(self, got) -> None:
        self.got = tuple(got)
        t = SL.text(self.got)
        self.label.setText("⚠ " + t if t else "")
        by = {x.way: x for x in self.got}
        now = self.got[0] if self.got else None
        for w, b in self.buttons.items():
            b.setVisible(bool(t) and w in by and w != now.way and (len(by[w].rests) < len(now.rests) or by[w].pulled_s < now.pulled_s - 0.05))
        self.setVisible(bool(t))

    def brief(self) -> str:
        """저장 단추 옆에 붙일 짧은 글."""
        if not self.isVisibleTo(self.parentWidget()) or not self.got:
            return ""
        now = self.got[0]
        return " · ".join(["", *([f"사라지는 쉼 {len(now.rests)}곳"] if now.rests else []), *([f"OpenUtau에서 {now.pulled_s:.1f}초 밀림"] if now.pulled_s >= 0.05 else [])])
