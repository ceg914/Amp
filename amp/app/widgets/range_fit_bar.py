"""피아노 롤 아래의 '구간 맞추기' 줄 (v0.8.7). 화면만 있다. 하는 일은 ``range_fit_controller``.

첫째 줄: 어디를 고치나, 의심 구간 넘기기, 반복 듣기. 둘째 줄: 시작점과 다시 맞추기. 셋째 줄: 알림 또는 전후 견주기와 넣기.
상태는 색만으로 나타내지 않는다: 경고는 '⚠', 시작점은 ①②, 전후는 글자로 적는다."""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFrame, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMenu, QPushButton, QSizePolicy, QToolButton,
                               QVBoxLayout, QWidget, QWidgetAction)

MARKS = "①②"


def _button(text: str, tip: str, primary: bool = False, check: bool = False) -> QPushButton:
    b = QPushButton(text)
    b.setToolTip(tip)
    b.setCheckable(check)
    if primary:
        b.setProperty("primary", True)
    b.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
    return b


class RangeFitBar(QFrame):
    chosenChanged = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("range_fit_bar")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        v = QVBoxLayout(self)
        v.setContentsMargins(8, 5, 8, 5)
        v.setSpacing(4)

        self.head = QLabel("")
        self.head.setProperty("role", "heading")
        self.head.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.prev = _button("◀ 의심 구간", "앞의 의심 구간으로 (Alt+Shift+←). 확대 배율은 그대로입니다")
        self.next = _button("의심 구간 ▶", "다음 의심 구간으로 (Alt+Shift+→). 자동 판단이라 맞는 자리가 섞이고, 틀린 자리를 놓치기도 합니다")
        self.take = _button("고른 음절로", "지금 고른 음표나 음절로 구간을 다시 정합니다. 아무것도 고르지 않았으면 재생 위치의 줄입니다")
        self.loop = _button("반복 듣기", "이 구간을 앞뒤 여유를 두고 반복합니다 (Alt+Shift+Space)")
        self.close_button = _button("닫기", "맞추지 않고 닫습니다. 고른 음표, 재생 위치, 반복 구간을 처음대로 돌려놓습니다 (Alt+F)")
        r = QHBoxLayout()
        r.addWidget(self.head, 1)
        for b in (self.prev, self.next, self.take, self.loop, self.close_button):
            r.addWidget(b)
        v.addLayout(r)

        self.syllable = QComboBox()
        self.syllable.setToolTip("시작점을 찍을 음절 (Alt+←, Alt+→로 옮깁니다)")
        self.syllable.setAccessibleName("시작점을 찍을 음절")
        self.syllable.setMinimumContentsLength(6)
        self.pin = [_button(f"{m} 여기에 찍기", f"지금 재생 위치를 고른 음절의 시작으로 정합니다 (Alt+{k + 1}). 가사 줄에서 음절의 앞쪽 끝을 끌어도 됩니다") for k, m in enumerate(MARKS)]
        self.pins = QLabel("")
        self.pins.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.earlier = _button("−10ms", "마지막에 찍은 시작점을 앞으로 (Alt+↓)")
        self.later = _button("+10ms", "마지막에 찍은 시작점을 뒤로 (Alt+↑)")
        self.clear = _button("지우기", "찍은 시작점을 모두 지웁니다 (Alt+0)")
        self.run = _button("다시 맞추기", "이 구간만 다시 맞춥니다 (Alt+R). 가사 인식은 다시 하지 않고, 넣기 전까지 아무것도 바뀌지 않습니다", primary=True)
        self.cancel = _button("멈추기", "다시 맞추는 일을 멈춥니다. 시작점과 고른 구간은 남습니다")
        r = QHBoxLayout()
        r.addWidget(QLabel("시작점"))
        for x in (self.syllable, *self.pin):
            r.addWidget(x)
        r.addWidget(self.pins, 1)
        for b in (self.earlier, self.later, self.clear, self.run, self.cancel):
            r.addWidget(b)
        v.addLayout(r)

        self.note = QLabel("")
        self.note.setWordWrap(True)
        self.note.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.summary = QLabel("")
        self.summary.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred)
        self.summary.hide()
        r = QHBoxLayout()
        r.addWidget(self.summary, 0, Qt.AlignmentFlag.AlignTop)
        r.addWidget(self.note, 1)
        v.addLayout(r)

        self.result = QWidget()
        r = QHBoxLayout(self.result)
        r.setContentsMargins(0, 0, 0, 0)
        self.hear_before = _button("전 듣기", "바꾸기 전의 음절 시작마다 낮은 딱 소리를 얹어 들려줍니다 (Alt+B로 전후를 바꿉니다)", check=True)
        self.hear_after = _button("후 듣기", "다시 맞춘 음절 시작마다 높은 딱 소리를 얹어 들려줍니다 (Alt+B로 전후를 바꿉니다)", check=True)
        self.choose = QToolButton()
        self.choose.setText("넣을 음절 고르기")
        self.choose.setToolTip("바뀐 음절 가운데 넣을 것만 고릅니다. 가사 줄에서 Ctrl+클릭해도 됩니다")
        self.choose.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.menu = QMenu(self.choose)
        self.table = QListWidget()
        self.table.setMinimumSize(QSize(330, 220))
        act = QWidgetAction(self.menu)
        act.setDefaultWidget(self.table)
        self.menu.addAction(act)
        self.choose.setMenu(self.menu)
        self.relink = QCheckBox("음표도 다시 잇기")
        self.relink.setToolTip("옮긴 음절의 음표 연결을 새 자리에 맞게 다시 잇습니다. 확정한 연결은 그대로 둡니다")
        self.apply = _button("넣기", "고른 음절의 시각만 바꿉니다 (Alt+Enter). 실행 취소 한 번으로 되돌립니다", primary=True)
        self.drop = _button("버리기", "후보를 버립니다. 가사는 처음 그대로입니다")
        for b in (self.hear_before, self.hear_after, self.choose, self.relink):
            r.addWidget(b)
        r.addStretch(1)
        for b in (self.apply, self.drop):
            r.addWidget(b)
        v.addWidget(self.result)
        self.table.itemChanged.connect(lambda _i: self.chosenChanged.emit())
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        self.set_note("")
        self.result.hide()
        self.hide()

    def set_note(self, text: str, warn: bool = False) -> None:
        self.note.setText(("⚠ " if warn and text else "") + text)
        self.note.setProperty("role", "warning" if warn else "secondary")
        self.note.style().unpolish(self.note)
        self.note.style().polish(self.note)
        self.note.setVisible(bool(text))

    def fill_syllables(self, rows: list[tuple[str, str]], current: str) -> None:
        self.syllable.blockSignals(True)
        self.syllable.clear()
        for sid, text in rows:
            self.syllable.addItem(text, sid)
        self.syllable.setCurrentIndex(max(0, self.syllable.findData(current)))
        self.syllable.blockSignals(False)

    def fill_changes(self, rows: list[tuple[str, str]]) -> None:
        self.table.blockSignals(True)
        self.table.clear()
        for sid, text in rows:
            it = QListWidgetItem(text)
            it.setData(Qt.ItemDataRole.UserRole, sid)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Checked)
            self.table.addItem(it)
        self.table.blockSignals(False)

    def chosen(self) -> list[str]:
        return [it.data(Qt.ItemDataRole.UserRole) for k in range(self.table.count()) if (it := self.table.item(k)).checkState() == Qt.CheckState.Checked]

    def toggle(self, sid: str) -> None:
        for k in range(self.table.count()):
            it = self.table.item(k)
            if it.data(Qt.ItemDataRole.UserRole) == sid:
                it.setCheckState(Qt.CheckState.Unchecked if it.checkState() == Qt.CheckState.Checked else Qt.CheckState.Checked)
