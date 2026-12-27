"""성부 가사의 작은 창들 (v0.7.6): 발음 다시 계산 미리보기, 다른 성부에서 복사, 초안끼리 비교. 값을 보여 주고 고르게만 하며 문서를 바꾸지 않는다."""

from __future__ import annotations

from PySide6.QtWidgets import QButtonGroup, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel, QRadioButton, QVBoxLayout

from amp.app.widgets.harmony_panel import fill, hint, set_warning, table, warn_label
from amp.engine.harmony import lyric_plan as LP
from amp.lyrics import pronunciation as P


def _buttons(dlg: QDialog, ok: str = "") -> QDialogButtonBox:
    kinds = QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel if ok else QDialogButtonBox.StandardButton.Close
    box = QDialogButtonBox(kinds)
    if ok:
        box.button(QDialogButtonBox.StandardButton.Ok).setText(ok)
        box.button(QDialogButtonBox.StandardButton.Cancel).setText("취소")
    else:
        box.button(QDialogButtonBox.StandardButton.Close).setText("닫기")
    box.accepted.connect(dlg.accept)
    box.rejected.connect(dlg.reject)
    return box


def change_rows(p: P.Plan) -> list[tuple]:
    return [(c.text, c.word, c.before or "—", c.after or "—", c.why) for c in p.changes]


class PronPlanDialog(QDialog):
    """바뀔 자동 발음만 보여 준다. '바꾸기'를 눌러야 반영한다."""

    def __init__(self, plan: P.Plan, name: str, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("발음 다시 계산")
        self.setMinimumSize(520, 360)
        lay = QVBoxLayout(self)
        lay.addWidget(hint(f"{name}: 자동 발음 {len(plan.changes)}개가 바뀝니다. 직접 정하거나 잠근 발음 {plan.kept}개는 그대로 둡니다. "
                           "음원 분리·가사 인식은 다시 하지 않습니다. 발음은 글자에서 정한 것이며 실제 부른 소리를 들은 것이 아닙니다."))
        self.table = table(("음절", "말", "지금", "바뀜", "근거"), stretch=4)
        fill(self.table, change_rows(plan))
        lay.addWidget(self.table, 1)
        lay.addWidget(_buttons(self, "바꾸기"))


class CopyVoiceDialog(QDialog):
    """처음 값은 '원문만'. 시각은 같은 구간의 성부에서만 가져올 수 있다."""

    def __init__(self, target: str, sources: list[tuple[str, str, bool]], empty: bool, parent=None) -> None:
        """sources: (열쇠, 보일 이름, 같은 구간인가). empty: 받을 성부에 가사가 없는가."""
        super().__init__(parent)
        self.setWindowTitle("다른 성부에서 복사")
        self._same = {k: same for k, _n, same in sources}
        lay = QVBoxLayout(self)
        lay.addWidget(hint(f"고른 성부의 가사를 '{target}'에 따로 복사합니다. 복사한 뒤에는 서로 영향을 주지 않습니다. 두 성부가 같은 가사를 부르는지는 확인하지 않습니다."))
        f = QFormLayout()
        self.source = QComboBox()
        for k, name, _s in sources:
            self.source.addItem(name, k)
        f.addRow("가져올 성부", self.source)
        lay.addLayout(f)
        self.text_only = QRadioButton("원문만 복사")
        self.with_times = QRadioButton("원문과 음절 시각")
        self.text_only.setChecked(True)
        self.with_times.setToolTip("같은 화음 구간의 성부에서만 됩니다. 두 성부가 같은 때 같은 말을 부를 때만 고르세요")
        self.what = QButtonGroup(self)
        for b in (self.text_only, self.with_times):
            self.what.addButton(b)
            lay.addWidget(b)
        self.pron = QCheckBox("직접 정한 발음도 함께")
        lay.addWidget(self.pron)
        self.append = QCheckBox("지금 가사를 지우지 않고 뒤에 더하기")
        self.append.setVisible(not empty)
        lay.addWidget(self.append)
        self.then = QCheckBox("복사한 뒤 이 성부의 소리에 시간을 맞추러 가기 ('가사 인식' 쪽)")
        self.then.setChecked(True)
        lay.addWidget(self.then)
        self.note = warn_label()
        lay.addWidget(self.note)
        lay.addWidget(hint("음표 연결·확정·잠금은 복사하지 않습니다."))
        lay.addWidget(_buttons(self, "복사"))
        self._empty = empty
        self.source.currentIndexChanged.connect(lambda _i: self._sync())
        self.append.toggled.connect(lambda _o: self._sync())
        self.with_times.toggled.connect(lambda _o: self._sync())
        self._sync()

    def _sync(self) -> None:
        same = self._same.get(self.source.currentData(), False)
        self.with_times.setEnabled(same)
        if not same and self.with_times.isChecked():
            self.text_only.setChecked(True)
        self.then.setEnabled(not self.with_times.isChecked())
        set_warning(self.note, "" if self._empty or self.append.isChecked() else "지금 있는 이 성부의 가사는 바뀝니다. 실행 취소할 수 있습니다.")

    def choice(self) -> dict:
        return {"key": self.source.currentData(), "times": self.with_times.isChecked(), "pron": self.pron.isChecked(), "append": not self._empty and self.append.isChecked(),
                "then": self.then.isChecked() and self.then.isEnabled()}


class CompareDraftsDialog(QDialog):
    """초안 둘을 같은 시간축에 나란히 놓는다. 읽기만 한다."""

    def __init__(self, first, others: list, title, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("초안 비교")
        self.setMinimumSize(640, 420)
        self.first, self.others = first, {d.draft_id: d for d in others}
        lay = QVBoxLayout(self)
        lay.addWidget(hint(f"왼쪽: {title(first)}"))
        self.other = QComboBox()
        for d in others:
            self.other.addItem(title(d), d.draft_id)
        lay.addWidget(self.other)
        self.table = table(("시각", "왼쪽", "오른쪽", ""), stretch=1)
        lay.addWidget(self.table, 1)
        self.result = QLabel("")
        self.result.setWordWrap(True)
        lay.addWidget(self.result)
        lay.addWidget(_buttons(self))
        self.other.currentIndexChanged.connect(lambda _i: self._show())
        self._show()

    def _show(self) -> None:
        pairs = LP.compare(self.first, self.others[self.other.currentData()])
        fill(self.table, [(f"{p.start:.2f}~{p.end:.2f}", p.a or "(없음)", p.b or "(없음)", "= 같음" if p.same else "≠ 다름") for p in pairs])
        self.result.setText(f"{len(pairs)}곳 가운데 글자가 같은 곳 {sum(p.same for p in pairs)}곳. 어느 쪽이 맞는지는 판단하지 않습니다.")
