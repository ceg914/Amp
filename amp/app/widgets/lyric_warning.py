"""가사가 빠질 때 내보내기 전에 묻는 창 (v0.7.4.2). 메인 보컬과 화음 성부, 모든 형식이 함께 쓴다."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QVBoxLayout

from amp.app.widgets.harmony_panel import button, fill, fmt_time, hint, row_data, table
from amp.app.widgets.rows import pick_row
from amp.export.lyric_check import Issue, summary

CANCEL, JUMP, NO_LYRICS, PARTIAL = "cancel", "jump", "no_lyrics", "partial"


class LyricWarning(QDialog):
    def __init__(self, issues: Sequence[Issue], can_drop: bool = True, offset: float = 0.0, parent=None) -> None:
        """can_drop: 가사 없이도 뜻이 있는 형식인가 (LRC는 아니다)."""
        super().__init__(parent)
        self.setWindowTitle("가사가 빠진 채 저장됩니다")
        self.resize(620, 380)
        self.choice = CANCEL
        self.issues = list(issues)
        lost = [i for i in self.issues if i.lost]
        lay = QVBoxLayout(self)
        head = QLabel(f"파일에 들어가지 않거나 다르게 적히는 가사가 {len(lost)}개 있습니다.")
        head.setWordWrap(True)
        lay.addWidget(head)
        lay.addWidget(hint("\n".join(summary(self.issues))))
        self.table = table(("시각", "가사", "이유", "성부"), stretch=2)
        fill(self.table, [(fmt_time(i.start + offset) if i.start is not None else "—", i.text, i.label, i.voice) for i in self.issues], list(range(len(self.issues))))
        lay.addWidget(self.table, 1)
        lay.addWidget(hint("프로그램이 가사를 만들거나 다른 성부에서 가져와 채우지는 않습니다."))
        self.fix = button("취소하고 수정", primary=True)
        self.go = button("해당 구간으로 이동", "표에서 고른 가사의 자리로 피아노 롤을 옮깁니다")
        self.drop = button("가사 없이 내보내기", "가사를 모두 빼고 음표만 저장합니다")
        self.partial = button("연결된 가사만 내보내기", "지금 연결된 가사만 넣고 저장합니다")
        self.drop.setVisible(can_drop)
        row = QHBoxLayout()
        row.addWidget(self.go)
        row.addStretch(1)
        for b in (self.drop, self.partial, self.fix):
            row.addWidget(b)
        lay.addLayout(row)
        for b, c in ((self.fix, CANCEL), (self.go, JUMP), (self.drop, NO_LYRICS), (self.partial, PARTIAL)):
            b.setAutoDefault(b is self.fix)
            b.clicked.connect(lambda _on=False, c=c: self._pick(c))
        self.table.itemSelectionChanged.connect(self._sync)
        k = next((k for k, i in enumerate(self.issues) if i.start is not None), None)
        if k is not None:
            pick_row(self.table, k)
        self._sync()

    def current(self) -> Issue | None:
        i = row_data(self.table)
        return self.issues[i] if i is not None else None

    def _sync(self) -> None:
        i = self.current()
        self.go.setEnabled(i is not None and i.start is not None)

    def _pick(self, choice: str) -> None:
        self.choice = choice
        self.done(QDialog.DialogCode.Rejected if choice in (CANCEL, JUMP) else QDialog.DialogCode.Accepted)


def ask(issues, can_drop: bool, offset: float, parent) -> tuple[str, Issue | None]:
    dlg = LyricWarning(issues, can_drop, offset, parent)
    dlg.exec()
    return dlg.choice, dlg.current()
