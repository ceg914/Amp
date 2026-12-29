"""저장하면 음표나 가사를 잃을 때 멈추고 묻는 창 (v0.7.4.3). 메인 보컬과 화음 성부가 함께 쓴다.

기본은 취소하고 고치는 것이다. 앞 음표를 줄이면 풀리는 자리만 남았을 때, 바뀔 시작·끝·길이를 보고 이번 파일에만 동의할 수 있다.
"""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QVBoxLayout

from amp.app.widgets.harmony_panel import button, fill, fmt_time, hint, row_data, table
from amp.app.widgets.rows import pick_row
from amp.export.guard import GRID, Block, summary

CANCEL, JUMP, ACCEPT = "cancel", "jump", "accept"


class GuardDialog(QDialog):
    def __init__(self, blocks: Sequence[Block], offset: float = 0.0, scope: str = "", parent=None) -> None:
        """scope: 여러 파일을 함께 저장할 때 막힌 파일과 문제없는 파일."""
        super().__init__(parent)
        self.setWindowTitle("저장하면 음표나 가사를 잃습니다")
        self.resize(960, 420)
        self.choice = CANCEL
        self.blocks = list(blocks)
        lay = QVBoxLayout(self)
        head = QLabel(f"아직 저장하지 않았습니다. 확인할 자리가 {len(self.blocks)}곳 있습니다.")
        head.setWordWrap(True)
        lay.addWidget(head)
        lay.addWidget(hint("\n".join([*summary(self.blocks), *([scope] if scope else [])])))
        self.table = table(("시각", "성부", "이유", "음표", "동의하면 바뀌는 길이"), stretch=3)
        fill(self.table, [(fmt_time(b.start + offset), b.voice or "메인 보컬", b.label, b.text, _cut(b, offset)) for b in self.blocks], list(range(len(self.blocks))))
        lay.addWidget(self.table, 1)
        fixable = all(b.fixable for b in self.blocks)
        self.fix = button("취소하고 수정", primary=True)
        self.go = button("해당 음표로 이동", "표에서 고른 음표를 피아노 롤에서 골라 보여 줍니다")
        grid = any(b.kind == GRID for b in self.blocks)
        self.accept_cut = button("이번 파일만 이대로 줄이기" if not grid else "이번 파일만 이대로 저장",
                                 "표에 적힌 만큼만 바꾼 파일을 만들어 저장합니다. 프로젝트의 음표와 보호 설정은 바뀌지 않습니다")
        self.accept_cut.setEnabled(fixable)
        lay.addWidget(hint("프로젝트의 음표와 보호 설정(Strict)은 바꾸지 않습니다. 동의는 지금 만든 파일에만 쓰고, 음표나 설정을 고치면 다시 묻습니다." if fixable else
                           "줄여서 풀 수 없는 자리가 있어 이대로는 저장할 수 없습니다. 음표를 고치거나 다른 형식을 고르세요."))
        row = QHBoxLayout()
        row.addWidget(self.go)
        row.addStretch(1)
        row.addWidget(self.accept_cut)
        row.addWidget(self.fix)
        lay.addLayout(row)
        self.go.clicked.connect(lambda: self._done(JUMP))
        self.accept_cut.clicked.connect(lambda: self._done(ACCEPT))
        self.fix.clicked.connect(self.reject)
        self.table.itemDoubleClicked.connect(lambda _it: self._done(JUMP))
        pick_row(self.table, 0)
        self.fix.setDefault(True)

    def _done(self, choice: str) -> None:
        self.choice = choice
        self.accept()

    def current(self) -> Block | None:
        i = row_data(self.table)
        return self.blocks[i] if i is not None and i < len(self.blocks) else None


def _cut(b: Block, offset: float) -> str:
    if b.cut is None:
        return b.cut_text()
    s, old, new = b.cut
    return f"시작 {s + offset:.3f} · 끝 {old + offset:.3f} → {new + offset:.3f}초 · 길이 {old - s:.3f} → {new - s:.3f}초"


def ask(blocks: Sequence[Block], offset: float = 0.0, scope: str = "", parent=None) -> tuple[str, Block | None]:
    d = GuardDialog(blocks, offset, scope, parent)
    d.exec()
    return d.choice, d.current()
