"""표에서 줄 하나를 코드로 고른다 (v0.9.9)."""

from PySide6.QtCore import QItemSelectionModel
from PySide6.QtWidgets import QTableWidget


def pick_row(t: QTableWidget, r: int) -> None:
    """그 줄만 고른다. QTableWidget.selectRow는 지금 눌린 키를 본다. 여러 줄을 고를 수 있는 표에서 Shift가 눌려 있으면 아무것도 고르지 않고
    Ctrl이면 이미 고른 줄을 푼다. 그래서 Ctrl+Z로 검토 목록이 다시 채워질 때 고르던 항목이 풀렸다."""
    index = t.model().index(r, 0)
    if index.isValid():
        f = QItemSelectionModel.SelectionFlag
        t.selectionModel().setCurrentIndex(index, f.NoUpdate)  # 고른 줄이 바뀌었다는 신호를 받는 쪽이 지금 줄(currentRow)을 읽는다. 먼저 옮긴다
        t.selectionModel().select(index, f.ClearAndSelect | f.Rows)
