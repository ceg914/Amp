"""키를 누른 채 표의 줄을 코드로 고르기 (v0.9.9). Ctrl+Z를 누르는 동안 앱은 표를 다시 채우고 고르던 줄을 다시 고른다."""

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QTableWidget, QTableWidgetItem, QWidget

from amp.app.review_controller import ReviewPanel
from amp.app.widgets.rows import pick_row
from amp.compare.review import ReviewItem
from tests.ui.test_harmony_ui import win  # noqa: F401
from tests.ui.test_voice_lyrics_page import ears, vl  # noqa: F401

M = Qt.KeyboardModifier
KEYS = [M.NoModifier, M.ControlModifier, M.ShiftModifier, M.ControlModifier | M.ShiftModifier]


def hold(qtbot, keys):
    w = QWidget()
    qtbot.addWidget(w)
    w.show()
    QTest.keyPress(w.windowHandle(), Qt.Key.Key_Z, keys)
    assert QGuiApplication.keyboardModifiers() == keys


def picked(t):
    return [i.row() for i in t.selectionModel().selectedRows()]


@pytest.mark.parametrize("keys", KEYS, ids=str)
def test_one_row_is_picked_whatever_key_is_down(qtbot, keys):
    t = QTableWidget(5, 2)  # 처음 값은 여러 줄 고르기다
    qtbot.addWidget(t)
    t.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
    for r in range(5):
        for c in range(2):
            t.setItem(r, c, QTableWidgetItem(f"{r}{c}"))
    seen = []
    t.itemSelectionChanged.connect(lambda: seen.append((t.currentRow(), picked(t))))
    hold(qtbot, keys)
    for r in (2, 3, 3, 0):
        pick_row(t, r)
        assert picked(t) == [r] and t.currentRow() == r
    assert seen == [(2, [2]), (3, [3]), (0, [0])]  # 신호를 받을 때 지금 줄이 이미 옮겨져 있다
    pick_row(t, 9)
    assert picked(t) == [0]


@pytest.mark.parametrize("keys", KEYS[1:], ids=str)
def test_refilling_the_voice_table_keeps_the_chosen_voice(qtbot, vl, keys):  # noqa: F811
    c, t = vl, vl.page.voices
    pick_row(t, 1)
    voice = c.voice_id()
    hold(qtbot, keys)
    for _ in range(3):
        c.refresh()
        assert picked(t) == [1] and c.voice_id() == voice


@pytest.mark.parametrize("keys", KEYS[1:], ids=str)
def test_refilling_the_review_list_keeps_the_chosen_item(qtbot, keys):
    p = ReviewPanel()
    qtbot.addWidget(p)
    rows = [(ReviewItem(key=f"k{i}", category="pitch", kind="x", start=float(i), end=i + 0.5, reason="시험", severity="medium"), "open") for i in range(4)]
    p.set_rows(rows, "")
    p.select_row(2)
    hold(qtbot, keys)
    for _ in range(3):
        p.set_rows(rows, "")
        assert p.current_key() == "k2" and len(p.selected_items()) == 1


def test_no_key_is_left_down_by_the_test_before():
    """앞의 시험이 Shift를 누른 채 끝났다. tests/ui/conftest.py가 치운다."""
    assert QGuiApplication.keyboardModifiers() == M.NoModifier
