"""v0.9.2 T145~T147: 실제 편집 순서로 이어 하기, 저장하지 않은 변경과 자동 저장 복구, 글을 쓰는 동안의 단축키, 내보내기 전 손실 안내."""

from __future__ import annotations

import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QAbstractItemView, QApplication, QLineEdit, QMessageBox, QPlainTextEdit, QStackedWidget, QTextEdit

from amp.app.autosave import AutosaveManager
from amp.app.main_window import MainWindow
from amp.app.player import PlaybackState
from amp.core.model import Note
from amp.engine.harmony import edits as E
from tests.test_score_time import TEMPO
from tests.ui.test_export_preview_ui import fmt, opened, ready
from tests.ui.test_harmony_ui import result
from tests.ui.test_main_window import create
from tests.ui.test_pianoroll import drag, vpos
from tests.ui.test_protect_ui import _lyrics


@pytest.fixture
def win(qtbot, make_window, song):
    w = make_window()
    w.resize(1500, 900)
    create(qtbot, w, song)
    qtbot.waitUntil(lambda: not w.session.busy, timeout=20_000)
    w.doc._push([], [Note("p1", 1.0, 1.5, 60), Note("p2", 1.6, 2.0, 62), Note("p3", 3.0, 3.4, 64)], "준비")
    w.doc.push_lyrics(_lyrics(None, [("가", 1.0, ["p1"]), ("나", 1.6, ["p2"]), ("다", 3.0, ["p3"])]), "가사")
    w.activateWindow()
    qtbot.wait(120)
    return w


def notes(w):
    return [(n.id, round(n.start, 4), round(n.end, 4), n.pitch) for n in w.doc.score.notes()]


def links(w):
    return {k: tuple(x.note_id for x in v) for k, v in w.doc.lyrics.alignment.links.items()}


def key(w, k, mod=Qt.KeyboardModifier.NoModifier):
    QTest.keyClick(QApplication.focusWidget() or w, k, mod)
    QApplication.processEvents()


CTRL, SHIFT = Qt.KeyboardModifier.ControlModifier, Qt.KeyboardModifier.ShiftModifier


# --- T145 ----------------------------------------------------------------------------------------

def test_t145_a_real_editing_session_goes_back_and_forth_without_loss(qtbot, win):
    """여러 음표 고르기 → 스냅 바꾸며 옮기기 → 확대·이동 → 구간 반복 → 취소·다시 실행 → 저장. 같은 순서를 세 번 한다."""
    w, v = win, win.view
    first, linked = notes(w), links(w)
    v.center_on_pitch(62)
    vp = v.viewport()
    for turn in range(3):
        v.setFocus()
        QTest.mouseClick(vp, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, vpos(v, 1.25, 60))
        QTest.mouseClick(vp, Qt.MouseButton.LeftButton, CTRL, vpos(v, 1.8, 62))
        assert set(v.selected_ids()) == {"p1", "p2"}
        base = w.doc.undo_stack.index()
        w.snap_combo.setCurrentIndex(w.snap_combo.findData(0.0))  # 스냅 끔
        drag(v, vpos(v, 1.25, 60), vpos(v, 1.25, 60) + QPoint(7, 0))
        free = w.doc.score.get("p1").start - 1.0
        assert 0 < free < 0.5 and free % 0.125 > 1e-6 and w.doc.score.get("p2").start - 1.6 == pytest.approx(free)  # 함께, 같은 만큼
        w.snap_combo.setCurrentIndex(w.snap_combo.findData(0.25))
        key(w, Qt.Key.Key_Up)
        assert [w.doc.score.get(i).pitch for i in ("p1", "p2", "p3")] == [61, 63, 64] and set(v.selected_ids()) == {"p1", "p2"}
        # 확대: 가리킨 자리의 시각이 그대로 있고 고른 음표와 내용은 바뀌지 않는다
        at = QPointF(vpos(v, 1.8, 62))
        t = v.mapper.x_to_time(v.mapToScene(at.toPoint()).x())
        for d in (120, 120, 120, -120, -120, -120):
            QApplication.sendEvent(vp, QWheelEvent(at, vp.mapToGlobal(at.toPoint()).toPointF(), QPoint(), QPoint(0, d), Qt.MouseButton.NoButton, CTRL, Qt.ScrollPhase.NoScrollPhase, False))
        assert abs(v.mapper.x_to_time(v.mapToScene(at.toPoint()).x()) - t) < 3 / v.mapper.px_per_sec
        assert set(v.selected_ids()) == {"p1", "p2"} and w.doc.undo_stack.index() == base + 2
        # 고른 음표만 반복해 듣는다. 듣는 것은 고친 것이 아니다
        w.listening.loop_selected_notes()
        a, b = w.player.loop_region
        assert a <= w.doc.score.get("p1").start and b >= w.doc.score.get("p2").end and w.player.loop_enabled and w.doc.undo_stack.index() == base + 2
        w.player.stop()
        w.listening.act_loop.trigger()
        done = notes(w)
        v.setFocus()
        key(w, Qt.Key.Key_Z, CTRL)
        key(w, Qt.Key.Key_Z, CTRL)
        assert notes(w) == first and links(w) == linked
        key(w, Qt.Key.Key_Y, CTRL)
        key(w, Qt.Key.Key_Z, CTRL | SHIFT)
        assert notes(w) == done and links(w) == linked, turn
        key(w, Qt.Key.Key_Z, CTRL)
        key(w, Qt.Key.Key_Z, CTRL)
        assert notes(w) == first
    w.view.roll.select_ids(["p2"])
    key(w, Qt.Key.Key_Delete)
    assert [n[0] for n in notes(w)] == ["p1", "p3"]
    key(w, Qt.Key.Key_Z, CTRL)
    assert notes(w) == first and links(w) == linked


def test_t145_links_survive_switching_locking_and_deleting_voices(qtbot, win, make_window):
    w = win
    w.harmony.add_region(result())
    h = w.harmony
    h.set_active(True)
    a, b = (v.voice_id for v in h.current().voices)
    h.select_voice(a)
    h.apply_lyrics("산과 들")
    h.select_voice(b)
    h.apply_lyrics("바다")
    r = h.current()
    ids = [n.id for n in r.voice(b).notes]
    from dataclasses import replace

    from amp.lyrics.model import NoteLink
    st = r.voice(b).lyrics
    h.doc.push_lyrics(replace(st, alignment=st.alignment.with_links({s.id: [NoteLink(i, 0.9, "user", True)] for s, i in zip(st.text.syllables, ids)})), "연결")
    kept = h.current().voice(b)
    main = (notes(w), links(w))
    for _ in range(3):  # 성부 → 메인 → 성부로 오가며 잠그고 푼다
        h.select_voice(a)
        h.voice_list.rows[b].lock.setChecked(True)
        h.set_active(False)
        assert (notes(w), links(w)) == main
        h.set_active(True)
        h.select_voice(b)
        assert [(n.id, n.start, n.end, n.pitch) for n in h.doc.score.notes()] == [(n.id, n.start, n.end, n.pitch) for n in kept.notes]
        h.view.roll.select_ids([ids[0]])
        w.act_delete.trigger()  # 잠긴 성부는 지워지지 않는다
        assert h.current().voice(b).notes == kept.notes
        h.voice_list.rows[b].lock.setChecked(False)
    assert h._do(lambda: E.delete_voice(h.current(), a), "성부 삭제")
    left = h.current().voice(b)
    assert len(h.current().voices) == 1 and left.notes == kept.notes and left.lyrics == kept.lyrics
    h.space().stack.undo()
    assert [v.voice_id for v in h.current().voices] == [a, b] and h.current().voice(a).lyrics.text.text == "산과 들"
    assert h.current().voice(b).lyrics == kept.lyrics and (notes(w), links(w)) == main
    assert w.save()
    root = str(w.session.folder.root)
    w.close()
    w2 = make_window("w2")
    assert w2.open_project(root) is not False
    qtbot.waitUntil(lambda: w2.session.audio is not None, timeout=20_000)
    got = w2.harmony.current().voice(b)
    assert got.notes == kept.notes and got.lyrics.alignment.links == kept.lyrics.alignment.links and (notes(w2), links(w2)) == main


def test_t145_a_long_project_can_be_walked_to_its_end(qtbot, win):
    """60분, 음표 7,000개. 끝으로 가서 고치고 되돌린다. 걸린 시간은 docs/eval_v100의 긴 음원 시험이 잰다."""
    w, v = win, win.view
    w.doc._push([], [Note(f"L{k}", 10 + 0.5 * k, 10.4 + 0.5 * k, 55 + k % 12) for k in range(7000)], "긴 곡")
    v.zoom_to_fit()
    w.reveal_time(3500.0)
    w.zoom_to_span(3498.0, 3506.0)
    a, b = v.visible_time_range()
    assert a <= 3500.0 <= b and b - a < 60
    last = "L6980"  # 3500.0초
    v.center_on_pitch(w.doc.score.get(last).pitch)
    was = w.doc.score.get(last)
    QTest.mouseClick(v.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, vpos(v, 3500.2, was.pitch))
    assert v.selected_ids() == [last]
    v.setFocus()
    key(w, Qt.Key.Key_Up)
    assert w.doc.score.get(last).pitch == was.pitch + 1 and w.doc.score.get(last).start == was.start
    key(w, Qt.Key.Key_Z, CTRL)
    assert w.doc.score.get(last).pitch == was.pitch and len(w.doc.score) == 7003


# --- 글을 쓰는 동안의 단축키 ------------------------------------------------------------------------

def _show(x, w):
    p = x
    while p is not None and p is not w:
        up = p.parentWidget()
        if isinstance(up, QStackedWidget):
            up.setCurrentWidget(p)
        p = up


def test_t145_delete_in_text_and_lists_never_deletes_notes(qtbot, win):
    w = win
    before, tried = notes(w), 0
    for x in w.findChildren(QLineEdit) + w.findChildren(QPlainTextEdit) + w.findChildren(QTextEdit) + w.findChildren(QAbstractItemView):
        if x.property("notes") or x.focusPolicy() == Qt.FocusPolicy.NoFocus:
            continue
        _show(x, w)
        w.view.roll.select_ids(["p1", "p2"])
        x.setFocus()
        QApplication.processEvents()
        if QApplication.focusWidget() is not x:
            continue
        tried += 1
        for k in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            QTest.keyClick(x, k)
        assert notes(w) == before, (type(x).__name__, x.objectName(), type(x.parentWidget()).__name__)
    assert tried >= 15
    # 메뉴로 지우는 것과 피아노 롤에서 지우는 것은 그대로다
    w.lyrics_panel.editor.setFocus()
    w.view.roll.select_ids(["p1"])
    w.act_delete.trigger()
    assert [n[0] for n in notes(w)] == ["p2", "p3"]
    w.view.setFocus()
    w.view.roll.select_ids(["p2"])
    key(w, Qt.Key.Key_Backspace)
    assert [n[0] for n in notes(w)] == ["p3"]


def test_t145_typing_lyrics_uses_its_own_keys(qtbot, win):
    w = win
    e = w.lyrics_panel.editor
    _show(e, w)
    w.view.roll.select_ids(["p1", "p2", "p3"])
    before, start = notes(w), w.doc.undo_stack.index()
    e.setFocus()
    QApplication.processEvents()
    assert QApplication.focusWidget() is e
    e.selectAll()
    QTest.keyClicks(e, "abc def")
    for k in (Qt.Key.Key_Backspace, Qt.Key.Key_Delete, Qt.Key.Key_Home, Qt.Key.Key_Delete, Qt.Key.Key_Space, Qt.Key.Key_Up, Qt.Key.Key_Down, Qt.Key.Key_Left):
        QTest.keyClick(e, k)
    QTest.keyClick(e, Qt.Key.Key_A, CTRL)  # 글 전체 선택. 음표 선택이 아니다
    assert e.textCursor().selectedText() == e.toPlainText() != ""
    QTest.keyClick(e, Qt.Key.Key_X, CTRL)
    assert e.toPlainText() == "" and notes(w) == before and w.doc.undo_stack.index() == start and w.player.state == PlaybackState.STOPPED
    QTest.keyClick(e, Qt.Key.Key_Z, CTRL)  # 글의 실행 취소다
    assert e.toPlainText() != "" and w.doc.undo_stack.index() == start and set(w.view.selected_ids()) == {"p1", "p2", "p3"}


# --- T146 ----------------------------------------------------------------------------------------

def test_t146_unsaved_work_is_asked_about_and_comes_back_after_a_crash(qtbot, win, make_window, monkeypatch):
    w = win
    assert w.save()
    root, folder = str(w.session.folder.root), w.session.folder
    saved = (folder.root / "project.json").read_bytes()
    w.doc.move_notes(["p1"], 0.0, 5)
    w.doc.push_lyrics(_lyrics(None, [("라", 1.0, ["p1"]), ("마", 1.6, ["p2"]), ("바", 3.0, ["p3"])]), "가사")
    want, tied = notes(w), links(w)
    # 닫으려 하면 묻고, 취소하면 그대로 남는다
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: asked.append(a[1]) or QMessageBox.StandardButton.Cancel)
    assert w.isWindowModified() and w.guide.box.saved.text() == "● 저장하지 않은 변경 있음"
    w.close()
    assert w.isVisible() and asked == ["저장하지 않은 변경"] and notes(w) == want
    # 저장본을 건드리지 않고 자동 저장본만 쓴 뒤 앱이 죽었다
    assert w.autosave.save_now() and w.doc.is_dirty
    assert (folder.root / "project.json").read_bytes() == saved
    where = w.autosave.directory
    w.autosave._timer.stop()
    w.autosave._lock.unlock()
    monkeypatch.setattr(w.autosave, "discard", lambda: None)
    monkeypatch.setattr(w.autosave, "shutdown", lambda: None)
    w.doc.mark_saved(w.doc.file_path or "")
    monkeypatch.setattr(w.autosave, "save_now", lambda: False)
    w.session.close()
    w2 = make_window("w")  # 같은 복구 폴더
    assert w2.autosave.directory == where and len(AutosaveManager.find_orphans(where)) == 1
    told = []
    monkeypatch.setattr(MainWindow, "_ask_recovery", lambda self, entries: told.append(entries[0].original_path) or "later")
    w2.check_recovery()
    assert told == [root] and len(AutosaveManager.find_orphans(where)) == 1 and w2.doc.file_path != root  # '나중에'는 아무것도 바꾸지 않는다
    monkeypatch.setattr(MainWindow, "_ask_recovery", lambda self, entries: "restore")
    w2.check_recovery()
    qtbot.waitUntil(lambda: w2.session.audio is not None, timeout=20_000)
    assert notes(w2) == want and links(w2) == tied and w2.doc.lyrics.text.text == "라 마 바" and w2.doc.is_dirty
    assert AutosaveManager.find_orphans(where) == [] and w2.save() and not w2.doc.is_dirty


# --- T147 ----------------------------------------------------------------------------------------

def test_t147_the_dialogs_warn_before_saving_and_offer_the_other_ways(qtbot, win):
    w = win
    w.doc._push([], [Note("q1", 10.5, 10.81, 60), Note("q2", 10.93, 11.4, 62), Note("q3", 12.46, 12.8, 64), Note("q4", 12.92, 13.4, 65)], "짧은 쉼")
    w.doc._apply_tempo(TEMPO)
    d = opened(qtbot, w)
    assert not d.loss.isVisibleTo(d)
    fmt(d, "musicxml")
    ready(qtbot, d)
    qtbot.waitUntil(lambda: d.loss.isVisibleTo(d), timeout=5000)
    t = d.loss.label.text()
    assert "사라집니다" in t and "OpenUtau" in t and "사라지는 쉼" in d.state.text()
    d.loss.buttons["fine"].click()
    got = ready(qtbot, d)[0]
    assert d.score_time.currentData() == "fine" and b"<divisions>16</divisions>" in got.data and got.data.count(b"<sound tempo=") == 2  # 끝난 뒤의 템포는 적지 않는다
    assert "사라집니다" not in d.loss.label.text() and "밀립니다" in d.loss.label.text() and not d.loss.buttons["fine"].isVisibleTo(d)
    d.loss.buttons["clock"].click()
    assert ready(qtbot, d)[0].data.count(b"<sound tempo=") == 1 and not d.loss.isVisibleTo(d)
    d.score_time.setCurrentIndex(0)
    ready(qtbot, d)
    fmt(d, "midi")
    ready(qtbot, d)
    assert not d.loss.isVisibleTo(d) and "사라지는 쉼" not in d.state.text()
    d.close()
