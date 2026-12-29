"""v0.9.0 T141~T144: 첫 화면과 다음 할 일, 듣는 것과 고치는 것, 작은 화면, 키보드·초점."""

from __future__ import annotations

from dataclasses import replace

import pytest
from PySide6.QtCore import QRect, QSize, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QAbstractButton, QLabel, QMessageBox, QScrollArea

from amp.app import qt_korean
from amp.app.autosave import AutosaveManager
from amp.app.guide_controller import fit_rect, heard
from amp.app.main_window import MainWindow
from amp.app.widgets.fold import Fold
from amp.lyrics import guard as GD
from amp.lyrics.model import SyllableTiming
from tests.ui.test_main_window import create


def _calm(qtbot, w):
    qtbot.wait(120)


def _lyrics(w, text="가나다", timed=True):
    doc = w.doc
    st = GD.set_text(doc.lyrics, text)
    if timed:
        st = replace(st, alignment=st.alignment.with_timings({s.id: SyllableTiming(0.5 + 0.3 * k, 0.7 + 0.3 * k, 0.8, "model", "inferred") for k, s in enumerate(st.text.syllables)}))
    doc.push_lyrics(st, "가사")


# --- T141 첫 실행 --------------------------------------------------------------------------------

def test_t141_first_screen_has_two_clear_doors_and_disappears_after_opening(qtbot, make_window, song):
    w = make_window("a")
    _calm(qtbot, w)
    p = w.start_page
    assert p.isVisible() and p.open_audio.isVisible() and p.open_project.isVisible() and not p.recent.isVisible()
    assert p.open_audio.hasFocus() and not w.guide.box.isVisible()
    asked = []
    w.act_new.triggered.disconnect()
    w.act_new.triggered.connect(lambda: asked.append("new"))
    QTest.keyClick(p.open_audio, Qt.Key.Key_Space)
    assert asked == ["new"]
    create(qtbot, w, song)
    _calm(qtbot, w)
    assert not p.isVisible() and w.view.isVisible() and w.guide.box.isVisible() and w.guide.box.buttons[0].text() == "보컬 분석 실행"
    root = str(w.session.folder.root)
    w.session.close()
    _calm(qtbot, w)
    assert p.isVisible() and p.recent.count() == 1 and p.recent.item(0).data(Qt.ItemDataRole.UserRole) == root
    p.recent.itemActivated.emit(p.recent.item(0))
    qtbot.waitUntil(lambda: w.session.audio is not None, timeout=8000)
    assert str(w.session.folder.root) == root


def test_t141_box_follows_the_work_and_save_state(qtbot, make_window, song):
    w = make_window("a")
    create(qtbot, w, song)
    g = w.guide
    w.doc.add_note(0.5, 0.8, 60)
    w.doc.add_note(0.9, 1.2, 62)
    _calm(qtbot, w)
    assert g.box.keys[0] == "lyrics" and "● 저장하지 않은 변경 있음" == g.box.saved.text() and g.box.save.isVisible()
    g.box.buttons[0].click()
    assert w.side_panel() is w.lyrics_panel and w.lyrics_panel.editor.hasFocus()
    _lyrics(w, timed=False)
    _calm(qtbot, w)
    assert g.box.keys[0] == "align" and "3음절 가운데 3음절" in g.box.text.text()
    _lyrics(w)
    _calm(qtbot, w)
    assert g.box.keys[0] in ("review", "export")
    g.box.save.click()
    _calm(qtbot, w)
    assert g.box.saved.text().startswith("✓ 저장됨 ") and not g.box.save.isVisible() and not w.doc.is_dirty


def test_t141_running_task_offers_cancel(qtbot, make_window, song):
    w = make_window("a")
    create(qtbot, w, song)
    import threading

    gate = threading.Event()
    w.session._track_analysis(w.session._submit("보컬 분석", lambda progress, token: gate.wait(10)))
    _calm(qtbot, w)
    try:
        assert w.guide.box.keys[0] == "cancel" and "보컬 분석 중입니다" in w.guide.box.text.text()
    finally:
        gate.set()
    qtbot.waitUntil(lambda: not w.session.busy, timeout=5000)
    _calm(qtbot, w)
    assert w.guide.box.keys[0] == "analyze"


# --- T142 듣는 것과 고치는 것 ----------------------------------------------------------------------

def test_t142_listening_and_editing_targets_are_named_apart(qtbot, make_window, song):
    w = make_window("a")
    create(qtbot, w, song)
    _calm(qtbot, w)
    assert "고치는 것 <b>메인 보컬" in w.guide.context.text() and "듣는 것 <b>원본" in w.guide.context.text()
    audio = w.session.audio
    w.player.set_track("vocals", audio)
    w.player.set_track("instrumental", audio)
    w.player.set_track_state("vocals", solo=True)
    _calm(qtbot, w)
    assert "듣는 것 <b>보컬" in w.guide.context.text() and "고치는 것 <b>메인 보컬" in w.guide.context.text()
    w.player.set_track_state("vocals", solo=False, mute=True)
    w.player.set_track_state("original", mute=True)
    w.player.set_track_state("instrumental", mute=True)
    _calm(qtbot, w)
    assert "모두 음소거" in w.guide.context.text() and heard(w.player) == []
    _lyrics(w)
    st = w.doc.lyrics
    w.doc.push_lyrics(GD.lock(st, [st.text.syllables[0].id]), "잠금")
    _calm(qtbot, w)
    assert "잠근 음절 1" in w.guide.context.text()
    w.statusBar().showMessage("아주 긴 안내 " * 30)
    assert w.guide.context.isVisible() and w.guide.context.width() >= w.guide.context.sizeHint().width()


# --- T143 화면 크기 -------------------------------------------------------------------------------

@pytest.mark.parametrize("area", [(1366, 720), (1093, 566), (911, 464), (683, 336), (1920, 1032)])
def test_t143_window_opens_inside_the_screen(area):
    r = fit_rect(QSize(1440, 860), QRect(100, 50, *area))
    assert r.width() <= area[0] and r.height() + 34 <= area[1] and r.x() >= 100 and r.y() >= 84


def test_t143_small_window_keeps_every_panel_reachable(qtbot, make_window, song):
    """논리 1093×566 = 1366×768 화면 125%에서 작업 표시줄을 뺀 자리."""
    w = make_window("a")
    create(qtbot, w, song)
    assert w.minimumSizeHint().width() <= 1093 and w.minimumSizeHint().height() <= 532
    w.resize(1093, 532)
    _calm(qtbot, w)
    assert w.size() == QSize(1093, 532)
    for tabs in (w.song_tabs, w.instrument_tabs):
        for i in range(tabs.count()):
            page = tabs.widget(i)
            assert isinstance(page, QScrollArea) or page.findChild(QScrollArea, "panel_scroll") is not None, tabs.tabText(i)
    for b in (w.analyze_button, w.guide.box.buttons[0], w.log_button):
        assert not b.visibleRegion().isEmpty()
    narrow = w.view.width()
    assert w.view.height() >= 150
    QTest.keyClick(w, Qt.Key.Key_F9)
    _calm(qtbot, w)
    assert not w.right_tabs.isVisible() and w.view.width() > narrow + 300
    w.show_side_panel(w.lyrics_panel)
    assert w.right_tabs.isVisible() and w.guide.act_right.isChecked()


def test_t143_narrow_screen_starts_with_the_right_panel_folded(qtbot, make_window, monkeypatch):
    from PySide6.QtGui import QScreen

    monkeypatch.setattr(QScreen, "availableGeometry", lambda s: QRect(0, 0, 960, 492))  # 1920×1080의 200%
    w = make_window("a")
    _calm(qtbot, w)
    assert w.width() <= 960 and not w.right_tabs.isVisible() and not w.guide.act_right.isChecked()
    w.show_side_panel(w.lyrics_panel)
    assert w.right_tabs.isVisible()


def test_t143_range_bar_wraps_instead_of_overlapping(qtbot, make_window, song):
    w = make_window("a")
    create(qtbot, w, song)
    for k in range(3):
        w.doc.add_note(0.5 + 0.3 * k, 0.7 + 0.3 * k, 60)
    _lyrics(w)
    w.resize(1093, 532)
    assert w.range_fit.open([s.id for s in w.doc.lyrics.text.syllables])
    _calm(qtbot, w)
    bar = w.range_fit.bar
    buttons = [b for b in bar.findChildren(QAbstractButton) if b.isVisible() and b.text()]
    rects = [QRect(b.mapTo(bar, b.rect().topLeft()), b.size()) for b in buttons]
    assert len(buttons) >= 9 and all(bar.rect().contains(r) for r in rects)
    assert not any(a.intersects(b) for i, a in enumerate(rects) for b in rects[i + 1:])
    assert w.width() == 1093 and w.view.height() >= 90 and not w.right_tabs.isVisible()  # 좁아서 오른쪽을 접음
    w.range_fit.close()
    assert w.right_tabs.isVisible()
    w.resize(1366, 734)
    assert w.range_fit.open([s.id for s in w.doc.lyrics.text.syllables])
    _calm(qtbot, w)
    bar.set_note("가사 줄의 점선이 전, 실선이 후입니다.")
    bar.result.show()
    _calm(qtbot, w)
    rects = [QRect(b.mapTo(bar, b.rect().topLeft()), b.size()) for b in bar.findChildren(QAbstractButton) if b.isVisible() and b.text()]
    assert w.right_tabs.isVisible() and not any(a.intersects(b) for i, a in enumerate(rects) for b in rects[i + 1:])


def test_t142_new_stems_do_not_double_the_song(qtbot, make_window, song):
    """분리한 직후 원본+보컬+반주가 함께 들려 같은 노래가 두 배로 더해지던 것 (0.8.7까지)."""
    w = make_window("a")
    create(qtbot, w, song)
    s, a = w.session, w.session.audio
    s._quiet_new_stems()
    s._set_stems({"vocals": a, "instrumental": a})
    _calm(qtbot, w)
    assert heard(w.player) == ["원본"] and w.tracks.rows["vocals"].mute.isChecked()
    w.tracks.rows["vocals"].solo.click()
    _calm(qtbot, w)
    assert heard(w.player) == ["보컬"] and "⚠" not in w.guide.context.text()
    w.tracks.rows["vocals"].solo.click()
    w.tracks.rows["vocals"].mute.click()
    _calm(qtbot, w)
    assert heard(w.player) == ["원본", "보컬"] and "⚠ 겹쳐 들림" in w.guide.context.text()
    s._quiet_new_stems()  # 다시 분석해도 사용자가 정한 상태는 그대로
    assert heard(w.player) == ["원본", "보컬"]


def test_t142_applied_lyrics_are_not_called_unsaved_editing(qtbot, make_window, song):
    w = make_window("a")
    create(qtbot, w, song)
    w.lyrics_panel.editor.setPlainText("가나 \n다라\n\n")
    assert "편집 중" in w.lyrics_panel.text_status.text()
    w.lyrics_panel.apply_text.click()
    _calm(qtbot, w)
    assert len(w.doc.lyrics.text.lines) == 2 and "편집 중" not in w.lyrics_panel.text_status.text()


def test_t143_dialogs_fit_a_low_screen(qtbot, make_window, monkeypatch):
    from PySide6.QtGui import QScreen
    from PySide6.QtWidgets import QDialog

    w = make_window("a")
    monkeypatch.setattr(QScreen, "availableGeometry", lambda s: QRect(0, 0, 1366, 720))
    d = QDialog(w)
    d.resize(1120, 760)
    d.show()
    _calm(qtbot, w)
    assert d.height() <= 686 and d.width() == 1120
    d.close()


def test_t143_notes_stay_in_view_when_reopened_on_a_smaller_screen(qtbot, make_window, song):
    w = make_window("a")
    create(qtbot, w, song)
    w.doc.add_note(0.5, 0.8, 60)
    w.resize(1100, 540)
    _calm(qtbot, w)
    ui = w._ui_state() | {"scroll_y": 0, "view_h": 700}
    w._restore_scroll(ui)
    assert w.view.content_in_view()


# --- T144 키보드·초점·색에 기대지 않는 표시 -----------------------------------------------------------

def test_t144_focus_is_drawn_and_differs_from_checked(qtbot, qapp, make_window, song, monkeypatch):
    from amp.app import theme

    old = qapp.styleSheet()
    qapp.setStyleSheet(theme.stylesheet())
    try:
        _focus_marks(qtbot, make_window("a"), song)
    finally:
        qapp.setStyleSheet(old)


def _focus_marks(qtbot, w, song):
    create(qtbot, w, song)
    w.activateWindow()
    _calm(qtbot, w)
    for b in (w.guide.box.buttons[0], w.tracks.mute_all, w.inspector.analysis.advanced.header):
        w.view.setFocus()
        plain = b.grab().toImage()
        b.setFocus(Qt.FocusReason.TabFocusReason)
        qtbot.waitUntil(b.hasFocus, timeout=1000)
        lit = b.grab().toImage()
        assert plain.size() == lit.size()
        n = sum(plain.pixel(x, y) != lit.pixel(x, y) for x in range(plain.width()) for y in range(plain.height()))
        assert n >= 2 * plain.width(), b.text()


def test_t144_folds_open_by_keyboard_and_tell_hidden_changes(qtbot, make_window, song):
    w = make_window("a")
    panel = w.inspector.analysis
    f: Fold = panel.advanced
    assert not f.is_open and not panel.min_note.isVisibleTo(panel) and f.mark == ""
    f.header.setFocus()
    QTest.keyClick(f.header, Qt.Key.Key_Space)
    assert f.is_open and panel.min_note.isVisibleTo(panel) and f.header.accessibleName().startswith("고급 설정 펼침")
    panel.min_note.setValue(panel.min_note.value() + 40)
    f.set_open(False)
    assert f.mark == "처음 값과 다른 것 1개" and f.mark in f.header.text() and panel.settings().min_note_ms == panel.min_note.value()


def test_t144_dictation_is_apart_from_aligning_known_lyrics(qtbot, make_window, song):
    lp = make_window("a").lyrics_panel
    order = [lp.widget().layout().itemAt(i).widget() for i in range(lp.widget().layout().count())]
    at = {k: next(i for i, x in enumerate(order) if x is not None and (x is v or x.isAncestorOf(v))) for k, v in
          {"edit": lp.editor, "align": lp.alignment_group, "dictate": lp.recognition_group}.items()}
    assert at["edit"] < at["align"] < at["dictate"]
    assert lp.alignment_group.isVisibleTo(lp) and not lp.recognition_group.isVisibleTo(lp) and "실험" in lp.dictation.header.text()


def test_t144_qt_buttons_speak_korean(qtbot, make_window):
    make_window("a")
    b = QMessageBox(QMessageBox.Icon.Critical, "제목", "내용")
    qtbot.addWidget(b)
    b.setDetailedText("x")
    b.setStandardButtons(QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel)
    texts = {x.text() for x in b.buttons()}
    assert texts == {"확인", "취소", "자세히…"} and all(qt_korean.WORDS.values())


# --- 복구 창: 지우지 않는다 --------------------------------------------------------------------------

@pytest.mark.parametrize("answer, left", [("later", 2), ("restore", 1), ("delete", 0)])
def test_recovery_files_are_kept_unless_told_to_delete(qtbot, make_window, song, monkeypatch, answer, left):
    w = make_window("a")
    folder = create(qtbot, w, song)
    d = w.autosave.directory
    for k in range(2):
        m = AutosaveManager(w.doc, d, 3_600_000)
        w.doc.add_note(0.5 + k, 0.8 + k, 64)
        assert m.save_now()
        m._timer.stop()
        m._lock.unlock()
    w.doc.mark_saved(w.doc.file_path or "")
    w.session.close()
    other = MainWindow(recovery_dir=d, autosave_interval_ms=3_600_000, projects_root=str(folder.root.parent))
    other.errors = []
    qtbot.addWidget(other)
    assert len(AutosaveManager.find_orphans(d)) == 2
    monkeypatch.setattr(MainWindow, "_ask_recovery", lambda self, entries: answer)
    other.check_recovery()
    assert len(AutosaveManager.find_orphans(d)) == left
    assert (other.session.folder is not None) == (answer == "restore")
    other.doc.mark_saved("")
    other.close()


def test_status_words_do_not_rely_on_color(qtbot, make_window, song):
    w = make_window("a")
    create(qtbot, w, song)
    _calm(qtbot, w)
    assert w.guide.box.saved.text()[0] in "●✓" and any("✓" in x.text() or "원본" in x.text() for x in w.tracks.findChildren(QLabel))


def test_words_outside_the_table_keep_the_original_text(qtbot, make_window):
    from PySide6.QtCore import QCoreApplication

    make_window("a")
    assert QCoreApplication.translate("QFileDialog", "Look in:") == "Look in:" and QCoreApplication.translate("X", "OK") == "확인"


def test_export_sections_are_numbered_without_gaps(qtbot, make_window, song):
    w = make_window("a")
    create(qtbot, w, song)
    w.doc.add_note(0.5, 0.8, 60)
    w.exporter.dialog()
    d = w.exporter.dlg
    for i in range(d.format.count()):
        d.format.setCurrentIndex(i)
        qtbot.wait(5)
        shown = [x for x in d._numbered() if not x.isHidden()]
        assert [int((x.title() if hasattr(x, "title") else x.text()).split(" · ")[0]) for x in shown] == list(range(1, len(shown) + 1)), d.format.currentText()
    d.reject()
