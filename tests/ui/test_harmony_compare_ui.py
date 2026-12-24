"""화음 결과 비교·검토·반영 화면 (v0.7.4.3). 버튼과 키로 움직이고 화면에 보이는 것을 확인한다."""

from collections import Counter

import numpy as np
import soundfile as sf
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QDialogButtonBox, QMessageBox

from amp.app import harmony_controller as HC
from amp.app.harmony_dialogs import ApplyDialog
from amp.devtools.synth import SR, sung
from amp.engine.harmony import edits as E
from tests.ui.test_harmony_ui import result, win  # noqa: F401
from tests.ui.test_main_window import create

OTHER = [[(1.0, 1.8, 72), (1.9, 2.7, 74), (2.8, 3.6, 77)], [(1.0, 1.8, 64), (2.8, 3.6, 67)]]


def compare(h, b="r2", rows=OTHER, meta=None):
    h.apply(h.current(), E.apply_result(h.current(), result(b, rows, meta=meta), E.SEPARATE))
    p = h.interval_page
    p.side_a.setCurrentIndex(p.side_a.findData("r1"))
    p.side_b.setCurrentIndex(p.side_b.findData(b))
    p.compare.click()
    return p


def test_difference_list_moves_both_rolls_and_the_playhead(qtbot, win):  # noqa: F811
    w, h = win, win.harmony
    h.set_active(True)
    p = compare(h)
    kinds = [p.diffs.item(i, 2).text() for i in range(p.diffs.rowCount())]
    assert kinds == ["한쪽만 감지", "피치 차이"] and "확인할 차이" in p.result.text()
    p.both.click()
    assert h.mode == HC.SIDES and len(h._side_rows) == 2 and h.view not in h.shown_views()
    views = [r.view for r in h._side_rows]
    assert [len(v.roll.ghosts) for v in views] == [2, 2] and all(len(v.roll.region_items) == 2 for v in views)
    assert {g.color for g in views[0].roll.ghosts} == {g.color for g in views[1].roll.ghosts}  # 짝지은 성부는 같은 색
    before = h.current()
    w.act_zoom_in.trigger()
    qtbot.keyClick(w, Qt.Key.Key_PageDown, Qt.KeyboardModifier.AltModifier)
    assert p.diffs.currentRow() == 0 and abs(w.current_time() - 1.9) < 0.02 and "A에서만" in p.detail.text()
    qtbot.keyClick(w, Qt.Key.Key_PageDown, Qt.KeyboardModifier.AltModifier)
    assert p.diffs.currentRow() == 1 and abs(w.current_time() - 2.8) < 0.02
    qtbot.keyClick(w, Qt.Key.Key_PageDown, Qt.KeyboardModifier.AltModifier)
    assert p.diffs.currentRow() == 1  # 끝에서 멈춘다
    assert len({v.horizontalScrollBar().value() for v in views}) == 1 and len({v.visible_time_range() for v in views}) == 1
    mid = [v.mapToScene(v.viewport().rect().center()).y() for v in views]
    assert abs(mid[0] - mid[1]) < views[0].mapper.row_height  # 세로로도 같은 음 근처를 본다
    t0, t1 = views[0].visible_time_range()
    assert t0 <= 2.8 <= t1
    qtbot.keyClick(w, Qt.Key.Key_PageUp, Qt.KeyboardModifier.AltModifier)
    assert p.diffs.currentRow() == 0
    for v in views:  # 보기 전용
        qtbot.mouseDClick(v.viewport(), Qt.MouseButton.LeftButton, pos=v.viewport().rect().center())
        qtbot.keyClick(v, Qt.Key.Key_Delete)
    assert h.current() is before
    h.show_page(p)
    p.diffs.setFocus()
    stops = []
    w.act_stop.triggered.connect(lambda *_a: stops.append(1))
    qtbot.keyClick(p.diffs, Qt.Key.Key_Escape)
    assert stops == [1] and h._compare is not None  # Esc는 전부터 재생 정지다
    qtbot.keyClick(p.diffs, Qt.Key.Key_End, Qt.KeyboardModifier.AltModifier)
    assert h._compare is None and h.mode == HC.OVERLAY and not h._side_rows and p.diffs.rowCount() == 0
    assert h.current() is before and h.view in h.shown_views() and not h.act_next_diff.isEnabled()


def test_leaving_and_reopening_the_side_view(qtbot, win):  # noqa: F811
    h = win.harmony
    h.set_active(True)
    h.view_mode.setCurrentIndex(h.view_mode.findData(HC.SIDES))  # 비교 전에는 고를 수 없고 이유를 말한다
    assert h.mode == HC.OVERLAY and not h._side_rows
    p = compare(h)
    p.both.click()
    h.set_active(False)
    assert not h._side_rows and win.view.timeline_owner
    h.set_active(True)
    assert h.mode == HC.SIDES and len(h._side_rows) == 2
    h.view_mode.setCurrentIndex(h.view_mode.findData(HC.SPLIT))
    assert not p.both.isChecked() and not h._side_rows


def test_editing_after_compare_marks_it_stale_and_other_source_is_told(qtbot, win):  # noqa: F811
    h = win.harmony
    p = compare(h, meta={"input": {"hash": "다른 소리"}, "model": {"id": "harmonic_v2", "name": "시험", "version": "1"}})
    assert "분석한 소리가 다릅니다" in p.result.text() and "근거로 쓰지 마세요" in p.result.text()
    p.side_a.setCurrentIndex(p.side_a.findData("work"))
    p.compare.click()
    assert p.stale.isHidden()
    h.doc.move_notes([h.doc.score.notes()[0].id], 0.0, 1)
    h.refresh()
    assert not p.stale.isHidden() and "바뀌었습니다" in p.stale.text()
    p.compare.click()
    assert p.stale.isHidden()
    h.remove_region(h.current().region_id)
    assert h._compare is None and p.diffs.rowCount() == 0


def test_model_state_and_settings_entry(qtbot, win, monkeypatch):  # noqa: F811
    h, seen = win.harmony, []
    h.refresh()
    text = h.analyze_page.model_state.text()
    assert "비상업" in text and "미연결" in text and "실행하지 않습니다" in text
    monkeypatch.setattr(win, "show_model_manager", lambda mid="": seen.append(mid))
    h.analyze_page.model_settings.click()
    assert seen == ["m0tet"]


def test_failed_model_offers_the_default_without_switching_silently(qtbot, win, monkeypatch):  # noqa: F811
    w, h = win, win.harmony
    page = h.analyze_page
    page.set_span(1.0, 3.6)
    page.backend.setCurrentIndex(page.backend.findData("harmonic_v3"))
    before = w.doc.project.harmony
    runs = []

    def broken(start, end, settings, force=False):
        runs.append(settings.backend)
        if settings.backend == "harmonic_v3":
            return w.session._submit("화음 구간 분석", lambda _p, _t: (_ for _ in ()).throw(RuntimeError("메모리가 모자랍니다")))
        return None

    monkeypatch.setattr(w.session, "run_harmony", broken)
    page.run_again.click()
    qtbot.waitUntil(lambda: getattr(h, "failed_box", None) is not None and h.failed_box.isVisible(), timeout=10_000)
    box = h.failed_box
    assert box.text() == "선택한 모델을 실행할 수 없습니다. 기존 분석 결과는 그대로 남아 있습니다." and "메모리" in box.informativeText()
    assert [b.text() for b in box.buttons()].count("Harmonic v2로 분석") == 1 and "모델 설정 열기" in [b.text() for b in box.buttons()]
    assert runs == ["harmonic_v3"] and w.doc.project.harmony is before  # 몰래 다른 방식으로 넘어가지 않는다
    qtbot.waitUntil(lambda: not w.session.busy, timeout=10_000)
    next(b for b in box.buttons() if b.text() == "Harmonic v2로 분석").click()
    assert runs == ["harmonic_v3", "harmonic_v2"] and page.backend.currentData() == "harmonic_v2"
    assert isinstance(box, QMessageBox)


def test_compare_same_range_keeps_the_working_copy(qtbot, make_window, tmp_path):
    a = sung([(1.0, 2.0, 72), (2.1, 3.2, 74)], 6.0, vibrato_cents=15)
    b = sung([(1.0, 2.0, 64), (2.1, 3.2, 67)], 6.0, vibrato_cents=15)
    y = 0.5 * (a + b) / max(1e-9, np.abs(a + b).max())
    path = tmp_path / "두 목소리.wav"
    sf.write(path, np.stack([y, y], 1), SR)
    w = make_window()
    create(qtbot, w, str(path))
    qtbot.waitUntil(lambda: not w.session.busy, timeout=20_000)
    h, page = w.harmony, w.harmony.analyze_page
    page.compare_same.click()
    assert not w.session.busy  # 화음 결과가 없으면 할 일이 없다
    h.request_span(0.8, 3.4)
    page.run_new.click()
    qtbot.waitUntil(lambda: h.current() is not None or "못했" in page.status.text(), timeout=120_000)
    qtbot.waitUntil(lambda: not w.session.busy, timeout=10_000)
    r = h.current()
    count = h.space().stack.count()
    page.compare_same.click()
    assert not w.session.busy and len(h.current().results) == 1  # 방식·설정이 같으면 돌리지 않는다
    page.set_span(1.0, 2.0)  # 화면의 범위와 상관없이 바탕 결과의 구간을 쓴다
    page.backend.setCurrentIndex(page.backend.findData("harmonic_v3"))
    page.compare_same.click()
    assert w.session.busy
    qtbot.waitUntil(lambda: h._compare is not None, timeout=120_000)
    now, p = h.current(), h.interval_page
    assert now.voices == r.voices and len(now.results) == 2 and h.space().stack.count() == count
    new = now.results[-1] if now.results[-1].result_id != r.results[0].result_id else now.results[0]
    assert (new.start, new.end) == (r.start, r.end) and new.settings.backend == "harmonic_v3"
    assert p.side_a.currentData() == r.results[0].result_id and p.side_b.currentData() == new.result_id
    assert "소리가 다릅니다" not in p.result.text() and w.right_tabs.currentWidget() is h.tabs
    qtbot.waitUntil(lambda: not w.session.busy, timeout=10_000)
    page.compare_same.click()  # 같은 조건을 한 번 더: 결과가 늘지 않는다
    qtbot.waitUntil(lambda: not w.session.busy, timeout=60_000)
    assert len(h.current().results) == 2


def test_compare_result_for_a_deleted_region_or_other_project_is_dropped(qtbot, win):  # noqa: F811
    w, h = win, win.harmony
    rid, project, before = h.current().region_id, w.doc.project, w.doc.project.harmony
    h._on_compare_result(result("r9"), rid, "r1", object())
    assert w.doc.project.harmony is before and h._compare is None
    h.remove_region(rid)
    h._on_compare_result(result("r9"), rid, "r1", project)
    assert not h.state.regions and "지워" in h.analyze_page.status.text()


def test_apply_dialog_shows_counts_and_needs_consent_to_drop_edits(qtbot, win):  # noqa: F811
    h = win.harmony
    n = h.doc.score.notes()
    h.doc.move_notes([n[1].id], 0.0, 1)
    dlg = ApplyDialog(h.current(), result("r2", OTHER), win)
    qtbot.addWidget(dlg)
    ok = dlg.box.button(QDialogButtonBox.StandardButton.Ok)
    assert dlg.mode == E.PROTECT and ok.isEnabled() and dlg.consent.isHidden() and dlg.counts.text().startswith("유지 1 · 추가 ")
    dlg.radios[E.REPLACE].click()
    assert not ok.isEnabled() and not dlg.consent.isHidden() and "1개를 지웁니다" in dlg.consent.text()
    dlg.consent.click()
    assert ok.isEnabled()
    dlg.radios[E.PROTECT].click()
    dlg.radios[E.REPLACE].click()
    assert not ok.isEnabled()  # 방식을 바꾸면 다시 확인한다
    dlg.radios[E.SEPARATE].click()
    assert ok.isEnabled() and dlg.counts.isHidden()


def test_new_shortcuts_do_not_collide(qtbot, win):  # noqa: F811
    seqs = Counter(s.toString() for a in win.findChildren(QAction) for s in a.shortcuts() if a.shortcutContext() != Qt.ShortcutContext.WidgetWithChildrenShortcut)
    assert seqs[HC.NEXT_DIFF] == seqs[HC.PREV_DIFF] == seqs[HC.END_DIFF] == seqs["Esc"] == 1
