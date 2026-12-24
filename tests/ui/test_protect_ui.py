"""보호 구간 화면 (v0.7.4.2): 레인에서 넣기·옮기기·확정·지우기, 실행 취소, 저장·다시 열기, 화음 성부별 적용."""

from types import SimpleNamespace

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QMenu

from amp.core import protect as PT
from amp.core.model import Note
from tests.ui.test_harmony_ui import result
from tests.ui.test_main_window import create


@pytest.fixture
def win(qtbot, make_window, song):
    w = make_window()
    create(qtbot, w, song)
    qtbot.waitUntil(lambda: not w.session.busy, timeout=20_000)
    w.doc._push([], [Note("p1", 1.0, 1.5, 60), Note("p2", 2.0, 2.6, 62), Note("p3", 3.0, 3.4, 64)], "준비")
    w.show()
    return w


def acoustic(*breaths):
    return SimpleNamespace(breaths=[SimpleNamespace(start=a, end=b, status=s) for a, b, s in breaths], phrases=[], breath_version="2",
                           meta={}, overrides={}, vibrato=[], boundaries=[], events=[])


def drag(qtbot, w, a, b, mod=Qt.KeyboardModifier.NoModifier):
    lane = w.protect.lane
    x = lambda t: QPoint(round(w.timeline.time_to_x(t)), lane.height() // 2)  # noqa: E731
    qtbot.mousePress(lane, Qt.MouseButton.LeftButton, mod, x(a))
    qtbot.mouseMove(lane, x((a + b) / 2))
    qtbot.mouseMove(lane, x(b))
    qtbot.mouseRelease(lane, Qt.MouseButton.LeftButton, mod, x(b))


def test_drag_adds_and_moves_spans_with_undo(qtbot, win):
    w, c = win, win.protect
    assert not c.lane.isVisible() and w.doc.project.protect is None
    c.act_lane.setChecked(True)
    assert c.lane.isVisible()
    n = w.doc.undo_stack.count()
    drag(qtbot, w, 1.55, 1.9)
    drag(qtbot, w, 2.65, 2.95, Qt.KeyboardModifier.ShiftModifier)
    a, b = c.spans()
    assert (a.kind, b.kind) == (PT.BREATH, PT.REST) and a.status == PT.CONFIRMED and a.user_edited
    assert abs(a.start - 1.55) < 0.03 and abs(a.end - 1.9) < 0.03 and w.doc.undo_stack.count() == n + 2
    assert w.view.roll.protect_spans == (a, b)
    drag(qtbot, w, a.end, 1.8)  # 끝을 끌어 줄인다
    assert abs(c.get(a.span_id).end - 1.8) < 0.03 and c.get(a.span_id).start == a.start
    w.doc.undo_stack.undo()
    assert c.get(a.span_id) == a
    qtbot.keyClick(c.lane, Qt.Key.Key_Delete)
    assert [s.span_id for s in c.spans()] == [b.span_id]
    w.doc.undo_stack.undo()
    w.doc.undo_stack.undo()
    w.doc.undo_stack.undo()
    assert c.spans() == () and w.view.roll.protect_spans == ()


def test_candidates_are_shown_confirmed_and_excluded(qtbot, win):
    w, c = win, win.protect
    w.precision.acoustics.res = acoustic((1.6, 1.9, "candidate"), (2.7, 2.95, "confirmed"))
    w.sync_analysis_lane()
    assert w.view.roll.protect_spans and all(s.status == PT.CONFIRMED for s in w.view.roll.protect_spans)  # 레인을 켜기 전에는 확정한 것만
    c.act_lane.setChecked(True)
    assert len(w.view.roll.protect_spans) == 2 and w.doc.project.protect is None  # 후보는 저장하지 않는다
    first = c.spans()[0]
    c.confirm([first.span_id])
    assert [s.status for s in c.spans()] == [PT.CONFIRMED, PT.CONFIRMED] and len(w.doc.project.protect) == 1
    c.delete([c.spans()[0].span_id])  # 자동 후보에서 온 것은 지워도 후보로 되살아나지 않게 제외로 남는다
    assert [s.status for s in c.spans()] == [PT.EXCLUDED, PT.CONFIRMED]
    c.reset([c.spans()[0].span_id])
    assert c.spans()[0].status == PT.CANDIDATE and not len(w.doc.project.protect)
    c.set_kind([c.spans()[1].span_id], PT.REST)
    assert c.spans()[1].kind == PT.REST and c.spans()[1].user_edited


def test_menu_protects_the_gap_between_notes(win):
    w, c = win, win.protect
    m = QMenu()
    w.fill_roll_menu(m, None, 1.7)
    sub = next(a for a in m.actions() if a.text() == "보호 구간").menu()
    next(a for a in sub.actions() if a.text().startswith("이 빈틈: 호흡")).trigger()
    s = c.spans()[0]
    assert (s.start, s.end, s.kind) == (1.5, 2.0, PT.BREATH) and c.lane.isVisible()
    m2 = c.build_lane_menu([s.span_id], 1.7)
    assert {"확정", "제외", "반복 듣기", "삭제"} <= {a.text() for a in m2.actions()}
    next(a for a in m2.actions() if a.text() == "삭제").trigger()
    assert c.spans() == ()


def test_loop_and_error(win):
    w, c = win, win.protect
    c.add(1.5, 1.9)
    c.lane.loopRequested.emit(1.5, 1.9)
    a, b = w.player.loop_region
    assert a <= 1.5 and b >= 1.9
    assert c.add(1.0, 1.005) is None and len(c.spans()) == 1  # 20ms보다 짧은 것은 거절


def test_saved_and_reopened(qtbot, win, make_window):
    w, c = win, win.protect
    c.add(1.5, 1.9, PT.REST)
    saved = w.doc.project.protect
    assert w.save()
    root = str(w.session.folder.root)
    w.close()
    w2 = make_window()
    w2.open_project(root)
    qtbot.waitUntil(lambda: w2.session.is_open and not w2.session.busy, timeout=20_000)
    assert w2.doc.project.protect == saved and [s.kind for s in w2.protect.spans()] == [PT.REST]
    assert not w2.doc.is_dirty


def test_harmony_voices_have_their_own_spans(win):
    w, c = win, win.protect
    c.add(1.82, 1.88)  # 메인 보컬에서 확정한 숨
    h = w.harmony
    h.add_region(result())
    v1, v2 = (v.voice_id for v in h.current().voices)
    h.select_voice(v1)
    assert c.spans() == ()  # 혼합 보컬의 숨은 저절로 들어오지 않는다
    c.add(2.72, 2.78)
    assert [s.voice_ids for s in c.spans()] == [(v1,)]
    h.select_voice(v2)
    assert c.spans() == () and h.view.roll.protect_spans == ()
    assert c.import_main(False, False) == 1 and [s.voice_ids for s in c.spans()] == [(v2,)]
    assert c.import_main(True, False) == 0  # 같은 자리는 다시 넣지 않는다
    c.apply_voices([c.spans()[0].span_id], True)
    h.select_voice(v1)
    assert [s.voice_ids for s in c.spans()] == [(), (v1,)]
    assert len(w.doc.project.protect) == 1  # 메인 보컬의 것은 그대로
    n = len(h.current().protect)
    h.space().stack.undo()
    assert len(h.current().protect) == n and [s.voice_ids for s in c.spans()] == [(v1,)]
    assert c.add(0.1, 0.4) is None  # 화음 구간 밖
    h.set_active(False)
    assert [s.start for s in c.spans()] == [1.82]


def test_harmony_menu_and_locked_view(win):
    w = win
    w.harmony.add_region(result())
    m = QMenu()
    w.harmony.fill_menu(m, w.harmony.view, None, w.harmony.view.mapToScene(w.harmony.view.viewport().rect().center()))
    texts = [a.text() for a in m.actions()]
    assert "보호 구간" in texts
    sub = next(a for a in m.actions() if a.text() == "보호 구간").menu()
    assert "메인 보컬의 호흡·쉼표 가져오기" in [a.text() for a in sub.actions()]


# --- 음절마다 나누기 (피아노 롤 명령) -----------------------------------------------------------


def _lyrics(notes, pairs):
    """pairs: (글자, 시작, [음표…])"""
    from dataclasses import replace

    from amp.lyrics import ops
    from amp.lyrics.model import LyricsState, NoteLink

    st = ops.apply_text(LyricsState(), " ".join(p[0] for p in pairs))
    ids = [s.id for s in st.text.syllables]
    st = ops.set_times(st, {i: (p[1], p[1] + 0.2) for i, p in zip(ids, pairs) if p[1] is not None}, source="model")
    return replace(st, alignment=st.alignment.with_links({i: [NoteLink(n, 0.9, "user", True) for n in p[2]] for i, p in zip(ids, pairs)}))


def test_split_by_syllables_is_one_undo_step(win, monkeypatch):
    w = win
    w.doc.push_lyrics(_lyrics(None, [("가", 1.0, ["p1"]), ("나", 1.2, ["p1"]), ("다", 2.0, ["p2"]), ("라", None, ["p2"])]), "가사")
    before, lyr, n = w.doc.score.notes(), w.doc.lyrics, w.doc.undo_stack.count()
    acts = w.split_syllable_actions
    w.view.roll.clearSelection()
    w._update_actions()
    assert not acts["selected"].isEnabled() and acts["all"].isEnabled()
    asked = []
    from PySide6.QtWidgets import QMessageBox

    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: asked.append(a[2]) or QMessageBox.StandardButton.No)
    acts["all"].trigger()
    assert len(asked) == 1 and "1개" in asked[0]  # 시각이 없는 음표는 묻고, 아니요면 그대로 둔다
    assert len(w.doc.score) == 4 and w.doc.undo_stack.count() == n + 1 and "p2" in w.doc.score
    w.doc.undo_stack.undo()
    assert w.doc.score.notes() == before and w.doc.lyrics is lyr
    w.doc.undo_stack.redo()
    assert len(w.doc.score) == 4
    w.view.roll.select_ids(["p2"])
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    acts["selected"].trigger()
    assert len(w.doc.score) == 5 and "같은 길이" in w.statusBar().currentMessage()


def test_edit_menu_offers_the_split_right_after_lyrics_are_added(win):
    """가사를 넣거나 반복 구간을 정한 뒤 음표를 다시 고르지 않아도 편집 메뉴에서 바로 나눌 수 있다."""
    w = win
    acts = w.split_syllable_actions
    menu = next(a.menu() for a in w.menuBar().actions() if a.text().startswith("편집"))
    w.player.set_loop_region(None)
    menu.aboutToShow.emit()
    assert not acts["all"].isEnabled()
    w.doc.push_lyrics(_lyrics(None, [("가", 1.0, ["p1"]), ("나", 1.2, ["p1"])]), "가사")
    w.player.set_loop_region((0.9, 1.85))
    menu.aboutToShow.emit()
    assert acts["all"].isEnabled() and acts["loop"].isEnabled()


def test_split_by_syllables_in_a_harmony_voice(win):
    w, h = win, win.harmony
    h.add_region(result())
    v1, v2 = (v.voice_id for v in h.current().voices)
    h.select_voice(v1)
    nid = h.doc.score.notes()[0].id
    h.doc.push_lyrics(_lyrics(None, [("가", 1.0, [nid]), ("나", 1.4, [nid])]), "가사")
    other, main = h.current().voices[1], w.doc.score.notes()
    w.player.set_loop_region((0.9, 1.85))
    w._update_actions()
    w.split_syllable_actions["loop"].trigger()
    v = h.current().voices[0]
    assert len(v.notes) == 4 and [round(n.start, 2) for n in v.notes][:2] == [1.0, 1.4]
    assert h.current().voices[1] == other and w.doc.score.notes() == main
    h.space().stack.undo()
    assert [n.id for n in h.current().voices[0].notes][0] == nid
    h.set_voice_fields(v1, {"locked": True})
    w.split_syllable_actions["loop"].trigger()  # 잠근 성부는 나누지 않는다
    assert [n.id for n in h.current().voices[0].notes][0] == nid
