"""피아노 롤의 구간 맞추기 (v0.8.7, T133~T136의 화면 부분). 정렬 모델은 가짜고 정렬 계산과 화면은 실제다."""

import threading
from dataclasses import replace

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest

from amp.app.range_fit_controller import TICKS
from amp.core.model import AnalysisResult
from amp.core.tempo import TempoMap
from amp.lyrics import engine as LE
from amp.lyrics import guard as GD
from amp.lyrics import linking, ops
from amp.lyrics import range_fit as RF
from amp.lyrics.model import SyllableTiming
from tests.conftest import note
from tests.test_lyrics import FakeRunner
from tests.ui.test_harmony_ui import win  # noqa: F401
from tests.ui.test_main_window import create
from tests.ui.test_range_align_ui import risky  # noqa: F401
from tests.ui.test_voice_lyrics_page import ears, vl  # noqa: F401

TRUE = [1.0, 2.0, 3.0, 4.0, 6.0, 7.0]
WRONG = [1.0, 2.0, 2.2, 2.4, 6.0, 7.0]


@pytest.fixture
def app(qtbot, make_window, tmp_path, monkeypatch):
    p = tmp_path / "song.wav"
    sf.write(p, np.zeros((9 * 22050, 1), np.float32), 22050)
    w = make_window()
    create(qtbot, w, str(p))
    i = w.inspector.analysis.separation.findData("none")
    w.inspector.analysis.separation.setCurrentIndex(i)
    w.doc.set_analysis(AnalysisResult(9.0, TempoMap.constant(120), tuple(note(f"n{k}", a, a + 0.5, 60 + k) for k, a in enumerate(TRUE))))
    st = GD.set_text(w.doc.lyrics, "가나다라 마바")
    ids = [s.id for s in st.text.syllables]
    ends = [2.0, 2.2, 2.4, 2.9, 7.0, 7.5]
    st = replace(st, alignment=st.alignment.with_timings({i: SyllableTiming(a, b, 0.8, "model", "inferred") for i, a, b in zip(ids, WRONG, ends)}))
    w.doc.push_lyrics(st, "가사")
    w.doc.undo_stack.clear()
    monkeypatch.setattr(w.session, "lyrics_install_status", lambda: {"whisper": True, "torch": True, "whisper_models": ["large-v3-turbo"], "mms": True, "models_dir": ""})
    run = FakeRunner([s.reading for s in st.text.syllables], TRUE, 9.0)
    monkeypatch.setattr(LE, "run_worker", run)
    w.resize(1500, 900)
    qtbot.waitUntil(lambda: not w.session.busy, timeout=10_000)
    yield w, ids, run
    w.range_fit.abandon()


def wait(qtbot, w, ok=lambda: True):
    qtbot.waitUntil(lambda: w.range_fit.handle is None and not w.session.busy and ok(), timeout=20_000)


def starts(w, ids):
    return [round(w.doc.lyrics.alignment.timing(i).start, 1) for i in ids]


def key(w, act):
    a = next(a for a in w.range_fit.keys if a.shortcut().toString() == act)
    assert a.isEnabled()
    a.trigger()


def test_t133_select_listen_pin_refit_compare_apply_undo(qtbot, app):
    """고르기 → 반복 듣기 → 재생 위치에 찍기 → 맞추기 → 전후 듣기 → 넣기 → 실행 취소 한 번."""
    w, ids, run = app
    f, b = w.range_fit, w.range_fit.bar
    zoom, before = w.timeline.px_per_sec, w.doc.lyrics
    w.lyric_lane.select(ids[2:4])
    w.range_fit.act_open.trigger()
    assert b.isVisible() and f.ids == ids[2:4] and "메인 보컬" in b.head.text() and "2음절" in b.head.text() and w.lyric_lane.fit is not None
    b.loop.click()
    a, z = w.player.loop_region
    assert a <= 2.0 and z >= 5.9 and w.player.loop_enabled  # 맞는 자리가 구간 밖에 있을 수 있어 이웃 음절까지 듣는다
    w.player.stop()
    w.seek(3.02)
    key(w, "Alt+1")
    assert f.pins == {ids[2]: 3.02} and "① 다" in b.pins.text() and w.lyric_lane.fit_pins[ids[2]][1] == "①"
    key(w, "Alt+Up")
    assert f.pins[ids[2]] == pytest.approx(3.03)
    key(w, "Alt+Right")
    w.seek(4.0)
    key(w, "Alt+2")
    assert f.pins[ids[3]] == pytest.approx(4.0) and "② 라" in b.pins.text()
    key(w, "Alt+R")
    wait(qtbot, w, lambda: f.candidate is not None)
    assert w.doc.lyrics is before and not w.doc.undo_stack.canUndo()  # 넣기 전에는 그대로다
    assert "구간 밖 이동 0개" in b.summary.text() and b.table.count() == 2 and len(w.lyric_lane.guides) == 2 and "asr" not in run.calls
    key(w, "Alt+B")
    assert f.listening_to == "after" and TICKS["after"][0] in w.player.tracks and TICKS["before"][0] not in w.player.tracks
    key(w, "Alt+B")
    assert f.listening_to == "before" and TICKS["before"][0] in w.player.tracks and TICKS["after"][0] not in w.player.tracks
    key(w, "Alt+Return")
    assert starts(w, ids) == TRUE and w.doc.undo_stack.count() == 1 and w.doc.undo_stack.undoText() == RF.ACTION
    assert w.doc.lyrics.alignment.timing(ids[2]).start_source == "user" and f.candidate is None and not {n for n, _x in TICKS.values()} & set(w.player.tracks)
    assert w.timeline.px_per_sec == zoom
    w.act_undo.trigger() if hasattr(w, "act_undo") else w.doc.undo_stack.undo()
    assert w.doc.lyrics.alignment == before.alignment
    w.doc.undo_stack.redo()
    assert starts(w, ids) == TRUE


def test_t133_works_without_any_warning_or_selection(qtbot, app):
    """경고가 없는 자리, 아무것도 고르지 않은 때에도 열린다. 음표로도 고른다."""
    w, ids, _run = app
    f = w.range_fit
    w.lyric_lane.select([], emit=False)
    w.view.roll.select_ids([])
    w.seek(6.2)
    assert f.open() and ids[4] in f.ids
    f.close()
    w.lyric_lane.select([], emit=False)
    w.view.roll.select_ids(["n4", "n5"])
    w.lyric_lane.select([], emit=False)
    assert f.open() and f.ids == ids[4:6]
    f.close()
    assert set(w.view.selected_ids()) == {"n4", "n5"}


def test_t133_mouse_drag_places_a_pin_and_never_edits(qtbot, app):
    w, ids, _run = app
    f, lane = w.range_fit, w.lyric_lane
    f.open(ids[2:4])
    before = w.doc.lyrics
    x = lambda t: round(w.timeline.time_to_x(t))  # noqa: E731
    y = lane.height() // 2
    w.reveal_time(2.0)
    QTest.mousePress(lane, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(x(2.25), y))
    for t in (2.5, 2.8, 3.05):
        QTest.mouseMove(lane, QPoint(x(t), y))
    assert "시작점" in lane.drag_info and not f.pins
    QTest.mouseRelease(lane, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(x(3.05), y))
    assert list(f.pins) == [ids[2]] and f.pins[ids[2]] == pytest.approx(3.0, abs=0.06) and w.doc.lyrics is before and not w.doc.undo_stack.canUndo()
    at = f.pins[ids[2]]
    QTest.mousePress(lane, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(x(at), y))  # 찍은 점을 다시 끈다
    QTest.mouseMove(lane, QPoint(x(at + 0.3), y))
    QTest.mouseMove(lane, QPoint(x(at + 0.4), y))
    QTest.mouseRelease(lane, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(x(at + 0.4), y))
    assert list(f.pins) == [ids[2]] and f.pins[ids[2]] > at + 0.2
    QTest.mouseClick(lane, Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier, QPoint(x(f.pins[ids[2]]), y))
    assert not f.pins and w.doc.lyrics is before
    f.close()
    assert lane.fit is None


def test_t134_conflict_is_told_at_once_and_third_pin_is_refused(qtbot, app):
    w, ids, run = app
    f, b = w.range_fit, w.range_fit.bar
    w.doc.push_lyrics(ops.set_times(w.doc.lyrics, {ids[4]: (6.0, 6.5)}), "직접 정함")
    f.open(ids[1:4])
    f.set_pin(ids[3], 6.4)
    assert b.note.text().startswith("⚠") and "'마'은" in b.note.text() and not b.run.isEnabled() and run.calls == []
    f.run()
    assert f.candidate is None and run.calls == []
    f.set_pin(ids[3], 4.0)
    assert not b.note.text().startswith("⚠") and b.run.isEnabled()
    f.set_pin(ids[2], 3.0)
    f.set_pin(ids[1], 2.0)
    assert set(f.pins) == {ids[2], ids[3]} and "2개까지" in b.note.text()
    f.pin_here(0)  # ①을 옮기는 것은 된다
    assert len(f.pins) == 2 and f.current() in f.pins


def test_t134_a_pin_past_a_neighbour_widens_the_shown_range_first(qtbot, app):
    """시작점이 앞 음절을 넘으면 그 음절도 다시 놓아야 한다. 맞추기 전에 구간이 넓어진 것이 보이고, 지우면 처음으로 돌아온다."""
    w, ids, _run = app
    f, b = w.range_fit, w.range_fit.bar
    f.open(ids[2:4])
    f.set_pin(ids[2], 1.5)  # '나'(2.0초)를 넘는다
    assert f.ids == ids[1:4] and "1음절 넓혔습니다: 나" in b.note.text() and "3음절" in b.head.text()
    b.run.click()
    wait(qtbot, w, lambda: f.candidate is not None)
    moved = {x.id for x in f.candidate.changes if x.origin != "trim"}
    assert moved <= set(f.ids) and "구간 밖 이동 0개" in b.summary.text()
    f.clear_pins()
    assert f.ids == ids[2:4] and f.candidate is None


def test_t135_partial_apply_and_order_guard(qtbot, app):
    w, ids, _run = app
    f, b = w.range_fit, w.range_fit.bar
    f.open(ids[2:4])
    b.run.click()
    wait(qtbot, w, lambda: f.candidate is not None)
    lane = w.lyric_lane
    lane.pinToggled.emit(ids[3])  # Ctrl+클릭
    assert b.chosen() == [ids[2]] and b.apply.text() == "1음절 넣기"
    assert not f.apply() and "함께 고르" in b.note.text() and starts(w, ids) == WRONG and f.candidate is not None
    lane.pinToggled.emit(ids[3])
    lane.pinToggled.emit(ids[2])
    b.apply.click()
    assert starts(w, ids) == [1.0, 2.0, 2.2, 4.0, 6.0, 7.0] and w.doc.undo_stack.count() == 1


def test_t135_cancel_and_failure_restore_everything(qtbot, app, monkeypatch):
    w, ids, run = app
    f, b = w.range_fit, w.range_fit.bar
    w.view.roll.select_ids(["n1"])
    w.lyric_lane.select([ids[1]], emit=False)
    w.seek(1.5)
    w.listening.set_region(0.5, 1.2, enable=False)
    before = w.doc.lyrics
    gate, entered = threading.Event(), threading.Event()

    def slow(command, args, progress=None, token=None, numba=None):
        entered.set()
        assert gate.wait(20)
        token.raise_if_cancelled()
        return run(command, args, progress, token, numba)

    monkeypatch.setattr(LE, "run_worker", slow)
    f.open(ids[2:4])
    f.set_pin(ids[2], 3.0)
    b.run.click()
    qtbot.waitUntil(entered.is_set, timeout=10_000)
    assert b.cancel.isVisible() and not b.run.isVisible()
    b.cancel.click()
    gate.set()
    wait(qtbot, w)
    assert f.active and f.pins == {ids[2]: 3.0} and f.ids == ids[2:4] and f.candidate is None and "그대로" in b.note.text()  # 찍은 점과 구간이 남는다
    monkeypatch.setattr(LE, "run_worker", FakeRunner(fail=("ctc_align", RuntimeError("시험 오류")), readings=["ga"], starts=[1.0], seconds=9.0))
    b.run.click()
    wait(qtbot, w)
    assert f.pins == {ids[2]: 3.0} and f.candidate is None and w.doc.lyrics is before and not w.doc.undo_stack.canUndo()
    f.close()
    assert w.view.selected_ids() == ["n1"] and w.lyric_lane.selected == [ids[1]] and w.current_time() == pytest.approx(1.5, abs=0.02)
    assert w.player.loop_region == pytest.approx((0.5, 1.2)) and not w.player.loop_enabled and w.doc.lyrics is before


def test_t135_late_result_is_dropped_after_close_or_edit(qtbot, app, monkeypatch):
    w, ids, run = app
    f = w.range_fit
    gate, entered = threading.Event(), threading.Event()

    def slow(command, args, progress=None, token=None, numba=None):
        entered.set()
        gate.wait(20)
        return run(command, args, progress, None, numba)

    monkeypatch.setattr(LE, "run_worker", slow)
    f.open(ids[2:4])
    f.run()
    qtbot.waitUntil(entered.is_set, timeout=10_000)
    f.close()
    gate.set()
    wait(qtbot, w)
    assert f.candidate is None and not f.active and starts(w, ids) == WRONG
    entered.clear(), gate.clear()
    f.open(ids[2:4])
    f.run()
    qtbot.waitUntil(entered.is_set, timeout=10_000)
    w.doc.push_lyrics(ops.set_times(w.doc.lyrics, {ids[2]: (2.6, 2.8)}), "그사이 고침")
    gate.set()
    wait(qtbot, w, lambda: f.candidate is not None)
    assert not f.apply() and "가사가 바뀌었습니다" in f.bar.note.text() and w.doc.lyrics.alignment.timing(ids[2]).start == 2.6


def test_t136_text_locks_and_confirmed_links_survive(qtbot, app):
    w, ids, run = app
    f, b = w.range_fit, w.range_fit.bar
    st = linking.link_sequential(w.doc.lyrics, ids, w.doc.score.notes(), set_times=False)
    st = GD.lock(linking.confirm_links(st, [ids[3]]), [ids[1]])
    w.doc.push_lyrics(st, "준비")
    f.open(ids[:4])
    assert "잠" not in b.note.text()
    b.relink.setChecked(True)
    b.run.click()
    wait(qtbot, w, lambda: f.candidate is not None)
    assert ids[1] not in b.chosen()
    b.apply.click()
    new = w.doc.lyrics
    assert new.text is st.text and new.guard.locks == st.guard.locks and new.pronunciation == st.pronunciation
    assert new.alignment.timing(ids[1]) == st.alignment.timing(ids[1]) and new.alignment.links[ids[3]] == st.alignment.links[ids[3]]
    assert {n.id for n in w.doc.score.notes()} == {f"n{k}" for k in range(6)} and "asr" not in run.calls


def test_suspects_step_without_changing_zoom_or_words(qtbot, app):
    w, ids, run = app
    f, b = w.range_fit, w.range_fit.bar
    zoom, before = w.timeline.px_per_sec, w.doc.lyrics
    f.open([ids[5]])
    b.next.click()
    wait(qtbot, w, lambda: f.spots is not None)
    assert f.spots and set(f.ids) & set(ids[2:4]) and "의심 구간 1/" in b.note.text() and w.timeline.px_per_sec == zoom and w.doc.lyrics is before and "asr" not in run.calls
    n = len(run.calls)
    b.prev.click()  # 같은 가사면 다시 재지 않는다
    assert len(run.calls) == n


def test_pin_keys_are_off_while_closed_and_no_shortcut_is_shared(app):
    from PySide6.QtGui import QAction

    w, ids, _run = app
    assert all(not a.isEnabled() for a in w.range_fit.keys)
    seen = {}
    for a in w.findChildren(QAction):
        for s in a.shortcuts():
            seen.setdefault(s.toString(), set()).add(a.text())
    mine = {s.toString() for a in (*w.range_fit.keys, w.range_fit.act_open) for s in a.shortcuts()}
    assert len(mine) == 15 and {k: v for k, v in seen.items() if k in mine and len(v) > 1} == {}
    letters = {a.text().split("(&")[1][0] for a in w.menuBar().actions() if "(&" in a.text()}
    assert not {k for k in mine if k.removeprefix("Alt+") in letters}


def test_real_key_presses_reach_the_bar(qtbot, app):
    """단축키를 실제 키 입력으로 누른다. 메뉴에 달리지 않은 단축키는 trigger()로는 되고 키로는 안 된다."""
    w, ids, _run = app
    f = w.range_fit
    w.activateWindow()
    w.view.setFocus()
    qtbot.waitUntil(w.isActiveWindow, timeout=3000)
    w.lyric_lane.select(ids[2:4], emit=False)
    A, no = Qt.KeyboardModifier.AltModifier, Qt.KeyboardModifier.ShiftModifier
    qtbot.keyClick(w, Qt.Key.Key_F, A)
    assert f.active and f.ids == ids[2:4]
    w.seek(3.0)
    qtbot.keyClick(w, Qt.Key.Key_1, A)
    assert f.pins == {ids[2]: 3.0}
    qtbot.keyClick(w, Qt.Key.Key_Up, A)
    assert f.pins[ids[2]] == pytest.approx(3.01)
    qtbot.keyClick(w, Qt.Key.Key_Space, A | no)
    assert w.player.loop_enabled
    qtbot.keyClick(w, Qt.Key.Key_0, A)
    assert not f.pins
    qtbot.keyClick(w, Qt.Key.Key_F, A)
    assert not f.active and not w.player.loop_enabled


def test_harmony_voice_uses_its_own_sound_and_its_own_undo(qtbot, risky, ears):  # noqa: F811
    """화음 성부에서도 같은 줄을 쓴다. 다른 성부와 메인 보컬은 그대로다."""
    c, ids, good = risky
    h, w = c.ctl, c.w
    f = w.range_fit
    r = h.current()
    v = r.voices[0]
    d = c.draft
    timed = replace(v, lyrics=replace(v.lyrics, alignment=v.lyrics.alignment.with_timings({i: d.lyrics.alignment.timing(i) for i in ids})))
    h.push(r.with_voice(timed), "시각")
    if h.voice_id != v.voice_id:
        h.select_voice(v.voice_id)
    main, others = w.doc.lyrics, [x.lyrics for x in h.current().voices[1:]]
    count, n = h.space().stack.count(), len(ears.calls)
    assert f.open(ids[2:]) and v.name in f.bar.head.text()
    f.set_pin(ids[2], good[2][0])
    f.run()
    wait(qtbot, w, lambda: f.candidate is not None)
    assert "asr" not in ears.calls[n:]
    assert f.apply() and h.space().stack.count() == count + 1
    al = h.current().voices[0].lyrics.alignment
    assert al.timing(ids[2]).start == pytest.approx(good[2][0], abs=0.002) and al.timing(ids[2]).user_edited
    assert w.doc.lyrics is main and [x.lyrics for x in h.current().voices[1:]] == others
    h.space().stack.undo()
    assert h.current().voices[0].lyrics.alignment.timing(ids[2]).start == pytest.approx(d.lyrics.alignment.timing(ids[2]).start)
    h.set_active(False)
    assert not f.active and not f.bar.isVisible()
