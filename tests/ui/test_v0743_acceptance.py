"""v0.7.4.3 인수 시험 T06·T07·T12·T13. 메뉴·버튼·실제 확인 창으로 움직이고 실제 분석을 돌린다 (합성 노래). 내부 상태를 직접 바꾸지 않는다."""

import shutil

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QApplication, QDialogButtonBox, QFileDialog, QInputDialog

from amp.app import harmony_controller as HC
from amp.app.harmony_dialogs import ApplyDialog
from amp.devtools.synth import SR, sung
from amp.engine.harmony import edits as E
from amp.engine.harmony import state as ST
from tests.ui.test_main_window import create

A = [(1.0, 2.0, 72), (2.1, 3.2, 74), (3.4, 4.6, 76)]
B = [(1.0, 2.0, 64), (2.1, 3.2, 67), (3.4, 4.6, 69)]


@pytest.fixture
def duet(tmp_path):
    a, b = sung(A, 6.0, vibrato_cents=15), sung(B, 6.0, vibrato_cents=15)
    y = 0.5 * (a + b) / max(1e-9, np.abs(a + b).max())
    p = tmp_path / "두 목소리.wav"
    sf.write(p, np.stack([y, y], 1), SR)
    return str(p)


def idle(qtbot, w, ms=90_000):
    qtbot.waitUntil(lambda: not w.session.busy, timeout=ms)


@pytest.fixture
def ready(qtbot, make_window, duet):
    """프로젝트를 만들고 0.8~5.0초를 '새 구간으로 분석'한 창."""
    w = make_window()
    create(qtbot, w, duet)
    idle(qtbot, w)
    w.harmony.act_open.trigger()
    page = w.harmony.analyze_page
    page.start.setValue(0.8)
    page.end.setValue(5.0)
    page.count.setCurrentIndex(page.count.findData(2))
    page.run_new.click()
    qtbot.waitUntil(lambda: w.harmony.current() is not None, timeout=90_000)
    idle(qtbot, w)
    return w


def content(r: ST.HarmonyRegion):
    voices = tuple((v.voice_id, v.name, v.notes, v.lyrics, v.locked, v.color, v.sources, None if v.curve is None else np.asarray(v.curve.f0_hz).tobytes()) for v in r.voices)
    return voices, dict(r.marks), r.protect, tuple(ST.deleted_notes(r))


def answer(mode, seen, meanwhile=None):
    """곧 뜰 반영 확인 창에서 방식을 고르고 '반영'을 누른다. mode=None이면 취소."""
    def go():
        d = QApplication.activeModalWidget()
        if not isinstance(d, ApplyDialog):
            QTimer.singleShot(50, go)
            return
        box = d.findChild(QDialogButtonBox)
        if mode is None:
            box.button(QDialogButtonBox.StandardButton.Cancel).click()
            return
        d.radios[mode].click()
        seen.append(d.counts.text())
        if meanwhile:
            meanwhile()
        if not d.consent.isHidden():
            assert not box.button(QDialogButtonBox.StandardButton.Ok).isEnabled()
            d.consent.click()
        box.button(QDialogButtonBox.StandardButton.Ok).click()
    QTimer.singleShot(0, go)


def unfinished(folder):
    return [p for p in folder.root.rglob("*") if p.name.endswith((".tmp", ".partial", ".part")) or p.name.startswith(".tmp")]


# --- T06 -------------------------------------------------------------------------------------


def test_t06_edit_cancel_and_project_switch_during_reanalysis(qtbot, ready, make_window, duet):
    w, h = ready, ready.harmony
    page, first = h.analyze_page, w.session.folder
    page.start.setValue(2.0)
    page.end.setValue(3.3)
    page.force.setChecked(True)
    before = content(h.current())
    page.run_again.click()  # 1. 취소
    assert w.session.busy
    w.session.cancel_analysis()
    idle(qtbot, w)
    assert content(h.current()) == before and len(h.current().results) == 1 and not unfinished(first)

    n = next(x for x in h.doc.score.notes() if x.start < 2.0)
    m = next(x for x in h.doc.score.notes() if 2.0 < x.start < 3.3)
    seen = []
    answer(E.PROTECT, seen)
    page.run_again.click()  # 2. 분석하는 동안 편집: 앞선 작업본이 아니라 편집한 작업본에 반영한다
    assert w.session.busy
    h.view.roll.select_ids([n.id, m.id])
    qtbot.keyClick(h.view, Qt.Key.Key_Up)
    moved = {x.id: x.pitch for x in h.doc.score.notes() if x.id in (n.id, m.id)}
    assert moved == {n.id: n.pitch + 1, m.id: m.pitch + 1}
    qtbot.waitUntil(lambda: bool(seen), timeout=90_000)
    idle(qtbot, w)
    got = {x.id: x.pitch for x in h.doc.score.notes()}
    assert got[n.id] == n.pitch + 1 and got[m.id] == m.pitch + 1 and len(h.current().results) == 2

    w.act_save.trigger()
    kept, project = content(h.current()), w.doc.project
    page.run_again.click()  # 3. 분석하는 동안 다른 프로젝트로
    assert w.session.busy
    w.create_project_from_audio(duet, None, "copy")
    qtbot.waitUntil(lambda: w.session.folder is not None and w.session.folder.root != first.root and w.session.audio is not None, timeout=30_000)
    idle(qtbot, w)
    qtbot.wait(300)
    assert w.doc.project is not project and h.current() is None and not (w.session.folder.root / "harmony").exists()
    assert not unfinished(first) and not unfinished(w.session.folder)
    w.act_save.trigger()
    assert w.open_project(str(first.root))
    qtbot.waitUntil(lambda: w.session.audio is not None and not w.session.busy, timeout=30_000)
    for x, y in zip(content(h.current())[0], kept[0], strict=True):  # 고친 궤적은 0.01Hz 단위로 저장한다 (v0.7.4.2와 같은 형식)
        assert x[:7] == y[:7]
        np.testing.assert_allclose(np.frombuffer(x[7], np.float32), np.frombuffer(y[7], np.float32), atol=0.0051)
    assert len(h.current().results) == 2


# --- T05 -------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["계단 교차 1", "합류 후 교차 2"])
def test_t05_flagged_meeting_can_be_visited_from_the_review_list(qtbot, make_window, tmp_path, name):
    """표시가 붙은 만남을 검토 목록에서 찾아간다. 합류 뒤 교차는 표시 없이 지나가는 사례가 더 많다 (docs/eval_v0743의 '놓친 만남을 알림')."""
    from amp.devtools import harmony_track_eval as T

    c = next(x for x in T.cases("dev", [name[:-2]]) if x.name == name)
    p = tmp_path / "만남.wav"
    sf.write(p, np.stack([c.y, c.y], 1), T.SR)
    w = make_window()
    create(qtbot, w, str(p))
    idle(qtbot, w)
    w.harmony.act_open.trigger()
    page, h = w.harmony.analyze_page, w.harmony
    page.start.setValue(0.0)
    page.end.setValue(len(c.y) / T.SR)
    page.backend.setCurrentIndex(page.backend.findData("harmonic_v3"))
    page.run_new.click()
    qtbot.waitUntil(lambda: h.current() is not None, timeout=90_000)
    idle(qtbot, w)
    h.refresh_details()
    panel = w.review.panel
    panel.category.setCurrentIndex(panel.category.findData("harmony"))
    meet = c.meets[0]
    rows = [i for i, (it, _s) in enumerate(panel._rows)
            if it.kind in ("hm_crossing", "hm_ambiguous") and it.start < meet["w1"] / 100 + 0.3 and it.end > meet["w0"] / 100 - 0.3]
    assert rows, [(it.kind, it.start) for it, _s in panel._rows]
    for _ in range(12):  # 구간의 일부만 보이게 확대해 두고, 고르면 그 자리로 옮겨지는지 본다
        w.act_zoom_in.trigger()
    for i in rows[:3]:
        qtbot.mouseClick(panel.table.viewport(), Qt.MouseButton.LeftButton, pos=panel.table.visualItemRect(panel.table.item(i, 0)).center())
        it = panel._rows[i][0]
        t0, t1 = w.timeline_view().visible_time_range()
        assert t0 <= it.start <= t1 and t1 - t0 < 3.0 and it.reason and h.active


# --- T07 -------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", [E.AUTO_ONLY, E.PROTECT, E.REPLACE])
def test_t07_apply_with_every_kind_of_edit_and_undo_redo(qtbot, ready, monkeypatch, mode):
    w, h = ready, ready.harmony
    v1, v2 = (v.voice_id for v in h.current().voices)
    h.select_voice(v1)
    lp = h.lyrics_page
    lp.text.setPlainText("사랑해")
    lp.apply.click()
    sids = [s.id for s in h.doc.lyrics.text.syllables]
    notes = sorted(h.doc.score.notes(), key=lambda n: n.start)
    h.view.roll.select_ids([n.id for n in notes])
    lp.select(sids)
    lp.buttons["link_sequential"].click()
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("싸", True))
    lp.select(sids[:1])
    lp.buttons["pron"].click()
    h.view.roll.select_ids([notes[0].id])  # 수정
    qtbot.keyClick(h.view, Qt.Key.Key_Up)
    edited = next(n for n in h.doc.score.notes() if n.id == notes[0].id)
    w.protect.add(2.02, 2.08)  # 보호 구간
    h.select_voice(v2)
    low = sorted(h.doc.score.notes(), key=lambda n: n.start)
    h.view.roll.select_ids([low[1].id])  # 삭제
    qtbot.keyClick(h.view, Qt.Key.Key_Delete)
    assert low[1].id not in {n.id for n in h.doc.score.notes()}
    before = content(h.current())
    assert before[2] and before[3] and h.current().voices[0].lyrics.pronunciation.get(sids[0]).text == "싸"

    seen, page = [], h.analyze_page
    page.backend.setCurrentIndex(page.backend.findData("harmonic_v3"))
    answer(mode, seen)
    count = h.space().stack.count()
    page.run_again.click()
    qtbot.waitUntil(lambda: bool(seen), timeout=90_000)
    idle(qtbot, w)
    r = h.current()
    after = content(r)
    ids = {n.id for v in r.voices for n in v.notes}
    held = next(v for v in r.voices if v.voice_id == v2)
    where = [n for n in held.notes if abs(n.start - low[1].start) < 0.3]
    if mode == E.REPLACE:  # 확인란을 누른 전체 교체만 고친 음표를 지우고 지운 자리를 채운다
        assert edited.id not in ids and where
    else:
        assert edited in r.voices[0].notes and not where and r.voices[0].lyrics.alignment.links[sids[0]][0].note_id == edited.id
    assert r.voices[0].lyrics.text == before[0][0][3].text and r.voices[0].lyrics.pronunciation.get(sids[0]).text == "싸"
    assert r.protect == before[2] and all(f"{k} " in seen[0] for k in ("유지", "추가", "교체", "제외", "충돌"))
    assert h.space().stack.count() == count + 1
    for _ in range(2):  # 한 번의 반영은 한 번에 되돌아가고, 다시 실행하면 같아진다
        w.act_undo.trigger()
        assert content(h.current()) == before
        w.act_redo.trigger()
        assert content(h.current()) == after


def test_t07_locked_voice_is_untouched_even_by_replace_all(qtbot, ready):
    h = ready.harmony
    v2 = h.current().voices[1]
    h.voice_list.rows[v2.voice_id].lock.click()
    assert h.current().voices[1].locked
    before = content(h.current())
    seen, page = [], h.analyze_page
    page.backend.setCurrentIndex(page.backend.findData("harmonic_v3"))
    answer(E.REPLACE, seen)
    page.run_again.click()
    qtbot.waitUntil(lambda: bool(seen), timeout=90_000)
    idle(qtbot, ready)
    now = next(v for v in h.current().voices if v.voice_id == v2.voice_id)
    assert now.notes == v2.notes and now.locked
    ready.act_undo.trigger()
    assert content(h.current()) == before


# --- T12 · T13 ---------------------------------------------------------------------------------


def test_t12_analyze_compare_apply_save_quit_reopen(qtbot, ready, make_window, monkeypatch):
    w, h = ready, ready.harmony
    page, p = h.analyze_page, h.interval_page
    page.backend.setCurrentIndex(page.backend.findData("harmonic_v3"))
    page.compare_same.click()
    qtbot.waitUntil(lambda: p.prev.isEnabled() or "비교" in page.status.text() and h._compare is not None, timeout=90_000)
    idle(qtbot, w)
    p.both.click()
    assert h.mode == HC.SIDES
    if p.diffs.rowCount():
        qtbot.keyClick(w, Qt.Key.Key_PageDown, Qt.KeyboardModifier.AltModifier)
        assert p.diffs.currentRow() == 0
    qtbot.keyClick(w, Qt.Key.Key_End, Qt.KeyboardModifier.AltModifier)
    seen = []
    page.results.setCurrentIndex(page.results.findData(p.side_b.currentData()))
    answer(E.PROTECT, seen)
    page.apply_result.click()
    qtbot.waitUntil(lambda: bool(seen), timeout=10_000)
    want = content(h.current())
    assert len(h.current().results) == 2 and h.current().voices[0].sources[0][0] == p.side_b.currentData()
    root = w.session.folder.root
    w.act_save.trigger()
    w.close()  # 저장 직후 종료
    w2 = make_window("w2")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(root / "project.json"), ""))
    w2.act_open_project.trigger()
    qtbot.waitUntil(lambda: w2.session.audio is not None, timeout=30_000)
    r = w2.harmony.current()
    assert not w2.errors and content(r) == want and len(r.results) == 2
    assert sorted(x.settings.backend for x in r.results) == ["harmonic_v2", "harmonic_v3"] and not w2.doc.is_dirty


def test_t13_project_opens_and_edits_after_the_model_is_gone(qtbot, ready, make_window, tmp_path):
    """모델 폴더를 정했다가 지운 뒤에도 기존 프로젝트를 열고 고치고 내장 방식으로 다시 분석한다. 가짜 파일이며 모델 실행은 시험하지 않는다."""
    from tests.test_harmony_m0tet import fake_folder

    w, h = ready, ready.harmony
    folder = fake_folder(tmp_path / "m0tet")
    w.session.set_m0tet_dir(str(folder))
    h.refresh()
    assert "linear" in h.analyze_page.model_state.text() or "파일" in h.analyze_page.model_state.text()
    w.act_save.trigger()
    root, want = w.session.folder.root, content(h.current())
    assert not [p for p in root.rglob("*") if p.is_file() and p.suffix in (".json", ".txt", ".jsonl") and "m0tet" in p.read_text("utf-8", errors="ignore").lower()]
    w.close()
    shutil.rmtree(folder.parent)
    w2 = make_window("w2")
    assert w2.open_project(str(root))
    qtbot.waitUntil(lambda: w2.session.audio is not None and not w2.session.busy, timeout=30_000)
    h2 = w2.harmony
    assert content(h2.current()) == want and not w2.errors
    h2.set_active(True)
    assert "못했습니다" in h2.analyze_page.model_state.text() or "없" in h2.analyze_page.model_state.text()
    h2.view.roll.select_ids([h2.doc.score.notes()[0].id])
    qtbot.keyClick(h2.view, Qt.Key.Key_Up)
    seen = []
    answer(E.PROTECT, seen)
    h2.analyze_page.run_again.click()
    qtbot.waitUntil(lambda: bool(seen), timeout=90_000)
    idle(qtbot, w2)
    assert h2.doc.score.notes()[0].pitch == want[0][0][2][0].pitch + 1  # 고친 음표는 남는다
    w2.session.set_m0tet_dir("")
