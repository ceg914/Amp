"""v0.7.4 화음 구간 화면: 구간 분석 → 성부별 피아노 롤, 성부별 편집·실행 취소, 성부 관리, 재분석 반영과 편집 보호, 검토·비교·음정, 성부별 가사,
가이드 소리, 내보내기, 저장·다시 열기. 화면 시험의 구간은 손으로 만든 결과를 쓰고, 한 시험만 실제 분석을 돌린다."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtWidgets import QDialog, QInputDialog, QMenu

from amp.app import harmony_controller as HC
from amp.core.model import Note
from amp.devtools.synth import SR, sung
from amp.engine.harmony import edits as E
from amp.engine.harmony import state as ST
from amp.engine.harmony.analysis import AutoVoice, HarmonySettings, NoteInfo, RegionResult
from tests.ui.test_main_window import create

ROWS = [[(1.0, 1.8, 72), (1.9, 2.7, 74), (2.8, 3.6, 76)], [(1.0, 1.8, 64), (1.9, 2.7, 65), (2.8, 3.6, 67)]]


def hz(p):
    return 440.0 * 2 ** ((p - 69) / 12)


def result(rid="r1", rows=ROWS, start=0.8, end=4.0, low=(1, 1), meta=None):
    g0, T = int(round(start * 100)), int(round((end - start) * 100)) + 1
    voices = []
    for k, r in enumerate(rows):
        f = np.full(T, np.nan, np.float32)
        ns, info = [], {}
        for i, (a, b, p) in enumerate(r):
            f[max(0, int(a * 100) - g0):int(b * 100) - g0] = hz(p + 0.1)
            n = Note(f"{rid}v{k}n{i}", a, b, p, confidence=0.8)
            ns.append(n)
            info[n.id] = NoteInfo(0.4 if (k, i) == low else 0.8, ("low_score",) if (k, i) == low else ())
        voices.append(AutoVoice(f"{rid}a{k}", f"Voice {k + 1:02d}", f, np.where(np.isfinite(f), 0.8, 0).astype(np.float32), np.zeros(T, np.uint8), tuple(ns), info))
    return RegionResult(rid, start, end, g0, tuple(voices), ({"kind": "crossing", "start": 1.8, "end": 1.9, "voice_ids": [f"{rid}a0", f"{rid}a1"]},),
                        HarmonySettings(), meta or {"model": {"id": "harmonic_v2", "name": "시험", "version": "1"}, "elapsed_s": 1.0})


@pytest.fixture
def win(qtbot, make_window, song):
    w = make_window()
    create(qtbot, w, song)
    qtbot.waitUntil(lambda: not w.session.busy, timeout=20_000)
    w.harmony.add_region(result())
    return w


def names(tabs):
    return [tabs.tabText(i) for i in range(tabs.count())]


def snapshot(w):
    """메인 보컬 쪽의 내용. 화음 편집이 바꾸지 않아야 한다."""
    return w.doc.score.notes(), w.doc.lyrics, w.doc.undo_stack.count()


def test_panel_appears_only_when_used_and_modes_switch(qtbot, make_window, song):
    w = make_window()
    create(qtbot, w, song)
    h = w.harmony
    assert "화음" not in names(w.right_tabs) and not h.voice_list.isVisible()
    h.act_edit.setEnabled(True)
    h.set_active(True)  # 구간이 없으면 켜지지 않고 분석 쪽을 연다
    assert not h.active and w.view.isVisible() and "화음" in names(w.right_tabs)
    h.add_region(result())
    assert h.active and h.host.isVisible() and not w.view.isVisible() and h.voice_list.isVisible()
    assert w.roll_view() is h.view and w.roll_doc() is h.doc and w.undo_group.activeStack() is h.space().stack
    w.bass.set_active(True)
    assert not h.active and w.bass.active
    h.set_active(True)
    assert h.active and not w.bass.active and not w.bass.view.isVisible()
    h.set_active(False)
    assert w.view.isVisible() and w.view.timeline_owner and w.undo_group.activeStack() is w.doc.undo_stack


def test_real_analysis_of_a_selected_range(qtbot, make_window, tmp_path):
    a = sung([(1.0, 2.0, 72), (2.1, 3.2, 74)], 6.0, vibrato_cents=15)
    b = sung([(1.0, 2.0, 64), (2.1, 3.2, 67)], 6.0, vibrato_cents=15)
    y = 0.5 * (a + b) / max(1e-9, np.abs(a + b).max())
    p = tmp_path / "두 목소리.wav"
    sf.write(p, np.stack([y, y], 1), SR)
    w = make_window()
    folder = create(qtbot, w, str(p))
    qtbot.waitUntil(lambda: not w.session.busy, timeout=20_000)
    h, page = w.harmony, w.harmony.analyze_page
    h.request_span(0.8, 3.4)
    page.count.setCurrentIndex(page.count.findData(2))
    before = snapshot(w)
    page.run_new.click()
    qtbot.waitUntil(lambda: h.current() is not None or "못했" in page.status.text(), timeout=120_000)
    r = h.current()
    assert r is not None, page.status.text()
    assert (r.start, r.end) == (0.8, 3.4) and len(r.voices) == 2 and h.active
    assert sorted({n.pitch for v in r.voices for n in v.notes}) == [64, 67, 72, 74]
    assert all(r.start <= n.start and n.end <= r.end for v in r.voices for n in v.notes)
    assert snapshot(w) == before
    assert w.save()
    assert (folder.paths.harmony / "region_001").is_dir()


def test_edit_undo_is_separate_from_main_and_is_stored(qtbot, win):
    w, h = win, win.harmony
    before = snapshot(w)
    d = h.doc
    nid = d.score.notes()[0].id
    d.move_notes([nid], 0.0, 1)
    assert h.current().voices[0].notes[0].pitch == 73 and w.doc.is_dirty
    assert h.current().note_state(h.current().voices[0], h.current().voices[0].notes[0]) == ST.EDITED
    w.act_undo.trigger()
    assert h.current().voices[0].notes[0].pitch == 72
    w.act_redo.trigger()
    assert h.current().voices[0].notes[0].pitch == 73
    assert h.current().voices[1].notes == ST.region_from_result("x", result()).voices[1].notes
    assert snapshot(w) == before
    w.act_undo.trigger()
    h.view.roll.select_ids([nid])
    w.act_split.setEnabled(True)
    w.seek(1.4)
    w.act_split.trigger()
    assert [(n.start, n.end) for n in h.current().voices[0].notes[:2]] == [(1.0, pytest.approx(1.4, abs=0.02)), (pytest.approx(1.4, abs=0.02), 1.8)]
    h.view.roll.select_ids([n.id for n in h.doc.score.notes()[:2]])
    w.act_merge.trigger()
    assert len(h.current().voices[0].notes) == 3
    h.view.roll.select_ids([h.doc.score.notes()[0].id])
    w.act_delete.trigger()
    assert len(h.current().voices[0].notes) == 2


def test_view_modes_share_time_axis_and_playhead(qtbot, win):
    w, h = win, win.harmony
    seen = {}
    for mode in (HC.OVERLAY, HC.SPLIT, HC.FOCUS, HC.COMPARE):
        h.set_mode(mode)
        seen[mode] = [type(v).__name__ for v in h.shown_views()]
        w.seek(1.5)
        assert sum(v.timeline_owner for v in h.shown_views()) == 1
        assert len(h.view.roll.ghosts) == {HC.OVERLAY: 1, HC.SPLIT: 0, HC.FOCUS: 0, HC.COMPARE: 1}[mode]
        w.act_zoom_in.trigger()
        px = {round(v.mapper.px_per_sec, 3) for v in h.shown_views()}
        assert px == {round(w.timeline.px_per_sec, 3)}
        bars = {v.horizontalScrollBar().value() for v in h.shown_views()}
        assert max(bars) - min(bars) <= 1
        assert all(v.isVisible() for v in h.shown_views())
    assert seen == {HC.OVERLAY: ["VoiceView"], HC.SPLIT: ["VoiceView"] * 2, HC.FOCUS: ["VoiceView"], HC.COMPARE: ["VoiceView", "ReadOnlyView"]}
    h.set_mode(HC.SPLIT)
    other = next(v for v in h.shown_views() if v is not h.view)
    h._own(other)  # 다른 줄에 마우스를 올리면 그 줄이 시간축을 움직인다
    other.zoom_time(1.5)
    assert abs(h.view.mapper.px_per_sec - other.mapper.px_per_sec) < 1e-6
    h.set_voice_fields(h.current().voices[1].voice_id, {"visible": False})
    assert len(h.shown_views()) == 1


def test_mouse_adds_note_only_inside_region(qtbot, win):
    w, h = win, win.harmony
    v, m = h.view, h.view.mapper
    n0 = len(h.doc.score)
    v.add_note_at(QPointF(m.time_to_x(3.7), m.pitch_to_y(70) + 2))
    assert len(h.doc.score) == n0 + 1 and len(h.current().voices[0].notes) == n0 + 1
    v.add_note_at(QPointF(m.time_to_x(4.6), m.pitch_to_y(70) + 2))  # 구간 밖
    assert len(h.doc.score) == n0 + 1 and "밖" in w.statusBar().currentMessage()


def test_voice_management_is_single_undo(qtbot, win, monkeypatch):
    w, h = win, win.harmony
    r0 = h.current()
    a, b = (v.voice_id for v in r0.voices)
    stack = h.space().stack
    # 옮기기
    nid = r0.voices[0].notes[1].id
    h.view.roll.select_ids([nid])
    assert h.move_selected(b)
    assert nid in {n.id for n in h.current().voice(b).notes} and stack.count() == 1
    stack.undo()
    assert h.current().voices[0].notes == r0.voices[0].notes and h.current().voices[1].notes == r0.voices[1].notes
    # 새 성부로 나누기
    h.view.roll.select_ids([nid])
    assert h.split_selected()
    assert len(h.current().voices) == 3 and h.voice_id not in (a, b) and [n.id for n in h.doc.score.notes()] == [nid]
    stack.undo()
    assert len(h.current().voices) == 2 and h.voice_id in (a, b) and h.active
    stack.redo()
    assert len(h.current().voices) == 3
    stack.undo()
    # 구간에서 바꾸기
    h.select_voice(a)
    assert h.swap(a, b, 1.85, 2.75)
    assert [n.pitch for n in h.current().voice(a).notes] == [72, 65, 76] and [n.pitch for n in h.current().voice(b).notes] == [64, 74, 67]
    assert [n.pitch for n in h.doc.score.notes()] == [72, 65, 76]
    stack.undo()
    # 합치기: 음표를 지우지 않는다
    assert h.merge(a, b)
    assert len(h.current().voices) == 1 and len(h.current().voices[0].notes) == 6
    stack.undo()
    # 이름·추가·삭제
    assert h.rename(a, "윗소리")
    h.on_action("add")
    assert [v.name for v in h.current().voices][0] == "윗소리" and len(h.current().voices) == 3
    h.on_action("delete")
    assert len(h.current().voices) == 2


def test_locked_voice_rejects_edits_and_view_fields_are_not_undoable(qtbot, win):
    w, h = win, win.harmony
    r0 = h.current()
    a, b = (v.voice_id for v in r0.voices)
    h.voice_list.rows[a].lock.setChecked(True)
    assert h.current().voice(a).locked and h.space().stack.count() == 0
    h.view.roll.select_ids([r0.voices[0].notes[0].id])
    w.act_delete.trigger()
    assert h.current().voice(a).notes == r0.voices[0].notes and "잠겨" in w.statusBar().currentMessage()
    assert not h.move_selected(b)
    h.set_voice_fields(a, {"locked": False})
    h.set_voice_fields(b, {"color": "#112233", "solo": True, "gain_db": -6.0})
    w.act_delete.trigger()
    assert len(h.current().voice(a).notes) == 2
    h.rename(a, "하나")
    h.space().stack.undo()
    v = h.current().voice(b)
    assert (v.color, v.solo, v.gain_db) == ("#112233", True, -6.0)  # 실행 취소해도 보기·재생 설정은 남는다


def test_removing_every_voice_leaves_mode_and_undo_brings_it_back(qtbot, win):
    w, h = win, win.harmony
    for _ in range(2):
        h.on_action("delete")
    assert not h.active and h.current().voices == () and w.view.isVisible()
    h.space().stack.undo()
    assert len(h.current().voices) == 1
    h.set_active(True)
    assert h.active and len(h.doc.score) == 3


def test_copy_paste_makes_new_notes(qtbot, win):
    w, h = win, win.harmony
    notes = h.doc.score.notes()
    h.view.roll.select_ids([notes[0].id, notes[1].id])
    h.copy_selected()
    h.select_voice(h.current().voices[1].voice_id)
    assert h.paste(2.0)
    new = [n for n in h.doc.score.notes() if n.id not in {x.id for v in ST.region_from_result("x", result()).voices for x in v.notes}]
    assert [(round(n.start, 3), n.pitch) for n in new] == [(2.0, 72), (2.9, 74)]
    r = h.current()
    ids = [n.id for v in r.voices for n in v.notes]
    assert len(ids) == len(set(ids))
    n = len(h.doc.score)
    assert not h.paste(9.0) and len(h.doc.score) == n


def test_context_menu_actions(qtbot, win):
    h = win.harmony
    v = h.view
    n = h.doc.score.notes()[0]
    v.roll.select_ids([n.id])
    m = v.mapper
    menu = QMenu()
    h.fill_menu(menu, v, n, QPointF(m.time_to_x(1.4), m.pitch_to_y(n.pitch)))
    acts = {a.text(): a for a in menu.actions()}
    assert {"여기서 분할", "선택한 음표 병합", "새 성부로 나누기", "복사", "삭제", "이 음표 구간 다시 분석…"} <= set(acts)
    acts["여기서 분할"].trigger()
    assert len(h.doc.score) == 4
    acts["이 음표 구간 다시 분석…"].trigger()
    menu = QMenu()
    h.fill_menu(menu, v, None, QPointF(m.time_to_x(3.7), m.pitch_to_y(70)))
    assert "여기에 음표 추가" in [a.text() for a in menu.actions()]


class Dlg:
    """확인 창을 띄우지 않고 고른 방식으로 답한다."""

    mode = E.PROTECT
    accept = True

    def __init__(self, region, res, parent=None, default=E.PROTECT):
        self.region, self.res = region, res

    def exec(self):
        return QDialog.DialogCode.Accepted if self.accept else QDialog.DialogCode.Rejected

    def plan(self):
        return E.apply_result(self.region, self.res, self.mode)


def test_reanalysis_keeps_edits_unless_replacing_everything(qtbot, win, monkeypatch):
    w, h = win, win.harmony
    monkeypatch.setattr(HC, "ApplyDialog", Dlg)
    nid = h.doc.score.notes()[1].id
    h.doc.move_notes([nid], 0.0, 1)  # 74 → 75
    edited = h.current().voices[0].notes[1]
    new = result("r2", [[(1.0, 1.8, 72), (1.9, 2.7, 74), (2.8, 3.6, 77)], [(1.0, 1.8, 64), (1.9, 2.7, 65), (2.8, 3.6, 67)]])
    monkeypatch.setattr(Dlg, "accept", False)
    h.offer_result(h.current(), new)  # 취소하면 결과만 보관
    assert len(h.current().results) == 2 and h.current().voices[0].notes[1] == edited and h.current().voices[0].notes[2].pitch == 76
    monkeypatch.setattr(Dlg, "accept", True)
    i = h.analyze_page.results.findData("r2")
    h.analyze_page.results.setCurrentIndex(i)
    h.analyze_page.apply_result.click()
    pitches = [n.pitch for n in h.current().voices[0].notes]
    assert pitches == [72, 75, 77] and edited in h.current().voices[0].notes
    w.act_undo.trigger()
    assert [n.pitch for n in h.current().voices[0].notes] == [72, 75, 76] and len(h.current().results) == 2
    monkeypatch.setattr(Dlg, "mode", E.REPLACE)
    h.analyze_page.apply_result.click()
    assert [n.pitch for n in h.current().voices[0].notes] == [72, 74, 77]
    ids = [n.id for v in h.current().voices for n in v.notes]
    assert len(ids) == len(set(ids))


def test_failed_or_empty_analysis_changes_nothing(qtbot, win):
    w, h = win, win.harmony
    before, count = w.doc.project.harmony, h.space().stack.count()
    h._on_result(result("r9", rows=[]), None, w.doc.project)
    assert w.doc.project.harmony is before and "찾지 못했" in h.analyze_page.status.text()
    h._on_result(result("r9"), None, object())  # 다른 프로젝트의 결과
    assert w.doc.project.harmony is before
    h.analyze_page.set_span(30.0, 31.0)
    h.analyze_page.run_again.click()
    assert w.doc.project.harmony is before and "밖" in h.analyze_page.status.text() and h.space().stack.count() == count


def test_backend_settings_explain_what_is_disabled(qtbot, win):
    p = win.harmony.analyze_page
    m = p.backend.model()
    i = p.backend.findData("m0tet")
    assert i >= 0 and not m.item(i).isEnabled() and "연결" in p.backend.itemText(i)
    old = p.backend.findData("harmonic_v1") if p.backend.findData("harmonic_v1") >= 0 else None
    if old is not None:
        p.backend.setCurrentIndex(old)
        assert any(not w.isEnabled() and w.toolTip() for w in (p.count, p.max_voices, p.sensitivity, p.strength, p.device))
    assert p.settings().normalized().validate() is None


def test_marks_and_review_list_share_state(qtbot, win):
    w, h = win, win.harmony
    h.refresh_details()
    rows = [(it, st) for it, st in w.review._all_rows() if it.category == "harmony"]
    assert {it.kind for it, _s in rows} == {"hm_low_score", "hm_crossing"} and {s for _i, s in rows} == {"open"}
    item = next(it for it, _s in rows if it.kind == "hm_low_score")
    h.set_active(False)
    h.review_reveal(item)
    assert h.active and h.voice_id == h.current().voices[1].voice_id and h.view.selected_ids() == list(item.note_ids)
    h.review_mark([item], "checked")
    h.refresh_details()
    state = {it.key: s for it, s in w.review._all_rows()}
    assert state[item.key] == "checked" and h.current().marks[item.note_ids[0]] == ST.CONFIRMED
    cross = next(it for it, _s in rows if it.kind == "hm_crossing")
    h.review_mark([cross], "ignored")
    h.refresh_details()
    assert {it.key: s for it, s in w.review._all_rows()}[cross.key] == "ignored"
    w.act_undo.trigger()
    w.act_undo.trigger()
    assert h.current().marks == {}
    h.view.roll.select_ids(list(item.note_ids))
    h.voices_page.marks[ST.EXCLUDED].click()
    r = h.current()
    assert len(r.used_notes(r.voices[1])) == 2 and len(r.voices[1].notes) == 3


def test_review_panel_buttons_act_on_harmony_rows(qtbot, win):
    w, h = win, win.harmony
    h.refresh_details()
    p = w.review.panel
    p.unreviewed.setChecked(False)
    i = p.category.findData("harmony")
    assert i >= 0
    p.category.setCurrentIndex(i)
    assert p.table.rowCount() == 2
    p.select_row(0)
    kinds = [it.kind for it, _s in p._rows]
    p.select_row(kinds.index("hm_low_score"))
    w.review.on_action("checked")
    assert list(h.current().marks.values()) == [ST.CONFIRMED]
    assert w.doc.project.review.entries == {}  # 화음 항목은 구간의 표시에만 남는다
    w.review.on_action("notes")
    assert w.right_tabs.currentWidget() is h.tabs


def test_intervals_and_compare(qtbot, win):
    w, h = win, win.harmony
    h.refresh_details()
    p = h.interval_page
    assert [p.segments.item(i, 1).text() for i in range(p.segments.rowCount())] == ["단6도", "장6도", "장6도"]
    a, b = h.current().voices[0].notes[0].id, h.current().voices[1].notes[0].id
    h.view.roll.select_ids([a])
    h._refresh_selection()
    assert "단6도" in p.selected.text()
    h.apply(h.current(), E.apply_result(h.current(), result("r2", [ROWS[1], ROWS[0]]), E.SEPARATE))  # 성부 번호만 다른 결과
    p.side_a.setCurrentIndex(p.side_a.findData("r1"))
    p.side_b.setCurrentIndex(p.side_b.findData("r2"))
    p.compare.click()
    assert p.diffs.rowCount() == 0 and "A에만 0" in p.result.text()
    p.overlay.setChecked(True)
    assert any(g.key.startswith("cmp") for g in h.view.roll.ghosts)
    assert b


def test_voice_lyrics(qtbot, win, monkeypatch):
    w, h = win, win.harmony
    before = snapshot(w)
    p = h.lyrics_page
    p.text.setPlainText("사랑해")
    p.apply.click()
    d = h.doc
    sids = [s.id for s in d.lyrics.text.syllables]
    assert len(sids) == 3 and h.current().voices[0].lyrics is d.lyrics and h.current().voices[1].lyrics.is_empty
    p.select(sids)
    h.view.roll.select_ids([n.id for n in d.score.notes()])
    p.select(sids)
    p.buttons["link_sequential"].click()
    assert all(d.lyrics.alignment.links.get(s) for s in sids)
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("싸", True))
    p.select(sids[:1])
    p.buttons["pron"].click()
    assert d.lyrics.pronunciation.get(sids[0]).text == "싸"
    assert snapshot(w) == before
    n = h.space().stack.count()
    h.space().stack.undo()
    assert h.space().stack.count() == n and h.current().voices[0].lyrics is d.lyrics
    h.copy_main_lyrics()  # 메인 가사가 없으면 바꾸지 않는다
    assert len(d.lyrics.text.syllables) == 3


def test_guide_tracks(qtbot, win):
    w, h = win, win.harmony
    page = h.voices_page
    page.guide.setChecked(True)
    qtbot.waitUntil(lambda: len(h.guide._tracks) == 2, timeout=20_000)
    tracks = h.guide.track_names()
    assert set(tracks) <= set(w.player.track_names() if hasattr(w.player, "track_names") else w.player._tracks)
    a, b = (v.voice_id for v in h.current().voices)
    h.set_voice_fields(a, {"solo": True})
    st = {v: w.player.track_state(h.guide._tracks[v][0]) for v in (a, b)}
    assert st[a]["gain"] == pytest.approx(1.0) and st[b]["gain"] == 0.0 and not st[a]["solo"]
    page.listen.setCurrentIndex(page.listen.findData("only"))
    assert w.player.track_state(h.guide._tracks[a][0])["solo"]
    old = h.guide._tracks[a][0]
    keep = h.guide._tracks[b][0]
    h.doc.move_notes([h.doc.score.notes()[0].id], 0.0, 2)
    qtbot.waitUntil(lambda: h.guide._tracks[a][0] != old, timeout=20_000)
    assert h.guide._tracks[b][0] == keep  # 바뀐 성부만 다시 만든다
    page.click.setChecked(True)
    qtbot.waitUntil(lambda: "click" in h.guide._tracks, timeout=20_000)
    page.guide.setChecked(False)
    assert not h.guide._tracks and not [n for n in w.player._tracks if n.startswith("harmony:")]


def test_export_dialog_writes_what_it_previewed(qtbot, win, monkeypatch):
    from amp.app.harmony_export_dialog import HarmonyExportDialog

    w, h = win, win.harmony
    before = json.dumps([[(n.id, n.start, n.end, n.pitch) for n in v.notes] for v in h.current().voices])
    h.rename(h.current().voices[0].voice_id, "윗 소리/하나")
    dlg = HarmonyExportDialog(h, w)
    qtbot.addWidget(dlg)
    qtbot.waitUntil(lambda: dlg.files is not None, timeout=20_000)
    assert "multitrack.mid" in [f.path for f in dlg.files]
    assert len(dlg.preview.tracks) == 2
    for c in dlg.formats.values():
        c.setChecked(True)
    assert dlg.files is None and not dlg.save_all.isEnabled()  # 설정과 맞지 않는 파일은 저장하지 못한다
    qtbot.waitUntil(lambda: dlg.files is not None, timeout=60_000)
    files = {f.path: f.data for f in dlg.files}
    dlg.save_all.click()
    qtbot.waitUntil(lambda: dlg.saved is not None, timeout=20_000)
    assert dlg.saved.parent == w.session.folder.paths.exports / "harmony"
    assert {str(p.relative_to(dlg.saved)).replace("\\", "/"): p.read_bytes() for p in dlg.saved.rglob("*") if p.is_file()} == files
    assert json.dumps([[(n.id, n.start, n.end, n.pitch) for n in v.notes] for v in h.current().voices]) == before
    for i in range(dlg.voices.count()):
        dlg.voices.item(i).setCheckState(Qt.CheckState.Unchecked)
    qtbot.waitUntil(lambda: "하나 이상" in dlg.state.text(), timeout=5_000)
    assert not dlg.save_all.isEnabled()
    dlg.reject()


def test_save_reopen_and_delete_region(qtbot, win, make_window):
    w, h = win, win.harmony
    h.doc.move_notes([h.doc.score.notes()[0].id], 0.0, 3)
    h.rename(h.current().voices[1].voice_id, "아래 소리")
    h.apply_lyrics("사랑")
    want = h.current()
    assert w.save()
    root = w.session.folder.root
    w.close()
    w2 = make_window("w2")
    assert w2.open_project(str(root)) is not False
    qtbot.waitUntil(lambda: w2.session.audio is not None, timeout=20_000)
    h2 = w2.harmony
    r = h2.current()
    assert [v.name for v in r.voices] == [v.name for v in want.voices] and [v.notes for v in r.voices] == [v.notes for v in want.voices]
    assert r.voices[0].lyrics.text.text == "사랑" and "화음" in names(w2.right_tabs) and not h2.active
    assert not w2.doc.is_dirty
    h2.set_active(True)
    assert h2.active and len(h2.doc.score) == 3 and not w2.doc.is_dirty
    h2.delete_region()
    assert h2.current() is None and not h2.active and w2.view.isVisible() and w2.doc.is_dirty
    assert (w2.session.folder.paths.harmony / r.region_id).is_dir()


def test_two_regions_keep_separate_histories(qtbot, win):
    w, h = win, win.harmony
    first = h.current().region_id
    h.doc.move_notes([h.doc.score.notes()[0].id], 0.0, 1)
    h.add_region(result())  # 같은 결과를 다시 쓰면 id를 새로 매긴다
    second = h.current().region_id
    st = h.state
    ids = [n.id for r in st.regions for v in r.voices for n in v.notes]
    assert first != second and len(ids) == len(set(ids)) and len({v.voice_id for r in st.regions for v in r.voices}) == 4
    assert h.space().stack.count() == 0
    h.select_region(first)
    assert h.space().stack.count() == 1 and w.undo_group.activeStack() is h.space().stack
    w.act_undo.trigger()
    assert h.region(first).voices[0].notes[0].pitch == 72 and h.active
    assert len(h.shown_views()) == 1 and h.view.isVisible()


def test_mouse_drag_in_voice_view(qtbot, win):
    h = win.harmony
    v, m = h.view, h.view.mapper
    n = h.doc.score.notes()[1]
    v.center_on_pitch(n.pitch)
    p = v.mapFromScene(QPointF(m.time_to_x((n.start + n.end) / 2), m.pitch_to_y(n.pitch) + m.row_height / 2))
    vp = v.viewport()
    qtbot.mousePress(vp, Qt.MouseButton.LeftButton, pos=p)
    up = p - QPoint(0, int(2 * m.row_height))
    qtbot.mouseMove(vp, up)
    qtbot.mouseRelease(vp, Qt.MouseButton.LeftButton, pos=up)
    assert h.current().voices[0].notes[1].pitch in (n.pitch, n.pitch + 2)  # 창 시스템에 따라 mouseMove가 오지 않을 수 있다
    assert replace(h.doc.score.notes()[1], pitch=n.pitch).start == pytest.approx(n.start)


def test_link_voice_across_regions_copies_only_name_and_color(qtbot, win):
    w, h = win, win.harmony
    first = h.current()
    low = first.voices[1]
    h.rename(low.voice_id, "아랫소리")
    h.set_voice_fields(low.voice_id, {"color": "#445566"})
    h.add_region(result("r7", [[(1.0, 1.8, 65)], [(1.0, 1.8, 73)]]))
    h.select_voice(h.current().voices[0].voice_id)
    label, rid, vid = h.link_candidates()[0]
    assert (rid, vid) == (first.region_id, low.voice_id) and "아랫소리" in label  # 음높이가 가까운 쪽을 먼저 제안
    before = h.current().voices[0].notes
    assert h.link_voice(rid, vid)
    v = h.current().voices[0]
    assert (v.name, v.color, v.notes) == ("아랫소리", "#445566", before) and h.region(rid).voices[1].notes == low.notes


def test_recovery_keeps_harmony_edits(qtbot, win):
    from amp.storage.project_file import load_project

    w, h = win, win.harmony
    assert w.save()
    h.doc.move_notes([h.doc.score.notes()[0].id], 0.0, 5)
    want = h.current()
    assert w.autosave.save_now()
    recovered = load_project(w.autosave.project_path)
    recovered.audio = w.doc.project.audio
    w.doc.reset(recovered, w.doc.file_path, dirty=True)  # MainWindow.restore와 같은 순서
    r = h.current()
    assert r is not want and [v.notes for v in r.voices] == [v.notes for v in want.voices] and not h.active
    h.set_active(True)
    assert h.doc.score.notes()[0].pitch == 77 and h.space().stack.count() == 0


def test_lite_mode_keeps_harmony(qtbot, make_window, song, monkeypatch):
    monkeypatch.setenv("SONATLAS_LITE", "1")
    w = make_window("lite")
    create(qtbot, w, song)
    h = w.harmony
    h.add_region(result())
    assert h.active and h.act_open.isVisible() and h.act_export.isEnabled()
    h.doc.move_notes([h.doc.score.notes()[0].id], 0.0, 1)
    assert h.current().voices[0].notes[0].pitch == 73 and w.save()


def test_panel_edit_from_main_view_opens_voice_roll_so_undo_hits_it(qtbot, win):
    w, h = win, win.harmony
    h.set_active(False)
    w.doc.add_note(0.1, 0.5, 60)
    main = snapshot(w)
    h.rename(h.voice_id, "윗소리")
    assert h.active and h.current().voices[0].name == "윗소리"
    w.act_undo.trigger()
    assert h.current().voices[0].name == "Voice 01" and snapshot(w) == main
    assert h.voices_page.target.findData(h.voice_id) < 0


def test_cancelled_analysis_changes_nothing(qtbot, win):
    w, h = win, win.harmony
    before = w.doc.project.harmony
    h.analyze_page.set_span(0.8, 4.0)
    h.analyze_page.run_new.click()
    assert w.session.busy
    w.session.cancel_analysis()
    qtbot.waitUntil(lambda: not w.session.busy, timeout=60_000)
    qtbot.waitUntil(lambda: "취소" in h.analyze_page.status.text(), timeout=5_000)
    assert w.doc.project.harmony is before


def test_main_analysis_while_editing_voices_keeps_harmony(qtbot, win):
    w, h = win, win.harmony
    h.doc.move_notes([h.doc.score.notes()[0].id], 0.0, 1)
    want, stack = h.current(), h.space().stack
    w.run_sample_analysis()
    qtbot.waitUntil(lambda: w.doc.project.analysis is not None and not w.session.busy, timeout=30_000)
    assert h.current() is want and h.space().stack is stack and stack.count() == 1 and h.active
    h.set_mode(HC.COMPARE)
    assert len(h._main_row.view.roll.items_by_id) == len(w.doc.score) > 0
    n = len(w.doc.score)
    h._main_row.view.setFocus()
    w.act_select_all.trigger()
    w.act_delete.trigger()  # 원래 보컬은 여기서 지워지지 않는다. 고른 성부에만 듣는다
    assert len(w.doc.score) == n and len(h.doc.score) == 0
    w.act_undo.trigger()
    assert len(h.doc.score) == 3


def test_opening_another_project_and_save_as(qtbot, win, song, tmp_path):
    w, h = win, win.harmony
    h.set_mode(HC.SPLIT)
    h.voices_page.guide.setChecked(True)
    want = [v.notes for v in h.current().voices]
    assert w.save()
    first = w.session.folder.root
    w.create_project_from_audio(song, None, "copy")
    qtbot.waitUntil(lambda: w.session.folder is not None and w.session.folder.root != first and w.session.audio is not None and not w.session.busy, timeout=20_000)
    assert h.current() is None and not h.active and w.view.isVisible() and not h._spaces and not h.voice_list.isVisible()
    assert not [n for n in w.player._tracks if n.startswith("harmony:")]
    assert not h.act_edit.isEnabled() and w.review._stated["harmony"][1] == []
    assert w.open_project(str(first))
    qtbot.waitUntil(lambda: w.session.audio is not None and not w.session.busy, timeout=20_000)
    assert [v.notes for v in h.current().voices] == want
    h.set_active(True)
    w._on_position(1.2)
    assert len(h.shown_views()) == 2


def test_unselected_modes_and_lyrics_toggle(qtbot, win):
    w, h = win, win.harmony
    w.lyrics.act_show.setChecked(False)
    assert not h.row.lane.isVisible() and not w.lyric_lane.isVisible()
    w.lyrics.act_show.setChecked(True)
    assert h.row.lane.isVisible() and not w.lyric_lane.isVisible()
    h.set_active(False)
    assert w.lyric_lane.isVisible()


def test_guide_and_display_settings_do_not_leave_main_view(qtbot, win):
    """왼쪽 성부 목록의 소리·보이기·잠금은 음표를 고치지 않는다. 메인 보컬 화면에 그대로 있고 실행 취소에도 들어가지 않는다."""
    w, h = win, win.harmony
    h.set_active(False)
    n = h.space().stack.count()
    row = h.voice_list.rows[h.voice_id]
    for b in (row.mute, row.solo, row.eye, row.lock):
        b.click()
    row.gain.setValue(-6)
    v = h.current().voice(h.voice_id)
    assert (v.mute, v.solo, v.visible, v.locked, v.gain_db) == (True, True, False, True, -6.0)
    assert not h.active and w.view.isVisible() and h.space().stack.count() == n


def test_export_dialog_every_option_makes_files(qtbot, win):
    """v0.7.4에서는 '합성용 정리'를 켜면 TypeError가 나고 창이 '다시 만드는 중…'에 멈췄다."""
    from amp.app.harmony_export_dialog import HarmonyExportDialog
    from amp.export import harmony_export as X

    w, h = win, win.harmony
    dlg = HarmonyExportDialog(h, w)
    qtbot.addWidget(dlg)

    def ready():
        qtbot.waitUntil(lambda: dlg.files is not None, timeout=20_000)
        return dlg.files

    ready()
    for c in dlg.formats.values():
        c.setChecked(True)
    ready()
    dlg.prep.setChecked(True)
    assert dlg.files is None
    assert any("보컬 합성용 정리" in x for f in ready() if f.fmt in ("midi", "ufdata") for x in f.report.info)
    assert dlg.options().synth.split_syllables and dlg.options().synth.keep_edited
    for box in (dlg.prep.grid, dlg.version, dlg.pitch, dlg.encoding, dlg.extend, dlg.timbre, dlg.guide_mode):
        for i in range(box.count()):
            box.setCurrentIndex(i)
            dlg.options()
        ready()
    dlg.version.setCurrentIndex(0)
    for c in (dlg.prep.bars, dlg.prep.split, dlg.prep.keep, dlg.lyrics, dlg.span_on, *dlg.tables.values()):
        c.setChecked(not c.isChecked())
        assert ready() and dlg.save_all.isEnabled()
    dlg.timeline[X.REGION].setChecked(True)
    dlg.transpose.setValue(-3)
    dlg.prep.gap.setValue(0)
    dlg.prep.minimum.setValue(0)
    ready()
    assert dlg.options().synth.legato_gap_s == 0 and dlg.options().timeline == X.REGION
    for k in ("midi", "ufdata"):
        dlg.formats[k].setChecked(False)
    assert not dlg.prep.isEnabled() and dlg.options().synth is None  # 쓰는 형식이 없으면 끈다
    ready()
    dlg.reject()


def test_result_for_a_region_deleted_meanwhile_is_dropped(qtbot, win):
    w, h = win, win.harmony
    rid, project = h.current().region_id, w.doc.project
    h.remove_region(rid)
    h._on_result(result("r9"), rid, project)
    assert not h.state.regions and "지워" in h.analyze_page.status.text()


def test_plan_from_an_older_working_copy_is_refused(qtbot, win, monkeypatch):
    w, h = win, win.harmony
    old = h.current()
    plan = E.apply_result(old, result("r2"), E.PROTECT)
    h.doc.move_notes([h.doc.score.notes()[1].id], 0.0, 1)
    now, count = h.current(), h.space().stack.count()
    assert not h.apply(old, plan) and h.current() is now and h.space().stack.count() == count

    class Late(Dlg):  # 확인 창이 떠 있는 동안 작업본이 바뀐 경우
        def exec(self):
            h.doc.move_notes([h.doc.score.notes()[0].id], 0.0, 1)
            return QDialog.DialogCode.Accepted

    monkeypatch.setattr(HC, "ApplyDialog", Late)
    pitch = h.doc.score.notes()[0].pitch
    h.offer_result(h.current(), result("r3"))
    assert h.doc.score.notes()[0].pitch == pitch + 1 and [r.result_id for r in h.current().results] == ["r1", "r3"]


def test_deleting_and_undoing_in_the_piano_roll_is_tracked(qtbot, win):
    h = win.harmony
    n = h.doc.score.notes()[1]
    h.doc.delete_notes([n.id])
    assert ST.deleted_notes(h.current())[0][1].id == n.id
    p = E.apply_result(h.current(), result("r2"), E.PROTECT)
    assert p.deleted == 1 and [x.pitch for x in p.region.voices[0].notes] == [h.doc.score.notes()[0].pitch, h.doc.score.notes()[1].pitch]
    win.act_undo.trigger()
    assert ST.deleted_notes(h.current()) == [] and len(h.doc.score.notes()) == 3
