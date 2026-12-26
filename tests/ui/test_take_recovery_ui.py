"""구버전이 재채보 결과를 구간 전체에 반영해 사라진 음표를 창에서 되돌린다. 0.7.5 프로젝트를 열고 저장한다 (v0.7.5.1: T43·T44·T45의 화면 부분)."""

import json
import shutil

import pytest
from PySide6.QtCore import Qt

from amp.app import separation_controller as SC
from amp.engine.harmony import edits as E
from amp.engine.harmony import revoice as RV
from amp.engine.harmony import state as ST
from amp.project import separation_store as SS
from amp.project import take_recovery as TR
from amp.project import voice_results as VR
from tests.test_voice_results import as_075, listed
from tests.ui.test_harmony_ui import win  # noqa: F401 - 고정 자료
from tests.ui.test_separation_ui import add, settle


def one_take(s, slot=0):
    """슬롯 하나를 다시 채보한 결과."""
    from dataclasses import replace

    f = s.result()
    v = f.voices[0]
    t = replace(f, result_id="t_take", voices=(replace(v, voice_id="tv", notes=tuple(n.with_(id="t" + n.id) for n in v.notes)),), items=(),
                meta={"model": {"id": RV.MODEL_ID, "name": RV.MODEL_NAME, "version": "1"}, "versions_code": {}, "separation": {"id": s.sid, "slot": slot},
                      "input": {"kind": "separated", "id": f"{s.sid}:{slot}", "label": "분리 파형 슬롯 1"}})
    SS.save_take(s, slot, {}, t)
    return t


@pytest.fixture
def old(qtbot, win):  # noqa: F811
    """재채보 결과를 반영하고 저장한 뒤 0.7.5의 저장 모양으로 바꾼 프로젝트 (창, 폴더, 결과 id)."""
    w = win
    s = add(w)
    settle(qtbot, w)
    h = w.harmony
    r = h.current()
    assert h.apply(r, RV.plan(r, r.voices[0].voice_id, one_take(s), E.PROTECT))
    assert w.save()
    folder = w.session.folder
    w.session.close()
    return w, folder, as_075(folder.paths.harmony)


def opened(qtbot, w, folder):
    assert w.session.open_folder(str(folder.root))
    settle(qtbot, w)
    qtbot.wait(30)


def lines(w):
    return [[(n.start, n.end, n.pitch) for n in v.notes] for v in w.harmony.current().voices]


def test_a_0_7_5_project_is_only_moved_by_saving(qtbot, old):
    w, folder, tid = old
    root = folder.paths.harmony
    assert tid in listed(root)
    opened(qtbot, w, folder)
    h = w.harmony
    assert not w.doc.is_dirty and tid in listed(root) and "옮깁니다" in h.analyze_page.stale.text()  # 열기만 해서는 바뀌지 않고, 저장하면 바뀐다고 알린다
    ids = lambda c: [c.itemData(i) for i in range(c.count())]  # noqa: E731
    assert tid not in ids(h.analyze_page.results) and tid not in ids(h.interval_page.side_a)
    was = lines(w)
    assert w.save()
    assert "옮깁니다" not in h.analyze_page.stale.text()
    assert tid not in listed(root) and list((folder.root / "backup").rglob(f"{tid}.npz"))
    w.session.close()
    opened(qtbot, w, folder)
    assert lines(w) == was and [t.result_id for t in h.current().takes] == [tid]


def test_history_survives_cache_clearing_separation_removal_and_save_as(qtbot, old, tmp_path):
    w, folder, tid = old
    opened(qtbot, w, folder)
    was = lines(w)
    w.session.clear_cache()
    assert w.save()
    w.session.save_as(str(tmp_path / "사본"), "사본")
    settle(qtbot, w)
    qtbot.waitUntil(lambda: str(w.session.folder.root) != str(folder.root), timeout=20_000)
    shutil.rmtree(w.session.folder.paths.harmony / "separations")  # 분리 결과를 지워도 이미 받아들인 음표와 그 출처는 남는다
    copy = w.session.folder
    w.session.close()
    opened(qtbot, w, copy)
    r = w.harmony.current()
    assert lines(w) == was and [t.result_id for t in r.takes] == [tid] and r.note_status(r.voices[0], r.voices[0].notes[0]) == "original"
    assert tid not in listed(copy.paths.harmony) and tid not in listed(folder.paths.harmony)


def hurt(folder, tid):
    p = folder.paths.harmony / "region_001/region.json"
    before = p.read_bytes()
    d = json.loads(before)
    d["voices"], d["active_result"] = d["voices"][:1], tid
    p.write_text(json.dumps(d), encoding="utf-8")
    p.with_name("region.json.bak").write_bytes(before)
    m = json.loads(folder.paths.project_json.read_text(encoding="utf-8"))
    folder.paths.project_json.write_text(json.dumps({**m, "app_version": "0.7.4.5"}), encoding="utf-8")


def test_restore_undo_dismiss_and_later(qtbot, old):
    w, folder, tid = old
    opened(qtbot, w, folder)
    whole = lines(w)
    w.session.close()
    hurt(folder, tid)
    opened(qtbot, w, folder)
    d = w.take_recovery.dlg
    assert d is not None and d.isVisible() and d.table.rowCount() == sum(map(len, whole[1:])) and not w.doc.is_dirty
    assert {d.table.item(i, 5).text() for i in range(d.table.rowCount())} == {TR.LEVELS[TR.SURE]} and "성부째 사라짐" in d.table.item(0, 2).text()
    d.later.click()
    assert not w.doc.is_dirty and len(lines(w)) == 1
    w.take_recovery.act.trigger()
    d = w.take_recovery.dlg
    d.table.item(0, 0).setCheckState(Qt.CheckState.Unchecked)
    d.put.click()
    assert sum(map(len, lines(w))) == sum(map(len, whole)) - 1 and "남은 1개" in w.statusBar().currentMessage()
    w.undo_group.undo()  # 한 번에 되돌아간다
    assert len(lines(w)) == 1 and w.harmony.current().misapplied is not None
    w.undo_group.redo()
    assert w.harmony.current().misapplied is not None
    w.take_recovery.act.trigger()
    w.take_recovery.dlg.all.click()
    w.take_recovery.dlg.put.click()
    assert lines(w) == whole and w.harmony.current().misapplied is None and w.harmony.current().active_result != tid
    assert w.save()
    w.session.close()
    opened(qtbot, w, folder)
    assert lines(w) == whole and not (w.take_recovery.dlg and w.take_recovery.dlg.isVisible())
    w.take_recovery.act.trigger()
    assert "찾지 못했습니다" in w.statusBar().currentMessage()


def test_dismissing_is_remembered(qtbot, old):
    w, folder, tid = old
    hurt(folder, tid)
    opened(qtbot, w, folder)
    was = lines(w)
    w.take_recovery.dlg.leave.click()
    assert lines(w) == was and w.doc.is_dirty and w.save()
    w.session.close()
    opened(qtbot, w, folder)
    assert lines(w) == was and not (w.take_recovery.dlg and w.take_recovery.dlg.isVisible())


def test_unclear_result_is_shown_but_cannot_be_applied(qtbot, old, monkeypatch):
    w, folder, tid = old
    p = folder.paths.harmony / f"region_001/results/{tid}.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    d["meta"].pop("separation")
    p.write_text(json.dumps(d), encoding="utf-8")
    opened(qtbot, w, folder)
    h, box = w.harmony, w.harmony.analyze_page.results
    i = box.findData(tid)
    assert i >= 0 and "출처 불명" in box.itemText(i)
    said = []
    monkeypatch.setattr(h, "error", said.append)
    was = h.current()
    h.apply_stored(tid)
    assert h.current() is was and len(said) == 1 and "초의 이 결과는" in said[0]
    assert ST.scope_of(was.whole(tid)) == ST.UNCLEAR


def test_waveforms_arrive_even_if_the_list_is_read_again_meanwhile(qtbot, win):  # noqa: F811
    """0.7.5는 파형을 읽는 동안 목록을 다시 읽으면 읽은 파형을 버리고 다시 읽지도 않았다."""
    s = add(win)
    c: SC.SeparationController = win.harmony.sep
    c.reload()
    c.reload()
    qtbot.waitUntil(lambda: bool(c._waves.get(s.sid)), timeout=5_000)


def test_index_is_part_of_the_conflict_check(qtbot, old):
    w, folder, _tid = old
    opened(qtbot, w, folder)
    assert w.save()
    f = w.session.folder
    p = f.paths.harmony / VR.INDEX
    p.write_bytes(p.read_bytes() + b"\n")
    assert f.conflicting_files() == ["harmony/voice_results/index.json"]
