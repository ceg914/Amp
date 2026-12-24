"""구버전이 버린 화음 보호 구간을 창에서 되돌린다 (v0.7.4.3)."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QMessageBox

from amp.app.protect_recovery_dialog import ProtectRecoveryDialog
from amp.core import protect as PT
from amp.project import protect_recovery as PR
from tests.test_protect_recovery import as_0741, as_0742, tree
from tests.ui.test_harmony_ui import win  # noqa: F401 - 고정 자료


@pytest.fixture
def lost(win, qtbot):  # noqa: F811
    """보호 구간 둘을 저장한 뒤 옛 버전이 저장한 프로젝트. (창, 폴더, 보호 구간)"""
    w = win
    h = w.harmony
    h.select_voice(h.current().voices[0].voice_id)
    h.set_active(True)
    w.protect.add(1.2, 1.4, PT.BREATH)
    w.protect.add(2.6, 2.8, PT.REST)
    assert w.save()
    spans = h.current().protect
    folder = w.session.folder
    w.session.close()
    as_0741(folder)
    return w, folder, spans


def opened(qtbot, w, folder):
    assert w.session.open_folder(str(folder.root))
    qtbot.waitUntil(lambda: not w.session.busy and w.protect_recovery.dlg is not None, timeout=20_000)
    return w.protect_recovery.dlg


def test_restore_undo_save_and_reopen(qtbot, lost):
    w, folder, spans = lost
    before = tree(folder.paths.harmony)
    d = opened(qtbot, w, folder)
    assert isinstance(d, ProtectRecoveryDialog) and d.table.rowCount() == 2
    assert any(str(folder.paths.harmony / PR.FILE) in x.text() for x in d.findChildren(QLabel))  # 복구 자료가 어디 있는지 보여 준다
    notes = [[(n.id, n.start, n.end, n.pitch) for n in v.notes] for v in w.harmony.current().voices]
    d.later.click()
    assert tree(folder.paths.harmony) == before and not w.doc.is_dirty and len(w.harmony.current().protect) == 0  # 취소하면 아무것도 바뀌지 않는다
    w.protect_recovery.act.trigger()
    d = w.protect_recovery.dlg
    d.table.item(1, 0).setCheckState(Qt.CheckState.Unchecked)
    d.put.click()
    assert w.harmony.current().protect.spans == spans.spans[:1] and w.harmony.current().lost.spans == spans.spans[1:]  # 고르지 않은 것은 남아 있다
    assert "1개" in w.statusBar().currentMessage() and "남은" in w.statusBar().currentMessage()
    w.undo_group.undo()
    assert w.harmony.current().lost is not None and len(w.harmony.current().protect) == 0
    w.protect_recovery.act.trigger()
    w.protect_recovery.dlg.put.click()
    assert w.harmony.current().protect == spans
    assert [[(n.id, n.start, n.end, n.pitch) for n in v.notes] for v in w.harmony.current().voices] == notes
    assert w.save()
    w.session.close()
    assert w.session.open_folder(str(folder.root))
    qtbot.waitUntil(lambda: not w.session.busy, timeout=20_000)
    qtbot.wait(20)
    assert w.harmony.current().protect == spans and w.harmony.current().lost is None and not (w.protect_recovery.dlg and w.protect_recovery.dlg.isVisible())


def test_restoring_one_region_leaves_the_other_question_open(qtbot, lost):
    w, folder, spans = lost
    root = folder.paths.harmony
    d = json.loads((root / "region_001" / "region.json").read_text(encoding="utf-8"))
    assert "protect" not in d
    opened(qtbot, w, folder).later.click()
    h = w.harmony
    r1 = h.current()
    r2 = replace(h.region("region_001"), region_id="region_002", name="구간 2", lost=replace(r1.lost, evidence=PR.UNCLEAR))
    w.doc.project.harmony = w.doc.project.harmony.with_region(r2, activate=False)
    w.protect_recovery.act.trigger()
    d = w.protect_recovery.dlg
    assert d.table.rowCount() == 4 and set(d.picked()) == {"region_001"}  # 확실하지 않은 구간은 미리 고르지 않는다
    d.put.click()
    assert h.region("region_001").protect == spans and h.region("region_001").lost is None
    assert len(h.region("region_002").protect) == 0 and h.region("region_002").lost.spans == spans.spans
    w.protect_recovery.act.trigger()
    assert w.protect_recovery.dlg.table.rowCount() == 2


def test_leaving_it_empty_is_recorded(qtbot, lost):
    w, folder, _spans = lost
    opened(qtbot, w, folder).leave.click()
    assert w.doc.is_dirty and w.save()
    d = json.loads((folder.paths.harmony / "region_001" / "region.json").read_text(encoding="utf-8"))
    assert d["protect"]["spans"] == [] and PR.read(folder.paths.harmony)[0].entries["region_001"]["spans"] == []


def test_uncertain_loss_is_not_preselected(qtbot, lost):
    w, folder, _spans = lost
    as_0742(folder, set())
    d = opened(qtbot, w, folder)
    assert d.picked() == {} and not d.put.isEnabled()
    d.later.click()


def test_project_from_0742_offers_a_copy_without_touching_files(qtbot, lost, monkeypatch):
    w, folder, spans = lost
    path = folder.paths.harmony / "region_001" / "region.json"
    d = json.loads(path.read_text(encoding="utf-8"))
    d["protect"] = PT.to_dict(spans)
    path.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    (folder.paths.harmony / PR.FILE).unlink()
    before = {k: v for k, v in tree(Path(folder.root)).items() if not k.startswith(".")}
    box = opened(qtbot, w, folder)
    assert isinstance(box, QMessageBox) and "0.7.4.1" in box.informativeText()
    assert {k: v for k, v in tree(Path(folder.root)).items() if not k.startswith(".")} == before
    next(b for b in box.buttons() if b.text() == "복구본 만들기").click()
    assert (folder.paths.harmony / PR.FILE).exists() and path.read_bytes() == json.dumps(d, ensure_ascii=False).encode("utf-8")
    assert not w.doc.is_dirty and w.save()  # 방금 만든 파일을 남이 바꾼 것으로 보지 않는다
