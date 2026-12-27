"""저장본에서 사용자 편집을 되돌리는 창 (v0.7.5.2: T57·T58의 화면 부분)."""

import json

import pytest
from PySide6.QtCore import Qt

from amp.core import fileio
from amp.engine.harmony import state as ST
from amp.project import edit_recovery as ER
from tests.ui.test_harmony_ui import win  # noqa: F401 - 고정 자료
from tests.ui.test_take_recovery_ui import old, opened  # noqa: F401


def content(w):
    r = w.harmony.current()
    return [(v.name, [(n.id, n.start, n.end, n.pitch) for n in v.notes], {k: [x.note_id for x in ks] for k, ks in v.lyrics.alignment.links.items()}) for v in r.voices], {k for k in r.marks if k.startswith(ST.GONE)}


@pytest.fixture
def lost(qtbot, old):  # noqa: F811
    """둘째 성부의 음표를 고치고 넣고 가사를 이은 뒤, 구버전이 구간 전체를 교체해 저장한 프로젝트 (창, 폴더, 고친 상태)."""
    from amp.lyrics import linking

    w, folder, tid = old
    opened(qtbot, w, folder)
    h = w.harmony
    h.set_active(True)
    h.select_voice(h.current().voices[1].voice_id)
    ns = sorted(h.doc.score.notes(), key=lambda n: n.start)
    h.doc.move_notes([ns[0].id], 0.0, 1)
    mine = h.doc.add_note(h.current().start + 0.01, h.current().start + 0.06, 50)
    h.apply_lyrics("가 나")
    syl = [x.id for x in h.doc.lyrics.text.syllables]
    h.doc.push_lyrics(linking.set_links(h.doc.lyrics, syl[0], [ns[0].id]), "연결")
    h.doc.push_lyrics(linking.set_links(h.doc.lyrics, syl[1], [mine]), "연결")
    want = content(w)
    # 0.7.5가 저장한 모양: 결과 파일이 구간의 results에 있다
    assert w.save()
    w.session.close()
    from tests.test_voice_results import as_075

    root = folder.paths.harmony
    as_075(root)
    p = root / "region_001/region.json"
    before = p.read_bytes()
    d = json.loads(before)
    for v in d["voices"][1:]:
        v["notes"] = []
        for row in (v.get("alignment") or {}).get("syllables", ()):
            row["linked_note_ids"], row["links"] = [], []
    d["voices"], d["active_result"] = [v for v in d["voices"] if v["notes"] or "lyrics" in v], tid
    d["marks"] = {}
    p.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    p.with_name("region.json.bak").write_bytes(before)
    m = json.loads(folder.paths.project_json.read_text(encoding="utf-8"))
    folder.paths.project_json.write_text(json.dumps({**m, "app_version": "0.7.4.5"}), encoding="utf-8")
    opened(qtbot, w, folder)
    return w, folder, want


def files(folder):
    return {p.relative_to(folder.root).as_posix(): p.read_bytes() for d in ("analysis", "backup") for p in (folder.root / d).rglob("*") if p.is_file()}


def test_three_way_view_restore_and_undo(qtbot, lost):
    w, folder, want = lost
    d = w.take_recovery.dlg
    assert d is not None and d.isVisible() and not w.doc.is_dirty
    t = d.table
    head = [t.horizontalHeaderItem(t.horizontalHeader().logicalIndex(i)).text() for i in range(t.columnCount())]
    assert head[:8] == ["되돌리기", "구간", "성부", "시각", "종류", "지금 작업본", "수정 전 저장본", "최초 자동 분석"]
    rows = [[t.item(i, c).text() for c in (7, 8, 9, 10, 5)] for i in range(t.rowCount())]
    kinds = {x[0]: x for x in rows}
    assert kinds["고친 음표"][1] == "없음" and "가사 '가'" in kinds["고친 음표"][2] and kinds["고친 음표"][3] != kinds["고친 음표"][2] and kinds["넣은 음표"][3].startswith("없음")
    assert "바로 앞의 저장본" in d.boxes["region_001"].currentText()
    was, before = files(folder), content(w)
    d.all.click()
    d.put.click()
    assert content(w) == want and not d.isVisible()
    now = files(folder)
    assert {k: now[k] for k in was} == was and any(k.endswith("before-edit-recovery/region_001/source.json") for k in now)  # 저장하기 전에는 backup에 사본만 더해진다
    w.undo_group.undo()
    assert content(w) == before
    w.undo_group.redo()
    assert content(w) == want
    assert w.save()
    w.session.close()
    opened(qtbot, w, folder)
    assert content(w) == want and not (w.take_recovery.dlg and w.take_recovery.dlg.isVisible())


def test_a_preview_made_before_a_change_is_compared_again(qtbot, lost):
    w, folder, _want = lost
    d, h = w.take_recovery.dlg, w.harmony
    n = d.table.rowCount()
    h.set_active(True)
    h.select_voice(next(v.voice_id for v in h.current().voices if not v.notes))
    d.table.item(0, 0).setCheckState(Qt.CheckState.Unchecked)
    picked = d.picked()
    h.doc.add_note(h.current().end - 0.05, h.current().end - 0.01, 51)  # 창을 띄워 둔 채 음표를 하나 넣었다
    was, disk = content(w), files(folder)
    d.put.click()
    assert d.isVisible() and content(w) == was and files(folder) == disk and "다시 견주었습니다" in d.warn.text()
    assert d.table.rowCount() == n and d.picked() == picked  # 고른 것은 지킨다
    d.put.click()
    assert not d.isVisible() and any(x[3] == 51 for v in content(w)[0] for x in v[1])


def test_nothing_is_restored_when_the_copy_cannot_be_kept(qtbot, lost, monkeypatch):
    w, folder, want = lost
    d = w.take_recovery.dlg
    was, disk = content(w), files(folder)

    def full(*_a, **_k):
        raise OSError(28, "no space")

    with monkeypatch.context() as m:
        m.setattr(fileio, "_replace", full)
        d.all.click()
        d.put.click()
    assert d.isVisible() and content(w) == was and not w.doc.is_dirty and files(folder) == disk and "작업본은 그대로" in d.warn.text()
    d.put.click()
    assert content(w) == want


def test_failed_save_after_restore_keeps_every_copy(qtbot, lost, monkeypatch):
    """되돌린 뒤 저장이 실패해도 디스크의 작업본과 저장본은 그대로고, 다시 저장하면 끝난다."""
    w, folder, want = lost
    d = w.take_recovery.dlg
    d.all.click()
    d.put.click()
    root = folder.paths.harmony / "region_001"
    was = {p.name: p.read_bytes() for p in root.glob("region.json*")}
    real = fileio._replace

    def fail(src, dst):
        if str(dst).endswith("region.json"):
            raise OSError(28, "no space")
        return real(src, dst)

    with monkeypatch.context() as m:
        m.setattr(fileio, "_replace", fail)
        assert not w.save()
    assert (root / "region.json").read_bytes() == was["region.json"] and w.doc.is_dirty and content(w) == want
    assert any(p.read_bytes() == was["region.json.bak"] for p in (folder.root / "backup").rglob("*") if p.is_file())  # 편집이 든 저장본은 이미 따로 남아 있다
    assert w.save()
    w.session.close()
    opened(qtbot, w, folder)
    assert content(w) == want


def test_choosing_to_leave_it_is_one_edit_and_the_menu_still_finds_it(qtbot, lost):
    w, folder, want = lost
    was = content(w)
    w.take_recovery.dlg.leave.click()
    assert content(w) == was and w.doc.is_dirty and w.save()
    w.session.close()
    opened(qtbot, w, folder)
    assert not (w.take_recovery.dlg and w.take_recovery.dlg.isVisible())
    w.take_recovery.act.trigger()  # 마음이 바뀌면 메뉴에서 연다. 그때도 backup의 저장본이 있다
    d = w.take_recovery.dlg
    assert d.isVisible() and "backup/" in d.boxes["region_001"].currentText()
    d.all.click()
    d.put.click()
    assert content(w) == want


def test_without_a_copy_it_says_only_automatic_notes(qtbot, lost):
    w, folder, want = lost
    w.session.close()
    (folder.paths.harmony / "region_001/region.json.bak").unlink()
    opened(qtbot, w, folder)
    d = w.take_recovery.dlg
    assert d.isVisible() and "자동 음표만 복원 가능" in d.boxes["region_001"].currentText() and "자동 음표만 복원 가능" in d.about.text()
    assert {d.table.item(i, 7).text() for i in range(d.table.rowCount())} == {"자동 음표"}
    d.all.click()
    d.put.click()
    assert content(w) != want


def test_unusable_copies_are_listed_with_a_reason(qtbot, lost):
    w, folder, _want = lost
    p = folder.root / "backup/x/region_001/region.json"
    p.parent.mkdir(parents=True)
    p.write_bytes(b"{")
    w.take_recovery.show(True)
    assert "쓰지 않은 저장본 1개: backup/x/region.json — " + ER.COPY_STATES[ER.BROKEN] in w.take_recovery.dlg.about.text()


def test_mixed_takes_are_noticed_and_saved_only_on_request(qtbot, old):  # noqa: F811
    """0.7.5가 재채보 결과를 다시 섞어 둔 프로젝트: 알리기만 하고, 사용자가 누를 때 저장해 옮긴다."""
    w, folder, tid = old
    opened(qtbot, w, folder)  # 이 고정 자료는 슬롯과 성부의 대응을 적기 전이라, 처음 열 때 그것만 적는다
    w.session.close()
    was = files(folder)
    opened(qtbot, w, folder)
    x = w.take_recovery.note
    assert x is not None and x.isVisible() and files(folder) == was and not w.doc.is_dirty
    next(b for b in x.buttons() if "나중에" in b.text()).click()
    assert files(folder) == was
    w.take_recovery.show(False)
    next(b for b in w.take_recovery.note.buttons() if "저장" in b.text()).click()
    qtbot.wait(30)
    assert not list((folder.paths.harmony / "region_001/results").glob(f"{tid}.*")) and (folder.paths.harmony / f"voice_results/{tid}.npz").exists()
    w.take_recovery.show(False)
    assert w.take_recovery.note is None


def test_keep_copy_before_moving(qtbot, old, tmp_path, monkeypatch):  # noqa: F811
    """안내 창에서 원본 보존 사본을 만든다: 원래 폴더는 그대로이고, 사본에는 저장된 파일이 그대로 있다. 그 뒤에 저장해 옮겨도 사본은 바뀌지 않는다 (T89)."""
    from amp.app import main_window as MW
    from amp.project import keep_copy as KC

    w, folder, tid = old
    opened(qtbot, w, folder)
    w.session.close()
    opened(qtbot, w, folder)
    was, out = files(folder), tmp_path / "보관"
    out.mkdir()
    monkeypatch.setattr(MW.QFileDialog, "getExistingDirectory", lambda *a, **k: str(out))
    x = w.take_recovery.note
    assert "막을 수 없습니다" in x.informativeText()
    next(b for b in x.buttons() if "원본 보존" in b.text()).click()
    qtbot.waitUntil(lambda: any(KC.LIST == p.name for p in out.glob("*/*")) and not list(out.glob("*.part")), timeout=5000)
    kept = next(out.iterdir())
    assert files(folder) == was and KC.check(kept) == [] and not w.doc.is_dirty
    assert (kept / "analysis/harmony/region_001/results" / f"{tid}.npz").exists()  # 옮기기 전의 모양 그대로
    assert w.save()
    assert KC.check(kept) == []
    w.act_keep_copy.trigger()  # 메뉴에서도 만든다
    qtbot.waitUntil(lambda: len([p for p in out.iterdir() if (p / KC.LIST).exists()]) == 2, timeout=5000)
