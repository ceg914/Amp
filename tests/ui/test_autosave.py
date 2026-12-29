import os

from amp.app.autosave import AutosaveManager
from amp.app.document import ProjectDocument
from amp.core.model import Project, Score
from amp.storage.project_file import load_project
from tests.conftest import note


def test_autosave_writes_only_when_dirty(qapp, tmp_path):
    doc = ProjectDocument()
    mgr = AutosaveManager(doc, str(tmp_path), interval_ms=3_600_000)
    assert not mgr.save_now()
    doc.reset(Project(score=Score(notes=[note("a", 0, 1)])), None, dirty=True)
    assert mgr.save_now()
    assert not mgr.save_now()  # 바뀐 것이 없으면 다시 쓰지 않는다
    assert os.path.exists(mgr.project_path)
    assert [n.id for n in load_project(mgr.project_path).score.notes()] == ["a"]
    doc.mark_saved(str(tmp_path / "saved.ampproj"))
    mgr.save_now()
    assert not os.path.exists(mgr.project_path)
    mgr.shutdown()


def test_active_session_is_not_orphan(qapp, tmp_path):
    doc = ProjectDocument()
    doc.reset(Project(score=Score(notes=[note("a", 0, 1)])), "/x/orig.ampproj", dirty=True)
    mgr = AutosaveManager(doc, str(tmp_path), interval_ms=3_600_000)
    mgr.save_now()
    assert AutosaveManager.find_orphans(str(tmp_path)) == []
    mgr.shutdown()


def test_orphan_after_crash(qapp, tmp_path):
    doc = ProjectDocument()
    doc.reset(Project(score=Score(notes=[note("a", 0, 1)])), "/x/orig.ampproj", dirty=True)
    mgr = AutosaveManager(doc, str(tmp_path), interval_ms=3_600_000)
    mgr.save_now()
    # 비정상 종료: 잠금만 풀리고 복구 파일은 남는다
    mgr._lock.unlock()
    entries = AutosaveManager.find_orphans(str(tmp_path))
    assert len(entries) == 1
    assert entries[0].original_path == "/x/orig.ampproj"
    assert entries[0].session_id == mgr.session_id
    AutosaveManager.remove_entry(entries[0])
    assert AutosaveManager.find_orphans(str(tmp_path)) == []


# --- v0.9.5 T152: 자동 저장이 실패하거나 끊길 때. 실제 강제 종료와 가득 찬 디스크는 docs/eval_v100/save_faults.py가 한다 ---

def test_t152_the_project_it_belongs_to_is_written_first_and_whole(qapp, tmp_path, monkeypatch):
    """전에는 음표를 쓴 뒤에 어느 프로젝트의 것인지를 바로 덮어 썼다. 그사이에 끊기면 원래 프로젝트를 몰랐다."""
    from amp.app import autosave as A

    doc = ProjectDocument()
    doc.reset(Project(score=Score(notes=[note("a", 0, 1)])), "/x/노래", dirty=True)
    mgr = AutosaveManager(doc, str(tmp_path), interval_ms=3_600_000)
    order = []
    real_meta, real_members = A.atomic_write_json, A.write_members
    monkeypatch.setattr(A, "atomic_write_json", lambda p, o: (order.append("meta"), real_meta(p, o)))
    monkeypatch.setattr(A, "write_members", lambda p, m: (order.append("project"), real_members(p, m)))
    assert mgr.save_now() and order == ["meta", "project"]
    mgr._lock.unlock()
    assert [e.original_path for e in AutosaveManager.find_orphans(str(tmp_path))] == ["/x/노래"]


def test_t152_a_failed_autosave_says_why_and_tries_again(qapp, tmp_path, monkeypatch):
    """모의: 디스크 부족 오류를 일으킨다."""
    import errno

    from amp.app import autosave as A

    doc = ProjectDocument()
    doc.reset(Project(score=Score(notes=[note("a", 0, 1)])), "/x/노래", dirty=True)
    mgr = AutosaveManager(doc, str(tmp_path), interval_ms=3_600_000)
    why, real = [], A.write_members
    mgr.failed.connect(why.append)

    def fails(*_a):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(A, "write_members", fails)
    mgr._on_timer()
    assert len(why) == 1 and "공간이 부족" in why[0] and doc.is_dirty and not os.path.exists(mgr.project_path)
    monkeypatch.setattr(A, "write_members", real)
    mgr._on_timer()
    assert os.path.exists(mgr.project_path) and len(why) == 1
    mgr.shutdown()


def test_t152_an_unreadable_autosave_is_kept(qtbot, make_window, tmp_path):
    w = make_window("a")
    path = os.path.join(w.autosave.directory, "broken.ampproj")
    with open(path, "wb") as f:
        f.write(b"PK\x03\x04 half")
    entry = AutosaveManager.find_orphans(w.autosave.directory)[0]
    w.restore(entry)
    assert not os.path.exists(path) and os.path.getsize(path + ".unreadable") == 9 and "지우지 않았습니다" in w.errors[0]
    assert AutosaveManager.find_orphans(w.autosave.directory) == []  # 켤 때마다 다시 묻지 않는다
