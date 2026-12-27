"""원본 보존 사본: 저장된 그대로 복사하고 대조한다 (v0.7.6.1, T89)."""

from types import SimpleNamespace

import pytest

from amp.core.errors import AnalysisCancelled, StorageError
from amp.project import keep_copy as KC


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "내 노래 프로젝트"
    for name, data in (("project.json", b'{"id": 1}'), ("analysis/harmony/region_001/results/t1.npz", b"\x00\x01" * 5000), ("backup/a/region.json", b"{}"), ("cache/big.bin", b"x" * 99),
                       (".sonatlas.lock", b""), ("analysis/.tmp-1", b"half"), ("analysis/x.part", b"half")):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(data)
    (root / "exports").mkdir()
    return root


def tree(root):
    return {p.relative_to(root).as_posix(): (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}


def test_copy_is_the_same_bytes_and_leaves_the_source_alone(project, tmp_path):
    was, seen = tree(project), []
    k = KC.make(project, tmp_path, "사본 시험", lambda f, m: seen.append(f))
    assert tree(project) == was and seen[-1] == 1.0
    got = tree(k.folder)
    want = {n for n in was if n.startswith(("project.json", "analysis/harmony", "backup"))}
    assert set(got) == want | {KC.LIST} and all(got[n][0] == was[n][0] for n in want) and k.files == len(want)
    assert (k.folder / "exports").is_dir() and not (k.folder / "cache").exists()
    assert KC.check(k.folder) == [] and str(tmp_path) not in (k.folder / KC.LIST).read_text("utf-8")  # 목록에 개인 경로가 없다
    (k.folder / "project.json").write_bytes(b"{}")
    (k.folder / "backup/a/region.json").unlink()
    assert sorted(KC.check(k.folder)) == ["backup/a/region.json", "project.json"]
    again = KC.make(project, tmp_path, "사본 시험")
    assert again.folder != k.folder and KC.check(again.folder) == []  # 이미 있는 폴더를 덮지 않는다


def test_cancel_disk_full_and_bad_copy_leave_nothing(project, tmp_path, monkeypatch):
    was, out = tree(project), tmp_path / "밖"
    out.mkdir()

    def stop(n=[0]):
        n[0] += 1
        if n[0] > 2:
            raise AnalysisCancelled("취소")

    with pytest.raises(AnalysisCancelled):
        KC.make(project, out, "사본", stop=stop)
    assert not list(out.iterdir())
    monkeypatch.setattr(KC.shutil, "disk_usage", lambda _p: SimpleNamespace(free=1000))
    with pytest.raises(StorageError, match="디스크 공간"):
        KC.make(project, out, "사본")
    monkeypatch.undo()

    def full(a, b):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(KC.shutil, "copy2", full)
    with pytest.raises(StorageError, match="디스크 공간"):
        KC.make(project, out, "사본")
    monkeypatch.undo()

    def flip(a, b):
        with open(b, "wb") as f:
            f.write(b"broken")

    monkeypatch.setattr(KC.shutil, "copy2", flip)
    with pytest.raises(StorageError, match="다릅니다"):
        KC.make(project, out, "사본")
    monkeypatch.undo()
    assert not list(out.iterdir()) and tree(project) == was
    with pytest.raises(StorageError, match="안에는"):
        KC.make(project, project / "exports", "사본")
    assert tree(project) == was


def test_a_folder_someone_else_left_is_not_removed(project, tmp_path):
    left = tmp_path / "사본.part"
    left.mkdir()
    (left / "남의 파일").write_text("x")
    with pytest.raises(StorageError, match="만들다 만"):
        KC.make(project, tmp_path, "사본")
    assert (left / "남의 파일").read_text() == "x"
