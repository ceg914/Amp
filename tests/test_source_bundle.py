"""깨끗한 소스 묶음 (T131)과 과거 이력 점검 (T129). 둘 다 작은 시험 저장소에서 돌린다."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def load(rel: str):
    spec = importlib.util.spec_from_file_location(Path(rel).stem + "_t131", ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


B = load("scripts/source_bundle.py")
SONG = "가나다라 마바사아 자차카타"  # 시험이 지어낸 '가사'


def git(d: Path, *a: str) -> str:
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false", *a], cwd=d, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    d = tmp_path / "저장소"
    (d / "amp").mkdir(parents=True)
    (d / "docs").mkdir()
    (d / "amp/__init__.py").write_text('__version__ = "9.9.9"\n')
    (d / "run.bat").write_bytes(b"@echo off\necho hi\n")
    (d / "run.sh").write_bytes(b"#!/bin/sh\necho hi\n")
    (d / "docs/THIRD_PARTY.md").write_text("설명\n", encoding="utf-8")
    git(d, "init", "-q", "-b", "main")
    git(d, "add", "-A")
    git(d, "update-index", "--chmod=+x", "run.sh")
    git(d, "commit", "-qm", "처음")
    return d


def commit(d: Path, rel: str, data: bytes) -> None:
    (d / rel).parent.mkdir(parents=True, exist_ok=True)
    (d / rel).write_bytes(data)
    git(d, "add", "-f", rel)
    git(d, "commit", "-qm", "더함")


def test_bundle_round_trip(repo, tmp_path):
    r = B.make(tmp_path / "out", "HEAD", root=repo)
    assert r["problems"] == {} and r["left_out"] == [] and [x["files"] for x in r["made"]] == [4, 4]
    with zipfile.ZipFile(tmp_path / "out/SONATLAS-9.9.9-windows.zip") as z:
        assert z.read("SONATLAS-9.9.9/run.bat") == b"@echo off\r\necho hi\r\n"
        assert not any(".git/" in n for n in z.namelist())
    with tarfile.open(tmp_path / "out/SONATLAS-9.9.9-chromebook-linux.tar.gz") as t:
        assert t.getmember("SONATLAS-9.9.9/run.sh").mode & 0o111


def test_uncommitted_and_unlisted_files_stay_out(repo, tmp_path):
    (repo / "docs/메모.md").write_text("커밋하지 않음", encoding="utf-8")
    commit(repo, "docs/그림.png", b"\x89PNG....")
    commit(repo, "음악/노래.wav", b"RIFF....WAVE")
    commit(repo, "amp/voice.safetensors", b"\x08" + b"\0" * 7 + b"{}      ")
    r = B.make(tmp_path / "out", "HEAD", root=repo)
    assert r["left_out"] == sorted(["docs/그림.png", "음악/노래.wav", "amp/voice.safetensors"]) and r["problems"] == {}
    with zipfile.ZipFile(tmp_path / "out/SONATLAS-9.9.9-windows.zip") as z:
        assert len(z.namelist()) == 4


@pytest.mark.parametrize(("rel", "data", "why"), [
    ("docs/a.txt", b"RIFF\x00\x00\x00\x00WAVE", "음원"),  # 이름을 바꾼 음원
    ("docs/b.txt", b"PK\x03\x04zzzz", "압축"),
    ("docs/c.json", (64).to_bytes(8, "little") + b'{"__metadata__":{}}', "모델"),
    ("docs/d.md", ("C:" + "\\Users\\박서연\\Music\\곡").encode(), "개인 폴더"),
    ("docs/e.md", b"/ho" + b"me/parkseoyeon/x", "개인 폴더"),
    ("docs/f.txt", b"token ghp_" + b"a1B2" * 9, "열쇠"),
    ("docs/g.txt", b"\xff\xfe\x00\x01\x02" * 9, "글이 아님"),
    ("docs/h.json", json.dumps({"k": SONG}, ensure_ascii=False).encode(), "가사 조각"),
])
def test_refuses_without_quoting(repo, tmp_path, rel, data, why):
    """하나라도 걸리면 묶음이 없다. 까닭에는 걸린 글이 없다."""
    commit(repo, rel, data)
    r = B.make(tmp_path / "out", "HEAD", B.word_pieces(SONG), repo)
    assert r["made"] == [] and not (tmp_path / "out").exists()
    text = json.dumps(r["problems"], ensure_ascii=False)
    assert why in text and rel in r["problems"]
    for secret in ("박서연", "parkseoyeon", "a1B2", "마바사아", "가나다라"):
        assert secret not in text


def test_reports_stay_out_and_their_links_go_to_the_site(repo, tmp_path):
    """v0.9.9: 보고서와 평가 문서는 넣지 않는다. 남긴 글의 링크는 끊기지 않고, 시험이 읽는 자료는 남는다."""
    readme = "[판정](SONATLAS_X_REPORT.md) [잰 값](docs/eval_v100/긴 글.md) [값](docs/eval_v100/값.md#둘째) [조건](docs/THIRD_PARTY.md) [밖](https://example.com/a.md) [칸](#설치) [키](Ctrl+B)\n"
    for rel, text in {"README.md": readme, "SONATLAS_X_REPORT.md": "보고", "METRICS.json": "{}", "RELEASE_NOTES_v9.9.8.md": "앞", "RELEASE_NOTES_v9.9.9.md": "이번", "docs/eval_v100/값.md": "값",
                      "docs/eval_v100/windows.md": "[값](값.md) [조건](../THIRD_PARTY.md)", "docs/eval_v100/verdict.py": "x = 1\n", "tests/a.json": "{}"}.items():
        commit(repo, rel, text.encode())
    r = B.make(tmp_path / "out", "HEAD", root=repo)
    assert r["problems"] == {} and r["left_out"] == []
    assert r["reports"] == sorted(["SONATLAS_X_REPORT.md", "METRICS.json", "RELEASE_NOTES_v9.9.8.md", "docs/eval_v100/값.md"])
    with zipfile.ZipFile(tmp_path / "out/SONATLAS-9.9.9-windows.zip") as z:
        got = {n.partition("/")[2]: z.read(n).decode() for n in z.namelist()}
    assert set(got) == {"README.md", "RELEASE_NOTES_v9.9.9.md", "amp/__init__.py", "run.bat", "run.sh", "docs/THIRD_PARTY.md", "docs/eval_v100/windows.md", "docs/eval_v100/verdict.py", "tests/a.json"}
    value = B.SITE + "docs/eval_v100/%EA%B0%92.md"
    assert got["README.md"] == readme.replace("(SONATLAS_X", f"({B.SITE}SONATLAS_X").replace("(docs/eval_v100/값.md#", f"({value}#")
    assert got["docs/eval_v100/windows.md"] == f"[값]({value}) [조건](../THIRD_PARTY.md)"


def test_check_finds_what_was_added_later(repo, tmp_path):
    B.make(tmp_path / "out", "HEAD", root=repo)
    p = tmp_path / "out/SONATLAS-9.9.9-windows.zip"
    with zipfile.ZipFile(p, "a") as z:
        z.writestr("SONATLAS-9.9.9/.git/config", "x")
        z.writestr("SONATLAS-9.9.9/amp/__pycache__/a.pyc", "x")
    got = B.check(p)["problems"]
    assert set(got) == {".git/config", "amp/__pycache__/a.pyc"}


def test_this_repository_passes():
    """지금 커밋: 허용 목록에서 빠지는 파일이 없고 걸리는 것도 없다."""
    if not (ROOT / ".git").exists():
        pytest.skip("소스 묶음에는 .git이 없음 (묶음은 만들 때 검사한다)")
    src = B.committed("HEAD", ROOT)
    assert sorted(p for p in src if not B.allowed(p)) == []
    assert B.scan({p: B.as_shipped(p, v[0]) for p, v in src.items()}) == {}
    assert B.DOCS <= src.keys()  # 이름이 바뀌거나 지워진 것이 목록에 남지 않는다


def test_history_scan_is_read_only_and_quiet(repo, tmp_path):
    """T129: 지운 뒤에도 과거에 남은 글을 찾고, 어느 참조에서 닿는지 적고, 글은 보이지 않고, 저장소를 바꾸지 않는다."""
    commit(repo, "docs/결과.json", json.dumps({SONG: 1}, ensure_ascii=False).encode())
    old = git(repo, "rev-parse", "HEAD")
    git(repo, "branch", "보관")
    git(repo, "reset", "-q", "--hard", "HEAD~1")
    words = tmp_path / "words.txt"
    words.write_text(SONG, encoding="utf-8")
    before = git(repo, "for-each-ref"), git(repo, "status", "--porcelain"), sorted(p.name for p in (repo / ".git").iterdir())
    r = subprocess.run([sys.executable, "-I", str(ROOT / "docs/eval_v100/history.py"), str(repo), "--words", str(words), "--commit", old, "--out", str(tmp_path / "h.json")],
                       capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    got = json.loads((tmp_path / "h.json").read_text(encoding="utf-8"))
    assert list(got["found"]["lyric"]) == ["docs/결과.json"] and list(got["found"]["lyric"]["docs/결과.json"]["refs"]) == ["refs/heads/보관"]
    c = got["commits"][0]
    assert c["exists"] and not c["from_head"] and c["refs"] == {"refs/heads/보관": "로컬 가지"}
    assert "가나다라" not in r.stdout + (tmp_path / "h.json").read_text(encoding="utf-8")
    assert before == (git(repo, "for-each-ref"), git(repo, "status", "--porcelain"), sorted(p.name for p in (repo / ".git").iterdir()))
