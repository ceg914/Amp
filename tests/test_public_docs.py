"""공개 저장소의 글에 개인 PC 경로나 인증 정보가 들어가지 않게 지킨다 (v0.7.4.2)."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOME = re.compile(r"(?:[A-Za-z]:\\+Users\\+|/Users/|/home/)(?!<|사용자|user\b|…|\.\.\.)[\w가-힣.-]+", re.IGNORECASE)
KEYS = re.compile(r"ghp_\w{20}|github_pat_\w{20}|\bsk-[A-Za-z0-9]{20}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY")


def _texts():
    for pattern in ("*.md", "docs/**/*.md", "docs/**/*.json", "docs/**/*.txt", "scripts/**/*", "installer/*"):
        for p in ROOT.glob(pattern):
            if p.is_file() and p.suffix in (".md", ".json", ".txt", ".py", ".bat", ".ps1", ".sh", ".nsi"):
                yield p, p.read_text(encoding="utf-8", errors="replace")


def test_no_personal_paths_or_keys_in_public_files():
    bad = [f"{p.relative_to(ROOT)}:{i}" for p, text in _texts() for i, line in enumerate(text.splitlines(), 1) if HOME.search(line) or KEYS.search(line)]
    assert bad == []


def test_patterns_catch_what_they_should():
    assert HOME.search(r"C:\Users\someone\Downloads\a.mid") and HOME.search("/home/someone/x") and not HOME.search(r"C:\Users\<사용자>\Downloads")
