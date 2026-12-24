"""기존 방식(Legacy)의 내보내기는 0.7.4.1과 바이트까지 같아야 한다 (날짜·프로그램 판·무작위 음절 id 제외)."""

import json
from pathlib import Path

from tests.legacy_exports import hashes


def test_legacy_exports_are_identical_to_0_7_4_1():
    want = json.loads((Path(__file__).parent / "data" / "legacy_exports_0741.json").read_text(encoding="utf-8"))
    got = hashes()
    assert set(got) == set(want) and len(want) > 60
    assert [k for k in want if got[k] != want[k]] == []
