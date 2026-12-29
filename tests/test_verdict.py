"""T156 (v0.9.9): 출시 판정이 근거에서 같은 답으로 다시 나온다. 근거가 모자라거나 다른 환경의 것이면 채워지지 않는다."""

import importlib.util
import json
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1] / "docs/eval_v100"
_s = importlib.util.spec_from_file_location("verdict", HERE / "verdict.py")
V = importlib.util.module_from_spec(_s)
_s.loader.exec_module(V)


def full() -> list[dict]:
    return [{"id": k, "what": k, "env": envs[-1], "status": "통과", "detail": "", "source": ""} for rules in V.RULES.values() for _n, keys, envs in rules for k in keys if not k.startswith("@")]


def test_t156_everything_in_place_passes_and_one_hole_does_not():
    assert all(v["ok"] for v in V.judge(full()).values())
    for hole in {r["id"] for r in full()}:
        got = V.judge([r for r in full() if r["id"] != hole])
        for name, rules in V.RULES.items():
            needs = {k for _n, keys, _e in rules for k in keys} | ({k for _n, keys, _e in V.RULES["안정판 후보"] for k in keys} if name.startswith("v1.0.0") else set())
            assert got[name]["ok"] == (hole not in needs), (hole, name)


@pytest.mark.parametrize("env", [V.WINE, V.MOCK, V.LINUX])
def test_t156_only_real_windows_fills_the_windows_condition(env):
    rows = [r | ({"env": env} if r["id"].startswith("windows_") else {}) for r in full()]
    got = V.judge(rows)
    assert not got["안정판 후보"]["ok"] and not got["v1.0.0 로컬 빌드"]["ok"] and got["시험용 빌드"]["ok"]
    c = next(c for c in got["안정판 후보"]["conditions"] if "Windows" in c["condition"])
    assert c["state"] == V.UNKNOWN and env in c["why"][0]


def test_t156_a_failure_is_not_hidden_by_a_pass_elsewhere_and_unknown_words_are_refused():
    rows = [*full(), {"id": "full_tests", "what": "", "env": V.LINUX, "status": "실패", "detail": "1개", "source": ""}]
    got = V.judge(rows)
    assert not got["시험용 빌드"]["ok"] and not got["안정판 후보"]["ok"]
    with pytest.raises(ValueError):
        V.judge([{"id": "x", "env": V.LINUX, "status": "대체로 통과"}])


@pytest.mark.skipif(not V.EVIDENCE.exists() or not V.OUT.exists(), reason="이 판의 근거를 아직 적지 않음")
def test_t156_the_written_verdict_comes_from_the_written_evidence():
    doc, wrote = json.loads(V.EVIDENCE.read_text(encoding="utf-8")), json.loads(V.OUT.read_text(encoding="utf-8"))
    assert wrote["verdicts"] == V.judge(doc["rows"]) and wrote["version"] == doc["version"] and wrote["commit"] == doc["commit"]
    for r in doc["rows"]:
        assert r["status"] == "미실행" or r["source"], r["id"]
