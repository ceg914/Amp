"""최종 비교의 셈 (v0.8.5, T125): 빠진 음절을 분모에 남기고, 곡으로 묶고, 짝이 안 맞는 결과를 거부한다."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("eval85_final", ROOT / "docs/eval_v085/final.py")
F = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F)


def result(errors, starts, songs):
    m = F.MAIN["ko"]
    lines = [{"way": "V", "scene": k, "voice": 0, "line": 0, "lang": "ko", "all": {m: [e, 0, 0, 10]}} for k, e in enumerate(errors)]
    sounds = []
    for k, row in enumerate(starts):
        sounds += [{"way": "V", "scene": k, "voice": 0, "q": q, "lang": "ko", "start": t, "end": t, "warned": False} for q, t in enumerate(row)] + [{"way": "V", "scene": k, "voice": 0, "q": None, "sung": 10.0, "warn_s": 0.0}]
    empty = [{"way": "V", "scene": k, "voice": 0, "what": "", "words": 1, "default": 0, "seconds": 1.0} for k in range(len(errors))]
    return {"split": "x", "lines": lines, "sounds": sounds, "empty": empty, "drafts": []}, [{"lang": "ko", "songs": [s], "who": ["a"]} for s in songs]


def test_t125_missing_syllables_stay_in_the_denominator_and_songs_are_the_unit():
    a, scenes = result([5, 5, 5, 5, 5, 5], [[0.01, None]] * 6, ["a", "a", "b", "c", "d", "e"])
    b, _s = result([4, 4, 4, 4, 4, 4], [[0.01, 0.2]] * 6, ["a", "a", "b", "c", "d", "e"])
    d = F.compare(a, b, scenes)
    m = d["metrics"]
    assert m["시작 ±100ms"]["ko"]["a"] == [6, 12] and m["정렬하지 못함"]["ko"]["a"] == [6, 12] and m["정렬하지 못함"]["ko"]["b"] == [0, 12]
    r = m["받아쓰기 오류"]["ko"]
    assert r["a"] == [30, 60] and r["b"] == [24, 60] and r["relative"] == -20 and r["units"] == 5 and r["ci_pp"] == [-10, -10]
    assert d["size"]["ko"] == {"scenes": 6, "songs": 5, "singers": 1}
    assert json.loads(json.dumps(d)) == d


def test_t125_few_songs_get_no_interval_and_shared_songs_are_one_unit():
    a, scenes = result([5] * 4, [[0.01]] * 4, ["a", "b", "c", "d"])
    r = F.compare(a, a, scenes)["metrics"]["받아쓰기 오류"]["ko"]
    assert r["ci_pp"] is None and "4개" in r["why"]
    assert len(set(F.clusters([{"songs": ["a", "b"]}, {"songs": ["b", "c"]}, {"songs": ["d"]}]))) == 2
    assert len(set(F.clusters([{}, {}, {}]))) == 3  # 합성 장면은 저마다 한 묶음


def test_t125_results_with_different_scenes_are_refused():
    a, scenes = result([5] * 3, [[0.01]] * 3, "abc")
    b, _s = result([5] * 2, [[0.01]] * 2, "ab")
    with pytest.raises(SystemExit, match="성부가 다릅니다"):
        F.compare(a, b, scenes)
