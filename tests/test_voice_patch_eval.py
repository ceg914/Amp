"""국소 보정 비교 도구의 자체 시험 (v0.7.5.2: T54의 도구). 일부러 망가뜨린 결과를 넣어 나쁜 값이 나오는지 본다. 모델은 돌리지 않는다."""

from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np
import pytest

from amp.devtools import voice_join_cases as JC
from amp.devtools import voice_patch_cases as PC
from amp.devtools import voice_patch_eval as PE
from amp.devtools import voice_sep_cases as CS
from amp.devtools import voice_sep_eval as SE
from amp.engine.harmony import joins as J
from amp.engine.harmony import patches as P
from tests.test_patches import comb, scene

SR, N = PE.SR, J.SPAN + 4 * PE.SR


@pytest.fixture(scope="module")
def song():
    """S0 경계 하나가 튀는 곡. (Base, 혼합음, 정답 성부)."""
    s0, mix, at = scene(SR, N, J.SPAN, right=((220, 0.5),))
    s0.setflags(write=False)
    s = SE.Separated(s0, NS(frames=1), [{"slot": i, "sounding": bool(s0[i].any())} for i in range(5)], [at], 0.0)
    b = PE.Base(s, [{"sample": at, "perm": [0, 1, 2, 3, 4]}], np.zeros((5, 1)), np.zeros(1), {}, {})
    a = comb(mix, SR, (220, 0.8)).astype(np.float32)  # 정답: 마스크가 바뀌지 않는 두 소리
    return b, mix, np.array([a, mix - a])


def row(song, est=None, ps=None, log=None, again=True):
    b, y, stems = song
    e, p, g, _t = PE.patched(b, y, P.Setting(), SR)
    est, ps, log = e if est is None else est, p if ps is None else ps, g if log is None else log
    return {"name": "시험", "voices": 2, "events": ["평상"], "dur": N / SR, "notes": {}, "methods": {
        "S0": PE.measure(b, b.s.waves, stems, y, ["평상"]), "L1": {**PE.measure(b, est, stems, y, ["평상"]), **PE.inspect(b, est, ps, log, stems, y, SR), "again": again}}}


def values(r):
    return {n: ok for n, _v, ok in PE.judge([r], "L1")}


COUNT = {"시간 경계 40곳 이상", "소리가 이어지는 경계만 세어도 40곳 이상·10% 이하"}


def test_a_clean_repair_passes_and_too_few_boundaries_never_do(song):
    r = row(song)
    got = values(r)
    assert r["methods"]["S0"]["bounds"][0]["clicked"] and not r["methods"]["L1"]["bounds"][0]["clicked"]
    assert {n for n, ok in got.items() if not ok} == COUNT and all(ok for _n, _v, ok in PE.judge([r] * 40, "L1"))
    doc = {"what": "시험", "commit": "", "cases_digest": "", "chosen": "L1", "cases": [r]}
    text = PE.report(doc)
    assert "적용" in text and "평상" in text and "nan" not in text


def test_a_touched_sample_outside_and_a_different_second_run_fail(song):
    b, y, _s = song
    est = PE.patched(b, y, P.Setting(), SR)[0]
    est[1, 1000] = np.nextafter(est[1, 1000], 1.0)  # 한 표본, 마지막 비트
    r = row(song, est)
    assert r["methods"]["L1"]["changed_outside"] == 1 and values(r)["고친 구간 밖의 변경 0표본"] is False
    assert values(row(song, again=False))["두 번 돌려 비트까지 같음"] is False


def test_new_clicks_cancellation_and_slipped_time_fail(song):
    b, y, _s = song
    est, ps, _log, _t = PE.patched(b, y, P.Setting(), SR)
    p = ps[0]
    w = est.copy()
    w[p.slot, p.start + 300:p.end] += 0.1  # 경계 표본이 아닌 고친 자리에서 튄다
    got = values(row(song, w))
    assert got["고친 자리의 새 클릭 0"] is False
    w, (a, z) = est.copy(), p.mixes[0]
    w[p.slot, a:z] *= 0.05  # 5ms 넘게 꺼진다
    got = values(row(song, w, [replace(q, y=w[q.slot, q.start:q.end]) for q in ps]))
    assert got["새 무음·상쇄 0 (두 가지 세는 법)"] is False
    w = est.copy()
    w[:, J.SPAN + 2000:] = est[:, J.SPAN + 1997: N - 3]
    assert values(row(song, w))["시간축 어긋남 0, 길이 같음"] is False


def test_swapped_and_lost_voices_fail(song):
    b, y, _s = song
    est = PE.patched(b, y, P.Setting(), SR)[0]
    w = est.copy()
    w[[0, 1], J.SPAN:] = est[[1, 0], J.SPAN:]
    got = values(row(song, w))
    assert not got["뒤바뀜 시간이 늘지 않음 (전체)"] and not got["SI-SDR 하락 0.2dB 이내"] and not got["성부 하나가 3dB 넘게 나빠지지 않음"]
    w = est.copy()
    w[1] = 0
    assert values(row(song, w))["누락 성부가 늘지 않음"] is False


def test_swap_seconds_are_split_by_distance():
    got = PE.near([{"start": 29.5, "end": 30.5}, {"start": 40.0, "end": 45.0}, {"start": 58.0, "end": 59.5}], [30 * SR, 60 * SR], SR)
    assert got == {"total": 7.5, "touch": 1.0, "near": 1.5, "rest": 6.0}


def test_final_runs_once_whole_and_with_one_candidate(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(PC, "digest", lambda what, run=map: "다른 값")
    monkeypatch.setattr(PE, "run_song", lambda *_a: pytest.fail("시작하면 안 된다"))
    out = tmp_path / "final.json"
    out.write_text("{}", encoding="utf-8")
    assert PE.main(["final"]) == 2 and "--out" in capsys.readouterr().out
    assert PE.main(["final", "--out", str(out)]) == 2 and out.read_text(encoding="utf-8") == "{}"
    text = capsys.readouterr().out
    assert "이미 있습니다" in text and "다른 값" in text
    assert PE.main(["final", "--out", str(tmp_path / "x.json"), "--cache", str(tmp_path)]) == 2 and "보관한 분리 결과" in capsys.readouterr().out
    assert next(iter(PE.CANDIDATES)) == "L1" and PE.CANDIDATES["L1"] == P.Setting()


def test_the_songs_are_new_and_every_event_is_covered():
    seeds = {*PC.SEED.values()}
    assert len(seeds) == 2 and not seeds & {*JC.SEED.values(), *CS.SEED.values()}
    for split, per in (("dev", 3), ("final", 6)):
        got = [e for i in PC.names(split) for e in PC.events(split, i)]
        assert len(got) == 3 * PC.SONGS[split] and {got.count(e) for e in PC.EVENTS} == {per}
    assert 3 * PC.SONGS["final"] >= 60 and 6 * (len(PC.EVENTS) - len(PC.QUIET)) >= 40
    assert PC.BOUNDS == tuple(J.SPAN * k for k in (1, 2, 3)) and all(b % (30 * SR) for b in PC.BOUNDS)
