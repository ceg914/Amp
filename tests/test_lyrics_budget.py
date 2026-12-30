"""가사 인식의 시간 한도·취소·시간 초과 (v0.7.6.1: T81~T83). 실제 가중치 없이 돈다.
whisper 라이브러리의 transcribe는 진짜를 쓰고, 신경망은 무작위 값의 작은 것이다. 글자의 정확도는 여기서 보지 않는다. 실제 모델로 잰 시간은 docs/eval_v080/timing.md에 있다."""

import json
import os
import sys
import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from amp.core.errors import AnalysisCancelled, AnalysisError, AnalysisTimeout
from amp.engine.context import CancelToken
from amp.lyrics import budget as BG
from amp.lyrics import engine as LE


def res(lp=-0.5, ratio=1.0):
    return SimpleNamespace(avg_logprob=lp, compression_ratio=ratio)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def meter(audio=40.0, **k):
    c = Clock()
    said = []
    return BG.Meter(replace(BG.DEFAULT, **k), audio, c, said.append), c, said


def turn(m, c, start, end, results, cost=3.0):
    """창 하나를 whisper처럼 돈다: 온도를 올려 가며 되풀이."""
    seen = []
    lad = BG.Ladder(m, lambda: (start, end))
    for t in lad:
        if m.jump is not None:
            seen.append("jump")
            break
        if lad.replay is not None:
            seen.append(("again", lad.replay))
            lad.replay = None
            break
        r = results[min(len(seen), len(results) - 1)]
        c.t += cost
        m.tried(r, t, cost)
        seen.append(t)
        if r.avg_logprob >= -1 and r.compression_ratio <= 2.4:
            break
    return seen


def test_retries_are_capped_and_the_best_attempt_is_kept():
    m, c, _ = meter()
    bad = [res(-1.5), res(-1.2), res(-2.0), res(-0.1)]
    got = turn(m, c, 0, 30, bad)
    assert got[:3] == [0.0, 0.2, 0.4] and got[3] == ("again", bad[1])  # 셋 가운데 가장 나은 것. 네 번째 온도는 없다
    m, c, _ = meter(retries=0)
    assert turn(m, c, 0, 30, bad) == [0.0]
    m, c, _ = meter(retries=5)
    assert len([x for x in turn(m, c, 0, 30, [res(-2)]) if isinstance(x, float)]) == 6  # 0.7.6과 같은 여섯 번
    assert BG.better(res(-3.0, 1.0), res(-0.1, 9.0)) and not BG.better(res(-2), res(-1))


def test_attempts_stuck_in_a_loop_do_not_use_up_the_retries():
    """세 번 모두 같은 말만 되풀이하면 그 가운데 하나를 쓰는 수밖에 없었다 (개발 자료 두 성부에서 헛말 187글자)."""
    loop = lambda lp: res(lp, 13.8)  # noqa: E731
    m, c, _ = meter()
    low = [loop(-0.3), loop(-0.1), loop(-0.1), res(-2.5), res(-1.6), res(-3.0)]
    got = turn(m, c, 0, 30, low)
    assert got == [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, ("again", low[4])]  # 되풀이 셋을 빼고 두 번 더. 되풀이가 아닌 것 가운데 고른다
    m, c, _ = meter()
    assert turn(m, c, 0, 30, [loop(-0.3), res(-0.4)]) == [0.0, 0.2]
    m, c, _ = meter()
    assert len([x for x in turn(m, c, 0, 30, [loop(-0.3)]) if isinstance(x, float)]) == 6  # 끝까지 되풀이여도 여섯 번에서 멈춘다
    m, c, _ = meter(retries=0)
    assert turn(m, c, 0, 30, [loop(-0.3)]) == [0.0]  # 다시 하지 않기로 했으면 하지 않는다
    m, c, _ = meter(window_s=10.0)
    assert len([x for x in turn(m, c, 0, 30, [loop(-0.3)], cost=6.0) if isinstance(x, float)]) == 2  # 시간 한도는 그대로 걸린다
    m, c, _ = meter()
    m.begin(0, 30)
    assert not m.last_try()
    for k in range(5):
        m.tried(None, 0.2 * k, 1.0, BG.LOOP)
    assert m.last_try() and m.may_retry()  # 여섯 번째만 끊지 않는다


def test_a_sliver_left_at_the_end_is_not_decoded():
    m, c, _ = meter(audio=16.5)
    assert turn(m, c, 0, 16.5, [res()]) == [0.0]
    assert turn(m, c, 16.34, 16.5, [res()]) == ["jump"] and m.log[-1].skipped == "tail" and not m.unfinished
    m, c, _ = meter(audio=16.5, cut_loops=False)
    assert turn(m, c, 16.34, 16.5, [res()]) == [0.0]  # 0.7.6과 같은 설정에서는 예전처럼 듣는다


def test_automatic_limits_follow_the_first_decode_and_never_restart():
    m, c, said = meter(audio=90.0)
    assert m.total == BG.TOTAL_MAX and said == [BG.FIRST_S]
    turn(m, c, 0, 30, [res()], cost=20.0)
    assert m.unit == 20.0 and m.window == 80.0 and m.total == 8 * 20 * 3
    assert said[-1] == pytest.approx(m.total - 20 + 80)  # 부른 쪽에 남은 시간과 여유를 알린다
    before = m.left
    m.again = True  # 다시 듣기로 넘어가도 시계는 그대로 간다
    turn(m, c, 5, 10, [res()], cost=7.0)
    assert m.left == pytest.approx(before - 7.0)
    fast, c, _ = meter()
    turn(fast, c, 0, 30, [res()], cost=0.2)
    assert (fast.window, fast.total) == (BG.WINDOW_MIN, BG.TOTAL_MIN)  # GPU처럼 빨라도 아래 한도가 있다


def test_no_progress_windows_are_skipped_and_reported():
    m, c, _ = meter()
    assert turn(m, c, 0, 30, [res()]) == [0.0]
    assert turn(m, c, 1, 31, [res()]) == [0.0] and turn(m, c, 2, 32, [res()]) == ["jump"]
    assert m.jump == 5.0 and m.record()["skips"] == [[2, 7.0]]
    assert turn(m, c, 7, 37, [res()]) == [0.0]  # 건너뛴 뒤에는 다시 듣는다
    m.again = True
    for s in (10.0, 11.0):
        assert turn(m, c, s, 20, [res()]) == [0.0]
    assert turn(m, c, 12.0, 20, [res()]) == ["jump"] and m.jump == 8.0  # 다시 듣기에서는 그 구간의 나머지를 그만둔다
    m, c, _ = meter(slow_steps=0)
    turn(m, c, 0, 30, [res()])
    assert turn(m, c, 1, 31, [res()]) == [0.0]
    assert turn(m, c, 1, 31, [res()]) == ["jump"]  # 전혀 나아가지 못하면 설정과 상관없이 끊는다


def test_time_is_checked_inside_a_decode_and_unfinished_spans_are_listed():
    m, c, _ = meter(total_s=30.0)
    turn(m, c, 0, 30, [res()], cost=5.0)
    m.begin(30, 40)
    c.t = 29.0
    m.check()
    c.t = 31.0
    with pytest.raises(BG.Stop) as e:
        m.check()
    assert e.value.why == BG.TOTAL
    m.cut(e.value.why)
    assert m.unfinished == [[30, 40, "total"]] and m.stopped == "total" and m.timed
    m.begin(40, 50)
    assert m.jump == 0.0 and len(m.unfinished) == 2  # 뒤의 창은 듣지 않고 적기만 한다
    m, c, _ = meter(window_s=10.0)
    m.begin(0, 30)
    m.tried(res(-1.4), 0.0, 4.0)
    c.t = 11.0
    with pytest.raises(BG.Stop) as e:
        m.check()
    m.cut(e.value.why)
    assert not m.unfinished and m.timed  # 앞의 시도가 하나 끝났으므로 그 결과를 쓴다. 그래도 온전한 결과로 보관하지 않는다


def test_repeating_tokens_are_found_only_when_long():
    assert BG.looping([5, 6, 7] * 11) and not BG.looping([5, 6, 7] * 10)
    assert BG.looping([1, 2, 3] + [9] * 32) and not BG.looping(list(range(200)))
    chorus = list(range(20)) * 3  # 스무 토큰짜리 후렴 세 번은 정상이다
    assert not BG.looping(chorus)


def test_setting_ranges_and_cache_key():
    for bad in ({"retries": 6}, {"total_s": 5.0}, {"window_s": -1}, {"jump_s": 0.0}):
        with pytest.raises(ValueError):
            BG.Budget(**bad)
    assert BG.with_total(10).total_s == 600 and BG.with_total(0).total_s == 0 and BG.with_total(5, 0).retries == 0
    assert BG.DEFAULT.key() == BG.with_total(3).key()  # 시간 한도는 온전한 결과를 바꾸지 않는다
    assert BG.DEFAULT.key() != BG.with_total(0, 5).key()
    assert BG.join([(0, 5), (5.2, 10), (12, 20), (20.5, 41)]) == [(0, 10), (12, 20), (20.5, 41)]


# --- 진짜 whisper.transcribe와 작은 무작위 신경망 ----------------------------------------------


@pytest.fixture(scope="module")
def tiny():
    pytest.importorskip("whisper")
    torch = pytest.importorskip("torch")
    from whisper.model import ModelDimensions, Whisper

    def build(seed=0, stall=None):
        torch.manual_seed(seed)
        m = Whisper(ModelDimensions(80, 1500, 16, 2, 1, 51865, 48, 16, 2, 1)).eval()
        with torch.no_grad():
            for p in m.parameters():
                if p.ndim > 1:
                    p.normal_(0, 0.05)
        if stall is not None:
            old = m.decoder.forward

            def slow(*a, **k):
                stall()
                return old(*a, **k)

            m.decoder.forward = slow
        return m

    return build


def listen(tiny, monkeypatch, y, budget, **k):
    from amp.lyrics import asr

    monkeypatch.setattr(asr, "model_downloaded", lambda n, r: True)
    monkeypatch.setattr(asr, "load_model", lambda *a, **kw: tiny(**k))
    said = []
    got = asr.transcribe(y, model_name="turbo", language="ko", device="cpu", download_root=".", report=lambda f, m: None, options={"gap_fill": True}, budget=budget, limit=said.append)
    return got, said


def song(seconds):
    t = np.arange(int(16000 * seconds)) / 16000
    return (0.3 * np.sin(2 * np.pi * 220 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)


def test_real_transcribe_loop_ends_within_the_limits(tiny, monkeypatch):
    clock = Clock()  # 컴퓨터가 붐비면 실제 시계로는 시간 한도에 걸린다. 여기서는 되풀이의 수만 본다. 시간 한도는 바로 아래 시험이 본다
    monkeypatch.setattr(BG.Meter.__init__, "__defaults__", (clock, BG.Meter.__init__.__defaults__[1]))
    got, said = listen(tiny, monkeypatch, song(35), replace(BG.DEFAULT, retries=1))
    b = got["stats"]["budget"]
    assert b["log"] and not b["unfinished"] and not b["timed"] and b["unit_s"] is not None
    assert all(len(w["tries"]) <= 2 for w in b["log"])  # 창마다 처음 한 번과 되풀이 한 번
    starts = [w["start"] for w in b["log"] if not w["again"]]
    assert starts[0] == 0 and starts == sorted(starts) and starts[-1] < 35
    assert said[:2] == [BG.DEFAULT.load_s, BG.FIRST_S] and len(said) == 3


def test_running_out_of_time_keeps_what_finished_and_names_the_rest(tiny, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(BG.time, "monotonic", clock)
    monkeypatch.setattr(BG.Meter.__init__, "__defaults__", (clock, BG.Meter.__init__.__defaults__[1]))
    slow = lambda: setattr(clock, "t", clock.t + 0.5)  # noqa: E731
    got, _ = listen(tiny, monkeypatch, song(95), BG.Budget(retries=0, total_s=60.0, window_s=1800.0, slow_steps=0), stall=slow)
    b = got["stats"]["budget"]
    assert b["stopped"] == "total" and b["timed"] and b["unfinished"]
    first = b["unfinished"][0][0]
    assert b["unfinished"][-1][1] == pytest.approx(95.0, abs=0.1)
    assert all(s["start"] < first + 0.01 for s in got["segments"])  # 듣지 못한 데에 글자를 만들지 않는다
    assert b["elapsed_s"] < 60 + 5


def test_without_a_budget_nothing_changes(tiny, monkeypatch):
    from amp.lyrics import asr

    monkeypatch.setattr(asr, "model_downloaded", lambda n, r: True)
    y = song(6)
    out = []
    for b in (None, BG.LIKE_076):
        monkeypatch.setattr(asr, "load_model", lambda *a, **k: tiny())
        got = asr.transcribe(y, model_name="turbo", language="ko", device="cpu", download_root=".", report=lambda f, m: None, options={"gap_fill": False}, **({"budget": b} if b else {}))
        out.append(json.dumps(got["segments"], sort_keys=True))
        assert ("budget" in got["stats"]) == (b is not None)
    assert out[0] == out[1]


# --- 돌아오지 않는 호출: 작업 프로세스를 끝낸다 ---------------------------------------------------


def fake_worker(tmp_path, body):
    """진행률은 계속 보내면서 돌아오지 않는 작업 프로세스."""
    p, code = tmp_path / "py", tmp_path / "worker.py"
    code.write_text("import json, sys, time, os\ndef say(**k):\n    print(json.dumps(k), flush=True)\n" + body, encoding="utf-8")
    p.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{code}" "$@"\n', encoding="utf-8")  # 셔뱅에 바로 적으면 띄어쓰기가 든 폴더에서 못 띄운다
    p.chmod(0o755)
    return str(p)


@pytest.mark.skipif(os.name == "nt", reason="셔뱅 스크립트")
def test_a_hung_call_ends_even_while_progress_keeps_coming(tmp_path):
    from amp.engine.worker_client import run_worker

    pid = tmp_path / "pid"
    py = fake_worker(tmp_path, f"open({str(pid)!r}, 'w').write(str(os.getpid()))\nsay(event='limit', seconds=1.0)\nwhile True:\n    say(event='progress', fraction=0.5, message='디코딩 중')\n    time.sleep(0.05)\n")
    t = time.monotonic()
    with pytest.raises(AnalysisTimeout) as e:
        run_worker("asr", {"limit_s": 30.0}, python=py)
    assert 0.8 < time.monotonic() - t < 6 and e.value.code == "timeout" and "저장하지 않았습니다" in str(e.value)
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid.read_text()), 0)  # 그 프로세스는 남아 있지 않다


@pytest.mark.skipif(os.name == "nt", reason="셔뱅 스크립트")
def test_cancel_timeout_and_failure_are_told_apart_and_the_next_run_works(tmp_path):
    from amp.engine.worker_client import run_worker

    hang = fake_worker(tmp_path, "while True:\n    time.sleep(0.1)\n")
    token = CancelToken()
    threading.Timer(0.3, token.cancel).start()
    t = time.monotonic()
    with pytest.raises(AnalysisCancelled):
        run_worker("asr", {"limit_s": 30.0}, token=token, python=hang)
    assert time.monotonic() - t < 3
    (tmp_path / "b").mkdir()
    bad = fake_worker(tmp_path / "b", "say(event='error', code='oom', message='메모리', detail='')\nsys.exit(1)\n")
    with pytest.raises(AnalysisError) as e:
        run_worker("asr", {"limit_s": 30.0}, python=bad)
    assert not isinstance(e.value, AnalysisTimeout) and e.value.code == "oom"
    (tmp_path / "c").mkdir()
    ok = fake_worker(tmp_path / "c", "say(event='result', x=1)\n")
    assert run_worker("asr", {"limit_s": 30.0}, python=ok)["x"] == 1
    assert run_worker("probe", {})  # 진짜 작업 프로세스도 이어서 된다


# --- 결과 보관 -----------------------------------------------------------------------------


def raw(timed, **k):
    return {"segments": [{"start": 0.5, "end": 1.0, "text": "가", "words": []}], "language": "ko", "language_probability": 1.0, "model": "turbo", "device": "cpu", "gaps": [],
            "stats": {"budget": {"timed": timed, "unfinished": [[1.0, 2.0, "total"]] if timed else []}}, **k}


def engine_with(tmp_path, answers):
    calls = []

    def runner(command, args, progress, token, numba):
        calls.append(args)
        (LE.Path(args["out_dir"]) / "asr.json").write_text(json.dumps(raw(answers[len(calls) - 1])), encoding="utf-8")
        return {}

    return LE.LyricsEngine(runner), calls


def test_partial_results_are_returned_but_never_stored_as_finished(tmp_path, monkeypatch):
    monkeypatch.setattr(LE.tempfile, "tempdir", str(tmp_path / "t"))
    (tmp_path / "t").mkdir()
    import soundfile as sf

    sf.write(tmp_path / "v.wav", np.zeros(16000 * 3), 16000)
    req = LE.LyricsRequest(str(tmp_path / "v.wav"), "보컬 1", str(tmp_path / "cache"), str(tmp_path / "w"), str(tmp_path / "m"), "cpu", "turbo", "ko", budget=BG.DEFAULT)
    eng, calls = engine_with(tmp_path, [True, False, False])
    a, reused = eng.recognize(req)
    assert not reused and a.settings["stats"]["budget"]["unfinished"] and not list((tmp_path / "t").iterdir())
    b, reused = eng.recognize(req)  # 다시 하면 처음부터 다시 한다
    assert not reused and len(calls) == 2
    _c, reused = eng.recognize(replace(req, budget=BG.with_total(3)))  # 온전한 결과는 시간 한도를 바꿔도 다시 쓴다
    assert reused and len(calls) == 2
    assert calls[0]["limit_s"] == BG.DEFAULT.load_s and calls[0]["budget"]["retries"] == BG.DEFAULT.retries
    _d, reused = eng.recognize(replace(req, budget=None))  # 메인 보컬의 열쇠는 예전 그대로라 섞이지 않는다
    assert not reused and "limit_s" not in calls[2] and "budget" not in calls[2]
