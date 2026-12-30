"""긴 곡을 고칠 때마다 도는 작업이 쌓이지 않는다 (v0.9.9, T152). 전에는 60분 곡을 세 번 고치면 1.2GB씩 쥔 검토가 셋 돌아,
작업 자리 셋을 모두 차지했다. 그사이에 시작한 분석과 내보내기는 차례를 기다렸고 취소도 듣지 않았다."""

import gc
import threading
import time
import weakref

import numpy as np

from amp.app import workers
from amp.app.review_controller import R
from amp.audio.data import AudioData
from amp.core.errors import AnalysisCancelled


def test_t152_only_the_last_review_keeps_running(qtbot, window, monkeypatch):
    w = window
    w.session.raw_stems = {n: AudioData(np.zeros((8000, 2), np.float32), 8000) for n in ("vocals", "instrumental")}
    lock, running, most, stopped = threading.Lock(), set(), [0], []
    gate = threading.Event()

    def slow(notes, v, i, sr, check=lambda: None):
        me = threading.get_ident()
        with lock:
            running.add(me)
            most[0] = max(most[0], len(running))
        try:
            while not gate.wait(0.005):
                check()
        except BaseException:
            stopped.append(1)
            raise
        finally:
            with lock:
                running.discard(me)
        return ["마지막"]

    monkeypatch.setattr(R, "separation_leak_rules", slow)
    shown = []
    monkeypatch.setattr(w.review, "_show", lambda *_a: shown.append(list(w.review.items)))
    try:
        for k in range(8):
            w.review.refresh()
            qtbot.waitUntil(lambda k=k: len(running) == 1 and len(stopped) == k, timeout=10_000)
        assert most[0] <= 2  # 앞의 것이 멈추는 동안만 둘이다
        t, seen = time.perf_counter(), []
        for _ in range(2):  # 검토가 도는 동안에도 다른 작업 둘이 바로 돈다
            w.runner.submit("다른 작업", lambda _p, _t: time.perf_counter() - t).finished.connect(seen.append)
        qtbot.waitUntil(lambda: len(seen) == 2, timeout=5_000)
        assert not shown
    finally:
        gate.set()
    qtbot.waitUntil(lambda: bool(shown), timeout=10_000)
    assert shown == [["마지막"]] and len(stopped) == 7


def test_t152_work_cancelled_while_waiting_never_starts(qtbot):
    r = workers.TaskRunner(max_threads=1)
    gate, ran, ended = threading.Event(), [], []
    first = r.submit("앞", lambda _p, _t: gate.wait(20))
    waiting = r.submit("뒤", lambda _p, _t: ran.append(1))
    for n in ("finished", "cancelled", "failed", "ended"):
        getattr(waiting, n).connect(lambda *_a, n=n: ended.append(n))
    qtbot.wait(50)
    waiting.cancel()
    gate.set()
    qtbot.waitUntil(lambda: r.active_count == 0, timeout=10_000)
    assert ran == [] and ended == ["cancelled", "ended"] and first.done


def test_t152_finished_work_lets_go_of_what_it_held(qtbot):
    """스레드 풀에 넘기는 도중에 끝난 작업은 지워지지 않고 남을 때가 있다 (빠른 작업 600개에 5~14개). 전에는 그 작업이 쥔
    소리까지 남아, 60분 곡의 메모리가 2.4GB 늘어난 채였다. 남더라도 소리는 놓는다."""
    class Sound:
        pass

    def stop(_p, _t, _sound):
        raise AnalysisCancelled

    for work, end in ((lambda _p, _t, _sound: 1, "finished"), (stop, "cancelled")):
        sound, ended = Sound(), []
        held = weakref.ref(sound)
        handle = workers.TaskHandle("일")
        getattr(handle, end).connect(lambda *_a, ended=ended: ended.append(1))
        left = workers._Runnable(lambda p, t, sound=sound, work=work: work(p, t, sound), handle)
        del sound
        assert held() is not None
        left.run()
        gc.collect()
        assert held() is None and left is not None
        qtbot.waitUntil(lambda ended=ended: ended == [1], timeout=2000)
