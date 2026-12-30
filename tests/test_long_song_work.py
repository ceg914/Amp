"""긴 곡에서 쌓이거나 멈추던 일 (v0.9.9, T151·T152). 60분 이어 쓰기 시험이 찾은 것이다."""

import dataclasses

import numpy as np
import pytest

from amp.audio.data import AudioData
from amp.audio.peaks import BASE_BUCKET, STEP, WaveformPeaks
from amp.compare import review as R
from amp.core.errors import AnalysisCancelled
from amp.core.model import AnalysisResult, Note, PitchCurve, Project, Score
from amp.core.tempo import TempoMap
from amp.engine import merge, notes
from amp.engine.context import CancelToken
from amp.engine.settings import AnalysisSettings


def sung(count: int, fr: float = 100.0) -> tuple[PitchCurve, np.ndarray]:
    """0.5초에 음 하나, 0.4초 소리와 0.1초 쉼."""
    t = np.arange(int(count * 0.5 * fr)) / fr
    midi = 55 + ((t // 0.5) * 5) % 14
    on = (t % 0.5) < 0.4
    return PitchCurve(0.0, fr, np.where(on, 440 * 2 ** ((midi - 69) / 12), np.nan), np.where(on, 0.95, 0.05)), np.where((t % 0.5) < 0.03, 1.0, 0.02)


def stop_after(k: int):
    token, left = CancelToken(), [k]

    def check():
        left[0] -= 1
        if left[0] == 0:
            token.cancel()
        token.raise_if_cancelled()
    return check, left


def test_t151_cancel_is_heard_while_finding_notes():
    """피치를 다 잰 뒤의 음표 찾기는 취소를 보지 않았다. 앞서 분석한 60분 곡을 다시 분석하다 취소하면 7~17초를 기다렸다."""
    curve, onset = sung(400)
    p, seen = AnalysisSettings().note_params(), []
    plain = notes.detect_notes(curve, onset, p)
    with_check = notes.detect_notes(curve, onset, p, lambda: seen.append(1))
    assert len(plain) == 400 and [dataclasses.replace(n, id="") for n in plain] == [dataclasses.replace(n, id="") for n in with_check]
    assert len(seen) > 3 * 400  # 음표마다 여러 번 본다
    for k in (1, 250, 700, len(seen)):
        check, left = stop_after(k)
        with pytest.raises(AnalysisCancelled):
            notes.detect_notes(curve, onset, p, check)
        assert left[0] == 0  # 취소한 뒤에 더 보지 않는다


def test_t151_cancel_is_heard_while_summing_up_the_waveform():
    n = STEP * BASE_BUCKET
    x = np.random.default_rng(3).normal(0, 0.3, 2 * n + 7).astype(np.float32)
    seen = []
    w = WaveformPeaks.build(x, 44100, lambda: seen.append(1))
    assert len(seen) == 1 + 3
    padded = np.concatenate([x, np.full(-len(x) % BASE_BUCKET, x[-1], np.float32)]).reshape(-1, BASE_BUCKET)
    np.testing.assert_array_equal(w.levels[0].mins, padded.min(axis=1))
    np.testing.assert_array_equal(w.levels[0].maxs, padded.max(axis=1))
    check, _left = stop_after(3)
    with pytest.raises(AnalysisCancelled):
        WaveformPeaks.build(x, 44100, check)


def test_t152_leak_check_reads_only_what_it_needs_and_can_stop():
    sr = 8000
    rng = np.random.default_rng(5)
    v, i = (AudioData((rng.normal(0, a, (sr * 30, 2))).astype(np.float32), sr) for a in (0.02, 0.2))
    ns = [Note(f"n{k}", k * 0.9, k * 0.9 + 0.8, 50 + k % 20) for k in range(30)]
    longest = []

    def part(audio):
        def read(s):
            longest.append(s.stop - s.start)
            return audio.mono(s)
        return read

    whole = R.separation_leak_rules(ns, v.mono(), i.mono(), sr)
    assert whole and R.separation_leak_rules(ns, part(v), part(i), sr) == whole  # 전체를 합친 사본으로 잰 것과 같다
    assert max(longest) == 4096
    check, _left = stop_after(5)
    with pytest.raises(AnalysisCancelled):
        R.separation_leak_rules(ns, v.mono, i.mono, sr, check)


@pytest.mark.parametrize("seed", range(8))
def test_t152_reanalysis_plan_is_the_same_when_only_nearby_notes_are_compared(seed):
    rng = np.random.default_rng(seed)

    def some(name, count):
        a = rng.uniform(0, 60, count)
        return tuple(Note(f"{name}{k}", round(float(x), 3), round(float(x + rng.choice([0.05, 0.3, 1.0, 9.0])), 3), int(rng.integers(50, 70))) for k, x in enumerate(a))

    result = AnalysisResult(60.0, TempoMap.constant(120.0, 0.0), some("new", 150), None)
    project = Project(analysis=dataclasses.replace(result, notes=()), score=Score(notes=some("mine", 24)))
    plan = merge.plan_reanalysis(project, result)
    mine = plan.kept
    want = [n.id for n in result.notes if any(merge._overlap(n, p) > merge.OVERLAP_LIMIT * n.duration for p in mine)]
    assert len(mine) == 24 and sorted(n.id for n in plan.dropped) == sorted(want) and len(plan.added) + len(want) == 150 and 0 < len(want) < 150
