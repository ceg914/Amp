"""T03·T04: 내장 분석기에서 30초·60초 앞뒤 길이와 문맥, 무음·독창·정한 성부 수와 다른 경우 (v0.7.4.3).

M0TET의 30초 단위 경계는 tests/test_harmony_m0tet.py에서 손으로 만든 배열로만 확인한다."""

import numpy as np
import pytest

from amp.devtools.synth import SR, sung
from amp.engine.harmony import analysis as HA
from amp.engine.harmony import cautions as CA

UP = [72, 74, 76, 74, 71]
LOW = [64, 65, 60, 66, 55]  # 위와 한 옥타브 차이가 나지 않게 (옥타브는 알려진 한계)


@pytest.fixture(scope="module")
def long():
    """65.5초. 1초마다 두 성부가 함께 움직인다. 30초와 60초를 걸치는 음이 있다 (5초 무늬를 이어 붙이고 0.5초 민다)."""
    one = [(k + 0.05, k + 0.95) for k in range(5)]
    y = sung([(s, e, UP[k]) for k, (s, e) in enumerate(one)], 5.0, vibrato_cents=10) + sung([(s, e, LOW[k]) for k, (s, e) in enumerate(one)], 5.0, vibrato_cents=10)
    y = np.concatenate([np.zeros(SR // 2), np.tile(y / np.abs(y).max() * 0.5, 13)])
    seg = [(k + 0.55, k + 1.45) for k in range(65)]
    return y.astype(np.float32), seg


@pytest.mark.parametrize("backend", ["harmonic_v2", "harmonic_v3"])
@pytest.mark.parametrize("start,end", [(0.0, 29.9), (0.0, 30.0), (0.0, 30.1), (25.0, 35.0), (0.0, 60.0), (55.0, 65.5)])
def test_t03_nothing_happens_at_30_or_60_seconds(long, backend, start, end):
    y, seg = long
    r = HA.analyze_array(y, SR, HA.HarmonySettings(backend=backend, expected_voices=2), start, end)
    assert (r.start, r.end) == (start, end) and len(r.voices) == 2 and r.start_frame == round(start * 100)
    want = [(max(s, start), min(e, end), k) for k, (s, e) in enumerate(seg) if min(e, end) - max(s, start) > 0.3]
    for v, pitches in zip(sorted(r.voices, key=lambda v: -np.nanmedian(v.f0_hz)), (UP, LOW), strict=True):
        assert [n.pitch for n in v.notes if n.end - n.start > 0.3] == [pitches[k % 5] for *_t, k in want]
        for n, (s, e, _k) in zip([n for n in v.notes if n.end - n.start > 0.3], want, strict=True):
            assert abs(n.start - s) < 0.06 and abs(n.end - e) < 0.08, (n, s, e)


def test_t03_context_makes_the_same_result_wherever_the_region_starts(long):
    y, _seg = long
    s = HA.HarmonySettings(expected_voices=2)
    a, b = HA.analyze_array(y, SR, s, 25.0, 40.0), HA.analyze_array(y, SR, s, 28.0, 33.0)
    A, B = (np.sort([v.f0_hz for v in r.voices], axis=0) for r in (a, b))
    A = A[:, 300:801]
    ok = np.isfinite(A) & np.isfinite(B)
    assert (np.isfinite(A) == np.isfinite(B)).mean() > 0.98 and np.abs(1200 * np.log2(A[ok] / B[ok])).max() < 30


@pytest.mark.parametrize("backend", ["harmonic_v2", "harmonic_v3"])
def test_t04_silence_solo_and_wrong_count(backend):
    st = lambda n=None: HA.HarmonySettings(backend=backend, expected_voices=n)  # noqa: E731
    assert HA.analyze_array(np.zeros(4 * SR, np.float32), SR, st(3)).voices == ()
    solo = sung([(0.5, 1.5, 67), (1.7, 3.2, 69)], 4.0, vibrato_cents=15) * 0.5
    one = HA.analyze_array(solo, SR, st())
    assert len(one.voices) == 1
    asked = HA.analyze_array(solo, SR, st(3))  # 셋이라고 정해도 없는 성부를 만들지 않고 모자란다고 알린다
    assert len(asked.voices) < 3 and CA.shortfall(asked) == (3, len(asked.voices))
