"""v0.7.4.5 인수 시험 T20·T21: 옥타브 후처리가 진짜 옥타브 화음을 지우지 않는가, A~F가 서로 섞이지 않는가."""

import os

import numpy as np
import pytest

from amp.devtools import harmony_combine as X
from amp.devtools import harmony_track_eval as TE
from amp.devtools.synth import SR, sung
from amp.engine.dsp.pitch import to_pitch_sr
from amp.engine.harmony import analysis as HA
from amp.engine.harmony import backends as BK
from amp.engine.harmony import m0tet as M
from tests.test_harmony_m0tet import output, settings

REAL = os.environ.get("SONATLAS_M0TET_DIR", "")
real = pytest.mark.skipif(not REAL, reason="SONATLAS_M0TET_DIR에 M0TET 폴더를 지정하면 실제 가중치로 돌린다")


def track(mel, dur, cents=0.0, hz=5.5, phase=0.0):
    t = np.arange(int(dur * 100) + 1) / 100
    f = np.full(len(t), np.nan)
    for s, e, p in mel:
        f[(t >= s) & (t < e)] = 440 * 2 ** ((p - 69) / 12)
    return f * 2 ** (cents * np.sin(2 * np.pi * hz * t + phase) / 1200)


def test_real_octave_chord_is_kept_and_a_shadow_of_the_lower_voice_is_removed():
    low, high = [(0.2, 3.8, 57)], [(0.2, 3.8, 69)]
    y = to_pitch_sr(sung(low, 4.0, vibrato_cents=30, vibrato_hz=5.0) + sung(high, 4.0, vibrato_cents=25, vibrato_hz=6.1), SR)
    F = np.array([track(high, 4.0, 25, 6.1), track(low, 4.0, 30, 5.0)])
    assert X.phantom_octaves(F, y) == []  # 두 사람이 한 옥타브로 부른다: 1,200센트라는 이유로 지우지 않는다

    solo = to_pitch_sr(sung(low, 4.0, vibrato_cents=30, vibrato_hz=5.0), SR)
    up = track([(0.2, 1.5, 65)], 4.0)  # 위 성부는 F4를 부르다가 1.5초부터 아래 성부의 2배음에 붙는다
    up[150:380] = 2 * F[1][150:380]
    got = X.phantom_octaves(np.array([up, F[1]]), solo)
    assert len(got) == 1 and got[0]["voice"] == 0 and got[0]["under"] == 1 and abs(got[0]["start"] - 150) <= 2 and abs(got[0]["end"] - 380) <= 3
    third = np.array([track([(0.2, 3.8, 61)], 4.0), F[1]])
    assert X.phantom_octaves(third, solo) == []  # 옥타브가 아닌 화음은 보지도 않는다


def fake_c():
    """두 성부가 2초에서 엇갈리고, 위 성부가 3초부터 아래 성부의 두 배에 붙는 가짜 출력."""
    w = M.window(5 * SR, SR, 0.0, 5.0)
    r = M.to_result(output(w, [[(0.2, 2.0, 330.0), (2.0, 3.0, 392.0), (3.0, 4.8, 440.0)], [(0.2, 2.0, 294.0), (2.0, 4.8, 220.0)]]), w, settings())
    assert len(r.voices) == 2
    return r


def frozen(r):
    return [(v.voice_id, v.f0_hz.tobytes(), v.confidence.tobytes(), v.notes) for v in r.voices], {k: a.tobytes() for k, a in r.raw.items()}, r.items, r.result_id


def test_steps_never_touch_the_original_result_and_can_be_repeated():
    r = fake_c()
    was = frozen(r)
    y = to_pitch_sr(sung([(0.2, 4.8, 57)], 5.0), SR)
    assert X.apply(r, "m0tet", y) is r
    for col in ("m0tet+octave", "m0tet+paths", "m0tet+paths+octave"):
        a, b = X.apply(r, col, y), X.apply(r, col, y)
        assert frozen(r) == was and a.result_id != r.result_id
        assert [v.f0_hz.tobytes() for v in a.voices] == [v.f0_hz.tobytes() for v in b.voices]
        assert {k: v.tobytes() for k, v in a.raw.items()} == was[1] and "combine" not in r.meta
        for v, w in zip(a.voices, r.voices, strict=True):  # 유성 확률은 규칙 점수와 섞이지 않는다: 남은 값은 모두 원본에 있던 값이다
            assert v.voice_id == w.voice_id and set(v.confidence[np.isfinite(v.f0_hz)].tolist()) <= {x for q in r.voices for x in q.confidence.tolist()}


def test_every_column_records_where_it_came_from():
    seen = {}
    for k, c in X.COLUMNS.items():
        o = X.origin(c)
        assert o["column"] == k and o["source"] == c.split("+")[0] and o["steps"] == c.split("+")[1:]
        assert ("weights" in o) == ("octave" in o or k in "CDEF") and ("octave" in o) == (k in "DF") and ("paths" in o) == (k in "EF")
        seen[k] = repr(sorted(o.items(), key=str))
    assert len(set(seen.values())) == 6
    assert X.apply(fake_c(), "m0tet+octave", to_pitch_sr(sung([(0.2, 4.8, 57)], 5.0), SR)).meta["combine"]["octave"] == X.SETTINGS
    with pytest.raises(ValueError):
        X.origin("m0tet+timbre")


def test_the_app_does_not_offer_the_experiments():
    assert set(BK.BACKENDS) == {"harmonic_v1", "harmonic_v2", "harmonic_v3", "m0tet"} and HA.HarmonySettings().backend == "harmonic_v2"


def test_a_and_b_work_without_m0tet(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.delenv("SONATLAS_M0TET_DIR", raising=False)
    from amp.devtools import m0tet_local as ML

    ML.network.cache_clear()
    X._KEPT.clear()
    y = sung([(0.2, 1.8, 72)], 2.0) + sung([(0.2, 1.8, 64)], 2.0)
    for c in "AB":
        r = X.analyze(c, y, SR)
        assert len(r.voices) == 2 and r.meta.get("combine") is None
    for c in "CDEF":
        with pytest.raises(M.ModelError) as e:
            X.analyze(c, y, SR)
        assert e.value.code == "m0tet_missing"


def test_comparison_uses_paired_cases_and_counts():
    row = {"tp": 80, "fp": 10, "fn": 10, "off_tp": 5, "n_est": 10, "n_ref": 10, "acc_n": 8, "acc_d": 10, "truth": 3, "switches": 4, "oct_fp": 20, "oct_est": 100, "oct_miss": 0, "oct_ref": 0, "win_n": 5, "win_d": 10}
    rows = [{"case": n, "column": "m0tet", **row} for n in "ab"] + [{"case": n, "column": "m0tet+octave", **row, "oct_fp": 10} for n in "ab"]
    text = X.compare(rows, rounds=50)
    assert "| C | m0tet | 2 |" in text and "| D−C |" in text and "-0.100 (-0.100 ~ -0.100)" in text and "산출 불가" in text and "B−A" not in text
    assert "- D−C: 옥타브 오탐 감소, 정답 옥타브 희생 없음, 피치 F1 유지, 음표 시작·끝 F1 유지, **채택 가능**" in text
    lost = X.compare([{**r, "oct_miss": 1} if "octave" in r["column"] else r for r in rows], rounds=50)
    assert "프레임을 더 놓침" in lost and "**채택하지 않음**" in lost  # 정답 옥타브를 하나라도 더 놓치면 채택하지 않는다


def test_result_file_says_which_code_and_settings_made_it():
    pytest.importorskip("torch")
    p = X.provenance(["harmonic_v2", "m0tet+paths+octave"])
    assert len(p["commit"].split()[0]) == 40 and p["columns"][1]["octave"] == X.SETTINGS and p["versions"]["m0tet+paths+octave"]["weights"] == M.WEIGHTS_SHA256[:16] and p["links"]


@real
def test_columns_share_one_inference_and_keep_the_raw_output(monkeypatch):
    c = TE.cases("dev", ["조용한 옥타브"])[0]
    X._KEPT.clear()
    got = {k: X.analyze(k, c.y, TE.SR, c.max_voices) for k in "CDEF"}
    raw = {k: {n: a.tobytes() for n, a in r.raw.items()} for k, r in got.items()}
    assert raw["C"] == raw["D"] == raw["E"] == raw["F"] and len({r.result_id for r in got.values()}) == 4
    assert [v.f0_hz.tobytes() for v in got["C"].voices] == [v.f0_hz.tobytes() for v in X.analyze("m0tet", c.y, TE.SR, c.max_voices).voices]
    a, b = (TE.octave_and_pitch(got[k], c) for k in "CD")
    assert b["oct_miss"] <= a["oct_miss"]  # 진짜 옥타브를 더 놓치지 않는다
