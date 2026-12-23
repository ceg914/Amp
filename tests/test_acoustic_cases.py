"""v0.7.2 평가 자료 생성기: 개발용과 최종 평가용이 겹치지 않고, 정답이 소리와 맞는지. (정확도 평가는 여기서 하지 않는다)"""

from __future__ import annotations

import itertools

import numpy as np

from amp.devtools import acoustic_cases as C


def test_dev_and_final_sets_do_not_share_parameters():
    dev, fin = C._vib_specs("dev"), C._vib_specs("final")
    pair = lambda s: (s["rate"], s["ext"])  # noqa: E731
    vib = lambda xs: {pair(s) for s in xs if s["kind"] in ("vibrato", "irregular", "drift")}  # noqa: E731
    assert not vib(dev) & vib(fin)
    assert not {s["base"] for s in dev if s["kind"] == "vibrato"} & {s["base"] for s in fin if s["kind"] == "vibrato"}
    assert {s["voice"] for s in dev} & {s["voice"] for s in fin} <= {"formant"}
    kinds = {s["kind"] for s in fin}
    assert {"vibrato", "irregular", "drift", "flat", "portamento", "trill"} <= kinds  # 명세 5.4 조건
    b = C._breath_specs("final")
    assert {-40, -30, -20} <= {s["level"] for s in b if s["level"] is not None} and any(s["residual"] == "none" for s in b)
    assert any(s["no_breath"] for s in b) and any(s["reverb"] for s in b) and any(s["vary"] for s in b)
    assert {"shaker", "riser", "organ"} <= {s["residual"] for s in b}  # 개발 때 보지 않은 잡음


def test_residual_level_matches_v07_definition():
    ref = C.rms(C.backing(4.0))
    for k in ("backing", "hats", "drums", "pad", "guitar", "hiss", "crash"):
        assert abs(20 * np.log10(C.rms(C.residual(k, 6.0, 1, 120.0)) / ref)) < (1.5 if k == "backing" else 0.01)


def test_cases_have_finite_audio_and_consistent_truth():
    for c in itertools.islice(C.vibrato_cases("dev"), 2):
        assert np.isfinite(c.y).all() and abs(len(c.truth["f0"]) - len(c.y) / C.SR * 100) < 2
        v = np.isfinite(c.truth["f0"])
        assert abs(np.flatnonzero(v)[0] / 100 - c.truth["start"]) < 0.02
    c = next(iter(C.breath_cases("dev")))
    assert np.isfinite(c.y).all() and c.truth["breaths"]
    for a, b in c.truth["breaths"]:
        assert 0.1 < b - a < 1.0 and not any(a < e and b > s for s, e in c.truth["phrases"])  # 숨은 쉼 안에만
