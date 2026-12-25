"""T34의 이어짐: 다시 채보 A~E 평가와 실제 보컬 도구의 분리 채점 경로 (v0.7.5). 모델 대신 정답을 비튼 것을 넣어 도구 자체를 본다. 분리 성능을 말해 주지 않는다."""

import json

import numpy as np
import pytest
import soundfile as sf

from amp.devtools import harmony_real_eval as R
from amp.devtools import voice_sep_cases as CS
from amp.devtools import voice_sep_eval as SE
from tests.test_harmony_real_eval import errors, make

SR = CS.SR


def given(monkeypatch, bend=lambda s: s):
    """정답 파형을 bend로 비틀어 '분리 결과'로 돌려주는 가짜."""
    truth = {}

    def separate(y, sr):
        w = np.zeros((5, len(y)), np.float32)
        got = bend(np.array(truth["stems"], np.float32))
        w[: len(got)] = got[:, : len(y)]
        from amp.engine.harmony import analysis as HA

        r = SE.revoice(w[: len(got)], sr, [f"v{i}" for i in range(len(got))], len(y) / sr)
        return SE.Separated(w, HA.RegionResult("r", 0.0, len(y) / sr, 0, r.voices), [{"slot": i, "sounding": bool(np.abs(w[i]).max() > 1e-4)} for i in range(5)], [], 0.0)

    monkeypatch.setattr(SE, "separate", separate)
    return truth


@pytest.fixture(scope="module")
def duet():
    return CS.make("두 성부", "dev", 0)


def test_perfect_separation_equals_the_upper_bound(monkeypatch, duet):
    """분리가 정답과 같으면 D = E이고, 순서가 뒤집혀 나와도 같다."""
    given(monkeypatch, lambda s: s[::-1])["stems"] = duet.stems
    d, e = (SE.notes_of(SE.analyze(c, duet.y, SR, duet.stems), duet) for c in ("D", "E"))
    assert d == e and d["pair_swaps"] == 0 and d["count_ok"] == 1 and SE.METRICS[0][1](d) > 0.95
    s = SE.sounds_of(duet, SR)
    assert s["missed"] == s["extra"] == 0 and s["flagged"] == 2


def test_swap_missing_and_extra_voices_lower_the_scores(monkeypatch, duet):
    n = duet.stems.shape[1] // 2

    def swap(s):
        return np.stack([np.r_[s[0][:n], s[1][n:]], np.r_[s[1][:n], s[0][n:]]])

    t = given(monkeypatch, swap)
    t["stems"] = duet.stems
    e = SE.notes_of(SE.analyze("E", duet.y, SR, duet.stems), duet)
    d = SE.notes_of(SE.analyze("D", duet.y, SR), duet)
    assert d["pair_swaps"] == 1 and SE.METRICS[1][1](d) < SE.METRICS[1][1](e) - 0.2 and SE.METRICS[0][1](d) > 0.9  # 높이는 맞고 배정이 틀렸다
    t = given(monkeypatch, lambda s: s[:1])
    t["stems"] = duet.stems
    d = SE.notes_of(SE.analyze("D", duet.y, SR), duet)
    assert d["count_ok"] == 0 and d["voices_est"] == 1 and SE.METRICS[0][1](d) < 0.75


def test_columns_without_a_model_are_left_out_not_scored_as_zero(monkeypatch):
    for k in (SE.T_ENV, SE.H_ENV, SE.B_ENV):
        monkeypatch.delenv(k, raising=False)
    ok, skipped = SE.ready(list(SE.COLUMNS.values()))
    assert ok == ["harmonic_v2", "stem_revoice"] and set(skipped) == {"m0tet", "vespa_f0", "vespa_revoice"} and all(skipped.values())
    assert SE.main(["final"]) == 2  # 열이 빠진 채 한 번뿐인 자료를 쓰지 않는다
    row = SE.run_case("독창", "dev", 0, ["stem_revoice"])
    doc = {**SE.provenance("dev", ["stem_revoice"], "x"), "columns": ["stem_revoice"], "skipped": skipped, "cases": [row, row]}
    text = SE.report(json.loads(json.dumps(doc)))
    assert "vespa_f0: 미실행" in text and "sound" not in row and "분리한 파형" not in text


def test_verdict_names_loss_and_small_samples():
    assert SE.verdict("피치 F1", 0.01, 0.02, 20) == "나아짐" and SE.verdict("성부 쌍 뒤바뀜", 1, 3, 20) == "나빠짐" and "확인하지 못함" in SE.verdict("피치 F1", -0.01, 0.02, 20)
    assert SE.verdict("피치 F1", 0.1, 0.2, 20, loss=True) == "손실 확인" and "사례 4개" in SE.verdict("피치 F1", 0.1, 0.2, 4)


def test_real_vocal_tool_scores_separation_only_with_stems(tmp_path, monkeypatch, capsys):
    """등록 자료에서 정답 stem을 시간에 맞춰 읽고, stem이 없는 구간은 0점이 아니라 '채점하지 않음'으로 센다."""
    reg = {"version": 1, "songs": [make(tmp_path, "곡01"), make(tmp_path, "곡02", original="녹음02")]}
    for v in reg["songs"][1]["excerpts"][0]["voices"]:
        v.pop("stem")
    p = tmp_path / "songs.json"
    p.write_text(json.dumps(reg, ensure_ascii=False), encoding="utf-8")
    c = R.case_of(reg["songs"][0], reg["songs"][0]["excerpts"][0], tmp_path)
    assert len(c.info["stems"]) == 2 and all(len(s) == len(c.y) for s in c.info["stems"])
    given(monkeypatch)["stems"] = c.info["stems"]
    monkeypatch.setattr(SE, "ready", lambda cols: ([c for c in cols if c != "m0tet"], {"m0tet": "폴더 없음"}))
    out = tmp_path / "결과.json"
    assert R.main(["run", str(p), "--separation", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert "m0tet: 폴더 없음" in text and "stem이 모자라 채점하지 않은 구간 1개" in text and "stem이 없는 구간이 1개" in text and "곡이 하나라 내지 않음" in text
    assert len(doc["separation"]) == 1 and doc["separation_without_stems"] == 1 and doc["separation"][0]["missed"] == 0 and {r["column"] for r in doc["cases"]} == {"harmonic_v2", "vespa_f0", "vespa_revoice"}
    assert R.main(["run", str(p), "--separation", "--known-count"]) == 1 and "성부 수를 받지 않습니다" in capsys.readouterr().out
    assert str(tmp_path) not in out.read_text(encoding="utf-8") and str(tmp_path) not in text


def test_offset_and_rate_are_applied_to_the_reference(tmp_path):
    """offset이 있는 stem과 샘플레이트가 다른 stem도 mix의 시간축에 놓는다."""
    t = np.arange(SR * 3) / SR
    y = (0.3 * np.sin(2 * np.pi * 220 * t) * (t > 1)).astype(np.float32)
    sf.write(tmp_path / "a.wav", y[SR // 2:], SR, subtype="FLOAT")
    got = R.aligned({"stem": "a.wav", "offset": 0.5}, tmp_path, SR, 0.25, 2.75)
    assert np.allclose(got, np.where(np.arange(len(got)) < SR // 4, 0, y[SR // 4:SR // 4 + len(got)]), atol=1e-6)
    sf.write(tmp_path / "b.wav", 0.3 * np.sin(2 * np.pi * 220 * np.arange(48000 * 3) / 48000), 48000, subtype="FLOAT")
    b = R.aligned({"stem": "b.wav"}, tmp_path, SR, 1.0, 2.0)
    assert len(b) == SR and np.abs(b - 0.3 * np.sin(2 * np.pi * 220 * (1 + np.arange(SR) / SR)))[100:-100].max() < 2e-3


def test_check_warns_about_a_few_samples_of_shift(tmp_path):
    s = make(tmp_path)
    reg = {"version": 1, "songs": [s]}
    assert not errors(reg, tmp_path) and not any("샘플 " in x["text"] for x in R.check(reg, tmp_path))
    p = tmp_path / "곡01" / "위.wav"
    y, sr = sf.read(p, dtype="float32")
    sf.write(p, np.r_[np.zeros(30, np.float32), y][: len(y)], sr)
    assert not errors(reg, tmp_path) and any("30샘플 늦어" in x["text"] for x in R.check(reg, tmp_path))
