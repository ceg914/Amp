"""이음 방식 비교 도구의 자체 시험 (v0.7.5.1: T41, T47). 일부러 망가뜨린 결과를 넣어 나쁜 값이 나오는지 본다. 모델은 돌리지 않는다."""

import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from amp.devtools import harmony_real_eval as R
from amp.devtools import voice_join_cases as JC
from amp.devtools import voice_join_eval as JE
from amp.devtools import voice_sep_eval as SE
from amp.engine.harmony import joins as J
from tests.test_harmony_real_eval import make
from tests.test_voice_sep_eval import given

SR, SPAN = JE.SR, J.SPAN
N = SPAN + 4 * SR
AT = SPAN - 12_000


def voices():
    t = np.arange(N) / SR
    return np.array([a * sum(np.sin(2 * np.pi * h * f * t) / h for h in range(1, 6)) for f, a in ((220, 0.1), (330, 0.08))])


def result(w):
    y = np.zeros((5, N), np.float32)
    y[: len(w)] = w
    return SE.Separated(y, NS(frames=1), [{"slot": i, "sounding": bool(y[i].any())} for i in range(5)], [], 0.0)


def seam(w, before=None, after=None):
    lo, hi = SPAN - 22_016, SPAN
    pad = lambda x: np.vstack([x, np.zeros((5 - len(x), N))])  # noqa: E731
    b, a = pad(w if before is None else before), pad(w if after is None else after)
    j = {"sample": AT, "from": AT - 512, "to": AT + 512, "overlap": [lo, hi], "perm": [0, 1, 2, 3, 4], "by": ["timbre"] * 5, "unsure": []}
    return [j], [{"start": lo, "end": hi, "before": b[:, lo:hi], "after": a[:, lo:hi]}]


def row(w, stems, joins, raw, official=None):
    m = JE.measure(result(w), joins, raw, stems, stems.sum(0), ["교차"])
    s0 = JE.measure(result(stems if official is None else official), [{"sample": SPAN, "perm": [0, 1, 2, 3, 4]}], [], stems, stems.sum(0), ["교차"])
    return {"name": "시험", "voices": len(stems), "events": ["교차"], "dur": N / SR, "methods": {"S0": s0, "S1": m, "S2": m, "S3": m}, "notes": {}, "stem_scan": 0, "s1_is_s2": True}


def values(r):
    return {n: ok for n, _v, ok in JE.judge([r])}


def test_a_clean_join_passes_and_too_few_boundaries_never_do():
    s = voices()
    jump = s.copy()
    jump[0, SPAN:] += 0.15
    r = row(s, s, *seam(s), official=jump)
    got = values(r)
    assert r["methods"]["S0"]["bounds"][0]["clicked"] == [0] and not r["methods"]["S3"]["bounds"][0]["clicked"]
    assert got.pop("경계 수 40곳 이상") is False and all(got.values())
    assert JE.summary([r] * 40, "S3")["bounds"] == 40 and all(ok for _n, _v, ok in JE.judge([r] * 40))
    text = JE.method_table([r]) + JE.event_table([r]) + JE.song_table([r]) + JE.bound_table([r])
    assert "nan |" not in JE.method_table([r]) and "교차" in text


@pytest.mark.parametrize("where", [AT - 512, AT, AT + 512, SPAN])
def test_a_jump_is_found_at_the_new_place_and_at_the_old_one(where):
    """경계를 옮겼다고 예전 30초 자리를 빼지 않고, 새로 섞은 자리의 시작·가운데·끝도 본다."""
    s = voices()
    w = s.copy()
    w[1, where:] += 0.15
    r = row(w, s, *seam(w))
    b = r["methods"]["S3"]["bounds"][0]
    assert b["clicked"] == [1] and b["ratio"] > 3 and values(r)["클릭 경계 10% 이하"] is False


def test_a_jump_away_from_the_joins_is_in_the_whole_file_scan_only():
    s = voices()
    w = s.copy()
    w[0, 10 * SR + 77:] += 0.15
    m = row(w, s, *seam(w))["methods"]["S3"]
    assert m["scan"] == 1 and m["scan_near"] == 0 and m["clicks"] == 0


def test_cancelling_pieces_and_slipped_time_fail():
    s = voices()
    w = s.copy()
    w[0, AT - 512: AT + 512] *= 0.05  # 두 조각은 소리가 나는데 섞은 자리만 비었다
    got = values(row(w, s, *seam(s)))
    assert got["새 무음·상쇄 0"] is False
    w = s.copy()
    w[:, AT:] = s[:, AT - 3: N - 3]  # 경계 뒤가 3표본 늦다
    r = row(w, s, *seam(w))
    assert r["methods"]["S3"]["shift"] == 3 and values(r)["시간축 오차 0, 길이 같음"] is False


def test_swapped_and_lost_voices_fail():
    s = voices()
    w = np.stack([np.r_[s[0][:AT], s[1][AT:]], np.r_[s[1][:AT], s[0][AT:]]])
    r = row(w, s, *seam(w))
    m, got = r["methods"]["S3"], values(r)
    assert m["wrong"] == m["wrong_n"] == 2 and got["뒤바뀜 시간이 늘지 않음"] is False and got["SI-SDR 하락 0.2dB 이내"] is False
    w = s.copy()
    w[1] = 0
    assert values(row(w, s, *seam(w)))["누락 성부가 늘지 않음"] is False


def test_final_runs_once_and_whole(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(JC, "digest", lambda what, run=map: "다른 값")
    monkeypatch.setattr(JE, "run_song", lambda *_a: pytest.fail("시작하면 안 된다"))
    out = tmp_path / "final.json"
    out.write_text("{}", encoding="utf-8")
    assert JE.main(["final"]) == 2 and "--out" in capsys.readouterr().out
    assert JE.main(["final", "--out", str(out)]) == 2 and out.read_text(encoding="utf-8") == "{}"
    text = capsys.readouterr().out
    assert "이미 있습니다" in text and "다른 값" in text
    assert JE.main(["final", "--out", str(tmp_path / "x.json"), "--song", "1"]) == 2 and "모든 곡" in capsys.readouterr().out


def test_splits_do_not_share_seeds_and_every_event_is_covered():
    from amp.devtools import voice_sep_cases as CS

    assert not {*JC.SEED.values()} & {*CS.SEED.values()} and JC.SEED["dev"] != JC.SEED["final"]
    for split, per in (("dev", 3), ("final", 6)):
        got = [e for i in JC.names(split) for e in JC.events(split, i)]
        assert len(got) == 3 * JC.SONGS[split] and {got.count(e) for e in JC.EVENTS} == {per}
    assert 3 * JC.SONGS["final"] >= 40


def test_real_vocal_tool_adds_the_new_column_and_says_when_nothing_is_long_enough(tmp_path, monkeypatch, capsys):
    reg = {"version": 1, "songs": [make(tmp_path, "곡01")]}
    p, out = tmp_path / "songs.json", tmp_path / "결과.json"
    p.write_text(json.dumps(reg, ensure_ascii=False), encoding="utf-8")
    given(monkeypatch)["stems"] = R.case_of(reg["songs"][0], reg["songs"][0]["excerpts"][0], tmp_path).info["stems"]
    monkeypatch.setattr(SE, "network", lambda: None)
    monkeypatch.setattr(SE, "ready", lambda cols: ([c for c in cols if c != "m0tet"], {}))
    monkeypatch.setattr(JE, "separate", lambda net, y, sr, st: (SE.separate(y, sr), [], []))
    assert R.main(["run", str(p), "--separation", "--joins", "--out", str(out)]) == 0
    text, doc = capsys.readouterr().out, json.loads(out.read_text(encoding="utf-8"))
    rows = {r["column"]: r for r in doc["cases"]}
    same = lambda c: {k: v for k, v in rows[c].items() if k != "column"}  # noqa: E731
    assert same(R.JOINED) == same("vespa_revoice") and doc["joins"] == [] and "30초를 넘" not in text and "미실행: 30초가 넘고" in text
    assert "시간 가중 평균" in text and "30초 이하" in text


def test_real_vocal_tool_measures_the_joins_of_a_long_excerpt(monkeypatch):
    s = voices()
    joins, raw = seam(s)
    monkeypatch.setattr(SE, "network", lambda: NS(window=None))
    monkeypatch.setattr(JE, "separate", lambda net, y, sr, st: (result(s), joins if st else [{"sample": SPAN, "perm": [0, 1, 2, 3, 4]}], raw if st else []))
    c = NS(name="곡01 · 1", y=s.sum(0).astype(np.float32), info={"sr": SR, "stems": list(s)})
    r = R.join_case({"song": "곡01"}, c)
    assert r["methods"]["S3"]["bounds"][0]["at"] == AT and set(r["methods"]) == {"S0", "S1", "S2", "S3"}
    text = R.join_report([r])
    assert "경계 1곳" in text and "잠정 결과" in text and "| 경계 수 40곳 이상 | 1 | 미달 |" in text
    assert R.join_case({"song": "곡01"}, NS(name="", y=c.y[: 20 * SR], info={"sr": SR, "stems": list(s)})) is None
    assert R.join_case({"song": "곡01"}, NS(name="", y=c.y, info={"sr": SR, "stems": None})) is None
