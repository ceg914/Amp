"""v0.8.8 한국어 정렬 (T137~T140). 후보의 비교, 정답 겹침 검사, 언어별 회귀, 실험 선택지의 격리."""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from amp.engine import worker
from amp.lyrics import ctc, mms
from amp.lyrics import engine as LE

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "docs" / "eval_v100"
sys.path.insert(0, str(EVAL))
import ko_align as K  # noqa: E402
import ko_errors as KE  # noqa: E402

RES = json.loads((EVAL / "results" / "ko_align.json").read_text(encoding="utf-8"))
ERR = json.loads((EVAL / "results" / "ko_errors.json").read_text(encoding="utf-8"))


def t(n=100, in100=50, over1s=20, end100=50, missing=0):
    return {"n": n, "in100": in100, "over1s": over1s, "end100": end100, "missing": missing}


def test_t137_large_errors_keep_every_syllable_and_name_their_evidence():
    assert ERR["over1s"] == sum(r["count"] for r in ERR["rows"]) == ERR["score_original"]["over1s"] == 183
    assert ERR["ranges"] == len(ERR["rows"]) and ERR["songs"] == len({r["song"] for r in ERR["rows"]}) and ERR["score_original"]["n"] == 638
    assert all(r["why"] for r in ERR["rows"]) and ERR["heard_by_a_person"] == 0
    assert ERR["score_reviewed"] is None and ERR["score_reviewed_why"]  # 들어 본 사람이 없으면 검토 점수를 만들지 않는다
    assert not re.search(r"[가-힣]{2,}\s[가-힣]", json.dumps([{k: v for k, v in r.items() if k not in ("why", "ear", "back_within_1s")} for r in ERR["rows"]], ensure_ascii=False))  # 가사가 없다


def test_t137_a_candidate_must_pass_every_line_of_the_rule():
    base = {"ko": t(), "en": t(over1s=0)}
    good = {"ko": t(in100=56, over1s=14), "en": t(in100=49, over1s=0)}
    assert K.verdict(base, good, True) == []
    assert K.verdict(base, good, False) == ["독립 자료가 아님"]
    assert any("25%" in x for x in K.verdict(base, {**good, "ko": t(in100=56, over1s=16)}, True))
    assert any("5%p" in x for x in K.verdict(base, {**good, "ko": t(in100=54, over1s=10)}, True))
    assert any(x.startswith("en ±100ms") for x in K.verdict(base, {**good, "en": t(in100=47, over1s=0)}, True))
    assert any(x.startswith("ko 끝") for x in K.verdict(base, {**good, "ko": t(in100=56, over1s=14, end100=47)}, True))
    assert any("25%" in x for x in K.verdict(base, {**good, "ko": t(in100=56, over1s=5, missing=15)}, True))  # 못 찾은 것으로 바꿔 줄인 것
    assert "분모가 다름" in K.verdict(base, {**good, "ko": t(n=80, in100=56, over1s=5)}, True)


def test_t137_no_candidate_became_the_default():
    for split, ways in RES.items():
        for name, x in ways.items():
            assert name in ("앱이 낸 값", "지금") or "독립 자료가 아님" in x["기본값이 될 수 없는 까닭"], (split, name)
            assert {k: v["n"] for k, v in x.items() if isinstance(v, dict)} == {k: v["n"] for k, v in ways["앱이 낸 값"].items()}  # 분모가 같다


def test_t138_the_same_truth_is_not_counted_twice():
    v = lambda song, text, wave, *s: {"song": song, "text": text, "wave": wave, "starts": list(s)}  # noqa: E731
    clean = [v("a", "1", "w1", (0, 1), (1, 2)), v("a", "2", "w2", (0, 1)), v("b", "1", "w3", (0, 1))]
    assert KE.twice(clean) == {"voices": 3, "같은 소리를 두 번 씀": 0, "같은 곡의 같은 가사": 0, "시작이 같은 이웃 음절": 0, "순서가 뒤집힌 이웃 음절": 0}
    bad = KE.twice([*clean, v("a", "1", "w1", (1, 2), (1, 3), (0.5, 0.7))])
    assert (bad["같은 소리를 두 번 씀"], bad["같은 곡의 같은 가사"], bad["시작이 같은 이웃 음절"], bad["순서가 뒤집힌 이웃 음절"]) == (1, 1, 1, 1)
    assert KE.across(clean, [v("b", "9", "w1")]) == {"같은 소리": 1, "같은 곡": 1}
    assert KE.across([v("", "1", "w1")], clean)["같은 곡"] is None  # 곡의 기록이 없으면 0이라고 하지 않는다
    assert all(ERR["truth_twice"][k] == 0 for k in ERR["truth_twice"] if k != "voices") and all(x["같은 소리"] == 0 for x in ERR["shared_with_tuning"].values())


# v0.8.5가 낸 값 (docs/eval_v085). 자료 → 언어 → (음절, ±100ms, 1초 초과)
V085 = {"vnseal": {"ko": (638, 291, 183), "ja": (228, 144, 36), "en": (250, 215, 2)}, "vfinal": {"ko": (436, 266, 70), "ja": (274, 191, 26), "en": (208, 188, 3)}}


@pytest.mark.parametrize("split", V085)
def test_t139_every_language_keeps_the_v085_value(split):
    got = RES[split]["앱이 낸 값"]
    assert {k: (x["n"], x["in100"], x["over1s"]) for k, x in got.items()} == V085[split]


def spoken(path, words, dt=0.02, gap=6, wrong=""):
    """로마자마다 두 프레임씩 또렷한 글자 확률. wrong의 글자는 닮은 소리로 바꿔 넣는다."""
    seq = "".join(words)
    T = 20 + len(seq) * gap
    p = np.full((T, len(mms.LABELS)), 1e-4)
    p[:, mms.BLANK] = 1.0
    turn = dict(zip("gdb", "ktp"))
    for i, c in enumerate(seq):
        f = 10 + i * gap
        p[f:f + 2, mms.BLANK] = 0.05
        p[f:f + 2, mms.LABEL_INDEX[turn[c] if c in wrong else c]] = 1.0
    logp = np.log(p / p.sum(1, keepdims=True)).astype(np.float32)
    logp[:, mms.STAR] = 0.0
    np.savez(path, logp=logp, rms_db=np.zeros(T), frame_s=dt)
    return str(path)


def test_t139_default_alignment_ignores_the_new_code(tmp_path, monkeypatch):
    em = spoken(tmp_path / "e.npz", ["ga", "na", "da"])
    args = {"emissions": em, "units": [{"id": x, "reading": x, "line": 0} for x in ("ga", "na", "da")], "check": True}
    monkeypatch.setattr(worker, "_progress", lambda *_a: None)
    monkeypatch.setattr(ctc, "alike", lambda *_a: pytest.fail("끈 실험 코드가 불렸다"))
    out = worker.cmd_ctc_align(args)
    assert [r["start"] for r in out["results"]] == pytest.approx([0.2, 0.44, 0.68], abs=0.021)


def test_t140_the_experiment_is_off_until_the_user_turns_it_on(tmp_path, monkeypatch):
    from amp.engine.harmony import voice_lyrics as VLY

    assert LE.LyricsRequest("v", "i", None, "w", "m").alike is False and VLY.Options("w", "m").alike is False
    monkeypatch.setattr(worker, "_progress", lambda *_a: None)
    sent = []

    class Eng(LE.LyricsEngine):
        def emissions(self, req, progress, token, clips=None):
            return tmp_path / "e.npz", {}, True

    def run(cmd, args, *_a, **_k):
        sent.append(args)
        return worker.cmd_ctc_align(args)

    spoken(tmp_path / "e.npz", ["ga", "na", "da"], wrong="gd")
    from amp.lyrics import guard as GD
    from amp.lyrics.model import LyricsState

    st = GD.set_text(LyricsState(), "가나다")
    req = LE.LyricsRequest("v", "i", None, "w", "m")
    from dataclasses import replace

    off, on = (Eng(run).align(replace(req, alike=x), st, mode="all") for x in (False, True))
    assert "alike" not in sent[0] and sent[1]["alike"] is True
    assert "alike" not in off.settings and on.settings["alike"] is True  # 무엇으로 맞췄는지 결과에 남는다
    assert on.state.text == off.state.text == st.text  # 글자는 바꾸지 않는다
    first = [[x.state.alignment.timing(s.id).start for s in st.text.syllables][::2] for x in (off, on)]
    assert first[1] == pytest.approx([0.2, 0.68], abs=0.021) and first[0][0] > first[1][0] + 0.05  # 뭉개진 자음에서 달라진다


def test_t140_evaluation_code_is_not_part_of_the_app():
    src = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "amp").rglob("*.py"))
    assert not re.search(r"\b(ko_align|ko_errors|by_phrase|by_length)\b", src)


def test_t140_leak_report_separates_given_lyrics_from_real_harmony():
    from types import SimpleNamespace as NS

    from amp.engine.harmony import lyric_leak as LL

    full, empty = NS(text=NS(syllables=("x",))), NS(text=NS(syllables=()))
    both, one = LL.basis([LL.Track(None, "a", "가", work=full), LL.Track(None, "b", "나", work=full)]), LL.basis([LL.Track(None, "a", "가", work=full), LL.Track(None, "b", "나", work=empty)])
    assert "모든 성부에 넣어 둔 가사" in both and "가사를 넣지 않은 성부: 나" in one
    assert all("실제로 함께 부른 녹음에서는 확인하지 못했습니다" in x for x in (both, one))
