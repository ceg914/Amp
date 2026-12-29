"""부르지 않은 말, 깨진 글자, 크게 어긋난 정렬의 표시 (v0.7.6.1: T85~T88). 모델 없이 규칙만 본다. 실제 모델의 결과는 docs/eval_v080에 있다."""

import itertools

import numpy as np
import pytest

from amp.engine.harmony import align_risk as AR
from amp.engine.harmony import line_check as LC
from amp.engine.harmony import lyric_plan as LP
from amp.engine.harmony import voice_evidence as VE
from amp.engine.harmony import voice_input as VI
from amp.engine.harmony import voice_lyrics as VLY
from amp.lyrics import ctc
from amp.lyrics import engine as LE
from amp.lyrics import review
from tests.test_voice_lyrics import FakeRunner, mapping, options, region, seg, sep  # noqa: F401 - 고정 자료

PH = [review.R_PHRASE]


def settled(text, word, fit, n=6, review_=PH, more=(), a=5.0, b=7.0):
    rs = LC.from_model(a, b, text, review_) + LC.scores(a, b, text, word, fit) + list(more)
    return LC.settle(rs, [LC.Line(a, b, text, word, fit, n)])


def held(rs):
    return any(r["level"] == VE.HOLD for r in rs if r.get("text"))


def test_a_phrase_that_was_really_sung_is_picked_and_an_invented_one_is_not():
    """실제 가사가 자막 문구와 같은 경우. 문구라는 것만으로 정하지 않고, 까닭은 어느 쪽이든 남는다 (T86)."""
    real = settled("구독과 좋아요", 0.8, 0.45)
    assert not held(real) and any(r["kind"] == LC.PHRASE and "처음에 고릅니다" in r["why"] for r in real)
    assert held(settled("구독과 좋아요", 0.8, 0.05))  # 정렬 모델이 못 찾음
    assert held(settled("구독과 좋아요", 0.8, None)) and held(settled("구독과 좋아요", None, 0.45))  # 근거가 없으면 고르지 않는다
    assert held(settled("아멘", 0.9, 0.6, n=2))  # 짧은 말은 우연히 맞는다
    left = {"kind": "missed", "level": VE.CHECK, "start": 7.1, "end": 9.0, "text": "", "why": ""}
    got = settled("구독과 좋아요", 0.8, 0.45, more=[left])
    assert held(got) and "받아쓰지 못한 소리 1.9초" in next(r["why"] for r in got if r["kind"] == LC.PHRASE)
    late = {"kind": "disagree", "level": VE.CHECK, "start": 5.2, "end": 5.6, "text": "구독과", "why": ""}
    assert held(settled("구독과 좋아요", 0.8, 0.45, more=[late]))


def test_repeated_chorus_is_kept_unless_the_sound_disagrees():
    """후렴은 같은 말이 되풀이된다. 되풀이 하나만으로는 빼지 않는다 (T86)."""
    for w in (review.R_REPETITIVE, review.R_REPEATED_LINE):
        ok = settled("라라라 라라라", 0.8, 0.4, review_=[w])
        assert ok and not held(ok)
        assert held(settled("라라라 라라라", 0.8, 0.05, review_=[w]))


def test_low_scores():
    assert held(LC.scores(0, 1, "가", 0.49, 0.9)) and held(LC.scores(0, 1, "가", None, 0.11))
    assert held(LC.scores(0, 1, "가", 0.55, 0.05)) and held(LC.scores(0, 1, "가", 0.9, 0.11))  # 인식 모델이 확신해도 정렬 점수가 낮으면 뺀다 (v0.7.6과 같다)
    assert LC.scores(0, 1, "가", 0.8, 0.5) == []


def test_broken_letters_are_named_and_left_as_they_are(region, sep, tmp_path):  # noqa: F811
    """깨진 글자는 까닭을 적고 처음에 고르지 않는다. 원문은 그대로이고 추측해 고치지 않는다. 사용자가 고를 수는 있다 (T87)."""
    text = "밤을 \ufffd\ufffd걷는"
    assert LC.broken(text) and LC.broken("\ud83d") and not LC.broken("밤을 걷는 😀")
    inp = VI.resolve(region, region.voices[0].voice_id, sep, mapping(region))
    d = VLY.recognize(inp, region.voices[0], region, options(tmp_path, then_align=False), engine=LE.LyricsEngine(FakeRunner(segments=[seg(text, 1.0, 3.0), seg("진짜 가사", 4.0, 5.0)])))
    assert d.lyrics.recognition.segments[0].text == text and "\ufffd\ufffd" in d.lyrics.text.lines[0].text
    why = [r for r in d.reasons if r["kind"] == LC.BROKEN]
    assert len(why) == 1 and why[0]["level"] == VE.HOLD and "깨진 글자" in why[0]["why"] and (why[0]["start"], why[0]["end"]) == pytest.approx((inp.start + 1.0, inp.start + 3.0), abs=0.6)
    plan = LP.make(d, region)
    assert [r.default for r in plan.rows] == [False, True] and plan.rows[0].selectable
    a, b, _why = next(s for s in LP.spots(d) if "깨진 글자" in s[2])  # 확인할 자리 목록에 나와 그 자리로 가서 들을 수 있다
    assert a < b


# --- 정렬 위험 -----------------------------------------------------------------------------------


def brute(logp, tokens, blank=0):
    """가능한 모든 놓는 방법을 하나씩 더한 답."""
    T, L = logp.shape[0], len(tokens)
    out = np.zeros((L, T))
    total = 0.0
    for path in itertools.product(range(logp.shape[1]), repeat=T):
        seq, at, last = [], [], blank
        for t, k in enumerate(path):
            if k != blank and k != last:
                seq.append(k)
                at.append(t)
            last = k
        if seq != list(tokens):
            continue
        p = float(np.exp(sum(logp[t, k] for t, k in enumerate(path))))
        total += p
        for j, t in enumerate(at):
            out[j, t] += p
    return out / total


def test_start_posterior_equals_the_sum_over_every_path():
    rng = np.random.default_rng(7)
    for tokens in ([1, 2], [1, 1], [2, 1, 2]):
        x = rng.random((6, 3)) + 0.05
        logp = np.log(x / x.sum(1, keepdims=True))
        assert np.allclose(ctc.start_posterior(logp, np.array(tokens)), brute(logp, tokens), atol=1e-12)


def emissions(at, frames, n_tokens, length=4):
    """(토큰, 프레임, 확률)마다 그 자리에서만 들리는 확률표. 나머지는 빈칸이다. 마지막 열은 별(아무 소리)이다."""
    p = np.full((frames, n_tokens + 2), 1e-6)
    p[:, 0] = 1.0
    for k, t, q in at:
        p[t:t + length, k + 1], p[t:t + length, 0] = q, 1 - q
    p[:, :-1] /= p[:, :-1].sum(1, keepdims=True)
    lp = np.log(p)
    lp[:, -1] = 0.0
    return lp


def test_two_equally_likely_places_are_warned_and_a_clear_one_is_not():
    """같은 글자가 두 자리에서 똑같이 흐리게 들린다(다른 성부의 말이 새어 든 모양). 어느 쪽을 골라도 확률이 반을 넘지 않아 위험으로 짚고, 또렷한 음절은 짚지 않는다 (T88)."""
    units = [ctc.Unit(f"s{k}", (k + 1,)) for k in range(3)]
    lp = emissions([(0, 10, 0.95), (1, 60, 0.5), (1, 160, 0.5), (2, 220, 0.95)], 260, 3)
    rows = [ctc.UnitResult(f"s{k}", a, a + 0.1, 0.9, "model", "inferred", a + 0.1) for k, a in enumerate((0.2, 1.2, 4.4))]
    got = ctc.cross_check(lp, units, rows, dt=0.02, star=lp.shape[1] - 1)
    other = ctc.cross_check(lp, units, [rows[0], ctc.UnitResult("s1", 3.2, 3.3, 0.9, "model", "inferred", 3.3), rows[2]], dt=0.02, star=lp.shape[1] - 1)
    both = got["s1"]["near"], other["s1"]["near"]
    assert max(both) < AR.NEAR_MIN and 0.8 < sum(both) <= 1.0  # 확률이 두 자리에 나뉘어 있다
    assert got["s0"]["near"] > 0.9 and got["s2"]["near"] > 0.9
    syl = [AR.Syl(r.syllable_id, r.syllable_id, 0, r.start, r.end) for r in rows]
    judged = AR.judge(syl, got, lambda t: t, None)
    assert set(judged) == {"s1"} and judged["s1"][0] == AR.RISK
    rs = AR.ranges(syl, judged)
    assert len(rs) == 1 and (rs[0]["start"], rs[0]["end"], rs[0]["ids"]) == (1.2, 1.3, ["s1"]) and "확인 필요" in rs[0]["why"]


def test_missing_evidence_is_unknown_not_fine():
    """근거를 얻지 못한 음절은 괜찮다고 하지 않는다."""
    syl = [AR.Syl("a", "가", 0, 1.0, 1.2), AR.Syl("b", "나", 0, 1.3, 1.5, "estimated"), AR.Syl("c", "다", 0, 1.6, 1.9)]
    got = AR.judge(syl, {"a": {"near": 0.95, "line": 1.0}, "b": {"near": 0.9}, "c": {}}, lambda t: t, None)
    assert {k: v[0] for k, v in got.items()} == {"b": AR.UNSURE, "c": AR.UNSURE}
    rs = AR.ranges(syl, got)
    assert [r["kind"] for r in rs] == [AR.UNSURE] and rs[0]["text"] == "나다" and "미확정" in rs[0]["why"] and rs[0]["level"] == VE.CHECK


def test_risk_ranges_do_not_cover_a_whole_line_by_joining():
    """위험한 음절 둘 사이의 하나까지만 잇는다. 멀리 떨어진 것은 따로 짚는다."""
    syl = [AR.Syl(str(k), str(k), 0, float(k), k + 0.5) for k in range(8)]
    rs = AR.ranges(syl, {k: (AR.RISK, ["x"]) for k in "026"})
    assert [r["ids"] for r in rs] == [["0", "1", "2"], ["6"]]
    assert AR.ranges(syl, {}) == []


def test_t109_the_score_needs_a_real_move_and_old_drafts_keep_the_old_rule():
    """조건을 바꾸면 멀리 옮겨 가는 음절만 짚는다. 두세 프레임 흔들린 것은 같은 자리다. 근거가 없던 옛 초안은 옛 규칙으로 읽는다 (T109)."""
    one = lambda scored=True, **c: AR.judge([AR.Syl("a", "가", 0, 5.0, 5.3)], {"a": c}, lambda t: t, None, scored=scored).get("a", ("",))  # noqa: E731
    calm = {"near": 0.9, "line": 5.0}
    assert one(**calm, cool=5.06, star=5.04)[0] == ""
    far = one(**calm, cool=9.0, star=9.0)
    assert far[0] == AR.RISK and any("4.00초 옮겨" in w for w in far[1])
    assert one(near=0.29, line=5.0, cool=5.0, star=5.0)[0] == AR.RISK  # 열에 셋이 안 되면 그것만으로 짚는다
    assert one(near=0.49, line=5.0, cool=5.0, star=5.0, rival=0.2)[0] == "" and one(near=0.49, line=5.0, cool=5.0, star=5.0, rival=0.47)[0] == AR.RISK  # 1초 넘게 떨어진 다른 자리가 똑같이 그럴듯하다
    assert one(near=0.54, line=5.0, cool=5.0, star=5.0)[0] == "" and one(near=0.54, line=5.0)[0] == AR.RISK
    assert one(near=0.9, line=5.0, cool=None, star=5.0)[0] == AR.RISK  # 조건을 바꾸니 놓을 자리가 없었다. 괜찮다고 하지 않는다
    # 점수를 끄면 v0.8.0의 규칙이다. 조건을 바꾼 시각이 있어도 판정도 까닭도 그것이 없는 초안과 같다
    for c in ({"near": 0.9, "line": 5.0}, {"near": 0.54, "line": 5.0}, {"near": 0.9, "line": 5.3}, {"near": 0.49, "line": 7.0}):
        assert one(False, **c, cool=9.0, star=None, rival=0.5) == one(True, **c)


def test_t111_no_confidence_is_not_high_confidence():
    """값이 하나도 없는 줄은 처음에 고르지 않는다. 하나라도 있으면 그 값으로 본다. 사용자가 시각을 정한 줄은 의심하지 않는다 (T111)."""
    assert [(r["kind"], r["level"]) for r in LC.scores(1.0, 2.0, "사랑해", None, None)] == [(LC.BLIND, VE.HOLD)]
    assert LC.scores(1.0, 2.0, "사랑해", 0.9, None) == [] and LC.scores(1.0, 2.0, "사랑해", None, 0.5) == []
    assert LC.scores(1.0, 2.0, "사랑해", None, None, hand=True) == []
    assert LC.scores(1.0, 2.0, " ", None, None) == []
