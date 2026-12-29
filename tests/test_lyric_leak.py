"""성부 간 누설 판정 (v0.8.0, T105·T106). 손으로 만든 소리와 글자만 쓴다. 인식 모델로 만든 자료의 수치는 docs/eval_v080/leaks.md에 있다."""

import numpy as np
import pytest

from amp.engine.harmony import lyric_leak as LL
from amp.engine.harmony import voice_evidence as VE
from amp.lyrics import ops
from amp.lyrics.model import Alignment, LyricsState, SyllableTiming

SR = VE.SR


def said(vid, *rows, name=""):
    """rows: (글, 시작, 끝). 음절을 고르게 놓는다."""
    t = ops.make_text("\n".join(r[0] for r in rows), "ko")
    times = {}
    for ln, (_x, a, b) in zip(t.lines, rows):
        n = len(ln.syllables)
        times |= {s.id: SyllableTiming(a + (b - a) * i / n, a + (b - a) * (i + 1) / n, 0.9, "model", "model") for i, s in enumerate(ln.syllables)}
    return LL.heard(vid, name or vid, LyricsState(t, Alignment(times)))


def ev(y, f0):
    """(근거, 파형). f0: [(시작, 끝, Hz)]"""
    from amp.engine.acoustics.features import frame_features

    f = frame_features(y.astype(np.float32))
    n = len(f["rms_db"])
    hz = np.full(n, np.nan)
    for a, b, h in f0:
        hz[round(a * 100): round(b * 100)] = h
    return VE.Evidence(0.0, f["rms_db"], f["rms_db"], np.zeros((0, n)), (), hz, np.zeros((0, n)), f["centroid_hz"], f["flatness"], f["hf_ratio"], -65.0)


def voice(f, spans, seconds=6.0, gain=1.0, seed=0):
    """배음이 있는 목소리. 사람마다 배음의 세기와 위상이 다르다."""
    rng = np.random.default_rng(seed)
    y = np.zeros(round(seconds * SR))
    amp, ph = rng.uniform(0.3, 1.0, 12), rng.uniform(0, 6.28, 12)
    for a, b in spans:
        t = np.arange(round((b - a) * SR)) / SR
        w = sum(amp[k] / (k + 1) * np.sin(2 * np.pi * f * (k + 1) * t + ph[k]) for k in range(12))
        y[round(a * SR): round(a * SR) + len(t)] += w
    return gain * 0.1 * y


def track(h, y, f0, axis="s|S0"):
    return LL.Track(h, h.voice_id, h.name, f"{axis}|{h.voice_id}|{hash(y.tobytes())}", axis, lambda: (ev(y, f0), y, SR))


A, B = "a", "b"
LINE = ("노래를 함께 부른다", 1.0, 3.0)


def judge(*tracks, **k):
    out = LL.Review().run(list(tracks), **k)
    return {v: [x.kind for x in rows] for v, rows in out.items()}, out


def test_a_silent_voice_that_only_carries_the_other_is_suspected():
    y = voice(220, [(1, 3)], seed=1)
    kinds, out = judge(track(said(A, LINE), y, [(1, 3, 220)]), track(said(B, LINE), y * 10 ** (-15 / 20), [(1, 3, 220)]))
    assert kinds == {A: [LL.OWN], B: [LL.LEAK]}  # 원래 부른 성부는 의심하지 않는다
    v = out[B][0]
    assert v.other == A and "15dB 작습니다" in v.why and "100%" in v.why


def test_the_same_words_sung_together_are_not_a_leak():
    a = track(said(A, LINE), voice(220, [(1, 3)], seed=1), [(1, 3, 220)])
    harmony = track(said(B, LINE), voice(277, [(1, 3)], gain=0.4, seed=2), [(1, 3, 277)])
    unison = track(said(B, LINE), voice(220.6, [(1, 3)], gain=0.5, seed=3), [(1, 3, 220.6)])
    assert judge(a, harmony)[0] == {A: [LL.TOGETHER], B: [LL.TOGETHER]}
    assert LL.LEAK not in sum(judge(a, unison)[0].values(), [])


def test_different_words_and_a_later_repeat():
    ya, yb = voice(220, [(0.5, 2.5)], seed=1), voice(277, [(0.6, 2.6), (3.5, 5.5)], seed=2)
    a = track(said(A, ("노래를 함께 부른다", 0.5, 2.5)), ya, [(0.5, 2.5, 220)])
    b = track(said(B, ("바람은 멀리 갔는데", 0.6, 2.6), ("노래를 함께 부른다", 3.5, 5.5)), yb, [(0.6, 2.6, 277), (3.5, 5.5, 277)])
    kinds, out = judge(a, b)
    assert kinds == {A: [LL.OTHER], B: [LL.OTHER, LL.OTHER]}
    assert "다른 때에 같은 말" in out[B][1].why and "다른 때에" not in out[B][0].why


def test_missing_counterpart_is_left_open():
    a = track(said(A, LINE), voice(220, [(1, 3)], seed=1), [(1, 3, 220)])
    kinds, out = judge(a, LL.Track(None, B, "성부 2", why="인식 결과가 없습니다"))
    assert kinds == {A: [LL.HOLD]} and "성부 2(인식 결과가 없습니다)" in out[A][0].why
    b = track(said(B, LINE), voice(277, [(1, 3)], seed=2), [(1, 3, 277)], axis="other|S0")
    assert "다른 분리 결과" in judge(a, b)[1][A][0].why and judge(a)[0] == {A: [LL.HOLD]}


def test_short_lines_and_split_evidence_are_left_open():
    y = voice(220, [(1, 3)], seed=1)
    a, b = track(said(A, ("그래", 1.0, 1.6)), y, [(1, 3, 220)]), track(said(B, ("그래", 1.0, 1.6)), y * 0.1, [(1, 3, 220)])
    assert judge(a, b)[0][B] == [LL.HOLD]
    mixed = LL.Pair(A, "성부 1", 0.9, 0.9, -15.0, 0.9, 0.0, 0.2)  # 아주 작지만 자기 음이 있고 파형도 다르다
    assert LL.decide(9, (mixed,))[0] == LL.HOLD
    garbled = LL.Pair(A, "성부 1", 0.1, 0.1, -15.0, 0.9, 1.0, 0.98)  # 소리는 상대의 것인데 다르게 들었다
    kind, why, _o = LL.decide(9, (garbled,))
    assert kind == LL.HOLD and "소리는 '성부 1'에서" in why


def test_swapping_the_voices_moves_the_suspicion_with_the_sound():
    y = voice(220, [(1, 3)], seed=1)
    loud, faint = (y, [(1, 3, 220)]), (y * 10 ** (-15 / 20), [(1, 3, 220)])
    k1 = judge(track(said(A, LINE), *loud), track(said(B, LINE), *faint))[0]
    k2 = judge(track(said(A, LINE), *faint), track(said(B, LINE), *loud))[0]
    assert k1[A] == k2[B] and k1[B] == k2[A] == [LL.LEAK]


def test_only_the_pairs_of_a_changed_voice_are_computed_again():
    f = {"a": 220, "b": 277, "c": 330}
    made = {v: track(said(v, LINE), voice(f[v], [(1, 3)], seed=i), [(1, 3, f[v])]) for i, v in enumerate(f)}
    r = LL.Review()
    first = r.run(list(made.values()))
    assert r.done == 6
    assert r.run(list(made.values())) == first and r.done == 6
    changed = track(said("c", ("전혀 다른 말이다", 1.0, 3.0)), voice(330, [(1, 3)], seed=2), [(1, 3, 330)])
    out = r.run([made["a"], made["b"], changed])
    assert r.done == 6 + 4  # a-b 두 짝은 그대로 쓴다
    assert [p for p in out["a"][0].pairs if p.other == "b"] == [p for p in first["a"][0].pairs if p.other == "b"]
    kept = r.keep([made["a"], made["b"], changed])
    assert len(kept) == 6
    again = LL.Review(kept)  # 다시 연 프로젝트
    assert again.run([made["a"], made["b"], changed]) == out and again.done == 0


def test_cancel_stops_between_pairs():
    class Stop(Exception):
        pass

    def check():
        raise Stop

    a, b = (track(said(v, LINE), voice(220, [(1, 3)], seed=i), [(1, 3, 220)]) for i, v in enumerate("ab"))
    with pytest.raises(Stop):
        LL.Review().run([a, b], check=check)


def test_word_times_are_used_when_a_syllable_has_none():
    t = ops.make_text("노래를", "ko")
    ids = tuple(s.id for s in t.syllables)
    h = LL.heard(A, "성부 1", LyricsState(t), ({"ids": ids, "start": 1.0, "end": 2.0},))
    assert {(a, b) for _c, a, b in h.chars} == {(1.0, 2.0)}  # 단어의 구간을 그대로 쓰고 음절 시각을 나누어 지어내지 않는다



# --- v0.8.2: 자기 음이 있는 누설, 넣어 둔 가사, 한 목소리가 두 성부에 (T113~T116) -------------------


def words(text, *at):
    """넣어 둔 가사. at: (시작, 끝)을 주면 고르게 놓은 시각이 있다."""
    t = ops.make_text(text, "ko")
    n = len(t.syllables)
    a, b = at or (0.0, 0.0)
    return LyricsState(t, Alignment({s.id: SyllableTiming(a + (b - a) * i / n, a + (b - a) * (i + 1) / n, 0.9, "model", "model") for i, s in enumerate(t.syllables)} if at else {}))


def with_words(t, state):
    from dataclasses import replace

    return replace(t, work=state)


def two(seed=1):
    """두 성부가 저마다 다른 음을 낸다. 크기는 같다."""
    return (voice(220, [(1, 3)], seed=seed), [(1, 3, 220)]), (voice(277, [(1, 3)], seed=seed + 1), [(1, 3, 277)])


MY, YOURS = "바람은 멀리 갔는데", "노래를 함께 부른다"


def test_t113_words_of_the_other_over_ones_own_note_are_suspected_when_both_lyrics_are_known():
    """이 성부에 자기 음이 있고 크기도 같은데 인식한 말은 상대의 것이다. 소리로는 화음과 같아 보인다."""
    ya, yb = two()
    a, b = track(said(A, LINE), *ya), track(said(B, LINE), *yb)
    assert judge(a, b)[0] == {A: [LL.TOGETHER], B: [LL.TOGETHER]}  # 넣어 둔 가사를 모르면 가를 근거가 없다
    a, b = with_words(a, words(YOURS)), with_words(b, words(MY))
    kinds, out = judge(a, b)
    v = out[B][0]
    assert kinds == {A: [LL.TOGETHER], B: [LL.LEAK]} and v.other == A
    assert v.mine <= 0.35 and v.pairs[0].known == 1.0 and "넣어 둔 가사와 100% 맞고" in v.why and "음이 있는 시간 100%" in v.why


def test_t113_the_other_voice_may_have_no_recognition_yet():
    ya, yb = two()
    b = with_words(track(said(B, LINE), *yb), words(MY))
    kinds, out = judge(b, LL.Track(None, A, "성부 1", why="인식 결과가 없습니다", work=words(YOURS)))
    assert kinds == {B: [LL.LEAK]} and out[B][0].other == A
    assert judge(b, LL.Track(None, A, "성부 1", why="인식 결과가 없습니다"))[0] == {B: [LL.HOLD]}


def test_t114_chorus_and_unison_are_never_called_leaks():
    ya, yb = two()
    same = words(YOURS)
    a, b = with_words(track(said(A, LINE), *ya), same), with_words(track(said(B, LINE), *yb), same)
    assert judge(a, b)[0] == {A: [LL.TOGETHER], B: [LL.TOGETHER]}
    uni = with_words(track(said(B, LINE), voice(220.6, [(1, 3)], gain=0.5, seed=3), [(1, 3, 220.6)]), same)
    kinds, out = judge(a, uni)
    assert LL.LEAK not in sum(kinds.values(), [])
    # 이 성부의 가사를 1절만 넣어 두었다. 2절은 넣어 둔 가사와 맞지 않는다고 할 수 없다
    part = with_words(track(said(B, ("노래를 함께 부른다", 41.0, 43.0)), np.concatenate([np.zeros(40 * SR), yb[0]]), [(41, 43, 277)]), words(MY, 1.0, 3.0))
    whole = with_words(track(said(A, ("노래를 함께 부른다", 41.0, 43.0)), np.concatenate([np.zeros(40 * SR), ya[0]]), [(41, 43, 220)]), words(YOURS, 41.0, 43.0))
    assert judge(whole, part)[0][B] == [LL.TOGETHER]


def test_t114_delayed_chorus_and_other_languages_are_not_leaks():
    ya, yb = voice(220, [(1, 3)], seed=1), voice(277, [(3.5, 5.5)], seed=2)
    a = with_words(track(said(A, LINE), ya, [(1, 3, 220)]), words(YOURS))
    late = with_words(track(said(B, ("노래를 함께 부른다", 3.5, 5.5)), yb, [(3.5, 5.5, 277)]), words(YOURS))
    assert judge(a, late)[0] == {A: [LL.OTHER], B: [LL.OTHER]}
    p = LL.Pair(A, "성부 1", 0.0, 0.0, -1.0, 0.9, 0.0, 0.1, 0.6, 0.1)
    assert LL.decide(12, (p,), mine=0.9)[0] == LL.OTHER  # 다른 언어를 동시에 부른다


def test_t115_one_voice_in_both_slots_is_held_and_swapping_moves_the_verdict():
    """한 사람의 배음을 두 성부가 나눠 가졌다. 글자도 때도 같고 음은 옥타브로만 갈린다."""
    low, high = (voice(220, [(1, 3)], seed=1), [(1, 3, 220)]), (voice(440, [(1, 3)], seed=5), [(1, 3, 440)])
    kinds, out = judge(track(said(A, LINE), *low), track(said(B, LINE), *high))
    assert kinds == {A: [LL.HOLD], B: [LL.HOLD]} and out[B][0].pairs[0].apart == 0.0 and "소리만으로는 가를 수 없습니다" in out[B][0].why
    ya, yb = two()
    for mine, other, who in ((words(MY), words(YOURS), B), (words(YOURS), words(MY), A)):  # 성부를 맞바꿔 넣으면 의심도 따라 옮겨 간다
        got = judge(with_words(track(said(A, LINE), *ya), other), with_words(track(said(B, LINE), *yb), mine))[0]
        assert got[who] == [LL.LEAK] and got[A if who == B else B] == [LL.TOGETHER]


def test_t116_short_or_uncertain_words_are_held_and_lyrics_do_not_spoil_the_sound_cache():
    ya, yb = two()
    p = LL.Pair(A, "성부 1", 0.0, 0.0, None, None, None, None, None, 1.0)
    assert LL.by_words(4, (p,), 0.0) is None and LL.by_words(9, (p,), None) is None and LL.by_words(9, (p,), 0.75) is None
    a, b = track(said(A, LINE), *ya), track(said(B, LINE), *yb)
    r = LL.Review()
    first = r.run([a, b])
    kept = dict(r.kept)
    again = r.run([with_words(a, words(YOURS)), with_words(b, words(MY))])  # 가사만 넣었다. 소리는 다시 재지 않는다
    assert r.done == 2 and r.kept == kept and first[B][0].kind == LL.TOGETHER and again[B][0].kind == LL.LEAK
    assert not any(k in row for pair in kept.values() for row in pair.values() for k in ("known", "text"))  # 가사는 적지 않는다
    r.run([a, track(said(B, LINE), 0.9 * yb[0], yb[1])])
    assert r.done == 4 and set(kept) <= set(r.kept)


def test_a_line_is_given_to_the_other_voice_with_new_ids():
    from amp.engine.harmony import lyrics_move as LM

    src, dst = words(MY + "\n" + YOURS, 1.0, 5.0), words("먼저 있던 말", 0.0, 0.9)
    line = src.text.lines[1]
    got = LM.give_line(src, line.id, dst)
    assert [ln.text for ln in got.text.lines] == ["먼저 있던 말", YOURS] and got.text.lines[0] == dst.text.lines[0]
    assert not set(got.text.index) & set(src.text.index) and got.alignment.timing(got.text.lines[1].syllables[0].id).start == src.alignment.timing(line.syllables[0].id).start
    with pytest.raises(Exception, match="찾지 못했습니다"):
        LM.give_line(src, "없음", dst)
