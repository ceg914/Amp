"""음소 경계 재기 (v0.8.4): T121 유형별로 정답 자리에 대응하는가, T122 근거가 없으면 비우는가, T123 발음을 바꾸면 그 음절만 다시 보는가, T124 잰 것·고친 것의 왕복.

소리는 여기서 만든 것이다. 실제 노래에서의 정확도는 docs/eval_v085/phonemes.md에 있다."""

import json

import numpy as np
import pytest

from amp.engine.harmony import phone_edges as PE
from amp.engine.harmony import phone_weights as W
from amp.lyrics import io as LIO
from amp.lyrics import phones as PH
from amp.lyrics import pronunciation as P
from tests.test_phones import ids, make
from tests.test_voice_lyrics import tone

SR = 16000


def sound(*parts, sr=SR, lead=0.3, tail=0.3):
    """앞뒤에 조용한 자리를 둔 소리."""
    return np.concatenate([np.zeros(int(lead * sr)), *parts, np.zeros(int(tail * sr))])


def hiss(sec, sr=SR, level=0.05):
    x = np.random.default_rng(3).standard_normal(int(sec * sr))
    return level * np.diff(np.concatenate([[0.0], x]))  # 높은 쪽이 큰 잡음


def joined(a, b, n=80):
    """10ms 겹쳐 잇는다. 음높이가 같은 두 소리 사이에 틈이 생기지 않게 한다."""
    r = np.linspace(0, 1, n)
    return np.concatenate([a[:-n], a[-n:] * (1 - r) + b[:n] * r, b[n:]])


def flat(hz, sec, bright, level):
    """처음과 끝을 줄이지 않은 소리."""
    y = tone(hz, sec + 0.04, SR, bright, level)
    return y[320:-320]


# --- T121 --------------------------------------------------------------------------------------


def test_t121_every_type_the_app_measures_has_weights_and_a_name():
    assert set(W.CHANGE) == set(PE.NAMES) and all(len(v) == 6 and np.isfinite(v).all() for v in W.CHANGE.values())
    assert set(PE.OFF) <= set(PE.NAMES) and len(W.LENGTH) == 3
    want = {("k", "a"): "TV", ("s", "a"): "SV", ("n", "a"): "NV", ("ɾ", "a"): "LV", ("j", "a"): "GV", ("d", "a"): "DV", ("z", "a"): "ZV", ("dʑ", "a"): "DV", ("tɕʰ", "a"): "TV",
            ("a", "ŋ"): "VN", ("a", "l"): "VL", ("a", "k̚"): "VK", ("a", "t"): "Vt", ("a", "d"): "Vd", ("a", "i"): "VV", ("a", "ː"): "VV", ("s", "t"): "CC", ("k", "j"): "CC", ("aɪ", "n"): "VN"}
    assert {k: PE.type_of(PE.sort_of(k[0]), PE.sort_of(k[1])) for k in want} == want


@pytest.mark.parametrize("sr", [16000, 44100, 48000])
@pytest.mark.parametrize("first", ["k", "s"])
def test_t121_voiceless_to_vowel(sr, first):
    y = sound(hiss(0.09, sr), tone(220.0, 0.5, sr), sr=sr)
    zero = 7.25  # 구간이 원곡의 7.25초에서 시작한다
    t, score, why = PE.measure(y, sr, zero, {"x": (zero + 0.3, zero + 0.89, (first, "a"))})["x"][0]
    assert abs(t - (zero + 0.39)) <= 0.02 and 0 < score <= 1.0001 and "모음으로" in why


def test_t121_nasal_vowel_and_coda_in_one_syllable():
    """콧소리 90ms → 모음 400ms → 콧소리 받침 150ms: 두 경계를 차례대로 찾는다."""
    y = sound(joined(joined(flat(220, 0.10, 0.25, 0.03), flat(220, 0.41, 0.85, 0.25)), flat(220, 0.16, 0.25, 0.03)))
    got = PE.edges(PE.T.to16(y, SR), 0.3, 0.95, ("n", "a", "n"))
    assert abs(got[0][0] - 0.395) <= 0.03 and abs(got[1][0] - 0.795) <= 0.03
    assert got[0][0] < got[1][0]


# --- T122 --------------------------------------------------------------------------------------


@pytest.mark.parametrize("symbols", [("n", "a"), ("k", "a"), ("a", "n"), ("k", "a", "n"), ("d", "a"), ("j", "a")])
def test_t122_a_steady_sound_is_never_split_evenly(symbols):
    """처음부터 끝까지 같은 소리: 바뀐 자리가 없으니 나누지 않는다."""
    x = PE.T.to16(sound(flat(220, 1.6, 0.85, 0.2), lead=0.0, tail=0.0), SR)
    got = PE.edges(x, 0.4, 1.0, symbols)
    assert all(t is None and why for t, _s, why in got.values()), got


def test_t122_types_that_often_fail_are_left_blank_with_a_reason():
    y = sound(tone(220.0, 0.3), hiss(0.1), tone(220.0, 0.3))
    for symbols, k in ((("a", "t", "a"), 0), (("a", "i"), 0), (("s", "t", "a"), 0)):
        t, _s, why = PE.edges(PE.T.to16(y, SR), 0.3, 1.0, symbols)[k]
        assert t is None and PE.SKIPPED in why


def test_t122_silence_and_a_syllable_outside_the_sound():
    quiet = PE.edges(np.zeros(SR), 0.2, 0.6, ("k", "a"))
    assert quiet[0][0] is None and quiet[0][2] == PE.NO_SOUND
    assert PE.edges(PE.T.to16(sound(tone(220.0, 0.4)), SR), 5.0, 5.4, ("k", "a", "n"))[1][2] == PE.NO_SOUND
    assert PE.edges(np.zeros(SR), 0.2, 0.6, ("a",)) == {}


def test_t122_one_value_per_edge_in_order_and_inside_the_syllable():
    """소리가 무엇이든 값은 경계마다 많아야 하나이고, 음절 안에 차례대로 놓인다."""
    rng = np.random.default_rng(0)
    for k in range(12):
        y = np.concatenate([flat(220 * (1 + rng.random()), 0.05 + 0.15 * rng.random(), rng.uniform(0.2, 0.9), rng.uniform(0.02, 0.3)) if rng.random() < 0.6 else hiss(0.03 + 0.1 * rng.random()) for _ in range(12)])
        symbols = (("k", "a", "n"), ("s", "j", "a", "l"), ("n", "a", "k̚"), ("h", "a"))[k % 4]
        a, b = 0.1, 0.1 + 0.2 + rng.random() * 0.5
        got = PE.edges(PE.T.to16(y, SR), a, b, symbols)
        assert sorted(got) == list(range(len(symbols) - 1))
        at = [(q, t) for q, (t, _s, _w) in sorted(got.items()) if t is not None]
        assert all(a < t < b for _q, t in at) and all(t2 - t1 >= PH.MIN_S * (q2 - q1) for (q1, t1), (q2, t2) in zip(at, at[1:]))


def test_t122_blank_edges_keep_why_and_are_counted():
    s = make("나 산")
    na, san = ids(s)
    s, n = PH.put_measured(s, {na: {0: (None, 0.41, PE.UNSURE)}, san: {0: (0.5, 0.9, "근거"), 1: (None, None, PE.SKIPPED)}})
    assert n == {"put": 1, "blank": 1, "kept": 0}
    assert PH.of(s, na).edges[0].time is None and PH.of(s, na).edges[0].score == 0.41
    rows = {(r.syllable_id, r.index): r for r in PH.rows(s)}
    assert rows[(na, 0)].why == PE.UNSURE and rows[(san, 1)].why == PE.SKIPPED
    assert PH.summary(s) == {"syllables": 2, "no_phones": 0, "edges": 3, "measured": 1, "user": 0, "blank": 2, "stale": 0}


def test_t122_values_outside_or_out_of_order_are_not_put():
    s = make("산")
    san, = ids(s)  # 0~0.38초
    for bad in ({0: (0.2, 0.9, ""), 1: (0.1, 0.9, "")}, {0: (0.2, 0.9, ""), 1: (0.38, 0.9, "")}, {0: (0.2, 0.9, ""), 5: (0.3, 0.9, "")}):
        got, _ = PH.put_measured(s, {san: bad})
        assert [e.time for e in PH.of(got, san).edges] == [0.2, None]


# --- T123 --------------------------------------------------------------------------------------


def test_t123_changed_reading_only_touches_that_syllable():
    s = make("가나 산")
    ga, na, san = ids(s)
    s, _ = PH.put_measured(s, {ga: {0: (0.08, 0.9, "")}, na: {0: (0.5, 0.8, "")}, san: {0: (0.9, 0.9, ""), 1: (1.05, 0.8, "")}})
    t = P.set_user(s, na, "까")
    assert [PH.problem(t, i) for i in (ga, na, san)] == ["", PH.CHANGED, ""]
    assert len(PH.parts(t, na)) == 1 and len(PH.parts(t, san)) == 3
    again, n = PH.put_measured(t, {na: {0: (0.52, 0.9, "")}})
    assert n["put"] == 1 and PH.problem(again, na) == ""
    assert PH.of(again, ga) == PH.of(s, ga) and PH.of(again, san) == PH.of(s, san)
    assert again.text is t.text and again.alignment == t.alignment


# --- T124 --------------------------------------------------------------------------------------


def test_t124_several_edges_survive_edit_lock_restore_and_saving():
    s = make("산 강")
    san, gang = ids(s)
    s, _ = PH.put_measured(s, {san: {0: (0.08, 0.91, "가"), 1: (0.25, 0.72, "나")}, gang: {0: (0.5, 0.9, "다"), 1: (None, 0.3, "라")}})
    was = PH.of(s, san)
    moved = PH.set_edge(s, san, 1, 0.3)
    assert [e.by for e in PH.of(moved, san).edges] == [PH.VOICING, PH.USER]
    with pytest.raises(PH.EditError):
        PH.set_edge(moved, san, 0, 0.31)  # 이웃 경계를 넘지 않는다
    kept, n = PH.put_measured(moved, {san: {0: (0.05, 0.9, ""), 1: (0.2, 0.9, "")}})
    assert n["kept"] == 1 and PH.of(kept, san) == PH.of(moved, san)  # 하나라도 직접 정했으면 그 음절은 다시 재지 않는다
    assert PH.of(PH.restore(moved, [san]), san) == was
    held = PH.lock(PH.set_edge(moved, gang, 1, 0.7), [gang])
    d = json.loads(json.dumps(LIO.lyrics_to_dict(held), ensure_ascii=False))
    w = []
    back = LIO.state_from_dicts(d, json.loads(json.dumps(LIO.alignment_to_dict(held))), w)
    assert back.guard.phones == held.guard.phones and not w
    assert [(r.symbols, r.start, r.end, r.start_by, r.end_by) for r in PH.rows(back)] == [(r.symbols, r.start, r.end, r.start_by, r.end_by) for r in PH.rows(held)]


def test_t124_records_of_v080_open_as_they_were():
    """v0.8.0이 적은 기록 (무성 자음 하나, 나머지는 빈칸)."""
    s = make("산")
    san, = ids(s)
    d = {"symbols": ["s", "a", "n"], "edges": [{"time": 0.08, "by": "voicing", "score": 0.52, "why": "무성 80ms 뒤에 성대가 울리기 시작합니다"}, {"time": None}], "auto": [{"time": 0.08, "by": "voicing", "score": 0.52}, {"time": None}], "origin": "규칙"}
    w = []
    got = PH.from_dict({san: d}, w)[san]
    assert not w and [e.time for e in got.edges] == [0.08, None] and got.edges[1].why == ""
    assert PH.to_dict({san: got}, [san])[san]["edges"][0] == d["edges"][0]
