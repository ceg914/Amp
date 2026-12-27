"""음소와 그 시각 (v0.8.0): 발음 나누기, 소리에서 재기, 고치기, 저장, 구버전 왕복. 소리는 여기서 만든 것이다."""

import json
from dataclasses import replace

import numpy as np
import pytest

from amp.core.errors import EditError
from amp.engine.harmony import phone_timing as PTM
from amp.lyrics import guard as GD
from amp.lyrics import io as LIO
from amp.lyrics import phones as PH
from amp.lyrics import pronunciation as P
from amp.lyrics.model import Alignment, LyricsState, SyllableTiming


def make(text: str, lang: str = "ko", step: float = 0.4) -> LyricsState:
    s = P.sync(GD.set_text(LyricsState(), text))
    s = replace(s, text=replace(s.text, language=lang))
    t = {x.id: SyllableTiming(k * step, k * step + step - 0.02, 0.9, "model", "model") for k, x in enumerate(s.text.syllables)}
    return replace(s, alignment=Alignment(t))


def ids(s):
    return [x.id for x in s.text.syllables]


def test_split_keeps_marks_and_pairs():
    assert PH.split("k͈aŋ") == ("k͈", "a", "ŋ")
    assert PH.split("tɕʰʌt̚") == ("tɕʰ", "ʌ", "t̚")
    assert PH.split("ˈlaɪt") == ("l", "aɪ", "t")
    assert PH.split("kʲaː") == ("kʲ", "aː")
    assert PH.split("ː") == ("ː",) and PH.kind("ː") == PH.LONG
    assert [PH.kind(x) for x in ("k͈", "tɕʰ", "dʑ", "m", "ɯ", "aɪ", "s͈")] == [PH.VOICELESS, PH.VOICELESS, PH.VOICED, PH.VOICED, PH.VOWEL, PH.VOWEL, PH.VOICELESS]


def test_every_ipa_symbol_of_the_app_has_a_kind():
    """엔진이 만드는 모든 IPA가 빠짐없이 나뉘고, 이어 붙이면 원래 기호다."""
    from amp.lyrics.pronunciation import english, japanese, korean

    seen = set()
    for c in range(0xAC00, 0xD7A4, 7):
        seen.add(korean.syllable_ipa([(chr(c), 0)])[0])
    seen |= {japanese.mora_ipa(r) for r in ("ka", "shi", "tsu", "kya", "ja", "n", "wo", "fu", "hi", "ryo")}
    seen |= {english.ipa_of(p.split()) for p in ("S T R IY1 T", "CH EY1 N JH", "HH ER0", "TH IH1 NG K", "V OY1 S")}
    for ipa in seen - {""}:
        got = PH.split(ipa)
        assert "".join(got) == ipa.replace("ˈ", "").replace("ˌ", "") and got, ipa
        assert sum(PH.kind(x) == PH.VOWEL for x in got) == 1 or ipa in ("n", "ɴ"), (ipa, got)


def test_only_a_voiceless_onset_can_be_measured():
    assert PH.onset(("k", "a", "ŋ")) == 0
    assert PH.onset(("s", "t", "ɹ", "i")) == 1
    assert PH.onset(("m", "a")) is None and PH.onset(("a", "k̚")) is None and PH.onset(("a",)) is None
    assert PH.why_blank(("m", "a"), 0, True) == PH.VOICED_ONSET
    assert PH.why_blank(("k", "a", "ŋ"), 1, True) == PH.INSIDE
    assert PH.why_blank(("k", "a", "ŋ"), 0, True) == PH.UNFOUND


def tone(sr, sec, f=220.0):
    t = np.arange(int(sec * sr)) / sr
    return sum(np.sin(2 * np.pi * f * k * t) / k for k in range(1, 8)) * 0.2


@pytest.mark.parametrize("sr", [16000, 44100, 48000])
def test_voicing_onset_is_found_where_it_is(sr):
    rng = np.random.default_rng(3)
    noise = rng.standard_normal(int(0.09 * sr)) * 0.05
    y = np.concatenate([np.zeros(int(0.3 * sr)), noise, tone(sr, 0.4), np.zeros(int(0.2 * sr))])
    zero = 7.25  # 구간이 원곡의 7.25초에서 시작한다
    got = PTM.measure(y, sr, zero, {"a": (zero + 0.3, zero + 0.79), "voiced": (zero + 0.45, zero + 0.79)})
    assert abs(got["a"][0] - (zero + 0.39)) <= 0.015 and got["a"][1] > 0.3
    assert got["voiced"] is None


def test_silence_before_a_vowel_is_not_a_consonant():
    sr = 16000
    y = np.concatenate([np.zeros(int(0.4 * sr)), tone(sr, 0.4)])
    assert PTM.measure(y, sr, 0.0, {"a": (0.3, 0.75)})["a"] is None
    assert PTM.measure(np.zeros(sr), sr, 0.0, {"a": (0.2, 0.6)})["a"] is None


def test_parts_never_split_evenly_and_say_why():
    s = make("가나 산")
    ga, na, san = ids(s)
    assert [len(p.symbols) for p in PH.parts(s, ga)] == [2]  # 재기 전에는 음절 하나 그대로다
    s, n = PH.put_measured(s, {ga: (0.08, 0.6, "무성 60ms"), na: None, san: (0.9, 0.5, "무성 90ms")})
    assert n == {"put": 2, "blank": 1, "kept": 0}
    a = PH.parts(s, ga)
    assert [(p.start, p.end, p.start_by, p.end_by) for p in a] == [(0.0, 0.08, "syllable", "voicing"), (0.08, 0.38, "voicing", "syllable")]
    b = PH.parts(s, san)
    assert [len(p.symbols) for p in b] == [1, 2]  # 모음과 받침 사이는 모른다고 남긴다
    rows = PH.rows(s)
    assert [r.why for r in rows if r.syllable_id == na] == [PH.VOICED_ONSET]
    assert next(r for r in rows if r.syllable_id == san and len(r.symbols) == 2).why == PH.INSIDE
    assert PH.summary(s) == {"syllables": 3, "no_phones": 0, "edges": 4, "measured": 2, "user": 0, "blank": 2, "stale": 0}


def test_rows_follow_text_reading_syllable_phone_time_note():
    s = make("맑은 하늘")
    from amp.lyrics import linking

    s = linking.set_links(s, ids(s)[0], ["n1", "n2"])
    s, _n = PH.put_measured(s, {ids(s)[2]: (0.9, 0.4, "x")})

    class N:
        def __init__(self, i, a, b):
            self.id, self.start, self.end = i, a, b

    rows = PH.rows(s, [N("n1", 0.0, 0.2), N("n2", 0.5, 0.7)])
    assert rows[0].note_ids == ("n1",)  # 이어 두었어도 그 시간에 울리지 않는 음표는 적지 않는다
    assert PH.rows(s)[0].note_ids == ("n1", "n2")
    assert [(r.line, r.char, r.word, r.syllable) for r in rows if r.index == 0] == [(0, 0, "맑은", "맑"), (0, 1, "맑은", "은"), (0, 3, "하늘", "하"), (0, 4, "하늘", "늘")]
    assert rows[1].reading and rows[0].origin and rows[0].language == "ko"
    ha = [r for r in rows if r.syllable == "하"]
    assert [r.start_by for r in ha] == ["syllable", "voicing"] and ha[1].score == 0.4 and ha[1].basis == "x"


def test_edges_cannot_cross_or_leave_the_syllable():
    s = make("산")
    a, = ids(s)
    s = PH.set_edge(s, a, 0, 0.1)
    s = PH.set_edge(s, a, 1, 0.3)
    for k, t in ((0, 0.3), (0, 0.35), (1, 0.05), (1, 0.38), (0, -0.1), (0, float("nan")), (5, 0.1)):
        with pytest.raises(EditError):
            PH.set_edge(s, a, k, t)
    assert [p.symbols for p in PH.parts(s, a)] == [(x,) for x in PH.symbols_of(s, a)[0]]
    p = PH.parts(s, a)
    assert all(x.start < x.end for x in p) and all(x.end == y.start for x, y in zip(p, p[1:]))
    lo, hi = PH.room(s, a, 0)
    assert lo == pytest.approx(0.01) and hi == pytest.approx(0.29)


def test_measuring_again_keeps_what_the_user_decided():
    s = make("가사 산")
    a, b, c = ids(s)
    s, _ = PH.put_measured(s, {a: (0.08, 0.5, "x"), b: (0.5, 0.5, "x"), c: (0.9, 0.5, "x")})
    s = PH.set_edge(s, a, 0, 0.12)
    s = PH.confirm(s, [b])
    s = PH.lock(s, [c])
    before = dict(s.guard.phones)
    s2, n = PH.put_measured(s, {a: (0.05, 0.5, "y"), b: (0.6, 0.5, "y"), c: None})
    assert n["kept"] == 3 and dict(s2.guard.phones) == before
    with pytest.raises(EditError):
        PH.set_edge(s, c, 0, 0.95)
    s3 = PH.restore(s, [a, c])
    assert PH.of(s3, a).edges[0].time == 0.08 and PH.of(s3, a).edges[0].by == PH.VOICING
    assert PH.of(s3, c) == before[c]  # 잠근 것은 되돌리지 않는다
    assert PH.of(PH.set_edge(s, b, 0, 0.55), b).confirmed is False


def test_lock_of_the_syllable_also_holds_its_phones():
    s = make("가")
    a, = ids(s)
    s = GD.lock(PH.set_edge(s, a, 0, 0.1), [a])
    with pytest.raises(EditError):
        PH.set_edge(s, a, 0, 0.2)
    moved = GD.with_guard(s, phones={})
    assert GD.broken(s, moved) == [a]
    assert "직접 정한 음소 경계" in GD.touched(s, a)


def test_changed_reading_or_time_is_shown_not_silently_used():
    s = make("가나")
    a, b = ids(s)
    s = PH.set_edge(PH.set_edge(s, a, 0, 0.1), b, 0, 0.5)
    t = P.set_user(s, a, "까")
    assert PH.problem(t, a) == PH.CHANGED and PH.problem(t, b) == ""
    assert len(PH.parts(t, a)) == 1 and PH.of(t, a) == PH.of(s, a)  # 기록은 그대로 두고 쓰지만 않는다
    late = replace(s, alignment=replace(s.alignment, timings={**s.alignment.timings, a: SyllableTiming(0.2, 0.38, None, "user", "user")}))
    assert PH.problem(late, a) == PH.MOVED and PH.summary(late)["stale"] == 1


def test_other_readings_give_other_phones():
    s = make("값이")
    got = [x for i in ids(s) for x in PH.others(s, i)]
    assert all(symbols and why for symbols, why in got)
    s = make("12", "ko")
    s = P.set_user(s, ids(s)[0], "십이")
    assert len(PH.symbols_of(s, ids(s)[0])[0]) > 3  # 글자 하나에 음소 여럿 (십이)


def test_saved_and_read_back_exactly():
    s = make("가사 산")
    a, b, c = ids(s)
    s, _ = PH.put_measured(s, {a: (0.08, 0.5, "x"), b: None, c: (0.9, 0.5, "y")})
    s = PH.lock(PH.set_edge(s, c, 1, 1.1), [c])
    d = json.loads(json.dumps(LIO.lyrics_to_dict(s), ensure_ascii=False))
    w = []
    back = LIO.state_from_dicts(d, json.loads(json.dumps(LIO.alignment_to_dict(s))), w)
    assert back.guard.phones == s.guard.phones and not w
    assert "phones" not in LIO.lyrics_to_dict(make("가사")).get("guard", {})  # 쓰지 않으면 파일이 그대로다


@pytest.mark.parametrize("bad", [
    {"symbols": ["k", "a", "n"], "edges": [{"time": 0.3, "by": "user"}, {"time": 0.2, "by": "user"}]},
    {"symbols": ["k", "a"], "edges": []},
    {"symbols": ["k", "a"], "edges": [{"time": "0.1", "by": "user"}]},
    {"symbols": ["k", "a"], "edges": [{"time": 0.1, "by": "even"}]},
    {"symbols": [], "edges": []}, "x", None])
def test_broken_records_are_left_out_with_a_warning(bad):
    w = []
    good = {"symbols": ["k", "a"], "edges": [{"time": 0.1, "by": "user"}]}
    got = PH.from_dict({"bad": bad, "good": good}, w)
    assert list(got) == ["good"] and len(w) == 1
