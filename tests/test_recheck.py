"""되풀이해 부른 구절의 누락과 창의 경계 (v0.8.1, T112), 정상 음절의 오경보 (T110). 실제 가중치 없이 돈다. 실제 모델로 잰 값은 docs/eval_v085/repeats.md와 warnings.md에 있다."""

from dataclasses import replace

import numpy as np
import pytest

from amp.engine.harmony import align_risk as AR
from amp.engine.harmony import voice_lyrics as VLY
from amp.lyrics import budget as BG
from amp.lyrics import ctc, recheck

from .test_line_check import emissions
from .test_lyrics_budget import Clock, listen, song, tiny  # noqa: F401

DT = recheck.DT


def heard(seconds, *spans):
    a = np.zeros(round(seconds / DT), dtype=bool)
    for x, y in spans:
        a[round(x / DT):round(y / DT)] = True
    return a


def line(start, end, text, words=True, **k):
    n = max(1, len(text))
    w = [{"text": c, "start": start + (end - start) * i / n, "end": start + (end - start) * (i + 1) / n} for i, c in enumerate(text)]
    return {"start": start, "end": end, "text": text, **({"words": w} if words else {}), **k}


PHRASES = [(k * 5.0 + 0.5, k * 5.0 + 4.0) for k in range(8)]  # 40초에 같은 소절 여덟 번
bad = lambda s: bool(s.get("bad"))  # noqa: E731


def test_t112_a_squashed_repeat_is_heard_again_in_short_windows():
    """여덟 번 부른 소절을 하나로 적은 결과: v0.8.0의 '빈 구간'에는 걸리지 않지만 여기서는 전체를 짧은 창으로 다시 듣는다. 쉼에서만 끊고, 창끼리 겹치지 않는다."""
    from amp.lyrics.asr import find_gaps

    active = heard(40, *PHRASES)
    flat = line(0.5, 39.0, "きみをみてた")
    assert find_gaps(active, [flat]) == []
    spots = recheck.places(active, [flat])
    assert len(spots) == 8 or (spots[0][0] < 1 and spots[-1][1] > 38)
    ws = recheck.windows(active, spots)
    assert len(ws) == 8 and all(b - a <= recheck.WINDOW_S for a, b in ws)
    assert all(b1 <= a2 for (_a1, b1), (a2, _b2) in zip(ws, ws[1:]))
    for a, b in PHRASES:
        assert sum(x <= a and b <= y for x, y in ws) == 1  # 소절마다 창 하나가 온전히 덮는다
    again = [line(a, b, "きみをみてた") for a, b in PHRASES]
    out, n = recheck.choose([flat], again, active, bad)
    assert n == 8 and [round(s["start"], 1) for s in out] == [round(a, 1) for a, _ in PHRASES]  # 부른 만큼만


def test_t112_unsung_repeats_are_never_made_up():
    """다시 들어 나온 것만 넣는다. 부른 횟수를 짐작해 늘리지 않고, 길게 끈 음절은 그대로 둔다."""
    active = heard(40, *PHRASES)
    flat = line(0.5, 39.0, "きみをみてた")
    out, n = recheck.choose([flat], [], active, bad)
    assert out == [flat] and n == 0
    out, n = recheck.choose([flat], [line(0.5, 4.0, "きみをみてた")], active, bad)  # 다시 들어도 같은 만큼만 들렸다
    assert out == [flat] and n == 0
    out, _ = recheck.choose([flat], [line(a, b, "ごしちょう", bad=True) for a, b in PHRASES], active, bad)  # 믿지 못할 결과
    assert out == [flat]
    held = heard(12, (1.0, 11.0))  # 한 음절을 10초 끈 멜리스마
    long = line(1.0, 11.0, "あ")
    assert recheck.choose([line(0.2, 3.0, "きみをみてたあ")], [line(2.8, 11.0, "ああああああああ")], held, bad)[0] == [line(0.2, 3.0, "きみをみてたあ")]
    assert all(recheck.held(x) for x in ("아아아", "ああああ", "Oh oh oh")) and not any(recheck.held(x) for x in ("라라라", "あ", "ああきみ", "Oh my", "안안안", ""))
    assert recheck.choose([long], [line(1.0, 11.0, "あ")], held, bad)[0] == [long]


def test_t112_good_lines_stay_and_the_same_words_at_another_time_are_kept():
    """앞에서 제대로 들은 줄은 바꾸지 않는다. 같은 말이라도 시각이 다르면 둘 다 남고, 같은 때에 두 번 나온 것만 하나로 줄인다."""
    active = heard(20, (1, 4), (6, 9), (11, 14))
    a, c = line(1, 4, "사랑한다말해줘"), line(11, 14, "사랑한다말해줘")
    out, n = recheck.choose([a, c], [line(1.1, 3.9, "사랑하다말했죠"), line(6, 9, "사랑한다말해줘")], active, bad)
    assert [(s["start"], s["text"]) for s in out] == [(1, a["text"]), (6, a["text"]), (11, a["text"])] and n == 1
    seg = lambda x, y, t: {"start": x, "end": y, "text": t, "words": [{"text": t, "start": x, "end": y, "probability": 0.9}]}  # noqa: E731
    kept, twice = VLY.clean_words([seg(28.0, 30.1, "사랑해"), seg(28.1, 30.0, "사랑해"), seg(31.0, 33.0, "사랑해")])
    assert len(twice) == 1 and [w["start"] for s in kept for w in s["words"]] == [28.0, 31.0]


def test_t112_a_line_across_thirty_seconds_is_one_line():
    """30초 창의 경계에 걸친 소절도 소리로 끊은 창 하나에 들어간다."""
    active = heard(40, (1, 4), (28.2, 31.8), (35, 38))
    spots = recheck.places(active, [line(1, 4, "사랑한다말해줘"), line(35, 38, "사랑한다말해줘")])
    ws = recheck.windows(active, spots)
    assert len(ws) == 1 and ws[0][0] <= 28.2 and ws[0][1] >= 31.8


def test_t112_wordless_sound_is_not_asked_twice():
    """다시 들어도 말이 나오지 않은 자리(허밍·숨)는 되풀이해 듣지 않는다. 말이 나온 자리의 곁만 한 번 더 듣는다."""
    active = heard(40, (1, 7), (20, 26))
    first = [line(20, 21.5, "나나나", second_pass=True)]
    assert recheck.rest(active, []) == []
    spots = recheck.rest(active, first)
    assert spots and all(a > 15 for a, _b, _f in spots)


@pytest.fixture
def scripted(monkeypatch):
    """적어 둔 대답을 차례로 내는 인식 모델."""
    pytest.importorskip("whisper")
    torch = pytest.importorskip("torch")
    from whisper.model import ModelDimensions, Whisper

    from amp.lyrics import asr

    def go(y, answers, **budget):
        torch.manual_seed(0)
        m = Whisper(ModelDimensions(80, 1500, 16, 2, 1, 51865, 48, 16, 2, 1)).eval()
        asked = []

        def transcribe(audio, clip_timestamps=None, **_k):
            asked.append(clip_timestamps)
            i = len(asked) - 1
            segs = answers[i] if i < len(answers) else []
            return {"language": "ja", "text": "", "segments": [{**s, "avg_logprob": -0.3, "no_speech_prob": 0.1, "compression_ratio": 1.0, "temperature": 0.0,
                                                               "words": [{"word": w["text"], "start": w["start"], "end": w["end"], "probability": 0.9} for w in s["words"]]} for s in segs]}

        m.transcribe = transcribe
        monkeypatch.setattr(asr, "model_downloaded", lambda n, r: True)
        monkeypatch.setattr(asr, "load_model", lambda *a, **k: m)
        got = asr.transcribe(y, model_name="turbo", language="ja", device="cpu", download_root=".", report=lambda f, m: None, options={"gap_fill": True}, budget=replace(BG.DEFAULT, **budget))
        return got, asked

    return go


def tone(seconds, *spans):
    t = np.arange(int(16000 * seconds)) / 16000
    y = 0.3 * np.sin(2 * np.pi * 220 * t)
    on = np.zeros(len(t))
    for a, b in spans:
        on[int(16000 * a):int(16000 * b)] = 1
    return (y * on).astype(np.float32)


def test_t112_the_whole_path_hears_again_at_most_twice(scripted):
    y, flat = tone(40, *PHRASES), line(0.5, 39.0, "きみをみてた")
    some = [line(a, b, "きみをみてた") for a, b in PHRASES[:6]]
    got, asked = scripted(y, [[flat], some, [line(*PHRASES[6], "きみをみてた"), line(*PHRASES[7], "きみをみてた")]], thin=True)
    assert len(asked) == 3 and asked[0] is None and all(asked[1:])  # 처음 한 번, 다시 듣기는 많아야 두 번
    assert len(got["segments"]) == 8 and got["stats"]["rechecked"] == 8
    got, asked = scripted(y, [[flat], []], thin=True)
    assert len(asked) == 2 and [s["text"] for s in got["segments"]] == [flat["text"]]  # 다시 들어 나온 것이 없으면 처음 것을 둔다
    got, asked = scripted(y, [[flat]], thin=False)
    assert len(asked) == 1 and "rechecked" not in got["stats"]  # v0.8.0의 방식


def test_t112_what_was_probably_left_out_is_told_even_without_hearing_again(scripted):
    """기본 설정에서는 다시 듣지 않는다. 대신 소리에 견줘 글자가 너무 적은 자리를 적어 둔다. 소절마다 적힌 노래와 짧은 추임새에서는 알리지 않는다."""
    y, flat = tone(40, *PHRASES), line(0.5, 39.0, "きみをみてた")
    got, asked = scripted(y, [[flat]], thin=False)
    (span,) = got["stats"]["sparse"]
    assert len(asked) == 1 and span[0] < 5 and span[1] > 38 and [s["text"] for s in got["segments"]] == [flat["text"]]  # 글자를 더하지 않는다
    got, _ = scripted(y, [[line(a, b, "きみをみてた") for a, b in PHRASES]], thin=False)
    assert got["stats"]["sparse"] == []
    assert recheck.left(heard(20, (1, 5), (8, 10)), [line(1, 5, "きみをみてた")]) == []  # 2초짜리 허밍 하나


def test_t112_the_note_does_not_unpick_lines():
    """알림은 들어 볼 자리로만 적는다. 줄의 처음 선택을 바꾸지 않는다."""
    from types import SimpleNamespace as N

    from amp.engine.harmony import lyric_plan as LP
    from amp.engine.harmony import voice_evidence as VE

    rec = N(settings={"stats": {"sparse": [[0.5, 39.0]]}})
    assert VLY.sparse(rec, lambda t: t + 10, 12.0, 60.0) == [(12.0, 49.0)] and VLY.sparse(N(settings=None), float, 0, 9) == []
    d = N(reasons=({"kind": "sparse", "level": VE.CHECK, "start": 12.0, "end": 49.0, "text": "", "why": "적힌 글자가 너무 적습니다"},))
    assert LP._reasons(d, 12.0, 49.0) == ((), False) and LP.spots(d) == [(12.0, 49.0, "적힌 글자가 너무 적습니다")]


def test_t112_the_cache_tells_the_two_ways_apart():
    assert BG.with_total(0, None, True).thin and not BG.with_total(0, None, False).thin and BG.with_total(3).thin == BG.DEFAULT.thin
    on, off = replace(BG.DEFAULT, thin=True), replace(BG.DEFAULT, thin=False)
    assert on.key() != off.key() and "thin" not in off.key()  # 끈 때의 열쇠는 v0.8.0과 같다: 옛 결과를 다시 쓴다


@pytest.mark.parametrize("same", [False, True])
def test_t110_well_placed_syllables_are_not_warned(same):
    """또렷한 노래 40음절: 제자리에 놓은 음절은 스물에 하나도 짚지 않는다. 같은 말을 다섯 번 되풀이한 후렴도 그렇다. 하나만 두 음절 뒤로 옮기면 그 자리는 짚는다 (T110)."""
    n, rng = 40, np.random.default_rng(3)
    token = [k % 8 if same else k for k in range(n)]
    at = [(token[k], 10 + 15 * k, float(rng.uniform(0.75, 0.97))) for k in range(n)]
    lp = emissions(at, 10 + 15 * n + 20, max(token) + 1)
    units = [ctc.Unit(f"s{k}", (token[k] + 1,)) for k in range(n)]
    put = lambda off: [ctc.UnitResult(f"s{k}", (t + int(rng.integers(-1, 2))) * 0.02 + off.get(k, 0.0), t * 0.02 + 0.1 + off.get(k, 0.0), 0.9, "model", "inferred", t * 0.02 + 0.1 + off.get(k, 0.0)) for k, (_c, t, _p) in enumerate(at)]  # noqa: E731

    def warned(rows):
        got = ctc.cross_check(lp, units, rows, dt=0.02, star=lp.shape[1] - 1)
        return {k for k, v in AR.judge([AR.Syl(r.syllable_id, "가", 0, r.start, r.end) for r in rows], got, lambda t: t, None).items() if v[0] == AR.RISK}

    assert len(warned(put({}))) <= n // 20
    assert "s20" in warned(put({20: 0.2}))


def test_t126_hearing_again_stays_inside_the_same_limits(tiny, monkeypatch):  # noqa: F811
    """새 경로도 성부의 시간 한도 안에서 끝난다. 첫 듣기에서 시간을 다 쓰면 다시 듣지 않고, 듣지 못한 데를 적는다."""
    clock = Clock()
    monkeypatch.setattr(BG.time, "monotonic", clock)
    monkeypatch.setattr(BG.Meter.__init__, "__defaults__", (clock, BG.Meter.__init__.__defaults__[1]))
    slow = lambda: setattr(clock, "t", clock.t + 0.5)  # noqa: E731
    b = BG.Budget(retries=0, total_s=60.0, window_s=1800.0, slow_steps=0, thin=True)
    got, said = listen(tiny, monkeypatch, song(95), b, stall=slow)
    s = got["stats"]["budget"]
    assert s["timed"] and s["unfinished"] and s["elapsed_s"] < 60 + 5 and not any(w["again"] for w in s["log"])
    assert said and max(said) <= max(b.load_s, BG.FIRST_S)
    clock.t = 0.0  # 넉넉한 시간: 다시 들은 창까지 모두 한도 안이고 두 번을 넘지 않는다
    got, _ = listen(tiny, monkeypatch, song(35), replace(BG.DEFAULT, thin=True, retries=1))
    s = got["stats"]["budget"]
    assert not s["timed"] and all(len(w["tries"]) <= 2 for w in s["log"])
