"""30초 경계를 겹쳐 잇는 계산과 저장 (v0.7.5.1: T38, T39, T40, T41). 가중치 없이 돈다."""

import json
from pathlib import Path

import numpy as np
import pytest

from amp.devtools import voice_sep_score as SC
from amp.engine.harmony import joins as J
from amp.engine.harmony import m0tet as M
from amp.engine.harmony import separate as SP
from amp.engine.harmony import vespa as V
from amp.project import separation_store as ST

torch = pytest.importorskip("torch")
from amp.engine.harmony import vespa_model as VM  # noqa: E402
from tests.test_vespa import Echo, make_input, models, noise  # noqa: E402, F401

HOP, RATE, SPAN = V.HOP, V.RATE, VM.SPAN
S2 = J.Setting()
EYE = np.eye(5, 64, dtype=np.float32)


# --- 조각 나누기 ----------------------------------------------------------------------------


@pytest.mark.parametrize("o", [43 * HOP, S2.overlap, 172 * HOP])
def test_windows_cover_everything_and_never_split_again(o):
    for n in (1, SPAN - 1, SPAN, SPAN + 1, SPAN + 512, SPAN + 1024, SPAN + 200_000, 2 * SPAN - o, 2 * SPAN - o + 1, int(65.5 * RATE), int(95 * RATE), int(600.3 * RATE)):
        w = J.windows(n, o)
        assert w[0][0] == 0 and w[-1][1] == n and all(s % HOP == 0 and 0 < e - s <= SPAN for s, e in w)
        assert all(e - s2 >= o for (_s, e), (s2, _e) in zip(w, w[1:])) and all(b[0] > a[0] for a, b in zip(w, w[1:]))
        assert len(w) == 1 or w[-1][1] - w[-1][0] >= J.MIN_LAST - HOP  # 1샘플짜리 꼬리를 따로 돌리지 않는다
        assert all(len(VM.plan(e - s)) == 1 for s, e in w)  # 모델 안에서 30초로 다시 나뉘지 않는다
        assert all(b[1] - a[0] > SPAN for a, b in zip(w, w[1:]))  # 쓸모없는 조각이 없다
    for bad in (0, 100, SPAN):
        with pytest.raises(ValueError):
            J.windows(SPAN * 2, bad)


@pytest.mark.parametrize("sr", [44100, 48000])
@pytest.mark.parametrize("dur", [1.0, 29.0, 29.9, 30.0, 30.1, 58.9, 59.4, 60.0, 65.5, 89.0, 95.0])
def test_context_never_adds_a_piece(sr, dur):
    """앞뒤 문맥 때문에 조각이 늘지 않는다. 30초 이하는 공식 방식과 같은 범위를 읽는다."""
    total = int(200 * sr)
    o = S2.overlap / RATE
    w = M.model_window(total, sr, 40.0, 40.0 + dur, o)
    sel = J.windows(int(np.ceil((w.end - w.start) * RATE / sr)), S2.overlap)
    read = J.windows(int(np.ceil((w.read_end - w.read_start) * RATE / sr)), S2.overlap)
    assert len(read) == len(sel) and w.read_start <= w.start and w.read_end >= w.end and w.start - w.read_start <= sr
    if dur <= 30:
        assert w == M.model_window(total, sr, 40.0, 40.0 + dur)


# --- T38: 같은 파형·무음·발음 시작·반대 위상 ------------------------------------------------


def piece(start, y, f0=None, voicing=None, timbre=EYE):
    T = 1 + y.shape[1] // HOP
    f0 = np.zeros((5, T), np.float32) if f0 is None else f0
    return J.Piece(start, y.astype(np.float32), f0, np.where(f0 > 0, 0.9, 0.05).astype(np.float32) if voicing is None else voicing, timbre)


def pair(song, f0, n=RATE * 8, at=RATE * 5 // HOP * HOP, overlap=S2.overlap):
    """같은 곡(슬롯 다섯 개의 파형과 F0)을 두 조각으로 읽는다."""
    e = at + overlap
    return piece(0, song[:, :e], f0[:, : 1 + e // HOP].copy()), piece(at, song[:, at:n], f0[:, at // HOP: 1 + n // HOP].copy())


def tones(hz, n=RATE * 8, amp=0.1):
    """hz: 슬롯마다 홉 단위의 Hz (0 = 쉼). 배음 여섯 개."""
    F = np.zeros((5, 1 + n // HOP), np.float32)
    Y = np.zeros((5, n), np.float32)
    for i, h in enumerate(hz):
        F[i] = np.broadcast_to(np.asarray(h, dtype=np.float32), F[i].shape)
        x = np.repeat(F[i], HOP)[:n].astype(np.float64)
        ph = 2 * np.pi * np.cumsum(x) / RATE
        Y[i] = amp * (x > 0) * sum(np.sin(k * ph) / k for k in range(1, 7))
    return Y, F


def stitch(a, b, mix, setting=S2):
    s = J.Stitcher(mix, setting)
    s.add(a)
    s.add(b)
    return s.finish(), s


def clicked(x, at):
    return SC.click(x, at, RATE) >= SC.CLICK_RATIO


def test_weights_always_add_up_to_one():
    for w in (1024, 4096, 8192):
        g = J.fade(w)
        assert (np.diff(g) > 0).all() and g[0] < 1e-4 and g[-1] > 1 - 1e-4 and np.allclose(g + g[::-1], 1)


def test_identical_waves_come_out_unchanged():
    Y, F = tones([220.0, 330.0])
    o, s = stitch(*pair(Y, F), Y.sum(0))
    assert o["y"].shape == Y.shape and np.abs(o["y"] - Y).max() < 1e-6 and np.array_equal(o["f0"], F)
    assert s.joins[0]["perm"] == [0, 1, 2, 3, 4] and s.joins[0]["unsure"] == [] and np.array_equal(s.raw[0]["before"], s.raw[0]["after"])


def test_silence_stays_silent_and_is_not_matched_by_waveform():
    Y = np.zeros((5, RATE * 8), np.float32)
    F = np.zeros((5, 1 + RATE * 8 // HOP), np.float32)
    o, s = stitch(*pair(Y, F), Y.sum(0))
    assert not o["y"].any() and set(s.joins[0]["by"]) == {"timbre"} and s.joins[0]["unsure"] == []


def test_an_onset_inside_the_blend_is_neither_muted_nor_doubled():
    """섞는 자리에서 음이 시작하고, 앞 조각은 그 음을 절반만 잡았다. 두 조각의 값 사이에 있고 이음매에서 튀지 않는다."""
    n, at = RATE * 8, RATE * 5 // HOP * HOP
    on = (at + S2.overlap // 2) // HOP
    h = np.zeros(1 + n // HOP, np.float32)
    h[on:] = 330.0
    Y, F = tones([220.0, h])
    a, b = pair(Y, F)
    a.y[1] *= 0.5
    o, s = stitch(a, b, Y.sum(0))
    j = s.joins[0]
    z = slice(j["from"], j["to"])
    lo, hi = np.minimum(0.5 * Y[1, z], Y[1, z]), np.maximum(0.5 * Y[1, z], Y[1, z])
    assert (o["y"][1, z] >= lo - 1e-6).all() and (o["y"][1, z] <= hi + 1e-6).all()
    assert np.abs(o["y"][1, j["to"]:] - Y[1, j["to"]:]).max() < 1e-6
    assert not any(clicked(o["y"][1], k) for k in (j["from"], j["sample"], j["to"]))


def test_opposite_phase_is_not_flipped_and_is_flagged():
    Y, F = tones([220.0, 330.0])
    a, b = pair(Y, F)
    b.y[0] *= -1
    o, s = stitch(a, b, Y.sum(0))
    j = s.joins[0]
    assert np.abs(o["y"][0, j["to"]:] + Y[0, j["to"]:]).max() < 1e-6  # 뒤집힌 그대로 둔다
    assert 0 in j["unsure"] and j["perm"] == [0, 1, 2, 3, 4] and j["wave"][0][0] == 0


# --- T39: 겹친 구간의 교차·유니즌·퇴장·재진입 -------------------------------------------------


def turned(b, p):
    """모델이 슬롯 순서를 다르게 낸 조각. p[i]: 원래 슬롯 i가 놓이는 자리."""
    q = np.argsort(p)
    return J.Piece(b.start, b.y[q], b.f0[q], b.voicing[q], b.timbre[q])


def test_reordered_slots_move_wave_pitch_and_voicing_together():
    Y, F = tones([220.0, 330.0, 440.0])
    a, b = pair(Y, F)
    o, s = stitch(a, turned(b, [2, 0, 1, 4, 3]), Y.sum(0))
    assert s.joins[0]["perm"] == [2, 0, 1, 4, 3] and np.abs(o["y"] - Y).max() < 1e-6 and np.array_equal(o["f0"], F)
    assert np.array_equal(o["voicing"] > 0.5, F > 0) and o["perms"].tolist() == [[0, 1, 2, 3, 4], [2, 0, 1, 4, 3]]


def test_overlap_decides_only_when_the_timbre_cannot():
    Y, F = tones([220.0, 330.0])
    a, b = pair(Y, F)
    same = EYE.copy()
    same[1] = same[0]  # 두 성부의 음색이 같다
    a, b = J.Piece(a.start, a.y, a.f0, a.voicing, same), turned(J.Piece(b.start, b.y, b.f0, b.voicing, same), [1, 0, 2, 3, 4])
    o, s = stitch(a, b, Y.sum(0))
    j = s.joins[0]
    assert j["perm"][:2] == [1, 0] and j["by"][:2] == ["overlap", "overlap"] and j["unsure"] == [] and np.abs(o["y"] - Y).max() < 1e-6


def test_timbre_wins_when_the_two_disagree_and_the_place_is_flagged():
    """모델이 조각 안에서 성부를 바꿔 잡으면 겹친 구간의 파형이 음색과 다른 슬롯을 가리킨다."""
    Y, F = tones([220.0, 330.0])
    a, b = pair(Y, F)
    b = J.Piece(b.start, b.y[[1, 0, 2, 3, 4]], b.f0[[1, 0, 2, 3, 4]], b.voicing, b.timbre)
    _o, s = stitch(a, b, Y.sum(0))
    j = s.joins[0]
    assert j["perm"] == [0, 1, 2, 3, 4] and j["unsure"] == [0, 1]


def test_crossing_voices_follow_the_melody_not_the_height():
    n = RATE * 8
    up, down = np.linspace(200, 400, 1 + n // HOP), np.linspace(400, 200, 1 + n // HOP)
    Y, F = tones([up, down])
    o, s = stitch(*pair(Y, F, at=RATE * 4 // HOP * HOP - S2.overlap // 2 // HOP * HOP), Y.sum(0))
    assert s.joins[0]["perm"][:2] == [0, 1] and np.array_equal(o["f0"], F)


def test_unison_is_not_settled_by_waveform_alone():
    """두 성부가 같은 음을 같은 파형으로 부르면 겹친 구간으로는 가르지 못한다. 음색으로 이은 것을 두고 확인할 자리로 남긴다."""
    Y, F = tones([220.0, 220.0])
    _o, s = stitch(*pair(Y, F), Y.sum(0))
    j = s.joins[0]
    assert j["perm"] == [0, 1, 2, 3, 4] and set(j["by"][:2]) == {"timbre"} and j["unsure"] == [0, 1] and j["margin"][0] < J.MIN_MARGIN


@pytest.mark.parametrize("where", ["before", "after"])
def test_a_voice_that_leaves_or_enters_keeps_its_slot(where):
    n, at = RATE * 8, RATE * 5 // HOP * HOP
    h = np.zeros(1 + n // HOP, np.float32)
    edge = (at + S2.overlap) // HOP + 40 if where == "after" else at // HOP - 40
    h[edge:] = 330.0 if where == "after" else 0.0
    if where == "before":
        h[:edge] = 330.0
    Y, F = tones([220.0, h])
    a, b = pair(Y, F)
    o, s = stitch(a, turned(b, [1, 0, 2, 3, 4]), Y.sum(0))
    assert s.joins[0]["perm"][:2] == [1, 0] and np.array_equal(o["f0"], F) and s.joins[0]["unsure"] == []  # 겹친 구간에서 쉬는 성부는 근거가 없다고만 본다


def test_the_blend_goes_where_the_two_pieces_agree():
    """한 슬롯에 다른 소리를 넣은 조각끼리는 어디서 섞어도 조금은 지워진다. 둘 다 쉬는 자리가 있으면 거기서 섞는다."""
    rng, n, at = np.random.default_rng(5), RATE * 8, RATE * 5 // HOP * HOP
    a, b = piece(0, 0.1 * rng.standard_normal((5, at + S2.overlap))), piece(at, 0.1 * rng.standard_normal((5, n - at)))
    lo, hi = b.start + J.PAD, a.end - J.PAD - S2.mix
    mid, s = J.place(a, b, S2.mix, seek=False), J.place(a, b, S2.mix)
    assert s % HOP == 0 and lo <= s <= hi
    quiet = (hi - HOP) // HOP * HOP
    a.y[:, quiet: quiet + S2.mix] = b.y[:, quiet - at: quiet - at + S2.mix] = 0
    assert quiet != mid and J.place(a, b, S2.mix) == quiet and J.place(a, b, S2.mix, seek=False) == mid
    c = piece(at, np.concatenate([a.y[:, at:], b.y[:, S2.overlap:]], 1))
    assert J.place(a, c, S2.mix) == mid  # 두 조각이 같으면 가운데
    late = a.end - 64 * HOP
    d = piece(late, 0.1 * rng.standard_normal((5, n - late)))  # 겹침이 짧아 고를 자리가 없으면 가운데
    assert J.place(a, d, S2.mix) == J.place(a, d, S2.mix, seek=False)



def test_pitch_is_switched_not_averaged():
    Y, F = tones([220.0])
    a, b = pair(Y, F)
    b.f0[0] = 233.0
    b.voicing[0] = 0.7
    o, s = stitch(a, b, Y.sum(0))
    h = s.joins[0]["sample"] // HOP
    assert set(np.unique(o["f0"][0])) == {np.float32(220.0), np.float32(233.0)} and (o["f0"][0, :h] == 220).all() and (o["f0"][0, h:] == 233).all()
    assert set(np.round(np.unique(o["voicing"][0]), 3)) == {np.float32(0.9), np.float32(0.7)}


# --- T40: 길이와 시간축 ---------------------------------------------------------------------


@pytest.mark.parametrize("n", [VM.SPAN - 1, VM.SPAN, VM.SPAN + 1, VM.SPAN + 512, VM.SPAN + 1024, int(30.1 * 44100), 60 * 44100, int(65.5 * 44100), 60 * 44100 + 1, 60 * 44100 + 1024])
def test_every_sample_is_kept(n):
    y = noise(n)
    net = Echo(turn=True)
    o = VM.separate(net, y, 44100, setting=S2)
    assert o["sources"].shape == (5, n) and np.abs(o["sources"][0] - y).max() < 1e-6 and not o["sources"][1:].any()
    assert o["f0"].shape[1] == len(o["times"]) == 1 + n // HOP and (o["f0"][0] == 220).all() and not o["f0"][1:].any()
    assert max(net.seen) <= VM.SPAN and len(net.seen) == len(J.windows(n, S2.overlap))
    if n <= VM.SPAN:  # 조각 하나면 공식 방식과 완전히 같다
        p = VM.separate(Echo(turn=True), y, 44100)
        assert all(np.array_equal(o[k], p[k]) for k in ("sources", "f0", "voicing", "times")) and o["joins"] == p["joins"] == [] and "raw_joins" not in o


@pytest.mark.parametrize("sr", [48000, 44100])
@pytest.mark.parametrize("dur", [29.9, 30.0, 30.1, 60.0, 65.5])
def test_time_stays_put_after_resampling(sr, dur):
    n = int(round(dur * sr))
    t = np.arange(n) / sr
    y = (0.2 * np.sin(2 * np.pi * 300 * t) * (1 + np.sin(2 * np.pi * 3.1 * t))).astype(np.float32)
    x = VM.separate(Echo(), y, sr, setting=S2)["sources"]
    mid = slice(1000, n - 1000)
    err = [np.square(np.roll(x[0], k)[mid] - y[mid]).mean() for k in (-1, 0, 1)]
    assert x.shape == (5, n) and err[1] * 1000 < min(err[0], err[2])


def test_official_output_is_the_same_with_or_without_the_new_code():
    """설정을 주지 않으면 조각을 겹치지 않고 그대로 이어 붙인다."""
    y = noise(int(65.5 * 44100))
    net = Echo(turn=True)
    o = VM.separate(net, y, 44100)
    assert net.seen == [VM.SPAN, VM.SPAN, len(y) - 2 * VM.SPAN] and np.array_equal(o["sources"][0], y)
    assert [j["sample"] for j in o["joins"]] == [VM.SPAN, 2 * VM.SPAN] and all(set(j) == {"sample", "perm", "cosine", "short"} for j in o["joins"])


# --- T41: 새 경계와 파일 전체 ---------------------------------------------------------------


class Jumpy(Echo):
    """조각마다 첫 슬롯의 크기가 1과 0.3으로 갈린다. 겹치지 않고 이으면 경계에서 튄다."""

    def __call__(self, x):
        k = len(self.seen)
        y, f, v, z = super().__call__(x)
        return y * (1.0 if k % 2 == 0 else 0.3), f, v, z


def spikes(x):
    """파일 전체에서 앞뒤 50ms보다 여섯 배 넘게 튀는 표본 수."""
    d = np.abs(np.diff(x))
    n = 2205
    d = d[: len(d) // n * n].reshape(-1, n)
    return int((d.max(1) > 6 * np.quantile(d, 0.99, axis=1)).sum())


def test_overlap_removes_the_jump_at_every_boundary_and_adds_none():
    t = np.arange(int(95 * RATE)) / RATE
    y = (0.2 * np.cos(2 * np.pi * 110 * t)).astype(np.float32)
    old, new = VM.separate(Jumpy(), y, RATE), VM.separate(Jumpy(), y, RATE, setting=S2)
    hard = [j["sample"] for j in old["joins"]]
    assert all(clicked(old["sources"][0], s) for s in hard) and spikes(old["sources"][0]) == 3
    at = sorted({k for j in new["joins"] for k in (j["from"], j["sample"], j["to"])} | set(hard))
    assert len(new["joins"]) == 3 and not any(clicked(new["sources"][0], s) for s in at) and spikes(new["sources"][0]) == 0


# --- 저장·캐시 -----------------------------------------------------------------------------


def runner(calls=None):
    def run(command, args, progress=None, token=None, numba=None):
        """작업 프로세스와 같은 순서. 모델만 가짜다."""
        from amp.audio.decoder import load_audio

        if calls is not None:
            calls.append(args.get("join"))
        audio = load_audio(args["input"])
        y, sr = audio.mono(), audio.sample_rate
        st = J.setting_of(args["join"]) if args.get("join") else None
        w = M.model_window(len(y), sr, args["start"], args["end"], st.overlap / RATE if st else 0.0)
        out = VM.separate(Echo(turn=True), y[w.read_start:w.read_end], sr, setting=st)
        cut, r, rec = SP.build(out, w, y, sr)
        d = Path(args["out_dir"])
        files, mix = SP.write(d, cut, r, sr, y[w.start:w.end])
        for x, f in zip(rec["slots"], files):
            x.update(f)
        if out.get("raw_joins"):
            rec["join_file"] = SP.write_joins(d, out["raw_joins"])
        (d / SP.WORKER).write_text(json.dumps({"mix": mix, "sample_rate": sr, "frames": cut.shape[1], "window": w.to_dict(), "device": "cpu", "timing": {}, **rec}, allow_nan=False), encoding="utf-8")
    return run


def test_the_method_is_part_of_the_cache_key_only_when_it_matters(tmp_path, models):  # noqa: F811
    inp, mono = make_input(tmp_path, 62.0)
    h, calls = tmp_path / "harmony", []
    run = runner(calls)
    a = SP.run_separation(inp, 0.0, 61.0, h, run, *models)
    assert "join" not in a.meta["key"] and a.meta["key"] == SP.key_of(inp.input_hash, 0.0, 61.0) and SP.method_of(a) == J.OFFICIAL
    b = SP.run_separation(inp, 0.0, 61.0, h, run, *models, method=J.OVERLAP)
    assert b.sid != a.sid and SP.method_of(b) == J.OVERLAP and b.meta["key"]["join"] == S2.record() and calls == [None, S2.record()]
    before = {p.name: p.read_bytes() for p in a.folder.iterdir()}
    assert SP.run_separation(inp, 0.0, 61.0, h, run, "", "", method=J.OVERLAP).sid == b.sid  # 모델이 없어도 보관한 것을 쓴다
    assert SP.run_separation(inp, 0.0, 61.0, h, run, "", "").sid == a.sid and len(calls) == 2
    c = SP.run_separation(inp, 0.0, 20.0, h, run, *models, method=J.OVERLAP)  # 조각 하나면 같은 계산이다
    assert SP.method_of(c) == J.OFFICIAL and SP.run_separation(inp, 0.0, 20.0, h, run, "", "").sid == c.sid and len(calls) == 3
    assert {p.name: p.read_bytes() for p in a.folder.iterdir()} == before  # 예전 결과를 다시 쓰지 않는다
    assert np.abs(b.read(0) - mono[: 61 * 44100]).max() < 1e-6 and b.frames == 61 * 44100


def test_joins_and_the_unblended_pieces_are_kept(tmp_path, models):  # noqa: F811
    inp, mono = make_input(tmp_path, 62.0)
    s = SP.run_separation(inp, 0.0, 61.0, tmp_path / "harmony", runner(), *models, method=J.OVERLAP)
    js = s.meta["joins"]
    assert len(js) == 2 and [d["kind"] for d in s.meta["doubts"]].count(SP.JOIN) == 2 and not any("딱 소리" in d["text"] for d in s.meta["doubts"])
    assert all(j["overlap"][0] <= j["from"] < j["sample"] < j["to"] <= j["overlap"][1] for j in js)
    with np.load(s.folder / s.meta["join_file"]["file"]) as z:
        a, b = z["at"][0]
        assert z["before_0"].shape == z["after_0"].shape == (5, b - a) and np.abs(z["before_0"][0] - mono[a:b]).max() < 1e-6 and np.abs(z["after_0"][0] - mono[a:b]).max() < 1e-6
    assert [x.sid for x in ST.listing(tmp_path / "harmony")] == [s.sid] and (s.folder / SP.JOIN_FILE).stat().st_size == s.meta["join_file"]["bytes"]


def test_unknown_join_settings_are_refused():
    assert J.setting_of(S2.record()) == S2
    with pytest.raises(ValueError):
        J.setting_of({**S2.record(), "version": "9"})
