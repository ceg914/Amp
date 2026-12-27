"""크게 어긋났을 구간만 짧게 잘라 다시 정렬하기 (v0.7.7: T95). 모델 계산은 정해 둔 확률표로 대신한다. 실제 모델의 결과는 docs/eval_v080에 있다."""

from dataclasses import replace

import numpy as np
import pytest

from amp.engine.harmony import align_risk as AR
from amp.engine.harmony import lyric_plan as LP
from amp.engine.harmony import voice_input as VI
from amp.engine.harmony import voice_lyrics as VLY
from amp.lyrics import engine as LE
from amp.lyrics import guard as GD
from amp.lyrics import mms, ops
from amp.lyrics.model import LyricsState
from tests.test_lyrics import FakeRunner
from tests.test_voice_lyrics import START, mapping, options, region, sep  # noqa: F401 - 고정 자료


class TwoEars(FakeRunner):
    """긴 소리에서는 흐린 음절이 두 자리에서 들리고, 짧게 자르면 한 자리에서만 또렷이 들린다."""

    def __init__(self, st, starts, blur, clear=None):
        super().__init__([s.reading for s in st.text.syllables], starts, 10.0)
        self.blur, self.clear, self.args = blur, clear, []  # blur: {순번: (자리, 자리)}

    def __call__(self, command, args, progress=None, token=None, numba=None):
        if command != "emissions":
            return super().__call__(command, args, progress, token, numba)
        self.args.append(dict(args))
        out = super().__call__(command, args, progress, token, numba)
        from pathlib import Path

        f = Path(args["out_dir"], "emissions.npz")
        with np.load(f) as z:
            lp, rest = z["logp"].astype(np.float32), {k: z[k] for k in z.files if k != "logp"}
        dt = mms.HOP / mms.SAMPLE_RATE
        for i, places in self.blur.items():
            quiet = np.full(lp.shape[1], -8.0, np.float32)
            quiet[mms.BLANK], quiet[mms.STAR] = -0.01, 0.0
            lp[int(self.starts[i] / dt):int(self.starts[i] / dt) + len(self.readings[i])] = quiet
            for t in (self.clear[i],) if "clips" in args and self.clear else places:
                for k, ch in enumerate(self.readings[i]):
                    row = lp[int(t / dt) + k]
                    if "clips" in args and self.clear:
                        row[:], row[mms.LABEL_INDEX[ch]], row[mms.STAR] = -8.0, -0.05, 0.0
                    else:
                        row[mms.BLANK] = row[mms.LABEL_INDEX[ch]] = np.log(0.5)
        np.savez(f, logp=lp, **rest)
        return out


@pytest.fixture
def words(region):  # noqa: F811
    return region.with_voice(replace(region.voices[0], lyrics=GD.set_text(LyricsState(), "가나 다라"), notes=()))


def run(words, sep, tmp_path, runner, mode="risk"):  # noqa: F811
    v = words.voices[0]
    return VLY.align(VI.resolve(words, v.voice_id, sep, mapping(words)), v, words, options(tmp_path), mode, engine=LE.LyricsEngine(runner))


def test_t95_only_the_doubtful_syllable_moves_and_the_long_result_is_kept(words, sep, tmp_path):  # noqa: F811
    st = words.voices[0].lyrics
    ids = [s.id for s in st.text.syllables]
    ears = TwoEars(st, [1.0, 2.0, 4.0, 7.0], {2: (3.0, 5.0)}, {2: 5.0})
    before = run(words, sep, tmp_path, ears, "all")
    assert {i for r in before.reasons for i in r.get("ids", ())} == {ids[2]}  # 두 자리가 비슷해 위험으로 짚힌 음절
    placed = words.with_voice(replace(words.voices[0], lyrics=before.lyrics))
    d = run(placed, sep, tmp_path, ears)
    assert ears.calls.count("emissions") == 2 and "asr" not in ears.calls and "clips" in ears.args[1]  # 긴 계산은 다시 하지 않는다
    (a, b), = ears.args[1]["clips"]
    assert 2.0 <= a + 1e-6 and b <= 7.0 + 0.03  # 확실한 이웃 사이만 자른다
    moved = {i["id"]: i for i in d.items}
    assert ids[2] in moved and set(moved) <= {ids[1], ids[2]} and moved[ids[2]]["new"][0] == pytest.approx(START + 5.0, abs=0.04)
    if ids[1] in moved:  # 앞 음절은 늘어진 끝만 바뀐다
        assert moved[ids[1]]["new"][0] == moved[ids[1]]["old"][0]
    assert d.lyrics.text == st.text and any("의심 구간 1곳" in w for w in d.warnings)
    got = LP.apply(LP.make(d, placed), placed, {ids[2]}).voices[0].lyrics.alignment
    assert got.timing(ids[0]) == before.lyrics.alignment.timing(ids[0]) and got.timing(ids[3]) == before.lyrics.alignment.timing(ids[3])
    again = run(placed, sep, tmp_path, ears, "all")  # 긴 소리의 결과는 따로 남아 있어 그대로 다시 쓴다
    assert ears.calls.count("emissions") == 2 and [i["new"] for i in again.items] == [i["new"] for i in before.items]


def test_t95_a_locked_syllable_is_an_anchor_and_never_moves(words, sep, tmp_path):  # noqa: F811
    st = words.voices[0].lyrics
    ids = [s.id for s in st.text.syllables]
    ears = TwoEars(st, [1.0, 2.0, 4.0, 7.0], {2: (3.0, 5.0)}, {2: 5.0})
    placed = GD.lock(ops.set_times(run(words, sep, tmp_path, ears, "all").lyrics, {ids[2]: (START + 3.0, START + 3.3)}), [ids[2]])
    d = run(words.with_voice(replace(words.voices[0], lyrics=placed)), sep, tmp_path, ears)
    assert not d.items and d.lyrics.alignment.timings == placed.alignment.timings


def test_t95_nothing_is_offered_when_listening_again_does_not_help(words, sep, tmp_path):  # noqa: F811
    ears = TwoEars(words.voices[0].lyrics, [1.0, 2.0, 4.0, 7.0], {2: (3.0, 5.0)})
    d = run(words, sep, tmp_path, ears)
    assert not d.items and not d.failed and any("그대로 두었습니다" in w for w in d.warnings)
    clear = FakeRunner([s.reading for s in words.voices[0].lyrics.text.syllables], [1.0, 2.0, 4.0, 7.0], 10.0)
    d = run(words, sep, tmp_path / "b", clear)
    assert not d.items and clear.calls.count("emissions") == 1 and any("어긋난 곳이 없다는 뜻은 아닙니다" in w for w in d.warnings)


def test_groups_stop_at_sure_or_held_syllables():
    rows = [AR.Syl(str(k), str(k), 0, float(k), k + 0.5) for k in range(6)]
    near = {"0": 0.99, "1": 0.8, "2": 0.2, "3": 0.8, "4": 0.95, "5": 0.3}
    check = {k: {"near": v} for k, v in near.items()}
    got = {"2": (AR.RISK, ["x"]), "5": (AR.RISK, ["x"])}
    assert AR.suspects(rows, got, check) == [(1, 4), (5, 6)]
    assert AR.suspects(rows, got, check, frozenset("13")) == [(2, 3), (5, 6)]
    assert AR.suspects(rows, got, check, frozenset("25")) == [] == AR.suspects(rows, {}, check)
    assert AR.improved(["2"], check, {"2": {"near": 0.85}}, {"2"}) and not AR.improved(["2"], check, {"2": {"near": 0.75}}, {"2"})
    assert not AR.improved(["2", "3"], check, {"2": {"near": 0.99}, "3": {"near": 0.99}}, {"2"})  # 하나라도 못 찾으면 쓰지 않는다


def test_splice_replaces_only_the_frames_of_the_clip():
    """자른 구간의 프레임만 바뀌고 시각은 한 프레임도 밀리지 않는다."""
    torch = pytest.importorskip("torch")

    class Model:
        def __call__(self, x):
            n = x.shape[1] // mms.HOP
            level = x[0, :n * mms.HOP].reshape(n, mms.HOP)[:, 0]
            return [level[:, None].repeat(1, len(mms.LABELS))]

    y = np.repeat(np.arange(500, dtype=np.float32), mms.HOP)
    whole = np.full((500, len(mms.LABELS)), -1.0, np.float32)
    got = mms.splice(Model(), y, whole, [(1.0, 2.0), (9.5, 12.0)])
    assert torch and np.all(whole == -1.0)
    want = whole.copy()
    want[50:100], want[475:] = np.arange(50, 100)[:, None], np.arange(475, 500)[:, None]
    np.testing.assert_array_equal(got, want)
