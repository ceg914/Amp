"""받은 WAV 다듬기 (실험). 모두 합성한 소리다: 여기서 통과해도 실제 VOX Factory 소리에서 나아진다는 뜻은 아니다."""

import json
from dataclasses import replace

import numpy as np
import pytest
import soundfile as sf

from amp.core.errors import AnalysisCancelled, RenderError
from amp.core.model import AnalysisResult, PitchCurve, Project, Score
from amp.core.tempo import TempoMap
from amp.devtools.synth import SR, formant_voice, ref_midi_frames
from amp.export import single as S
from amp.export import vox_align as A
from amp.export import vox_wav as W
from amp.export.files import write_single
from tests.conftest import note

# 노래 시각의 가락: 두 절(사이에 5초 쉼). 0.03초쯤 빈 자리는 무성 자음
SONG = [(1.03, 1.42, 61), (1.42, 1.93, 66), (1.96, 2.38, 63), (2.38, 3.51, 70), (3.55, 3.97, 65), (3.97, 4.95, 60),
        (10.02, 10.44, 62), (10.44, 10.91, 66), (10.94, 11.47, 69), (11.47, 12.61, 72), (12.61, 13.02, 69), (13.05, 14.2, 65)]
TOTAL = 16.0


def voice(melody, duration=TOTAL, late=0.0):
    """음표마다 목소리. 음 사이는 60ms로 미끄러진다."""
    t = np.arange(int(duration * SR)) / SR
    m = np.full(len(t), np.nan)
    env = np.zeros(len(t))
    for a, b, k in melody:
        w = (t >= a + late) & (t < b + late)
        m[w] = k
        env[w] = np.clip(np.minimum(t[w] - a - late, b + late - t[w]) / 0.012, 0, 1)
    for (_a, b, k0), (a, _b, k1) in zip(melody, melody[1:]):
        if a - b < 1e-6:
            w = abs(t - a - late) < 0.03
            m[w] = k0 + (k1 - k0) * (0.5 + 0.5 * np.sin(np.pi * (t[w] - a - late) / 0.06))
            env[w] = 1
    y = formant_voice(np.where(np.isfinite(m), 440 * 2 ** ((np.nan_to_num(m) - 69) / 12), 0), SR)
    return 0.4 * y / np.max(np.abs(y)) * env


def curve_of(melody=SONG, bpm=120.0, extra=()):
    m = ref_midi_frames(melody, TOTAL)
    f = 440 * 2 ** ((m - 69) / 12)
    notes = tuple(note(f"n{i}", a, b, k) for i, (a, b, k) in enumerate(melody))
    return Project(analysis=AnalysisResult(TOTAL, TempoMap.constant(bpm, *extra), notes, pitch_curve=PitchCurve(0.0, 100.0, f, np.where(np.isfinite(f), 0.9, 0.0))))


def project(**kw):
    p = curve_of(**kw)
    return replace(p, score=Score(p.analysis.tempo, p.analysis.notes))


def score_of(melody, up=0):
    return [A.Note(a, b, k - up, "") for a, b, k in melody]


def semis(m, a, b):
    return float(np.nanmedian(m[int((a + 0.4 * (b - a)) / W.H):int((a + 0.8 * (b - a)) / W.H)]))


@pytest.fixture(scope="module")
def song_curve():
    return W.curve_of(curve_of().analysis.pitch_curve)


def test_lowered_score_comes_back_up_in_the_song_time(song_curve):
    """4반음 낮추고 박자를 흔든 악보로 부른 소리가 노래의 높이와 시각으로 돌아온다."""
    rng = np.random.default_rng(1)
    cuts = sorted({x for a, b, _k in SONG for x in (a, b)})
    slip = {c: c + rng.uniform(-0.045, 0.045) for c in cuts}
    for a, b in ((1.93, 1.96), (3.51, 3.55), (10.91, 10.94), (13.02, 13.05)):  # 자음의 길이는 그대로
        slip[b] = slip[a] + b - a
    sung = [(slip[a], slip[b], k - 4) for a, b, k in SONG]
    got = W.polish(voice(sung), SR, score_of(sung), score_of(SONG), song_curve)
    rep = got.report
    assert rep.up == 4 and rep.paired == len(SONG) and not rep.silent and not rep.off_pitch and not rep.moved
    m = W.pitch_of(got.samples, got.sample_rate)
    assert max(abs(semis(m, a, b) - k) for a, b, k in SONG) < 0.12
    early = []
    for (_a, b, k0), (a, _b, k1) in zip(SONG, SONG[1:]):
        if a == b and abs(k1 - k0) >= 2:
            before, after = A.crossing(m, a, k0, k1), A.crossing(song_curve, a, k0, k1)
            early.append(abs(before - after))
    assert len(early) >= 5 and max(early) < 0.02  # 옮기기 전에는 45ms까지 어긋났다
    assert np.max(np.abs(got.samples)) <= 0.971 and rep.clicks == []


def test_keeping_the_score_time_when_asked(song_curve):
    """박자를 맞추지 않으면 악보의 시각이 남고 음높이만 노래를 따른다."""
    sung = [(a + 0.04, b + 0.04, k) for a, b, k in SONG]
    sung[1] = (sung[1][0] + 0.05, sung[1][1], sung[1][2])
    sung[0] = (sung[0][0], sung[1][0], sung[0][2])
    got = W.polish(voice(sung), SR, score_of(sung), score_of(SONG), song_curve, follow=False)
    m = W.pitch_of(got.samples, got.sample_rate)
    assert got.report.shifts == []
    assert abs(A.crossing(m, sung[1][0], SONG[0][2], SONG[1][2]) - sung[1][0]) < 0.045  # 소리가 악보보다 늦는 몫(LATE)을 당긴다
    assert max(abs(semis(m, a, b) - k) for a, b, k in sung) < 0.12


def test_misplaced_verse_goes_back_and_a_silent_note_stays_silent(song_curve):
    """VOX가 뒤쪽 절을 5초 이르게 놓은 WAV. 비어 있는 음은 지어내지 않고 알린다."""
    away = [(a - 5.0 if a > 9 else a, b - 5.0 if b > 9 else b, k) for a, b, k in SONG]
    y = voice(away[:6]) + voice([n for n in away[6:] if n[0] != away[9][0]])
    got = W.polish(y, SR, score_of(SONG), score_of(SONG), song_curve)
    rep = got.report
    assert [round(b.moved, 1) for b in rep.moved] == [-5.0] and rep.moved[0].start == SONG[6][0]
    assert [round(t, 1) for t, _x in rep.silent] == [round(SONG[9][0], 1)]
    a, b, _k = SONG[9]
    x = got.samples[int((a + 0.1) * SR):int((b - 0.1) * SR)]
    assert np.sqrt(np.mean(x ** 2)) < 0.02
    m = W.pitch_of(got.samples, got.sample_rate)
    assert max(abs(semis(m, a, b) - k) for a, b, k in SONG[10:]) < 0.12
    text = "\n".join(rep.lines())
    assert "초 이른 자리" in text and "다시 생성" in text


def test_a_repeated_verse_is_not_copied_into_an_empty_place():
    """같은 가락의 2절이 비었으면 1절의 소리를 가져다 채우지 않는다."""
    verse = SONG[:6]
    twice = verse + [(a + 9, b + 9, k) for a, b, k in verse]
    curve = W.curve_of(curve_of(twice).analysis.pitch_curve)
    got = W.polish(voice(verse), SR, score_of(twice), score_of(twice), curve)
    assert len(got.report.silent) == 6 and got.report.moved == []
    assert np.max(np.abs(got.samples[int(9.5 * SR):])) < 0.01


def test_wrong_score_or_wrong_wav_is_refused(song_curve):
    other = [(a * 0.71 + 0.3, b * 0.71 + 0.3, k + (7 * i) % 5) for i, (a, b, k) in enumerate(SONG)]
    with pytest.raises(RenderError, match="프로젝트와 맞지 않습니다"):
        W.polish(voice(SONG), SR, score_of(other), score_of(SONG), song_curve)
    with pytest.raises(RenderError, match="고른 악보와 맞지 않습니다"):
        W.polish(voice([(a, b, 58) for a, b, _k in SONG]), SR, score_of(SONG), score_of(SONG), song_curve)
    with pytest.raises(RenderError):
        W.polish(np.zeros(SR * 5), SR, score_of(SONG), score_of(SONG), song_curve)


def test_file_round_trip_with_the_first_beat_on_a_bar_line(tmp_path):
    """앱이 만든 악보(첫 박을 마디선에 두어 노래보다 밀림)로 부른 WAV가 음원 0초 기준으로 돌아온다. 받은 WAV와 프로젝트는 그대로다."""
    p = project(bpm=100.0, extra=(0.31,))
    path = str(tmp_path / "score.ufdata")
    files = S.build("ufdata", p, W.score_options(4), "시험")
    write_single(files, path)
    doc = json.load(open(path, encoding="utf-8"))
    assert doc["project"]["tracks"][0]["pitch"] is None
    score = A.read_score(path)
    late = score[0].start - SONG[0][0]
    assert late > 0.5  # 첫 박 앞에 마디만큼 여유가 생긴다
    assert [n.pitch for n in score] == [k - 4 for *_t, k in SONG]
    y = voice([(n.start, n.end, n.pitch) for n in score], TOTAL + late + 1)
    wav, out = str(tmp_path / "받은 소리.wav"), str(tmp_path / "다듬음.wav")
    sf.write(wav, np.stack([y, y], 1), SR, subtype="PCM_16")
    before, notes = open(wav, "rb").read(), [(n.id, n.start, n.end, n.pitch) for n in p.score.notes()]
    said = []
    rep = W.run(p, wav, path, out, progress=lambda f, t: said.append(f))
    assert rep.up == 4 and abs(rep.offset - late) < 0.002
    assert said == sorted(said) and 0 <= said[0] and said[-1] <= 1
    x, sr = sf.read(out)
    m = W.pitch_of(x, sr)
    assert max(abs(semis(m, a, b) - k) for a, b, k in SONG) < 0.12
    assert abs(A.crossing(m, 1.42, SONG[0][2], SONG[1][2]) - 1.42) < 0.02
    assert open(wav, "rb").read() == before and [(n.id, n.start, n.end, n.pitch) for n in p.score.notes()] == notes
    with pytest.raises(RenderError, match="위에는 저장하지 않습니다"):
        W.run(p, wav, path, wav)
    assert open(wav, "rb").read() == before


def test_cancel_writes_nothing(tmp_path):
    p = project()
    path, wav, out = (str(tmp_path / n) for n in ("s.ufdata", "v.wav", "o.wav"))
    write_single(S.build("ufdata", p, W.score_options(0), "시험"), path)
    sf.write(wav, voice(SONG), SR)
    calls = [0]

    def check():
        calls[0] += 1
        if calls[0] > 4:
            raise AnalysisCancelled

    with pytest.raises(AnalysisCancelled):
        W.run(p, wav, path, out, check=check)
    assert sorted(x.name for x in tmp_path.iterdir()) == ["s.ufdata", "v.wav"]


def test_read_score_follows_tempo_changes_and_refuses_what_it_cannot_use(tmp_path):
    def write(tracks, tempos=((0, 120.0), (960, 60.0))):
        f = tmp_path / "x.ufdata"
        f.write_text(json.dumps({"formatVersion": 1, "project": {"tempos": [{"tickPosition": t, "bpm": b} for t, b in tempos],
                     "tracks": [{"notes": [{"key": k, "tickOn": a, "tickOff": b, "lyric": x} for a, b, k, x in t]} for t in tracks]}}), encoding="utf-8")
        return f

    ns = A.read_score(write([[(480, 960, 60, "가"), (960, 1440, 62, "-"), (1440, 1920, 64, "나")]]))
    assert [(round(n.start, 6), round(n.end, 6)) for n in ns] == [(0.5, 1.0), (1.0, 2.0), (2.0, 3.0)]
    assert [n.carry for n in ns] == [False, True, False]
    assert not any(n.carry for n in A.read_score(write([[(0, 480, 60, ""), (480, 960, 62, "")]])))  # 가사가 아예 없으면 음표마다 음절
    with pytest.raises(RenderError, match="하나인"):
        A.read_score(write([[(0, 480, 60, "가")], [(0, 480, 64, "나")]]))
    with pytest.raises(RenderError, match="음표가 없습니다"):
        A.read_score(write([[]]))
    (tmp_path / "bad.ufdata").write_text("{", encoding="utf-8")
    with pytest.raises(RenderError, match="읽을 수 없습니다"):
        A.read_score(tmp_path / "bad.ufdata")


def test_pairs_keep_order_when_syllables_are_missing_or_closer_than_the_slip():
    ref = [A.Note(t, t + 0.15, 60 + i % 3, x) for i, (t, x) in enumerate(zip((1.0, 1.17, 1.34, 1.5, 2.4), "가나다라마"))]
    score = [A.Note(n.start - 0.1, n.end - 0.1, n.pitch, n.lyric) for i, n in enumerate(ref) if i != 2]
    assert A.pair(score, ref, A.Fit(0.0, 0, 1.0)) == [(0, 0), (1, 1), (2, 3), (3, 4)]


def test_a_late_pitch_change_does_not_drag_the_syllable(song_curve):
    """음절은 제때 부르고 음높이만 130ms 늦게 바꾼 소리. 높이는 뒤에서 맞추므로 소리는 옮기지 않는다. 30ms 늦은 것은 함께 옮긴다."""
    notes = score_of(SONG)
    pairs, fit = [(i, i) for i in range(len(notes))], A.Fit(0.0, 0, 1.0)
    for slip, kind, move in ((0.13, "note", 0.0), (0.03, "change", -0.03)):
        m = np.roll(song_curve, round(A.LATE / W.H))
        i = round((SONG[1][0] + A.LATE) / W.H)
        m[i - 6:i + 40] = np.where(np.arange(-6, 40) * W.H < slip, SONG[0][2], SONG[1][2])
        got = A.shifts(notes, notes, pairs, fit, m, song_curve)[1]
        assert got.kind == kind and abs(got.move - move) < 0.012


def test_a_curve_that_misses_the_onset_does_not_drag_the_consonant(song_curve):
    """피치 곡선이 음절의 첫머리 130ms를 놓쳤다. 가수가 늦게 들어온 것으로 읽고 소리를 옮기면 자음이 앞 음에 묻힌다."""
    notes = score_of(SONG)
    pairs, fit = [(i, i) for i in range(len(notes))], A.Fit(0.0, 0, 1.0)
    # 앞이 비어 있는 음: 목소리가 다시 시작하는 때로 잰다
    k = next(i for i in range(2, len(SONG)) if SONG[i][0] - SONG[i - 1][1] > 0.02 and SONG[i][0] < 9)
    m = np.roll(song_curve, round(A.LATE / W.H))
    for lost, kind, move in ((0.13, "note", 0.0), (0.04, "restart", 0.04 - A.RESTART_LATE_S)):
        curve = song_curve.copy()
        a = round(SONG[k][0] / W.H)
        curve[a - 12:a + round(lost / W.H)] = np.nan
        got = A.shifts(notes, notes, pairs, fit, m, curve)[k]
        assert got.kind == kind and abs(got.move - move) < 0.012


@pytest.mark.parametrize(("lyric", "kept"), [("움", True), ("우", False)])
def test_a_soft_ending_keeps_the_humming_final_consonant(lyric, kept):
    """모음 뒤에 9dB 작고 어두운 받침 소리가 0.08초 있다. 여리게 끝내도 받침이 있는 음절에서는 그 소리가 남는다."""
    t = np.arange(int(1.5 * SR)) / SR
    low, high = np.sin(2 * np.pi * 220 * t), np.sin(2 * np.pi * 1320 * t)  # 받침에는 높은 배음이 없다
    hum = np.clip((t - 0.92) / 0.01, 0, 1)
    env = np.clip(np.minimum(t - 0.2, 1.0 - t) / 0.005, 0, 1)
    y = 0.3 * env * 10 ** (-9 * hum / 20) * (low + (1 - hum) * high)
    sung = np.full(int(1.5 / W.H) + 1, 57.0)
    assert W.soften_ends(y, SR, [A.Note(0.2, 1.0, 57, lyric)], [lyric], [(0.2, 1.0)], sung, set()) == 1
    x = y[int(0.95 * SR):int(0.99 * SR)] * np.hanning(int(0.99 * SR) - int(0.95 * SR))
    power = abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / SR)
    bright = 10 * np.log10(power[abs(f - 1320) < 80].sum() / power[abs(f - 220) < 80].sum())
    assert (bright < -20) == kept
    assert np.sqrt(np.mean(y[int(1.25 * SR):] ** 2)) < 0.01  # 끝은 조용해진다


def test_settle_keeps_slow_bends_and_steady_vibrato_but_not_lone_spikes():
    t = np.arange(300) * W.H
    bend = 0.15 * np.sin(2 * np.pi * 0.5 * t)
    vib = 0.3 * np.sin(2 * np.pi * 5.5 * t)
    spike = np.where(abs(t - 0.75) < 0.03, 0.6, 0.0)
    assert np.max(abs(A.settle(bend, 1.5) - bend)) < 0.05
    v = A.settle(vib, 1.5)[150:-40]
    assert 0.06 < np.max(np.abs(v)) <= 0.13
    assert np.max(np.abs(A.settle(spike, 1.5))) < 0.06


def test_lowering_is_suggested_only_for_high_songs():
    n = lambda k, d=0.5: note("x", 0.0, d, k)  # noqa: E731
    assert A.lower_by([n(60), n(75)]) == 4 and A.lower_by([n(60), n(71)]) == 0
    assert A.lower_by([n(60), n(82)]) == A.LOWER_MAX and A.lower_by([n(60, 9.0), n(80, 0.05)]) == 0 and A.lower_by([]) == 0
    o = W.score_options(4)
    assert o.transpose == -4 and o.pitch == "none" and o.sing_as == "reading" and o.synth.join == "short" and o.synth.grid_beats == 0
