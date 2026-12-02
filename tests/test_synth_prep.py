"""보컬 합성용 정리(VOX Factory 등): 빈틈 메우기, 짧은 조각 합치기, 같은 음절 잇기, 격자 맞춤, 첫 박 마디선 정렬."""

import json
from itertools import pairwise

import mido
import numpy as np
import pytest

from amp.core.model import AnalysisResult, Project, Score
from amp.core.tempo import TempoMap, TempoPoint
from amp.export import formats as F
from amp.export import ufdata as UF
from amp.export.common import TICKS_PER_BEAT, BeatTickMap, ExportNote, ExportOptions
from amp.export.synth_prep import SynthPrep, prepare
from amp.lyrics import ops
from amp.lyrics.model import LyricsState, NoteLink
from tests.conftest import note


def N(i, a, b, p, lyric=None, extend=False):
    return ExportNote(i, a, b, p, lyric, extend)


T120 = TempoMap.constant(120.0)


def spans(ns):
    return [(n.id, round(n.start, 3), round(n.end, 3), n.pitch) for n in ns]


def test_gaps_up_to_limit_are_filled_and_rests_kept():
    ns = [N("a", 1.0, 1.4, 60, "가"), N("b", 1.48, 1.9, 62, "나"), N("c", 2.5, 3.0, 64, "다")]
    out, st = prepare(ns, T120, SynthPrep(legato_gap_s=0.3))
    assert spans(out) == [("a", 1.0, 1.48, 60), ("b", 1.48, 1.9, 62), ("c", 2.5, 3.0, 64)]  # 0.6초 쉼은 그대로
    assert st.gaps_filled == 1 and st.after == 3
    assert ns[0].end == 1.4  # 입력(내보낼 음표 원본)은 바꾸지 않는다
    off, _ = prepare(ns, T120, SynthPrep(legato_gap_s=0.0))
    assert spans(off) == spans(ns)


def test_short_flicker_without_lyric_joins_neighbours_but_lyric_notes_stay():
    # 가(60) 안에서 피치가 61로 잠깐 흔들린 조각 → 가 하나로. '나'는 짧아도 가사가 있어 남긴다
    ns = [N("a", 1.0, 1.3, 60, "가"), N("x", 1.3, 1.36, 61), N("a2", 1.36, 1.8, 60), N("b", 1.8, 1.87, 64, "나"),
          N("c", 1.87, 2.4, 62, "다")]
    out, st = prepare(ns, T120, SynthPrep())
    assert spans(out) == [("a", 1.0, 1.8, 60), ("b", 1.8, 1.87, 64), ("c", 1.87, 2.4, 62)]
    assert st.absorbed == 1 and st.merged == 1
    assert [n.lyric for n in out] == ["가", "나", "다"]


def test_fragment_goes_to_closer_pitch_and_extend_fragment_to_previous_syllable():
    # 가사 정보 없는 조각: 높이가 가까운 쪽(다음 음표 = 꺾어 올리는 시작)에 붙는다
    ns = [N("a", 1.0, 1.5, 55), N("s", 1.5, 1.56, 63), N("b", 1.56, 2.0, 64)]
    out, _ = prepare(ns, T120, SynthPrep())
    assert spans(out) == [("a", 1.0, 1.5, 55), ("b", 1.5, 2.0, 64)]
    # 앞 음절을 이어 부르는 조각은 높이와 상관없이 앞 음표로
    ns = [N("a", 1.0, 1.5, 55, "가"), N("s", 1.5, 1.56, 63, extend=True), N("b", 1.56, 2.0, 64, "나")]
    out, _ = prepare(ns, T120, SynthPrep())
    assert spans(out) == [("a", 1.0, 1.56, 55), ("b", 1.56, 2.0, 64)]
    assert out[1].lyric == "나" and out[1].start == 1.56  # 다음 음절 시작은 그대로
    # 떨어져 있는 짧은 음표는 지우지 않는다
    lone = [N("a", 1.0, 1.5, 60), N("z", 2.5, 2.55, 62), N("b", 3.5, 4.0, 60)]
    assert len(prepare(lone, T120, SynthPrep())[0]) == 3


def test_same_syllable_same_pitch_is_one_note_and_repeated_syllables_stay_split():
    ns = [N("a", 1.0, 1.4, 60, "가"), N("a2", 1.45, 1.9, 60, extend=True), N("b", 1.9, 2.3, 60, "가"),
          N("c", 2.3, 2.6, 62, extend=True)]
    out, st = prepare(ns, T120, SynthPrep())
    assert spans(out) == [("a", 1.0, 1.9, 60), ("b", 1.9, 2.3, 60), ("c", 2.3, 2.6, 62)]
    assert st.merged == 1 and out[2].extend and not out[1].extend


def test_overlaps_and_same_start_become_monophonic():
    ns = [N("a", 1.0, 1.6, 60), N("b", 1.4, 2.0, 62, "나"), N("c", 2.5, 3.0, 67), N("d", 2.5, 2.8, 64, "다")]
    out, st = prepare(ns, T120, SynthPrep(legato_gap_s=0.0))
    assert spans(out) == [("a", 1.0, 1.4, 60), ("b", 1.4, 2.0, 62), ("d", 2.5, 2.8, 64)]  # 같은 시각이면 가사 있는 음
    assert st.overlaps_trimmed == 1 and st.dropped_same_start == 1


def test_grid_snaps_to_song_beats_keeps_legato_and_pushes_collisions():
    tempo = TempoMap.constant(120.0, first_beat=0.13)  # 박 = 0.13 + 0.5k초, 16분음표 = 0.125초
    ns = [N("a", 1.16, 1.58, 60, "가"), N("b", 1.6, 1.7, 62, "나"), N("c", 1.66, 2.3, 64, "다"),
          N("d", 3.0, 3.38, 65, "라")]
    out, st = prepare(ns, tempo, SynthPrep(grid_beats=0.25))
    beats = [(round(tempo.beat_at(n.start), 6), round(tempo.beat_at(n.end), 6)) for n in out]
    assert all(abs(b * 4 - round(b * 4)) < 1e-6 for ab in beats for b in ab)  # 모두 16분음표 격자
    assert beats[0] == (2.0, 3.0) and beats[1][0] == 3.0  # a는 b 시작까지 이어짐 (빈틈 메운 뒤 격자)
    assert beats[1] == (3.0, 3.25) and beats[2][0] == 3.25  # c는 b와 같은 칸 → 한 칸 밀림
    assert all(abs(a[1] - b[0]) < 1e-6 for a, b in pairwise(beats[:3]))
    assert st.pushed == 1 and st.quantized


def test_beat_tick_map_puts_first_beat_on_bar_line():
    tempo = TempoMap((TempoPoint(0.3, 120.0), TempoPoint(4.3, 60.0)), 4)
    tm = BeatTickMap(tempo)
    assert tm.lead_beats == 4
    assert tm.tick(0.3) == 4 * TICKS_PER_BEAT  # 첫 박 = 마디 2 시작
    assert tm.tick(0.0) == round((4 - 0.6) * TICKS_PER_BEAT)
    assert tm.tick(4.3) == 12 * TICKS_PER_BEAT and tm.tick(5.3) == 13 * TICKS_PER_BEAT  # 60BPM 구간
    assert tm.seconds(tm.tick(2.0)) == pytest.approx(2.0, abs=1e-3)
    assert tm.tempo_ticks() == [(0, 120.0), (12 * TICKS_PER_BEAT, 60.0)]
    assert BeatTickMap(TempoMap.constant(100.0)).lead_beats == 0  # 첫 박이 0초면 여유 없음


def _project():
    """첫 박 0.15초·120BPM. 가(60)–흔들림 조각(61)–가 이어짐(60) | 0.1초 빈틈 | 나(62)·나 이어짐(64)."""
    auto = [note("a", 1.0, 1.3, 60), note("x", 1.3, 1.36, 61), note("a2", 1.36, 1.8, 60), note("b", 1.9, 2.4, 62),
            note("c", 2.4, 2.9, 64)]
    tempo = TempoMap.constant(120.0, first_beat=0.15)
    an = AnalysisResult(6.0, tempo, tuple(auto))
    p = Project(analysis=an, score=Score.from_analysis(an))
    st = ops.apply_text(LyricsState(), "가 나")
    ids = [s.id for s in st.text.syllables]
    st = ops.set_times(st, {ids[0]: (1.0, 1.8), ids[1]: (1.9, 2.9)}, source="model")
    links = {ids[0]: ["a", "x", "a2"], ids[1]: ["b", "c"]}
    p.lyrics = LyricsState(st.text, st.alignment.with_links({k: [NoteLink(n, 0.9, "user", True) for n in v]
                                                             for k, v in links.items()}), st.recognition,
                           st.history, st.pronunciation)
    return p


def _midi_notes(path):
    m = mido.MidiFile(str(path))
    out, on, t, lyr = [], {}, 0, {}
    for msg in m.tracks[1]:
        t += msg.time
        if msg.type == "lyrics":
            lyr[t] = msg.text.encode("latin-1").decode("utf-8")
        elif msg.type == "note_on" and msg.velocity:
            on[msg.note] = t
        elif msg.type in ("note_off", "note_on") and msg.note in on:
            a = on.pop(msg.note)
            out.append((a, t, msg.note, lyr.get(a)))
    return sorted(out)


def test_midi_export_with_synth_prep_is_connected_and_on_the_beat_grid(tmp_path):
    p = _project()
    before = [(n.id, n.start, n.end, n.pitch) for n in p.score.notes()]
    plain = tmp_path / "plain.mid"
    F.export_midi(p, str(plain), ExportOptions())
    raw = _midi_notes(plain)
    assert len(raw) == 5 and raw[0][0] == 960  # 이전 동작: 음원 0초 = 0틱, 1.0초 = 960틱
    path = tmp_path / "vox.mid"
    rep = F.export_midi(p, str(path), ExportOptions(synth=SynthPrep(), midi_extend_lyric="-"))
    got = _midi_notes(path)
    # 첫 박(0.15초)이 마디 2 시작(1920틱): 1.0초 = 1.7박 → 1920 + 816
    assert [(a, b, k, ly) for a, b, k, ly in got] == [
        (2736, 3600, 60, "가"), (3600, 4080, 62, "나"), (4080, 4560, 64, "-")]
    assert all(a[1] == b[0] for a, b in pairwise(got))  # 음표가 모두 이어진다
    assert rep.notes == 3 and rep.extended == 1
    text = rep.summary()
    assert "음표 5개 → 3개" in text and "빈틈 1곳" in text and "음원 0초는" in text
    assert [(n.id, n.start, n.end, n.pitch) for n in p.score.notes()] == before  # 프로젝트 음표 그대로
    # 격자 16분음표: 모든 틱이 120의 배수
    F.export_midi(p, str(tmp_path / "grid.mid"), ExportOptions(synth=SynthPrep(grid_beats=0.25)))
    assert all(a % 120 == 0 and b % 120 == 0 for a, b, _k, _l in _midi_notes(tmp_path / "grid.mid"))
    # 마디선 맞춤을 끄면 음원 0초 = 0틱
    F.export_midi(p, str(tmp_path / "nobar.mid"), ExportOptions(synth=SynthPrep(align_bars=False)))
    assert _midi_notes(tmp_path / "nobar.mid")[0][0] == 960


def test_ufdata_export_with_synth_prep(tmp_path):
    p = _project()
    doc, rep = UF.build(p, ExportOptions(synth=SynthPrep()))
    ns = doc["project"]["tracks"][0]["notes"]
    assert [(n["tickOn"], n["tickOff"], n["key"], n["lyric"]) for n in ns] == [
        (2736, 3600, 60, "가"), (3600, 4080, 62, "나"), (4080, 4560, 64, "-")]
    assert doc["project"]["tempos"] == [{"tickPosition": 0, "bpm": 120.0}]
    assert any("음원 0초는" in x for x in rep.info)
    plain, _ = UF.build(p, ExportOptions())
    assert len(plain["project"]["tracks"][0]["notes"]) == 5
    json.dumps(doc, ensure_ascii=False)


def test_prepare_on_realistic_detector_output_removes_short_gaps():
    """자동 채보처럼 음표 사이에 40~120ms 빈틈이 많은 경우: 정리 뒤 0.3초 이하 빈틈이 남지 않는다."""
    rng = np.random.default_rng(3)
    t, ns = 0.5, []
    for i in range(200):
        d = float(rng.uniform(0.12, 0.6))
        gap = float(rng.choice([0.0, rng.uniform(0.04, 0.12), rng.uniform(0.5, 1.0)], p=[0.5, 0.4, 0.1]))
        ns.append(N(f"n{i}", t, t + d, int(rng.integers(55, 72)), "아" if i % 2 == 0 else None))
        t += d + gap
    out, st = prepare(ns, TempoMap.constant(97.0, 0.21), SynthPrep())
    gaps = [b.start - a.end for a, b in pairwise(out)]
    assert not any(1e-6 < g <= 0.3 for g in gaps) and st.gaps_filled > 50
    assert sum(1 for n in out if n.lyric) == 100  # 가사 음표는 하나도 빠지지 않는다
    assert all(b.start >= a.end - 1e-9 for a, b in pairwise(out))
