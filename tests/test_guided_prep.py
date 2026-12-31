"""새 음표 정리 (v0.7.4.2): 음절·발성·보호 구간을 보고 잇고 나눈다. 규칙별 시험과 무작위 불변 조건 시험."""

import copy
from dataclasses import replace
from itertools import pairwise

import numpy as np
import pytest

from amp.core import protect as PT
from amp.core.model import AnalysisResult, Note, PitchCurve, Project, Score
from amp.core.tempo import TempoMap
from amp.export import formats as F
from amp.export import harmony_export as X
from amp.export import ufdata, ustx
from amp.export.common import ExportOptions, pick_notes
from amp.export.guided import Evidence, prepare
from amp.export.synth_prep import (
    FLEXIBLE,
    GUIDED,
    JOIN_LABELS,
    JOIN_OFF,
    JOIN_ONE,
    JOIN_SHORT,
    LENGTH,
    STRICT,
    SynthPrep,
    run,
)
from amp.lyrics import ops
from amp.lyrics.model import LyricsState, MelismaDecision, NoteLink
from tests.export_songs import region, song

T120 = TempoMap.constant(120.0)
G = SynthPrep(method=GUIDED, min_note_s=0.0, legato_gap_s=0.3, other_gap_s=0.06, split_syllables=False, align_bars=False)


def make(notes, syl=(), voiced=(), spans=(), edited=(), curve=True, length=6.0):
    """notes: (id, 시작, 끝, 음높이). syl: (글자, 시작, [음표 id…]). voiced: 음표 밖에서 피치가 이어지는 구간. edited: 고친 음표 id."""
    ns = [Note(i, a, b, p) for i, a, b, p in notes]
    f = np.full(int(length * 100), np.nan, np.float32)
    for n in ns:
        f[round(n.start * 100):round(n.end * 100)] = 440 * 2 ** ((n.pitch - 69) / 12)
    for a, b in voiced:
        f[round(a * 100):round(b * 100)] = 300.0
    pc = PitchCurve(0.0, 100.0, f, np.where(np.isfinite(f), 0.9, 0).astype(np.float32)) if curve else None
    auto = tuple(replace(n, end=n.end + 0.2) if n.id in edited else n for n in ns)
    an = AnalysisResult(duration=length, tempo=T120, notes=auto, pitch_curve=pc, onset_envelope=np.zeros(len(f), np.float32) if curve else None)
    p = Project(analysis=an, score=Score(T120, [replace(n, origin_ids=(n.id,)) for n in ns]))
    if syl:
        st = ops.apply_text(LyricsState(), " ".join(s[0] for s in syl))
        ids = [s.id for s in st.text.syllables]
        st = ops.set_times(st, {i: (s[1], s[1] + 0.2) for i, s in zip(ids, syl) if s[1] is not None}, source="model")
        p.lyrics = replace(st, alignment=st.alignment.with_links({i: [NoteLink(x, 0.9, "user", True) for x in s[2]] for i, s in zip(ids, syl)}))
    if spans:
        p.protect = PT.ProtectState(tuple(spans))
    return p


def prep(p, s=G):
    notes, _w = pick_notes(p, ExportOptions())
    out, st = run(p, notes, s)
    return [(n.id, round(n.start, 3), round(n.end, 3), n.pitch) for n in out], st, out


def kinds(st, group=None):
    return [c.kind for c in st.log if group is None or c.group == group]


# --- 빈틈 ---------------------------------------------------------------------------


def test_same_syllable_with_continuing_voice_is_joined():
    p = make([("a", 1.0, 1.4, 60), ("b", 1.6, 2.0, 62)], [("가", 1.0, ["a", "b"])], voiced=[(1.4, 1.6)])
    assert prep(p)[0] == [("a", 1.0, 1.6, 60), ("b", 1.6, 2.0, 62)]


def test_same_syllable_with_a_break_is_kept_and_reported():
    p = make([("a", 1.0, 1.4, 60), ("b", 1.6, 2.0, 62)], [("가", 1.0, ["a", "b"])])
    out, st, _ = prep(p)
    assert out == [("a", 1.0, 1.4, 60), ("b", 1.6, 2.0, 62)] and kinds(st) == ["kept_broken"]


def test_without_a_curve_only_short_gaps_inside_one_syllable_are_joined():
    base = [("a", 1.0, 1.4, 60), ("b", 1.48, 2.0, 62), ("c", 2.2, 2.5, 64)]
    p = make(base, [("가", 1.0, ["a", "b", "c"])], curve=False)
    out, st, _ = prep(p)
    assert out[0] == ("a", 1.0, 1.48, 60) and out[1] == ("b", 1.48, 2.0, 62) and "kept_unsure" in kinds(st)


def test_different_syllables_are_not_joined_over_a_long_gap_even_when_voiced():
    p = make([("a", 1.0, 1.4, 60), ("b", 1.6, 2.0, 62)], [("가", 1.0, ["a"]), ("나", 1.6, ["b"])], voiced=[(1.4, 1.6)])
    out, st, _ = prep(p)
    assert out[0][2] == 1.4 and kinds(st) == ["kept_unsure"]
    p = make([("a", 1.0, 1.4, 60), ("b", 1.45, 2.0, 62)], [("가", 1.0, ["a"]), ("나", 1.45, ["b"])], voiced=[(1.4, 1.45)])
    assert prep(p)[0][0][2] == 1.45  # 짧고 소리가 이어지면 잇는다
    p = make([("a", 1.0, 1.4, 60), ("b", 1.45, 2.0, 62)], [("가", 1.0, ["a"]), ("나", 1.45, ["b"])])
    assert prep(p)[0][0][2] == 1.4  # 자음 때문에 끊긴 것일 수 있다: 그대로


def test_length_mode_ignores_evidence_but_not_protection():
    p = make([("a", 1.0, 1.4, 60), ("b", 1.6, 2.0, 62), ("c", 2.25, 2.6, 64)], [("가", 1.0, ["a"]), ("나", 1.6, ["b"]), ("다", 2.25, ["c"])],
             spans=[PT.new_span(2.02, 2.2)])
    out, st, _ = prep(p, replace(G, link=LENGTH))
    assert [n[2] for n in out] == [1.6, 2.0, 2.6] and "kept_breath" in kinds(st)


@pytest.mark.parametrize("kind", [PT.BREATH, PT.REST, PT.PHRASE, PT.CUSTOM])
def test_confirmed_span_keeps_the_gap(kind):
    p = make([("a", 1.0, 1.4, 60), ("b", 1.6, 2.0, 60)], [("가", 1.0, ["a", "b"])], voiced=[(1.4, 1.6)], spans=[PT.new_span(1.45, 1.55, kind)])
    out, st, _ = prep(p)
    assert out == [("a", 1.0, 1.4, 60), ("b", 1.6, 2.0, 60)] and f"kept_{kind}" in kinds(st)
    assert prep(p, replace(G, protect_confirmed=False))[0] == [("a", 1.0, 2.0, 60)]


def test_candidates_are_protected_only_when_chosen():
    s = replace(PT.new_span(1.45, 1.55), status=PT.CANDIDATE)
    p = make([("a", 1.0, 1.4, 60), ("b", 1.6, 2.0, 62)], [("가", 1.0, ["a", "b"])], voiced=[(1.4, 1.6)], spans=[s])
    assert prep(p)[0][0][2] == 1.6
    assert prep(p, replace(G, protect_breath=True))[0][0][2] == 1.4


def test_existing_note_over_a_confirmed_breath_is_reported_not_cut():
    p = make([("a", 1.0, 2.0, 60)], spans=[PT.new_span(1.4, 1.6)])
    out, st, _ = prep(p)
    assert out == [("a", 1.0, 2.0, 60)] and kinds(st) == ["conflict_span"]


# --- 합치기·멜리스마 ----------------------------------------------------------------


def test_same_pitch_is_merged_only_when_it_was_not_sung_again():
    notes, syl = [("a", 1.0, 1.4, 60), ("b", 1.4, 2.0, 60)], [("가", 1.0, ["a", "b"])]
    p = make(notes, syl)
    assert prep(p)[0] == [("a", 1.0, 2.0, 60)]
    p.analysis.onset_envelope[140] = 3.0  # 소리가 새로 시작한 자리
    out, st, _ = prep(p)
    assert len(out) == 2 and kinds(st) == ["kept_rearticulation"]
    p = make([("a", 1.0, 1.4, 60), ("b", 1.45, 2.0, 60)], syl)  # 사이가 무성
    assert len(prep(p)[0]) == 2
    p = make(notes, syl, curve=False)  # 근거가 없으면 합치지 않는다
    assert len(prep(p)[0]) == 2 and "kept_unsure" in kinds(prep(p)[1])


def test_confirmed_melisma_and_edited_notes_are_not_merged():
    notes, syl = [("a", 1.0, 1.4, 60), ("b", 1.4, 2.0, 60)], [("가", 1.0, ["a", "b"])]
    p = make(notes, syl)
    sid = p.lyrics.text.syllables[0].id
    p.lyrics = replace(p.lyrics, alignment=replace(p.lyrics.alignment, melisma={sid: MelismaDecision("melisma", ("a", "b"))}))
    assert len(prep(p)[0]) == 2 and "kept_melisma" in kinds(prep(p)[1])
    p = make(notes, syl, edited=["b"])
    out, st, _ = prep(p)
    assert len(out) == 2 and "kept_edited" in kinds(st)


def test_short_melisma_note_is_kept_but_a_flicker_is_absorbed():
    s = replace(G, min_note_s=0.12)
    p = make([("a", 1.0, 1.4, 60), ("m", 1.4, 1.49, 62), ("b", 1.49, 2.0, 64)], [("가", 1.0, ["a", "m", "b"])])
    out, st, _ = prep(p, s)
    assert [n[0] for n in out] == ["a", "m", "b"] and "kept_melisma" in kinds(st)
    p = make([("a", 1.0, 1.4, 60), ("x", 1.4, 1.44, 61), ("b", 1.44, 2.0, 60)], [("가", 1.0, ["a", "x", "b"])])
    assert prep(p, s)[0] == [("a", 1.0, 2.0, 60)]


def test_short_note_with_lyric_or_edit_is_never_absorbed():
    s = replace(G, min_note_s=0.12)
    p = make([("a", 1.0, 1.4, 60), ("x", 1.4, 1.45, 61), ("y", 1.45, 1.5, 62)], [("가", 1.0, ["a"]), ("나", 1.4, ["x"])], edited=["y"])
    assert [n[0] for n in prep(p, s)[0]] == ["a", "x", "y"]


# --- 고친 음표 ----------------------------------------------------------------------


def test_strict_flexible_and_legacy_levels():
    p = make([("a", 1.0, 1.4, 60), ("b", 1.44, 2.0, 62), ("c", 2.2, 2.5, 64)], [("가", 1.0, ["a", "b", "c"])], voiced=[(1.4, 1.44), (2.0, 2.2)], edited=["a", "b"])
    ends = lambda lv: [n[2] for n in prep(p, replace(G, edit_level=lv))[0]]  # noqa: E731
    assert ends(STRICT) == [1.4, 2.0, 2.5]
    assert ends(FLEXIBLE) == [1.44, 2.0, 2.5]  # 40ms는 되고 200ms는 안 된다
    assert ends("legacy") == [1.44, 2.2, 2.5]


def test_edited_note_wins_an_overlap_and_two_edited_notes_are_reported():
    p = make([("a", 1.0, 1.5, 60), ("b", 1.4, 2.0, 62)], edited=["a"])
    assert prep(p)[0] == [("a", 1.0, 1.5, 60), ("b", 1.5, 2.0, 62)]
    p = make([("a", 1.0, 1.5, 60), ("b", 1.4, 2.0, 62)], edited=["a", "b"])
    out, st, _ = prep(p)
    assert out == [("a", 1.0, 1.5, 60), ("b", 1.4, 2.0, 62)] and kinds(st) == ["conflict_overlap"]


def test_edited_note_with_two_syllables_is_split_only_with_permission():
    s = replace(G, split_syllables=True)
    p = make([("a", 1.0, 2.0, 60)], [("가", 1.0, ["a"]), ("나", 1.6, ["a"])], edited=["a"])
    out, st, _ = prep(p, s)
    assert len(out) == 1 and "conflict_split" in kinds(st)
    assert prep(p, replace(s, split_edited=True))[0] == [("a", 1.0, 1.6, 60), ("a#2", 1.6, 2.0, 60)]


# --- 나누기·격자·실험 ------------------------------------------------------------------


def test_split_uses_syllable_times_and_handles_a_syllable_carried_over():
    s = replace(G, split_syllables=True)
    p = make([("a", 1.0, 1.5, 60), ("b", 1.5, 2.5, 62)], [("가", 1.0, ["a", "b"]), ("나", 1.8, ["b"]), ("다", 2.1, ["b"])])
    out, _st, notes = prep(p, s)
    assert out == [("a", 1.0, 1.5, 60), ("b", 1.5, 1.8, 62), ("b#2", 1.8, 2.1, 62), ("b#3", 2.1, 2.5, 62)]
    assert [(n.lyric, n.extend) for n in notes] == [("가", False), (None, True), ("나", False), ("다", False)]


def test_fit_moves_start_only_to_a_reliable_syllable_start():
    s = replace(G, fit_syllables=True)
    p = make([("a", 1.0, 1.5, 60), ("b", 2.05, 2.5, 62)], [("가", 1.0, ["a"]), ("사", 1.98, ["b"])])
    assert prep(p, s)[0][1] == ("b", 1.98, 2.5, 62) and prep(p)[0][1][1] == 2.05
    p.protect = PT.ProtectState((PT.new_span(1.6, 2.0),))
    assert prep(p, s)[0][1][1] == 2.05  # 호흡 구간으로 들어가지 않는다


B = replace(G, by_syllable=True, split_syllables=True, min_note_s=0.1, other_gap_s=0.3, link=LENGTH)


def test_by_syllable_gathers_fragments_and_cuts_where_the_syllable_changes():
    ns = [("a", 1.0, 1.06, 59), ("b", 1.06, 1.5, 60), ("c", 1.5, 1.57, 61), ("d", 1.57, 2.2, 60), ("e", 2.3, 2.7, 64)]
    p = make(ns, [("가", 1.0, ["a", "b", "c", "d"]), ("나", 1.8, ["d"]), ("다", 2.3, ["e"])])
    assert prep(p, B)[0] == [("a", 1.0, 1.8, 60), ("d", 1.8, 2.3, 60), ("e", 2.3, 2.7, 64)]
    out, st, notes = prep(p, B)
    assert [n.lyric for n in notes] == ["가", "나", "다"] and st.recut and "다시 잡음 (실험)" in " ".join(st.lines())
    assert len(prep(p, replace(B, by_syllable=False))[0]) > 3
    assert prep(p, replace(B, split_syllables=False))[0] == prep(p, replace(B, split_syllables=False, by_syllable=False))[0]


def test_by_syllable_keeps_a_real_melisma_and_a_confirmed_one():
    ns = [("a", 1.0, 1.4, 60), ("b", 1.4, 1.8, 62), ("c", 1.8, 1.88, 64)]
    p = make(ns, [("가", 1.0, ["a", "b", "c"])])
    out, _st, notes = prep(p, B)
    assert out == [("a", 1.0, 1.4, 60), ("b", 1.4, 1.88, 62)] and [n.extend for n in notes] == [False, True]
    sid = p.lyrics.text.syllables[0].id
    p.lyrics = replace(p.lyrics, alignment=replace(p.lyrics.alignment, melisma={sid: MelismaDecision("melisma")}))
    assert prep(p, B)[0] == ns  # 사용자가 멜리스마로 확정한 음절의 짧은 음은 합치지 않는다


def test_by_syllable_does_not_touch_edited_notes_rests_or_unsure_syllables():
    ns = [("a", 1.0, 1.5, 60), ("b", 1.5, 2.0, 62), ("c", 2.3, 2.8, 64)]
    p = make(ns, [("가", 1.0, ["a"]), ("나", 1.7, ["b"]), ("다", 2.1, ["c"])], edited=["b"])
    assert ("b", 1.5, 2.0, 62) in prep(p, B)[0]
    p = make(ns, [("가", 1.0, ["a"]), ("나", 1.7, ["b"]), ("다", 2.1, ["c"])], spans=[PT.new_span(2.05, 2.25)])
    out, _st, notes = prep(p, B)  # '가'가 1.7초까지 이어지며 높이가 바뀐다. '다'의 시각은 쉼표 안이라 음표를 앞당기지 않는다
    assert out == [("a", 1.0, 1.5, 60), ("b", 1.5, 1.7, 62), ("b#2", 1.7, 2.0, 62), ("c", 2.3, 2.8, 64)]
    assert [(n.lyric, n.extend) for n in notes] == [("가", False), (None, True), ("나", False), ("다", False)]
    p = make(ns, [("가", 1.0, ["a"]), ("나", None, ["b"]), ("다", 2.3, ["c"])])
    assert prep(p, B)[0] == prep(p, replace(B, by_syllable=False))[0]  # 시각이 없는 음절의 음표는 그대로
    p = make(ns, [("가", 1.0, ["a"]), ("나", 1.52, ["b"]), ("다", 1.53, ["b"]), ("라", 2.3, ["c"])])
    assert [n.lyric for n in prep(p, B)[2]] == ["가", "나", "다", "라"]  # 너무 가까운 음절은 예전처럼 나눈다


def test_by_syllable_never_invents_a_note_for_an_undetected_syllable():
    p = make([("a", 1.0, 1.5, 60), ("c", 3.0, 3.5, 64)], [("가", 1.0, ["a"]), ("나", 2.0, []), ("다", 3.0, ["c"])])
    assert prep(p, B)[0] == [("a", 1.0, 1.5, 60), ("c", 3.0, 3.5, 64)]


@pytest.mark.parametrize("seed", range(60))
def test_by_syllable_on_random_dense_songs(seed):
    """가사는 순서대로 모두 남고, 음표는 겹치지 않고, 고친 음표와 확정한 쉼표는 그대로다."""
    r = np.random.default_rng(seed)
    t, ns = 0.5, []
    for i in range(60):
        d = float(r.uniform(0.04, 0.6))
        ns.append((f"n{i}", round(t, 3), round(t + d, 3), int(60 + r.integers(-3, 4))))
        t += d + float(r.choice([0, 0, 0, 0.05, 0.2, 0.5]))
    syl = []
    for i, (nid, a, b, _p) in enumerate(ns):
        for k in range(int(r.choice([0, 1, 1, 1, 2, 3]))):
            x = a + (b - a) * k / 3 + float(r.normal(0, 0.08)) if r.random() < 0.93 else None
            syl.append(("가나다라마바사"[int(r.integers(0, 7))], None if x is None else max(0.0, x), [n[0] for n in ns[i:i + (int(r.integers(1, 4)) if k == 0 else 1)]]))
    edited = [n[0] for n in ns if r.random() < 0.08]
    gaps = [(x[2], y[1]) for x, y in pairwise(ns) if y[1] - x[2] > 0.1]
    spans = [PT.new_span(a + 0.02, b - 0.02) for a, b in gaps if r.random() < 0.4]
    p = make(ns, syl, spans=spans, edited=edited, length=t + 1)
    want = "".join(n.lyric or "" for n in pick_notes(p, ExportOptions())[0])
    out, st, notes = prep(p, B)
    assert "".join(n.lyric or "" for n in notes) == want
    assert all(x.end <= y.start + 1e-6 for x, y in pairwise(notes)) and len({n.id for n in notes}) == len(notes)
    assert {n.pitch for n in notes} <= {n[3] for n in ns}
    for n in ns:
        assert n[0] not in edited or any(o == n for o in out), n
    assert all(covered([(n.start, n.end) for n in notes], s.start, s.end) < 0.002 for s in spans)
    assert st.recut > 0


J = replace(G, min_note_s=0.1, other_gap_s=0.3, link=LENGTH, split_syllables=True)


def test_join_puts_the_lyric_on_the_long_note_of_the_syllable():
    """아래에서 끌어올려 부르면 가사가 짧은 첫 음에 붙고 본음은 '-'가 된다. 그 조각을 본음에 합친다."""
    ns = [("a", 1.0, 1.08, 56), ("b", 1.08, 1.5, 64), ("c", 1.5, 1.58, 66), ("d", 1.58, 1.9, 64), ("e", 1.9, 2.4, 67)]
    p = make(ns, [("가", 1.0, ["a", "b", "c", "d"]), ("나", 1.9, ["e"])])
    assert [(n.pitch, n.lyric) for n in prep(p, J)[2]] == [(56, "가"), (64, None), (66, None), (64, None), (67, "나")]
    for how in (JOIN_SHORT, JOIN_ONE):
        out, st, notes = prep(p, replace(J, join=how))
        assert out == [("a", 1.0, 1.9, 64), ("e", 1.9, 2.4, 67)] and [n.lyric for n in notes] == ["가", "나"]
        assert st.joined == 3 and "조각 3개" in " ".join(st.lines()) and [c.kind for c in st.log] == ["joined"]


def test_join_short_keeps_a_sung_melisma_and_one_does_not():
    ns = [("a", 1.0, 1.4, 60), ("b", 1.4, 1.8, 62), ("c", 1.8, 1.94, 64), ("d", 1.94, 3.0, 65)]
    p = make(ns, [("가", 1.0, ["a", "b", "c", "d"])])
    out, _st, notes = prep(p, replace(J, join=JOIN_SHORT))
    assert out == [("a", 1.0, 1.4, 60), ("b", 1.4, 1.8, 62), ("d", 1.8, 3.0, 65)] and [n.extend for n in notes] == [False, True, True]
    assert prep(p, replace(J, join=JOIN_ONE))[0] == [("a", 1.0, 3.0, 65)]


def test_join_leaves_leaps_edits_rests_and_confirmed_melismas_alone():
    ns = [("a", 1.0, 1.08, 67), ("b", 1.08, 1.6, 54), ("c", 1.6, 2.0, 55)]
    syl = [("가", 1.0, ["a", "b"]), ("나", 1.6, ["c"])]
    one = replace(J, join=JOIN_ONE)
    assert prep(make(ns, syl), one)[0] == ns  # 옥타브 넘게 뛰면 어느 쪽이 맞는지 모른다
    ns = [("a", 1.0, 1.08, 60), ("b", 1.08, 1.6, 64), ("c", 1.6, 2.0, 65)]
    for i in "ab":
        assert prep(make(ns, syl, edited=[i]), one)[0] == ns
    p = make(ns, syl)
    p.lyrics = replace(p.lyrics, alignment=replace(p.lyrics.alignment, melisma={p.lyrics.text.syllables[0].id: MelismaDecision("melisma")}))
    assert prep(p, one)[0] == ns
    ns = [("a", 1.0, 1.08, 60), ("b", 1.3, 1.6, 64), ("c", 1.6, 2.0, 65)]
    assert prep(make(ns, syl, spans=[PT.new_span(1.1, 1.28)]), one)[0] == ns  # 확정한 쉼표를 건너 합치지 않는다
    p = make(ns, [("가", 1.0, ["a"]), ("나", 1.6, ["c"])])
    assert [n[0] for n in prep(p, one)[0]] == ["a", "b", "c"]  # 가사가 연결되지 않은 음표는 어느 음절인지 모른다


@pytest.mark.parametrize("how", (JOIN_SHORT, JOIN_ONE))
@pytest.mark.parametrize("seed", range(40))
def test_join_on_random_songs(seed, how):
    """가사와 노래하는 시간은 그대로이고, 남은 음의 높이는 그 자리에서 부르던 높이다. 고친 음표는 바뀌지 않는다."""
    r = np.random.default_rng(1000 + seed)
    t, ns, syl = 0.5, [], []
    for i in range(80):
        d = float(r.choice([0.05, 0.08, 0.12, 0.2, 0.35, 0.9])) + float(r.uniform(0, 0.03))
        ns.append((f"n{i}", round(t, 3), round(t + d, 3), int(60 + r.choice([-13, -3, -1, 0, 1, 2, 5]))))
        if i == 0 or r.random() < 0.45:
            syl.append(("가나다라마바사"[int(r.integers(0, 7))], t, [f"n{i}"]))
        elif r.random() < 0.95:
            syl[-1][2].append(f"n{i}")
        t += d + float(r.choice([0, 0, 0, 0, 0.05, 0.5]))
    edited = [n[0] for n in ns if r.random() < 0.08]
    p = make(ns, syl, edited=edited, length=t + 1)
    base, _st, before = prep(p, J)
    out, st, notes = prep(p, replace(J, join=how))
    assert [n.lyric for n in notes if n.lyric] == [n.lyric for n in before if n.lyric]
    assert [n.start for n in notes if n.lyric] == [n.start for n in before if n.lyric]
    assert len(before) - len(notes) == st.joined > 0 and all(x.end <= y.start + 1e-6 for x, y in pairwise(notes))
    assert abs(sum(n.end - n.start for n in notes) - sum(n.end - n.start for n in before)) < 1e-6
    for n in notes:
        assert any(b.pitch == n.pitch and b.start < n.end and b.end > n.start for b in before)
    for n in ns:
        assert n[0] not in edited or any(o == n for o in out) == any(o == n for o in base)
    assert prep(p, replace(J, join=JOIN_OFF))[0] == base


def test_quantize_does_not_enter_protected_spans_or_move_edited_notes():
    s = replace(G, grid_beats=1.0, legato_gap_s=0.0)
    p = make([("a", 1.1, 1.4, 60), ("b", 1.66, 2.1, 62), ("c", 2.6, 3.1, 64)], spans=[PT.new_span(1.42, 1.62)], edited=["c"])
    out, st, _ = prep(p, s)
    assert out[2] == ("c", 2.6, 3.1, 64)
    assert out[0][1] == 1.0 and out[0][2] <= 1.42 and out[1][1] >= 1.62 and len(out) == 3
    assert any(c.kind in ("quantized", "conflict_grid") for c in st.log)


# --- 불변 조건 (무작위) ----------------------------------------------------------------


def covered(notes, a, b):
    """음표들이 [a, b]를 덮는 길이. 프로그램의 비교 코드를 쓰지 않고 1ms 눈금으로 따로 잰다."""
    t = np.arange(a, b, 0.001)
    m = np.zeros(len(t), bool)
    for s, e, *_ in notes:
        m |= (t >= s) & (t < e)
    return m.sum() * 0.001


def random_spans(r, notes, voices=()):
    out = []
    ns = sorted(notes, key=lambda n: n.start)
    for a, b in zip(ns, ns[1:]):
        if b.start - a.end > 0.03 and r.random() < 0.5:
            out.append(PT.new_span(a.end + r.uniform(0, 0.2) * (b.start - a.end), b.start - r.uniform(0, 0.2) * (b.start - a.end),
                                   PT.KINDS[int(r.integers(0, 4))], voices))
    for _ in range(2):  # 음표와 겹치는 것도
        x = float(r.uniform(ns[0].start, ns[-1].end))
        out.append(PT.new_span(x, x + float(r.uniform(0.05, 0.4)), voice_ids=voices))
    return out


def random_prep(r):
    return SynthPrep(method=GUIDED, edit_level=[STRICT, FLEXIBLE][int(r.integers(0, 2))], link=["evidence", "same", LENGTH][int(r.integers(0, 3))],
                     min_note_s=float(r.choice([0, 0.08, 0.15])), legato_gap_s=float(r.choice([0, 0.2, 0.5])), other_gap_s=float(r.choice([0.06, 0.12, 0.3])),
                     split_syllables=bool(r.integers(0, 2)), split_edited=bool(r.integers(0, 2)), fit_syllables=bool(r.integers(0, 2)),
                     grid_beats=float(r.choice([0, 0, 0.25, 0.5])), align_bars=bool(r.integers(0, 2)), by_syllable=bool(r.integers(0, 2)),
                     join=list(JOIN_LABELS)[int(r.integers(0, 3))])


def check_file(track, original, spans, s, log, tol):
    """파일에 든 음표가 지켜야 하는 것. original: 정리 전 음표."""
    f = track.notes
    assert all(e > a for a, e, *_ in f)
    for sp in spans:
        assert covered(f, sp.start, sp.end) <= covered([(n.start, n.end) for n in original], sp.start, sp.end) + 2 * tol + 0.002, sp
    clash = {x for c in log if c.kind == "conflict_overlap" for x in c.note_ids}
    cut = {x for c in log if c.kind == "split" for x in c.note_ids}
    for n in original:
        if n.status not in ("user", "modified") or n.id in clash:
            continue
        more = s.flex_extend_s if s.edit_level == FLEXIBLE else 0.0
        same_start = [x for x in f if abs(x[0] - n.start) <= tol and x[2] == n.pitch]
        assert same_start, (n, "시작·높이")
        if n.id in cut:
            assert s.split_edited
            assert any(x[2] == n.pitch and n.end - tol <= x[1] <= n.end + more + tol for x in f), n
        else:
            assert n.end - tol <= same_start[0][1] <= n.end + more + tol, (n, same_start)
    lost = {c.note_ids[0] for c in log if c.kind == "conflict_lyric"}
    want = "".join(n.lyric for n in sorted(original, key=lambda n: (n.start, n.pitch)) if n.lyric and n.id not in lost)
    assert "".join(x[3] for x in sorted(f) if x[3] not in ("", "-", "+~", "a")) == want


BUILD = {"midi": lambda p, o: F.build_midi(p, o), "ustx": lambda p, o: ustx.build_file(p, o), "ufdata": lambda p, o: ufdata.build_file(p, o)}


@pytest.mark.parametrize("seed", range(40))
def test_random_songs_never_break_protection(seed):
    r = np.random.default_rng(seed)
    p = song(int(r.integers(0, 1000)))
    p.protect = PT.ProtectState(tuple(random_spans(r, list(p.score.notes()))))
    before = copy.deepcopy((list(p.score.notes()), p.lyrics, p.protect, p.analysis.notes))
    for _ in range(2):
        s = random_prep(r)
        o = ExportOptions(synth=s)
        original, _w = pick_notes(p, o)
        for fmt, build in BUILD.items():
            out = build(p, o)
            check_file(out.tracks[0], original, p.protect.spans, s, out.report.log, 0.0013)
            d = out.diffs[0]
            assert not d.invaded and d.before == len(original) and d.after == len(out.tracks[0].notes), fmt
            clash = {x for c in out.report.log if c.kind == "conflict_overlap" for x in c.note_ids}
            assert set(d.edited_changed) <= clash
    assert before == (list(p.score.notes()), p.lyrics, p.protect, p.analysis.notes)  # 프로젝트는 그대로


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("timeline", [X.ORIGINAL, X.REGION])
def test_random_harmony_regions_never_break_protection(seed, timeline):
    r = np.random.default_rng(1000 + seed)
    reg, tempo, dur = region(seed)
    spans = [s for v in reg.voices for s in random_spans(r, v.notes, (v.voice_id,))] + [PT.new_span(12.0, 12.2)]
    reg = replace(reg, protect=PT.ProtectState(tuple(spans)))
    s = random_prep(r)
    p = X.prepare(reg, tempo, X.HarmonyExportOptions(synth=s, timeline=timeline), dur)
    for fmt in ("midi", "ustx", "ufdata"):
        out = X.build(p, fmt)[0]
        for v, t, d in zip(p.voices, out.tracks, out.diffs, strict=True):
            mine = [x.shifted(-p.axis.offset) for x in spans if x.applies_to(v.voice.voice_id)]
            alone = X.build(p, fmt, voices=(v,))[0]
            assert alone.tracks[0].notes == t.notes  # 다른 성부가 섞이지 않는다
            check_file(t, list(v.notes), mine, s, alone.report.log, 0.0013)
            assert not d.invaded


def test_legacy_method_ignores_every_new_option_and_still_warns_about_spans():
    p = song(3)
    old = F.build_midi(p, ExportOptions(synth=SynthPrep()))
    ns = sorted(p.score.notes(), key=lambda n: n.start)
    a, b = next((a, b) for a, b in zip(ns, ns[1:]) if 0.1 < b.start - a.end < 0.3)
    p.protect = PT.ProtectState((PT.new_span(a.end, b.start),))
    new = F.build_midi(p, ExportOptions(synth=SynthPrep(edit_level=FLEXIBLE, link=LENGTH, other_gap_s=0.4, protect_breath=True, split_edited=True, fit_syllables=True)))
    assert new.data == old.data
    assert [s.start for s in new.diffs[0].invaded] == [a.end] and new.diffs[0].conflicts >= 1


def test_evidence_does_not_come_from_other_voices():
    reg, tempo, dur = region(1)
    p = X.prepare(reg, tempo, X.HarmonyExportOptions(), dur)
    for v in p.voices:
        ev = Evidence.of(v.project, G)
        assert np.array_equal(ev.curve.f0_hz, v.voice.curve.f0_hz, equal_nan=True) and ev.onset is None
        assert set(ev.linked) <= {n.id for n in v.voice.notes}


def test_prepare_without_notes():
    out, st = prepare([], T120, replace(G, grid_beats=0.5), Evidence({}, {}))
    assert out == [] and st.after == 0
