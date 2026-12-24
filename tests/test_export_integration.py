"""v0.7.4.1 통합: 단일 보컬에서 쓰던 합성용 정리(음절마다 음표 나누기 포함)를 성부별 내보내기에서도 같은 규칙으로 쓴다.
성부마다 따로 처리하고, 시간축을 옮겨도 음절 시각이 어긋나지 않으며, 프로젝트와 확정한 가사 연결은 바꾸지 않는다."""

import json
from dataclasses import replace

import pytest

from amp.core.model import AnalysisResult, Project, Score
from amp.core.tempo import TempoMap
from amp.export import harmony_export as X
from amp.export import ufdata as UF
from amp.export.common import MULTI_SYLLABLE_WARNING, ExportNote, ExportOptions
from amp.export.synth_prep import SynthPrep, for_export, prepare
from amp.lyrics import ops
from amp.lyrics.model import LyricsState, NoteLink
from amp.project import harmony_io
from tests.conftest import note
from tests.test_harmony_export import DUR, TEMPO, make_region, one


def with_lyrics(voice, text, times, links):
    """links: 음절 순서 → 음표 번호들. 모두 사용자가 확정한 연결로 넣는다."""
    st = ops.apply_text(LyricsState(), text)
    ids = [s.id for s in st.text.syllables]
    st = ops.set_times(st, dict(zip(ids, times, strict=True)), source="model")
    al = st.alignment.with_links({s: [NoteLink(voice.notes[k].id, 0.9, "user", True) for k in ks] for s, ks in zip(ids, links, strict=True)})
    return replace(voice, lyrics=replace(st, alignment=al))


def region():
    """윗성부: '다에'가 첫 음표(10.5~11.0)에 붙고 '가'는 둘째·셋째 음표를 이어 부른다. 아랫성부: '라', '마' 한 음절씩."""
    r = make_region(lyrics=False)
    up = with_lyrics(r.voices[0], "다에 가", [(10.5, 10.8), (10.8, 11.0), (11.0, 13.0)], [[0], [0], [1, 2]])
    low = with_lyrics(r.voices[1], "라 마", [(11.0, 12.0), (12.25, 13.25)], [[0], [1]])
    return replace(r, voices=(up, low))


def prep(r=None, **kw):
    return X.prepare(r or region(), TEMPO, X.HarmonyExportOptions(**kw), DUR, "시험 곡")


def notes_of(p, fmt, voice=0):
    return [(round(a, 2), round(b, 2), k, ly) for a, b, k, ly in one(p, fmt).tracks[voice].notes]


@pytest.mark.parametrize("fmt", ["midi", "ufdata"])
@pytest.mark.parametrize("timeline", [X.ORIGINAL, X.REGION])
def test_syllables_are_cut_at_their_own_times_on_both_timelines(fmt, timeline):
    p = prep(timeline=timeline, synth=SynthPrep(legato_gap_s=0.0))
    off = p.axis.offset
    got = [(round(a + off, 2), round(b + off, 2), k, ly) for a, b, k, ly in notes_of(p, fmt)]
    ext = "-" if fmt == "ufdata" else ""
    # 구간 기준에서 음절 시각을 곡 시각으로 두면 10.8초가 음표 밖이 돼 10.75초(같은 길이)로 나뉜다
    assert got == [(10.5, 10.8, 72, "다"), (10.8, 11.0, 72, "에"), (11.0, 11.75, 74, "가"), (12.25, 13.0, 76, ext)]
    rep = one(p, fmt).report
    assert any("음절 시각으로 1개, 같은 길이로 0개" in x for x in rep.info)


@pytest.mark.parametrize("fmt", ["midi", "ufdata"])
def test_split_warning_disappears_only_for_the_voice_that_was_split(fmt):
    r = region()
    low = with_lyrics(r.voices[1], "라마", [(11.0, 11.5), (11.5, 12.0)], [[0], [0]])
    both = replace(r, voices=(r.voices[0], low))
    names = [v.name for v in both.voices]

    def warned(p):
        ws = [w for w in one(p, fmt).report.warnings if MULTI_SYLLABLE_WARNING in w]
        return [n for n in names if any(w.startswith(n + ":") for w in ws)], len(ws)

    assert warned(prep(both)) == (names, 2)
    assert warned(prep(both, synth=SynthPrep(split_syllables=False))) == (names, 2)
    assert warned(prep(both, synth=SynthPrep())) == ([], 0)


def test_voice_output_does_not_depend_on_other_voices():
    alone = region()
    lonely = replace(alone, voices=(alone.voices[1],))
    for fmt in ("midi", "ufdata"):
        a = notes_of(prep(synth=SynthPrep()), fmt, 1)
        b = notes_of(prep(lonely, synth=SynthPrep()), fmt, 0)
        assert a == b == [(11.0, 12.25, 67, "라"), (12.25, 13.25, 69, "마")]  # 빈틈 0.25초는 같은 성부 안에서만 메운다


def fragment_region(edited: bool):
    """둘째 성부에 가사 없는 0.06초 음표를 하나 끼운다. edited면 사용자가 넣은 음표, 아니면 자동 결과."""
    from amp.core.model import Note

    r = region()
    v = r.voices[1]
    n = Note("short", 12.0, 12.06, 70, origin_ids=() if edited else ("v1n1",))
    if not edited:
        res = r.results[0]
        av = res.voices[1]
        auto = Note("autoshort", 12.0, 12.06, 70)
        res = replace(res, voices=(res.voices[0], replace(av, notes=(*av.notes, auto))))
        r = replace(r, results=(res,))
        n = Note("short", 12.0, 12.06, 70, origin_ids=("autoshort",))
    v = replace(v, notes=tuple(sorted((*v.notes, n), key=lambda x: x.start)))
    r = replace(r, voices=(r.voices[0], v))
    assert r.note_status(v, n) == ("user" if edited else "original")
    return r


@pytest.mark.parametrize("fmt", ["midi", "ufdata"])
def test_notes_the_user_edited_are_not_merged_away(fmt):
    s = SynthPrep()
    kept = notes_of(prep(fragment_region(True), synth=s), fmt, 1)
    assert [k for _a, _b, k, _l in kept] == [67, 70, 69]
    assert any("직접 고친 음표 1개" in x for x in one(prep(fragment_region(True), synth=s), fmt).report.info)
    assert [k for _a, _b, k, _l in notes_of(prep(fragment_region(True), synth=SynthPrep(keep_edited=False)), fmt, 1)] == [67, 69]
    assert [k for _a, _b, k, _l in notes_of(prep(fragment_region(False), synth=s), fmt, 1)] == [67, 69]  # 자동 조각은 합친다


def test_edited_note_rules():
    t = TempoMap.constant(120.0)
    s, off = SynthPrep(), SynthPrep(keep_edited=False)

    def n(i, a, b, p, lyric=None, extend=False, status="original"):
        return ExportNote(i, a, b, p, lyric, extend, (), status)

    def ids(ns, opt=s):
        return [(x.id, round(x.start, 3), round(x.end, 3)) for x in prepare(ns, t, opt)[0]]

    # 자동 조각이 고친 음표의 시작을 앞당기지 않는다. 앞 음표 쪽으로 합친다
    frag = [n("a", 1.0, 1.5, 55), n("s", 1.5, 1.56, 63), n("b", 1.56, 2.0, 64, status="modified")]
    assert ids(frag) == [("a", 1.0, 1.56), ("b", 1.56, 2.0)]
    assert ids(frag, off) == [("a", 1.0, 1.5), ("b", 1.5, 2.0)]
    # 같은 음절·같은 높이라도 사용자가 나눠 둔 음표는 다시 붙이지 않는다
    cut = [n("a", 1.0, 1.4, 60, "가", status="modified"), n("b", 1.4, 1.8, 60, extend=True, status="modified")]
    assert ids(cut) == [("a", 1.0, 1.4), ("b", 1.4, 1.8)] and ids(cut, off) == [("a", 1.0, 1.8)]
    # 같은 때 시작한 두 음 가운데 고친 쪽을 남긴다
    same = [n("a", 1.0, 1.6, 60), n("b", 1.0, 1.3, 64, status="user")]
    assert ids(same)[0][0] == "b" and ids(same, off)[0][0] == "a"


def test_without_auto_result_nothing_counts_as_edited():
    """자동 분석이 없는 프로젝트의 음표는 모두 'user'로 나온다. 그때 보호하면 정리가 통째로 꺼진다."""
    p = Project(analysis=None, score=Score(TempoMap.constant(120.0), [note("a", 1.0, 1.5, 60), note("x", 1.5, 1.55, 61), note("b", 1.55, 2.0, 60)]))
    from amp.export.common import pick_notes

    o = ExportOptions(synth=SynthPrep())
    ns, _w = pick_notes(p, o)
    out, _tm, _lines = for_export(p, ns, o)
    assert [(x.start, x.end) for x in out] == [(1.0, 2.0)]


def test_repeated_pitch_and_melisma_survive_preparation():
    r = make_region(lyrics=False)
    v = r.voices[0]
    ns = (replace(v.notes[0], end=11.0), replace(v.notes[1], pitch=72), v.notes[2])  # 72 → 72(새 음절) → 76(이어 부름)
    v = with_lyrics(replace(v, notes=ns), "나 나", [(10.5, 11.0), (11.0, 13.0)], [[0], [1, 2]])
    p = prep(replace(r, voices=(v, r.voices[1])), synth=SynthPrep())
    assert [(k, ly) for _a, _b, k, ly in notes_of(p, "ufdata")] == [(72, "나"), (72, "나"), (76, "-")]


def test_export_leaves_region_and_confirmed_links_alone():
    r = region()
    before = json.dumps(harmony_io.region_to_dict(r), ensure_ascii=False, default=repr)
    links = {k: tuple(v) for k, v in r.voices[0].lyrics.alignment.links.items()}
    p = prep(r, timeline=X.REGION, synth=SynthPrep(grid_beats=0.25))
    X.build_package(p, list(X.EXT), True, True)
    assert json.dumps(harmony_io.region_to_dict(r), ensure_ascii=False, default=repr) == before
    assert {k: tuple(v) for k, v in r.voices[0].lyrics.alignment.links.items()} == links
    assert all(k.confirmed for v in links.values() for k in v)
    rows = json.loads(one(p, "json").data)["voices"][0]
    assert [s["links_confirmed"] for s in rows["lyrics"]["syllables"]] == [True] * 3
    assert [s["start"] for s in rows["lyrics"]["syllables"]] == [0.5, 0.8, 1.0]  # 구간 시작 기준 (두 번 옮기지 않는다)
    assert len(rows["notes"]) == 3  # JSON은 나누지 않은 원래 음표


def test_single_and_voice_exports_share_the_same_ufdata_notes():
    """같은 음표·가사를 단일 보컬로 내보내든 성부로 내보내든 트랙 내용이 같다."""
    r = region()
    v = r.voices[0]
    tempo = TEMPO
    an = AnalysisResult(DUR, tempo, tuple(v.notes), v.curve)
    single = Project(analysis=an, score=Score(tempo, list(v.notes)), lyrics=v.lyrics)
    for s in (None, SynthPrep(), SynthPrep(split_syllables=False, grid_beats=0.25)):
        for pitch in ("none", "detailed"):
            a = UF.build(single, ExportOptions(synth=s, pitch=pitch))[0]["project"]
            b = json.loads(one(prep(r, synth=s, pitch=pitch), "ufdata", voices=prep(r, synth=s, pitch=pitch).voices[:1]).data)["project"]
            assert a["tempos"] == b["tempos"] and a["tracks"][0]["notes"] == b["tracks"][0]["notes"] and a["tracks"][0]["pitch"] == b["tracks"][0]["pitch"]


@pytest.mark.parametrize("timeline", [X.ORIGINAL, X.REGION])
def test_musicxml_tempo_is_in_the_first_part_only_and_at_its_position(timeline):
    """템포가 12.0초(음표 사이 쉼표)에서 바뀐다. 파트마다 적으면 OpenUtau에 같은 템포가 여러 번 들어간다."""
    import xml.etree.ElementTree as ET

    p = prep(timeline=timeline)
    parts = ET.fromstring(one(p, "musicxml").data).findall("part")
    assert [len(list(x.iter("sound"))) for x in parts] == [2, 0]
    pos, hit = 0, {}
    for el in (e for m in parts[0].findall("measure") for e in m):
        if el.tag == "direction":
            hit[float(el.find("sound").get("tempo"))] = pos
        pos += int(el.findtext("duration") or 0)
    assert hit == {120.0: 0, 90.0: round(p.axis.tempo.beat_at(12.0 - p.axis.offset) * 4)}


def test_overlapping_same_pitch_notes_survive_in_the_new_method():
    """MIDI는 같은 채널의 같은 음을 겹쳐 적지 못한다. 0.7.4.1은 단일 보컬에서 정리를 끄면 음표를 잃었다 (그 파일은 그대로 두고 알린다)."""
    from amp.core.model import Note
    from amp.core.tempo import TempoPoint
    from amp.export import single as S
    from amp.export.synth_prep import GUIDED
    from amp.lyrics import linking

    tempo = TempoMap((TempoPoint(0.0, 120.0),), 4, 4)
    notes = [Note("u1", 1.0, 2.0, 60), Note("u2", 1.5, 2.5, 60)]  # 둘 다 직접 넣은 음표라 새 방식도 길이를 바꾸지 않는다
    ly = ops.apply_text(LyricsState(), "가나")
    ly = linking.link_sequential(ly, [s.id for s in ly.text.syllables], notes)
    p = Project(score=Score(tempo, notes), lyrics=ly)
    off = S.build("midi", p, ExportOptions())[0]
    new = S.build("midi", p, ExportOptions(synth=SynthPrep(method=GUIDED, legato_gap_s=0.0, min_note_s=0.0, align_bars=False)))[0]
    assert [n[3] for n in new.tracks[0].notes] == ["가", "나"] and new.tracks[0].notes[0][1] == pytest.approx(1.5, abs=0.002)
    assert not new.diffs[0].lost_lyrics and any("앞 음표를 줄였습니다" in x for x in new.report.warnings)
    assert off.tracks[0].notes != new.tracks[0].notes and off.diffs[0].items  # 잃은 것이 변경 내역에 나온다
