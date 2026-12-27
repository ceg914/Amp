"""v0.7.6 T77: 성부 가사를 형식마다 내보내고 다시 읽는다. 기준은 손으로 적은 글자와 시각이고, 외부 프로그램에서 열어 본 것은 아니다."""

import csv
import io
import json
import xml.etree.ElementTree as ET
from dataclasses import replace

import mido
import pytest
import yaml

from amp.core.model import AnalysisResult, Note, Project, Score
from amp.core.protect import CONFIRMED, ProtectState, Span
from amp.export import formats as F
from amp.export import harmony_export as X
from amp.export import lyric_check as LC
from amp.export import presets as P
from amp.export import single, sung, ufdata, ustx
from amp.export.common import ExportOptions
from amp.export.synth_prep import GUIDED, STRICT, SynthPrep
from amp.lyrics import guard as GD
from amp.lyrics import pronunciation as PR
from amp.lyrics.model import LyricsState, NoteLink, SyllableTiming
from amp.lyrics.pronunciation import english
from tests.test_harmony_export import DUR, TEMPO, make_region


@pytest.fixture
def cmudict(monkeypatch):
    monkeypatch.undo()  # conftest가 끈 CMUdict를 이 시험에서만 켠다
    path = english.find_installed()
    if path is None:
        pytest.skip("cmudict 미설치")
    PR.enable_english(path)
    yield
    PR.disable_english()


def sung_line(text, start=10.5, step=0.5, gap=0.05, groups=None, pitch=67, tag="v"):
    """음절마다 음표 하나(또는 groups만큼). (가사, 음표) — 시각과 연결까지 붙인 상태."""
    st = PR.sync(GD.set_text(LyricsState(), text))
    notes, links, times, t = [], {}, {}, start
    for i, s in enumerate(st.text.syllables):
        k = (groups or {}).get(i, 1)
        ids = []
        for j in range(k):
            notes.append(Note(f"{tag}{i}_{j}", round(t, 3), round(t + step - gap, 3), pitch + j))
            ids.append(notes[-1].id)
            t += step
        links[s.id] = tuple(NoteLink(x) for x in ids)
        times[s.id] = SyllableTiming(notes[-k].start, notes[-1].end, None, "user", "user", True)
    return replace(st, alignment=st.alignment.with_timings(times).with_links(links)), tuple(notes)


def region(*lines, spans=()):
    r = make_region(lyrics=False)
    vs = [replace(v, lyrics=ly, notes=ns) for v, (ly, ns) in zip(r.voices, lines)]
    vs += [replace(v, notes=(), lyrics=LyricsState()) for v in r.voices[len(lines):]]
    return replace(r, voices=tuple(vs), protect=ProtectState(tuple(spans)))


def prep(reg, **kw):
    return X.prepare(reg, TEMPO, X.HarmonyExportOptions(**kw), DUR, "시험 곡")


def one(p, fmt):
    return X.build(p, fmt)[0]


def ustx_lyrics(f):
    return [[n["lyric"] for n in part["notes"]] for part in yaml.safe_load(f.data.decode())["voice_parts"]]


def midi_lyrics(f):
    mid = mido.MidiFile(file=io.BytesIO(f.data))
    return [[m.text.encode("latin-1").decode("utf-8") for m in t if m.type == "lyrics"] for t in mid.tracks]


def ufdata_lyrics(f):
    return [[n["lyric"] for n in t["notes"]] for t in json.loads(f.data)["project"]["tracks"]]


def xml_lyrics(f):
    return [[t.text for t in part.iter("text")] for part in ET.fromstring(f.data.decode()).iter("part")]


READ = {"midi": midi_lyrics, "ustx": ustx_lyrics, "ufdata": ufdata_lyrics, "musicxml": xml_lyrics}


# --- 원문·순서·시간축 ------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", sorted(READ))
@pytest.mark.parametrize("timeline,offset", [(X.ORIGINAL, 0.0), (X.REGION, 10.0)])
def test_each_format_keeps_text_order_and_the_time_of_both_voices(fmt, timeline, offset):
    reg = region(sung_line("국물 같이", groups={1: 2}), sung_line("가나다", start=11.0, pitch=60, tag="w"))
    p = prep(reg, timeline=timeline)
    f = one(p, fmt)
    got = [[t for t in row if t not in ("", "+~", "-")] for row in READ[fmt](f) if row]
    assert got == [["국", "물", "같", "이"], ["가", "나", "다"]]
    assert not f.blocks and all(not d.lost_lyrics for d in f.diffs)
    tol = 0.09 if fmt == "musicxml" else 0.003  # MusicXML은 16분음표 격자
    for track, v in zip(f.tracks, reg.voices, strict=True):
        assert len(track.notes) == len(v.notes)
        assert max(abs(a[0] - (n.start - offset)) for a, n in zip(track.notes, v.notes)) < tol
    assert LC.for_voices(p, fmt) == []


def test_same_pitch_repeat_and_short_rest_survive_in_every_format():
    ly, ns = sung_line("라라라", step=0.4, gap=0.1)  # 같은 높이 세 번, 사이마다 0.1초 쉼
    p = prep(region((ly, ns)))
    for fmt, read in READ.items():
        f = one(p, fmt)
        assert len(f.tracks[0].notes) == 3 and [t for t in read(f)[-1]] == ["라"] * 3 and not f.blocks, fmt
        if fmt != "musicxml":
            assert [round(b[0] - a[1], 2) for a, b in zip(f.tracks[0].notes, f.tracks[0].notes[1:])] == [0.1, 0.1], fmt


# --- 발음대로 적기: 복사본만 ------------------------------------------------------------------


def test_reading_replaces_only_the_letters_in_the_exported_copy():
    reg = region(sung_line("국물 꽃이"))
    before = repr(reg)
    plain, read = prep(reg), prep(reg, sing_as=sung.READING)
    for fmt, get in READ.items():
        a, b = one(plain, fmt), one(read, fmt)
        assert get(a)[-1] == ["국", "물", "꽃", "이"] and get(b)[-1] == ["궁", "물", "꼬", "치"], fmt
        assert [n[:3] for n in a.tracks[0].notes] == [n[:3] for n in b.tracks[0].notes]  # 음표는 그대로
        assert not b.blocks and not b.diffs[0].lost_lyrics and b.diffs[0].lyric_changes == 0
        assert any("원문은 그대로" in x for x in b.report.info)
    assert repr(reg) == before
    doc = json.loads(one(read, "json").data)["voices"][0]
    assert [n["lyric"] for n in doc["notes"]] == ["국", "물", "꽃", "이"]  # JSON은 원문과 발음을 따로 담는다
    assert [s["pronunciation"]["text"] for s in doc["lyrics"]["syllables"]] == ["궁", "물", "꼬", "치"]
    assert one(plain, "json").data.split(b'"results"')[0].split(b'"title"')[1] == one(read, "json").data.split(b'"results"')[0].split(b'"title"')[1]


def test_locked_and_hand_written_reading_is_what_gets_sung():
    ly, ns = sung_line("담요")
    a, b = (s.id for s in ly.text.syllables)
    ly = GD.lock(PR.set_user(PR.set_user(ly, a, "담"), b, "뇨"), [b])  # 자동 발음은 [다묘]
    reg = region((ly, ns))
    assert ustx_lyrics(one(prep(reg, sing_as=sung.READING), "ustx")) == [["담", "뇨"]]
    f = one(prep(reg), "ustx")
    assert ustx_lyrics(f) == [["담", "요"]] and any("직접 정한 발음 1개" in w for w in f.report.warnings)  # 빠지는 정보를 미리 알린다


def test_japanese_reading_is_hiragana_and_long_vowel_becomes_the_vowel():
    assert sung.hiragana("コーヒー") == "こおひい" and sung.hiragana("ー", "きゃ") == "あ" and sung.hiragana("ー") == "ー"
    assert sung.hiragana("ヴァ") == "ゔぁ" and sung.morae("きゃっと") == 3
    ly, ns = sung_line("コーヒー")
    assert ustx_lyrics(one(prep(region((ly, ns)), sing_as=sung.READING), "ustx")) == [["こ", "お", "ひ", "い"]]
    ly, ns = sung_line("歌う")
    f = one(prep(region((ly, ns)), sing_as=sung.READING), "ustx")
    assert ustx_lyrics(f) == [["歌", "う"]] and any("읽는 법을 몰라" in w and "'歌'" in w for w in f.report.warnings)  # 사전이 없으면 지어내지 않는다
    ly = PR.set_user(ly, ly.text.syllables[0].id, "ウタ")
    f = one(prep(region((ly, ns)), sing_as=sung.READING), "ustx")
    assert ustx_lyrics(f) == [["うた", "う"]] and any("두 박 이상" in w for w in f.report.warnings) and len(f.tracks[0].notes) == 2  # 음표를 억지로 나누지 않는다


def test_openutau_gets_whole_english_words_and_others_keep_the_pieces(cmudict):
    ly, ns = sung_line("beautiful night", groups={1: 2})
    reg = region((ly, ns))
    assert [s.text for s in ly.text.syllables] == ["beau", "ti", "ful", "night"]
    f = one(prep(reg, sing_as=sung.READING), "ustx")
    assert ustx_lyrics(f) == [["beautiful", "+", "+~", "+", "night"]] and not f.blocks and not f.diffs[0].lost_lyrics
    notes = yaml.safe_load(f.data.decode())["voice_parts"][0]["notes"]
    assert all(a["position"] + a["duration"] == b["position"] for a, b in zip(notes[:3], notes[1:4]))  # 이어 부르기 조건: 앞 끝 = 이 시작
    assert notes[3]["position"] + notes[3]["duration"] < notes[4]["position"]  # 다른 단어 앞의 쉼은 메우지 않는다
    for fmt in ("midi", "ufdata", "musicxml"):
        g = one(prep(reg, sing_as=sung.READING), fmt)
        assert [t for t in READ[fmt](g)[-1] if t not in ("", "-")] == ["beau", "ti", "ful", "night"] and any("철자 조각" in w for w in g.report.warnings), fmt


def test_a_word_broken_by_a_confirmed_breath_is_not_joined(cmudict):
    ly, ns = sung_line("paper", gap=0.2)
    breath = Span("s1", ns[0].end, ns[1].start, "breath", CONFIRMED)
    f = one(prep(region((ly, ns), spans=(breath,)), sing_as=sung.READING), "ustx")
    assert ustx_lyrics(f) == [["pa", "per"]] and any("이어지지 않아" in w for w in f.report.warnings)
    assert f.tracks[0].notes[1][0] - f.tracks[0].notes[0][1] == pytest.approx(0.2, abs=0.003)


def test_one_syllable_per_note_split_happens_only_in_the_copy():
    """VOX Factory용: 두 음절이 붙은 음표를 나눈다. 원본 음표와 원문은 그대로다."""
    ly, ns = sung_line("국물")
    joined = (Note("m", 10.5, 11.45, 67),)
    ly = replace(ly, alignment=ly.alignment.with_links({s.id: (NoteLink("m"),) for s in ly.text.syllables}))
    reg = region((ly, joined))
    before = repr(reg)
    for fmt in ("ufdata", "midi"):
        assert [t for t in READ[fmt](one(prep(reg), fmt))[-1]] == ["국물"]
        assert LC.for_voices(prep(reg), fmt)[0].kind == LC.MULTI  # 나누지 않으면 미리 알린다
        for how, want in ((sung.TEXT, ["국", "물"]), (sung.READING, ["궁", "물"])):
            f = one(prep(reg, synth=SynthPrep(legato_gap_s=0.0, align_bars=False), sing_as=how), fmt)
            assert READ[fmt](f)[-1] == want and [round(n[0], 2) for n in f.tracks[0].notes] == [10.5, 11.0]
    assert repr(reg) == before


def test_strict_conflict_still_blocks_with_reading_on():
    """직접 고친 음표가 겹치면 '발음대로'에서도 저장 전에 막는다."""
    ly, ns = sung_line("국물")
    ns = (replace(ns[0], end=ns[1].start + 0.1), ns[1])
    reg = region((ly, ns))
    synth = SynthPrep(method=GUIDED, edit_level=STRICT)
    for how in (sung.TEXT, sung.READING):
        a = one(prep(reg, synth=synth, sing_as=how), "ustx")
        assert [b.kind for b in a.blocks] == [b.kind for b in one(prep(reg, synth=synth), "ustx").blocks] and a.blocks


# --- 가사 파일과 표 ---------------------------------------------------------------------------


def test_lrc_per_voice_uses_the_shared_time_axis_and_the_chosen_span():
    reg = region(sung_line("첫 줄\n둘째 줄"), sung_line("아래", start=11.0, tag="w"))
    files = X.build_package(prep(reg, timeline=X.REGION), ("lrc",), combined=True, individual=False)  # 한 파일에 한 성부라 언제나 따로
    got = {f.path: f.data.decode() for f in files if f.fmt == "lrc"}
    assert sorted(got) == ["Voice 02/Voice 02.lrc", "윗소리 하나/윗소리 하나.lrc"]
    assert "[00:00.50]첫 줄\n[00:01.50]둘째 줄\n" in got["윗소리 하나/윗소리 하나.lrc"] and "[00:01.00]아래" in got["Voice 02/Voice 02.lrc"]
    f = X.build(prep(reg, span=(11.2, 14.0)), "lrc", (prep(reg, span=(11.2, 14.0)).voices[0],))[0]
    assert "둘째 줄" in f.data.decode() and "첫 줄" not in f.data.decode()
    words = X.build(prep(reg, lrc_words=True), "lrc")[0].data.decode()
    assert "<00:10.50>첫 <00:11.00>줄" in words
    assert X.build(prep(region(sung_line("가나다라마")), span=(11.2, 14.0)), "lrc") == []  # 줄 시작이 구간 앞이면 빈 파일을 만들지 않는다
    ly = GD.set_text(LyricsState(), "시각 없음")
    with pytest.raises(ValueError, match="시각이 있는 가사가 없어"):
        X.build_package(prep(region((ly, sung_line("가나다라")[1]))), ("lrc",))


def test_syllable_table_has_text_reading_state_and_untimed_rows():
    ly, ns = sung_line("국물 담요")
    ids = [s.id for s in ly.text.syllables]
    ly = GD.lock(PR.set_user(ly, ids[3], "뇨"), [ids[3]])
    ly = replace(ly, alignment=ly.alignment.with_timings({ids[2]: None}))
    p = prep(region((ly, ns)), timeline=X.REGION, csv_tables=("notes", "syllables"))
    files = X.build(p, "csv")
    assert [f.path for f in files] == ["harmony_notes.csv", "harmony_syllables.csv"]
    rows = list(csv.DictReader(io.StringIO(files[1].data.decode("utf-8-sig"))))
    assert [(r["text"], r["pronunciation"], r["pron_source"], r["locked"]) for r in rows] == [("국", "궁", "generated", "0"), ("물", "물", "generated", "0"), ("담", "다", "generated", "0"), ("요", "뇨", "user", "1")]
    assert (rows[0]["start_s"], rows[0]["song_start_s"]) == ("0.5000", "10.5000") and rows[2]["start_s"] == "" and rows[2]["note_ids"]
    plain = X.build(prep(region((ly, ns)), csv_tables=("notes",)), "csv")
    assert len(plain) == 1 and any("음절과 발음" in x for x in plain[0].report.omitted)  # 빠지는 정보를 알린다
    assert "syllables" not in X.HarmonyExportOptions().csv_tables  # 이전 설정의 파일 목록은 그대로


def test_letters_the_chosen_midi_encoding_cannot_hold_are_told_before_saving():
    ly, ns = sung_line("歌う 😀")
    p = prep(region((ly, ns[:len(ly.text.syllables)])), midi_lyric_encoding="cp949")
    want = {s.text for s in ly.text.syllables if not s.text.encode("cp949", "ignore").decode("cp949")}
    assert {i.text for i in LC.for_voices(p, "midi") if i.kind == LC.ENCODING} == want


# --- 메인 보컬도 같은 규칙 ----------------------------------------------------------------------


def test_single_vocal_export_uses_the_same_reading_rule():
    ly, ns = sung_line("국물 같이")
    proj = Project(analysis=AnalysisResult(duration=DUR, tempo=TEMPO, notes=ns), score=Score(TEMPO, ns), lyrics=ly)
    opts = ExportOptions(sing_as=sung.READING, midi_extend_lyric="-")
    assert ustx_lyrics(ustx.build_file(proj, opts)) == [["궁", "물", "가", "치"]] and ufdata_lyrics(ufdata.build_file(proj, opts)) == [["궁", "물", "가", "치"]]
    assert midi_lyrics(F.build_midi(proj, opts))[-1] == ["궁", "물", "가", "치"] and xml_lyrics(F.build_musicxml(proj, opts)) == [["궁", "물", "가", "치"]]
    for kind in ("ustx", "ufdata", "midi", "musicxml", "json", "csv", "lrc"):
        files = single.build(kind, proj, opts)
        assert single.lyric_issues(kind, proj, opts, files) == [], kind
    assert "국" in F.build_json(proj, opts).data.decode() and "국물 같이" in F.build_lrc(proj, opts).data.decode()
    assert proj.lyrics.text.text == "국물 같이"


def test_setting_is_kept_and_unknown_value_falls_back_to_text():
    s = replace(P.Settings(), sing_as=sung.READING, formats=("ustx", "lrc"), csv_tables=("notes", "syllables"))
    back = replace(P.Settings(), **P.values_from_dict(json.loads(json.dumps(P.to_dict(s)))))
    assert (back.sing_as, back.formats, back.csv_tables) == (sung.READING, ("ustx", "lrc"), ("notes", "syllables"))
    assert replace(P.Settings(), **P.values_from_dict({"sing_as": "모름"})).sing_as == sung.TEXT
    assert all(replace(P.Settings(), **x.values).sing_as == sung.TEXT for kind in (P.SINGLE, P.HARMONY) for x in P.builtins(kind))


# --- 음소 시각 (v0.8.0) ----------------------------------------------------------------------


def test_phone_times_go_into_json_and_the_syllable_table_and_are_named_missing_elsewhere():
    from amp.lyrics import phones as PH

    ly, ns = sung_line("가나 사")
    first, last = ly.text.syllables[0].id, ly.text.syllables[-1].id
    k = ly.alignment.timing(first).start + 0.08
    done = PH.set_edge(PH.set_edge(ly, first, 0, k), last, 0, ly.alignment.timing(last).start + 0.1)
    base = region((ly, ns))
    plain, p = prep(base, timeline=X.REGION), prep(base.with_voice(replace(base.voices[0], lyrics=done)), timeline=X.REGION)
    rows = json.loads(one(p, "json").data)["voices"][0]["lyrics"]["syllables"]
    assert [q["symbols"] for q in rows[0]["phones"]] == [["k"], ["a"]] and rows[0]["phones"][0]["end"] == rows[0]["phones"][1]["start"] == round(k - 10.0, 4)
    assert rows[0]["phones"][0]["end_by"] == PH.USER and "phones" not in rows[1] and "phones" in rows[2]
    assert not any("음소" in x for x in one(p, "json").report.omitted)
    for fmt in (*READ, "lrc"):  # 못 담는 형식은 바이트가 그대로이고, 담지 못했다고 적는다
        a, b = one(plain, fmt), one(p, fmt)
        assert a.data == b.data, fmt
        assert any(x.startswith("음소 시각 2음절") for x in b.report.omitted) and not any("음소 시각" in x for x in a.report.omitted), fmt
    tables = lambda q: {f.path: f for f in X.build(replace(q, options=replace(q.options, csv_tables=("notes", "syllables"))), "csv")}  # noqa: E731
    a, b = tables(plain), tables(p)
    assert a["harmony_notes.csv"].data == b["harmony_notes.csv"].data and any("음소 시각" in x for x in b["harmony_notes.csv"].report.omitted)
    head, *body = list(csv.reader(io.StringIO(b["harmony_syllables.csv"].data.decode("utf-8-sig"))))
    assert head[-1] == "phones" and body[0][-1].startswith("k:0.5000-0.5800 a:0.5800-") and body[1][-1] == ""
    assert "phones" not in a["harmony_syllables.csv"].data.decode("utf-8-sig") and not any("음소 시각" in x for x in b["harmony_syllables.csv"].report.omitted)


def test_a_stale_phone_time_is_not_exported():
    from amp.lyrics import phones as PH

    ly, ns = sung_line("가나")
    sid = ly.text.syllables[0].id
    done = PH.set_edge(ly, sid, 0, ly.alignment.timing(sid).start + 0.08)
    moved = replace(done, alignment=done.alignment.with_timings({sid: SyllableTiming(10.9, 10.95, None, "user", "user", True)}))
    assert PH.problem(moved, sid)
    assert all("phones" not in s for s in json.loads(one(prep(region((moved, ns))), "json").data)["voices"][0]["lyrics"]["syllables"])
