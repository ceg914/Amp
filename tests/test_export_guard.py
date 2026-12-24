"""내보내기 손실 차단 (v0.7.4.3): 겹친 음표·가사를 잃는 파일은 저장 전에 막고, 정상 입력은 막지 않는다."""

import io
import itertools
from dataclasses import replace

import mido
import numpy as np
import pytest

from amp.core.errors import ExportBlockedError
from amp.core.model import Note, Score
from amp.core.tempo import TempoMap, TempoPoint
from amp.export import guard as G
from amp.export import harmony_export as X
from amp.export import presets as P
from amp.export import single as S
from amp.export.common import ExportNote, ExportOptions, ExportReport, TickMap
from amp.export.files import midi_bytes, write_single
from amp.export.formats import midi_events
from amp.export.synth_prep import GUIDED, SynthPrep
from tests.export_songs import region, song
from tests.test_guided_prep import make

STRICT = SynthPrep(method=GUIDED, align_bars=False)
PREPS = {"none": None, "legacy": SynthPrep(align_bars=False), "strict": STRICT}
FORMATS = ("midi", "ufdata", "ustx", "musicxml")


def one(fmt, p, **kw):
    return S.build(fmt, p, ExportOptions(**kw), "곡")[0]


def pair(a, b, edited=("a", "b"), **kw):
    """두 음표 (시작, 끝, 높이)와 가사 가·나."""
    return make([("a", *a), ("b", *b)], [("가", a[0], ["a"]), ("나", b[0], ["b"])], edited=edited, **kw)


def intact(f, notes) -> bool:
    """독립된 읽기로 두 음표의 시작·끝·가사가 그대로인가."""
    got = sorted((round(a, 2), round(b, 2), k, ly) for a, b, k, ly in f.tracks[0].notes) if f.tracks else []
    return got == sorted(notes)


# --- 막아야 하는 것 ---------------------------------------------------------------------


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("prep", PREPS)
@pytest.mark.parametrize(("a", "b"), [((1.0, 1.6, 60), (1.4, 2.0, 60)), ((1.0, 2.0, 60), (1.3, 1.5, 60)), ((1.0, 1.6, 60), (1.0, 2.0, 60)),
                                      ((1.0, 1.6, 60), (1.4, 2.0, 64)), ((1.0, 1.6, 60), (1.0, 2.0, 64))],
                         ids=["같은음", "완전포함", "동시시작", "다른음", "다른음동시"])
def test_two_edited_notes_are_kept_whole_or_not_saved(tmp_path, a, b, prep, fmt):
    p = pair(a, b)
    f = one(fmt, p, synth=PREPS[prep])
    out = tmp_path / "곡.out"
    out.write_bytes(b"old")
    if intact(f, [(*a, "가"), (*b, "나")]) and not f.blocks:
        write_single([f], str(out))
        assert out.read_bytes() == f.data
        return
    assert f.blocks, "잃는 것이 있는데 막지 않음"
    with pytest.raises(ExportBlockedError) as e:
        write_single([f], str(out))
    assert out.read_bytes() == b"old" and list(tmp_path.iterdir()) == [out]  # 있던 파일은 그대로, 임시 파일도 없음
    assert {x for k in e.value.blocks for x in k.note_ids} <= {"a", "b"} and all(k.start >= 0.99 for k in e.value.blocks)


def test_different_pitches_overlap_is_fine_in_midi():
    """MIDI는 높이가 다른 두 음을 겹쳐 담는다: Strict에서 둘 다 그대로 저장한다."""
    a, b = (1.0, 1.6, 60), (1.4, 2.0, 64)
    for s in (None, STRICT):
        f = one("midi", pair(a, b), synth=s)
        assert f.blocks == () and intact(f, [(*a, "가"), (*b, "나")])


def test_same_start_lyrics_in_midi_are_not_swapped_silently():
    """같은 틱에서 시작하는 두 음의 가사 이벤트는 어느 음표의 것인지 남지 않는다."""
    f = one("midi", pair((1.0, 1.6, 60), (1.0, 2.0, 64)))
    assert {b.kind for b in f.blocks} == {G.LYRIC} and not any(b.fixable for b in f.blocks)


def test_edited_note_wins_over_an_automatic_one():
    """고친 음표는 그대로 두고 자동 음표를 옮긴다. 자동 음표가 사라지거나 음절을 잃으면 멈춘다."""
    f = one("ufdata", pair((1.0, 1.6, 60), (1.4, 2.0, 62), edited=("a",)), synth=STRICT)
    assert f.blocks == () and [(round(x[0], 2), round(x[1], 2)) for x in f.tracks[0].notes] == [(1.0, 1.6), (1.6, 2.0)]
    f = one("ufdata", pair((1.0, 2.0, 60), (1.3, 1.6, 62), edited=("a",)), synth=STRICT)  # 자동 음표가 들어갈 자리가 없다
    assert [b.kind for b in f.blocks] == [G.DROPPED] and f.blocks[0].note_ids[0] == "b" and not f.blocks[0].fixable
    p = make([("a", 1.0, 2.0, 60), ("b", 1.3, 1.6, 62)], [("가", 1.3, ["b"])], edited=("a",))
    f = one("ustx", p, synth=STRICT)
    assert f.blocks and not f.blocks[0].fixable


def test_legacy_does_not_silently_shorten_an_edited_note():
    p = pair((1.0, 1.6, 60), (1.5, 2.0, 62), edited=("a",))
    f = one("midi", p, synth=SynthPrep(align_bars=False))
    assert [(b.kind, b.cut) for b in f.blocks] == [(G.SHORTENED, (1.0, 1.6, 1.5))]
    p = pair((1.0, 1.6, 60), (1.5, 2.0, 62), edited=("b",))  # 자동 음표의 끝을 줄이는 것은 정리의 결과로 보여 준다
    f = one("midi", p, synth=SynthPrep(align_bars=False))
    assert f.blocks == () and any(c.kind == "length" for c in f.diffs[0].items)


def test_three_way_overlap_lists_every_cut_once():
    p = make([("a", 1.0, 2.0, 60), ("b", 1.2, 2.2, 60), ("c", 1.4, 2.4, 60)], [("가", 1.0, ["a"]), ("나", 1.2, ["b"]), ("다", 1.4, ["c"])], edited=("a", "b", "c"))
    f = one("midi", p)
    assert [(b.note_ids[0], tuple(round(x, 2) for x in b.cut)) for b in f.blocks] == [("a", (1.0, 2.0, 1.2)), ("b", (1.2, 2.2, 1.4))]
    f = one("midi", p, trim_overlaps=True)
    assert [(round(a, 2), round(b, 2), ly) for a, b, _k, ly in f.tracks[0].notes] == [(1.0, 1.2, "가"), (1.2, 1.4, "나"), (1.4, 2.4, "다")]


def test_rounding_to_the_same_tick_is_caught():
    """시각으로는 겹치지 않아도 틱으로 바꾸면 겹치는 아주 짧은 음."""
    p = pair((1.0, 1.0004, 60), (1.0004, 1.5, 60))
    f = one("midi", p)
    assert G.RESTART in {b.kind for b in f.blocks} and not all(b.fixable for b in f.blocks)
    p = pair((1.0, 1.5, 60), (1.5, 2.0, 60))  # 같은 틱에서 끝나고 시작하는 것은 겹침이 아니다
    f = one("midi", p)
    assert f.blocks == ()
    msgs = [(m.type, m.note) for m in mido.MidiFile(file=io.BytesIO(f.data)).tracks[1] if m.type.startswith("note")]
    assert msgs == [("note_on", 60), ("note_off", 60), ("note_on", 60), ("note_off", 60)]


def test_tempo_change_melisma_and_bend_do_not_trip_the_check():
    p = make([("a", 1.0, 1.5, 60), ("b", 1.5, 2.0, 62), ("c", 2.0, 3.0, 62)], [("가", 1.0, ["a", "b"]), ("나", 2.0, ["c"])], edited=("b",))
    p = replace(p, score=Score(TempoMap((TempoPoint(0.1, 97.3), TempoPoint(1.7, 141.9))), list(p.score.notes())))
    for fmt, prep, pitch in itertools.product(FORMATS, PREPS, ("none", "detailed")):
        assert one(fmt, p, synth=PREPS[prep], pitch=pitch, midi_extend_lyric="-").blocks == (), (fmt, prep, pitch)


def test_cp949_and_literal_marks_are_not_loss():
    p = make([("a", 1.0, 1.5, 60), ("b", 1.6, 2.0, 62), ("c", 2.1, 2.5, 62)], [("뷁", 1.0, ["a"]), ("-", 1.6, ["b"]), ("a", 2.1, ["c"])])
    for fmt in FORMATS:
        assert one(fmt, p, midi_lyric_encoding="cp949").blocks == (), fmt  # 못 쓰는 글자는 가사 확인 창이 따로 묻는다


# --- 동의 -----------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", ("midi", "ufdata", "ustx"))
def test_consent_covers_only_the_shown_cuts_and_those_bytes(tmp_path, fmt):
    p = pair((1.0, 1.6, 60), (1.4, 2.0, 60))
    before = [(n.id, n.start, n.end) for n in p.score.notes()]
    f = one(fmt, p)
    shown = G.agreed_cuts(G.pending([f]))
    new = one(fmt, p, trim_overlaps=True)
    given = G.consent([new], shown)
    out = tmp_path / "곡"
    write_single([new], str(out), given)
    a, b = new.tracks[0].notes
    assert out.read_bytes() == new.data and (round(a[1], 3), a[3], b[3]) == (1.4, "가", "나")
    assert [(n.id, n.start, n.end) for n in p.score.notes()] == before  # 프로젝트 음표는 그대로
    q = pair((1.0, 1.6, 60), (1.3, 2.0, 60))  # 음표를 고쳤다: 줄일 길이가 달라졌으니 앞의 동의는 듣지 않는다
    other = one(fmt, q, trim_overlaps=True)
    assert G.consent([other], shown) is None
    with pytest.raises(ExportBlockedError):
        write_single([other], str(out), given)
    assert out.read_bytes() == new.data


def test_what_cannot_be_trimmed_cannot_be_agreed_to(tmp_path):
    f = one("midi", pair((1.0, 1.6, 60), (1.0, 2.0, 60)))
    given = G.consent([f], G.agreed_cuts(f.blocks))
    with pytest.raises(ExportBlockedError):
        write_single([f], str(tmp_path / "x.mid"), given)
    assert list(tmp_path.iterdir()) == []


# --- 막지 말아야 하는 것 -------------------------------------------------------------------


def _clean(notes):
    ns = sorted(notes, key=lambda n: (n.start, n.pitch))
    return [replace(a, end=min(a.end, b.start)) if b is not None else a for a, b in itertools.zip_longest(ns, ns[1:])]


def _all_preps():
    yield from (None, SynthPrep(), SynthPrep(grid_beats=0.25), SynthPrep(keep_edited=False))
    for q in P.builtins(P.SINGLE):
        s = q.apply(P.program_default(P.SINGLE))
        if s.prep and s.synth.guided:
            yield s.synth


@pytest.mark.parametrize("seed", range(6))
def test_ordinary_songs_are_never_blocked(seed):
    p = song(seed)
    p = replace(p, score=Score(p.score.tempo, _clean(p.score.notes())))
    for s, fmt in itertools.product(_all_preps(), FORMATS):
        assert one(fmt, p, synth=s).blocks == (), (s, fmt)


def test_random_overlaps_are_blocked_exactly_when_something_is_lost():
    """무작위 겹침: 파일에서 고친 음표 하나라도 짧아지거나 빠지면 막고, 모두 그대로면 막지 않는다."""
    r = np.random.default_rng(7)
    hit = clear = 0
    for k in range(120):
        ns, t, steps = [], 0.5, ((1.0, 0.2), (0.0, 0.0), (1.0, 0.0)) if k % 3 else ((1.0, 0.0), (1.0, 0.2))  # 셋 중 하나는 겹치지 않는 곡
        for i in range(6):
            d = float(r.choice([0.2, 0.4, 0.8]))
            ns.append((f"n{i}", round(t, 3), round(t + d, 3), int(r.choice([60, 60, 62]))))
            m, more = steps[int(r.integers(0, len(steps)))]
            t += m * d + more if m or r.random() < 0.5 else d / 2
        p = make(ns, [(c, n[1], [n[0]]) for c, n in zip("가나다라마바", ns)], edited=[n[0] for n in ns], length=8.0)
        want = [(n[1], n[2], n[3], c) for c, n in zip("가나다라마바", ns)]
        for fmt in ("midi", "ufdata", "ustx"):
            f = one(fmt, p, synth=STRICT if k % 2 else None)
            got = sorted((round(a, 2), round(b, 2), k, ly) for a, b, k, ly in f.tracks[0].notes)
            same = got == sorted((round(a, 2), round(b, 2), k, c) for a, b, k, c in want)
            assert bool(f.blocks) != same, (fmt, want, got, f.blocks)
            hit, clear = hit + (not same), clear + same
    assert hit > 50 and clear > 50


# --- 화음 성부 ---------------------------------------------------------------------------


def _harmony(edit=None, **kw):
    reg, tempo, dur = region(1)
    vs = []
    for v in reg.voices:
        ns = _clean(v.notes)
        vs.append(replace(v, notes=tuple(edit(ns) if edit and v is reg.voices[0] else ns)))
    return X.prepare(replace(reg, voices=tuple(vs)), tempo, X.HarmonyExportOptions(**kw), dur, "곡")


def test_harmony_files_share_the_same_check(tmp_path):
    files = X.build_package(_harmony(), ("midi", "ustx", "ufdata", "musicxml"))
    assert not G.pending(files)
    assert X.write_package(files, tmp_path, "정상").is_dir()

    def clash(ns):
        n = next(n for n in ns if n.end - n.start > 0.5)
        return [*ns, Note("mine", n.start + 0.1, n.end + 0.05, n.pitch)]

    files = X.build_package(_harmony(clash), ("midi", "ustx", "ufdata", "musicxml", "json", "csv"))
    bad = {f.path for f in files if f.blocks}
    assert {"multitrack.mid", "multitrack.ustx", "multitrack.ufdata"} <= bad and not any(p.endswith((".json", ".csv")) for p in bad)
    assert len({f.path.split("/")[0] for f in files if "/" in f.path and f.blocks}) == 1  # 겹친 성부의 파일만
    with pytest.raises(ExportBlockedError):
        X.write_package(files, tmp_path, "막힘")
    assert [x.name for x in tmp_path.iterdir()] == ["정상"]
    left = G.pending(files)
    assert all(b.voice for b in left)
    if all(b.fixable for b in left):
        assert X.write_package(files, tmp_path, "막힘", given=G.consent(files, G.agreed_cuts(left))).is_dir()


def test_tracks_sharing_a_channel_are_caught():
    """성부마다 채널을 따로 쓰므로 같은 음이 겹쳐도 된다. 채널을 함께 쓰는 파일이면 잡는다."""
    p = _harmony()
    f = X.build(p, "midi")[0]
    raw = G.midi_notes(f.data)
    assert len({(n.track, n.channel) for n in raw}) == len(p.voices) and not any(n.restart for n in raw) and all(n.off is not None for n in raw)
    tm, o = TickMap([(0.0, 120.0)]), ExportOptions()
    one_, two = [ExportNote("x", 1.0, 2.0, 60, "가")], [ExportNote("y", 1.5, 2.5, 60, "나")]
    tracks = [("Voice 01", one_), ("Voice 02", two)]
    for ch, kinds in ((1, []), (0, [G.RESTART])):
        ev = [midi_events(ns, None, tm, o, ExportReport("MIDI"), name, c)[0] for (name, ns), c in zip(tracks, (0, ch))]
        got = G.midi_ticks(midi_bytes("t", tm, 4, 4, ev), tm, tracks, o)
        assert [b.kind for b in got] == kinds
        assert not kinds or (got[0].voice == "Voice 01" and "Voice 02" in got[0].text and not got[0].fixable)


def test_unclosed_note_is_reported():
    p = pair((1.0, 1.6, 60), (1.7, 2.0, 62))
    f = one("midi", p)
    mid = mido.MidiFile(file=io.BytesIO(f.data))
    mid.tracks[1][:] = [m for m in mid.tracks[1] if not (m.type == "note_off" and m.note == 62)]
    buf = io.BytesIO()
    mid.save(file=buf)
    raw = G.midi_notes(buf.getvalue())
    assert [n.off is None for n in raw] == [False, True]


# --- 쓰기 실패 --------------------------------------------------------------------------


def test_failed_save_puts_every_file_back(tmp_path, monkeypatch):
    from amp.core.errors import StorageError
    from amp.export import files as FL

    p = pair((1.0, 1.6, 60), (1.7, 2.0, 62))
    files = S.build("csv", p, ExportOptions(), "곡")
    a, b = tmp_path / "곡.csv", tmp_path / "곡-syllables.csv"
    a.write_bytes(b"old a")
    b.write_bytes(b"old b")
    real, calls = FL.replace_file, []

    def broken(tmp, path):
        calls.append(path)
        if len(calls) == 2:
            raise StorageError("쓸 수 없음")
        real(tmp, path)

    monkeypatch.setattr(FL, "replace_file", broken)
    with pytest.raises(StorageError):
        write_single(files, str(a))
    assert (a.read_bytes(), b.read_bytes()) == (b"old a", b"old b") and len(list(tmp_path.iterdir())) == 2
