"""scripts/compare_vox_midi.py: 원본과 VOX Factory 재내보내기 MIDI 비교."""

import importlib.util
import json
import pathlib

import mido
import pytest

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "compare_vox_midi.py"
SYLLABLES = [(62, "슬"), (64, "픈"), (65, "노"), (67, "래")] * 3


def _load():
    spec = importlib.util.spec_from_file_location("compare_vox_midi", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write(path, tpb=480, shift=0, lyric=lambda s: s, bend=True, shorten=0):
    """첫 음 틱 2344, 137 BPM, 12음. 8번째 음 뒤에만 2박 쉼, 나머지는 빈틈 0."""
    mid = mido.MidiFile(type=1, ticks_per_beat=tpb)
    meta = mido.MidiTrack()
    meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(137)))
    meta.append(mido.MetaMessage("time_signature", numerator=4, denominator=4))
    tr = mido.MidiTrack()
    mid.tracks += [meta, tr]
    k, ev, t = tpb / 480, [], 2344
    for i, (p, s) in enumerate(SYLLABLES):
        on, off = t, t + 240
        tk_on, tk_off = round((on + shift) * k), round((off + shift - shorten) * k)
        ev.append((tk_on, 1, mido.MetaMessage("lyrics", text=lyric(s).encode().decode("latin-1"))))
        ev.append((tk_on, 2, mido.Message("note_on", note=p, velocity=90)))
        ev.append((tk_off, 0, mido.Message("note_off", note=p, velocity=0)))
        if bend:
            ev.append((tk_on, 3, mido.Message("pitchwheel", pitch=100)))
        t = off + (960 if i == 7 else 0)
    ev.sort(key=lambda e: (e[0], e[1]))
    last = 0
    for tick, _, msg in ev:
        tr.append(msg.copy(time=tick - last))
        last = tick
    mid.save(path)
    return str(path)


def test_shifted_resolution_and_la(tmp_path, capsys, monkeypatch):
    a = _write(tmp_path / "a.mid")
    b = _write(tmp_path / "b.mid", tpb=960, shift=8 * 4 * 480, bend=False,
               lyric=lambda s: "la" if s == "노" else s)
    mod = _load()
    sa, sb = mod.summary(mod.load(a)), mod.summary(mod.load(b))
    assert sa["첫 음"].startswith("틱 2344 (마디 2의 1.88박)")
    assert "마디 10의 1.88박" in sb["첫 음"]
    assert (sa["빈틈 0인 쌍"], sb["빈틈 0인 쌍"]) == (10, 10)
    assert (sa["300ms 넘는 쉼"], sb["300ms 넘는 쉼"]) == (1, 1)
    assert (sa["피치 벤드"], sb["피치 벤드"]) == (12, 0)
    assert sb["가사 'la'류"] == 3
    monkeypatch.setattr("sys.argv", ["x", a, b])
    mod.main()
    out = capsys.readouterr().out
    assert "짝지은 음표: 12 / 원본 12 / VOX 12" in out
    assert "시작 차이(틱@480): 0인 음 12, 최대 |0|" in out
    assert "가사 같음: 9 / 12" in out
    assert "'노'→'la'×3" in out
    assert "유지 10, 깨짐 0" in out


def test_gaps_broken(tmp_path, capsys, monkeypatch):
    a = _write(tmp_path / "a.mid")
    b = _write(tmp_path / "b.mid", shorten=30)
    monkeypatch.setattr("sys.argv", ["x", a, b])
    _load().main()
    out = capsys.readouterr().out
    assert "길이 차이(틱@480): 0인 음 0, 최대 |30|" in out
    assert "유지 0, 깨짐 10" in out


def test_no_notes(tmp_path):
    path = tmp_path / "empty.mid"
    mido.MidiFile(type=1).save(path)
    with pytest.raises(SystemExit):
        _load().load(str(path))


def test_lyric_probes(tmp_path, monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location("make_vox_lyric_probes", SCRIPT.with_name("make_vox_lyric_probes.py"))
    probes = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probes)
    monkeypatch.setattr("sys.argv", ["x", str(tmp_path)])
    probes.main()
    mod = _load()
    got = {}
    for f in sorted(tmp_path.glob("*.mid")):
        mid = mido.MidiFile(f)
        names = [m.name for tr in mid.tracks for m in tr if m.type == "track_name"]
        f_ = mod.load(str(f))
        assert [n[0] for n in f_["notes"]] == [1920 + 480 * i for i in range(8)]
        got[f.name] = ([n[3] for n in f_["notes"]], [mod.meta_text(n) for n in names])
    ko = ["가", "나", "다", "마", "바", "사", "자", "차"]
    for name in ("P1_lyrics_utf8.mid", "P2_lyrics_cp949.mid", "P4_text_utf8.mid", "P7_type0_lyrics_utf8.mid"):
        assert got[name] == (ko, ["Vocal"])
    assert got["P3_lyrics_english.mid"][0][0] == "sun"
    for name in ("P5_trackname_utf8.mid", "P6_trackname_cp949.mid"):
        assert got[name] == ([None] * 8, ["가나다마바사자차"])
    raw = mido.MidiFile(tmp_path / "P6_trackname_cp949.mid").tracks[1][0].name.encode("latin-1")
    assert raw == "가나다마바사자차".encode("cp949")
    def uf(name):
        doc = json.loads((tmp_path / name).read_bytes().decode("utf-8"))
        (track,) = doc["project"]["tracks"]
        assert [(n["tickOn"], n["tickOff"]) for n in track["notes"]] == [(1920 + 480 * i, 2400 + 480 * i) for i in range(8)]
        return [n["lyric"] for n in track["notes"]], track["pitch"]

    assert uf("P8_ufdata.ufdata") == (ko, None)
    for name, mark in (("P9_ufdata_ext_dash.ufdata", "-"), ("P10_ufdata_ext_plus.ufdata", "+"),
                       ("P11_ufdata_ext_empty.ufdata", "")):
        assert uf(name) == (["가", mark, "나", mark, "다", "마", mark, "바"], None)
    lyrics, pitch = uf("P12_ufdata_pitch.ufdata")
    assert lyrics == ko and pitch["isAbsolute"] is True and pitch["values"][-1] is None
    assert pitch["ticks"] == sorted(set(pitch["ticks"])) and len(pitch["ticks"]) == len(pitch["values"])
    assert all(a != b for a, b in zip(pitch["values"], pitch["values"][1:]))  # 바뀌는 점만 (SONATLAS UFData와 같은 꼴)
    vals = [v for v in pitch["values"] if v is not None]
    assert min(vals) == 59.0 and max(vals) == 72.8
    # 5차: '아' C4 2마디 한 음, 피치 곡선만 도-미-솔-도
    for name, values, absolute in (("P13_pitch_abs_melody.ufdata", [60.0, 64.0, 67.0, 72.0, None], True),
                                   ("P14_pitch_rel_melody.ufdata", [0.0, 4.0, 7.0, 12.0, None], False),
                                   ("P15_pitch_none.ufdata", None, None)):
        doc = json.loads((tmp_path / name).read_bytes().decode("utf-8"))
        (track,) = doc["project"]["tracks"]
        assert [(n["key"], n["tickOn"], n["tickOff"], n["lyric"]) for n in track["notes"]] == [(60, 1920, 5760, "아")]
        if values is None:
            assert track["pitch"] is None
        else:
            assert track["pitch"] == {"ticks": [1920, 2880, 3840, 4800, 5760], "values": values, "isAbsolute": absolute}


def test_split_notes_are_recognised(tmp_path, capsys, monkeypatch):
    """원본 한 음을 같은 높이 조각 여럿으로 나눈 파일: 시작은 같고 길이만 다르며, 조각이 원래 구간을 덮는다."""
    a = _write(tmp_path / "a.mid")
    mid = mido.MidiFile(a)
    tr, out, t, done = mid.tracks[1], mido.MidiTrack(), 0, False
    for msg in tr:  # 첫 음(240틱)을 120 + 120으로 나눈다
        t += msg.time
        out.append(msg)
        if not done and msg.type == "note_on" and msg.velocity:
            out += [mido.Message("note_off", note=msg.note, velocity=0, time=120),
                    mido.Message("note_on", note=msg.note, velocity=90, time=0)]
            done = True
            next_shift = 120
            continue
        if done and next_shift and msg.type == "note_off":
            out[-1] = msg.copy(time=msg.time - next_shift)
            next_shift = 0
    mid.tracks[1] = out
    b = str(tmp_path / "b.mid")
    mid.save(b)
    monkeypatch.setattr("sys.argv", ["x", a, b])
    _load().main()
    text = capsys.readouterr().out
    assert "음표             | 12 | 13" in text
    assert "길이가 다른 음 1개 중 같은 높이 음표 여러 개로 원래 구간을 빈틈없이 덮는 음(나눈 음표) 1개, 조각으로 늘어난 음 1개" in text
    assert "유지 10, 깨짐 0" in text
