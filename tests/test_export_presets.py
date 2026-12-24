"""내보내기 프리셋과 설정 파일 (v0.7.4.2)."""

import json
from dataclasses import replace

import pytest

from amp.core.errors import ProjectFormatError
from amp.core.protect import BREATH, REST, ProtectState, new_span
from amp.export import presets as P
from amp.export import single as S
from amp.export.common import ExportOptions
from amp.export.synth_prep import STRICT, SynthPrep
from amp.project import schema
from tests.export_songs import song


def opts(s: P.Settings, fmt: str) -> ExportOptions:
    return ExportOptions(lyrics=s.lyrics, pitch=s.pitch, synth=s.synth if s.prep else None, extend_lyric=s.extend_ufdata, midi_extend_lyric=s.extend_midi)


def by_id(kind=P.SINGLE):
    return {p.id: p for p in P.builtins(kind)}


def test_builtin_presets_follow_the_spec():
    b = by_id()
    assert set(b) == {"original", "natural", "clean", "vox_factory", "openutau", "legacy"}
    base = P.program_default(P.SINGLE)
    for p in b.values():
        s = p.apply(base)
        assert p.matches(s) and s.preset == p.id and p.about
        if p.id != "legacy":
            assert s.synth.guided and s.synth.edit_level == STRICT and s.synth.protect_confirmed and s.synth.grid_beats == 0
    o = b["original"].apply(base).synth
    assert (o.min_note_s, o.legato_gap_s, o.other_gap_s, o.split_syllables) == (0, 0, 0, False)
    assert b["vox_factory"].apply(base).fmt == "ufdata" and b["openutau"].apply(base).fmt == "ustx"
    v = by_id(P.HARMONY)["vox_factory"].apply(P.program_default(P.HARMONY))
    assert v.formats == ("ufdata",) and v.individual and not v.combined and v.pitch == "none" and v.synth.split_syllables


def test_legacy_is_what_the_old_dialogs_started_with():
    assert by_id()["legacy"].apply(P.program_default(P.SINGLE)).synth == SynthPrep() and P.program_default(P.SINGLE).prep
    assert not P.program_default(P.HARMONY).prep and not by_id(P.HARMONY)["legacy"].apply(P.program_default(P.HARMONY)).prep


@pytest.mark.parametrize("seed", range(4))
def test_original_fidelity_keeps_every_time(seed):
    p = song(seed)
    # 겹친 음은 한 트랙에 둘 수 없어 앞 음의 끝을 줄이거나, 앞이 고친 음표면 뒤 음의 시작을 민다. 어느 쪽과도 겹치지 않은 음표만 견준다
    ns = sorted(p.score.notes(), key=lambda n: n.start)
    free = [n for i, n in enumerate(ns) if (i + 1 == len(ns) or n.end <= ns[i + 1].start) and (i == 0 or ns[i - 1].end <= n.start)]
    assert len(free) > 40
    s = by_id()["original"].apply(P.program_default(P.SINGLE))
    for fmt in ("midi", "ufdata", "ustx"):
        f = S.build(fmt, S.snapshot(p), opts(s, fmt))[0]
        got = [(a, b, k) for a, b, k, _l in f.tracks[0].notes]
        assert len(got) == len(ns)
        for n in free:
            assert any(abs(a - n.start) < .002 and abs(b - n.end) < .002 and k == n.pitch for a, b, k in got), (fmt, n)
        assert f.diffs[0].filled == f.diffs[0].split == f.diffs[0].merged == 0


@pytest.mark.parametrize("pid", ["natural", "clean", "vox_factory", "openutau"])
def test_presets_keep_confirmed_breaths_and_edited_notes(pid):
    for seed in range(4):
        p = song(seed)
        ns = sorted(p.score.notes(), key=lambda n: n.start)
        gaps = [(a.end, b.start) for a, b in zip(ns, ns[1:]) if b.start - a.end > 0.05]
        spans = [new_span(a, b, BREATH if i % 2 else REST) for i, (a, b) in enumerate(gaps[:6])]
        q = S.snapshot(replace(p, protect=ProtectState(tuple(spans))))
        s = by_id()[pid].apply(P.program_default(P.SINGLE))
        for fmt in ("midi", "ufdata", "ustx", "musicxml"):
            d = S.build(fmt, q, opts(s, fmt))[0].diffs[0]
            if fmt != "musicxml":  # MusicXML은 형식이 16분음표 격자다
                assert not d.invaded and sum(d.preserved.values()) == len(spans) and not d.edited_changed, (seed, fmt)


def test_custom_presets_round_trip_and_survive_bad_neighbours(tmp_path):
    base = replace(P.program_default(P.SINGLE), transpose=-3, synth=SynthPrep(legato_gap_s=0.2, split_syllables=False), encoding="cp949")
    c = P.custom("  내 설정  ", base)
    assert c.name == "내 설정" and not c.builtin and "transpose" not in c.values and c.apply(P.program_default(P.SINGLE)).transpose == 0
    path = tmp_path / "p.json"
    P.write_preset(c, path)
    d = json.loads(path.read_text(encoding="utf-8"))
    assert d["schema"] == schema.EXPORT_PRESET and d["schema_version"] == 1
    got = P.read_preset(path)
    assert got.values == c.values and got.name == c.name and got.id != c.id  # 가져온 것은 새 프리셋이다
    newer = {**d, "schema_version": 99}
    ps, kept = P.load_presets(json.dumps([P.preset_to_dict(c), newer, "쓰레기"]))
    assert [p.id for p in ps] == [c.id] and kept == [newer, "쓰레기"]


@pytest.mark.parametrize("text", ["", "{", "[]", '{"schema":"다른 것"}', '{"schema":"sonatlas.export_preset","schema_version":1,"values":{}}',
                                  '{"schema":"sonatlas.export_preset","schema_version":2,"values":{"fmt":"midi"}}'])
def test_unreadable_preset_files_say_why(tmp_path, text):
    f = tmp_path / "x.json"
    f.write_text(text, encoding="utf-8")
    with pytest.raises(ProjectFormatError):
        P.read_preset(f)


def test_wrong_values_fall_back_to_defaults():
    v = P.values_from_dict({"fmt": "exe", "pitch": 3, "prep": "yes", "transpose": 1e9, "formats": ["midi", "exe"], "모름": 1,
                            "synth": {"min_note_s": -5, "legato_gap_s": 99, "grid_beats": 0.3, "method": "guided", "align_bars": 0}})
    assert v == {"transpose": 24, "formats": ("midi",), "synth": SynthPrep(method="guided", min_note_s=0.0, legato_gap_s=1.0)}


def test_project_settings_file(tmp_path):
    path = tmp_path / "export_settings.json"
    assert P.load_project(path) == P.ProjectSettings()
    c = P.custom("내 것", P.program_default(P.SINGLE))
    s = P.ProjectSettings(replace(P.program_default(P.SINGLE), preset=c.id, fmt="midi", lyrics=False), None, {"region_001": ("v1",)}, [c])
    assert P.save_project(path, s)
    got = P.load_project(path)
    assert got.single == s.single and got.harmony is None and got.excluded == s.excluded and got.presets == [c] and not got.problem


def test_newer_or_broken_settings_are_not_lost(tmp_path):
    path = tmp_path / "export_settings.json"
    newer = json.dumps({"schema": schema.EXPORT_SETTINGS, "schema_version": 9, "single": {"fmt": "midi"}})
    path.write_text(newer, encoding="utf-8")
    s = P.load_project(path)
    assert not s.writable and s.single is None and not P.save_project(path, s) and path.read_text(encoding="utf-8") == newer
    path.write_text("{깨짐", encoding="utf-8")
    s = P.load_project(path)
    assert s.writable and s.problem
    s.single = P.program_default(P.SINGLE)
    assert P.save_project(path, s) and (tmp_path / "export_settings.broken.json").read_text(encoding="utf-8") == "{깨짐"
    assert P.load_project(path).single == s.single
