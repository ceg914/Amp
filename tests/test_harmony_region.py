"""v0.7.4 화음 구간: 분석 → 성부 → 편집 → 재분석 → 저장·복구. 소리는 모두 합성이다."""

import json
from dataclasses import replace

import numpy as np
import pytest
import soundfile as sf

from amp.core.errors import AnalysisCancelled, EditError
from amp.core.model import Project, Score
from amp.devtools import harmony_eval as H
from amp.engine.harmony import analysis as HA
from amp.engine.harmony import compare as HC
from amp.engine.harmony import edits as E
from amp.engine.harmony import intervals as IV
from amp.engine.harmony import match as MT
from amp.engine.harmony import state as ST
from amp.engine.pitch_runs import PitchInput
from amp.lyrics import linking, ops
from amp.lyrics.model import LyricsState


@pytest.fixture(scope="module")
def two():
    """두 성부 합성 (개발용 자료)."""
    c = H.make_case("두 성부", "dev", 0)
    return c, HA.analyze_array(c.y, H.SR, HA.HarmonySettings(max_voices=3))


@pytest.fixture(scope="module")
def three():
    c = H.make_case("세 성부", "dev", 0)
    return c, HA.analyze_array(c.y, H.SR, HA.HarmonySettings(max_voices=4))


def region_of(result):
    return ST.region_from_result("region_001", result)


def notes_key(region):
    return {v.voice_id: [(n.id, n.start, n.end, n.pitch) for n in v.notes] for v in region.voices}


def all_ids(region):
    return [n.id for v in region.voices for n in v.notes]


def lyrics_for(voice, text):
    st = ops.apply_text(LyricsState(), text)
    return linking.link_sequential(st, [s.id for s in st.text.syllables], list(voice.notes))


# --- 분석 결과 --------------------------------------------------------------------------


def test_two_voice_region_has_independent_voices(two):
    c, r = two
    assert len(r.voices) == 2
    assert r.voices[0].f0_hz.shape == r.voices[1].f0_hz.shape == r.times().shape
    assert all(v.notes for v in r.voices)
    s = H.score([v.f0_hz for v in r.voices], [v.flags for v in r.voices],
                [[(n.start, n.end, n.pitch) for n in v.notes] for v in r.voices], c)
    assert s["acc_n"] / s["acc_d"] > 0.9
    assert len({n.id for v in r.voices for n in v.notes}) == sum(len(v.notes) for v in r.voices)


def test_region_result_stays_inside_selection(two):
    c, _ = two
    r = HA.analyze_array(c.y, H.SR, HA.HarmonySettings(), 1.0, 2.5)
    assert r.start == 1.0 and r.end == 2.5 and r.start_frame == 100 and r.frames == 151
    for v in r.voices:
        for n in v.notes:
            assert 1.0 - 1e-9 <= n.start < n.end <= 2.5 + 1e-9
            i = v.info[n.id]
            if i.clipped in ("start", "both"):  # 잘린 음표는 문맥에서 본 원래 시작을 함께 적는다
                assert "clipped" in i.reasons and (i.est_start is None or i.est_start < 1.0)


def test_region_length_limits(two):
    c, _ = two
    with pytest.raises(ValueError, match="짧습니다"):
        HA.analyze_array(c.y, H.SR, HA.HarmonySettings(), 1.0, 1.1)
    with pytest.raises(ValueError, match="깁니다"):
        HA.check_region(0, 400, 500)


def test_silence_does_not_invent_voices():
    r = HA.analyze_array(np.zeros(3 * 16000, np.float32), 16000)
    assert r.voices == ()


def test_unusable_backend_is_refused(two):
    c, _ = two
    with pytest.raises(ValueError, match="실행할 수 없습니다"):
        HA.analyze_array(c.y, H.SR, HA.HarmonySettings(backend="m0tet"))


def test_scores_are_not_called_probabilities(two):
    _, r = two
    infos = [i for v in r.voices for i in v.info.values()]
    assert infos and all(i.score is None or 0 <= i.score <= 1 for i in infos)
    assert "확률이 아니다" in HA.NoteInfo.__doc__


# --- 대응 관계 --------------------------------------------------------------------------


def test_slot_numbers_do_not_make_results_different(three):
    _, r = three
    F = np.stack([v.f0_hz for v in r.voices]).astype(float)
    pairs = MT.match_voices(F, F[::-1])
    assert [(p.a, p.b) for p in pairs] == [(i, len(F) - 1 - i) for i in range(len(F))]
    swapped = replace(r, voices=r.voices[::-1])
    d = HC.compare(HC.side_of_result(r, "A"), HC.side_of_result(swapped, "B"))
    assert not d["differences"] and d["notes_only_a"] == d["notes_only_b"] == 0 and d["onset_diff_ms"] == 0


def test_one_voice_is_not_matched_twice():
    f = np.full((1, 100), 220.0)
    two_same = np.vstack([f, f])
    assert len(MT.match_voices(two_same, f)) == 1


# --- 작업본과 상태 ----------------------------------------------------------------------


def test_working_copy_starts_equal_to_auto_result(two):
    _, r = two
    reg = region_of(r)
    for v, a in zip(reg.voices, r.voices):
        assert [n.id for n in v.notes] == [n.id for n in a.notes]
        assert all(reg.note_status(v, n) == "original" for n in v.notes)
        assert np.array_equal(v.curve.f0_hz, a.f0_hz, equal_nan=True)


def test_note_states(two):
    _, r = two
    reg = region_of(r)
    v = reg.voices[0]
    n = v.notes[0]
    moved = replace(v, notes=(n.with_(pitch=n.pitch + 1),) + v.notes[1:])
    reg2 = reg.with_voice(moved)
    assert reg2.note_state(moved, moved.notes[0]) == ST.EDITED
    reg3 = reg2.with_marks({n.id: ST.CONFIRMED})
    assert reg3.note_state(moved, moved.notes[0]) == ST.CONFIRMED
    reg4 = reg.with_marks({n.id: ST.EXCLUDED})
    assert n.id not in [x.id for x in reg4.used_notes(v)] and n.id in [x.id for x in reg4.voices[0].notes]
    assert set(ST.STATE_LABELS) >= {ST.AUTO, ST.REVIEW, ST.UNCERTAIN, ST.EDITED, ST.CONFIRMED, ST.EXCLUDED, ST.REDO}


def test_info_follows_split_merge_and_move(two):
    from amp.core import editing

    _, r = two
    reg = region_of(r)
    v = reg.voices[0]
    n = v.notes[0]
    left, right = editing.split_note(n, (n.start + n.end) / 2)
    assert reg.info(left) == reg.info(right) == r.voices[0].info[n.id]
    both = editing.merge_notes([left, right])
    assert reg.info(both) is not None
    m = E.move_notes(reg, [n.id], reg.voices[1].voice_id)
    got = next(x for x in m.voices[1].notes if x.id == n.id)
    assert m.info(got) == r.voices[0].info[n.id]


# --- 편집 --------------------------------------------------------------------------------


def test_move_notes_takes_curve_and_lyrics(two):
    _, r = two
    reg = region_of(r)
    a, b = reg.voices
    words = " ".join("가나다라마바사아자차카타파하"[i % 14] for i in range(len(a.notes)))
    reg = reg.with_voice(replace(a, lyrics=lyrics_for(a, words)))
    n = a.notes[1]
    m = E.move_notes(reg, [n.id], b.voice_id)
    va, vb = m.voices
    assert n.id not in {x.id for x in va.notes} and n.id in {x.id for x in vb.notes}
    assert sorted(all_ids(m)) == sorted(all_ids(reg))
    mid = int((n.start + n.end) / 2 * 100) - reg.start_frame
    assert np.isnan(va.curve.f0_hz[mid])
    assert vb.lyrics.alignment.note_to_syllables.get(n.id) and not va.lyrics.alignment.note_to_syllables.get(n.id)
    assert len(va.lyrics.text.syllables) + len(vb.lyrics.text.syllables) == len(a.notes)
    assert m.note_status(vb, next(x for x in vb.notes if x.id == n.id)) == "modified"


def test_word_is_not_cut_when_only_part_of_its_notes_move(two):
    _, r = two
    reg = region_of(r)
    a, b = reg.voices
    st = lyrics_for(a, "사랑해요")
    reg = reg.with_voice(replace(a, lyrics=st))
    m = E.move_notes(reg, [a.notes[0].id], b.voice_id)
    assert m.voices[0].lyrics.text.text == "사랑해요" and m.voices[1].lyrics.is_empty
    assert not m.voices[0].lyrics.alignment.note_to_syllables.get(a.notes[0].id)


def test_merge_keeps_every_note_and_warns(three):
    _, r = three
    reg = region_of(r)
    a, b = reg.voices[0], reg.voices[1]
    twin = a.notes[0].with_(id="twin", origin_ids=())
    reg = reg.with_voice(replace(b, notes=b.notes + (twin,)))
    p = E.merge_preview(reg, a.voice_id, b.voice_id)
    assert (a.notes[0].id, "twin") in p.duplicates and p.overlaps >= 1 and "지우지 않고" in p.text()
    m = E.merge_voices(reg, a.voice_id, b.voice_id)
    assert len(m.voices) == 2 and sorted(all_ids(m)) == sorted(all_ids(reg))
    assert np.array_equal(np.isfinite(m.voice(a.voice_id).curve.f0_hz), np.isfinite(a.curve.f0_hz) | np.isfinite(b.curve.f0_hz))


def test_split_makes_a_new_voice(two):
    _, r = two
    reg = region_of(r)
    v = reg.voices[0]
    ids = [n.id for n in v.notes[:2]]
    m, vid = E.split_voice(reg, v.voice_id, ids)
    assert [x.voice_id for x in m.voices][1] == vid and [n.id for n in m.voice(vid).notes] == ids
    assert sorted(all_ids(m)) == sorted(all_ids(reg))
    with pytest.raises(EditError, match="일부만"):
        E.split_voice(reg, v.voice_id, [n.id for n in v.notes])


def test_swap_only_inside_range_and_twice_is_identity(two):
    _, r = two
    reg = region_of(r)
    a, b = reg.voices
    t0, t1 = a.notes[1].start, a.notes[3].end
    m = E.swap_voices(reg, a.voice_id, b.voice_id, t0, t1)
    na, nb = m.voices
    inside = {n.id for n in E.notes_in_span(a.notes, t0, t1)}
    assert inside and inside <= {n.id for n in nb.notes}
    assert [n.id for n in a.notes if n.id not in inside] == [n.id for n in na.notes if n.id in {x.id for x in a.notes}]
    out = np.arange(reg.frames) < int(t0 * 100) - reg.start_frame - 30
    assert np.array_equal(na.curve.f0_hz[out], a.curve.f0_hz[out], equal_nan=True)
    back = E.swap_voices(m, a.voice_id, b.voice_id, t0, t1)
    assert notes_key(back) == notes_key(reg)


def test_locked_voice_refuses_edits(two):
    _, r = two
    reg = region_of(r)
    a, b = reg.voices
    reg = reg.with_voice(replace(a, locked=True))
    for f in (lambda: E.move_notes(reg, [a.notes[0].id], b.voice_id), lambda: E.merge_voices(reg, b.voice_id, a.voice_id),
              lambda: E.swap_voices(reg, a.voice_id, b.voice_id, 0, 5), lambda: E.delete_voice(reg, a.voice_id)):
        with pytest.raises(EditError, match="잠겨"):
            f()


# --- 재분석 ------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def again(two):
    """같은 소리의 다른 설정 결과 (id는 모두 새것)."""
    c, _ = two
    return HA.analyze_array(c.y, H.SR, HA.HarmonySettings(max_voices=3, sensitivity="high"))


def edited(reg):
    """첫 성부: 음표 하나 고침, 하나 확정, 하나 직접 추가."""
    v = reg.voices[0]
    ns = list(v.notes)
    ns[0] = ns[0].with_(pitch=ns[0].pitch + 2)
    extra = ns[1].with_(id="mine", pitch=ns[1].pitch + 12, origin_ids=())
    reg = reg.with_voice(replace(v, notes=tuple(ns) + (extra,)))
    return reg.with_marks({ns[2].id: ST.CONFIRMED}), ns[0], ns[2], extra


def test_separate_keeps_working_copy(two, again):
    reg = region_of(two[1])
    p = E.apply_result(reg, again, E.SEPARATE)
    assert notes_key(p.region) == notes_key(reg) and len(p.region.results) == 2 and p.region.active_result == reg.active_result


@pytest.mark.parametrize("mode", [E.AUTO_ONLY, E.PROTECT])
def test_reanalysis_protects_user_work(two, again, mode):
    reg, fixed, confirmed, extra = edited(region_of(two[1]))
    p = E.apply_result(reg, again, mode)
    ids = set(all_ids(p.region))
    assert {fixed.id, confirmed.id, extra.id} <= ids
    v = p.region.voice(reg.voices[0].voice_id)
    assert next(n for n in v.notes if n.id == fixed.id) == fixed
    assert p.removed_edited == 0 and p.added > 0 and p.region.marks[confirmed.id] == ST.CONFIRMED
    kept = [n for n in v.notes if n.id in {fixed.id, confirmed.id}]
    for n in v.notes:  # 지킨 음표 위에 새 음표가 겹쳐 들어오지 않는다
        if n not in kept and n.id != extra.id:
            assert all(E._ov(n, k) <= E.OVERLAP_LIMIT * n.duration + 1e-9 for k in kept)


def test_replace_all_reports_lost_edits(two, again):
    reg, fixed, confirmed, extra = edited(region_of(two[1]))
    p = E.apply_result(reg, again, E.REPLACE)
    assert not {fixed.id, confirmed.id, extra.id} & set(all_ids(p.region))
    assert p.removed_edited == 3 and "직접 고치거나" in p.text()
    assert len(p.region.voices) == len(again.voices)
    assert p.region.voices[0].voice_id == reg.voices[0].voice_id  # 대응하는 성부는 이름·색을 이어받는다


def test_partial_reanalysis_never_touches_outside(two):
    c, r = two
    reg = region_of(r)
    part = HA.analyze_array(c.y, H.SR, HA.HarmonySettings(max_voices=3, sensitivity="high"), 1.5, 3.0)
    for mode in (E.AUTO_ONLY, E.PROTECT, E.REPLACE):
        p = E.apply_result(reg, part, mode)
        for v in reg.voices:
            w = p.region.voice(v.voice_id)
            before = [n for n in v.notes if n.start < 1.5 or n.end > 3.0]
            assert [n for n in w.notes if n.start < 1.5 - 1e-9 or n.end > 3.0 + 1e-9] == before
            out = np.r_[0:150 - reg.start_frame, 301 - reg.start_frame:reg.frames]
            assert np.array_equal(w.curve.f0_hz[out], v.curve.f0_hz[out], equal_nan=True)


def test_locked_voice_survives_full_replace(two, again):
    reg = region_of(two[1])
    v = replace(reg.voices[0], locked=True)
    p = E.apply_result(reg.with_voice(v), again, E.REPLACE)
    assert p.region.voices[0].notes == v.notes and p.locked == (v.name,)


def test_moved_note_is_not_doubled_by_reanalysis(two, again):
    reg = region_of(two[1])
    n = reg.voices[0].notes[2]
    m = E.move_notes(reg, [n.id], reg.voices[1].voice_id)
    p = E.apply_result(m, again, E.PROTECT)
    same = [x for v in p.region.voices for x in v.notes if E.same_note(x, n)]
    assert [x.id for x in same] == [n.id]


# --- 음정·비교 ---------------------------------------------------------------------------


def test_interval_names():
    want = {0: "유니즌", 1: "단2도", 2: "장2도", 3: "단3도", 4: "장3도", 5: "완전4도", 6: "트라이톤", 7: "완전5도", 8: "단6도", 9: "장6도",
            10: "단7도", 11: "장7도", 12: "옥타브"}
    assert all(IV.interval_name(k) == v == IV.interval_name(-k) for k, v in want.items())
    assert "복합" in IV.interval_name(16) and "장10도" in IV.interval_name(16)


def test_interval_segments_match_notes(two):
    _, r = two
    reg = region_of(r)
    a, b = reg.voices
    segs = IV.segments(reg, a.voice_id, b.voice_id)
    assert segs and all(s.cents is None or abs(s.cents - 100 * s.semitones) < 60 for s in segs)
    d = IV.distribution(segs)
    assert abs(sum(x[1] for x in d) - sum(s.duration for s in segs)) < 0.01
    one = IV.of_notes(reg, segs[0].note_a, segs[0].note_b)
    assert one["name"] == segs[0].name and one["semitones"] == segs[0].semitones


def test_compare_before_and_after_edit(two):
    _, r = two
    reg = region_of(r)
    v = reg.voices[0]
    reg2 = reg.with_voice(replace(v, notes=(v.notes[0].with_(pitch=v.notes[0].pitch + 3),) + v.notes[1:]))
    d = HC.compare(HC.side_of_result(r, "자동"), HC.side_of_region(reg2, "교정 후"))
    assert d["notes_only_a"] == d["notes_only_b"] == 1 and d["a"]["voices"] == d["b"]["voices"] == 2
    json.dumps(d)


# --- 저장 --------------------------------------------------------------------------------


@pytest.fixture
def folder(tmp_path, wav_file):
    from amp.project.workspace import create_project

    return create_project(wav_file, tmp_path / "프로젝트 모음", "화음 시험 곡")


def rich_state(r, again):
    reg, *_ = edited(region_of(r))
    a, b = reg.voices
    reg = reg.with_voice(replace(b, name="윗소리 성부", color="#123456", mute=True, lyrics=lyrics_for(b, "우리 노래")))
    reg = E.apply_result(reg, again, E.SEPARATE).region
    reg = E.swap_voices(reg, a.voice_id, b.voice_id, b.notes[-1].start, b.notes[-1].end)
    return ST.HarmonyState().with_region(reg)


def assert_same_state(a, b):
    assert [r.region_id for r in a.regions] == [r.region_id for r in b.regions]
    for x, y in zip(a.regions, b.regions):
        assert notes_key(x) == notes_key(y)
        assert [r.result_id for r in x.results] == [r.result_id for r in y.results] and x.active_result == y.active_result
        assert {k: v for k, v in x.marks.items()} == y.marks
        for v, w in zip(x.voices, y.voices):
            assert (v.name, v.color, v.mute, v.locked, v.sources, v.curve_edited) == (w.name, w.color, w.mute, w.locked, w.sources, w.curve_edited)
            assert np.allclose(v.curve.f0_hz, w.curve.f0_hz, atol=0.01, equal_nan=True)
            assert v.lyrics.text == w.lyrics.text and v.lyrics.alignment.links == w.lyrics.alignment.links
            assert [x.note_state(v, n) for n in v.notes] == [y.note_state(w, n) for n in w.notes]


def test_save_and_reopen_folder(folder, two, again):
    from amp.project.workspace import open_folder

    st = rich_state(two[1], again)
    p = Project(score=Score(), harmony=st)
    folder.save(p)
    root = folder.paths.harmony
    assert (root / "manifest.json").exists() and (root / "region_001" / "region.json").exists()
    got, report = open_folder(folder.root)[0].load_project()
    assert not report.warnings
    assert_same_state(st, got.harmony)
    before = {f: f.read_bytes() for f in root.rglob("*") if f.is_file()}
    folder.save(p)  # 다시 저장해도 자동 결과 파일은 그대로다
    assert all(f.read_bytes() == d for f, d in before.items() if "results" in f.parts)


def test_autosave_member_round_trip(tmp_path, two, again):
    from amp.storage.project_file import load_project, save_project

    st = rich_state(two[1], again)
    save_project(Project(harmony=st), str(tmp_path / "복구.amp"))
    assert_same_state(st, load_project(str(tmp_path / "복구.amp")).harmony)


def test_project_without_harmony_makes_no_files(folder):
    folder.save(Project())
    assert not folder.paths.harmony.exists()
    assert folder.load_project()[0].harmony is None


def test_damaged_files_keep_everything_else(folder, two, again):
    st = rich_state(two[1], again)
    second = replace(ST.region_from_result("region_002", ST.reissue(two[1])), name="둘째")
    st = st.with_region(second)
    folder.save(Project(harmony=st))
    root = folder.paths.harmony
    rid = st.region("region_001").results[1].result_id
    (root / "region_001" / "results" / f"{rid}.npz").write_bytes(b"broken")
    (root / "region_002" / "region.json").write_text("{", encoding="utf-8")
    p, report = folder.load_project()
    assert [r.region_id for r in p.harmony.regions] == ["region_001"] and len(report.warnings) == 2
    assert p.harmony.regions[0].missing == (rid,) and p.harmony.new_region_id() == "region_003"
    folder.save(p)  # 읽지 못한 것도 목록에서 사라지지 않는다
    m = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert {x["region_id"] for x in m["regions"]} == {"region_001", "region_002"}
    r1 = json.loads((root / "region_001" / "region.json").read_text(encoding="utf-8"))
    assert rid in r1["results"]


def test_region_backup_is_used(folder, two, again):
    st = rich_state(two[1], again)
    folder.save(Project(harmony=st))
    reg = st.regions[0]
    folder.save(Project(harmony=st.with_region(replace(reg, name="바뀐 이름"))))
    f = folder.paths.harmony / "region_001" / "region.json"
    f.write_text("", encoding="utf-8")
    p, _ = folder.load_project()
    assert p.harmony.regions[0].name == reg.name


def test_external_change_is_a_conflict(folder, two, again):
    from amp.core.errors import SaveConflictError

    st = rich_state(two[1], again)
    folder.save(Project(harmony=st))
    f = folder.paths.harmony / "region_001" / "region.json"
    f.write_text(f.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(SaveConflictError, match="region_001"):
        folder.save(Project(harmony=st))


def test_reissued_result_has_no_shared_ids(two):
    r = two[1]
    c = ST.reissue(r)
    assert not {n.id for v in r.voices for n in v.notes} & {n.id for v in c.voices for n in v.notes}
    assert [list(v.info.values()) for v in c.voices] == [list(v.info.values()) for v in r.voices]


# --- 실행·캐시·취소 -----------------------------------------------------------------------


@pytest.fixture
def pitch_input(tmp_path, two):
    path = tmp_path / "한글 폴더" / "보컬 소리.wav"
    path.parent.mkdir()
    sf.write(path, two[0].y, H.SR)
    return PitchInput(str(path), "vocals", "stems:x", "hash123", "src", len(two[0].y) / H.SR, "보컬")


def test_worker_result_is_cached(tmp_path, pitch_input):
    from amp.engine.harmony import run as R
    from amp.engine.worker_client import run_worker

    calls = []

    def runner(cmd, args, *rest):
        calls.append(cmd)
        return run_worker(cmd, args, *rest)

    s = HA.HarmonySettings(max_voices=3)
    a = R.run_region(pitch_input, 0.5, 4.0, s, runner, tmp_path / "cache")
    b = R.run_region(pitch_input, 0.5, 4.0, s, runner, tmp_path / "cache")
    assert calls == ["harmony_region"] and a.result_id == b.result_id and b.meta["reused"] and not a.meta["reused"]
    assert a.meta["input"]["id"] == "stems:x" and a.meta["elapsed_s"] > 0 and a.meta["resources"]["peak_rss_mb"] > 10
    assert a.meta["model"]["id"] == "harmonic_v2" and len(a.voices) == 2
    R.run_region(pitch_input, 0.5, 4.0, replace(s, sensitivity="high"), runner, tmp_path / "cache")
    R.run_region(replace(pitch_input, input_hash="other"), 0.5, 4.0, s, runner, tmp_path / "cache")
    assert len(calls) == 3  # 설정이나 소리가 다르면 다시 계산한다


def test_cancel_leaves_nothing(tmp_path, pitch_input):
    from amp.engine.context import CancelToken
    from amp.engine.harmony import run as R
    from amp.engine.worker_client import run_worker

    token = CancelToken()
    token.cancel()
    with pytest.raises(AnalysisCancelled):
        R.run_region(pitch_input, 0.5, 4.0, HA.HarmonySettings(), run_worker, tmp_path / "cache", None, token)
    assert not [p for p in (tmp_path / "cache").rglob("*") if p.is_file()]


# --- 사용자가 지운 음표와 확정한 가사 (v0.7.4.3) -------------------------------------------------


def _delete(reg, voice, *ids):
    v = reg.voices[voice]
    return ST.mark_deletions(reg, reg.with_voice(replace(v, notes=tuple(n for n in v.notes if n.id not in ids))))


@pytest.mark.parametrize("marked", [True, False], ids=["0.7.4.3", "표시가 없는 이전 작업본"])
@pytest.mark.parametrize("mode", [E.AUTO_ONLY, E.PROTECT])
def test_deleted_note_does_not_come_back(two, again, mode, marked):
    reg = region_of(two[1])
    gone = reg.voices[0].notes[1]
    v = reg.voices[0]
    cut = _delete(reg, 0, gone.id) if marked else reg.with_voice(replace(v, notes=tuple(n for n in v.notes if n.id != gone.id)))
    before = E.apply_result(reg, again, mode).region.voice(v.voice_id)
    assert any(E.same_note(n, gone) for n in before.notes)  # 지우지 않았으면 다시 들어오는 음표다
    p = E.apply_result(cut, again, mode)
    after = p.region.voice(v.voice_id)
    assert not any(E.same_note(n, gone) for n in after.notes) and p.deleted == 1 and "직접 지운" in p.text()
    assert len(after.notes) == len(before.notes) - 1
    r = p.region
    for _ in range(2):  # 되풀이해도 같다. 표시가 없던 작업본도 첫 반영에서 표시를 적는다
        r = E.apply_result(r, ST.reissue(again), mode).region
        assert not any(E.same_note(n, gone) for n in r.voice(v.voice_id).notes)
        assert r.marks[ST.GONE + gone.id] == ST.EXCLUDED
    r = E.apply_result(cut, again, E.REPLACE)  # 전체 교체는 알려 주고 다시 넣는다
    assert any(E.same_note(n, gone) for n in r.region.voice(v.voice_id).notes) and r.restored == 1 and "다시" not in p.text()
    assert not [k for k in r.region.marks if k.startswith(ST.GONE)]


def test_deleted_voice_is_not_recreated_unless_everything_is_replaced(two, again):
    reg = region_of(two[1])
    cut = E.delete_voice(reg, reg.voices[1].voice_id)
    p = E.apply_result(cut, again, E.PROTECT)
    assert len(p.region.voices) == 1 and p.deleted >= 1 and not p.new_voices
    assert len(E.apply_result(cut, again, E.REPLACE).region.voices) == 2


def _with_third(r):
    """r에 없던 성부 하나를 더한 결과 (첫 성부보다 7반음 아래)."""
    r = ST.reissue(r)
    v = r.voices[0]
    notes = tuple(n.with_(id=ST.new_id(), pitch=n.pitch - 7) for n in v.notes)
    low = replace(v, voice_id="v_low", name="Voice 03", f0_hz=(v.f0_hz * 2 ** (-7 / 12)).astype(np.float32), notes=notes,
                  info={n.id: v.info[o.id] for o, n in zip(v.notes, notes)})
    return replace(r, voices=(*r.voices, low))


def test_a_voice_that_was_only_skipped_is_not_taken_for_deleted(two, again):
    """자동 음표만 교체하면서 넣지 않은 성부는 사용자가 지운 것이 아니다. 다음 재분석에서 넣을 수 있어야 한다."""
    reg = region_of(two[1])
    three = _with_third(again)
    p = E.apply_result(reg, three, E.AUTO_ONLY)
    assert p.skipped_voices == 1 and p.deleted == 0 and len(p.region.voices) == 2
    assert ST.deleted_notes(p.region) == []
    q = E.apply_result(p.region, _with_third(again), E.PROTECT)
    assert len(q.new_voices) == 1 and q.deleted == 0 and "직접 지운" not in q.text()


def test_replacing_part_of_the_region_keeps_deletions_outside_it(two, again):
    """표시가 없던 작업본도 일부 구간을 전체 교체한 뒤, 범위 밖에서 지운 음표를 기억한다."""
    reg = region_of(two[1])
    v = reg.voices[0]
    first, last = v.notes[0], v.notes[-1]
    cut = reg.with_voice(replace(v, notes=v.notes[1:-1]))
    mid = (first.end + last.start) / 2
    part = replace(again, result_id="r_part", start=mid)
    part = replace(part, start_frame=int(np.ceil(mid * 100)), voices=tuple(replace(
        x, f0_hz=x.f0_hz[int(np.ceil(mid * 100)) - again.start_frame:], confidence=x.confidence[int(np.ceil(mid * 100)) - again.start_frame:],
        flags=x.flags[int(np.ceil(mid * 100)) - again.start_frame:], notes=tuple(n for n in x.notes if n.start >= mid)) for x in again.voices))
    p = E.apply_result(cut, part, E.REPLACE).region
    assert p.marks == {ST.GONE + first.id: ST.EXCLUDED}
    assert not any(E.same_note(n, first) for n in E.apply_result(p, ST.reissue(again), E.PROTECT).region.voice(v.voice_id).notes)


def test_replace_counts_notes_with_confirmed_lyrics(two, again):
    reg = region_of(two[1])
    v = reg.voices[0]
    st = lyrics_for(v, "우리 노래")
    st = linking.confirm_links(st, [st.text.syllables[1].id])
    p = E.apply_result(reg.with_voice(replace(v, lyrics=st)), again, E.REPLACE)
    assert p.removed_edited == 1 and "가사" in p.text()


def test_undoing_a_deletion_clears_the_mark(two):
    reg = region_of(two[1])
    gone = reg.voices[0].notes[1]
    cut = _delete(reg, 0, gone.id)
    assert cut.marks == {ST.GONE + gone.id: ST.EXCLUDED}
    assert ST.mark_deletions(cut, cut.with_voice(reg.voices[0])).marks == {}
    moved = E.move_notes(reg, [gone.id], reg.voices[1].voice_id)
    assert ST.mark_deletions(reg, moved).marks == {}  # 옮긴 것은 지운 것이 아니다


def test_deletion_marks_survive_saving(folder, two, again):
    from amp.project.workspace import open_folder

    reg = region_of(two[1])
    gone = reg.voices[0].notes[1]
    folder.save(Project(score=Score(), harmony=ST.HarmonyState().with_region(_delete(reg, 0, gone.id))))
    back = open_folder(folder.root)[0].load_project()[0].harmony.regions[0]
    assert ST.deleted_notes(back)[0][1].id == gone.id
    assert E.apply_result(back, again, E.PROTECT).deleted == 1


@pytest.mark.parametrize("mode", [E.AUTO_ONLY, E.PROTECT])
def test_confirmed_lyric_keeps_its_note(two, again, mode):
    reg = region_of(two[1])
    v = reg.voices[0]
    st = lyrics_for(v, "우리 노래")
    sid = st.text.syllables[1].id
    st = linking.confirm_links(st, [sid])
    reg = reg.with_voice(replace(v, lyrics=st))
    held = st.alignment.links[sid]
    w = E.apply_result(reg, again, mode).region.voice(v.voice_id)
    assert w.lyrics.alignment.links[sid] == held and held[0].note_id in {n.id for n in w.notes}
    assert w.lyrics.text == st.text
