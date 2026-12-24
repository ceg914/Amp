"""화음 보호 구간의 복구 자료 (v0.7.4.3). 구버전의 저장은 여기서 파일 구조로 흉내 낸다. 실제 구버전 실행은 docs/eval_v0743에 따로 적는다."""

import hashlib
import json
import os
from dataclasses import replace

import pytest

from amp.core import protect as PT
from amp.core.errors import StorageError
from amp.engine.harmony import edits as E
from amp.engine.harmony import state as ST
from amp.project import protect_recovery as PR
from amp.project import workspace
from amp.storage.project_file import load_project, save_project
from tests.export_songs import region


@pytest.fixture
def folder(tmp_path, wav_file):
    return workspace.create_project(wav_file, tmp_path / "P")


def state(spans=True):
    reg = region(1)[0]
    if spans:
        a, b = reg.voices[0].voice_id, reg.voices[1].voice_id
        reg = replace(reg, protect=PT.ProtectState((PT.new_span(reg.start + 0.1, reg.start + 0.3, PT.BREATH, (a,)), PT.new_span(reg.start + 0.5, reg.start + 0.6, PT.REST, (b,)),
                                                    PT.new_span(reg.end - 0.2, reg.end - 0.1, PT.PHRASE))))
    return ST.HarmonyState().with_region(reg)


def saved(folder, st):
    p, _ = folder.load_project()
    p.harmony = st
    folder.save(p)
    return p


def reopen(folder):
    f, rep = workspace.open_folder(folder.root)
    p, rep2 = f.load_project()
    return f, p, rep.warnings + rep2.warnings


def region_json(folder):
    return folder.paths.harmony / "region_001" / "region.json"


def edit_json(path, fn):
    d = json.loads(path.read_text(encoding="utf-8"))
    fn(d)
    path.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")


def as_0741(folder, change=None):
    """0.7.4·0.7.4.1의 저장: region.json에서 보호 구간만 빠지고 protect.json은 그대로다."""
    edit_json(region_json(folder), lambda d: (d.pop("protect", None), change(d) if change else None))


def as_0742(folder, spans=None):
    """0.7.4.2의 저장: 남은 것이 있을 때만 적고(세대 없음), protect.json을 다시 쓴다."""
    def fn(d):
        keep = [s for s in (d.pop("protect", None) or {}).get("spans", ()) if spans is None or s["id"] in spans]
        if keep:
            d["protect"] = {"spans": keep}

    edit_json(region_json(folder), fn)
    if folder.paths.protect_json.exists():
        edit_json(folder.paths.protect_json, lambda d: d.pop(PR.STAMP, None))


def tree(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}


def reg(p):
    return p.harmony.regions[0]


# --- 쓰기 -----------------------------------------------------------------------------


def test_projects_without_protection_get_no_new_files(folder):
    saved(folder, state(spans=False))
    assert not (folder.paths.harmony / PR.FILE).exists() and not folder.paths.protect_json.exists()
    assert "protect" not in json.loads(region_json(folder).read_text(encoding="utf-8"))
    p, _ = folder.load_project()
    p.harmony = None
    folder.save(p)


def test_recovery_file_says_what_when_and_for_which_sound(folder):
    p = saved(folder, state())
    d = json.loads((folder.paths.harmony / PR.FILE).read_text(encoding="utf-8"))
    r = reg(p)
    assert d["project_id"] == folder.meta.id and d["source"]["sha256"] == folder.meta.original.sha256 and d["time_base"] == "source_seconds"
    e = d["regions"][0]
    assert (e["region_id"], e["start"], e["end"], e["generation"], d["generation"]) == ("region_001", r.start, r.end, 1, 1)
    assert [v["voice_id"] for v in e["voices"]] == [v.voice_id for v in r.voices] and PT.from_dict(e) == r.protect
    assert {s["status"] for s in e["spans"]} == {PT.CONFIRMED} and {s["kind"] for s in e["spans"]} == {PT.BREATH, PT.REST, PT.PHRASE}
    assert str(folder.root) not in json.dumps(d)  # 개인 PC의 경로는 적지 않는다
    before = tree(folder.paths.harmony)
    p, _ = folder.load_project()
    folder.save(p)
    assert tree(folder.paths.harmony) == before  # 바뀐 것이 없으면 세대도 파일도 그대로다


def test_generation_moves_only_with_the_protected_content(folder):
    p = saved(folder, state())
    r = reg(p)
    p.harmony = p.harmony.with_region(r.with_marks({r.voices[0].notes[0].id: "confirmed"}))
    folder.save(p)
    assert PR.read(folder.paths.harmony)[0].generation == 1
    p.harmony = p.harmony.with_region(replace(reg(p), protect=PT.ProtectState()))
    folder.save(p)
    rec = PR.read(folder.paths.harmony)[0]
    assert rec.generation == 2 and rec.entries["region_001"]["spans"] == []
    assert json.loads(region_json(folder).read_text(encoding="utf-8"))["protect"] == {"spans": [], "generation": 2}
    _f, q, w = reopen(folder)
    assert reg(q).lost is None and not w  # 직접 비운 것은 되살리지 않는다


# --- 구버전이 저장한 뒤 -------------------------------------------------------------------


def test_only_the_spans_come_back_and_edits_from_the_old_version_stay(folder):
    p = saved(folder, state())
    spans = reg(p).protect
    vid = reg(p).voices[0].voice_id

    def change(d):
        d["voices"][0]["notes"][0]["pitch"] += 1
        d["voices"][0]["name"] = "옛 버전에서 고친 이름"

    as_0741(folder, change)
    before = tree(folder.root)
    f, q, w = reopen(folder)
    r = reg(q)
    assert not w and r.lost.evidence == PR.OLD_APP and len(r.protect) == 0 and tree(folder.root) == before  # 열기만 하면 파일은 그대로다
    items = PR.check(r, f.meta.original.sha256)
    assert all(i.ok for i in items) and {i.span for i in items} == set(spans.spans)
    back = PR.restore(r, f.meta.original.sha256, [i.span.span_id for i in items])
    assert back.protect == spans and back.lost is None and back.voices == r.voices
    q.harmony = q.harmony.with_region(back)
    f.save(q)
    _f, z, _w = reopen(folder)
    assert reg(z).protect == spans and reg(z).lost is None and reg(z).voice(vid).name == "옛 버전에서 고친 이름"
    assert reg(z).voice(vid).notes[0].pitch == reg(p).voice(vid).notes[0].pitch + 1
    kept = list((folder.root / "backup").glob("*-protect-recovery-*"))
    assert len(kept) == 1 and PT.from_dict(json.loads(kept[0].read_text(encoding="utf-8"))["regions"][0]) == spans


def test_saving_before_deciding_keeps_the_question_open(folder):
    p = saved(folder, state())
    spans = reg(p).protect
    as_0741(folder)
    for _ in range(3):  # 정하지 않고 고치고 저장하기를 되풀이한다
        f, q, _w = reopen(folder)
        assert reg(q).lost is not None and set(reg(q).lost.spans) == set(spans.spans) and reg(q).lost.evidence == PR.OLD_APP
        r = reg(q)
        q.harmony = q.harmony.with_region(r.with_marks({r.voices[0].notes[_].id: "confirmed"}))
        f.save(q)
        assert "protect" not in json.loads(region_json(folder).read_text(encoding="utf-8"))  # '비웠다'고 적지 않는다
    new = PT.new_span(reg(q).start + 0.7, reg(q).start + 0.8, PT.BREATH)
    q.harmony = q.harmony.with_region(replace(reg(q), protect=PT.ProtectState((new,))))  # 새로 하나 정하고 저장
    f.save(q)
    as_0741(folder)  # 그것마저 옛 버전이 버렸다
    _f, q, _w = reopen(folder)
    assert set(reg(q).lost.spans) == {*spans.spans, new}


def test_restoring_some_keeps_asking_about_the_rest(folder):
    """고르지 않은 것과 되돌릴 수 없는 것은 '비워 두기'로 한 것이 아니다."""
    p = saved(folder, state())
    old = reg(p).protect.spans
    gone = reg(p).voices[1].voice_id
    as_0741(folder, lambda d: d["voices"].pop(1))  # 옛 버전에서 둘째 성부를 지웠다: 그 성부의 쉼표와 '모든 성부' 프레이즈는 되돌릴 수 없다
    f, q, _w = reopen(folder)
    sha = f.meta.original.sha256
    items = PR.check(reg(q), sha)
    assert [i.ok for i in items] == [True, False, False] and old[1].voice_ids == (gone,)
    back = PR.restore(reg(q), sha, [s.span_id for s in old])
    assert back.protect.spans == old[:1] and back.lost.spans == old[1:]
    q.harmony = q.harmony.with_region(back)
    f.save(q)
    for _ in range(2):  # 저장하고 다시 열어도, 한 번 더 저장해도 남은 것을 묻는다
        f, q, w = reopen(folder)
        assert not w and reg(q).protect.spans == old[:1] and reg(q).lost.spans == old[1:]
        f.save(q)
    q.harmony = q.harmony.with_region(PR.dismiss(reg(q)))
    f.save(q)
    _f, q, _w = reopen(folder)
    assert reg(q).lost is None and reg(q).protect.spans == old[:1]


def test_restored_span_dropped_again_is_offered_with_the_rest(folder):
    saved(folder, state())
    as_0741(folder)
    f, q, _w = reopen(folder)
    old = reg(q).lost.spans
    q.harmony = q.harmony.with_region(PR.restore(reg(q), f.meta.original.sha256, [old[0].span_id]))
    f.save(q)
    as_0741(folder)
    _f, q, _w = reopen(folder)
    assert set(reg(q).lost.spans) == set(old)


def test_choosing_to_leave_it_empty_is_final_and_undoable_until_saved(folder):
    saved(folder, state())
    as_0741(folder)
    f, q, _w = reopen(folder)
    r = reg(q)
    q.harmony = q.harmony.with_region(PR.dismiss(r))
    q.harmony = q.harmony.with_region(r)  # 실행 취소: 다시 정할 수 있다
    f.save(q)
    f, q, _w = reopen(folder)
    assert reg(q).lost is not None
    q.harmony = q.harmony.with_region(PR.dismiss(reg(q)))
    f.save(q)
    _f, q, _w = reopen(folder)
    assert reg(q).lost is None and len(reg(q).protect) == 0 and list((folder.root / "backup").glob("*-protect-recovery-*"))


def test_edits_and_deletions_in_0742_are_respected(folder):
    p = saved(folder, state())
    keep = reg(p).protect.spans[0]
    as_0742(folder, {keep.span_id})  # 0.7.4.2에서 둘을 지우고 하나를 남겼다
    f, q, _w = reopen(folder)
    assert reg(q).lost is None and reg(q).protect.spans == (keep,)
    f.save(q)
    assert PT.from_dict(PR.read(folder.paths.harmony)[0].entries["region_001"]).spans == (keep,)
    as_0742(folder, set())  # 0.7.4.2에서 모두 지웠다: 옛 버전이 버린 것과 구별할 수 없다고 알리고, 저절로 되돌리지 않는다
    _f, q, _w = reopen(folder)
    assert len(reg(q).protect) == 0 and reg(q).lost.evidence == PR.UNCLEAR


def test_drop_followed_by_new_spans_in_0742_is_noticed(folder):
    p = saved(folder, state())
    as_0741(folder)
    new = PT.new_span(reg(p).start + 0.7, reg(p).start + 0.8, PT.BREATH)
    as_0742(folder)
    edit_json(region_json(folder), lambda d: d.update(protect=PT.to_dict(PT.ProtectState((new,)))))
    _f, q, _w = reopen(folder)
    assert reg(q).protect.spans == (new,) and reg(q).lost.evidence == PR.UNCLEAR and len(reg(q).lost.spans) == 3


# --- 되돌리면 안 되는 것 --------------------------------------------------------------------


def lost_region(folder, change=None):
    saved(folder, state())
    as_0741(folder)
    _f, q, _w = reopen(folder)
    r = reg(q)
    return (change(r) if change else r), folder.meta.original.sha256


def problems(r, sha):
    return {i.span.kind: i.problem for i in PR.check(r, sha)}


def test_moved_region_or_other_sound_is_never_merged(folder):
    r, sha = lost_region(folder)
    assert set(problems(r, sha).values()) == {""}
    assert all("원본 소리" in x for x in problems(r, "0" * 64).values())
    moved = replace(r, start=r.start + 0.01)
    assert all("시작·끝" in x for x in problems(moved, sha).values())
    assert PR.restore(moved, sha, [s.span_id for s in r.lost.spans]).protect == PT.ProtectState()


def test_merged_or_renumbered_voices_are_shown_as_conflicts(folder):
    r, sha = lost_region(folder)
    a, b, *_ = [v.voice_id for v in r.voices]
    p = problems(E.merge_voices(r, a, b), sha)
    assert "음표가 옮겨" in p[PT.BREATH] and "성부가 없어" in p[PT.REST] and "늘거나 줄" in p[PT.PHRASE]
    renamed = replace(r, voices=(replace(r.voices[0], voice_id="voice_new"), *r.voices[1:]))
    p = problems(renamed, sha)
    assert "성부가 없어" in p[PT.BREATH] and p[PT.REST] == "" and "늘거나 줄" in p[PT.PHRASE]


def test_new_span_in_the_same_place_wins(folder):
    r, sha = lost_region(folder)
    old = next(s for s in r.lost.spans if s.kind == PT.BREATH)
    mine = replace(old, span_id="protect_mine", end=old.end + 0.02)
    now = replace(r, protect=PT.ProtectState((mine,)))
    assert "새로 정한" in problems(now, sha)[PT.BREATH]
    assert mine in PR.restore(now, sha, [s.span_id for s in r.lost.spans]).protect.spans


# --- 손상·중단·읽기 전용 --------------------------------------------------------------------


def test_damaged_recovery_file_is_kept_and_the_previous_generation_is_only_offered(folder):
    p = saved(folder, state())
    p.harmony = p.harmony.with_region(replace(reg(p), protect=PT.ProtectState(reg(p).protect.spans[:2])))
    folder.save(p)
    path = folder.paths.harmony / PR.FILE
    edit_json(path, lambda d: d["regions"][0]["spans"].pop())  # 검증값과 내용이 다르다
    broken = path.read_bytes()
    as_0741(folder)
    f, q, w = reopen(folder)
    assert any(str(path) in x and "검증값" in x for x in w) and reg(q).lost.evidence == PR.STALE and len(reg(q).lost.spans) == 3
    assert path.read_bytes() == broken
    f.save(q)  # 정하지 않고 저장: 깨진 파일은 backup에, 성한 직전 세대(.bak)는 그대로
    kept = list((folder.root / "backup").glob("*-protect-recovery-*"))
    assert [k.read_bytes() for k in kept] == [broken]
    assert PR._parse(path.with_name(PR.FILE + ".bak"))["generation"] == 1
    _f, q, w = reopen(folder)
    assert not w and reg(q).lost.evidence == PR.STALE


def test_unreadable_recovery_file_is_not_replaced_by_an_empty_one(folder):
    saved(folder, state())
    path = folder.paths.harmony / PR.FILE
    path.write_text("{", encoding="utf-8")
    as_0741(folder)
    f, q, w = reopen(folder)
    assert any(str(path) in x for x in w)
    f.save(q)
    assert path.read_text(encoding="utf-8") == "{"


def test_newer_recovery_format_is_left_alone(folder):
    p = saved(folder, state())
    path = folder.paths.harmony / PR.FILE
    edit_json(path, lambda d: d.update(schema_version=99))
    raw = path.read_bytes()
    folder.save(p, force=True)
    assert path.read_bytes() == raw


def test_interrupted_save_never_loses_the_spans_silently(folder, monkeypatch):
    """저장 도중 어느 파일에서 멈춰도, 다시 열면 이전 것이나 새것이 있거나 빠졌다고 알린다. 그 뒤 옛 버전이 저장해도 같다."""
    import shutil

    from amp.core import fileio

    p = saved(folder, state())
    old = reg(p).protect
    extra = PT.new_span(reg(p).start + 0.7, reg(p).start + 0.8, PT.BREATH)
    want = PT.ProtectState((*old.spans, extra))
    real = fileio._replace
    base = folder.root.parent / "base"
    shutil.copytree(folder.root, base)
    stops = 0
    for k in range(40):
        for drop in (False, True):
            root = folder.root.parent / f"k{k}{drop}"
            shutil.copytree(base, root)
            f, _rep = workspace.open_folder(root)
            q, _ = f.load_project()
            sha = f.meta.original.sha256
            q.harmony = q.harmony.with_region(replace(reg(q), protect=want))
            n = [0]

            def broken(src, dst):
                n[0] += 1
                if n[0] == k + 1:
                    raise OSError(28, "No space left on device")
                real(src, dst)

            monkeypatch.setattr(fileio, "_replace", broken)
            try:
                f.save(q)
                done = True
            except StorageError:
                done = False
            monkeypatch.setattr(fileio, "_replace", real)
            if drop:
                as_0741(f)
            _f, z, _w = reopen(f)
            r = reg(z)
            if drop:
                assert r.lost is not None and {s.span_id for s in r.lost.spans} >= {s.span_id for s in old.spans}, k
                assert all(i.ok for i in PR.check(r, sha))
            else:
                assert r.protect in (old, want) and r.lost is None, k
        if done:
            break
        stops += 1
    assert done and stops >= 5


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root는 읽기 전용 폴더에도 쓸 수 있다")
def test_read_only_folder_reports_and_changes_nothing(folder):
    p = saved(folder, state())
    as_0742(folder)
    (folder.paths.harmony / PR.FILE).unlink()
    before = tree(folder.root)
    dirs = [folder.root, *(d for d in folder.root.rglob("*") if d.is_dir())]
    try:
        for d in dirs:
            d.chmod(0o555)
        f, _rep = workspace.open_folder(folder.root)
        q, _ = f.load_project()
        assert f.protect_at_risk(q.harmony)
        with pytest.raises(StorageError):
            f.make_protect_recovery()
        with pytest.raises(StorageError):
            f.save(q)
        assert tree(folder.root) == before and reg(q).protect == reg(p).protect
    finally:
        for d in dirs:
            d.chmod(0o755)


# --- 0.7.4.2 프로젝트, 자동 저장, 복사 -----------------------------------------------------------


def test_0742_project_is_untouched_until_saved_or_asked(folder):
    saved(folder, state())
    as_0742(folder)
    (folder.paths.harmony / PR.FILE).unlink()
    folder.paths.protect_json.unlink()
    before = tree(folder.root)
    f, q, _w = reopen(folder)
    assert f.protect_at_risk(q.harmony) and reg(q).lost is None and tree(folder.root) == before
    region = region_json(folder).read_bytes()
    assert f.make_protect_recovery() and region_json(folder).read_bytes() == region and not f.conflicting_files()
    assert not f.protect_at_risk(q.harmony)
    as_0741(folder)
    _f, z, _w = reopen(folder)
    assert reg(z).lost.evidence == PR.OLD_APP and set(reg(z).lost.spans) == set(reg(q).protect.spans)


def test_autosave_from_another_version_is_never_taken_for_a_sure_loss(folder):
    """자동 저장본을 어느 버전이 만들었는지는 폴더의 세대로 알 수 없다. 0.7.4.2에서 직접 비운 것일 수 있다."""
    p = saved(folder, state())
    bare = replace(reg(p), protect=PT.ProtectState(), protect_file=(False, None))
    r = reg(replace(p, harmony=folder.attach_protect(p.harmony.with_region(bare))))
    assert r.lost.evidence == PR.UNCLEAR and set(r.lost.spans) == set(reg(p).protect.spans)


def test_autosave_keeps_the_question_and_tells_empty_from_missing(folder, tmp_path):
    p = saved(folder, state())
    path = str(tmp_path / "a.ampproj")
    p.harmony = p.harmony.with_region(replace(reg(p), protect=PT.ProtectState()))  # 직접 비운 뒤 비정상 종료
    save_project(p, path)
    q = load_project(path)
    assert reg(replace(q, harmony=folder.attach_protect(q.harmony))).lost is None
    as_0741(folder)
    f, q, _w = reopen(folder)
    save_project(q, path)  # 아직 정하지 않은 채 비정상 종료
    z = load_project(path)
    assert set(reg(z).lost.spans) == set(reg(q).lost.spans) and reg(z).lost.evidence == PR.OLD_APP
    z.harmony = f.attach_protect(z.harmony)
    assert reg(z).lost.evidence == PR.OLD_APP


def test_copied_project_and_deleted_region(folder, tmp_path):
    saved(folder, state())
    as_0741(folder)
    f, q, _w = reopen(folder)
    c = workspace.copy_project(f, tmp_path / "Q", "사본")
    c2, z, _w = reopen(c)
    assert reg(z).lost.evidence == PR.OLD_APP and all(i.ok for i in PR.check(reg(z), c2.meta.original.sha256))  # 프로젝트 id는 달라도 소리가 같다
    q.harmony = q.harmony.without_region("region_001")
    f.save(q)
    d = PR.read(folder.paths.harmony)[0].body
    assert d["regions"] == [] and d["removed"][0]["region_id"] == "region_001" and list((folder.root / "backup").glob("*-protect-recovery-*"))
