"""성부 하나에 반영한 재채보 결과의 보관과 0.7.5 프로젝트의 이전 (v0.7.5.1: T42·T43·T44·T45의 저장 부분). Qt 없이 돈다.

구버전 여섯 종의 실제 코드로 열고 저장하는 왕복은 docs/eval_v0751/roundtrip.py가 한다. 여기서는 구버전이 읽는 파일의 내용을 직접 본다.
"""

import errno
import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from amp.core import fileio
from amp.core.errors import AmpError
from amp.engine.harmony import edits as E
from amp.engine.harmony import revoice as RV
from amp.engine.harmony import state as ST
from amp.lyrics import ops
from amp.lyrics.model import LyricsState, NoteLink
from amp.project import harmony_io as HIO
from amp.project import take_recovery as TR
from amp.project import voice_results as VR
from tests.test_revoice import LOW, NEW, TOP, notes, result, take

MID = [(11, 12, 67), (13, 14, 69), (15, 16.5, 71), (18, 19, 72)]


@pytest.fixture
def state():
    """세 성부 가운데 첫 성부에만 재채보 결과를 반영한 구간."""
    r = ST.region_from_result("region_001", result([TOP, LOW, MID], model={"id": "harmonic_v2", "name": "x"}))
    t = take(NEW)
    t = replace(t, meta={**t.meta, "input": {"kind": "separated"}})
    r = RV.plan(r, r.voices[0].voice_id, t, E.PROTECT).region
    return ST.HarmonyState((r,), "region_001", 2)


def one(state):
    return state.regions[0]


def tree(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def as_075(root: Path) -> str:
    """0.7.5가 저장하던 모양: 재채보 결과가 구간의 results에 있고 region.json의 results에도 적혀 있다."""
    (tid,) = {p.stem for p in (root / VR.FOLDER).glob("*.npz")}
    for x in (".npz", ".json"):
        shutil.move(root / VR.FOLDER / f"{tid}{x}", root / "region_001" / "results" / f"{tid}{x}")
    p = root / "region_001" / "results" / f"{tid}.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    d["meta"].pop(ST.APPLIED)
    p.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    shutil.rmtree(root / VR.FOLDER)
    p = root / "region_001" / "region.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    d["results"].append(tid)
    p.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    p.with_name("region.json.bak").unlink(missing_ok=True)
    return tid


def listed(root) -> list[str]:
    """구버전이 구간 전체의 결과로 읽는 id. .bak도 본다 (region.json이 깨지면 그것을 읽는다)."""
    out = []
    for name in ("region.json", "region.json.bak"):
        p = root / "region_001" / name
        if p.exists():
            out += [x for x in json.loads(p.read_text(encoding="utf-8"))["results"] if all((root / "region_001" / "results" / f"{x}{s}").exists() for s in (".npz", ".json"))]
    return out


def check(st, state, tid):
    a, b = one(st), one(state)
    assert [notes(v) for v in a.voices] == [notes(v) for v in b.voices] and [v.sources for v in a.voices] == [v.sources for v in b.voices]
    assert [r.result_id for r in a.takes] == [tid] and tid not in [r.result_id for r in a.results] and not a.missing
    assert a.active_result == b.active_result and a.misapplied is None
    assert all(np.allclose(x, y, equal_nan=True, atol=0.01) for x, y in zip(a.matrix(), b.matrix()))
    assert [a.note_status(v, n) for v in a.voices for n in v.notes] == [b.note_status(v, n) for v in b.voices for n in v.notes]


# --- T42: 새 프로젝트 -------------------------------------------------------------------------


def test_new_project_never_lists_the_take_as_a_region_result(state, tmp_path):
    HIO.save(tmp_path, state)
    tid = one(state).takes[0].result_id
    assert listed(tmp_path) == [one(state).results[0].result_id]
    assert sorted(p.name for p in (tmp_path / VR.FOLDER).iterdir()) == sorted([f"{tid}.npz", f"{tid}.json", "index.json"])
    d = json.loads((tmp_path / "region_001/region.json").read_text(encoding="utf-8"))
    assert d["voices"][0]["sources"][0]["result_id"] == tid and "curve" in d["voices"][0]  # 구버전은 출처를 뜻 모르는 값으로 지키고, 궤적은 여기 적힌 것을 쓴다
    w = []
    check(HIO.load(tmp_path, w), state, tid)
    assert w == []
    e = json.loads((tmp_path / VR.INDEX).read_text(encoding="utf-8"))["entries"][0]
    v = one(state).voices[0]
    assert (e["region_id"], e["voice_id"], e["separation"], e["start"], e["end"]) == ("region_001", v.voice_id, {"id": "sep_x", "slot": 0}, 10.0, 20.0)
    assert e["notes"] == sorted(n.id for n in v.notes) and e["applied"]


def test_autosave_carries_takes_without_listing_them(state):
    files = dict(HIO.to_members(state, autosave=True))
    d = json.loads(files["region_001/region.json"])
    tid = one(state).takes[0].result_id
    assert tid not in d["results"] and not any("/results/" + tid in k for k in files)
    check(HIO.from_reader(files.__getitem__, [], ["region_001"], [k for k in files if k.startswith(VR.FOLDER)]), state, tid)


def test_a_note_deleted_by_an_old_version_stays_deleted(state, tmp_path):
    """구버전은 재채보 결과를 찾지 못해 '지웠다'는 표시를 남기지 않는다. 색인과 견줘 표시한다."""
    HIO.save(tmp_path, state)
    p = tmp_path / "region_001/region.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    dead = d["voices"][0]["notes"].pop(1)
    p.write_text(json.dumps(d), encoding="utf-8")
    r = one(HIO.load(tmp_path, []))
    assert r.marks == {ST.GONE + dead["id"]: ST.EXCLUDED}
    again = RV.plan(r, r.voices[0].voice_id, r.takes[0], E.PROTECT)
    assert again.deleted == 1 and len(again.region.voices[0].notes) == len(NEW) - 1
    # 구버전이 그 뒤 다른 결과를 구간 전체에 반영했다면 사용자가 지운 것인지 알 수 없다: 표시하지 않는다
    d["active_result"] = "r_other"
    p.write_text(json.dumps(d), encoding="utf-8")
    assert not one(HIO.load(tmp_path, [])).marks


def test_broken_index_falls_back_to_backup_then_to_the_results(state, tmp_path):
    HIO.save(tmp_path, state)
    tid = one(state).takes[0].result_id
    ix = tmp_path / VR.INDEX
    good = ix.read_bytes()
    ix.write_bytes(b"{")
    w = []
    check(HIO.load(tmp_path, w), state, tid)  # 결과 파일의 meta에 적힌 구간으로 찾는다
    assert len(w) == 1 and "색인" in w[0]
    ix.with_name("index.json.bak").write_bytes(good)
    check(HIO.load(tmp_path, []), state, tid)
    ix.unlink()
    ix.with_name("index.json.bak").unlink()
    w = []
    check(HIO.load(tmp_path, w), state, tid)
    assert w == []
    npz = tmp_path / VR.rel(tid)[0]
    npz.write_bytes(npz.read_bytes()[:100])  # 결과가 깨져도 작업본은 열고, 파일은 지우지 않는다
    w = []
    r = one(HIO.load(tmp_path, w))
    assert r.takes == () and [notes(v) for v in r.voices] == [notes(v) for v in one(state).voices] and len(w) == 1
    HIO.save(tmp_path, HIO.load(tmp_path, []), backup=tmp_path / "backup")
    assert npz.exists()


# --- T43: 0.7.5 프로젝트 ------------------------------------------------------------------------


def test_opening_changes_nothing_and_saving_moves_once(state, tmp_path):
    root, bak = tmp_path / "h", tmp_path / "backup"
    HIO.save(root, state)
    tid = as_075(root)
    assert tid in listed(root)
    was = tree(root)
    st = HIO.load(root, [])
    check(st, state, tid)
    assert len(VR.left_behind(root, st)) == 2 and tree(root) == was
    HIO.save(root, st, backup=bak)
    assert tid not in listed(root) and not list((root / "region_001/results").glob(f"{tid}.*"))
    (d,) = bak.iterdir()
    kept = {k: v for k, v in tree(d).items()}
    assert kept == {k: was[k] for k in ("region_001/region.json", f"region_001/results/{tid}.npz", f"region_001/results/{tid}.json")}  # 사본은 옮기기 전 그대로다
    check(HIO.load(root, []), state, tid)
    now = tree(root)
    assert not VR.left_behind(root, st)
    HIO.save(root, HIO.load(root, []), backup=bak)
    HIO.save(root, HIO.load(root, []), backup=bak)
    assert tree(root) == now and len(list(bak.iterdir())) == 1  # 되풀이해 저장해도 더 생기지 않는다


@pytest.mark.parametrize("how", [OSError(errno.ENOSPC, "no space"), KeyboardInterrupt()], ids=["디스크 부족", "강제 종료"])
def test_every_interruption_point_keeps_one_good_generation(state, tmp_path, monkeypatch, how):
    """저장이 쓰기·바꾸기·복사·지우기의 어느 자리에서 멈춰도 다시 열면 음표가 그대로고, 다시 저장하면 끝난다."""
    seed = tmp_path / "seed"
    HIO.save(seed, state)
    tid = as_075(seed)
    n = [0, 0]
    real_replace, real_copy, real_unlink = fileio._replace, shutil.copy2, Path.unlink

    def wrap(real):
        def f(*a, **k):
            n[0] += 1
            if n[0] == n[1]:
                raise how
            return real(*a, **k)
        return f

    at, seen = 0, 0
    while True:
        at += 1
        root, bak = tmp_path / f"h{at}", tmp_path / f"b{at}"
        shutil.copytree(seed, root)
        st = HIO.load(root, [])
        n[:] = [0, at]
        with monkeypatch.context() as m:
            m.setattr(fileio, "_replace", wrap(real_replace))
            m.setattr(shutil, "copy2", wrap(real_copy))
            m.setattr(Path, "unlink", wrap(real_unlink))
            stopped = None
            try:
                HIO.save(root, st, backup=bak)
            except (AmpError, OSError, KeyboardInterrupt) as e:
                stopped = e
        if n[0] < at:
            break  # 끝까지 갔다
        seen += stopped is not None
        w = []
        again = HIO.load(root, w)
        check(again, state, tid)
        assert w == [], at
        HIO.save(root, again, backup=bak)
        assert tid not in listed(root) and not list((root / "region_001/results").glob(f"{tid}.*")) and not list(root.rglob(".sonatlas-*"))
        check(HIO.load(root, []), state, tid)
        assert any(p.name == f"{tid}.npz" for p in bak.rglob("*"))
    assert seen >= 6


def test_a_bad_copy_is_noticed_before_region_json_changes(state, tmp_path, monkeypatch):
    root = tmp_path / "h"
    HIO.save(root, state)
    tid = as_075(root)
    st, was = HIO.load(root, []), tree(root)
    real = VR.atomic_write_bytes
    monkeypatch.setattr(VR, "atomic_write_bytes", lambda p, data, **k: real(p, data[:-40] if str(p).endswith(".npz") else data, **k))
    with pytest.raises(AmpError):
        HIO.save(root, st, backup=tmp_path / "b")
    now = tree(root)
    assert {k: now[k] for k in was} == was
    monkeypatch.undo()
    HIO.save(root, HIO.load(root, []), backup=tmp_path / "b")
    check(HIO.load(root, []), state, tid)


def test_a_normal_solo_result_is_not_a_take(tmp_path):
    """혼자 부른 구간의 결과도 성부가 하나다. 그것만으로 재채보 결과로 보지 않는다."""
    r = ST.region_from_result("region_001", result([TOP], model={"id": "harmonic_v2", "name": "x"}, input={"kind": "vocals"}))
    st = ST.HarmonyState((r,), "region_001", 2)
    HIO.save(tmp_path, st, backup=tmp_path / "b")
    back = one(HIO.load(tmp_path, []))
    assert back.takes == () and len(back.results) == 1 and not (tmp_path / VR.FOLDER).exists() and not (tmp_path / "b").exists()
    assert ST.scope_of(back.results[0]) == ST.WHOLE and len(E.apply_result(back, result([NEW]), E.PROTECT).region.voices) == 1


@pytest.mark.parametrize("break_it", [lambda m: m.pop("separation"), lambda m: m.update(separation={"id": ""}), lambda m: m.update(input={"kind": "vocals"}), lambda m: m["model"].update(id="other")],
                         ids=["분리 기록 없음", "분리 id 없음", "입력 종류가 다름", "모델이 다름"])
def test_unclear_origin_is_kept_and_never_applied_to_the_region(state, tmp_path, break_it):
    HIO.save(tmp_path, state)
    tid = as_075(tmp_path)
    p = tmp_path / f"region_001/results/{tid}.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    break_it(d["meta"])
    p.write_text(json.dumps(d), encoding="utf-8")
    raw, w = p.read_bytes(), []
    st = HIO.load(tmp_path, w)
    r = one(st)
    assert r.takes == () and tid in [x.result_id for x in r.results] and len(w) == 1 and "10.00~20.00초" in w[0]
    res = r.whole(tid)
    for mode in (E.AUTO_ONLY, E.PROTECT, E.REPLACE):
        with pytest.raises(AmpError):
            E.apply_result(r, res, mode)
    HIO.save(tmp_path, st, backup=tmp_path / "b")
    assert p.read_bytes() == raw and not (tmp_path / "b").exists()  # 옮기지도 지우지도 않는다


def test_0_7_5_putting_it_back_does_not_duplicate(state, tmp_path):
    """옮긴 뒤 0.7.5에서 같은 결과를 다시 반영하면 results에 또 생긴다. 다음 저장이 다시 옮기고, 하나만 남는다."""
    root = tmp_path / "h"
    HIO.save(root, state)
    tid = one(state).takes[0].result_id
    for x in (".npz", ".json"):
        shutil.copy2(root / VR.FOLDER / f"{tid}{x}", root / f"region_001/results/{tid}{x}")
    p = root / "region_001/region.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    d["results"].append(tid)
    p.write_text(json.dumps(d), encoding="utf-8")
    st = HIO.load(root, [])
    check(st, state, tid)
    HIO.save(root, st, backup=tmp_path / "b")
    assert tid not in listed(root)
    check(HIO.load(root, []), state, tid)


# --- T44: 이미 사라진 음표 ------------------------------------------------------------------------


def hurt(root, state, mode="protect", bak=True):
    """구버전이 재채보 결과를 구간 전체에 반영한 모양: 짝이 없는 성부의 자동 음표가 지워지고 바탕이 재채보 결과가 된다."""
    HIO.save(root, state)
    tid = as_075(root)
    p = root / "region_001/region.json"
    before = p.read_bytes()
    d = json.loads(before)
    for v in d["voices"][1:]:
        v["notes"] = [n for n in v["notes"] if n["status"] != "original"] if mode == "protect" else []
    d["voices"] = [v for v in d["voices"] if v["notes"]]
    d["active_result"] = tid
    p.write_text(json.dumps(d), encoding="utf-8")
    if bak:
        p.with_name("region.json.bak").write_bytes(before)
    return tid


def edited(state):
    """성부 2의 첫 음은 고치고 마지막 음은 지웠다."""
    r = one(state)
    v = r.voices[1]
    ns = list(v.notes)
    new = r.with_voice(replace(v, notes=(ns[0].with_(pitch=61), *ns[1:-1])))
    return state.with_region(ST.mark_deletions(r, new)), ns[-1]


@pytest.mark.parametrize("writer, bak, why", [("0.7.4.5", True, ""), ("0.7.4.2", True, TR.NO_MARKS), ("0.7.4.5", False, TR.NO_BEFORE), ("", True, TR.UNKNOWN)])
def test_candidates_say_how_sure_they_are(state, tmp_path, writer, bak, why):
    st, dead = edited(state)
    hurt(tmp_path, st, bak=bak)
    was = tree(tmp_path)
    r = one(HIO.load(tmp_path, [], writer))
    assert tree(tmp_path) == was and r.misapplied.why == why and r.misapplied.base == one(st).active_result
    its = TR.items(r)
    assert {i.level for i in its} == ({TR.SURE} if not why else {TR.HOLD})
    assert dead.id not in {i.note.id for i in its}  # 직접 지운 음표는 후보가 아니다
    if not bak:  # 다시 채보하면서 뺀 음표(성부 1의 79)도 가릴 수 없어 이유를 달아 보류한다. 자리가 새 음표로 바뀐 것은 나오지 않는다
        (own,) = [i for i in its if i.voice_id == r.voices[0].voice_id]
        assert own.note.pitch == 79 and "다시 채보" in own.why
        its.remove(own)
    assert sorted(i.note.pitch for i in its) == sorted([62] + [p for _a, _b, p in MID])
    back = TR.restore(r, [i.note.id for i in its])
    assert [notes(v) for v in back.voices] == [notes(v) for v in one(st).voices] and back.active_result == one(st).active_result and (back.misapplied is None) == bak
    back = TR.dismiss(back)
    assert back.voices[0] is r.voices[0] and back.marks == r.marks
    assert ([v.voice_id for v in back.voices] == [v.voice_id for v in one(st).voices]) == bak  # 직전 저장본이 있으면 성부 id까지 같다
    f, g = back.matrix(), one(st).matrix()
    assert np.allclose(f[2], g[2], atol=0.01, equal_nan=True)
    HIO.save(tmp_path, HIO.load(tmp_path, [], writer).with_region(back), backup=tmp_path / "b")
    again = one(HIO.load(tmp_path, [], "0.7.5.1"))
    assert [notes(v) for v in again.voices] == [notes(v) for v in one(st).voices] and again.misapplied is None


def test_replacing_everything_is_never_called_certain(state, tmp_path):
    st, _dead = edited(state)
    hurt(tmp_path, st, mode="replace")
    r = one(HIO.load(tmp_path, [], "0.7.4.5"))
    assert r.misapplied.why == TR.REPLACED and {i.level for i in TR.items(r)} == {TR.HOLD}


def test_undecided_candidates_survive_saving_and_partial_restore_keeps_the_rest(state, tmp_path):
    hurt(tmp_path, state)
    st = HIO.load(tmp_path, [], "0.7.4.5")
    n = len(TR.items(one(st)))
    assert n == len(LOW) + len(MID)
    HIO.save(tmp_path, st, backup=tmp_path / "b")
    assert any(p.name == "region.json.bak" for p in (tmp_path / "b").rglob("*"))  # 반영하기 직전의 저장본도 사본에 남긴다
    st = HIO.load(tmp_path, [], "0.7.5.1")  # 이제 직전 저장본은 밀려났지만 기록이 남아 있다
    r = one(st)
    assert len(TR.items(r)) == n and r.misapplied.why == ""
    some = [i.note.id for i in TR.items(r)][:2]
    part = TR.restore(r, some)
    assert part.misapplied is not None and len(TR.items(part)) == n - 2
    HIO.save(tmp_path, st.with_region(part))
    r = one(HIO.load(tmp_path, [], "0.7.5.1"))
    assert len(TR.items(r)) == n - 2
    left = TR.dismiss(r)
    HIO.save(tmp_path, st.with_region(left))
    r = one(HIO.load(tmp_path, [], "0.7.5.1"))
    assert r.misapplied is None and TR.items(r) == [] and sum(len(v.notes) for v in r.voices) == len(NEW) + 2


def sung(state):
    """성부 3에 가사를 넣고 음표마다 한 음절씩 이었다. 둘째 연결은 확정했고, 끝 음절은 끝의 두 음표에 이었다(앞이 접근음). 성부 2에는 자동 연결 하나."""
    r = one(state)
    low, mid = r.voices[1:]
    s = ops.apply_text(LyricsState(), "가 나 다")
    ids = [x.id for x in s.text.syllables]
    ns = sorted(mid.notes, key=lambda n: n.start)
    s = replace(s, alignment=s.alignment.with_links({ids[0]: [NoteLink(ns[0].id, 0.5, "auto")], ids[1]: [NoteLink(ns[1].id, None, "user", True)],
                                                     ids[2]: [NoteLink(ns[-2].id, None, "auto", False, "approach"), NoteLink(ns[-1].id, None, "auto")]}))
    return state.with_region(r.with_voice(replace(mid, lyrics=s))), mid.voice_id, ids, [n.id for n in ns]


def cut(root, vid):
    """구버전이 한 일: 음표를 지우면서 연결도 끊었다. 음절은 남아 성부는 사라지지 않는다."""
    p = root / "region_001/region.json"
    d, was = json.loads(p.read_text(encoding="utf-8")), json.loads(p.with_name("region.json.bak").read_text(encoding="utf-8"))
    v = next(v for v in was["voices"] if v["voice_id"] == vid)
    v["notes"] = []
    for row in v["alignment"]["syllables"]:
        row["linked_note_ids"], row["links"] = [], []
    d["voices"] = [x for x in d["voices"] if x["voice_id"] != vid] + [v]
    p.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")


def test_lyric_links_come_back_with_their_notes(state, tmp_path):
    st, vid, ids, ns = sung(state)
    assert len(ns) >= 4
    want = one(st).voice(vid).lyrics
    hurt(tmp_path, st)
    cut(tmp_path, vid)
    r = one(HIO.load(tmp_path, [], "0.7.4.5"))
    assert not r.voice(vid).notes and r.voice(vid).lyrics.text == want.text and not r.voice(vid).lyrics.alignment.links
    all_ = [i.note.id for i in TR.items(r)]
    assert TR.restore(r, all_).voice(vid).lyrics.alignment.links == want.alignment.links
    # 일부만 되돌리면 그 음표의 연결만 온다. 저장하고 다시 연 뒤 나머지를 되돌려도 이어진다
    part = TR.restore(r, [ns[1], ns[-2]])
    got = part.voice(vid).lyrics.alignment.links
    assert set(got) == {ids[1], ids[2]} and got[ids[1]] == want.alignment.links[ids[1]] and [(k.note_id, k.role) for k in got[ids[2]]] == [(ns[-2], "")]
    HIO.save(tmp_path, st.with_region(part))
    r = one(HIO.load(tmp_path, [], "0.7.5.1"))
    rest = TR.restore(r, [i.note.id for i in TR.items(r)])
    got = rest.voice(vid).lyrics.alignment.links
    assert {k: [x.note_id for x in v] for k, v in got.items()} == {k: [x.note_id for x in v] for k, v in want.alignment.links.items()} and got[ids[1]][0].confirmed


def test_links_made_after_the_loss_are_left_alone(state, tmp_path):
    from amp.core.model import Note

    st, vid, ids, ns = sung(state)
    hurt(tmp_path, st)
    cut(tmp_path, vid)
    r = one(HIO.load(tmp_path, [], "0.7.4.5"))
    v = r.voice(vid)
    mine = Note("mine", r.start + 0.01, r.start + 0.05, 50)  # 사라진 뒤에 새 음표를 그려 첫 음절에 이었고, 둘째 음절은 지웠다
    ly = ops.apply_text(v.lyrics, "가 다")
    ly = replace(ly, alignment=ly.alignment.with_links({ids[0]: [NoteLink("mine", None, "user", True)]}))
    assert ids[0] in ly.text.index and ids[1] not in ly.text.index
    r = r.with_voice(replace(v, notes=(mine,), lyrics=ly))
    back = TR.restore(r, [i.note.id for i in TR.items(r)]).voice(vid)
    assert set(ns) < {n.id for n in back.notes} and [k.note_id for k in back.lyrics.alignment.links[ids[0]]] == ["mine"] and ids[1] not in back.lyrics.alignment.links
    assert back.lyrics.text == ly.text


@pytest.mark.parametrize("how", ["missing", "broken", "split"])
def test_unreadable_or_split_links_do_not_change_what_is_offered(state, tmp_path, how):
    """연결을 읽지 못해도 음표의 후보와 확실함은 그대로다. 나눠 둔 음표의 연결은 어느 조각의 것인지 알 수 없어 잇지 않는다."""
    st, vid, ids, ns = sung(state)
    hurt(tmp_path, st)
    cut(tmp_path, vid)
    p = tmp_path / "region_001/region.json.bak"
    d = json.loads(p.read_text(encoding="utf-8"))
    v = next(v for v in d["voices"] if v["voice_id"] == vid)
    if how == "missing":
        del v["alignment"]
    elif how == "broken":
        v["alignment"]["syllables"] = 3
    else:
        v["notes"].append({**v["notes"][0], "id": "half"})
    p.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    r = one(HIO.load(tmp_path, [], "0.7.4.5"))
    assert set(ns) <= {i.note.id for i in TR.items(r)} and {i.level for i in TR.items(r)} == {TR.SURE}
    links = TR.restore(r, [i.note.id for i in TR.items(r)]).voice(vid).lyrics.alignment.links
    assert set(links) == ({ids[1], ids[2]} if how == "split" else set())


def test_a_taken_spot_and_a_locked_voice_are_not_overwritten(state, tmp_path):
    from amp.core.model import Note

    hurt(tmp_path, edited(state)[0])
    r = one(HIO.load(tmp_path, [], "0.7.4.5"))
    v = r.voice(next(i.voice_id for i in TR.items(r) if i.voice_id))
    busy = r.with_voice(replace(v, notes=(*v.notes, Note("mine", 14.5, 15.5, 70))))
    assert {i.level for i in TR.items(busy) if i.voice_id} == {TR.BLOCKED}
    assert notes(TR.restore(busy, [i.note.id for i in TR.items(busy)]).voice(v.voice_id)) == notes(busy.voice(v.voice_id))
    locked = r.with_voice(replace(v, locked=True))
    assert {i.level for i in TR.items(locked) if i.voice_id} == {TR.BLOCKED}


def test_applying_auto_only_loses_nothing_and_asks_nothing(state, tmp_path):
    HIO.save(tmp_path, state)
    tid = as_075(tmp_path)
    p = tmp_path / "region_001/region.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    d["active_result"] = tid
    p.write_text(json.dumps(d), encoding="utf-8")
    r = one(HIO.load(tmp_path, [], "0.7.4.5"))
    assert r.misapplied is None and r.active_result == r.results[0].result_id


# --- 다른 자리 --------------------------------------------------------------------------------


def test_deletion_marks_reasons_and_export_know_takes(state):
    from amp.engine.harmony import cautions as CA

    r = one(state)
    v = r.voices[0]
    new = ST.mark_deletions(r, r.with_voice(replace(v, notes=v.notes[1:])))
    assert ST.GONE + v.notes[0].id in new.marks and (v.voice_id, v.notes[0].id) in [(a, n.id) for a, n in ST.deleted_notes(new)]
    assert [x.result_id for x in CA.used_results(r)] == [r.results[0].result_id, r.takes[0].result_id]
    assert r.info(v.notes[0]) is not None and r.whole(r.takes[0].result_id) is None and r.result(r.takes[0].result_id) is r.takes[0]
