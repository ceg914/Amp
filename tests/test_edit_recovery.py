"""저장된 사본에서 사용자가 고친 음표·연결을 되찾는다 (v0.7.5.2: T56·T57·T58의 판단 부분). Qt 없이 돈다.

구버전 여섯 종의 실제 코드로 만든 유실은 docs/eval_v0752/roundtrip.py가 다룬다. 여기서는 그때 남는 파일 모양을 만들어 경우마다 본다.
"""

import json
import os
import shutil
from dataclasses import replace

import numpy as np
import pytest

from amp.core import protect as PT
from amp.core.errors import AmpError
from amp.core.model import Note
from amp.engine.harmony import state as ST
from amp.lyrics import ops
from amp.lyrics import pronunciation as P
from amp.lyrics.model import LyricsState, NoteLink
from amp.project import edit_recovery as ER
from amp.project import harmony_io as HIO
from amp.project import take_recovery as TR
from tests.test_voice_results import as_075, one, state, tree  # noqa: F401 - state는 고정 자료

SPAN = PT.Span("protect_x", 12.1, 12.6, PT.REST, voice_ids=("",))


def order(v):
    return sorted(v.notes, key=lambda n: n.start)


@pytest.fixture
def made(state):  # noqa: F811
    """성부 1은 재채보. 성부 2: 음높이·시작을 고치고 하나를 지우고 하나를 넣었다. 가사 없음. 성부 3: 끝을 고치고 하나를 확정했고, 가사·발음·연결이 있다. 성부 2에만 쉼표 보호 구간."""
    r = one(state)
    low, mid = r.voices[1:]
    a, b = order(low), order(mid)
    new2 = replace(low, notes=(a[0].with_(pitch=a[0].pitch + 2), a[1].with_(start=a[1].start + 0.2), *a[2:-1], Note("mine2", 19.5, 19.9, 50)))
    s = ops.apply_text(LyricsState(), "가 나 다 라")
    ids = [x.id for x in s.text.syllables]
    s = replace(s, alignment=s.alignment.with_links({ids[0]: [NoteLink(b[0].id, 0.5, "auto")], ids[1]: [NoteLink(b[1].id, None, "user", True)],
                                                     ids[2]: [NoteLink(b[2].id, None, "auto")], ids[3]: [NoteLink("mine3", None, "sequential")]}))
    s = P.set_user(s, ids[2], "따")
    new3 = replace(mid, notes=(b[0].with_(end=b[0].end - 0.3), *b[1:], Note("mine3", 19.2, 19.6, 74)), lyrics=s)
    new = r.with_voice(new2).with_voice(new3)
    new = replace(ST.mark_deletions(r, new), protect=PT.ProtectState((replace(SPAN, voice_ids=(low.voice_id,)),)), protect_file=(True, 1)).with_marks({b[1].id: ST.CONFIRMED})
    return state.with_region(new)


def region_file(root, name="region.json"):
    return root / "region_001" / name


def load(root, writer="0.7.4.5"):
    return HIO.load(root, [], writer)


def replaced(root, st):
    """구버전이 '구간 전체 교체'로 반영하고 저장한 모양: 잠기지 않은 성부의 음표가 모두 지워지고 연결·지운 표시·음표 표시가 끊겼다. 가사도 없는 성부는 보호 구간과 함께 없어졌다."""
    HIO.save(root, st)
    tid = as_075(root)
    p = region_file(root)
    before = p.read_bytes()
    d = json.loads(before)
    dead = set()
    for v in d["voices"][1:]:
        if v["locked"]:
            continue
        dead |= {n["id"] for n in v["notes"]}
        v["notes"] = []
        for row in (v.get("alignment") or {}).get("syllables", ()):
            row["linked_note_ids"], row["links"] = [], []
    gone = {v["voice_id"] for v in d["voices"] if not v["notes"] and "lyrics" not in v}
    d["voices"] = [v for v in d["voices"] if v["voice_id"] not in gone]
    d["protect"]["spans"] = [s for s in d["protect"]["spans"] if not set(s.get("voice_ids") or ()) & gone]
    d["marks"] = {k: m for k, m in d["marks"].items() if not k.startswith(ST.GONE) and k not in dead}
    d["active_result"] = tid
    p.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    region_file(root, "region.json.bak").write_bytes(before)
    return tid


@pytest.fixture
def hurt(made, tmp_path):
    root = tmp_path / "h"
    replaced(root, made)
    return root, tmp_path / "backup"


def whole(r):
    """견줄 모든 것. 성부는 이름 차례로."""
    return [(v.voice_id, v.name, v.locked, [(n.id, n.start, n.end, n.pitch, r.marks.get(n.id), r.note_status(v, n)) for n in order(v)],
             {k: [(x.note_id, x.source, x.confirmed, x.role) for x in ks] for k, ks in v.lyrics.alignment.links.items()}, v.lyrics.text,
             {k: x.text for k, x in v.lyrics.pronunciation.items() if x.user_edited}) for v in sorted(r.voices, key=lambda v: v.name)], r.protect, {k for k in r.marks if k.startswith(ST.GONE)}


def best(root, bak, r):
    o = ER.offer(root, bak, r)
    return (*o.copies[0], o)


def keys(its, level=None):
    return [i.key for i in its if i.ok and (level is None or i.level == level)]


# --- T56: 모든 편집이 돌아온다 -----------------------------------------------------------------


def test_the_old_way_brings_back_only_automatic_notes(hurt, made):
    """수정 전의 유실: v0.7.5.1의 되돌리기는 모두 골라도 고친 값·넣은 음표·확정 표시를 돌려주지 못한다."""
    r = one(load(hurt[0]))
    back = TR.restore(r, [i.note.id for i in TR.items(r)])
    assert whole(back) != whole(one(made))
    assert not any(n.id.startswith("mine") for v in back.voices for n in v.notes) and all(back.note_status(v, n) == "original" for v in back.voices[1:] for n in v.notes)


def test_every_edit_comes_back_and_survives_saving(hurt, made):
    root, bak = hurt
    was = tree(root)
    st = load(root)
    r = one(st)
    c, its, o = best(root, bak, r)
    assert tree(root) == was and o.asks and c.after is not None and c.where == "바로 앞의 저장본"
    assert {i.kind for i in its} == {ER.EDITED, ER.ADDED, ER.MARKED, ER.AUTO, ER.DELETED, ER.SPAN}
    assert all(i.level == ER.SURE for i in its if i.kind != ER.AUTO) and {i.level for i in its if i.kind == ER.AUTO} == {ER.HOLD}  # 구간 전체 교체에서는 직접 지운 자동 음표와 가릴 수 없다
    back = ER.apply(r, c, keys(its))
    assert whole(back) == whole(one(made)) and back.active_result == one(made).active_result and back.misapplied is None
    assert np.allclose(back.matrix(sorted(back.voices, key=lambda v: v.name)), one(made).matrix(), atol=0.01, equal_nan=True)
    HIO.save(root, st.with_region(back), backup=bak)
    again = one(HIO.load(root, [], "0.7.5.2"))
    assert whole(again) == whole(one(made)) and not ER.offer(root, bak, again).asks


def test_only_what_was_picked_changes(hurt, made):
    root, bak = hurt
    r = one(load(root))
    c, its, _o = best(root, bak, r)
    want = one(made)
    first = next(i for i in its if i.kind == ER.EDITED and i.name == want.voices[2].name)
    part = ER.apply(r, c, [first.key])
    v, w = part.voice(want.voices[2].voice_id), want.voices[2]
    assert [n for n in order(v)] == [n for n in order(w)][:1]
    (sid,) = v.lyrics.alignment.links  # 그 음표의 연결만 따라온다
    assert v.lyrics.alignment.links[sid] == w.lyrics.alignment.links[sid] and v.lyrics.text == w.lyrics.text
    assert part.voices[0] is r.voices[0] and part.protect == r.protect and part.marks == r.marks and part.misapplied is not None and len(part.voices) == 2
    rest = ER.apply(part, c, keys(ER.compare(part, c)))
    assert whole(rest) == whole(want)
    assert ER.apply(r, c, []) is r and ER.apply(r, c, ["note:없는 것"]) is r


def test_after_0_7_5_1_brought_back_automatic_notes(hurt, made):
    """v0.7.5.1에서 이미 자동 음표로 되돌리고 저장했다. 그때 옮겨 둔 사본에서 고친 값으로 바꾸고, 도로 들어온 지운 음표는 보류한다."""
    root, bak = hurt
    st = load(root)
    r = one(st)
    HIO.save(root, st.with_region(TR.restore(r, [i.note.id for i in TR.items(r)])), backup=bak)
    r = one(load(root, "0.7.5.1"))
    assert r.misapplied is None
    c, its, o = best(root, bak, r)
    assert o.asks and c.where.startswith("backup/") and c.after is not None
    assert ER.AUTO not in {i.kind for i in its} and all(i.now for i in its if i.kind == ER.EDITED)
    back = ER.apply(r, c, keys(its))
    assert whole(back) == whole(one(made))


def test_vanished_voice_brings_its_lyrics_and_lock(made, tmp_path):
    """가사가 있는 성부가 통째로 없어졌으면 가사·발음·시간까지 되돌린다."""
    root = tmp_path / "h"
    replaced(root, made)
    p = region_file(root)
    d = json.loads(p.read_text(encoding="utf-8"))
    d["voices"] = d["voices"][:1]
    p.write_text(json.dumps(d), encoding="utf-8")
    r = one(load(root))
    c, its, _o = best(root, tmp_path / "backup", r)
    ly = next(i for i in its if i.kind == ER.LYRICS)
    assert ly.level == ER.SURE and ly.links == ("가", "나", "다", "라")
    assert whole(ER.apply(r, c, keys(its))) == whole(one(made))
    alone = ER.apply(r, c, [ly.key])  # 가사만 고르면 음표 없이 가사만 온다
    v = alone.voice(ly.voice_id)
    assert v.notes == () and v.lyrics.text == one(made).voices[2].lyrics.text and not v.lyrics.alignment.links


# --- T57: 새 편집과 직접 지운 것은 지킨다 -----------------------------------------------------------


@pytest.fixture
def later(hurt, made):
    """v0.7.5.1에서 자동 음표로 되돌린 뒤의 작업본과 사본."""
    root, bak = hurt
    st = load(root)
    r = one(st)
    HIO.save(root, st.with_region(TR.restore(r, [i.note.id for i in TR.items(r)])), backup=bak)
    r = one(load(root, "0.7.5.1"))
    return root, bak, r, one(made)


def by_key(its):
    return {i.key: i for i in its}


def test_newer_edits_and_deletions_win(later):
    root, bak, r, want = later
    low, mid = want.voices[1:]
    a, b = order(low), order(mid)
    v = r.voice(low.voice_id)
    now = ST.mark_deletions(r, r.with_voice(replace(v, notes=tuple(n.with_(pitch=40) if n.id == a[0].id else n for n in v.notes if n.id != a[1].id))))
    c, its, _o = best(root, bak, now)
    at = by_key(its)
    assert (at["note:" + a[0].id].level, at["note:" + a[0].id].why) == (ER.KEPT, ER.W_EDITED) and (at["note:" + a[1].id].level, at["note:" + a[1].id].why) == (ER.KEPT, ER.W_ERASED)
    back = ER.apply(now, c, [i.key for i in its])  # 고를 수 없는 것은 골라도 바꾸지 않는다
    v = back.voice(low.voice_id)
    assert next(n for n in v.notes if n.id == a[0].id).pitch == 40 and a[1].id not in {n.id for n in v.notes} and ST.GONE + a[1].id in back.marks
    assert next(n for n in back.voice(mid.voice_id).notes if n.id == b[0].id) == b[0]


def test_a_syllable_linked_elsewhere_stays_there(later):
    root, bak, r, want = later
    mid = want.voices[2]
    sids = list(mid.lyrics.alignment.links)
    v = r.voice(mid.voice_id)
    mine = Note("fresh", 10.1, 10.6, 55)
    ly = replace(v.lyrics, alignment=v.lyrics.alignment.with_links({sids[0]: [NoteLink("fresh", None, "user", True)]}))
    now = r.with_voice(replace(v, notes=(*v.notes, mine), lyrics=ly))
    c, its, _o = best(root, bak, now)
    it = by_key(its)["note:" + order(mid)[0].id]
    assert (it.level, it.why) == (ER.HOLD, ER.W_NEW_LINK)
    back = ER.apply(now, c, keys(its)).voice(mid.voice_id)
    assert [k.note_id for k in back.lyrics.alignment.links[sids[0]]] == ["fresh"] and order(mid)[0] in back.notes and mine in back.notes
    assert back.lyrics.alignment.links[sids[1]] == mid.lyrics.alignment.links[sids[1]]


def test_locked_voices_and_taken_spots_are_blocked(later):
    root, bak, r, want = later
    low, mid = want.voices[1:]
    v = r.voice(low.voice_id)
    now = r.with_voice(replace(v, notes=(*v.notes, Note("busy", 19.4, 19.8, 45)))).with_voice(replace(r.voice(mid.voice_id), locked=True))
    c, its, _o = best(root, bak, now)
    at = by_key(its)
    assert (at["note:mine2"].level, at["note:mine2"].why) == (ER.BLOCKED, ER.W_CLASH)
    assert {i.level for i in its if i.voice_id == mid.voice_id} == {ER.BLOCKED}
    back = ER.apply(now, c, [i.key for i in its])
    assert back.voice(mid.voice_id) is now.voice(mid.voice_id) and "mine2" not in {n.id for n in back.voice(low.voice_id).notes}


def brought_back(st, tmp_path):
    """구버전이 모두 지운 뒤 자동 음표로 되돌린 작업본: 나누거나 합치거나 늘이기 전의 모양이다."""
    root = tmp_path / "h"
    replaced(root, st)
    now = one(load(root))
    now = TR.restore(now, [i.note.id for i in TR.items(now)])
    c, its, _o = best(root, tmp_path / "backup", now)
    return now, c, its


@pytest.mark.parametrize("how", ["split", "merge"])
def test_split_and_merged_notes_wait_for_the_user(made, tmp_path, how):
    r = one(made)
    mid = r.voices[2]
    x, y = order(mid)[2:4]
    ly = mid.lyrics
    if how == "split":
        half = (x.start + x.end) / 2
        ns = (*(n for n in mid.notes if n is not x), x.with_(end=half), x.with_(id="right", start=half))
    else:
        ns = (*(n for n in mid.notes if n not in (x, y)), x.with_(id="both", end=y.end, origin_ids=(*x.origin_ids, *y.origin_ids)))
        ly = replace(ly, alignment=ly.alignment.with_links({s: [replace(k, note_id="both") for k in ks] for s, ks in ly.alignment.links.items() if ks[0].note_id == x.id}))
    st = made.with_region(r.with_voice(replace(mid, notes=tuple(ns), lyrics=ly)))
    now, c, its = brought_back(st, tmp_path)
    it = next(i for i in its if len(i.was) != len(i.now) and i.was and i.now)
    assert (it.level, it.why) == (ER.HOLD, ER.W_SPLIT)
    assert whole(ER.apply(now, c, keys(its))) == whole(one(st))


def test_a_note_stretched_over_a_deleted_one(made, tmp_path):
    """사본에서는 지운 음표의 자리까지 늘인 음표. 지금은 둘 다 자동 음표로 돌아와 있다. 한쪽만 되돌리면 겹치므로 함께 다룬다."""
    r = one(made)
    mid = r.voices[2]
    x, y = order(mid)[2:4]
    st = made.with_region(ST.mark_deletions(r, r.with_voice(replace(mid, notes=tuple(n.with_(end=y.end) if n is x else n for n in mid.notes if n is not y)))))
    now, c, its = brought_back(st, tmp_path)
    if y.id not in {n.id for v in now.voices for n in v.notes}:  # 지운 음표까지 도로 넣은 작업본을 만든다 (v0.7.5.1에서 직접 지운 표시가 없어진 경우)
        v = now.voice(mid.voice_id)
        now = now.with_voice(replace(v, notes=(*v.notes, y)))
        its = ER.compare(now, c)
    it = by_key(its)["note:" + x.id]
    assert it.level == ER.HOLD and {n.id for _v, n in it.now} == {x.id, y.id} and it.gone == (y.id,)
    assert whole(ER.apply(now, c, keys(its))) == whole(one(st))


def test_changes_made_by_hand_are_never_called_lost(made, tmp_path):
    """구버전이 지운 기록이 없으면 저장본과 다른 것은 모두 보류다. 열 때 묻지도 않는다."""
    root = tmp_path / "h"
    HIO.save(root, made)
    r = one(made)
    low = r.voices[1]
    a = order(low)
    new = r.with_voice(replace(low, notes=tuple(n for n in low.notes if n.id != "mine2" and n is not a[1])))
    HIO.save(root, made.with_region(ST.mark_deletions(r, new)))
    now = one(load(root, "0.7.5.2"))
    _c, its, o = best(root, tmp_path / "backup", now)
    at = by_key(its)
    assert not o.asks and at["note:mine2"].level == ER.HOLD and at["note:" + a[1].id].level == ER.KEPT and not keys(its, ER.SURE)


# --- T58: 다른 곡·모호한 사본·깨진 사본, 사본 남기기 ---------------------------------------------------


def test_copies_from_elsewhere_and_broken_ones_are_not_used(hurt, made, tmp_path):
    root, bak = hurt
    r = one(load(root))
    good = region_file(root, "region.json.bak").read_bytes()
    d = json.loads(good)

    def put(name, data):
        p = bak / name / "region_001/region.json"
        p.parent.mkdir(parents=True)
        p.write_bytes(data if isinstance(data, bytes) else json.dumps(data).encode())
        os.utime(p, (4e9, 4e9))  # 가장 최근 시각이어도 고르지 않는다

    other = json.loads(good)  # 같은 구간 번호, 다른 곡
    for i, v in enumerate(other["voices"]):
        v["voice_id"], v["sources"] = f"voice_other{i}", [{"result_id": "r_other", "voice_id": "x"}]
    other["results"] = ["r_other"]
    put("a-other", other)
    same_ids = json.loads(good)  # id는 같은데 자동 음표의 값이 다르다
    next(n for v in same_ids["voices"] for n in v["notes"] if n["status"] == "original")["pitch"] += 5
    put("b-values", same_ids)
    put("c-span", {**d, "start": d["start"] + 3, "end": d["end"] + 3})
    put("d-cut", good[: len(good) // 2])
    put("e-newer", {**d, "schema_version": 99})
    twice = json.loads(good)
    twice["voices"][0]["notes"].append(dict(twice["voices"][0]["notes"][0]))
    put("f-twice", twice)
    got = {c.where: c.state for c in ER.scan(root, bak, r)}
    assert got == {"바로 앞의 저장본": ER.OK, "backup/a-other": ER.FOREIGN, "backup/b-values": ER.FOREIGN, "backup/c-span": ER.FOREIGN, "backup/d-cut": ER.BROKEN,
                   "backup/e-newer": ER.BROKEN, "backup/f-twice": ER.BROKEN}
    c, _its, o = best(root, bak, r)
    assert c.where == "바로 앞의 저장본" and len(o.copies) == 1 and len(o.unusable) == 6 and all(x.why for x in o.unusable)


def test_unknown_origin_is_held(hurt, made):
    root, bak = hurt
    p = region_file(root, "region.json.bak")
    d = json.loads(p.read_text(encoding="utf-8"))
    n = next(n for v in d["voices"][1:] for n in v["notes"] if n["status"] == "modified")
    n["origin_ids"] = ["없는 음표"]
    p.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    _c, its, _o = best(root, bak, one(load(root)))
    assert (by_key(its)["note:" + n["id"]].level, by_key(its)["note:" + n["id"]].why) == (ER.HOLD, ER.W_NO_ORIGIN)


def test_the_right_copy_is_chosen_by_evidence_not_by_time(hurt, made):
    """편집이 덜 된 더 옛 저장본이 파일 시각으로는 더 새것이어도 구버전이 반영하기 바로 앞의 것을 먼저 내놓는다."""
    root, bak = hurt
    early = json.loads(region_file(root, "region.json.bak").read_text(encoding="utf-8"))
    early["voices"][1]["notes"] = early["voices"][1]["notes"][:2]
    p = bak / "20990101-000000-x/region_001/region.json"
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps(early, ensure_ascii=False), encoding="utf-8")
    os.utime(p, (4e9, 4e9))
    c, _its, o = best(root, bak, one(load(root)))
    assert c.where == "바로 앞의 저장본" and len(o.copies) == 2


def test_nothing_is_invented_without_a_copy(hurt):
    root, bak = hurt
    region_file(root, "region.json.bak").unlink()
    r = one(load(root))
    o = ER.offer(root, bak, r)
    assert o.copies == [] and o.asks and TR.items(r)  # 자동 음표만 남는다


def test_the_working_copy_and_the_source_are_kept_apart(hurt, monkeypatch):
    root, bak = hurt
    r = one(load(root))
    c, _its, _o = best(root, bak, r)
    raw, was = c.path.read_bytes(), tree(root)
    d = ER.keep(bak, r, c)
    assert d.parent.name.endswith(ER.FOLDER) and (d / ER.SOURCE).read_bytes() == raw and json.loads((d / "region.json").read_text(encoding="utf-8"))["region_id"] == r.region_id
    assert tree(root) == was
    assert ER.keep(bak, r, c) != d  # 같은 초에 또 남겨도 덮지 않는다
    region_file(root, "region.json.bak").write_bytes(raw + b" ")
    with pytest.raises(AmpError):
        ER.keep(bak, r, c)  # 견준 뒤 사본이 바뀌었다
    region_file(root, "region.json.bak").write_bytes(raw)
    monkeypatch.setattr(ER, "atomic_write_bytes", lambda *a, **k: (_ for _ in ()).throw(OSError(28, "no space")))
    with pytest.raises(AmpError):
        ER.keep(bak, r, c)


def test_the_last_copy_is_kept_before_it_is_pushed_out(hurt):
    """재채보 결과 파일을 읽지 못하면 유실을 알아보지 못한다. 그래도 저장하면 .bak이 밀려나므로 먼저 남긴다."""
    root, bak = hurt
    raw = region_file(root, "region.json.bak").read_bytes()
    assert ER.keep_before_save(root, bak, "0.7.5.2") is None and not bak.exists()
    d = ER.keep_before_save(root, bak, "0.7.4.5")
    assert (d / "region_001/region.json.bak").read_bytes() == raw and (d / "region_001/region.json").read_bytes() == region_file(root).read_bytes()
    assert ER.keep_before_save(root, bak, "0.7.4.5") is None  # 이미 있는 것은 또 남기지 않는다
    shutil.rmtree(bak)
    region_file(root).write_bytes(raw)  # 편집이 밀려나지 않으면 남길 것이 없다
    assert ER.keep_before_save(root, bak, "") is None and not bak.exists()


def test_deciding_to_leave_it_is_remembered(hurt):
    root, bak = hurt
    st = load(root)
    r = one(st)
    o = ER.offer(root, bak, r)
    left = ER.settle(r, [c for c, _i in o.copies])
    assert whole(left) == whole(r) and left.misapplied is None and left.settled
    HIO.save(root, st.with_region(left), backup=bak)
    r = one(load(root, "0.7.5.2"))
    o = ER.offer(root, bak, r)
    assert r.settled == left.settled and not o.asks and o.copies  # 열 때는 묻지 않고, 메뉴에서는 볼 수 있다
    files = dict(HIO.to_members(st.with_region(left), autosave=True))
    again = HIO.from_reader(files.__getitem__, [], ["region_001"], [k for k in files if k.startswith("voice_results")])
    assert one(again).settled == left.settled


def test_an_id_used_by_another_note_is_left_alone(hurt, made):
    """사본의 음표와 같은 id를 다른 성부의 음표가 쓰고 있으면 덮지 않는다."""
    root, bak = hurt
    r = one(load(root))
    mine = Note("mine3", 10.0, 10.4, 80)
    r = r.with_voice(replace(r.voices[0], notes=(*r.voices[0].notes, mine)))
    c, its, _o = best(root, bak, r)
    assert by_key(its)["note:mine3"].level == ER.KEPT
    back = ER.apply(r, c, [i.key for i in its])
    ids = [n.id for v in back.voices for n in v.notes]
    assert len(set(ids)) == len(ids) and mine in back.voices[0].notes
