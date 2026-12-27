"""성부 가사의 원문·잠금·지운 가사와 초안 보관 (v0.7.6: T62·T67·T76의 저장 부분). Qt와 모델 없이 돈다.

구버전 실제 코드로 열고 저장하는 왕복은 docs/eval_v076/roundtrip.py가 한다. 여기서는 구버전이 남기는 파일의 모양(모르는 칸이 빠진 region.json)을 만든다."""

import errno
import json
import unicodedata
from dataclasses import replace

import pytest

from amp.core import fileio
from amp.core.errors import AmpError, EditError, StorageError
from amp.engine.harmony import lyrics_move as LM
from amp.engine.harmony import state as ST
from amp.lyrics import draft as DR
from amp.lyrics import guard as GD
from amp.lyrics import io as LIO
from amp.lyrics import linking, ops, pronunciation, raw
from amp.lyrics import text as tx
from amp.lyrics.model import LyricsState, NoteLink, Removed, SyllableTiming
from amp.project import harmony_io as HIO
from amp.project import voice_lyrics as VL
from tests.test_revoice import LOW, TOP, result
from tests.test_voice_results import MID, tree

NFD = "\u1112\u1161\u11ab\u1100\u1173\u11af"  # 한글 (풀어쓴 자모)


def timed(state: LyricsState, start=11.0, step=0.5) -> LyricsState:
    return replace(state, alignment=state.alignment.with_timings({s.id: SyllableTiming(start + i * step, start + (i + 1) * step, 0.9, "model", "inferred") for i, s in enumerate(state.text.syllables)}))


@pytest.fixture
def region():
    r = ST.region_from_result("region_001", result([TOP, LOW, MID], model={"id": "harmonic_v2", "name": "x"}))
    v = r.voices[0]
    st = timed(GD.set_text(LyricsState(), "  사랑해,  너를  \n\nＬove ㅋㅋ\n\n"))
    return r.with_voice(replace(v, lyrics=st))


def state_of(region):
    return ST.HarmonyState((region,), "region_001", 2)


def first(state):
    return state.regions[0].voices[0].lyrics


def ids(st, *texts):
    out = []
    for t in texts:
        out.append(next(s.id for s in st.text.syllables if s.text == t and s.id not in out))
    return out


def strip_like_old(root, edit=None):
    """0.7.4~0.7.5.2가 저장한 region.json: 모르는 칸이 빠진다. 사본 폴더는 건드리지 않는다."""
    p = root / "region_001" / "region.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    d.pop(VL.MARK, None)
    for v in d["voices"]:
        (v.get("lyrics") or {}).pop("guard", None)
    if edit:
        edit(d)
    p.with_name("region.json.bak").write_bytes(p.read_bytes())
    p.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")


# --- 원문 -----------------------------------------------------------------------------------


@pytest.mark.parametrize("text", ["사랑해 너를", "  앞뒤 공백  \r\n\r\n둘째 줄\t탭 ", NFD + " ㅋㅋ ㅠ", "Ｈｅｌｌｏ　Ｗｏｒｌｄ", "ｶﾞｷﾞ ﾊﾟﾘ ｱｲ", "Don't STOP—now…!", "café cafe\u0301",
                                  "きゃ きや 학교(學校) 3.14", "a\u200bb\ufeffc", "", "\n\n", "끝\n\n\n", "e\u0301\u0323x", "👩‍👩‍👧 노래"])
def test_normalized_text_is_the_same_as_before_and_traces_back(text):
    got, at = raw.normalized(text)
    assert got == tx.normalize_text(text) and len(at) == len(got)
    assert all(0 <= a < b <= len(text) for a, b in at) and [a for a, _ in at] == sorted(a for a, _ in at)
    st = GD.set_text(LyricsState(), text)
    assert st.text.text == ops.apply_text(LyricsState(), text).text.text  # 분석용 글자는 예전 그대로다
    assert raw.original(st) == text
    where = raw.spans(st)
    assert set(where) == set(st.text.index)
    for s in st.text.syllables:
        a, b = where[s.id]
        got = tx.normalize_text(text[a:b])
        assert got == s.text or s.text in got and all(unicodedata.combining(c) for c in got.replace(s.text, ""))  # 한 글자로 합쳐지지 않는 결합 문자는 글자에 딸려 온다


def test_original_follows_later_edits_line_by_line():
    st = GD.set_text(LyricsState(), "  Ｈello, 월드  \n\n안녕  친구")
    st = ops.split_syllable(st, st.text.syllables[0].id, 2)[0]  # 글자는 그대로다
    assert raw.original(st) == "  Ｈello, 월드  \n\n안녕  친구" and set(raw.spans(st)) == set(st.text.index)
    later = ops.apply_text(st, "  Hello, 월드\n\n안녕 우리")  # 다른 자리(구버전 등)에서 둘째 줄만 고쳤다
    assert not raw.matches(later) and raw.original(later).split("\n")[-1] == "안녕 우리" and "Ｈello, 월드" in raw.original(later)
    assert set(raw.spans(later)) == set(later.text.index)


# --- 상태와 잠금 -------------------------------------------------------------------------------


def test_states_are_read_from_what_the_user_did(region):
    st = first(state_of(region))
    a, b, c = ids(st, "사", "랑", "해")
    assert GD.state_of(st, a) == GD.MANUAL
    st = replace(st, text=replace(st.text, lines=(replace(st.text.lines[0], origin="asr"), *st.text.lines[1:])))
    assert GD.state_of(st, a) == GD.AUTO and GD.touched(st, a) == []
    st = ops.set_times(st, {a: (11.0, 11.4)})
    st = pronunciation.set_user(st, b, "낭")
    st = replace(st, alignment=st.alignment.with_links({c: [NoteLink("n", 1.0, "user", True)]}))
    assert [GD.state_of(st, i) for i in (a, b, c)] == [GD.EDITED, GD.EDITED, GD.CONFIRMED]
    st = GD.lock(st, [c])
    assert GD.state_of(st, c) == GD.LOCKED and GD.lock(st, [c]) is st
    assert len({GD.MARKS[k] for k in GD.LABELS}) == len(GD.LABELS)


def test_locked_syllable_cannot_change_by_any_edit(region):
    st = GD.lock(pronunciation.sync(first(state_of(region))), ids(first(state_of(region)), "랑"))
    sid = next(iter(st.guard.locks))
    other = ids(st, "해")[0]
    for change in (lambda s: ops.set_times(s, {sid: (11.6, 11.9)}), lambda s: ops.clear_times(s, [sid]), lambda s: ops.shift_times(s, None, 0.1), lambda s: ops.merge_syllables(s, [sid, other])[0],
                   lambda s: pronunciation.set_user(s, sid, "낭"), lambda s: ops.apply_text(s, "사란해"), lambda s: replace(s, alignment=s.alignment.with_links({sid: [NoteLink("x")]}))):
        with pytest.raises(EditError, match="잠근 음절이 바뀝니다: '랑'"):
            GD.check(st, change(st))
    with pytest.raises(EditError):
        GD.set_text(st, "사 해")
    GD.check(st, ops.set_times(st, {other: (12.0, 12.3)}))  # 이웃은 바꿀 수 있다
    GD.check(st, GD.lock(st, [sid], False))
    near = pronunciation.sync(ops.apply_text(st, "사랑이,  너를"))  # 뒤 글자가 바뀌어도 잠근 음절의 자동 발음은 그대로다
    GD.check(st, near)
    assert near.pronunciation[sid] == st.pronunciation[sid]


# --- 지운 가사 ----------------------------------------------------------------------------------


def test_deleting_words_is_remembered_by_time_not_by_id(region):
    st = first(state_of(region))
    new = GD.set_text(st, "사랑해,")
    assert [(r.text, r.start, r.end) for r in new.guard.removed] == [("너를", 12.5, 13.5), ("Love ㅋㅋ", 13.5, 15.0)]
    assert GD.in_removed(new.guard, "아무 말", 12.6, 13.3).text == "너를" and GD.in_removed(new.guard, "너를", 20.0, 21.0) is None
    fixed = GD.set_text(st, st.text.text.replace("너를", "나를"))  # 고친 것은 지운 것이 아니다
    assert not fixed.guard.removed
    assert not GD.set_text(st, st.text.text).guard.removed


def test_removal_without_time_matches_only_the_same_words():
    st = GD.set_text(GD.set_text(LyricsState(), "하나 둘\n셋"), "셋")
    assert [(r.text, r.start) for r in st.guard.removed] == [("하나 둘", None)]
    assert GD.in_removed(st.guard, "하나, 둘", 1.0, 2.0) and GD.in_removed(st.guard, "하나", 1.0, 2.0) is None


# --- 성부 사이 이동 -------------------------------------------------------------------------------


def test_moving_words_carries_locks_and_language_and_copies_do_not_share(region):
    st = first(state_of(region))
    w = st.text.lines[0].words
    link = {s.id: [NoteLink("n1" if x == 0 else "n2")] for x in (0, 1) for s in w[x].syllables}
    st = GD.lock(replace(st, alignment=st.alignment.with_links(link)), [w[0].syllables[0].id, w[1].syllables[0].id])
    st = GD.with_guard(st, langs={w[1].id: "ja"})
    rest, moved, _n = LM.take(st, ["n2"])
    assert rest.guard.locks == {w[0].syllables[0].id} and moved.guard.locks == {w[1].syllables[0].id}
    assert rest.guard.langs == {} and moved.guard.langs == {w[1].id: "ja"}
    back = LM.put(rest, moved)
    assert back.guard.locks == st.guard.locks and back.guard.langs == st.guard.langs
    c = LM.copy_range(st, 10, 20)
    assert not set(c.text.index) & set(st.text.index) and not c.guard.locks


# --- 저장 -----------------------------------------------------------------------------------------


def test_project_without_the_feature_is_written_as_before(tmp_path):
    r = ST.region_from_result("region_001", result([TOP, LOW, MID], model={"id": "harmonic_v2", "name": "x"}))
    r = r.with_voice(replace(r.voices[0], lyrics=ops.apply_text(LyricsState(), "사랑해")))
    HIO.save(tmp_path, state_of(r))
    d = json.loads((tmp_path / "region_001" / "region.json").read_text(encoding="utf-8"))
    assert VL.MARK not in d and "guard" not in d["voices"][0]["lyrics"] and not (tmp_path / VL.FOLDER).exists()


def test_round_trip_and_opening_writes_nothing(region, tmp_path):
    st = GD.lock(first(state_of(region)), ids(first(state_of(region)), "랑"))
    st = GD.set_text(st, "  사랑해,\n\nＬove ㅋㅋ")
    st = GD.with_guard(st, langs={st.text.lines[0].words[0].id: "ko"}, applied=("draft_x",))
    HIO.save(tmp_path, state_of(region.with_voice(replace(region.voices[0], lyrics=st))))
    before = tree(tmp_path)
    warnings = []
    got = HIO.load(tmp_path, warnings)
    assert first(got).guard == st.guard and first(got).text == st.text and warnings == [] and tree(tmp_path) == before
    HIO.save(tmp_path, got)
    after = tree(tmp_path)
    assert json.loads(after["region_001/region.json"]) == json.loads(before["region_001/region.json"]) and after[VL.INDEX] == before[VL.INDEX]


def test_voice_with_everything_deleted_still_remembers(region, tmp_path):
    st = GD.set_text(first(state_of(region)), "")
    HIO.save(tmp_path, state_of(region.with_voice(replace(region.voices[0], lyrics=st))))
    assert [r.text for r in first(HIO.load(tmp_path, [])).guard.removed] == ["사랑해, 너를", "Love ㅋㅋ"]


def test_old_version_save_does_not_lose_locks_removals_or_raw(region, tmp_path):
    st = first(state_of(region))
    st = GD.set_text(st, "  사랑해,\n\nＬove ㅋㅋ ")
    st = GD.lock(st, ids(st, "랑", "해"))
    HIO.save(tmp_path, state_of(region.with_voice(replace(region.voices[0], lyrics=st))))
    strip_like_old(tmp_path)
    before, warnings = tree(tmp_path), []
    got = HIO.load(tmp_path, warnings)
    assert first(got).guard == st.guard and "되찾았습니다" in warnings[0] and "바뀌었습니다" not in warnings[0]
    assert tree(tmp_path) == before
    HIO.save(tmp_path, got)
    again = []
    assert first(HIO.load(tmp_path, again)).guard == st.guard and again == []


def test_old_version_edits_are_kept_and_told(region, tmp_path):
    st = first(state_of(region))
    st = GD.lock(st, ids(st, "랑", "너", "를"))
    HIO.save(tmp_path, state_of(region.with_voice(replace(region.voices[0], lyrics=st))))

    def edit(d):  # 구버전에서 '랑'의 시각을 바꾸고 '너를'을 지웠다
        v = d["voices"][0]
        row = next(x for x in v["alignment"]["syllables"] if x["syllable_id"] == ids(st, "랑")[0])
        row["start"] = 11.55
        v["lyrics"]["lines"][0]["words"] = v["lyrics"]["lines"][0]["words"][:1]
        v["lyrics"]["lines"][0]["text"] = "사랑해,"

    strip_like_old(tmp_path, edit)
    warnings = []
    got = first(HIO.load(tmp_path, warnings))
    assert got.alignment.timing(ids(got, "랑")[0]).start == 11.55  # 구버전에서 한 편집을 되돌리지 않는다
    assert got.guard.locks == set(ids(got, "랑")) and "'랑'" in warnings[0] and "2개는 이전 버전에서 없어져" in warnings[0]
    assert raw.original(got).startswith("사랑해,") and "Ｌove" in raw.original(got)


def test_removing_the_last_record_is_not_undone_by_the_copy(region, tmp_path):
    st = GD.lock(first(state_of(region)), ids(first(state_of(region)), "랑"))
    HIO.save(tmp_path, state_of(region.with_voice(replace(region.voices[0], lyrics=st))))
    got = HIO.load(tmp_path, [])
    r = got.regions[0]
    bare = replace(first(got), guard=type(st.guard)())
    new = state_of(r.with_voice(replace(r.voices[0], lyrics=bare)))
    copy = (tmp_path / VL.INDEX).read_bytes()
    HIO.save(tmp_path, new)
    (tmp_path / VL.INDEX).write_bytes(copy)  # region.json을 쓴 뒤 사본을 쓰기 전에 멈췄다
    warnings = []
    assert not first(HIO.load(tmp_path, warnings)).guard and warnings == []


def test_autosave_carries_the_records_and_old_autosave_is_checked(region, tmp_path):
    st = GD.lock(first(state_of(region)), ids(first(state_of(region)), "랑"))
    s = state_of(region.with_voice(replace(region.voices[0], lyrics=st)))
    HIO.save(tmp_path, s)
    files = dict(HIO.to_members(s, autosave=True))
    got = HIO.from_reader(files.__getitem__, [], ["region_001"])
    assert first(got).guard == st.guard
    d = json.loads(files["region_001/region.json"])
    d.pop(VL.MARK)
    d["voices"][0]["lyrics"].pop("guard")
    files["region_001/region.json"] = json.dumps(d).encode()
    old = HIO.from_reader(files.__getitem__, [], ["region_001"])
    assert not first(old).guard
    assert first(VL.attach_state(tmp_path, old, [])).guard == st.guard


def test_broken_copy_uses_the_backup_and_never_blocks_opening(region, tmp_path):
    st = GD.lock(first(state_of(region)), ids(first(state_of(region)), "랑"))
    s = state_of(region.with_voice(replace(region.voices[0], lyrics=st)))
    HIO.save(tmp_path, s)
    st2 = GD.lock(st, ids(st, "해"))
    HIO.save(tmp_path, state_of(region.with_voice(replace(region.voices[0], lyrics=st2))))
    strip_like_old(tmp_path)
    (tmp_path / VL.INDEX).write_bytes(b"{broken")
    assert first(HIO.load(tmp_path, [])).guard.locks == st.guard.locks  # 직전 세대
    (tmp_path / (VL.INDEX + ".bak")).write_bytes(b"")
    warnings = []
    got = first(HIO.load(tmp_path, warnings))
    assert got.text == st.text and any("사본을 읽지 못했습니다" in w for w in warnings)


@pytest.mark.parametrize("fail_at", ["region.json", "index.json"])
def test_disk_full_while_saving_keeps_the_previous_files(region, tmp_path, monkeypatch, fail_at):
    st = GD.lock(first(state_of(region)), ids(first(state_of(region)), "랑"))
    HIO.save(tmp_path, state_of(region.with_voice(replace(region.voices[0], lyrics=st))))
    real = fileio.os.replace

    def replace_(a, b):
        if str(b).endswith(fail_at):
            raise OSError(errno.ENOSPC, "No space left on device", str(b))
        return real(a, b)

    monkeypatch.setattr(fileio.os, "replace", replace_)
    st2 = GD.lock(st, ids(st, "해"))
    with pytest.raises(AmpError):
        HIO.save(tmp_path, state_of(region.with_voice(replace(region.voices[0], lyrics=st2))))
    monkeypatch.undo()
    got = first(HIO.load(tmp_path, []))
    assert got.text == st.text and got.guard.locks in (st.guard.locks, st2.guard.locks) and got.guard.locks == (st2 if fail_at == "index.json" else st).guard.locks
    assert not list(tmp_path.rglob("*.tmp*"))


# --- 초안 ----------------------------------------------------------------------------------------


def draft(region, **kw):
    v = region.voices[0]
    return DR.new(DR.ASR, **{**dict(region_id=region.region_id, voice_id=v.voice_id, voice_name=v.name, start=region.start, end=region.end, input={"source": DR.SLOT, "sid": "sep_x", "slot": 0, "wave": "S0"},
                                    axis={"sample_rate": 44100, "first": 441000}, lyrics=v.lyrics, reasons=({"kind": "leak", "start": 11.0, "end": 12.0, "text": "사", "why": "x"},), raw={"segments": [{"start": 1.0}]}), **kw})


def test_draft_round_trip_and_immutable(region, tmp_path):
    d = VL.put(tmp_path, draft(region))
    got = VL.listing(tmp_path, "region_001")
    assert [x.draft_id for x in got] == [d.draft_id] and DR.to_dict(got[0]) == DR.to_dict(d) and got[0].lyrics.text == region.voices[0].lyrics.text
    with pytest.raises(StorageError):
        VL.put(tmp_path, d)
    assert VL.listing(tmp_path, "region_009") == []
    VL.remove(tmp_path, d.draft_id)
    assert VL.listing(tmp_path) == []


def test_damaged_draft_is_told_and_left(region, tmp_path):
    a, b = VL.put(tmp_path, draft(region)), VL.put(tmp_path, draft(region))
    p = VL.path_of(tmp_path, a.draft_id)
    p.write_text(p.read_text(encoding="utf-8").replace("사랑해", "사람해"), encoding="utf-8")
    size, warnings = p.stat().st_size, []
    assert [x.draft_id for x in VL.listing(tmp_path, warnings=warnings)] == [b.draft_id]
    assert len(warnings) == 1 and p.stat().st_size == size


def test_draft_write_failure_leaves_no_half_draft(region, tmp_path, monkeypatch):
    def no(a, b):
        raise OSError(errno.ENOSPC, "No space left on device", str(b))

    monkeypatch.setattr(fileio.os, "replace", no)
    with pytest.raises(AmpError):
        VL.put(tmp_path, draft(region))
    monkeypatch.undo()
    assert VL.listing(tmp_path) == [] and not [p for p in tmp_path.rglob("*") if p.is_file()]


def test_drafts_never_appear_as_region_results(region, tmp_path):
    """구버전이 읽는 자리(region_*/region.json의 results, manifest)에 초안의 흔적이 없다."""
    HIO.save(tmp_path, state_of(region))
    before = {k: v for k, v in tree(tmp_path).items() if not k.startswith(VL.FOLDER)}
    d = VL.put(tmp_path, draft(region))
    after = {k: v for k, v in tree(tmp_path).items() if not k.startswith(VL.FOLDER)}
    assert after == before and all(d.draft_id.encode() not in v for v in after.values())


def test_linking_and_reconcile_keep_the_records(region):
    v = region.voices[0]
    st = GD.lock(v.lyrics, ids(v.lyrics, "랑"))
    st = GD.with_guard(st, removed=(Removed("x", 1.0, 2.0),))
    assert linking.auto_link(st, v.notes).guard == st.guard
    assert LIO.state_from_dicts(json.loads(json.dumps(LIO.lyrics_to_dict(st))), LIO.alignment_to_dict(st), []).guard == st.guard
