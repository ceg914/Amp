"""두 화음 결과의 차이를 묶는 규칙과 반영 미리보기의 개수 (v0.7.4.3)."""

from dataclasses import replace

import numpy as np

from amp.core.model import Note
from amp.engine.harmony import compare as C
from amp.engine.harmony import edits as E
from amp.engine.harmony import state as ST
from amp.engine.harmony.analysis import AutoVoice, HarmonySettings, NoteInfo, RegionResult


def hz(p):
    return 440.0 * 2 ** ((p - 69) / 12)


def result(rid, rows, start=0.0, end=8.0, items=(), meta=None):
    T = int(round((end - start) * 100)) + 1
    g0 = int(round(start * 100))
    voices = []
    for k, r in enumerate(rows):
        f = np.full(T, np.nan, np.float32)
        ns = []
        for i, (a, b, p) in enumerate(r):
            f[int(round(a * 100)) - g0:int(round(b * 100)) - g0] = hz(p)
            ns.append(Note(f"{rid}v{k}n{i}", a, b, round(p), confidence=0.8))
        voices.append(AutoVoice(f"{rid}a{k}", f"Voice {k + 1:02d}", f, np.where(np.isfinite(f), 0.8, 0).astype(np.float32), np.zeros(T, np.uint8), tuple(ns),
                                {n.id: NoteInfo(0.8, ()) for n in ns}))
    return RegionResult(rid, start, end, g0, tuple(voices), tuple(items), HarmonySettings(), meta or {})


def diff(a, b):
    return C.compare(C.side_of_result(a, "가"), C.side_of_result(b, "나"))


def groups(d):
    return [(x["group"], round(x["start"], 2), round(x["end"], 2)) for x in d["review"]]


BASE = [[(1.0, 2.0, 72), (2.5, 3.5, 74), (4.0, 7.0, 76)], [(1.0, 2.0, 64), (2.5, 3.5, 65), (4.0, 7.0, 60)]]


def test_same_result_and_renumbered_voices_have_nothing_to_review():
    assert diff(result("a", BASE), result("b", BASE))["review"] == []
    assert diff(result("a", BASE), result("b", BASE[::-1]))["review"] == []


def test_each_kind_of_difference_goes_to_its_group_in_time_order():
    other = [[(1.0, 2.0, 72), (2.5, 3.5, 74.8), (4.0, 5.0, 76), (5.0, 6.0, 60), (6.0, 7.0, 76)],
             [(1.3, 2.0, 64), (4.0, 5.0, 60), (5.0, 6.0, 76), (6.0, 7.0, 60)]]
    d = diff(result("a", BASE), result("b", other))
    got = groups(d)
    assert [g for g, *_ in got] == [C.EDGE, C.ONE_ONLY, C.PITCH, C.CROSS, C.CROSS] and [s for _g, s, _e in got] == sorted(s for _g, s, _e in got)
    assert got[0] == (C.EDGE, 1.0, 1.3) and got[1][1:] == (2.5, 3.5) and got[2][1:] == (2.5, 3.5)
    assert {x[1:] for x in got[3:]} == {(5.0, 6.0)}
    text = " ".join(x["text"] for x in d["review"])
    assert "300ms 늦습니다" in text and not any(w in text for w in ("정답", "틀렸", "더 정확", "우수"))


def test_octave_is_not_reported_as_plain_pitch_difference():
    other = [[(1.0, 2.0, 72), (2.5, 3.5, 74), (4.0, 7.0, 76)], [(1.0, 2.0, 64), (2.5, 3.5, 65), (4.0, 5.0, 60), (5.0, 6.0, 48), (6.0, 7.0, 60)]]
    assert groups(diff(result("a", BASE), result("b", other))) == [(C.OCTAVE, 5.0, 6.0)]


def test_unmatched_voice_and_nearby_repeats_become_one_item():
    third = [(1.0, 1.4, 50), (1.5, 2.0, 50), (5.0, 5.5, 50)]
    got = diff(result("a", BASE), result("b", [*BASE, third]))["review"]
    assert [(x["group"], x["start"], x["end"]) for x in got] == [(C.ONE_ONLY, 1.0, 2.0), (C.ONE_ONLY, 5.0, 5.5)]
    assert all("짝을 찾지 못한 B" in x["text"] and x["voices"] == "Voice 03" for x in got)


def test_marks_of_one_side_only_and_chunk_joins():
    cross = {"kind": "crossing", "start": 4.4, "end": 4.6, "voice_ids": ["aa0", "aa1"]}
    joint = {"kind": "ambiguous", "start": 6.0, "end": 6.1, "voice_ids": ["aa0"], "text": "", "path": {"kind": "chunk", "margin": 1.0, "chosen": "stay"}}
    a = result("a", BASE, items=(cross, joint))
    assert groups(diff(a, result("b", BASE))) == [(C.CROSS, 4.4, 4.6), (C.JOINT, 6.0, 6.1)]
    both = result("b", BASE, items=({**cross, "voice_ids": ["ba0", "ba1"]},))
    assert groups(diff(a, both)) == [(C.JOINT, 6.0, 6.1)]  # 둘 다 표시한 곳은 차이가 아니다


def test_only_the_shared_range_is_reviewed_and_other_source_is_flagged():
    a = result("a", BASE, meta={"input": {"hash": "x"}})
    b = result("b", [[(4.0, 7.0, 76)], [(4.0, 6.0, 60)]], start=3.8, end=8.0, meta={"input": {"hash": "y"}})
    d = diff(a, b)
    assert not d["same_input"] and groups(d) == [(C.EDGE, 6.0, 7.0)]


# --- 반영 미리보기의 개수 -------------------------------------------------------------------


def test_apply_counts_add_up_for_every_mode():
    reg = ST.region_from_result("region_001", result("r1", BASE))
    v = reg.voices[0]
    edited = replace(v.notes[1], pitch=75)
    gone = v.notes[0]
    now = ST.mark_deletions(reg, reg.with_voice(replace(v, notes=(edited, v.notes[2]))))
    new = result("r2", [[(1.0, 2.0, 72), (2.5, 3.5, 74), (4.0, 5.4, 76), (7.2, 7.8, 77)], [(1.0, 2.0, 64), (4.0, 7.0, 60)], [(1.0, 2.0, 50)]])
    total = sum(len(x.notes) for x in new.voices)
    for mode in (E.PROTECT, E.AUTO_ONLY, E.REPLACE):
        p = E.apply_result(now, new, mode)
        c = p.counts()
        assert c["추가"] + c["교체"] + c["제외"] + c["충돌"] == total, (mode, c)
        assert c["추가"] >= 0 and c["지움"] <= p.removed + p.removed_edited
        assert p.needs_consent == (mode == E.REPLACE)
        ids = {n.id for x in p.region.voices for n in x.notes}
        assert (edited.id in ids) == (mode != E.REPLACE) and gone.id not in ids
    lock = E.apply_result(ST.mark_deletions(now, now.with_voice(replace(now.voices[1], locked=True))), new, E.REPLACE)
    assert lock.held == 2 and sum(lock.counts()[k] for k in ("추가", "교체", "제외", "충돌")) == total
    p = E.apply_result(now, new, E.PROTECT)
    assert p.counts() == {"유지": 1, "추가": 2, "교체": 3, "제외": 1, "충돌": 1, "지움": 1}
    assert E.apply_result(now, new, E.AUTO_ONLY).counts()["제외"] == 2  # 직접 지운 자리 1 + 없는 성부 1
