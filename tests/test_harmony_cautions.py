"""v0.7.4.1: 분석한 소리와 성부 수의 불확실성을 결과에서 바로 알린다. 음표를 복제하거나 성부를 지어내지 않는다."""

import csv
import io
import json
from dataclasses import replace

import pytest

from amp.devtools.synth import SR, sung
from amp.engine.harmony import analysis as HA
from amp.engine.harmony import cautions as CA
from amp.engine.harmony import review as RV
from amp.engine.harmony import state as ST
from amp.engine.harmony.analysis import HarmonySettings
from amp.export import harmony_export as X
from tests.test_harmony_export import make_region, one, prep


def with_result(region, **kw):
    res = replace(region.results[0], **kw)
    return replace(region, results=(res, *region.results[1:]))


def test_unison_is_one_voice_with_a_review_item_and_no_copied_notes():
    rows = [(0.5, 1.4, 67), (1.5, 2.4, 69), (2.5, 3.4, 71)]
    y = 0.4 * sung(rows, 4.0, vibrato_cents=15) + 0.4 * sung(rows, 4.0, vibrato_cents=20)
    r = HA.analyze_array(y, SR, HarmonySettings(expected_voices=2), 0.2, 3.8)
    assert len(r.voices) == 1 and [n.pitch for n in r.voices[0].notes] == [67, 69, 71]
    assert CA.shortfall(r) == (2, 1)
    assert CA.ONE_VOICE in CA.of_result(r) and any("성부 2개를 지정했지만 1개만" in x for x in CA.of_result(r))
    reg = ST.region_from_result("region_001", r)
    rows = [(it, s) for it, s in RV.items_of(reg) if it.kind == "hm_count_short"]
    assert len(rows) == 1 and rows[0][1] == "open" and rows[0][0].severity == "high" and (rows[0][0].start, rows[0][0].end) == (0.2, 3.8)


def test_shortfall_needs_an_explicit_count():
    reg = make_region()
    res = reg.results[0]
    assert CA.shortfall(res) is None and CA.region_items(reg) == [] and CA.of_result(res) == []
    for want, expect in ((2, None), (1, None), (3, (3, 2)), (5, (5, 2))):
        assert CA.shortfall(replace(res, settings=HarmonySettings(expected_voices=want, max_voices=5))) == expect
    assert CA.shortfall(replace(res, settings=HarmonySettings(expected_voices=3), voices=())) is None  # 못 찾은 결과는 쓰지 않는다


def test_mismatch_can_be_marked_or_filled_and_is_not_stored():
    from amp.project import harmony_io

    plain = make_region()
    reg = with_result(plain, settings=HarmonySettings(expected_voices=3))
    (item, status), = [x for x in RV.items_of(reg) if x[0].kind == "hm_count_short"]
    assert status == "open" and RV.find(ST.HarmonyState((reg,), reg.region_id), item)[0] is reg
    marked = replace(reg, marks=RV.mark_updates([item], "checked"))
    assert {it.kind: s for it, s in RV.items_of(marked)}["hm_count_short"] == "checked"
    extra = replace(reg.voices[1], voice_id="voice_x", name="더한 성부", sources=(), notes=tuple(replace(n, id=n.id + "x", origin_ids=()) for n in reg.voices[1].notes))
    full = replace(reg, voices=(*reg.voices, extra))
    assert {it.kind: s for it, s in RV.items_of(full)}["hm_count_short"] == "fixed"  # 사용자가 채웠다
    empty = replace(reg, voices=(*reg.voices, replace(extra, notes=())))
    assert {it.kind: s for it, s in RV.items_of(empty)}["hm_count_short"] == "open"
    # 저장하는 항목 목록은 분석이 만든 것 그대로다. 0.7.4 파일을 바꾸지 않고도 표시된다
    assert [i["kind"] for i in reg.results[0].items] == ["unassigned"]
    assert "count_short" not in json.dumps(harmony_io.region_to_dict(reg), ensure_ascii=False, default=repr)


def test_partial_reanalysis_shortfall_is_shown_only_when_accepted():
    reg = make_region()
    part = replace(reg.results[0], result_id="r2", start=12.0, end=13.5, settings=HarmonySettings(expected_voices=4))
    kept = replace(reg, results=(*reg.results, part))
    assert CA.region_items(kept) == []  # 보관만 한 결과
    v = replace(kept.voices[0], sources=(*kept.voices[0].sources, ("r2", "a0")))
    used = replace(kept, voices=(v, kept.voices[1]))
    assert [(x["start"], x["end"], x["wanted"]) for x in CA.region_items(used)] == [(12.0, 13.5, 4)]


@pytest.mark.parametrize("kind", ["original", "vocals"])
def test_source_is_recorded_and_original_is_warned_everywhere(kind):
    label = "원본 (분리하지 않음)" if kind == "original" else "보컬 (htdemucs)"
    base = make_region()
    reg = with_result(base, settings=HarmonySettings(expected_voices=3),
                      meta={**base.results[0].meta, "input": {"kind": kind, "id": "", "hash": "h", "label": label}})
    assert (CA.FROM_ORIGINAL in CA.of_result(reg.results[0])) is (kind == "original")
    p = prep(reg)
    for fmt in ("midi", "ustx", "ufdata", "musicxml", "json", "csv", "wav"):
        rep = one(p, fmt).report
        assert f"화음을 분석한 소리: {label}" in rep.info
        assert (CA.FROM_ORIGINAL in rep.warnings) is (kind == "original")
        assert sum("성부 3개를 지정했지만 2개만" in w for w in rep.warnings) == 1
    d = json.loads(one(p, "json").data)
    assert d["results"][0]["input"]["kind"] == kind
    assert [i["reasons"] for i in d["review_items"] if i["kind"] == "count_short"] == [["지정한 성부 수보다 적게 찾음"]]
    table = next(f for f in X.build(p, "csv") if f.path.endswith("_review.csv"))
    assert any(r["kind"] == "count_short" for r in csv.DictReader(io.StringIO(table.data.decode("utf-8-sig"))))
