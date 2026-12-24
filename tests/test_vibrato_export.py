"""비브라토 내보내기 (v0.7.4.2): 단위, 한쪽 진폭, 이중 적용 없음, 성부 섞임 없음."""

import csv
import io
import json
import math

import mido
import numpy as np
import pytest
import yaml

from amp.core.model import AnalysisResult, Note, PitchCurve, Project, Score
from amp.core.tempo import TempoMap, TempoPoint
from amp.devtools.vibrato_export_eval import measure as remeasure
from amp.devtools.vibrato_export_eval import openutau_pitch as openutau
from amp.engine.acoustics import vibrato as VA
from amp.export import changes as CH
from amp.export import formats as F
from amp.export import harmony_export as HX
from amp.export import single as S
from amp.export import ufdata, ustx
from amp.export import vibrato as VB
from amp.export.common import ExportOptions
from tests.test_harmony_export import make_region

FR = 100.0


def song(parts, dur=8.0, drift=0.0):
    """parts: (시작, 끝, 음높이, 비브라토 시작, 비브라토 끝, Hz, 한쪽 센트, 위상)."""
    t = np.arange(int(dur * FR)) / FR
    midi = np.full(len(t), np.nan)
    notes = []
    for i, (a, b, p, va, vb, hz, cents, ph) in enumerate(parts):
        m = (t >= a) & (t < b)
        midi[m] = p + drift * (t[m] - a)
        v = (t >= va) & (t < vb) & m
        midi[v] += cents / 100 * np.sin(2 * math.pi * (hz * (t[v] - va) + ph))
        notes.append(Note(f"n{i}", a, b, p))
    f0 = 440 * 2 ** ((midi - 69) / 12)
    curve = PitchCurve(0.0, FR, f0.astype(np.float32), np.where(np.isfinite(f0), 0.9, 0.0).astype(np.float32))
    tempo = TempoMap((TempoPoint(0.0, 100.0),), 4, 4)
    return Project(analysis=AnalysisResult(duration=dur, tempo=tempo, notes=(), pitch_curve=curve), score=Score(tempo, notes))


def seg(a, b, hz, cents, status="completed"):
    return VB.Vibrato(a, b, hz, cents, 2 * cents, cents * 1.1, (b - a) * hz, 0.95, status, "", "waveform", "m", "2")


PARTS = [(0.5, 2.5, 60, 1.2, 2.5, 6.0, 45, 0.3), (3.0, 3.5, 62, 0, 0, 6, 0, 0), (4.0, 6.5, 67, 4.6, 6.4, 5.2, 80, 0.7)]
VIBS = (seg(1.2, 2.5, 6.0, 45), seg(4.6, 6.4, 5.2, 80))


def opts(**kw):
    return ExportOptions(vibrato="params", vibratos=VIBS, **kw)


@pytest.mark.parametrize("pitch", ["none", "simple", "detailed"])
def test_ustx_units_and_no_double_application(pitch):
    p = song(PARTS)
    doc, rep = ustx.build(p, opts(pitch=pitch))
    a, b, c = (n["vibrato"] for n in doc["voice_parts"][0]["notes"])
    assert a["period"] == pytest.approx(1000 / 6.0, abs=0.01) and c["period"] == pytest.approx(1000 / 5.2, abs=0.01)  # Hz가 아니라 주기(ms)
    assert (a["depth"], c["depth"]) == (45, 80)  # 봉우리 간 폭(90·160)이 아니라 한쪽 진폭
    assert b["length"] == 0 and a["length"] == pytest.approx(65.0, abs=0.2) and c["length"] == pytest.approx(76.0, abs=0.2)
    assert a["shift"] == pytest.approx(30, abs=3) and c["shift"] == pytest.approx(70, abs=3)
    got = openutau(doc)
    for (t, y), (hz, cents) in zip((got[0], got[2]), ((6.0, 45), (5.2, 80)), strict=True):
        s = [x for x in remeasure(t, y) if x.status == "completed"]
        assert len(s) == 1 and s[0].rate_hz == pytest.approx(hz, rel=0.04)
        assert 0.8 * cents <= s[0].extent_cents <= 1.1 * cents  # 두 번 들어가면 2배가 된다
    # 원래 곡선과의 차이
    for i in (0, 2):
        t, y = got[i]
        f = np.interp(t, np.arange(len(p.analysis.pitch_curve.f0_hz)) / FR, np.nan_to_num(p.analysis.pitch_curve.f0_hz, nan=1.0))
        m = (t > t[0] + 0.05) & (t < t[-1] - 0.05)
        err = np.sqrt(np.mean((y[m] - (69 + 12 * np.log2(f[m] / 440))) ** 2))
        assert err < 0.12, err
    assert any("비브라토" in x for x in rep.info) and [c.kind for c in rep.log] == ["vibrato", "vibrato"]


def test_double_application_would_be_seen():
    """위 시험이 이중 적용을 실제로 잡는지: 곡선에서 덜어 내지 않으면 폭이 1.5배를 넘는다."""
    p = song(PARTS)
    doc, _ = ustx.build(p, opts(pitch="detailed"))
    plain, _ = ustx.build(p, ExportOptions(pitch="detailed"))
    for n, m in zip(doc["voice_parts"][0]["notes"], plain["voice_parts"][0]["notes"], strict=True):
        n["pitch"] = m["pitch"]
    t, y = openutau(doc)[0]
    assert max(s.extent_cents for s in remeasure(t, y)) > 1.5 * 45


def test_glide_and_slow_drift_stay_in_the_curve():
    p = song([(0.5, 3.0, 60, 1.0, 3.0, 5.5, 60, 0.0)], drift=0.4)
    doc, _ = ustx.build(p, ExportOptions(pitch="detailed", vibrato="params", vibratos=(seg(1.0, 3.0, 5.5, 60),)))
    pts = doc["voice_parts"][0]["notes"][0]["pitch"]["data"]
    ys = np.array([q["y"] for q in pts]) / 10
    xs = np.array([q["x"] for q in pts]) / 1000
    m = (xs < 0.5) | ((xs > 0.72) & (xs < 2.28))  # 비브라토가 커지고 줄어드는 앞뒤 10%에는 나머지를 남긴다
    assert np.abs(ys - 0.4 * xs)[m].max() < 0.1 and len(pts) < 20  # 흔들림(±0.6반음)은 빠지고 음이 올라가는 흐름은 남는다


def test_vibrato_that_stops_before_the_note_end_is_left_in_the_curve():
    p = song([(0.5, 3.5, 60, 1.0, 2.2, 6.0, 50, 0.0)])
    o = ExportOptions(pitch="detailed", vibrato="params", vibratos=(seg(1.0, 2.2, 6.0, 50),))
    doc, rep = ustx.build(p, o)
    n = doc["voice_parts"][0]["notes"][0]
    assert n["vibrato"]["length"] == 0 and n["pitch"] == ustx.build(p, ExportOptions(pitch="detailed"))[0]["voice_parts"][0]["notes"][0]["pitch"]
    assert [c.kind for c in rep.log] == ["vibrato_skipped"] and "피치 곡선에는 있음" in rep.log[0].text


def test_values_outside_what_openutau_accepts_are_clamped_and_uncertain_ones_skipped():
    p = song([(0.5, 3.0, 60, 1.0, 3.0, 5.0, 260, 0.0), (4.0, 6.0, 60, 4.5, 6.0, 6.0, 40, 0.0)])
    o = ExportOptions(vibrato="params", vibratos=(seg(1.0, 3.0, 5.0, 260), seg(4.5, 6.0, 6.0, 40, "uncertain")))
    doc, rep = ustx.build(p, o)
    a, b = (n["vibrato"] for n in doc["voice_parts"][0]["notes"])
    assert a["depth"] == 200 and b["length"] == 0
    assert any("불확실한 1곳" in x for x in rep.info)
    assert "넘" in rep.log[0].text


def test_no_analysis_is_said_and_changes_nothing():
    p = song(PARTS)
    a = S.build("ustx", p, ExportOptions(pitch="simple"))[0]
    b = S.build("ustx", p, ExportOptions(pitch="simple", vibrato="params"))[0]
    assert a.data == b.data and any("분석 결과가 없어" in x for x in b.report.warnings)


def bends(data, tm):
    out, tick = [], 0
    for m in mido.MidiFile(file=io.BytesIO(data)).tracks[-1]:
        tick += m.time
        if m.type == "pitchwheel":
            out.append((tm.seconds(tick), m.pitch / 8191 * F.BEND_RANGE))
    return np.array(out)


def test_midi_bend_only_carries_the_measured_vibrato():
    p = song(PARTS)
    f = S.build("midi", p, opts())[0]
    from amp.export.synth_prep import for_export

    tm = for_export(p, [], ExportOptions())[1]
    b = bends(f.data, tm)
    cc = [m.control for m in mido.MidiFile(file=io.BytesIO(f.data)).tracks[-1] if m.type == "control_change"]
    assert cc[:4] == [101, 100, 6, 38]  # 벤드 범위
    m = (b[:, 0] >= 1.2) & (b[:, 0] < 2.5)
    assert 0.40 <= np.abs(b[m, 1]).max() <= 0.46 and np.median(np.diff(b[m, 0])) < 0.012
    assert not ((b[:, 0] > 2.51) & (b[:, 0] < 4.59)).any() and b[b[:, 0] >= 2.49][0, 1] == pytest.approx(0, abs=0.05)
    s = remeasure(b[m, 0], 60 + b[m, 1])
    assert s and s[0].rate_hz == pytest.approx(6.0, rel=0.05)
    assert {c.kind for c in f.diffs[0].items} == {"vibrato"}


def test_midi_with_a_curve_only_gets_denser_not_doubled():
    p = song(PARTS)
    from amp.export.synth_prep import for_export

    tm = for_export(p, [], ExportOptions())[1]
    coarse = bends(S.build("midi", p, ExportOptions(pitch="detailed"))[0].data, tm)
    fine = bends(S.build("midi", p, opts(pitch="detailed"))[0].data, tm)
    at = lambda b, x, y: b[(b[:, 0] >= x) & (b[:, 0] < y)]  # noqa: E731
    assert len(at(fine, 1.2, 2.5)) > 3 * len(at(coarse, 1.2, 2.5)) and np.array_equal(at(fine, 3.0, 3.6), at(coarse, 3.0, 3.6))
    assert 0.42 <= np.abs(at(fine, 1.25, 2.45)[:, 1]).max() <= 0.46


def test_ufdata_has_no_vibrato_field():
    p = song(PARTS)
    a, _ = ufdata.build(p, ExportOptions(pitch="detailed"))
    b, rep = ufdata.build(p, opts(pitch="detailed"))
    assert a == b and any("따로 더하지 않음" in x for x in rep.info)
    c, rep = ufdata.build(p, opts())
    assert c["project"]["tracks"][0]["pitch"] is None and any("피치 곡선을 켜야" in x for x in rep.warnings)
    assert set(c["project"]["tracks"][0]["notes"][0]) == {"key", "tickOn", "tickOff", "lyric", "phoneme"}


def test_json_and_csv_keep_the_analysis():
    p = song(PARTS)
    vibs = (*VIBS, seg(3.0, 3.4, 7.0, 20, "uncertain"))
    o = ExportOptions(vibrato="params", vibratos=vibs, range=(0.0, 5.0))
    d = json.loads(S.build("json", p, o)[0].data)["vibrato"]
    assert d["segments"][0] == {"start": 1.2, "end": 2.5, "duration": 1.3, "rate_hz": 6.0, "period_ms": 166.7, "extent_cents": 45.0, "extent_pp_cents": 90.0,
                                "max_extent_cents": 49.5, "cycles": 7.8, "regularity": 0.95, "status": "completed", "reason": "", "measured_from": "waveform",
                                "pitch_model": "m", "analysis_version": "2", "note_ids": ["n0"]}
    assert [x["status"] for x in d["segments"]] == ["completed", "completed", "uncertain"] and "한쪽 진폭" in d["definitions"]["extent_cents"]
    files = S.build("csv", p, o)
    assert [f.path for f in files] == ["", "-vibrato"]
    rows = list(csv.DictReader(io.StringIO(files[1].data.decode("utf-8-sig"))))
    assert [(r["rate_hz"], r["extent_cents"], r["extent_pp_cents"], r["note_ids"]) for r in rows[:1]] == [("6.0", "45.0", "90.0", "n0")]
    assert "vibrato" not in json.loads(S.build("json", p, ExportOptions(vibratos=vibs))[0].data) and len(S.build("csv", p, ExportOptions(vibratos=vibs))) == 1


def test_stale_or_failed_analysis_is_not_used():
    from types import SimpleNamespace

    from amp.core import result_meta as RM

    s = VA.VibratoSegment(1.0, 2.0, 6.0, 40.0, 80.0, 45.0, 60.0, 0.9, 0.0, 0.0, None, 6.0, measured_from="waveform")
    res = lambda st: SimpleNamespace(vibrato=[s], meta={"vibrato": RM.make_meta("x", 1, "h", status=st)}, pitch_source=lambda _k: {"model_id": "crepe"})  # noqa: E731
    v, = VB.from_acoustics(res(RM.COMPLETED))
    assert (v.extent_cents, v.extent_pp_cents, v.pitch_model, v.measured_from) == (40.0, 80.0, "crepe", "waveform")
    assert VB.from_acoustics(res(RM.STALE)) == () == VB.from_acoustics(None) == VB.from_acoustics(res(RM.FAILED))


# --- 성부별 -----------------------------------------------------------------------------------


def harmony():
    """성부 1만 비브라토가 있는 화음 구간."""
    from dataclasses import replace

    r = make_region(lyrics=False)
    out = []
    for i, v in enumerate(r.voices):
        n = v.notes[0]
        n = n.with_(start=11.0, end=13.0)
        t = 10.0 + np.arange(400) / FR
        c = np.full(400, np.nan)
        m = (t >= 11.0) & (t < 13.0)
        c[m] = n.pitch + (0.5 * np.sin(2 * math.pi * 6 * t[m]) if i == 0 else 0.0)
        out.append(replace(v, notes=(n,), curve=PitchCurve(10.0, FR, 440 * 2 ** ((c - 69) / 12), np.full(400, 0.9))))
    return replace(r, voices=tuple(out))


@pytest.mark.parametrize("line", ["original", "region"])
def test_each_voice_uses_only_its_own_curve(line):
    r = harmony()
    tempo = TempoMap((TempoPoint(0.0, 120.0),), 4, 4)
    o = HX.HarmonyExportOptions(vibrato="params", pitch="detailed", timeline=line, span=(10.5, 14.0))
    files = HX.build_package(HX.prepare(r, tempo, o, 20.0), ("ustx", "midi", "json", "csv"), True, False)
    by = {f.fmt if f.fmt != "csv" else f.path: f for f in files if f.path != "manifest.json"}
    a, b = (p["notes"][0]["vibrato"] for p in yaml.safe_load(by["ustx"].data)["voice_parts"][:2])
    assert a["length"] > 80 and a["period"] == pytest.approx(166.7, abs=5) and a["depth"] == pytest.approx(50, abs=6)
    assert b["length"] == 0  # 다른 성부의 비브라토를 복제하지 않는다
    t, y = openutau(yaml.safe_load(by["ustx"].data))[0]
    assert max(s.extent_cents for s in remeasure(t, y)) < 58
    vs = json.loads(by["json"].data)["voices"]
    start = 0.5 if line == "region" else 11.0
    assert len(vs[0]["vibrato"]["segments"]) == 1 and vs[1]["vibrato"]["segments"] == [] and vs[0]["vibrato"]["segments"][0]["start"] == pytest.approx(start, abs=0.15)
    assert vs[0]["vibrato"]["segments"][0]["pitch_model"] == HX.VOICE_CURVE
    table = next(f for p, f in by.items() if "vibrato" in p)
    rows = list(csv.DictReader(io.StringIO(table.data.decode("utf-8-sig"))))
    assert len(rows) == 1 and float(rows[0]["extent_pp_cents"]) == pytest.approx(2 * float(rows[0]["extent_cents"]), rel=0.1)


def test_vibrato_changes_are_a_group_of_their_own():
    assert CH.KINDS["vibrato"][0] == CH.KINDS["vibrato_skipped"][0] == CH.EXPRESSION
    p = song(PARTS)
    d = S.build("ustx", p, opts())[0].diffs[0]
    assert d.conflicts == 0 and [c.label for c in d.items] == ["비브라토를 적음", "비브라토를 적음"]
