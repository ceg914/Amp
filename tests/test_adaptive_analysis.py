"""v0.7.2 적응형 분석: 목적별 피치 소스, 비브라토 v2, 호흡 v2, 교차 검증, 추천·합성 곡선, 음절 시간 후보, 정답 고치기.

정답이 있는 합성 자료로 동작을 확인한다. 정확도 평가는 docs/eval_v072 (여기 숫자는 동작 확인용 문턱)."""

from __future__ import annotations

import io
import json
import shutil

import numpy as np
import pytest
import soundfile as sf

from amp.compare import adaptive as AD
from amp.compare import pitch_check as K
from amp.compare import suggestions as S
from amp.core import result_meta as RM
from amp.core.errors import AnalysisError, EditError
from amp.core.model import Note
from amp.devtools import acoustic_cases as C
from amp.devtools.synth import SR, breath_noise, sung
from amp.engine import pitch_policy as PP
from amp.engine import pitch_runs as PR
from amp.engine import validation as V
from amp.engine.acoustics import breath as B
from amp.engine.acoustics import breath2 as B2
from amp.engine.acoustics import run as R
from amp.engine.acoustics import vibrato as VB
from amp.engine.dsp.pitch import to_pitch_sr, track_pitch
from tests.conftest import note

MEL = [(0.5, 1.4, 64), (1.5, 2.6, 67), (3.4, 4.4, 69), (4.5, 5.6, 67)]
DUR = 6.5


def make_runner(calls=None, broken=()):
    from amp.engine import worker

    def runner(command, args, progress=None, token=None, numba_cache_dir=None):
        if calls is not None:
            calls.append((command, args.get("model") or [j["kind"] for j in args.get("jobs", ())]))
        if args.get("model") in broken:
            raise AnalysisError("시험: 모델을 쓸 수 없습니다")
        old = worker._PROTO
        worker._PROTO = io.StringIO()
        try:
            return worker.COMMANDS[command](args)
        finally:
            worker._PROTO = old

    return runner


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    """한 번 분석한 프로젝트 (비브라토 45센트, 숨 하나)."""
    d = tmp_path_factory.mktemp("adaptive")
    y = sung(MEL, DUR, vibrato_cents=45) + breath_noise(DUR, [(2.85, 3.3)], level_db=-32)
    y = y + np.random.default_rng(0).standard_normal(len(y)).astype(np.float32) * 1e-4
    sf.write(d / "v.wav", np.stack([y, y], 1), SR)
    inp = PR.PitchInput(str(d / "v.wav"), "vocals", "stems:x", "1" * 64, "a" * 64, DUR, "보컬")
    snap = R.Snapshot([Note(f"n{i}", a, b, m) for i, (a, b, m) in enumerate(MEL)])
    calls = []
    R.run(inp, d / "analysis", make_runner(calls), snap, cache_root=str(d / "cache"))
    return d, inp, snap, calls


@pytest.fixture
def project(base, tmp_path):
    d, inp, snap, _calls = base
    shutil.copytree(d / "analysis", tmp_path / "analysis")
    shutil.copytree(d / "cache", tmp_path / "cache")
    return tmp_path / "analysis", inp, snap, str(tmp_path / "cache")


def fake_run(adir, inp, model="fcpe", change=None):
    """저장된 외부 모델 결과 흉내 (토치 없이). pYIN 결과를 복사해 change로 바꾼다."""
    store = PR.PitchRunStore(adir)
    req = PR.PitchRunRequest(inp, str(adir), ("pyin",), cache_root=str(adir.parent / "cache"))
    pyin = PR.run_models(req, make_runner()).runs[0]
    f0 = pyin.f0_hz.copy()
    if change is not None:
        f0 = change(f0)
    st = PR.settings_for(model, req.fmin, req.fmax, None)
    meta = RM.make_meta(PR.SCHEMA, PR.SCHEMA_VERSION, inp.source_sha256, input_kind=inp.kind, input_id=inp.input_id,
                        input_hash=inp.input_hash, model_id=model, model_version="시험", analysis_settings=st)
    run = PR.PitchRun(PR.run_key(model, inp, st, None), meta, 0, f0.astype(np.float32), np.isfinite(f0).astype(np.float32),
                      np.isfinite(f0), {"confidence_kind": "fcpe_activation", "device": "cpu"})
    store.save(run)
    return pyin, run


# --- 목적별 피치 소스 --------------------------------------------------------------------

def test_policy_defaults_presets_regions_and_unreadable_file(tmp_path):
    p = PP.load(tmp_path)
    assert all(p.model_for(k) == "pyin" for k in PP.PURPOSES if k != "voices") and p.model_for("voices") == PP.MULTIPITCH
    for fixed in PP.FIXED:
        with pytest.raises(ValueError):
            p.with_source(fixed, "fcpe")
    assert p.with_preset("vibrato", {"pyin"}).model_for("vibrato") == "pyin"  # 없는 모델은 고르지 않는다
    assert p.with_preset("vibrato", {"pyin", "crepe_tiny"}).model_for("vibrato") == "crepe_tiny"
    q = p.with_source("vibrato", "fcpe").with_region(PP.RegionChoice(1.0, 3.0, "fcpe", "f1"))
    q = q.with_region(PP.RegionChoice(1.5, 2.0, "crepe_full", "c1", "recommend", ("이유",)))
    assert [(r.start, r.end, r.model_id) for r in q.regions] == [(1.0, 1.5, "fcpe"), (1.5, 2.0, "crepe_full"), (2.0, 3.0, "fcpe")]
    PP.save(tmp_path, q)
    back = PP.load(tmp_path)
    assert back.mode == "manual" and back.model_for("vibrato") == "fcpe" and back.model_for("onsets") == "pyin"
    assert back.regions[1].origin == "recommend" and back.regions[1].reasons == ("이유",)
    (tmp_path / PP.FILE_NAME).write_text("깨진 파일", encoding="utf-8")
    assert PP.load(tmp_path).mode == "basic"
    PP.save(tmp_path, p)
    kept = [f for f in tmp_path.iterdir() if f.name != PP.FILE_NAME]
    assert len(kept) == 1 and kept[0].read_text(encoding="utf-8") == "깨진 파일"  # 읽지 못한 파일은 남긴다


def test_purpose_source_reruns_only_dependent_analyses(project):
    adir, inp, snap, cache = project
    before = R.load(adir)
    _pyin, fcpe = fake_run(adir, inp, change=lambda f: np.r_[np.full(56, np.nan), f[56:]].astype(np.float32))
    policy = PP.PitchPolicy().with_source("onsets", "fcpe")
    calls = []
    res = R.run(inp, adir, make_runner(calls), snap, cache, policy=policy, only=("onsets",))
    assert not any(j for c, j in calls if c == "acoustic_features")  # 비브라토·호흡은 다시 계산하지 않는다
    assert not any(c not in ("acoustic_features",) for c, _j in calls)  # pYIN·FCPE도 저장한 결과를 쓴다
    src = res.pitch_source("boundaries")
    assert src["model_id"] == "fcpe" and src["pitch_run_id"] == fcpe.run_id and src["frame_interval_ms"] == 10
    assert res.boundaries[0].voiced_onset == pytest.approx(0.56, abs=0.02) and before.boundaries[0].voiced_onset < 0.54
    for k in ("vibrato", "breath", "phonation"):
        assert res.meta[k].created_at == before.meta[k].created_at and res.pitch_source(k)["model_id"] == "pyin"
    assert [s.to_dict() for s in res.vibrato] == [s.to_dict() for s in before.vibrato]
    m = R.load(adir).meta["boundaries"]
    assert m.source_audio_hash == "a" * 64 and m.input_hash == "1" * 64 and m.dependencies["pitch"]["confidence_kind"]
    assert list((adir / R.HISTORY_DIR).glob("boundaries-*.json"))  # 이전 결과는 history에


def test_missing_model_falls_back_with_reason(project):
    adir, inp, snap, cache = project
    res = R.run(inp, adir, make_runner(broken=("fcpe",)), snap, cache, policy=PP.PitchPolicy().with_source("vibrato", "fcpe"), only=("vibrato",))
    src = res.pitch_source("vibrato")
    assert src["model_id"] == "pyin" and src["requested_model"] == "fcpe" and "쓸 수 없습니다" in src["fallback_reason"]
    assert "pYIN으로 분석했습니다" in res.meta["vibrato"].status_reason and res.vibrato


def test_changed_audio_forces_full_run(project):
    adir, inp, snap, cache = project
    from dataclasses import replace

    calls = []
    other = replace(inp, input_id="stems:y", input_hash="2" * 64)
    res = R.run(other, adir, make_runner(calls), snap, cache, only=("breath",))
    assert {m.input_hash for m in res.meta.values()} == {"2" * 64}
    assert ("acoustic_features", ["vibrato", "breath"]) in calls


def test_v071_files_open_and_survive_reanalysis(project):
    """v0.7.1 형식(schema 1, 새 칸 없음)을 그대로 읽고, 다시 분석해도 원래 파일은 history에 남는다."""
    adir, inp, snap, cache = project
    new_seg = ("measured_from", "curve_rate_hz", "curve_extent_cents", "spread_cents")
    originals = {}
    for kind, name in R.FILES.items():
        j = json.loads((adir / name).read_text(encoding="utf-8"))
        j["schema_version"] = 1
        j["meta"].pop("dependencies", None)
        if kind == "vibrato":
            j["meta"]["analysis_version"] = "1"
            j["segments"] = [{k: v for k, v in s.items() if k not in new_seg} for s in j["segments"]]
        if kind == "breath":
            j["meta"]["analysis_version"] = "1"
            for k in ("other_sounds", "breath_unmatched", "breath_version", "score_note"):
                j.pop(k, None)
            j["breaths"] = [{k: v for k, v in b.items() if k not in ("snr_db", "reasons")} for b in j["breaths"]]
            j["overrides"] = {"breath_status": {"b1": "confirmed"}}
            j["breaths"][0]["status"] = "confirmed"
        (adir / name).write_text(json.dumps(j, ensure_ascii=False), encoding="utf-8")
        originals[kind] = (adir / name).read_bytes()
    old = R.load(adir)
    assert old is not None and old.breath_version == "1" and old.vibrato[0].measured_from == "curve"
    assert old.breaths[0].status == "confirmed" and old.pitch_source("vibrato") == {}
    res = R.run(inp, adir, make_runner(), snap, cache)
    assert res.breath_version == "2" and res.breaths[0].status == "confirmed"  # 사용자 확정은 새 결과로 이어진다
    for kind in ("vibrato", "breath"):
        kept = list((adir / R.HISTORY_DIR).glob(f"{kind}-*.json"))
        assert len(kept) == 1 and kept[0].read_bytes() == originals[kind]


# --- 비브라토 v2 -----------------------------------------------------------------------------

def _tone(f0, tilt=1.3):
    n = int(len(f0) / 100 * 16000)
    f = np.interp(np.arange(n) / 160.0, np.arange(len(f0)), f0)
    ph = 2 * np.pi * np.cumsum(f) / 16000
    y = sum(0.25 / k ** tilt * np.sin(k * ph) for k in range(1, 9))
    e = np.minimum(1, np.minimum(np.arange(n), np.arange(n)[::-1]) / 800)
    return (y * e + np.random.default_rng(1).standard_normal(n) * 1e-4).astype(np.float32)


@pytest.mark.parametrize("rate,ext", [(5.2, 40), (6.8, 70)])
def test_vibrato_extent_is_measured_from_waveform(rate, ext):
    t = np.arange(250) / 100
    y = _tone(262.0 * 2 ** (ext * np.sin(2 * np.pi * rate * t) / 1200))
    f0 = track_pitch(y, 16000).f0_hz.astype(np.float64)
    seg = VB.analyze(f0, y, 100.0)
    assert len(seg) == 1 and seg[0].measured_from == "waveform"
    assert abs(seg[0].extent_cents - ext) < 5 and abs(seg[0].rate_hz - rate) < 0.15
    assert abs(seg[0].extent_pp_cents - 2 * ext) < 10
    assert seg[0].curve_extent_cents < ext - 3  # pYIN 곡선은 폭을 줄여 본다: 두 값을 모두 남긴다
    curve_only = VB.analyze(f0, None, 100.0)
    assert curve_only and curve_only[0].measured_from == "curve"  # 파형이 없으면 곡선으로, 그렇다고 적는다


def test_trill_and_glide_are_not_vibrato():
    t = np.arange(200) / 100
    for cents in (100.0 * np.sign(np.sin(2 * np.pi * 6.0 * t)), np.interp(t, [0, 0.8, 1.2, 2], [0, 0, 400, 400])):
        y = _tone(262.0 * 2 ** (cents / 1200))
        f0 = track_pitch(y, 16000).f0_hz.astype(np.float64)
        assert not [s for s in VB.analyze(f0, y, 100.0) if s.status == "completed"]


# --- 호흡 v2 -----------------------------------------------------------------------------------

def _mix(residual_db, breaths=((2.85, 3.3),)):
    """노래(쉼 2.6~3.4초) + 숨 + 반주 잔여 + 음 앞 무성 자음."""
    y = sung(MEL, DUR)
    rng = np.random.default_rng(3)
    if breaths:
        y = y + breath_noise(DUR, list(breaths), level_db=-32)
    i = int(3.33 * SR)
    y[i:i + int(0.06 * SR)] += rng.standard_normal(int(0.06 * SR)).astype(np.float32) * 0.03
    if residual_db is not None:
        r = C.residual("backing", DUR, 4, 120.0)[: len(y)]
        ref = C.rms(y[int(0.5 * SR):int(2.6 * SR)])
        y[: len(r)] += (r * ref / C.rms(r) * 10 ** (residual_db / 20)).astype(np.float32)
    return y + rng.standard_normal(len(y)).astype(np.float32) * 1e-4


@pytest.mark.parametrize("residual_db", [None, -40, -30])
def test_breath_found_with_backing_residue_and_consonant_kept_apart(residual_db):
    y = _mix(residual_db)
    res = B2.detect(y, SR, track_pitch(y, SR).f0_hz)
    assert len(res.breaths) == 1
    b = res.breaths[0]
    assert min(b.end, 3.3) - max(b.start, 2.85) > 0.25 and b.reasons
    assert 0.0 <= b.score <= 1.0


def test_backing_only_gap_is_not_breath():
    y = _mix(-30, breaths=())
    assert B2.detect(y, SR, track_pitch(y, SR).f0_hz).breaths == []


@pytest.mark.parametrize("breaths, found", [(((2.85, 3.3),), 1), ((), 0)])
def test_breath_with_a_backing_level_that_keeps_changing(breaths, found):
    """반주 잔여가 -45dB에서 -30dB로 커지는 동안에도 숨은 찾고, 숨이 없으면 커지는 반주를 숨으로 보지 않는다."""
    y = _mix(None, breaths=breaths)
    r = C.residual("backing", DUR, 4, 120.0)[: len(y)]
    ref = C.rms(y[int(0.5 * SR):int(2.6 * SR)])
    level = np.linspace(-45, -30, len(r))
    y[: len(r)] += (r * ref / C.rms(r) * 10 ** (level / 20)).astype(np.float32)
    res = B2.detect(y, SR, track_pitch(y, SR).f0_hz)
    assert len(res.breaths) == found
    if found:
        assert min(res.breaths[0].end, 3.3) - max(res.breaths[0].start, 2.85) > 0.25


def test_user_breath_marks_follow_time_not_number():
    mk = lambda i, a, b, st="candidate": B.Breath(f"b{i}", a, b, -40.0, 0.5, 0.5, 0.7, st)  # noqa: E731
    old = [mk(1, 1.0, 1.4), mk(2, 3.0, 3.4), mk(3, 5.0, 5.3)]
    marks = B.user_marks(old, {"breath_status": {"b1": "rejected", "b2": "confirmed", "b3": "confirmed"}})
    new = [mk(1, 0.2, 0.5), mk(2, 1.02, 1.38), mk(3, 3.05, 3.42)]  # 앞에 새 후보가 끼어 번호가 밀렸고, 5초 숨은 못 찾음
    status, restored, left = B.rematch(new, marks)
    assert status["b2"] == "rejected" and status["b3"] == "confirmed" and "b1" not in status
    assert [(b.breath_id, b.start, b.end) for b in restored] == [("m1", 5.0, 5.3)] and status["m1"] == "confirmed" and left == []
    status, restored, left = B.rematch([], marks)
    assert len(restored) == 2 and [m["status"] for m in left] == ["rejected"]


# --- 교차 검증·추천·합성 곡선 -------------------------------------------------------------------

def _pr(mid, f0):
    f0 = np.asarray(f0, dtype=np.float32)
    return PR.PitchRun(mid, RM.make_meta("x", 1, "a" * 64, model_id=mid), 0, f0, np.ones(len(f0), np.float32), np.isfinite(f0))


def test_cross_check_merges_frames_and_never_fills_unvoiced():
    a = np.full(600, 220.0)
    a[:50] = a[550:] = np.nan
    b = a.copy()
    b[100:160] *= 2 ** (90 / 1200)  # 90센트 차이
    b[200:260] *= 2  # 옥타브
    b[300:340] = np.nan  # a만 유성
    b[345:360] = np.nan  # 0.05초 떨어진 것은 한 구간으로
    regs = K.find([_pr("pyin", a), _pr("fcpe", b)], [Note("n0", 1.0, 1.7, 57)])
    by = {r.kinds[0]: r for r in regs}
    assert set(by) == {"pitch", "octave", "only_one"} and len(regs) == 3
    p = by["pitch"]
    assert (p.start, p.end) == (pytest.approx(1.0, abs=0.02), pytest.approx(1.6, abs=0.02))
    assert p.median_cents == pytest.approx(90, abs=2) and p.comparable > 50 and p.note_ids == ("n0",)
    o = by["only_one"]
    assert o.end == pytest.approx(3.6, abs=0.02) and o.voiced_models == ("pYIN",) and o.voicing_mismatch > 0.8
    assert o.median_cents is None or o.comparable < 10  # 무성 구간의 음높이 차이를 만들어 내지 않는다
    assert K.find([_pr("pyin", a)]) == [] and K.find([_pr("pyin", a), _pr("fcpe", a)]) == []
    items = K.review_items(regs)
    assert len(items) == 3 and all(i.category == "pitch" for i in items) and len({i.key for i in items}) == 3


def test_recommendation_uses_waveform_not_majority():
    t = np.arange(300) / 100
    true = 262.0 * 2 ** (20 * np.sin(2 * np.pi * 0.7 * t) / 1200)
    y = _tone(true)
    wrong = true / 2  # 두 모델이 똑같이 한 옥타브 아래로 틀림
    curves = np.stack([true, wrong, wrong * 1.001]).astype(np.float32)
    ev = AD.evidence(y, curves, [(1.0, 1.6)])[0]
    rec = AD.recommend(ev, ["a", "b", "c"], ["pyin", "fcpe", "crepe_full"], ["pYIN", "FCPE", "CREPE"], ("octave",))
    assert rec is not None and rec["run_id"] == "a" and rec["experimental"] and rec["reasons"]
    quiet = y.copy()
    quiet[16000:25600] *= 0.03  # 둘레 노래보다 30dB 작음: 반주 잔여일 수 있어 추천하지 않는다
    ev = AD.evidence(quiet, curves, [(1.05, 1.55)])[0]
    assert AD.recommend(ev, ["a", "b", "c"], ["pyin", "fcpe", "crepe_full"], ["pYIN", "FCPE", "CREPE"], ("octave",)) is None
    assert "작아" in AD.no_recommendation_reason(ev)


def test_composite_keeps_originals_and_records_sources(project):
    adir, inp, snap, cache = project
    pyin, fcpe = fake_run(adir, inp, change=lambda f: f * np.float32(2 ** (30 / 1200)))
    files = {p: p.read_bytes() for p in (adir / PR.DIR_NAME).rglob("*") if p.is_file()}
    pol = PP.PitchPolicy().with_region(PP.RegionChoice(1.6, 2.2, "fcpe", fcpe.run_id)).with_region(PP.RegionChoice(4.0, 4.2, "crepe_full", "없는결과"))
    store = PR.PitchRunStore(adir)
    run = AD.composite_run(store, inp, pol, pyin.f0_hz)
    d = 1200 * np.log2(run.f0_hz / pyin.f0_hz)
    assert np.nanmedian(d[165:215]) == pytest.approx(30, abs=0.5) and np.nanmax(np.abs(d[230:])) < 1e-3
    assert np.array_equal(np.isfinite(run.f0_hz), np.isfinite(pyin.f0_hz))
    assert len(run.info["regions"]) == 1 and len(run.info["missing_regions"]) == 1 and run.info["experimental"]
    assert run.meta.dependencies["runs"] == [fcpe.run_id]
    assert all(p.read_bytes() == b for p, b in files.items())  # 원래 결과는 그대로
    assert AD.composite_run(store, inp, pol, pyin.f0_hz).run_id == run.run_id
    assert AD.composite_run(store, inp, PP.PitchPolicy(), pyin.f0_hz) is None
    assert run.run_id not in [r.run_id for r in K.usable_runs(store, inp)]  # 합성 곡선은 모델 비교에 넣지 않는다


def test_cross_check_run_saves_and_reuses_vibrato(project):
    adir, inp, snap, cache = project
    with pytest.raises(AnalysisError, match="하나뿐"):
        K.run(inp, adir, make_runner(), snap.notes, cache_root=cache)
    fake_run(adir, inp, change=lambda f: np.where(np.arange(len(f)) // 30 == 12, np.nan, f))
    calls = []
    res = K.run(inp, adir, make_runner(calls), snap.notes, cache_root=cache)
    assert [r.kinds[0] for r in res.regions] == ["only_one"] and res.regions[0].recommendation is not None
    assert set(res.vibrato) == set(res.run_ids) and all(res.vibrato.values())
    assert [k for _c, k in calls] == [["vibrato", "vibrato"], ["evidence"]]
    back = K.load(adir)
    assert back.regions[0].region_id == res.regions[0].region_id and back.meta.dependencies["pitch_runs"] == res.run_ids
    calls.clear()
    K.run(inp, adir, make_runner(calls), snap.notes, cache_root=cache)
    assert [k for _c, k in calls] == [["evidence"]]  # 잰 비브라토는 다시 재지 않는다


# --- 음절 시간 후보 -----------------------------------------------------------------------------

def _lyric_project(spans, notes, text="가 나", **edited):
    from dataclasses import replace

    from amp.core.model import Project, Score
    from amp.lyrics import linking, ops
    from amp.lyrics.model import LyricsState

    ns = [note(i, a, b, p) for i, a, b, p in notes]
    st = ops.apply_text(LyricsState(), text)
    ids = [s.id for s in st.text.syllables]
    st = ops.set_times(st, {ids[i]: sp for i, sp in enumerate(spans)}, source="model")
    st = linking.auto_link(st, ns)
    return replace(Project(score=Score(notes=ns)), lyrics=st), ids


def _bnd(nid, a, b, pitch, ao, vo, ve):
    from amp.engine.acoustics.onsets import NoteBoundary

    return NoteBoundary(nid, a, b, pitch, ao, vo, None, ve)


def test_syllable_candidates_respect_consonants_breaths_and_user_edits():
    from amp.lyrics import ops
    from amp.lyrics import timing_check as T

    p, ids = _lyric_project([(0.7, 1.9), (2.0, 3.0)], [("a", 1.0, 1.5, 60), ("b", 2.0, 3.0, 62)])
    bnd = [_bnd("a", 1.0, 1.5, 60, 0.93, 1.0, 1.5), _bnd("b", 2.0, 3.0, 62, 1.95, 2.05, 2.98)]
    vocal = [(1.0, 1.5), (2.05, 2.98)]
    breath = [B.Breath("b1", 1.55, 1.85, -40.0, 0.5, 0.5, 0.8)]
    sug, notices = T.find(p, bnd, vocal, breath)
    assert len(sug) == 1 and not notices  # '나'는 소리 시작~유성 시작 안이라 그대로
    s = sug[0]
    assert s.proposed_changes["syllable_id"] == ids[0]
    assert s.proposed_changes["start"] == pytest.approx(0.93) and s.proposed_changes["end"] == pytest.approx(1.5)  # 유성 시작이 아니라 소리 시작
    assert "ms" in s.evidence[0] and any("숨" in e for e in s.evidence)
    new = S.plan_lyrics(p, s)
    assert new.alignment.timing(ids[0]).start == pytest.approx(0.93) and new.alignment.timing(ids[0]).user_edited
    from dataclasses import replace

    with pytest.raises(EditError, match="직접 고친"):
        S.plan_lyrics(replace(p, lyrics=ops.set_times(p.lyrics, {ids[0]: (0.8, 1.9)})), s)
    assert S.is_outdated(s, replace(p, lyrics=new))
    assert T.find(replace(p, lyrics=ops.set_times(p.lyrics, {ids[0]: (0.7, 1.9)})), bnd, vocal, breath)[0] == []


def test_syllable_start_inside_continuous_singing_is_left_alone():
    from amp.lyrics import timing_check as T

    p, _ids = _lyric_project([(1.0, 2.0)], [("a", 1.4, 2.0, 60)], "가")
    bnd = [_bnd("a", 1.4, 2.0, 60, 1.35, 1.38, 2.0)]
    assert T.find(p, bnd, [(1.0, 2.0)], [])[0] == []  # 1.0초부터 노래가 이어짐
    sug, _ = T.find(p, bnd, [(1.38, 2.0)], [])
    assert len(sug) == 1 and sug[0].proposed_changes["start"] == pytest.approx(1.35)


def test_breath_inside_held_syllable_is_notice_only():
    from amp.lyrics import timing_check as T

    p, ids = _lyric_project([(1.0, 3.0)], [("a", 1.0, 3.0, 60)], "가")
    bnd = [_bnd("a", 1.0, 3.0, 60, 1.0, 1.0, 3.0)]
    sug, notices = T.find(p, bnd, [(1.0, 1.8), (2.2, 3.0)], [B.Breath("b1", 1.9, 2.1, -40.0, 0.5, 0.5, 0.8)])
    assert sug == [] and {n.kind for n in notices} == {"syl_breath_inside", "syl_repeat_mismatch"}  # 자르지 않는다
    assert all(i.syllable_ids == (ids[0],) for i in T.review_items(notices))


def test_note_redetect_keeps_syllable_candidates():
    s = S.make_syllable("s1", "가", type("T", (), {"start": 1.0, "end": 2.0, "user_edited": False})(), 0.9, 1.8, ["근거"], 0.5)
    st = S.merge_syllables(S.SuggestionState(), [s], "t")
    assert S.merge_detected(st, [], "t2").items == st.items
    from dataclasses import replace

    done = replace(st, items=(replace(s, status=S.REJECTED),))
    assert S.merge_syllables(done, [s], "t").items[0].status == S.REJECTED  # 무시한 후보는 다시 찾아도 무시
    assert S.from_dict(json.loads(json.dumps(S.to_dict(st)))).items == st.items


# --- 정답 고치기 -------------------------------------------------------------------------------

def test_truth_edit_and_span_scores(project):
    adir, _inp, _snap, _cache = project
    res = R.load(adir)
    from amp.core.model import PitchCurve

    curve = PitchCurve(0.0, 100.0, np.full(1000, 220.0), np.ones(1000))
    vs = V.snapshot(0.0, 10.0, "independent", ("pitch", "vibrato", "breaths"), pitch_curve=curve, acoustics=res)
    assert "정확도가 아닙니다" in V.compare(vs, pitch_curve=curve, acoustics=res)["note"]  # 고치지 않은 정답은 자기 채점
    ed = V.edit_rows(vs, "breaths", [{"start": "2.85", "end": "3.3"}, {"start": 6.0, "end": 6.3}])
    ed = V.edit_rows(ed, "vibrato", [{**ed.items["vibrato"][0], "extent_cents": ed.items["vibrato"][0]["extent_cents"] + 8}])
    ed = V.edit_pitch(ed, 1.0, 2.0, "up")
    out = V.compare(ed, pitch_curve=curve, acoustics=res)
    assert ed.edited == ["breaths", "pitch", "vibrato"] and vs.edited == [] and "note" not in out
    assert out["breaths"]["recall"] == 0.5 and out["breaths"]["precision"] == 1.0 and out["breaths"]["f1"] == pytest.approx(0.667, abs=0.01)
    assert out["breaths"]["overlap_median"] > 0.7 and out["breaths"]["false_per_min"] == 0
    assert out["vibrato"]["extent_error_cents"] == pytest.approx(8, abs=0.2)
    assert out["pitch"]["raw_pitch_accuracy_50c"] == pytest.approx(0.9, abs=0.01)
    for bad in ([{"start": 1.0, "end": 0.5}], [{"start": "가", "end": 2}]):
        with pytest.raises(V.ValidationError):
            V.edit_rows(vs, "breaths", bad)
    V.save(adir.parent, ed)
    assert V.load_all(adir.parent)[0].edited == ed.edited


def test_vibrato_over_two_voices_is_marked_uncertain_not_removed():
    """다중 보컬 결과가 있으면 두 목소리가 겹친 곳의 비브라토는 불확실로 표시한다. 값과 개수는 그대로."""
    from amp.engine.acoustics import run as AR
    from amp.engine.acoustics import vibrato as VB

    t = np.arange(600) / 100
    f0 = np.where((t < 2.5) | ((t > 3) & (t < 5.5)), 440 * 2 ** (0.45 * np.sin(2 * np.pi * 5.5 * t) / 12), np.nan)
    feat = {k: np.full(600, v) for k, v in (("rms_db", -20.0), ("flatness", 0.05), ("hf_ratio", 0.1), ("centroid_hz", 1500.0),
                                            ("hnr_db", 15.0), ("h1_h2_db", 3.0), ("tilt_db_oct", -9.0), ("periodicity", 0.9))}
    plain = AR.analyze(f0, dict(feat), AR.Snapshot())
    both = AR.analyze(f0, dict(feat), AR.Snapshot(voice_overlaps=[(3.2, 5.0), (0.0, 0.1)]))
    assert [s.status for s in plain.vibrato] == ["completed", "completed"]
    assert [s.status for s in both.vibrato] == ["completed", "uncertain"] and both.vibrato[1].reason == VB.OVERLAP_REASON
    assert [(s.start, s.end, s.extent_cents) for s in both.vibrato] == [(s.start, s.end, s.extent_cents) for s in plain.vibrato]
