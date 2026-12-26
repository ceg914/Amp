"""T55: 경계 클릭 보정본의 보관·읽기·취소·내보내기·다시 채보 (v0.7.5.2). 모델은 돌리지 않는다. 실제 가중치로 도는 시험은 test_separation_fix_real.py에 있다."""

import json
from types import SimpleNamespace as NS

import numpy as np
import pytest
import soundfile as sf

from amp.core.errors import AnalysisCancelled, EditError, ProjectFormatError
from amp.engine.harmony import joins as J
from amp.engine.harmony import patches as P
from amp.engine.harmony import repair as RP
from amp.engine.harmony import revoice as RV
from amp.export import separated_export as X
from amp.project import separation_fix as SF
from amp.project import separation_store as SS
from tests import separation_fixture as FX
from tests.test_patches import scene

CTX = 300  # 고른 구간 앞에 더 읽은 표본


def rewrite(s, **meta):
    p = s.folder / SS.META
    p.write_text(json.dumps({**json.loads(p.read_text(encoding="utf-8")), **meta}, ensure_ascii=False), encoding="utf-8")
    return SS.load(s.folder)


def make(root, sr=44100, waves=None, at=None, offset=1000, **meta):
    if waves is None:
        waves, _mix, at = scene(sr)
    s = FX.make(root, waves, sr, offset, sounding=(0, 1), doubts=[{"kind": "join", "start": (offset + at) / sr - 0.05, "end": (offset + at) / sr + 0.05, "slots": [], "text": "30초마다 나눈 자리"}])
    w = {"selection": [offset, offset + waves.shape[1]], "read": [offset - CTX, offset + waves.shape[1] + 50]}
    return rewrite(s, window=w, joins=[{"sample": at + CTX, "perm": [0, 1, 2, 3, 4], "short": False}], **meta), at


def files(folder):
    return {f.name: f.read_bytes() for f in sorted(folder.iterdir())}


@pytest.mark.parametrize("sr", [44100, 48000])
def test_the_original_is_untouched_and_the_fixed_one_differs_only_near_the_click(tmp_path, sr):
    s, at = make(tmp_path, sr)
    was, s0 = files(s.folder), [s.read(i) for i in range(5)]
    assert RP.bounds_of(s) == [at] and P.click(s0[0], at, sr) >= 3
    got = RP.run(s)
    now = files(s.folder)
    assert {n: now[n] for n in was} == was and set(now) - set(was) == {SF.JSON, SF.NPZ} and len(now[SF.NPZ]) < 60_000
    f = SF.load(SS.load(s.folder))
    assert f.sid != s.sid and [x.sid for x in SS.listing(tmp_path)] == [s.sid] and SS.find(tmp_path, s.meta["key"]).sid == s.sid
    ys = [f.read(i) for i in range(5)]
    out = np.ones((5, s.frames), bool)
    for p in f.patches:
        assert at - 0.1 * sr <= p["from"] < at < p["to"] <= at + 0.1 * sr
        out[p["slot"], p["from"]:p["to"]] = False
    assert all(np.array_equal(a[o], b[o]) for a, b, o in zip(ys, s0, out)) and P.click(ys[0], at, sr) < 3
    assert (f.start, f.end, f.frames, f.offset) == (s.start, s.end, s.frames, s.offset) and np.array_equal(f.result().voices[0].f0_hz, s.result().voices[0].f0_hz, equal_nan=True)
    d = f.fix
    assert d["source"]["separation"] == s.sid and d["source"]["input"] == "h" * 64 and d["source"]["model"] == s.meta["model"] and d["setting"] == P.Setting().record() and d["experimental"]
    assert got.count(P.APPLIED) == len(f.patches) and abs(got.log[0]["t"] - (1000 + at) / sr) < 1e-3 and "고쳤습니다" in got.text() and "슬롯 1" in f.meta["doubts"][0]["text"]
    assert RP.run(s).reused and files(s.folder) == now and "파일" not in RP.can(s) and "이미" in RP.can(f)


def test_a_broken_or_foreign_fix_is_an_error_and_never_the_original(tmp_path):
    s, _at = make(tmp_path)
    assert not SF.exists(s)
    with pytest.raises(ProjectFormatError, match="원본 분리 결과는 그대로"):
        SF.load(s)
    RP.run(s)
    good = files(s.folder)
    f = SF.load(s)
    npz = s.folder / SF.NPZ
    npz.write_bytes(good[SF.NPZ][:-9])
    for slot in (0, 4):  # 고치지 않은 슬롯도 보정본으로 고른 것이면 멈춘다
        with pytest.raises(ProjectFormatError, match="다시 만들"):
            f.read(slot)
    npz.unlink()
    assert f.file_state(0) == SS.GONE
    with pytest.raises(ProjectFormatError):
        f.read(0)
    assert np.array_equal(s.read(0), SS.load(s.folder).read(0))
    assert not RP.run(s).reused and files(s.folder)[SF.NPZ] and np.array_equal(SF.load(s).read(0), RP.run(s).fixed.read(0))  # 다시 만들 수 있다
    d = json.loads((s.folder / SF.JSON).read_text(encoding="utf-8"))
    for bad in ({**d, "source": {**d["source"], "separation": "sep_x"}}, {**d, "source": {**d["source"], "slots": ["0"] * 5}}, {**d, "patches": []}, {**d, "patches": [{"slot": 9, "from": 0, "to": 1}]}, {"schema": 1}, [], {**d, "schema": 2}):
        (s.folder / SF.JSON).write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(ProjectFormatError):
            SF.load(s)
    (s.folder / SF.JSON).write_text(json.dumps({**d, "patches": [{**d["patches"][0], "from": d["patches"][0]["from"] + 5, "to": d["patches"][0]["to"] + 5}, *d["patches"][1:]]}), encoding="utf-8")
    with pytest.raises(ProjectFormatError):  # 자리만 밀려도 파형의 해시가 다르다
        SF.load(s).read(0)
    with pytest.raises(ProjectFormatError):
        f.path(0)


def test_a_changed_original_stops_both(tmp_path):
    s, _at = make(tmp_path)
    f = RP.run(s).fixed
    p = s.path(0)
    b = bytearray(p.read_bytes())
    b[5000] ^= 1
    p.write_bytes(bytes(b))
    for x in (s, f):
        with pytest.raises(ProjectFormatError):
            x.read(0)
    with pytest.raises(ProjectFormatError, match="슬롯 1"):
        RP.run(s)


def test_nothing_is_registered_when_nothing_was_fixed(tmp_path, monkeypatch):
    s, at = make(tmp_path / "a", at=30_000, waves=(np.sin(np.arange(60_000) / 40)[None] * np.array([[0.1], [0.05], [0], [0], [0]])).astype(np.float32))
    was = files(s.folder)
    got = RP.run(s)
    assert got.fixed is None and not got.log and "찾지 못했습니다" in got.text() and files(s.folder) == was
    s, at = make(tmp_path / "b")
    was = files(s.folder)
    monkeypatch.setattr(P, "judge", lambda *a: P.W_HOLE)  # 고쳐 보니 모두 상쇄가 생긴다
    got = RP.run(s)
    assert got.fixed is None and got.count(P.FAILED) == len(got.log) > 0 and "만들지 않았습니다" in got.text() and files(s.folder) == was
    s = rewrite(s, joins=[])
    assert "경계가 없어" in RP.run(s).text() and RP.can(s)
    s = rewrite(s, joins=[{"sample": at + CTX, "perm": [0] * 5, "short": False}], key={**s.meta["key"], "join": J.Setting().record()})
    with pytest.raises(EditError, match="겹쳐"):
        RP.run(s)


def test_cancel_and_write_failure_leave_what_was_there(tmp_path, monkeypatch):
    s, _at = make(tmp_path)
    was = files(s.folder)
    total = 0
    for k in range(20):
        left = [k]

        def stop(left=left):
            left[0] -= 1
            if left[0] < 0:
                raise AnalysisCancelled("취소")
        try:
            RP.run(s, token=NS(raise_if_cancelled=stop))
            break
        except AnalysisCancelled:
            total += 1
            assert files(s.folder) == was
    assert total >= 6 and SF.exists(s)
    SF.remove(s)
    assert files(s.folder) == was
    real = SF.atomic_write_bytes

    def full(p, data, **k):
        if p.name == SF.JSON and data != old.get(SF.JSON):
            raise OSError(28, "디스크가 가득 찼습니다")
        real(p, data, **k)
    old = was
    monkeypatch.setattr(SF, "atomic_write_bytes", full)
    with pytest.raises(OSError):
        RP.run(s)
    assert files(s.folder) == was  # 처음 만들다 막히면 아무것도 없다
    monkeypatch.setattr(SF, "atomic_write_bytes", real)
    RP.run(s)
    old = files(s.folder)
    monkeypatch.setattr(SF, "atomic_write_bytes", full)
    monkeypatch.setattr(RP, "SETTING", P.Setting(widths=(110,)))
    with pytest.raises(OSError):
        RP.run(s)
    assert files(s.folder) == old  # 다시 만들다 막히면 전의 보정본이 남는다


def test_removing(tmp_path):
    s, _at = make(tmp_path)
    was = files(s.folder)
    f = RP.run(s).fixed
    (s.folder / "fixed_pitch_1.json").write_text("{}")
    SF.remove(s)
    assert files(s.folder) == was and not SF.exists(s)
    RP.run(s)
    SS.remove(s)
    assert not s.folder.exists() and f.file_state(0) == SS.GONE


def test_export_writes_the_chosen_waveform_and_says_which(tmp_path):
    s, at = make(tmp_path / "h")
    f = RP.run(s).fixed
    out = tmp_path / "out"
    a, b = X.items(s.slots, [], {}), X.items(f.slots, [], {}, True)
    da, db = X.export(s, a[:2], out), X.export(f, b[:2], out)
    assert {p.name for p in out.iterdir()} == {"Voice_01_separated.wav", "Voice_02_separated.wav", X.MANIFEST, "Voice_01_separated_fixed.wav", "Voice_02_separated_fixed.wav", X.FIXED_MANIFEST}
    assert np.array_equal(sf.read(out / "Voice_01_separated_fixed.wav", dtype="float32")[0], f.read(0)) and np.array_equal(sf.read(out / "Voice_01_separated.wav", dtype="float32")[0], s.read(0))
    assert "보정본" in db["waveform"] and "원본" in da["waveform"] and "boundary_fix" not in da
    assert db["boundary_fix"]["source"] == s.sid and db["boundary_fix"]["patches"][0]["from"] < at < db["boundary_fix"]["patches"][0]["to"] and str(tmp_path) not in json.dumps(db)
    with pytest.raises(EditError, match="다릅니다"):
        X.export(s, b[:1], tmp_path / "x")
    (s.folder / SF.NPZ).unlink()
    with pytest.raises(ProjectFormatError):
        X.export(f, b[:1], tmp_path / "y")
    assert not (tmp_path / "x").exists() and not (tmp_path / "y").exists()


def test_retranscription_reads_the_fixed_wave_and_is_kept_apart(tmp_path):
    from amp.engine.settings import AnalysisSettings

    params = AnalysisSettings().note_params()

    s, _at = make(tmp_path, offset=0)
    s = rewrite(s, window={"selection": [0, s.frames], "read": [0, s.frames]}, joins=[{"sample": _at, "perm": [0] * 5, "short": False}])
    f, seen = RP.run(s).fixed, []

    def runner(command, args, progress=None, token=None, numba=None):
        from pathlib import Path

        from amp.engine.dsp.pitch import track_pitch

        y, sr = sf.read(args["input"], dtype="float32")
        seen.append(y)
        track_pitch(y[args["skip"]:], sr).save(Path(args["out_dir"]) / "pitch.npz")
        (Path(args["out_dir"]) / "meta.json").write_text("{}", encoding="utf-8")
    a, b = RV.run(s, 0, params, runner), RV.run(f, 0, params, runner)
    assert np.array_equal(seen[0], s.read(0)) and np.array_equal(seen[1], f.read(0)) and not np.array_equal(*seen)
    assert {p.name for p in s.folder.glob("*pitch*")} == {"pitch_1.npz", "pitch_1.json", "fixed_pitch_1.npz", "fixed_pitch_1.json"}
    assert a.meta["input"]["label"].startswith("분리 파형 슬롯 1") and b.meta["input"]["label"].startswith("경계 보정본 슬롯 1")
    assert a.meta["separation"]["id"] == s.sid and b.meta["separation"]["id"] == f.sid and a.result_id != b.result_id
    assert SS.load_take(s, 0).result_id == a.result_id and SS.load_take(f, 0).result_id == b.result_id
    RV.run(f, 0, params, runner)
    assert len(seen) == 2  # 같은 파형·설정이면 다시 채보하지 않는다


def test_resampling_spreads_the_change_only_by_the_filter(tmp_path):
    """듣는 장치나 파일의 샘플레이트로 바꾸면 고친 구간의 끝이 필터만큼 번진다. 그 밖은 비트까지 같다."""
    from math import gcd

    from scipy.signal import resample_poly

    s, _at = make(tmp_path)
    f = RP.run(s).fixed
    p = next(p for p in f.patches if p["slot"] == 0)
    for sr, out in ((44100, 48000), (48000, 44100)):
        g = gcd(sr, out)
        a, b = (resample_poly(x.read(0), out // g, sr // g) for x in (s, f))
        k = np.flatnonzero(a != b)
        moved = np.flatnonzero(s.read(0) != f.read(0))
        assert p["from"] <= moved[0] and moved[-1] < p["to"] and len(a) == len(b)
        reach = max(moved[0] * out / sr - k[0], k[-1] - moved[-1] * out / sr)
        assert 0 < reach <= 11 * max(1.0, out / sr) + 1  # 필터의 절반 길이: 느린 쪽 표본으로 10개
