"""분석 작업 프로세스와 분리 결과 관리 (요구 4·5·8 일부). 실제 프로세스를 띄운다."""

import json
import threading
import time

import numpy as np
import pytest
import soundfile as sf

from amp.core.errors import AnalysisCancelled
from amp.engine import stems as stem_store
from amp.engine.context import CancelToken
from amp.engine.worker_client import WorkerError, run_worker


@pytest.fixture
def stereo48k(tmp_path):
    d = tmp_path / "한글 경로 & 특수#문자"
    d.mkdir()
    sr = 48000
    t = np.arange(int(sr * 3)) / sr
    x = np.where(t > 1.0, 0.3 * np.sin(2 * np.pi * 330 * t), 0).astype(np.float32)
    path = d / "원본 노래.wav"
    sf.write(path, np.stack([x, -x], 1), sr)
    return str(path), x, sr


def test_separate_identity_keeps_length_and_alignment(stereo48k, tmp_path):
    path, x, sr = stereo48k
    out = tmp_path / "out"
    out.mkdir()
    events = []
    info = run_worker("separate", {"input": path, "out_dir": str(out), "model": "_identity"},
                      lambda f, m: events.append(f))
    assert info["frames"] == len(x) and info["sample_rate"] == sr and events
    v, vsr = sf.read(out / "vocals.wav", dtype="float32")
    inst, _ = sf.read(out / "instrumental.wav", dtype="float32")
    assert vsr == sr and v.shape == (len(x), 2) and inst.shape == v.shape
    seg = slice(int(1.5 * sr), int(1.5 * sr) + 4800)
    lags = [float(np.dot(v[seg.start + k:seg.stop + k, 0], x[seg])) for k in range(-50, 51)]
    assert int(np.argmax(lags)) - 50 == 0  # 원본과 시간 차 없음
    assert np.max(np.abs(v[:, 0] - x)) < 1e-3


def test_stems_commit_validate_and_detect_problems(stereo48k, tmp_path):
    path, x, sr = stereo48k
    tmp = tmp_path / "stems" / ".tmp-1"
    tmp.mkdir(parents=True)
    run_worker("separate", {"input": path, "out_dir": str(tmp), "model": "_identity"})
    stems_dir = tmp_path / "stems"
    m = stem_store.commit(tmp, stems_dir, "sha1", {"device": "cpu"})
    assert stem_store.validate(stems_dir, m, "sha1") == (True, "")
    assert m.offset_frames == 0 and m.frames == len(x) and m.sample_rate == sr
    assert stem_store.read_manifest(stems_dir) == m
    assert not stem_store.validate(stems_dir, m, "other-sha")[0]  # 원본이 바뀌면 무효
    with open(stems_dir / "vocals.wav", "ab") as f:
        f.write(b"\0" * 10)  # 손상(크기 변화)
    assert not stem_store.validate(stems_dir, stem_store.read_manifest(stems_dir), "sha1")[0]
    (stems_dir / "stems.json").write_text("{broken", encoding="utf-8")
    assert stem_store.read_manifest(stems_dir) is None


def test_worker_cancel_terminates_process(stereo48k, tmp_path):
    path, _, _ = stereo48k
    token = CancelToken()
    threading.Timer(1.5, token.cancel).start()
    t0 = time.monotonic()
    with pytest.raises(AnalysisCancelled):
        run_worker("separate", {"input": path, "out_dir": str(tmp_path), "model": "_sleep"}, token=token)
    assert time.monotonic() - t0 < 10


def test_worker_error_codes(tmp_path):
    with pytest.raises(WorkerError) as e:
        run_worker("pitch", {"input": str(tmp_path / "없는 파일.mp3"), "out_dir": str(tmp_path)})
    assert e.value.code == "decode"
    bad = tmp_path / "x.wav"
    sf.write(bad, np.zeros((4800, 1), np.float32), 48000)
    with pytest.raises(WorkerError) as e:
        run_worker("separate", {"input": str(bad), "out_dir": str(tmp_path), "model": "no-such-model"})
    assert e.value.code == "internal" and "알 수 없는 분리 모델" in str(e.value)


def test_silent_input_skips_separation(tmp_path):
    p = tmp_path / "silence.wav"
    sf.write(p, np.zeros((48000, 2), np.float32), 48000)
    info = run_worker("separate", {"input": str(p), "out_dir": str(tmp_path), "model": "_identity"})
    assert info.get("silent_input") is True
    assert json.loads((tmp_path / "info.json").read_text())["silent_input"] is True


# --- v0.7.4.1: 어긋난 numba 캐시 ----------------------------------------------------------------------

STUB = """#!/bin/sh
echo run >> "{log}"
if {when}; then kill -{sig} $$; fi
exec "{python}" "$@"
"""


@pytest.fixture
def crashing(tmp_path, monkeypatch):
    """조건이 맞으면 신호로 죽고, 아니면 진짜 작업 프로세스를 돌리는 가짜 파이썬."""
    import os
    import sys

    if os.name == "nt":
        pytest.skip("신호로 죽는 가짜 프로세스는 POSIX에서만 만든다")
    monkeypatch.delenv("NUMBA_CACHE_DIR", raising=False)
    cache = tmp_path / "numba 캐시"
    (cache / "util_x").mkdir(parents=True)
    index, code = cache / "util_x" / "guf-utils._localmin.nbi", cache / "util_x" / "guf-utils._localmin.1.nbc"
    index.write_bytes(b"broken")
    code.write_bytes(b"broken")
    logf = tmp_path / "log.txt"

    def make(when=None, sig="SEGV"):
        sh = tmp_path / "python.sh"
        sh.write_text(STUB.format(log=logf, when=when or f'[ -f "{index}" ]', sig=sig, python=sys.executable), encoding="utf-8")
        sh.chmod(0o755)
        return str(sh)

    return make, cache, index, code, lambda: len(logf.read_text().splitlines())


def test_broken_jit_cache_is_rebuilt_once(stereo48k, tmp_path, crashing):
    make, cache, index, code, runs = crashing
    out = tmp_path / "out"
    out.mkdir()
    r = run_worker("tempo", {"input": stereo48k[0], "out_dir": str(out)}, numba_cache_dir=str(cache), python=make())
    assert runs() == 2 and "bpm" in json.dumps(r) and (out / "tempo.json").is_file()
    assert not index.exists() and code.exists()  # 색인만 지운다. 코드 파일은 numba가 다시 쓴다


def test_other_crashes_are_not_retried(stereo48k, tmp_path, crashing, monkeypatch):
    make, cache, index, _code, runs = crashing
    out = tmp_path / "out"
    out.mkdir()
    args = {"input": stereo48k[0], "out_dir": str(out)}

    def crash(command, python, n):
        with pytest.raises(WorkerError) as e:
            run_worker(command, args, numba_cache_dir=str(cache), python=python)
        assert e.value.code == "killed" and runs() == n

    crash("tempo", make("true", "KILL"), 1)  # 메모리 부족으로 강제 종료
    crash("harmony_region", make("true"), 2)  # numba를 쓰지 않는 명령
    assert index.exists()
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(cache))
    crash("tempo", make("true"), 3)  # 사용자가 정한 캐시 폴더는 건드리지 않는다
    assert index.exists()
    monkeypatch.delenv("NUMBA_CACHE_DIR")
    crash("tempo", make("true"), 5)  # 다시 해도 죽으면 거기서 멈추고 알린다
    crash("tempo", make("true"), 6)  # 지울 색인이 없으면 한 번만
