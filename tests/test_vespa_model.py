"""실제 가중치로 도는 성부 분리 시험 (v0.7.5: T26, T27, T28). 받아 둔 폴더를 환경 변수로 알려 줄 때만 돈다.

    SONATLAS_VESPA_TRANSCRIBER_DIR=<solbon1212/m0tet 맨 위> SONATLAS_VESPA_HEAD_DIR=<solbon1212/vespa의 head>
공식 코드와의 비교는 devtools.vespa_parity로 따로 하고 값은 docs/eval_v075/parity.json에 있다. 앞의 두 시험은 가중치 없이 돈다."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

torch = pytest.importorskip("torch")

from amp.engine.harmony import m0tet as M  # noqa: E402
from amp.engine.harmony import separate as SP  # noqa: E402
from amp.engine.harmony import vespa as V  # noqa: E402
from amp.engine.harmony import vespa_model as VM  # noqa: E402

T, H = (os.environ.get(f"SONATLAS_VESPA_{k}_DIR", "") for k in ("TRANSCRIBER", "HEAD"))
real = pytest.mark.skipif(not (T and H), reason="SONATLAS_VESPA_TRANSCRIBER_DIR와 SONATLAS_VESPA_HEAD_DIR에 폴더를 지정하면 실제 가중치로 돌린다")
SR = 44100


def test_network_shape_matches_the_published_files():
    """텐서와 값의 수가 공개 파일과 같다. 가중치 파일의 텐서 471개(채보기)와 23개(헤드)."""
    net = VM.Separator()
    t = {k: v for k, v in net.state_dict().items() if k.startswith("transcriber.")}
    h = {k: v for k, v in net.state_dict().items() if k.startswith("head.")}
    assert (len(t), len(h)) == (471, 23)
    assert sum(x.numel() for x in t.values()) == 19_532_065  # 공개된 수는 버퍼까지 센 값이다


def test_parity_record_stays_within_the_tolerance():
    """저장해 둔 비교 결과가 먼저 정한 허용 오차 안이다. 이 시험이 공식 코드를 다시 돌리지는 않는다."""
    d = json.loads((Path(__file__).parents[1] / "docs/eval_v075/parity.json").read_text(encoding="utf-8"))
    assert {k.split("+")[0] for k in d} == {"2.11.0", "2.16.0"}
    for rows in d.values():
        done = [r for r in rows if "ok" in r]
        assert len(done) == 11 and all(r["ok"] and r["f0_bins"] == 0 and (r["error_db"] is None or r["error_db"] <= -80) for r in done)
        assert any(p != [0, 1, 2, 3, 4] for r in done for p in r["perms"])


@pytest.fixture(scope="module")
def net():
    return VM.load(T, H)


def chord(dur, sr=SR, hz=(220.0, 329.6)):
    t = np.arange(int(round(dur * sr))) / sr
    y = sum(sum(np.sin(2 * np.pi * f * k * t + k) / k for k in range(1, 9)) for f in hz)
    return (0.1 * y).astype(np.float32)


@real
def test_hash_is_checked_before_loading(tmp_path):
    import shutil

    d = tmp_path / "head"
    shutil.copytree(V.inspect_head(H).path, d)
    p = d / "model.safetensors"
    data = bytearray(p.read_bytes())
    data[-1] ^= 1
    p.write_bytes(bytes(data))
    assert V.inspect_head(d).state == M.FILES_OK  # 크기와 설정은 그대로다
    with pytest.raises(M.ModelError) as e:
        VM.load(T, d)
    assert e.value.code == "vespa_broken"


@real
@pytest.mark.parametrize("n", [VM.SPAN + 1, VM.SPAN + 512, VM.SPAN + 1024, 4000])
def test_short_tails_run_and_keep_length(net, n):
    y = np.resize(chord(8.0), n)
    o = VM.separate(net, y, SR)
    assert o["sources"].shape == (5, n) and np.isfinite(o["sources"]).all() and len(o["times"]) == 1 + n // V.HOP


@real
@pytest.mark.parametrize("sr", [44100, 48000])
def test_output_lines_up_with_the_input(net, sr):
    """슬롯을 모두 더한 소리가 입력과 가장 비슷한 어긋남이 0샘플이다."""
    y = chord(6.0, sr)
    x = VM.separate(net, y, sr)["sources"].sum(0)
    c = [float(np.dot(np.roll(x, k)[2000:-2000], y[2000:-2000])) for k in range(-3, 4)]
    assert int(np.argmax(c)) - 3 == 0


@real
def test_silence_makes_no_voice(net):
    y = np.zeros(4 * SR, np.float32)
    o = VM.separate(net, y, SR)
    assert not o["active"].any() and np.abs(o["sources"]).max() < 1e-6


@real
def test_worker_process_end_to_end(tmp_path):
    from amp.engine.pitch_runs import PitchInput
    from amp.engine.worker_client import run_worker
    from amp.project import separation_store as ST

    y = np.stack([chord(6.0), 0.5 * chord(6.0)], 1)
    sf.write(tmp_path / "v.wav", y, SR, subtype="FLOAT")
    inp = PitchInput(str(tmp_path / "v.wav"), "vocals", "stems:x", "1" * 64, "2" * 64, 6.0, "보컬")
    s = SP.run_separation(inp, 1.0, 4.5, tmp_path / "harmony", run_worker, T, H, "cpu")
    assert (s.offset, s.frames, s.meta["device"], s.meta["window"]["channels"]) == (SR, int(3.5 * SR), "cpu", 2)
    assert sum(x["sounding"] for x in s.slots) >= 1 and all(s.read(i).shape == (s.frames,) for i in range(5))
    assert [p.name for p in ST.root_of(tmp_path / "harmony").iterdir()] == [s.sid]
    assert s.result().meta["model"]["id"] == "vespa_f0"
    assert np.allclose(s.read_mix(), y.mean(1)[s.offset: s.offset + s.frames], atol=1e-7)


@real
def test_worker_process_blends_the_thirty_second_boundary(tmp_path):
    """v0.7.5.1: 같은 입력을 두 방식으로 분리한다. 이은 자리 앞은 같고, 섞기 전 조각·근거·검토 위치가 남고, 따로 보관된다. 30초 이하는 방식을 골라도 같은 요청이다."""
    from amp.devtools import voice_sep_score as SC
    from amp.engine.harmony import joins as J
    from amp.engine.pitch_runs import PitchInput
    from amp.engine.worker_client import run_worker
    from amp.project import separation_store as ST

    y = np.concatenate([chord(8.0)] * 5)[: int(34.5 * SR)]
    sf.write(tmp_path / "v.wav", y, SR, subtype="FLOAT")
    inp, h = PitchInput(str(tmp_path / "v.wav"), "vocals", "stems:x", "1" * 64, "2" * 64, 34.5, "보컬"), tmp_path / "harmony"
    a, b = (SP.run_separation(inp, 0.25, 34.25, h, run_worker, T, H, "cpu", method=m) for m in (J.OFFICIAL, J.OVERLAP))
    assert a.sid != b.sid and "join" not in a.meta["key"] and SP.method_of(b) == J.OVERLAP and {x.sid for x in ST.listing(h)} == {a.sid, b.sid}
    (ja,), (jb,) = a.meta["joins"], b.meta["joins"]
    assert ja["sample"] == VM.SPAN and jb["sample"] < VM.SPAN and a.frames == b.frames == 34 * SR
    d = {x.sid: x.offset - x.meta["window"]["read"][0] for x in (a, b)}  # 이은 자리는 읽은 소리의 처음부터 센다
    assert d[a.sid] == d[b.sid] == SR // 4
    at = jb["sample"] - d[b.sid]
    cut = at - J.Setting().mix
    assert all(np.allclose(a.read(i)[:cut], b.read(i)[:cut], atol=1e-5) for i in range(5))
    assert max(SC.click(b.read(i), at + k, SR) for i in range(5) for k in (-512, 0, 512)) < SC.CLICK_RATIO
    with np.load(b.folder / SP.JOIN_FILE) as z:
        (s0, s1), q = z["at"][0], z["before_0"]
        k = s0 - d[b.sid]
        assert s0 < jb["sample"] < s1 and q.shape == z["after_0"].shape == (5, s1 - s0) and np.allclose(q[:, : cut - k], [b.read(i)[k:cut] for i in range(5)], atol=1e-5)
    assert (b.folder / SP.JOIN_FILE).stat().st_size < SP.size_bytes(34.0, SR, J.OVERLAP) - SP.size_bytes(34.0, SR) + (1 << 20) and not (a.folder / SP.JOIN_FILE).exists()
    assert any("겹쳐 이은" in d["text"] for d in b.meta["doubts"]) and any("딱 소리" in d["text"] for d in a.meta["doubts"])
    n = []
    assert SP.run_separation(inp, 0.25, 34.25, h, lambda *_a: n.append(1), "", "", method=J.OVERLAP).sid == b.sid and not n  # 모델 없이 다시 쓴다
    c = SP.run_separation(inp, 0.0, 2.0, h, run_worker, T, H, "cpu", method=J.OVERLAP)
    assert SP.run_separation(inp, 0.0, 2.0, h, lambda *_a: n.append(1), "", "").sid == c.sid and not n


@real
def test_cancel_stops_the_worker_and_leaves_nothing(tmp_path):
    import time

    from amp.engine.context import CancelToken
    from amp.core.errors import AnalysisCancelled
    from amp.engine.pitch_runs import PitchInput
    from amp.engine.worker_client import run_worker
    from amp.project import separation_store as ST

    sf.write(tmp_path / "v.wav", np.resize(chord(8.0), 60 * SR), SR, subtype="FLOAT")
    inp = PitchInput(str(tmp_path / "v.wav"), "vocals", "stems:x", "1" * 64, "2" * 64, 60.0, "보컬")
    token, seen = CancelToken(), []

    def progress(f, m):
        seen.append(m)
        if "1/2" in m or "2/2" in m:
            token.cancel()

    t = time.monotonic()
    with pytest.raises(AnalysisCancelled):
        SP.run_separation(inp, 0.0, 60.0, tmp_path / "harmony", run_worker, T, H, "cpu", progress=progress, token=token)
    assert time.monotonic() - t < 30 and list(ST.root_of(tmp_path / "harmony").iterdir()) == []
    s = SP.run_separation(inp, 0.0, 2.0, tmp_path / "harmony", run_worker, T, H, "cpu")  # 취소한 뒤 바로 다시 실행
    assert s.frames == 2 * SR
