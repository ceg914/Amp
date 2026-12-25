"""M0TET 실행부 (v0.7.4.4). 앞쪽은 가중치 없이 도는 시험이고, 'real'이 붙은 시험은 환경 변수 SONATLAS_M0TET_DIR에 받아 둔 폴더를 적었을 때만 돈다.
가중치가 없으면 real 시험은 건너뛴 것으로 남는다. 통과로 치지 않는다."""

import json
import os
from types import SimpleNamespace as NS

import numpy as np
import pytest
import soundfile as sf

from amp.devtools.synth import SR, sung
from amp.engine import model_registry as R
from amp.engine.harmony import analysis as HA
from amp.engine.harmony import backends as BK
from amp.engine.harmony import cautions as CA
from amp.engine.harmony import m0tet as M
from amp.engine.harmony import run as HR
from amp.engine.worker_client import WorkerError, run_worker
from tests.test_harmony_m0tet import fake_folder, output, settings

torch = pytest.importorskip("torch")
from amp.engine.harmony import m0tet_model as MM  # noqa: E402

REAL = os.environ.get("SONATLAS_M0TET_DIR", "")
real = pytest.mark.skipif(not REAL, reason="SONATLAS_M0TET_DIR에 M0TET 폴더를 지정하면 실제 가중치로 돌린다")


def region_input(tmp_path, y, sr=SR, name="소리"):
    p = tmp_path / f"{name}.wav"
    sf.write(p, y, sr)
    return NS(path=str(p), duration=len(y) / sr, input_hash=name, kind="vocals", input_id="v", label="시험", source_sha256="0" * 64)


# --- 계산 (가중치 없음) -------------------------------------------------------------------------


def test_network_has_the_names_and_sizes_of_the_official_file():
    s = MM.Network().state_dict()
    assert len(s) == 471 and sum(v.numel() * v.element_size() for v in s.values()) == M.WEIGHTS_SIZE - 48_096  # 가중치 파일에서 머리말을 뺀 크기
    assert s["input_proj.conv.0.weight"].shape == (32, 2, 3, 3) and s["conformer.layers.11.conv.2.weight"].shape == (256, 1, 31)
    assert s["conformer.rope.cos_cached"].shape == (8192, 32) and s["head.proj.3.weight"].shape == (2130, 256)


def test_no_download_and_no_extra_packages():
    import subprocess
    import sys

    code = "import sys, amp.engine.harmony.m0tet_model; print(sorted({'torchaudio', 'huggingface_hub', 'm0tet', 'safetensors'} & set(sys.modules)))"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120).stdout.strip() == "[]"
    text = open(MM.__file__, encoding="utf-8").read()
    assert "import torchaudio" not in text and "hf_hub" not in text and "urllib" not in text


@pytest.mark.parametrize("sr", [22050, 48000, 96000])
def test_resample_keeps_pitch_level_and_length(sr):
    t = np.arange(sr) / sr
    y = MM.resample(torch.from_numpy(np.sin(2 * np.pi * 1000 * t).astype(np.float32)), sr, 44100).numpy()
    want = np.sin(2 * np.pi * 1000 * np.arange(44100) / 44100)
    assert len(y) == 44100 and np.abs(y - want)[500:-500].max() < 2e-3
    x = torch.zeros(10)
    assert MM.resample(x, 44100, 44100) is x


def test_viterbi_ignores_a_short_jump_and_follows_a_real_leap():
    p = torch.full((1, 200, 361), -8.0)
    p[0, :100, 100] = 0.0
    p[0, 100:, 180] = 0.0
    p[0, 50:52, 100], p[0, 50:52, 220] = -8.0, -6.5  # 두 프레임만 다른 높이가 조금 세다
    path = MM.viterbi(p, torch.ones(1, 200, dtype=torch.bool))[0]
    assert (path[:100] == 100).all() and (path[100:] == 180).all()


class Stub(torch.nn.Module):
    """두 슬롯이 정해진 높이를 내는 가짜 신경망. 둘째 조각부터 슬롯 순서를 바꿔 낸다."""

    def __init__(self):
        super().__init__()
        self.register_buffer("window", torch.zeros(1))
        self.calls = []

    def forward(self, x):
        assert len(x) > 1024  # torch.stft가 받아들이는 최소 길이
        T, swap = 1 + len(x) // MM.HOP, bool(self.calls)
        self.calls.append(len(x))
        p, v, z = torch.full((T, 5, 361), -20.0), torch.full((T, 5), -9.0), torch.zeros(T, 5, 64)
        for k, (b, slot) in enumerate(zip((120, 200), (1, 0) if swap else (0, 1))):
            p[:, slot, b], v[:, slot], z[:, slot, k] = 20.0, 9.0, 1.0
        return p, v, z


@pytest.mark.parametrize("extra", [0, 1, 500, 1024, 1025, 40_000])
def test_segments_are_joined_by_timbre_and_short_tails_do_not_fail(extra):
    """마지막 조각이 1024샘플 이하면 공식 코드는 오류로 끝난다 (직접 재현함). 프레임 수는 공식 코드의 규칙과 같게 남긴다."""
    n = MM.SEGMENT_HOPS * MM.HOP + extra
    net = Stub()
    out = MM.transcribe(net, np.zeros(n, np.float32), MM.RATE)
    assert len(out["times"]) == 1 + n // MM.HOP == out["f0"].shape[1] and out["voicing"].shape == out["f0"].shape
    assert out["slot_perms"].tolist() == [[0, 1, 2, 3, 4]] + ([[1, 0, 2, 3, 4]] if extra else [])
    hz = 32.70 * 2 ** (np.array([120, 200]) * 20 / 1200)
    assert np.allclose(out["f0"][:2], hz[:, None], rtol=1e-5) and not out["f0"][2:].any()  # 순서를 되돌려 같은 성부로 잇는다
    M.read_output(out)


def test_very_short_sound_still_gives_one_frame_grid():
    out = MM.transcribe(Stub(), np.zeros(300, np.float32), MM.RATE)
    assert out["f0"].shape == (5, 2)


# --- 읽을 범위 --------------------------------------------------------------------------------


@pytest.mark.parametrize("sr", [44100, 48000])
@pytest.mark.parametrize("start,sel,segments", [(10.0, 5.0, 1), (10.0, 29.0, 1), (10.0, 29.9, 1), (10.0, 30.0, 1), (0.0, 30.0, 1), (10.0, 30.1, 2), (10.0, 60.0, 2), (5.0, 61.0, 3)])
def test_context_does_not_add_a_segment(sr, start, sel, segments):
    w = M.model_window(120 * sr, sr, start, start + sel)
    n = -(-(w.read_end - w.read_start) * 44100 // sr)
    assert -(-n // (M.SEGMENT_HOPS * M.HOP)) == segments
    assert w.read_start <= w.start and w.end <= w.read_end and w.start == round(start * sr) and w.end == round((start + sel) * sr)
    if sel <= 28.0:
        assert w.start - w.read_start == sr and w.read_end - w.end == sr  # 여유가 있으면 1초 문맥을 그대로 읽는다


# --- 실패를 나눠 알린다 ---------------------------------------------------------------------------


def test_torch_versions():
    assert M.torch_issue("2.1.0") == "" == M.torch_issue("2.16.0+cu126") and "설치되지" in M.torch_issue("") and "낮은" in M.torch_issue("2.0.1+cpu")


def config_text(**change):
    c = {k: dict(v) for k, v in M.CONFIG.items()}
    for k, v in change.items():
        a, b = k.split("__")
        c[a][b] = v
    return json.dumps(c)  # JSON은 YAML로도 읽힌다


def test_config_of_another_family_is_refused():
    M.check_config(config_text())
    for change in ({"features__linear_bins": False}, {"model__pe_type": "sinusoidal"}, {"features__compression": "pcen"}, {"data__sample_rate": 16000}):
        with pytest.raises(M.ModelError) as e:
            M.check_config(config_text(**change))
        assert e.value.code == "m0tet_broken" and next(iter(change)).replace("__", ".") in str(e.value)
    with pytest.raises(M.ModelError):
        M.check_config("- 목록\n- 뿐")


def test_changed_weights_are_not_loaded(tmp_path, monkeypatch):
    d = fake_folder(tmp_path / "m")
    (d / "train_config.yaml").write_text(config_text(), encoding="utf-8")
    with pytest.raises(M.ModelError) as e:
        M.require(d)  # 크기부터 다르다
    assert e.value.code == "m0tet_broken" and "크기" in str(e.value)
    with pytest.raises(M.ModelError) as e:
        MM.load(d)
    assert e.value.code == "m0tet_broken" and "깨졌거나 다른 버전" in str(e.value)


def test_devices_are_never_switched_silently(monkeypatch):
    if not torch.cuda.is_available():
        assert MM.pick_device("auto") == "cpu"
        with pytest.raises(M.ModelError) as e:
            MM.pick_device("cuda")
        assert e.value.code == "no_cuda"
    with pytest.raises(ValueError):
        MM.pick_device("tpu")

    def fail(error):
        def load(*_a):
            raise error
        monkeypatch.setattr(MM, "load", load)

    y = np.zeros(4410, np.float32)
    for dev, error, code in (("cuda", torch.cuda.OutOfMemoryError("CUDA out of memory"), "oom_gpu"), ("cuda", RuntimeError("no kernel image is available"), "device_unsupported"),
                             ("cpu", RuntimeError("[enforce fail at alloc_cpu.cpp] DefaultCPUAllocator: not enough memory"), "oom_model"), ("cpu", MemoryError(), "oom_model"),
                             ("cpu", M.ModelError("m0tet_broken", "깨짐"), "m0tet_broken")):
        monkeypatch.setattr(MM, "pick_device", lambda _d, dev=dev: dev)
        fail(error)
        with pytest.raises(M.ModelError) as e:
            MM.run("x", y, 44100)
        assert e.value.code == code, (dev, error)
    fail(RuntimeError("다른 오류"))
    with pytest.raises(RuntimeError, match="다른 오류"):
        MM.run("x", y, 44100)


def test_missing_or_broken_model_stops_before_the_worker_and_keeps_the_cache_clean(tmp_path):
    inp = region_input(tmp_path, np.zeros(2 * SR, np.float32))
    calls = []
    go = lambda d: HR.run_region(inp, 0.0, 2.0, settings(), lambda *a: calls.append(a), tmp_path / "cache", m0tet_dir=d)  # noqa: E731
    for folder, code in (("", "m0tet_missing"), (str(tmp_path / "없음"), "m0tet_missing"), (str(fake_folder(tmp_path / "cut", body=b"\0" * 8)), "m0tet_broken"),
                         (str(fake_folder(tmp_path / "small")), "m0tet_broken")):
        with pytest.raises(M.ModelError) as e:
            go(folder)
        assert e.value.code == code
    assert not calls and not [p for p in (tmp_path / "cache").rglob("*") if p.is_file()]


def test_worker_reports_damaged_contents(tmp_path, monkeypatch):
    """크기는 맞고 내용이 다른 파일. 작업 프로세스가 읽으면서 해시로 걸러 낸다."""
    d = fake_folder(tmp_path / "m", body=b"\0" * 64)
    (d / "train_config.yaml").write_text(config_text(), encoding="utf-8")
    monkeypatch.setattr(M, "WEIGHTS_SIZE", (d / "model.safetensors").stat().st_size)
    inp = region_input(tmp_path, np.zeros(2 * SR, np.float32))
    with pytest.raises(WorkerError) as e:
        HR.run_region(inp, 0.0, 2.0, settings(), run_worker, tmp_path / "cache", m0tet_dir=str(d))
    assert e.value.code == "m0tet_broken" and "공식 파일과 다릅니다" in str(e.value)
    assert not list((tmp_path / "cache").rglob("result.*"))


def test_worker_says_which_torch_problem(tmp_path, monkeypatch):
    from importlib import metadata

    from amp.engine import worker as W

    def none(_name):
        raise metadata.PackageNotFoundError

    for fake, code in ((none, "missing_torch"), (lambda _n: "2.0.1", "torch_version")):
        monkeypatch.setattr(metadata, "version", fake)
        with pytest.raises(M.ModelError) as e:
            W._need_torch()
        assert e.value.code == code and "install_separation" in str(e.value) and W._classify(e.value)[0] == code


# --- 상태와 캐시 키 ------------------------------------------------------------------------------


def test_registry_is_usable_only_with_folder_torch_and_the_known_file(tmp_path, monkeypatch):
    d = fake_folder(tmp_path / "m")
    scan = lambda v="2.16.0", **k: R.scan(R.RegistryContext(m0tet_dir=str(d), **k), ids=("m0tet",), version_of=lambda _d: v)[0]  # noqa: E731
    assert scan().state == R.INVALID and "크기" in scan().reason
    monkeypatch.setattr(M, "WEIGHTS_SIZE", (d / "model.safetensors").stat().st_size)
    st = scan()
    assert st.usable and st.state == R.AVAILABLE and st.installed and "실행할 때" in st.reason and "비상업" in st.weights_license
    assert scan("").state == R.NOT_CONNECTED and "설치되지" in scan("").reason and not scan("2.0.1").usable
    f = d / "model.safetensors"
    memo = lambda sha: {str(f): {"size": f.stat().st_size, "mtime_ns": f.stat().st_mtime_ns, "sha256": sha}}  # noqa: E731
    assert scan(hash_cache=memo("0" * 64)).state == R.INVALID and "다릅니다" in scan(hash_cache=memo("0" * 64)).reason
    assert "내용이 같습니다" in scan(hash_cache=memo(M.WEIGHTS_SHA256)).reason


def test_folder_name_does_not_matter_when_the_weights_are_the_known_file(tmp_path, monkeypatch):
    """파일 세 개만 아무 이름의 폴더에 받아도 된다. 크기가 다른 계열은 전처럼 받지 않는다."""
    d = fake_folder(tmp_path / "m").rename(tmp_path / "내려받은 파일")
    assert M.inspect_folder(d).state == M.WRONG_FOLDER
    monkeypatch.setattr(M, "WEIGHTS_SIZE", (d / "model.safetensors").stat().st_size)
    f = M.inspect_folder(d)
    assert f.state == M.FILES_OK and f.path == str(d) and M.require(d).path == str(d)
    (d / "train_config.yaml").unlink()
    f = M.inspect_folder(d)
    assert f.state == M.MISSING and "train_config.yaml" in f.reason
    (tmp_path / "linear").mkdir()  # 위 폴더에 linear가 있으면 그쪽을 본다
    assert M.inspect_folder(tmp_path).path == str(tmp_path / "linear")


def test_default_and_other_cache_keys_do_not_change(tmp_path):
    from amp.engine.dsp import multipitch as MP
    from amp.engine.harmony import paths as PA
    from amp.engine.harmony import tracking as TR

    base = {"candidates": MP.CODE_VERSION, "tracking": TR.VERSION, "analysis": HA.VERSION, "notes": HA.NOTES_ALGORITHM}
    assert HR.versions("harmonic_v2") == {"backend": "harmonic_v2", **base} and HR.versions("harmonic_v3") == {"backend": "harmonic_v3", **base, "paths": PA.VERSION}
    assert BK.DEFAULT == "harmonic_v2" == HA.HarmonySettings().backend and not BK.get("m0tet").usable
    v = HR.versions("m0tet")
    assert M.WEIGHTS_SHA256.startswith(v["weights"]) and v["port"] == M.PORT_VERSION
    assert "dir" not in json.dumps(HR.cache_params(0.0, 1.0, settings()))
    settings().validate(("m0tet",))
    with pytest.raises(ValueError, match="실행할 수 없습니다"):
        HA.analyze_array(np.zeros(SR, np.float32), SR, settings())  # 내장 분석기가 대신 돌지 않는다


# --- 점수의 뜻 ---------------------------------------------------------------------------------


def handmade():
    w = M.Window(SR, 0, 5 * SR, 0, 5 * SR)
    return M.to_result(output(w, [[(1.0, 2.0, 440.0), (2.2, 3.0, 494.0)], [(1.0, 2.0, 262.0)]]), w, settings())


def test_voicing_is_not_called_a_rule_score():
    from amp.project import harmony_io

    r = handmade()
    infos = [i for v in r.voices for i in v.info.values()]
    assert infos and all(i.score_kind == "voicing" and i.score_text().startswith("유성 확률 0.9") for i in infos)
    npz, js = harmony_io.result_to_bytes(r)
    back = harmony_io.result_from_bytes(npz, json.loads(js))
    assert [i for v in back.voices for i in v.info.values()] == infos and np.array_equal(back.raw["voicing"], r.raw["voicing"])
    assert "score_kind" not in HA.NoteInfo(0.5).to_dict() and HA.NoteInfo(0.5).score_text() == "규칙 점수 0.50"
    assert HA.NoteInfo.from_dict({"score": 0.5, "score_kind": "모름"}).score_kind == ""


def test_exports_keep_the_two_scores_apart():
    from amp.core.tempo import TempoMap
    from amp.engine.harmony import state as ST
    from amp.export import harmony_export as X
    from tests.ui.test_harmony_ui import result

    def tables(r):
        p = X.prepare(ST.region_from_result("h1", r), TempoMap.constant(120.0), X.HarmonyExportOptions(), 6.0, "시험")
        files = X.build_package(p, ("json", "csv"))
        doc = json.loads(next(f.data for f in files if f.path.endswith(".json")))
        head = {f.path: f.data.decode("utf-8-sig").splitlines() for f in files if f.path.endswith(".csv")}
        return doc, head

    doc, csv = tables(handmade())
    notes = [n for v in doc["voices"] for n in v["notes"]]
    assert notes and all(n["rule_score"] is None and n["voicing"] > 0.8 for n in notes) and "유성 확률" in doc["notes_on_data"]["voicing"]
    assert all(v["pitch"]["rule_score"] is None and max(v["pitch"]["voicing"]) > 0.8 for v in doc["voices"])
    heads = [rows[0] for rows in csv.values() if "rule_score" in rows[0]]
    assert len(heads) >= 2 and all(h.endswith(",voicing") for h in heads)
    doc, csv = tables(result())
    assert "voicing" not in json.dumps(doc["notes_on_data"]) and all("voicing" not in n for v in doc["voices"] for n in v["notes"])
    assert all("voicing" not in rows[0] for rows in csv.values()) and all(isinstance(v["pitch"]["rule_score"], list) for v in doc["voices"])


# --- 실제 가중치 --------------------------------------------------------------------------------

# 공식 코드 f5b415c(torch 2.11.0+cpu, torchaudio 2.11.0)와 같은 가중치로 계산한 값. 프레임 60, 120, 200, 300, 400, 470
FRAMES = [60, 120, 200, 300, 400, 470]
OFFICIAL = {
    44100: {3: ([261.176, 258.653, 262.895, 328.602, 325.907, 329.658], [0.9565, 0.9786, 0.9826, 1.0, 0.9989, 0.9988]),
            4: ([0.0, 0.0, 527.597, 438.049, 434.933, 440.091], [0.1009, 0.1145, 0.6343, 0.9999, 0.9997, 0.9998])},
    48000: {3: ([261.16, 258.649, 262.888, 328.608, 325.901, 329.658], [0.959, 0.9809, 0.9831, 1.0, 0.9987, 0.9988]),
            4: ([0.0, 0.0, 527.564, 437.949, 434.933, 440.087], [0.0925, 0.1105, 0.5918, 0.9999, 0.9997, 0.9998])},
}


@pytest.fixture(scope="module")
def net():
    return MM.load(M.require(REAL).path)


@real
@pytest.mark.parametrize("sr", [44100, 48000])
def test_real_output_equals_the_official_code(net, sr):
    y = 0.3 * (sung([(0.3, 1.4, 72), (1.6, 2.8, 69)], 3.0, vibrato_cents=20) + sung([(0.3, 1.4, 60), (1.6, 2.8, 64)], 3.0, vibrato_cents=20)).astype(np.float32)
    x = y if sr == SR else np.interp(np.arange(3 * sr) / sr * SR, np.arange(len(y)), y).astype(np.float32)
    out = MM.transcribe(net, x, sr)
    assert out["f0"].shape == (5, 517) and [s for s in range(5) if out["f0"][s].any()] == [3, 4]
    for s, (f, v) in OFFICIAL[sr].items():
        got = out["f0"][s][FRAMES]
        assert (np.array(f) > 0).tolist() == (got > 0).tolist() and np.allclose(got, f, rtol=2e-4) and np.allclose(out["voicing"][s][FRAMES], v, atol=2e-3)


@real
def test_t02_real_model_through_the_worker_is_cached_and_reproducible(tmp_path):
    y = 0.3 * (sung([(0.5, 1.5, 72), (1.7, 2.7, 74)], 4.0, vibrato_cents=15) + sung([(0.5, 1.5, 64), (1.7, 2.7, 67)], 4.0, vibrato_cents=15))
    inp = region_input(tmp_path, np.stack([y, y], 1))
    go = lambda force: HR.run_region(inp, 0.3, 3.5, settings(2), run_worker, tmp_path / "cache", m0tet_dir=REAL, force=force, device="cpu")  # noqa: E731
    a, hit, b = go(True), go(False), go(True)
    assert hit.meta["reused"] and not b.meta["reused"] and all(np.array_equal(a.raw[k], x.raw[k]) for x in (hit, b) for k in ("times", "f0", "voicing", "timbre"))
    up, low = (next(v for v in a.voices if [n.pitch for n in v.notes][:1] == [p]) for p in (72, 64))
    assert [n.pitch for n in low.notes] == [64, 67]
    # 윗음은 아랫음의 둘째 배음(76)으로 잠깐 튄다. 공식 코드도 같은 자리에서 같은 값을 낸다 (docs/eval_v0744/errors.md). 정확도가 아니라 실행 경로를 보는 시험이다
    assert up.notes[-1].pitch == 74 and {n.pitch for n in up.notes} <= {72, 74, 76}
    m = a.meta
    assert m["device"] == "cpu" and m["model_run"]["weights_sha256"] == M.WEIGHTS_SHA256 and m["model_run"]["infer_s"] > 0 and m["window"]["analysis_rate"] == 44100
    assert REAL not in json.dumps(m, ensure_ascii=False)  # 폴더 자리는 결과에 남기지 않는다


@real
@pytest.mark.parametrize("start,end,segments", [(0.0, 29.9, 1), (0.0, 30.0, 1), (0.0, 30.1, 2), (25.0, 35.0, 1), (0.0, 65.5, 3)])
def test_t03_real_model_keeps_voices_across_segments(net, start, end, segments):
    up, low = [72, 74, 76, 74, 71], [64, 65, 60, 66, 55]
    one = [(k + 0.05, k + 0.95) for k in range(5)]
    y = sum(sung([(s, e, p[k]) for k, (s, e) in enumerate(one)], 5.0, vibrato_cents=10) for p in (up, low))
    y = np.concatenate([np.zeros(SR // 2), np.tile(y / np.abs(y).max() * 0.5, 13)]).astype(np.float32)
    r = MM.analyze_array(y, SR, settings(2), start, end, net=net)
    assert len(r.voices) == 2 and len(r.meta["slot_perms"]) == segments
    want = [k for k in range(65) if min(k + 1.45, end) - max(k + 0.55, start) > 0.3]
    for v, pitches in zip(sorted(r.voices, key=lambda v: -np.nanmedian(v.f0_hz)), (up, low), strict=True):
        assert [n.pitch for n in v.notes if n.end - n.start > 0.3] == [pitches[k % 5] for k in want]


@real
def test_t04_real_model_silence_solo_and_count_mismatch(net):
    go = lambda y, n=None: MM.analyze_array(y.astype(np.float32), SR, settings(n), net=net)  # noqa: E731
    assert go(np.zeros(4 * SR), 3).voices == ()
    solo = go(sung([(0.5, 1.5, 67), (1.7, 3.2, 69)], 4.0, vibrato_cents=15) * 0.5, 3)
    assert len(solo.voices) == 1 and CA.shortfall(solo) == (3, 1)  # 없는 성부를 만들지 않는다
    duo = 0.3 * (sung([(0.5, 3.2, 72)], 4.0, vibrato_cents=15) + sung([(0.5, 3.2, 64)], 4.0, vibrato_cents=15))
    one = go(duo, 1)
    assert len(go(duo).voices) == 2 and len(one.voices) == 1
    left = [x for x in one.meta["slots"] if not x["used"] and x["voiced_s"] > 1]
    assert len(left) == 1 and "넘음" in left[0]["reason"] and (one.raw["f0"][left[0]["slot"]] > 0).any()  # 뺀 성부의 원시 값과 이유는 남는다


@real
def test_windows_check_runs_the_real_model_when_a_folder_is_given(tmp_path, monkeypatch):
    from amp.devtools import windows_check as W

    monkeypatch.setattr(W, "_stored_m0tet_dir", lambda: "")
    label = lambda rep: next(b["state_label"] for b in rep["harmony_backends"] if b["id"] == "m0tet")  # noqa: E731
    assert label(W.collect(probe=False)) == "모델 연결 필요"
    rep = W.collect(probe=False, m0tet_dir=REAL)
    assert label(rep) == "사용 가능" and next(m for m in rep["models"] if m["model_id"] == "m0tet")["state"] == R.AVAILABLE
