"""성부 음원 분리의 폴더 검사·시간축·보관 (v0.7.5: T25, T27, T28, T31, T32). 가중치 없이 돈다.

실제 가중치 시험은 test_vespa_model.py에 있다. 여기의 '가짜 모델'은 입력을 그대로 내보내, 자르기와 길이가 맞는지만 본다."""

import json
import os
import shutil
import struct
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from amp.core.errors import AnalysisCancelled, ProjectFormatError
from amp.engine.harmony import m0tet as M
from amp.engine.harmony import separate as SP
from amp.engine.harmony import vespa as V
from amp.engine.pitch_runs import PitchInput
from amp.engine.worker_client import WorkerError
from amp.project import separation_store as ST

CONFIG = """data: {sample_rate: 44100}
features: {hop_length: 256, scales: [4096, 16384], harmonics: [1.0], blend_mode: concat, use_phase: true}
model: {conformer_dim: 256, num_heads: 4, ffn_dim: 1024, num_layers: 12, depthwise_conv_kernel_size: 31, num_bins: 360, v_max: 5, timbre_dim: 64, max_seq_len: 8192, pe_type: rope, input_mode: hcqt}
"""
LINEAR = CONFIG.replace("scales: [4096, 16384]", "n_fft: 2048, linear_bins: true, phase_mode: dphase").replace("blend_mode: concat, ", "")


def weights(p: Path, size: int) -> None:
    """머리말이 맞고 크기가 size인 빈 safetensors."""
    p.parent.mkdir(parents=True, exist_ok=True)
    pad = 64
    while True:
        head = json.dumps({"x": {"dtype": "U8", "shape": [size - 8 - pad], "data_offsets": [0, size - 8 - pad]}}).encode().ljust(pad)
        if len(head) == pad:
            break
        pad = len(head)
    with open(p, "wb") as f:
        f.write(struct.pack("<Q", pad) + head)
        f.truncate(size)


def pq(d: Path) -> Path:
    weights(d / "model.safetensors", V.TRANSCRIBER.size)
    (d / "train_config.yaml").write_text(CONFIG, encoding="utf-8")
    (d / "checkpoint_info.json").write_text("{}", encoding="utf-8")
    return d


def linear(d: Path) -> Path:
    weights(d / "model.safetensors", M.WEIGHTS_SIZE)
    (d / "train_config.yaml").write_text(LINEAR, encoding="utf-8")
    (d / "checkpoint_info.json").write_text("{}", encoding="utf-8")
    return d


def head(d: Path) -> Path:
    weights(d / "model.safetensors", V.HEAD.size)
    (d / "config.json").write_text(json.dumps(V.HEAD_CONFIG), encoding="utf-8")
    return d


# --- T25: 폴더 상태 ----------------------------------------------------------------------


def test_nothing_set_names_both_parts():
    text = V.missing_text(V.inspect("", ""))
    assert "PQ-STFT" in text and "분리 헤드" in text
    with pytest.raises(M.ModelError) as e:
        V.require("", "")
    assert e.value.code == "vespa_missing"


def test_linear_only_says_what_is_missing_and_linear_still_works(tmp_path):
    d = linear(tmp_path / "m0tet" / "linear")
    for picked in (d, d.parent):
        f = V.inspect_transcriber(picked)
        assert f.state == M.WRONG_FOLDER and "linear" in f.reason and "PQ-STFT" in f.reason
        assert M.inspect_folder(picked).state == M.FILES_OK  # 화음 분석은 그대로 쓸 수 있다
    assert "화음 분석에 계속" in V.missing_text(V.inspect(d, ""), linear_ok=True)


def test_full_download_serves_both_models(tmp_path):
    root = pq(tmp_path / "m0tet")
    linear(root / "linear")
    assert V.inspect_transcriber(root).path == str(root) and M.inspect_folder(root).path == str(root / "linear")
    assert V.inspect_transcriber(root / "linear").path == str(root)
    h = head(tmp_path / "vespa" / "head")
    assert V.require(root, h) == V.require(root, h.parent) == (str(root), str(h))


def test_wrong_head_and_swapped_folders(tmp_path):
    t, h = pq(tmp_path / "t"), head(tmp_path / "v" / "head")
    assert "분리 헤드의 폴더" in V.inspect_transcriber(h).reason and "분리 헤드의 폴더" in V.inspect_transcriber(h.parent).reason
    assert "채보기의 폴더" in V.inspect_head(t).reason
    weights(h / "model.safetensors", V.HEAD.size + 4)
    assert V.inspect_head(h).state == M.BROKEN
    head(h)
    (h / "config.json").write_text(json.dumps({**V.HEAD_CONFIG, "hidden": 256}), encoding="utf-8")
    f = V.inspect_head(h)
    assert f.state == M.BROKEN and "hidden" in f.reason
    with pytest.raises(M.ModelError) as e:
        V.require(t, h)
    assert e.value.code == "vespa_broken"


def test_broken_files(tmp_path):
    t = pq(tmp_path / "t")
    os.truncate(t / "model.safetensors", V.TRANSCRIBER.size - 100)
    assert V.inspect_transcriber(t).state == M.BROKEN
    pq(t)
    (t / "train_config.yaml").write_text(LINEAR, encoding="utf-8")
    f = V.inspect_transcriber(t)
    assert f.state == M.BROKEN and "scales" in f.reason
    (t / "checkpoint_info.json").unlink()
    assert "checkpoint_info.json" in V.inspect_transcriber(t).reason
    h = head(tmp_path / "head")
    (h / "config.json").write_text("{", encoding="utf-8")
    assert V.inspect_head(h).state == M.BROKEN
    assert V.inspect_head(tmp_path / "gone").state == M.MISSING


def test_linear_identity_is_untouched():
    """기존 linear의 해시·포팅 판·캐시 키는 v0.7.4.5와 같다."""
    from amp.engine.harmony import run as R

    assert (M.WEIGHTS_SHA256[:16], M.PORT_VERSION, M.ADAPTER_VERSION) == ("30e6abd612e2bdf9", "1", "2")
    assert R.versions("m0tet") == {"backend": "m0tet", "weights": "30e6abd612e2bdf9", "code": "f5b415c14178", "port": "1", "adapter": "2",
                                   "decoder": "viterbi/0.5/5168", "notes": R.HA.NOTES_ALGORITHM}
    assert V.TRANSCRIBER.sha256 != M.WEIGHTS_SHA256


# --- T27: 조각과 시간축 ------------------------------------------------------------------


torch = pytest.importorskip("torch")
from amp.engine.harmony import vespa_model as VM  # noqa: E402


class Echo:
    """첫 슬롯이 입력을 그대로 내보내는 가짜 모델. turn: 조각마다 슬롯을 한 칸씩 돌린다 (음색이 따라 돌므로 다시 이어져야 한다)."""

    window = torch.zeros(1)

    def __init__(self, turn=False, f0=220.0):
        self.turn, self.f0, self.seen = turn, f0, []

    def __call__(self, x):
        assert len(x) > V.SHORT  # 공식 코드가 오류를 내는 길이를 넣지 않는다
        k = len(self.seen) if self.turn else 0
        self.seen.append(len(x))
        T = 1 + len(x) // V.HOP
        y, f, v, z = torch.zeros(5, len(x)), torch.zeros(5, T), torch.full((T, 5), 0.01), torch.eye(5, 64)[None].expand(T, 5, 64)
        y[0], f[0], v[:, 0] = x, self.f0, 0.99
        at = torch.roll(torch.arange(5), k)
        return y[at], f[at], v[:, at], z[:, at]


def noise(n, seed=0):
    return (0.1 * np.random.default_rng(seed).standard_normal(n)).astype(np.float32)


@pytest.mark.parametrize("n", [1, 5000, 8192, 8193, VM.SPAN - 1, VM.SPAN, VM.SPAN + 1, VM.SPAN + 512, VM.SPAN + 1024, VM.SPAN + 8192, VM.SPAN + 8193, int(65.5 * 44100)])
def test_pieces_keep_every_sample(n):
    y = noise(n)
    net = Echo(turn=True)
    o = VM.separate(net, y, 44100)
    assert o["sources"].shape == (5, n) and np.array_equal(o["sources"][0], y) and not o["sources"][1:].any()
    assert o["f0"].shape[1] == len(o["times"]) == 1 + n // V.HOP and np.allclose(np.diff(o["times"]), V.HOP / 44100)
    assert (o["f0"][0] == 220).all() and not o["f0"][1:].any()
    short = [j["short"] for j in o["joins"]]
    assert short == [False] * (len(short) - 1) + [0 < n % VM.SPAN <= V.SHORT] if short else True


@pytest.mark.parametrize("sr", [48000, 44100])
@pytest.mark.parametrize("dur", [29.9, 30.0, 30.1, 60.0, 65.5])
def test_time_stays_put_after_resampling(sr, dur):
    n = int(round(dur * sr))
    t = np.arange(n) / sr
    y = (0.2 * np.sin(2 * np.pi * 300 * t) * (1 + np.sin(2 * np.pi * 3.1 * t))).astype(np.float32)
    x = VM.separate(Echo(), y, sr)["sources"]
    assert x.shape == (5, n)
    mid = slice(1000, n - 1000)
    err = [np.square(np.roll(x[0], k)[mid] - y[mid]).mean() for k in (-1, 0, 1)]
    assert err[1] * 1000 < min(err[0], err[2])  # 한 샘플만 밀려도 오차가 1,000배 넘게 커진다
    assert sr != 44100 or np.array_equal(x[0], y)


def make_input(tmp_path, dur, sr=44100, channels=1):
    n = int(round(dur * sr))
    y = noise(n * channels).reshape(n, channels)
    p = tmp_path / f"v_{dur}_{sr}_{channels}.wav"
    sf.write(p, y, sr, subtype="FLOAT")
    return PitchInput(str(p), "vocals", "stems:x", f"{dur}-{sr}-{channels}", "0" * 64, n / sr, "보컬"), y.mean(1)


def echo_runner(command, args, progress=None, token=None, numba=None):
    """작업 프로세스가 하는 일을 가짜 모델로 같은 순서로 한다."""
    from amp.audio.decoder import load_audio

    assert command == "harmony_separate"
    audio = load_audio(args["input"])
    y, sr = audio.mono(), audio.sample_rate
    w = M.model_window(len(y), sr, args["start"], args["end"])
    cut, r, rec = SP.build(VM.separate(Echo(turn=True), y[w.read_start:w.read_end], sr), w, y, sr)
    d = Path(args["out_dir"])
    files, mix = SP.write(d, cut, r, sr, y[w.start:w.end])
    for x, f in zip(rec["slots"], files):
        x.update(f)
    (d / SP.WORKER).write_text(json.dumps({"mix": mix, "sample_rate": sr, "frames": cut.shape[1], "window": w.to_dict(), "device": "cpu", "timing": {}, **rec}), encoding="utf-8")


@pytest.fixture
def models(tmp_path):
    return str(pq(tmp_path / "models" / "t")), str(head(tmp_path / "models" / "head"))


@pytest.mark.parametrize("sr,channels", [(44100, 1), (44100, 2), (48000, 1), (48000, 2)])
def test_selection_is_cut_at_exact_samples(tmp_path, models, sr, channels):
    inp, mono = make_input(tmp_path, 66.0, sr, channels)
    for a, b in ((0.0, 5.0), (12.3456, 45.6789), (60.5, 66.0), (20.0, 20.4)):
        s = SP.run_separation(inp, a, b, tmp_path / "harmony", echo_runner, *models)
        i, j = int(round(a * sr)), min(int(round(b * sr)), len(mono))
        x = s.read(0)
        assert (s.offset, s.frames, len(x)) == (i, j - i, j - i)
        if sr == 44100:
            assert np.array_equal(x, mono[i:j])
        else:  # 22.05kHz 위가 빠지므로 어긋남이 0일 때 가장 비슷한지만 본다
            c = [float(np.dot(x[50:-50], mono[i + 50 + k: j - 50 + k])) for k in (-1, 0, 1)]
            assert c[1] == max(c)


def test_short_tail_is_reported(tmp_path, models):
    inp, _ = make_input(tmp_path, 30.1)
    s = SP.run_separation(inp, 0.0, 30.1, tmp_path / "harmony", echo_runner, *models)
    assert s.frames == int(round(30.1 * 44100))
    assert {d["kind"] for d in s.meta["doubts"]} >= {SP.JOIN, SP.SHORT_JOIN}
    assert s.meta["slot_perms"] == [[0, 1, 2, 3, 4], [1, 2, 3, 4, 0]] and len(s.meta["joins"][0]["cosine"]) == 5


def test_every_join_is_listed_even_when_the_slots_kept_their_place(tmp_path, models, monkeypatch):
    """슬롯 순서가 그대로여도 30초 이음매는 확인할 자리로 남는다 (최종 평가에서 딱 소리가 난 곳)."""
    inp, _ = make_input(tmp_path, 31.0)
    real = Echo
    monkeypatch.setattr(sys.modules[__name__], "Echo", lambda turn: real())
    s = SP.run_separation(inp, 0.0, 31.0, tmp_path / "harmony", echo_runner, *models)
    got = [d for d in s.meta["doubts"] if d["kind"] == SP.JOIN]
    assert s.meta["slot_perms"] == [[0, 1, 2, 3, 4]] * 2 and [(d["slots"], round(d["start"], 2)) for d in got] == [([], 29.95)] and "딱 소리" in got[0]["text"] and "슬롯 순서" not in got[0]["text"]


# --- T28: 무음·독창에서 성부를 만들지 않는다 ---------------------------------------------------


def test_silent_and_solo_slots_stay_empty(tmp_path, models):
    inp, _ = make_input(tmp_path, 4.0)
    s = SP.run_separation(inp, 0.0, 4.0, tmp_path / "harmony", echo_runner, *models)
    assert [x["sounding"] for x in s.slots] == [True, False, False, False, False] and [x["slot"] for x in s.slots] == [0, 1, 2, 3, 4]
    assert not any(s.read(i).any() for i in range(1, 5))

    w = M.model_window(44100, 44100, 0.0, 1.0)
    quiet = VM.separate(Echo(f0=0.0), np.zeros(44100, np.float32), 44100)
    cut, r, rec = SP.build(quiet, w, np.zeros(44100, np.float32), 44100)
    assert not r.voices and not any(x["sounding"] or x["active"] for x in rec["slots"]) and json.dumps(rec, allow_nan=False)


def test_bad_output_is_refused():
    w = M.model_window(44100, 44100, 0.0, 1.0)
    y = noise(44100)
    good = VM.separate(Echo(), y, 44100)
    SP.build(good, w, y, 44100)
    nan = good["sources"].copy()
    nan[2, 5] = np.nan
    f = good["f0"].copy()
    f[0, 0] = np.inf
    for bad in ({"sources": good["sources"][:, :-1]}, {"sources": good["sources"][:4]}, {"sources": nan}, {"f0": f}, {"times": good["times"][::-1]}):
        with pytest.raises(M.ModelError) as e:
            SP.build({**good, **bad}, w, y, 44100)
        assert e.value.code == "bad_output"


# --- T31: 취소·실패·공간 부족 ------------------------------------------------------------------


def folders(h: Path) -> list[str]:
    return sorted(p.name for p in ST.root_of(h).iterdir()) if ST.root_of(h).exists() else []


def test_failures_leave_nothing(tmp_path, models, monkeypatch):
    inp, _ = make_input(tmp_path, 3.0)
    h = tmp_path / "harmony"
    kept = SP.run_separation(inp, 0.0, 1.0, h, echo_runner, *models)

    def half(command, args, *rest):
        echo_runner(command, args)
        raise boom

    for boom, code in ((AnalysisCancelled("취소"), None), (WorkerError("killed", "죽음"), "killed"), (WorkerError("oom_gpu", ""), "oom_gpu"), (WorkerError("disk_full", ""), "sep_disk")):
        with pytest.raises(Exception) as e:
            SP.run_separation(inp, 0.0, 2.0, h, half, *models)
        assert getattr(e.value, "code", None) == code and folders(h) == [kept.sid]
    with pytest.raises(AnalysisCancelled):  # 그사이 프로젝트를 바꾸거나 구간을 지웠다
        SP.run_separation(inp, 0.0, 2.0, h, echo_runner, *models, wanted=lambda: False)
    monkeypatch.setattr(shutil, "disk_usage", lambda p: type("U", (), {"free": 1000})())
    with pytest.raises(M.ModelError) as e:
        SP.run_separation(inp, 0.0, 2.0, h, echo_runner, *models)
    assert e.value.code == "sep_disk" and folders(h) == [kept.sid]


def test_damage_during_writing_is_caught(tmp_path, models):
    inp, _ = make_input(tmp_path, 2.0)

    def cut_off(command, args, *rest):
        echo_runner(command, args)
        p = Path(args["out_dir"]) / "slot_3.wav"
        p.write_bytes(p.read_bytes()[:-1000])

    with pytest.raises(ProjectFormatError):
        SP.run_separation(inp, 0.0, 2.0, tmp_path / "harmony", cut_off, *models)
    assert folders(tmp_path / "harmony") == []


def test_killed_run_is_hidden_and_cleaned_on_open(tmp_path):
    h = tmp_path / "harmony"
    d = ST.begin(h)
    (d / "slot_1.wav").write_bytes(b"x")
    assert ST.listing(h) == []
    from amp.project.layout import ProjectPaths
    from amp.project.workspace import ProjectFolder

    root = tmp_path / "p"
    shutil.copytree(h, ProjectPaths(root).harmony)
    ProjectFolder(root, None).cleanup_temp()
    assert folders(ProjectPaths(root).harmony) == []


# --- T32: 다시 쓰기와 보관 ---------------------------------------------------------------------


def test_same_request_reuses_and_other_changes_do_not_invalidate(tmp_path, models):
    inp, _ = make_input(tmp_path, 3.0)
    h = tmp_path / "harmony"
    calls = []
    runner = lambda *a: (calls.append(a[1]["device"]), echo_runner(*a))[1]  # noqa: E731
    a = SP.run_separation(inp, 0.0, 2.0, h, runner, *models)
    ST.write_map(a, "region_001", {0: "v_1"})
    b = SP.run_separation(inp, 0.0, 2.0, h, runner, "", "", device="cuda")  # 모델을 지웠고 장치도 바꿨다
    assert b.sid == a.sid and len(calls) == 1
    other = PitchInput(inp.path, inp.kind, inp.input_id, "다른 입력", inp.source_sha256, inp.duration)
    c = SP.run_separation(other, 0.0, 2.0, h, runner, *models)
    d = SP.run_separation(inp, 0.0, 2.0, h, runner, *models, force=True)
    assert len({a.sid, c.sid, d.sid}) == 3 and len(calls) == 3 and len(ST.listing(h)) == 3
    with pytest.raises(M.ModelError):
        SP.run_separation(inp, 0.0, 2.5, h, runner, "", "")


def test_changed_files_are_not_played(tmp_path, models):
    inp, _ = make_input(tmp_path, 2.0)
    h = tmp_path / "harmony"
    s = SP.run_separation(inp, 0.0, 2.0, h, echo_runner, *models)
    data = bytearray(s.path(0).read_bytes())
    data[-3] ^= 0x55
    s.path(0).write_bytes(bytes(data))
    assert s.file_state(0) == ST.OK  # 크기는 같다
    with pytest.raises(ProjectFormatError):
        s.read(0)
    s.path(1).write_bytes(b"")
    s.path(2).unlink()
    assert [s.file_state(i) for i in range(4)] == [ST.OK, ST.CHANGED, ST.GONE, ST.OK]
    assert ST.find(h, s.meta["key"]) is None


def test_unreadable_results_are_kept_on_disk(tmp_path, models):
    inp, _ = make_input(tmp_path, 2.0)
    h = tmp_path / "harmony"
    s = SP.run_separation(inp, 0.0, 2.0, h, echo_runner, *models)
    m = json.loads((s.folder / ST.META).read_text(encoding="utf-8"))
    for text in ("{", json.dumps({**m, "schema": 99}), json.dumps({**m, "slots": [{**m["slots"][0], "file": "../../x.wav"}]})):
        (s.folder / ST.META).write_text(text, encoding="utf-8")
        warnings = []
        assert ST.listing(h, warnings) == [] and len(warnings) == 1 and s.path(0).is_file()


def test_meta_has_no_paths_and_records_both_models(tmp_path, models):
    inp, _ = make_input(tmp_path, 2.0)
    s = SP.run_separation(inp, 0.0, 2.0, tmp_path / "harmony", echo_runner, *models, region_id="region_001")
    text = (s.folder / ST.META).read_text(encoding="utf-8")
    assert str(tmp_path) not in text and Path(inp.path).name not in text
    m = s.meta["model"]
    assert m["transcriber"]["sha256"] == V.TRANSCRIBER.sha256 and m["head"]["sha256"] == V.HEAD.sha256 and "BY-NC" in m["weights_license"]
    assert s.meta["window"]["selection"] == [0, 88200] and s.meta["frames"] == 88200


def test_slot_map_keeps_a_backup_and_one_slot_per_voice(tmp_path, models):
    inp, _ = make_input(tmp_path, 2.0)
    s = SP.run_separation(inp, 0.0, 2.0, tmp_path / "harmony", echo_runner, *models)
    assert ST.read_map(s) == {}
    ST.write_map(s, "region_001", {0: "a", 3: "b"}, auto=True)
    ST.write_map(s, "region_001", {3: "a"})
    assert ST.read_map(s) == {"region_001": {"voices": {3: "a"}, "auto": False}}
    (s.folder / ST.VOICES).write_text("깨짐", encoding="utf-8")
    assert ST.read_map(s)["region_001"]["voices"] == {0: "a", 3: "b"}
    with pytest.raises(ValueError):
        ST.write_map(s, "region_001", {0: "a", 1: "a"})


def test_suggest_matches_by_pitch(tmp_path, models):
    inp, _ = make_input(tmp_path, 4.0)
    s = SP.run_separation(inp, 1.0, 3.0, tmp_path / "harmony", echo_runner, *models)
    line = lambda hz: np.full(150, hz, np.float32)  # noqa: E731
    assert SP.suggest(s, [("낮음", 100, line(110.0)), ("같음", 120, line(220.0))]) == {0: "같음"}
    assert SP.suggest(s, [("낮음", 100, line(110.0))]) == {} == SP.suggest(s, [])
