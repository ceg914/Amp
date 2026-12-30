"""M0TET 어댑터의 배열·시간축 변환과 모델 폴더 검사 (v0.7.4.3).

여기 쓰는 출력은 모두 손으로 만든 배열이다. 공식 코드와 가중치는 불러오지 않으며, 통과해도 모델이 동작한다는 뜻이 아니다.
"""

import json
import struct
import sys

import numpy as np
import pytest

from amp.engine import model_registry as R
from amp.engine.harmony import analysis as HA
from amp.engine.harmony import backends as BK
from amp.engine.harmony import cautions as CA
from amp.engine.harmony import m0tet as M
from amp.project import harmony_io

SR, HOP = 44100, 256


def output(w, tracks, seconds=None, sr=SR):
    """tracks: 슬롯마다 [(원곡 시작, 끝, Hz), …]. 모델 시각은 입력(왼쪽 패딩 포함)의 처음부터 센다."""
    n = int((seconds if seconds is not None else (w.read_end - w.read_start + w.left_pad + w.right_pad) / w.sample_rate) * sr / HOP) + 1
    t = np.arange(n) * HOP / sr
    song = w.song_time(t)
    f = np.zeros((M.SLOTS, n))
    for s, notes in enumerate(tracks):
        for a, b, hz in notes:
            f[s][(song >= a) & (song < b)] = hz
    return {"times": t, "f0": f, "voicing": np.where(f > 0, 0.9, 0.1), "timbre": np.zeros((M.SLOTS, 64))}


def settings(n=None):
    return HA.HarmonySettings(backend="m0tet", expected_voices=n, max_voices=5)


@pytest.mark.parametrize("sr", [44100, 48000])
@pytest.mark.parametrize("a,b", [(0.0, 5.0), (12.345, 20.0), (55.0, 65.0), (0.0, 65.0)])
def test_window_and_time_round_trip_within_one_sample(sr, a, b):
    total = 65 * sr
    w = M.window(total, sr, a, b)
    assert 0 <= w.read_start <= w.start < w.end <= w.read_end <= total and w.left_pad == 0
    assert w.start - w.read_start == min(w.start, sr) and abs(w.start - a * sr) <= 0.5
    t = np.arange(0, w.read_end - w.read_start, HOP) / sr
    assert np.abs((w.model_time(w.song_time(t)) - t) * sr).max() < 0.01
    assert abs(w.song_time(0.0) * sr - w.read_start) < 0.01
    padded = M.Window(sr, w.start, w.end, w.read_start, w.read_end, left_pad=1000)
    assert abs(padded.song_time(1000 / sr) * sr - w.read_start) < 0.01  # 패딩만큼 뺀다


def test_grid_uses_times_and_never_bridges_silence():
    w = M.Window(SR, 0, 5 * SR, 0, 5 * SR)
    out = output(w, [[(1.0, 2.0, 220.0), (2.05, 3.0, 330.0)]])
    raw = M.read_output(out)
    f, c = M.to_grid(raw, w, 0, 0, 501)
    on = np.isfinite(f)
    t = np.arange(501) / 100
    assert not on[(t < 1.0 - 1e-9) | ((t >= 2.0) & (t < 2.05)) | (t >= 3.0)].any() and on[(t > 1.01) & (t < 1.98)].all()
    assert set(np.round(f[on], 1)) == {220.0, 330.0}  # 사이값을 만들지 않는다
    assert c[on].min() > 0.8 and (c[~on] == 0).all()
    x = np.array([np.abs(raw.times - k / 100).min() for k in np.flatnonzero(on)])
    assert x.max() <= 0.005  # 가장 가까운 원시 프레임까지 반 칸 이내
    # 프레임 번호 × 10ms로 읽었다면 1.0초의 음이 1.72초에 놓인다
    assert np.flatnonzero(on)[0] in (100, 101)


def test_missing_frames_split_a_run():
    w = M.Window(SR, 0, 3 * SR, 0, 3 * SR)
    out = output(w, [[(0.5, 2.5, 220.0)]])
    keep = (out["times"] < 1.0) | (out["times"] > 1.2)
    out = {k: (v[keep] if v.ndim == 1 else v[:, keep]) if k != "timbre" else v for k, v in out.items()}
    f, _c = M.to_grid(M.read_output(out), w, 0, 0, 301)
    assert not np.isfinite(f[102:119]).any() and np.isfinite(f[60:98]).all() and np.isfinite(f[122:248]).all()


@pytest.mark.parametrize("change,word", [
    (lambda o: o.update(times=o["times"][:0], f0=o["f0"][:, :0], voicing=o["voicing"][:, :0]), "비었"),
    (lambda o: o["times"].__setitem__(5, o["times"][4]), "겹치"),
    (lambda o: o["f0"].__setitem__((0, 3), np.nan), "f0"),
    (lambda o: o["voicing"].__setitem__((1, 3), np.inf), "voicing"),
    (lambda o: o.update(f0=o["f0"][:, :-1]), "크기"),
    (lambda o: o.update(f0=np.vstack([o["f0"], o["f0"]]), voicing=np.vstack([o["voicing"]] * 2)), "크기"),
    (lambda o: o["f0"].__setitem__((0, 3), -5.0), "범위"),
    (lambda o: o["voicing"].__setitem__((0, 3), 1.7), "범위"),
    (lambda o: o.pop("voicing"), "voicing"),
    (lambda o: o.update(timbre=np.zeros((3, 64))), "timbre"),
])
def test_broken_output_is_refused(change, word):
    w = M.Window(SR, 0, 2 * SR, 0, 2 * SR)
    out = output(w, [[(0.5, 1.5, 220.0)]])
    change(out)
    with pytest.raises(M.BadOutput, match=word):
        M.to_result(out, w, settings())


def test_silence_solo_and_requested_count():
    w = M.window(20 * SR, SR, 2.0, 12.0)
    assert M.to_result(output(w, []), w, settings()).voices == ()
    solo = M.to_result(output(w, [[], [], [(3.0, 6.0, 220.0)]]), w, settings())
    assert len(solo.voices) == 1 and solo.meta["slots"][2]["voice_id"] == solo.voices[0].voice_id
    two = [[(3.0, 6.0, 330.0)], [(3.0, 6.5, 220.0)], [(7.0, 7.05, 440.0)]]
    r = M.to_result(output(w, two), w, settings(3))
    assert len(r.voices) == 2 and CA.shortfall(r) == (3, 2)  # 모자라면 채우지 않고 알린다
    assert "짧음" in r.meta["slots"][2]["reason"] and r.raw["f0"][2].max() == 440.0  # 숨겨도 원시 값은 남는다
    more = M.to_result(output(w, [[(3.0, 6.0, 330.0)], [(3.0, 8.0, 220.0)], [(3.0, 5.0, 440.0)]]), w, settings(2))
    assert len(more.voices) == 2 and "넘음" in more.meta["slots"][2]["reason"] and "voice_id" in more.meta["slots"][2]


def test_result_is_cut_to_the_selection_and_marks_the_edge():
    w = M.window(20 * SR, SR, 5.0, 10.0)
    r = M.to_result(output(w, [[(4.5, 7.0, 220.0), (7.5, 10.6, 247.0)]]), w, settings())
    v = r.voices[0]
    assert r.start == 5.0 and r.end == 10.0 and r.start_frame == 500 and r.frames == 501
    assert v.notes[0].start == 5.0 and v.notes[-1].end == 10.0
    assert v.info[v.notes[0].id].clipped == "start" and abs(v.info[v.notes[0].id].est_start - 4.5) < 0.03
    assert {i.boundary for i in v.info.values()} <= {"rest", "pitch"}  # 섞인 소리의 온셋은 쓰지 않는다


@pytest.mark.parametrize("length", [29.9, 30.0, 30.1, 65.0])
def test_thirty_second_joins(length):
    w = M.window(int(70 * SR), SR, 0.0, length, context_s=0.0)
    same = [[(0.0, 70.0, 330.0)], [(0.0, 70.0, 220.0)]]
    r = M.to_result(output(w, same), w, settings())
    assert [i for i in r.items if i["kind"] == "ambiguous"] == [] and all(abs(v.notes[-1].end - length) < 0.02 for v in r.voices)
    swapped = [[(0.0, 30.0, 330.0), (30.0, 70.0, 220.0)], [(0.0, 30.0, 220.0), (30.0, 70.0, 330.0)]]
    r = M.to_result(output(w, swapped), w, settings())
    its = [i for i in r.items if i["kind"] == "ambiguous"]
    assert len(its) == (1 if length > 30.05 else 0)
    if its:  # 확인할 곳으로만 남기고 다시 잇지 않는다
        assert "00:30.00" in its[0]["text"] and its[0]["path"] == {"kind": "chunk", "margin": pytest.approx(14.04, abs=0.1), "chosen": "stay"}
        assert len(set(np.round(r.voices[0].f0_hz[np.isfinite(r.voices[0].f0_hz)], 0))) == 2


def test_result_round_trip_keeps_raw_arrays_and_no_local_path():
    w = M.window(20 * SR, SR, 2.0, 9.0)
    r = M.to_result({**output(w, [[(3.0, 6.0, 330.0)]]), "slot_perms": [[0, 1, 2, 3, 4]]}, w, settings())
    npz, js = harmony_io.result_to_bytes(r)
    q = harmony_io.result_from_bytes(npz, json.loads(js))
    assert set(q.raw) == {"times", "f0", "voicing", "timbre"} and q.meta["score"] == "voicing" and q.meta["slot_perms"] == [[0, 1, 2, 3, 4]]
    np.testing.assert_array_equal(q.raw["times"], r.raw["times"])
    assert q.meta["window"]["selection"] == [2 * SR, 9 * SR] and "/home" not in js.decode()


def test_builtin_results_have_no_raw_arrays():
    y = np.zeros(SR, np.float32)
    r = HA.analyze_array(y, SR)
    assert r.raw is None and harmony_io.result_from_bytes(harmony_io.result_to_bytes(r)[0], json.loads(harmony_io.result_to_bytes(r)[1])).raw is None


# --- 폴더 -----------------------------------------------------------------------------------


def fake_folder(root, body=b"\0" * 64, offsets=(0, 64)):
    """형식만 맞춘 가짜 파일. 실제 가중치가 아니다."""
    d = root / "linear"
    d.mkdir(parents=True)
    head = json.dumps({"w": {"dtype": "F32", "shape": [16], "data_offsets": list(offsets)}}).encode()
    (d / "model.safetensors").write_bytes(struct.pack("<Q", len(head)) + head + body)
    (d / "train_config.yaml").write_text("hop: 256\n", encoding="utf-8")
    (d / "checkpoint_info.json").write_text("{}", encoding="utf-8")
    return d


def test_folder_states(tmp_path):
    assert M.inspect_folder("").state == M.NOT_SET and M.inspect_folder(tmp_path / "none").state == M.MISSING
    d = fake_folder(tmp_path / "m")
    for p in (d, d.parent):
        f = M.inspect_folder(p)
        assert f.state == M.FILES_OK and f.path == str(d) and f.root == str(d.parent) and "확인하지 않" in f.reason
    (tmp_path / "flat").mkdir()
    for n in M.FILES:
        (tmp_path / "flat" / n).write_bytes((d / n).read_bytes())
    f = M.inspect_folder(tmp_path / "flat")  # 루트의 다른 계열을 linear로 여기지 않는다
    assert f.state == M.WRONG_FOLDER and "linear" in f.reason
    (d / "train_config.yaml").unlink()
    f = M.inspect_folder(d)
    assert f.state == M.MISSING and "train_config.yaml" in f.reason


def test_damaged_files_are_told_apart(tmp_path):
    d = fake_folder(tmp_path / "cut", body=b"\0" * 40)
    assert M.inspect_folder(d).state == M.BROKEN and "끊겼" in M.inspect_folder(d).reason
    d = fake_folder(tmp_path / "html")
    (d / "model.safetensors").write_bytes(b"<!DOCTYPE html><html>" * 20)
    assert M.inspect_folder(d).state == M.BROKEN and "model.safetensors" in M.inspect_folder(d).reason
    d = fake_folder(tmp_path / "json")
    (d / "checkpoint_info.json").write_text("{", encoding="utf-8")
    assert M.inspect_folder(d).state == M.BROKEN and "checkpoint_info.json" in M.inspect_folder(d).reason


def test_registry_never_calls_it_usable(tmp_path):
    pytest.importorskip("torch")
    before = {"torch", "m0tet", "huggingface_hub"} & set(sys.modules)
    for folder, state in (("", R.NOT_CONNECTED), (str(fake_folder(tmp_path / "ok")), R.NOT_CONNECTED), (str(tmp_path / "gone"), R.FILE_MISSING),
                          (str(fake_folder(tmp_path / "bad", body=b"")), R.INVALID)):
        st = R.scan(R.RegistryContext(m0tet_dir=folder), ids=("m0tet",), version_of=lambda _d: "2.0.1")[0]
        assert st.state == state and not st.usable and "실행하지 않습니다" in st.reason and "2.1 이상" in st.reason and "비상업" in st.weights_license
    b = BK.get("m0tet")
    assert not b.usable and "비상업" in b.name and BK.DEFAULT == "harmonic_v2"
    with pytest.raises(ValueError, match="실행할 수 없습니다"):
        settings().validate()
    assert {"torch", "m0tet", "huggingface_hub"} & set(sys.modules) == before  # 상태를 보는 동안 모델 코드를 불러오지 않는다
