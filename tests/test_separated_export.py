"""분리한 성부 WAV 내보내기 (v0.7.5: T30). 가중치 없이, 손으로 만든 보관 결과로 돈다."""

import errno
import json
import os

import numpy as np
import pytest
import soundfile as sf

from amp.core.errors import AnalysisCancelled, EditError, ProjectFormatError, StorageError
from amp.engine.harmony import vespa as V
from amp.export import separated_export as X
from amp.project import separation_store as ST
from tests.separation_fixture import make


def names(d):
    return sorted(p.name for p in d.iterdir()) if d.exists() else []


VOICES = [("a", "소프라노"), ("b", "Voice 02"), ("c", "Voice 03")]


def test_file_numbers_follow_the_linked_voice(tmp_path):
    s = make(tmp_path)
    got = X.items(s.slots, VOICES, {2: "a", 0: "c", 4: "없는 성부"})
    assert [(i.slot, i.file, i.voice_name) for i in got] == [
        (2, "Voice_01_separated.wav", "소프라노"), (0, "Voice_03_separated.wav", "Voice 03"), (1, "Voice_04_separated.wav", ""),
        (3, "Voice_05_separated.wav", ""), (4, "Voice_06_separated.wav", "")]
    quiet = make(tmp_path, sounding=(1, 3))
    assert [(i.slot, i.number) for i in X.items(quiet.slots, VOICES, {3: "b"})] == [(3, 2), (1, 4), (0, 5), (2, 6), (4, 7)]  # 소리가 있는 슬롯이 앞 번호다
    assert [i.number for i in X.items(s.slots, [], {})] == [1, 2, 3, 4, 5]
    assert "슬롯 3 → 소프라노 → Voice_01_separated.wav" == got[0].label


@pytest.mark.parametrize("sr", [44100, 48000])
@pytest.mark.parametrize("fmt", list(X.FORMATS))
@pytest.mark.parametrize("basis", list(X.BASES))
def test_length_silence_and_values(tmp_path, sr, fmt, basis):
    s = make(tmp_path, sr=sr, offset=12345, frames=sr * 2 + 7)
    chosen = X.items(s.slots, VOICES, {0: "b", 1: "a"})[:2]
    doc = X.export(s, chosen, tmp_path / "out", fmt, basis, song_duration=9.5)
    total, start = (s.frames, 0) if basis == X.SELECTION else (int(round(9.5 * sr)), 12345)
    assert names(tmp_path / "out") == ["Voice_01_separated.wav", "Voice_02_separated.wav", X.MANIFEST]
    for i, f in zip(chosen, doc["files"]):
        y, rate = sf.read(tmp_path / "out" / i.file, dtype="float64")
        assert rate == sr and y.shape == (total,) and sf.info(tmp_path / "out" / i.file).subtype == X._SUBTYPE[fmt][0]
        assert not y[:start].any() and not y[start + s.frames:].any()
        assert np.abs(y[start:start + s.frames] - s.read(i.slot)).max() <= (0 if fmt == X.FLOAT32 else 1.01 / (2 ** 23 if fmt == X.PCM24 else 2 ** 15))
        assert (f["slot"], f["voice_number"], f["silent_before"], f["silent_after"]) == (i.slot + 1, i.number, start, total - start - s.frames)
    m = json.loads((tmp_path / "out" / X.MANIFEST).read_text(encoding="utf-8"))
    assert m["kind"] == "separated" and m["normalized"] is False and m["common_cut_db"] == 0 and "잔차" in m["residual_note"]
    assert str(tmp_path) not in json.dumps(m, ensure_ascii=False)


def test_leading_and_trailing_silence_is_kept(tmp_path):
    y = np.zeros((V.SLOTS, 44100), np.float32)
    y[0, 20000:21000] = 0.5
    s = make(tmp_path, waves=y)
    X.export(s, X.items(s.slots, [], {})[:1], tmp_path / "out")
    got = sf.read(tmp_path / "out" / "Voice_01_separated.wav", dtype="float32")[0]
    assert np.array_equal(got, y[0])


def test_pcm_overflow_needs_one_agreed_cut_for_every_file(tmp_path):
    y = np.zeros((V.SLOTS, 1000), np.float32)
    y[0, 10:20], y[1, 10:20] = 1.7, 0.25
    s = make(tmp_path, waves=y)
    two = X.items(s.slots, [], {})[:2]
    X.export(s, two, tmp_path / "f")  # 부동소수점은 넘쳐도 그대로 담는다
    assert np.array_equal(sf.read(tmp_path / "f" / two[0].file, dtype="float32")[0], y[0])
    with pytest.raises(EditError, match="4.7dB"):
        X.export(s, two, tmp_path / "p", X.PCM16)
    assert not (tmp_path / "p").exists()
    cut = X.pcm_cut_db([1.7, 0.25], X.PCM16)
    doc = X.export(s, two, tmp_path / "p", X.PCM16, cut_db=cut)
    a, b = (sf.read(tmp_path / "p" / i.file)[0][15] for i in two)
    assert a < 1.0 and abs(a / b - 1.7 / 0.25) < 1e-3 and doc["common_cut_db"] == cut  # 두 파일의 비율이 그대로다
    assert X.pcm_cut_db([0.999], X.PCM16) == 0 and X.pcm_cut_db([1.7], X.FLOAT32) == 0


def test_existing_files_are_not_replaced_without_consent(tmp_path):
    s = make(tmp_path)
    one = X.items(s.slots, [], {})[:1]
    out = tmp_path / "out"
    out.mkdir()
    (out / one[0].file).write_bytes(b"mine")
    (out / "Voice_01_guide.wav").write_bytes(b"guide")
    assert X.conflicts(out, one) == [one[0].file]
    with pytest.raises(EditError, match="이미 있어"):
        X.export(s, one, out)
    assert names(out) == ["Voice_01_guide.wav", one[0].file] and (out / one[0].file).read_bytes() == b"mine"
    X.export(s, one, out, overwrite=True)
    assert names(out) == ["Voice_01_guide.wav", one[0].file, X.MANIFEST] and (out / "Voice_01_guide.wav").read_bytes() == b"guide"


def test_failures_leave_the_folder_as_it_was(tmp_path, monkeypatch):
    s = make(tmp_path)
    three = X.items(s.slots, [], {})[:3]
    out = tmp_path / "out"
    calls = []
    with pytest.raises(AnalysisCancelled):
        X.export(s, three, out, is_cancelled=lambda: len(calls) > 1 or calls.append(1))
    assert not out.exists()
    monkeypatch.setattr(X.shutil, "disk_usage", lambda _p: type("U", (), {"free": 10})())
    with pytest.raises(StorageError, match="모자랍니다"):
        X.export(s, three, out)
    monkeypatch.undo()
    assert not out.exists()
    real = os.fsync
    monkeypatch.setattr(X.os, "fsync", lambda fd: (_ for _ in ()).throw(OSError(errno.ENOSPC, "full")))
    with pytest.raises(StorageError, match="공간이 부족"):
        X.export(s, three, out)
    monkeypatch.setattr(X.os, "fsync", real)
    assert not out.exists()
    out.mkdir()  # 두 번째 파일에서 바꾸기가 막힌다: 먼저 바꾼 파일을 되돌린다
    for i in three:
        (out / i.file).write_bytes(i.file.encode())
    swap = X._replace

    def stuck(a, b):
        if str(b).endswith(three[1].file) and "old-" not in str(b):
            raise PermissionError(errno.EACCES, "busy")
        swap(a, b)

    monkeypatch.setattr(X, "_replace", stuck)
    with pytest.raises(StorageError):
        X.export(s, three, out, overwrite=True)
    assert names(out) == [i.file for i in three] and all((out / i.file).read_bytes() == i.file.encode() for i in three)


def test_damaged_store_is_not_exported(tmp_path):
    s = make(tmp_path)
    p = s.path(1)
    p.write_bytes(p.read_bytes()[:-1] + b"\x7f")
    with pytest.raises(ProjectFormatError):
        X.export(s, X.items(s.slots, [], {})[:2], tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_size_estimate_covers_the_files(tmp_path):
    s = make(tmp_path, frames=100_000)
    for fmt in X.FORMATS:
        X.export(s, X.items(s.slots, [], {}), tmp_path / fmt, fmt)
        real = sum(p.stat().st_size for p in (tmp_path / fmt).iterdir())
        assert real <= X.size_bytes(5, 100_000, fmt) < real * 1.1
    assert ST.root_of(tmp_path).exists()
