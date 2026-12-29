"""v0.9.2 T147·T148: MusicXML로 저장하기 전에 알리는 손실이 실제 파일과 맞는지, 외부 프로그램이 읽는 값과 맞는지."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from amp.core.model import Note
from amp.core.tempo import TempoMap, TempoPoint
from amp.engine.harmony.voice_input import Axis
from amp.export import formats as F
from amp.export import presets as P
from amp.export import score_loss as SL
from amp.export.common import ExportOptions
from tests.test_score_time import TEMPO, made, off, project, read, rests

FEW = TempoMap((TempoPoint(0.0, 120.0), TempoPoint(13.4, 93.0), TempoPoint(14.6, 141.5)))  # 한 마디 안에서 두 번 바뀐다


def seen(p, way, early=False):
    return read(F.build_musicxml(p, ExportOptions(score_time=way)).data, early)[0]


@pytest.mark.parametrize("tempo", [TEMPO, FEW, TempoMap.constant(96.0, 0.3, 3)], ids=["두 마디에서", "한 마디 안에서", "3박자"])
def test_t147_what_is_announced_is_what_the_file_loses(tempo):
    p, want = project(tempo)
    n = sum(b.start - a.end > 0.05 for a, b in zip(want, want[1:]))
    got = {x.way: x for x in F.build_musicxml(p, ExportOptions()).loss}
    assert list(got) == ["bars", "fine", "clock"]
    for way, x in got.items():
        notes = seen(p, way)
        assert x.total == n and len(x.rests) == n - rests(notes), way
        assert abs(off(notes, want) - x.shift_s) < x.shift_s + 0.001 and x.shift_s <= 60 / 70 / (8 if way == "bars" else 32) + 0.002
    assert (len(got["bars"].rests) > 0) == (tempo is not FEW) and not got["fine"].rests and not got["clock"].rests  # 빠른 곡은 격자가 촘촘해 0.12초가 남는다
    assert (got["bars"].pulled_s > 0.05) == (got["fine"].pulled_s > 0.05) == (len(tempo.points) > 1) and got["clock"].pulled_s < 0.02


def test_t147_fine_keeps_bars_and_tempo_changes():
    p, want = project()
    bars, fine = (F.build_musicxml(p, ExportOptions(score_time=k)) for k in ("bars", "fine"))
    (a, n), (b, m) = read(bars.data), read(fine.data)
    assert n == m and [x[2] for x in a] == [x[2] for x in b] == [x.pitch for x in want]
    assert fine.data.count(b"<sound tempo=") == bars.data.count(b"<sound tempo=") == 3 and b"<divisions>16</divisions>" in fine.data
    assert not any("곡의 템포 변화" in x for x in fine.report.omitted) and any("64분음표 격자" in x for x in fine.report.info)
    assert P.values_from_dict({"score_time": "fine"})["score_time"] == "fine" and P.program_default(P.SINGLE).score_time == "bars"


def test_t147_text_names_the_loss_and_the_tested_ways_out():
    p, _want = project()
    got = F.build_musicxml(p, ExportOptions()).loss
    t = SL.text(got)
    assert f"{got[0].total}곳 가운데 {len(got[0].rests)}곳" in t and "0.12초" in t and "OpenUtau" in t and "USTX" in t
    assert "마디에 맞추고 잘게" in t and "실제 시각 우선" in t
    clean = made([Note("a", 1.0, 1.5, 60), Note("b", 1.5, 2.0, 62), Note("c", 3.0, 3.5, 64)], TempoMap.constant(120.0))
    assert SL.text(F.build_musicxml(clean, ExportOptions()).loss) == ""


def test_t147_other_formats_and_the_default_score_say_nothing_new():
    p, _want = project()
    for build in (F.build_midi, F.build_ustx) if hasattr(F, "build_ustx") else (F.build_midi,):
        assert build(p, ExportOptions()).loss == ()
    assert F.build_musicxml(p, ExportOptions()).data == F.build_musicxml(p, ExportOptions(score_time="bars")).data


# --- T148 외부 프로그램 ---------------------------------------------------------------------------

@pytest.mark.skipif(not (os.environ.get("OPENUTAU_SRC") and shutil.which("dotnet")), reason="OPENUTAU_SRC(OpenUtau 소스 폴더)와 dotnet이 있을 때만")
def test_t148_openutau_reader_moves_notes_as_announced(tmp_path):
    """OpenUtau의 실제 읽기 코드. 화면 확인은 docs/eval_v100/openutau_screen.py가 한다."""
    root = Path(__file__).resolve().parents[1]
    files = tmp_path / "files"
    files.mkdir()
    made_ = {}
    for name, tempo in (("두마디", TEMPO), ("한마디", FEW)):
        p, want = project(tempo)
        for way in F.SCORE_TIMES:
            f = F.build_musicxml(p, ExportOptions(score_time=way))
            (files / f"{name}_{way}.musicxml").write_bytes(f.data)
            made_[f"{name}_{way}.musicxml"] = (want, f.loss[0])
    out = tmp_path / "read.json"
    if reader := os.environ.get("OPENUTAU_READER"):  # 미리 지은 읽기 도구(probe.dll)
        cmd = ["dotnet", reader]
    else:
        src = tmp_path / "reader"
        shutil.copytree(root / "docs/eval_v080/external", src, ignore=shutil.ignore_patterns("bin", "obj"))
        cmd = ["dotnet", "run", "-c", "Release", "--project", str(src), f"-p:OpenUtau={os.environ['OPENUTAU_SRC']}", "--"]
    subprocess.run([*cmd, str(files), str(out)], check=True, timeout=900, capture_output=True)
    got = json.loads(out.read_text(encoding="utf-8"))
    for name, (want, loss) in made_.items():
        pts = [(x["position"], x["bpm"]) for x in got[name]["tempos"]]
        at = [sum((min(n["on"], b) - a) * 60 / bpm / 480 for (a, bpm), b in zip(pts, [*(x[0] for x in pts[1:]), 10 ** 9]) if n["on"] > a) for part in got[name]["parts"] for n in part["notes"]]
        assert len(at) == len(want), name
        first = at[0] - want[0].start  # 악보의 첫 마디가 0초가 된다. 첫 음은 템포가 바뀌기 전이라 이 차이가 곧 앞을 잘라 낸 길이다
        assert abs(max(abs(x - w.start - first) for x, w in zip(at, want)) - loss.pulled_s) <= loss.shift_s * 2 + 0.002, name


# --- 시간 변환 ------------------------------------------------------------------------------------

@pytest.mark.parametrize("sr", [44100, 48000])
def test_t145_times_stay_within_one_sample_over_an_hour(sr, tmp_path):
    """60분 곡의 끝까지: 샘플 → 초 → 저장 파일 → 초 → 샘플, 원곡 ↔ 잘라 낸 소리, 초 ↔ 박."""
    rng = np.random.default_rng(1)
    at = np.unique(np.concatenate([rng.integers(0, 3600 * sr, 4000), [0, 1, 3600 * sr - 1]]))
    t = at / sr
    back = np.array(json.loads(json.dumps([float(x) for x in t])))
    assert np.array_equal(np.round(back * sr).astype(int), at)
    ax = Axis(sr, 1234 * sr + 777, 13, 13 + 60 * sr)
    assert max(abs(ax.song(ax.wav(float(x))) - float(x)) for x in t) * sr < 1e-3
    tempo = TempoMap(tuple(TempoPoint(0.37 + 41.7 * k, 60.0 + (k * 37) % 121) for k in range(86)))
    assert max(abs(tempo.time_at(tempo.beat_at(float(x))) - float(x)) for x in t if x > 0.4) * sr < 1e-2
