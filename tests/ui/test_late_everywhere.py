"""T153 (v0.9.9): 어떤 작업이든 결과가 늦게 오면 지금 열린 프로젝트에 들어가지 않는다.

작업은 실제로 끝까지 돌고, 다 된 결과를 화면에 건네기 직전에 붙잡아 둔다. 그사이 다른 프로젝트를 열거나 닫은 뒤 풀어 준다.
성부 가사 작업(받아쓰기, 시간 맞추기, 다시 맞추기)은 test_late_results.py(T126)가 본다."""

from __future__ import annotations

import hashlib
import shutil
import threading
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from amp.app import workers
from amp.core.model import AnalysisResult, Note, PitchCurve, TempoMap
from amp.engine.settings import AnalysisSettings
from amp.lyrics.model import AsrSegment, Recognition
from tests.ui.test_listening_ui import create

NONE = AnalysisSettings(separation="none")


def tree(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*"))
            if p.is_file() and not p.name.startswith(".sonatlas")}


def told(w) -> tuple:
    """지금 프로젝트에 든 것."""
    d, s = w.doc, w.session
    return ([(n.id, n.start, n.end, n.pitch) for n in d.score.notes()], d.project.analysis, d.project.reference, d.lyrics.recognition,
            [x.text for x in d.lyrics.text.syllables], s.manifest, sorted(w.player.tracks), s.audio, w.spectrogram._label, w.compare.report)


@pytest.fixture
def hold(monkeypatch):
    """이름이 맞는 작업이 결과를 다 만든 뒤 멈춰 서게 한다."""
    made, gate, real = threading.Event(), threading.Event(), workers.TaskRunner.submit

    def begin(name: str):
        def submit(self, title, fn):
            if name not in title:
                return real(self, title, fn)

            def job(progress, token):
                out = fn(progress, token)
                made.set()
                assert gate.wait(60)
                return out
            return real(self, title, job)

        monkeypatch.setattr(workers.TaskRunner, "submit", submit)
        return made, gate

    yield begin
    gate.set()


@pytest.fixture
def two(qtbot, window, song, tmp_path):
    """열려 있는 첫째와, 음표를 손으로 고쳐 저장한 둘째."""
    w = window
    create(qtbot, w, song)
    w.doc._push([], [Note("a", 1.0, 1.8, 64), Note("b", 1.9, 2.7, 67)], "음표")
    y, sr = sf.read(song, dtype="float32", always_2d=True)
    for k, name in ((0.8, "보컬"), (0.2, "반주")):
        sf.write(tmp_path / f"{name}.wav", y * k, sr, subtype="PCM_24")
    assert w.save()
    other = Path(shutil.copytree(w.session.folder.root, tmp_path / "둘째", ignore=shutil.ignore_patterns(".sonatlas*")))
    first = str(w.session.folder.root)
    w.doc.mark_saved(w.doc.file_path)
    assert w.open_project(str(other))
    qtbot.waitUntil(lambda: w.session.audio is not None and w.runner.active_count == 0, timeout=20_000)
    w.doc.move_notes(["a"], 0.0, 5)
    assert w.save()
    w.doc.mark_saved(w.doc.file_path)
    assert w.open_project(first)
    qtbot.waitUntil(lambda: w.session.audio is not None and w.runner.active_count == 0, timeout=20_000)
    return w, tmp_path, other


def start(w, tmp: Path, job: str, monkeypatch) -> None:
    s = w.session
    if job == "보컬 분석":
        s.run_analysis(NONE)
    elif job == "외부 분리 결과":
        s.import_stems(str(tmp / "보컬.wav"), str(tmp / "반주.wav"), "합성")
    elif job == "가사 인식" or job == "구간 가사":
        from amp.lyrics import engine as LE

        rec = Recognition(segments=(AsrSegment("s", 1.0, 1.8, "늦은 가사"),), model="x", language="ko", device="cpu", settings={"regions": []})
        monkeypatch.setattr(LE.LyricsEngine, "recognize", lambda *_a, **_k: (rec, False))
        monkeypatch.setattr(LE.LyricsEngine, "recognize_region", lambda *_a, **_k: (rec, False))
        monkeypatch.setattr(type(s), "lyrics_request", lambda *_a, **_k: None)
        if job == "가사 인식":
            s.run_recognition({}, NONE)
        else:
            h = s.run_recognition_region({}, NONE, (1.0, 2.0))
            h.finished.connect(lambda out: w.lyrics.on_region_recognition(out[0], (1.0, 2.0), out[1]))
    elif job == "악보 읽기":
        w.compare.import_dialog(str(tmp / "악보.mid"))
    else:
        raise AssertionError(job)


@pytest.mark.parametrize("job", ["보컬 분석", "외부 분리 결과", "가사 인식", "구간 가사", "악보 읽기"])
def test_t153_a_finished_result_does_not_enter_another_project(qtbot, two, hold, monkeypatch, job):
    w, tmp, other = two
    if job == "악보 읽기":
        from amp.export.formats import ExportOptions, export_midi

        export_midi(w.doc.project, str(tmp / "악보.mid"), ExportOptions())
        monkeypatch.setattr(w.compare, "_choose_part", lambda *_a: pytest.fail("다른 프로젝트에 악보를 넣으려 함"))
    made, gate = hold(job)
    start(w, tmp, job, monkeypatch)
    qtbot.waitUntil(made.is_set, timeout=60_000)
    w.doc.mark_saved(w.doc.file_path)
    assert w.open_project(str(other)) and not gate.is_set()
    qtbot.waitUntil(lambda: w.session.audio is not None and w.runner.active_count == 1, timeout=20_000)
    before, files = told(w), tree(other)
    gate.set()
    qtbot.waitUntil(lambda: w.runner.active_count == 0, timeout=20_000)
    qtbot.wait(100)
    assert told(w) == before and tree(other) == files and not w.doc.is_dirty and not w.session.busy and w.errors == []


def test_t153_cancel_after_the_work_but_before_the_screen(qtbot):
    """결과가 화면에 닿기 전에 취소하면 취소로 끝난다. 전에는 줄에 선 결과가 그대로 들어왔다."""
    r, queued = workers.TaskRunner(), []
    r._startRequested.disconnect()
    r._startRequested.connect(queued.append)  # 다음 이벤트 루프가 아니라 아래에서 바로 시작한다. 한 작업은 앱에서처럼 한 번만 돈다
    h, seen = r.submit("끝난 작업", lambda _p, _t: 1), []
    for name in ("finished", "cancelled", "ended"):
        getattr(h, name).connect(lambda *_a, n=name: seen.append(n))
    ready = threading.Event()
    h._result.connect(lambda _r: ready.set(), type=workers.Qt.ConnectionType.DirectConnection)
    r._start(queued.pop())  # 화면 스레드가 쉬지 않는 동안 작업이 끝난다
    assert ready.wait(10)
    h.cancel()
    qtbot.waitUntil(lambda: "ended" in seen, timeout=5000)
    assert "finished" not in seen and seen[0] == "cancelled"


def test_t153_auto_align_does_not_replace_what_was_set_by_hand(qtbot, two, hold, monkeypatch):
    from dataclasses import replace

    from amp.compare import reference as R

    w, _tmp, other = two
    c = w.compare
    ref = R.ReferenceScore(source_name="악보.mid", kind="midi", source_sha256="x", part_id="p", notes=(R.ReferenceNote("r", 1.0, 1.8, 64),))
    w.doc.set_reference(ref, "악보")
    monkeypatch.setattr("amp.app.compare_controller.auto_align", lambda *_a: R.ScoreAlignment(offset=9.0, scale=1.0, method="auto"))
    curve = PitchCurve(0.0, 100.0, np.full(500, 300.0), np.ones(500))
    w.doc.project.analysis = AnalysisResult(5.0, TempoMap.constant(120.0, 0.0), (), curve)
    made, gate = hold("악보 자동 정렬")
    c.auto_align()
    qtbot.waitUntil(made.is_set, timeout=10_000)
    mine = replace(ref.alignment, offset=0.25, method="manual")
    w.doc.set_reference(ref.with_alignment(mine), "손으로 맞춤")
    gate.set()
    qtbot.waitUntil(lambda: w.runner.active_count == 0, timeout=20_000)
    qtbot.wait(50)
    assert w.doc.project.reference.alignment.offset == 0.25 and "그대로 둡니다" in w.statusBar().currentMessage()
