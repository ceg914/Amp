"""VOX Factory 창 (실험): 악보 저장과 받은 WAV 다듬기를 실제 작업 스레드로. 소리는 합성한 것이다."""

import json

import numpy as np
import soundfile as sf
from PySide6.QtWidgets import QFileDialog

from amp.app.vox_wav_dialog import VoxWavDialog
from amp.core.model import AnalysisResult, PitchCurve
from amp.core.tempo import TempoMap
from amp.export import vox_align as A
from tests.test_vox_wav import SONG, SR, TOTAL, curve_of, voice


def opened(qtbot, w, song):
    w.create_project_from_audio(song, None, "copy")
    qtbot.waitUntil(lambda: w.session.audio is not None, timeout=20_000)
    r = curve_of().analysis
    w.doc.set_analysis(AnalysisResult(TOTAL, TempoMap.constant(120), r.notes, pitch_curve=PitchCurve(0.0, 100.0, r.pitch_curve.f0_hz, r.pitch_curve.confidence)))
    w.exporter.act_vox.trigger()
    return w.exporter.vox


def answer(monkeypatch, path):
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(path), ""))


def test_menu_makes_a_lowered_score_and_polishes_the_wav(qtbot, window, song, tmp_path, monkeypatch):
    w = window
    dlg = opened(qtbot, w, song)
    assert isinstance(dlg, VoxWavDialog) and w.exporter.act_vox in w.menu_export.actions() and "실험" in w.exporter.act_vox.text()
    assert dlg.lower.value() == 1 and "C5(72)" in dlg.lower_hint.text()  # 가장 높은 음이 72
    assert not dlg.run_button.isEnabled()
    dlg.lower.setValue(4)
    path = w.session.folder.paths.exports / "vox_score_-4.ufdata"
    answer(monkeypatch, path)
    dlg.make.click()
    qtbot.waitUntil(lambda: path.exists() and dlg._handle is None, timeout=20_000)
    assert dlg.score.text() == str(path) and "저장했습니다" in dlg.state.text()
    keys = [n["key"] for n in json.loads(path.read_text(encoding="utf-8"))["project"]["tracks"][0]["notes"]]
    assert keys == [k - 4 for *_t, k in SONG]
    score = A.read_score(path)
    wav, out = tmp_path / "받은 소리.wav", tmp_path / "결과"
    sf.write(wav, voice([(n.start, n.end, n.pitch) for n in score], TOTAL + 3), SR)
    dlg.wav.setText(str(wav))
    assert dlg.run_button.isEnabled()
    answer(monkeypatch, out)
    before = w.doc.revision
    dlg.run_button.click()
    assert dlg.close_button.text() == "취소" and not dlg.make.isEnabled()
    qtbot.waitUntil(lambda: dlg._handle is None, timeout=60_000)
    assert dlg.report is not None and dlg.report.up == 4, dlg.state.text()
    assert (tmp_path / "결과.wav").exists() and "+4반음 되돌림" in dlg.state.text() and dlg.open_folder.isEnabled()
    assert w.doc.revision == before and w.errors == []
    dlg.reject()
    qtbot.waitUntil(lambda: w.exporter.vox is None, timeout=5000)
    w.exporter.act_vox.trigger()  # VOX에 다녀와 다시 열어도 악보를 다시 고르지 않는다
    assert w.exporter.vox.score.text() == str(path)


def test_failures_and_cancel_leave_no_file(qtbot, window, song, tmp_path, monkeypatch):
    w = window
    dlg = opened(qtbot, w, song)
    out = tmp_path / "결과.wav"
    answer(monkeypatch, out)
    dlg.wav.setText(str(tmp_path / "없음.wav"))
    dlg.score.setText(str(tmp_path / "없음.ufdata"))
    dlg.run_button.click()
    assert "찾을 수 없습니다" in dlg.state.text() and dlg._handle is None
    bad = tmp_path / "틀린.ufdata"
    bad.write_text("{}", encoding="utf-8")
    wav = tmp_path / "받은.wav"
    sf.write(wav, np.zeros(SR), SR)
    dlg.wav.setText(str(wav))
    dlg.score.setText(str(bad))
    dlg.run_button.click()
    qtbot.waitUntil(lambda: dlg._handle is None, timeout=20_000)
    assert "다듬지 못했습니다" in dlg.state.text() and dlg.run_button.isEnabled()
    good = w.session.folder.paths.exports / "vox_score.ufdata"
    answer(monkeypatch, good)
    dlg.lower.setValue(0)
    dlg.make.click()
    qtbot.waitUntil(lambda: good.exists() and dlg._handle is None, timeout=20_000)
    sf.write(wav, voice([(n.start, n.end, n.pitch) for n in A.read_score(good)], TOTAL + 3), SR)
    answer(monkeypatch, out)
    dlg.run_button.click()
    h = dlg._handle
    with qtbot.waitSignal(h.ended, timeout=60_000):
        dlg.close_button.click()
    assert not out.exists() and w.errors == []


def test_another_project_is_not_mixed_in(qtbot, window, song):
    w = window
    dlg = opened(qtbot, w, song)
    dlg.home = None  # 창을 띄운 채 다른 프로젝트를 연 것과 같다: 지금 폴더가 창을 연 때의 폴더가 아니다
    dlg.make.click()
    assert "다른 프로젝트" in dlg.state.text() and dlg._handle is None


def test_without_a_project_the_menu_only_says_so(window):
    window.exporter.act_vox.trigger()
    assert window.exporter.vox is None and "프로젝트를 먼저" in window.statusBar().currentMessage()


def test_score_without_notes_cannot_be_made(qtbot, window, song):
    w = window
    w.create_project_from_audio(song, None, "copy")
    qtbot.waitUntil(lambda: w.session.audio is not None, timeout=20_000)
    w.exporter.act_vox.trigger()
    assert not w.exporter.vox.make.isEnabled() and "음표가 없습니다" in w.exporter.vox.lower_hint.text()
