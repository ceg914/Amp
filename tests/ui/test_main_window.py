"""메인 창 통합 시험: 프로젝트 생성·저장·재열기·복구·분석·트랙·내보내기·동기화 (STEP 1·2·SONATLAS 회귀)."""

import json
import os

import pytest
from PySide6.QtWidgets import QMessageBox

from amp.app import dialogs
from amp.app.autosave import AutosaveManager
from amp.app.main_window import MainWindow
from amp.core.model import AudioRef, Project, Score
from amp.engine.settings import AnalysisSettings
from amp.engine.transcription import NOTES_VERSION, TranscriptionPipeline
from amp.storage.project_file import save_project
from amp.devtools.synth import SR
from tests.conftest import note


def create(qtbot, w, path, mode="copy"):
    w.create_project_from_audio(path, None, mode)
    qtbot.waitUntil(lambda: w.session.audio is not None, timeout=20_000)
    return w.session.folder


def test_create_project_and_sample_analysis(qtbot, window, mp3_file):
    folder = create(qtbot, window, mp3_file)
    assert (folder.root / "original.mp3").is_file() and (folder.root / "project.json").is_file()
    assert window.windowTitle().startswith(folder.name)
    window.run_sample_analysis()
    qtbot.waitUntil(lambda: window.doc.project.analysis is not None and not window.session.busy, timeout=10_000)
    assert len(window.view.roll.items_by_id) == len(window.doc.score) > 0
    assert "샘플" in window.analysis_label.text()
    assert window.tracks.rows["original"].property("available")
    assert not window.tracks.rows["vocals"].property("available")  # 분리 전


def test_broken_audio_is_reported(qtbot, window, tmp_path):
    bad = tmp_path / "bad.mp3"
    bad.write_bytes(b"nope" * 100)
    window.create_project_from_audio(str(bad), None, "copy")
    qtbot.waitUntil(lambda: bool(window.errors), timeout=10_000)
    assert any("오디오를 읽지 못했습니다" in e for e in window.errors)
    assert window.session.audio is None
    assert bad.read_bytes() == b"nope" * 100  # 원본은 그대로


def test_save_close_and_reopen(qtbot, make_window, song):
    w = make_window("a")
    folder = create(qtbot, w, song)
    w.doc.add_note(0.5, 1.0, 64)
    w.seek(1.5)
    w.player.set_track_state("original", gain=0.7)
    assert w.save() and not w.doc.is_dirty
    root = str(folder.root)
    w.close()
    w2 = make_window("b")
    assert w2.open_project(os.path.join(root, "project.json"))
    qtbot.waitUntil(lambda: w2.session.audio is not None, timeout=20_000)
    assert [(n.start, n.pitch) for n in w2.doc.score.notes()] == [(0.5, 64)]
    assert not w2.doc.is_dirty
    assert w2.current_time() == pytest.approx(1.5, abs=0.01)
    assert w2.player.track_state("original")["gain"] == pytest.approx(0.7)


def test_same_project_cannot_open_twice(qtbot, make_window, song):
    w = make_window("a")
    folder = create(qtbot, w, song)
    w2 = make_window("b")
    assert not w2.open_project(str(folder.root))  # 동시에 두 창에서 같은 프로젝트를 고치지 못하게 잠근다
    assert any("이미 열려 있습니다" in e and "다른 창" in e for e in w2.errors)


def test_split_at_playhead_merge_and_bpm(qtbot, window, song):
    create(qtbot, window, song)
    nid = window.doc.add_note(0.2, 1.2, 60)
    window.view.roll.select_ids([nid])
    window.seek(0.7)
    window.split_selected_at_playhead()
    assert len(window.doc.score) == 2
    window.select_all()
    window.merge_selected()
    assert len(window.doc.score) == 1
    window.bpm_spin.setValue(90)
    assert window.doc.score.tempo.initial_bpm == 90
    window.doc.undo_stack.undo()
    assert window.bpm_spin.value() == 120
    window.beat_offset.setValue(0.25)
    assert window.doc.score.tempo.first_beat_time == pytest.approx(0.25)


def test_recovery_after_crash(qtbot, make_window, song):
    w = make_window("a")
    folder = create(qtbot, w, song)
    w.doc.add_note(0.5, 1.0, 64)
    assert w.autosave.save_now()
    # 비정상 종료 흉내: 정상 종료 절차(close) 없이 잠금만 풀린다 (프로세스가 죽은 것과 같음)
    w.autosave._timer.stop()
    w.autosave._lock.unlock()
    w.session.close()
    recovery_dir = w.autosave.directory
    other = MainWindow(recovery_dir=recovery_dir, autosave_interval_ms=3_600_000,
                       projects_root=str(folder.root.parent))
    other.errors = []
    qtbot.addWidget(other)
    other.check_recovery()
    assert other.session.folder is not None and other.session.folder.root == folder.root
    assert [n.pitch for n in other.doc.score.notes()] == [64]
    assert other.doc.is_dirty
    assert AutosaveManager.find_orphans(recovery_dir) == []
    other.doc.mark_saved("")
    other.close()


class IdentityPipeline(TranscriptionPipeline):
    """실제 작업 프로세스를 쓰되 분리 모델만 시험용(_identity)으로 바꾼다 (htdemucs 없이 트랙 경로 시험)."""

    def __init__(self, *a, **k):
        super().__init__(*a, separation_model="_identity", **k)


def test_analysis_builds_stem_waveforms_off_the_ui_thread(qtbot, window, song, monkeypatch):
    """사용자 Windows 로그: 분석 실행 직후 화면이 0.65~1.05초 멈춤. 스템 파형 요약을 화면 스레드에서 만들던 것이 원인
    (5분 곡 스템 둘에 약 0.7초). 이제 분석 작업 스레드에서 만든다."""
    import threading

    from amp.audio.peaks import WaveformPeaks

    monkeypatch.setattr("amp.app.session.TranscriptionPipeline", IdentityPipeline)
    folder = create(qtbot, window, song)
    qtbot.waitUntil(lambda: not window.session.busy, timeout=20_000)
    built_on = []
    real = WaveformPeaks.build.__func__

    def spy(cls, samples, sr, *a, **k):
        built_on.append(threading.current_thread() is threading.main_thread())
        return real(cls, samples, sr, *a, **k)

    monkeypatch.setattr(WaveformPeaks, "build", classmethod(spy))
    window.run_analysis()
    qtbot.waitUntil(lambda: window.doc.project.analysis is not None and not window.session.busy, timeout=120_000)
    qtbot.waitUntil(lambda: "vocals" in window.session.peaks and "instrumental" in window.session.peaks, timeout=20_000)
    assert built_on and not any(built_on)  # 파형은 모두 작업 스레드에서
    assert folder.paths.stems.is_dir()


def test_no_vocal_ranges_apply_to_vocal_track_playback_and_export(qtbot, window, song, monkeypatch, tmp_path):
    """보컬 없는 구간을 보컬 트랙에도 적용: 재생·내보내기용 보컬은 비우고 그 소리는 반주에 더한다. stems/ 파일은 그대로."""
    import hashlib

    import numpy as np
    import soundfile as sf

    from amp.audio.mask import FADE_S
    from amp.project.export import ExportOptions

    monkeypatch.setattr("amp.app.session.TranscriptionPipeline", IdentityPipeline)
    folder = create(qtbot, window, song)
    window.run_analysis()
    qtbot.waitUntil(lambda: window.doc.project.analysis is not None and not window.session.busy, timeout=120_000)
    qtbot.waitUntil(lambda: "vocals" in window.session.stems, timeout=20_000)
    s = window.session
    raw_v = s.raw_stems["vocals"].samples.copy()
    total = raw_v + s.raw_stems["instrumental"].samples
    disk = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.paths.stems.glob("*.wav")}
    window.inspector.analysis.set_no_vocal_ranges([(1.0, 2.0)])
    qtbot.waitUntil(lambda: s._applied_mask == ((1.0, 2.0),), timeout=10_000)
    sr = s.stems["vocals"].sample_rate
    a, b = int((1.0 + FADE_S) * sr), int((2.0 - FADE_S) * sr)
    v = s.track_audio("vocals").samples
    assert np.all(v[a:b] == 0) and np.array_equal(v[: int(sr * 0.99)], raw_v[: int(sr * 0.99)])
    assert np.allclose(v + s.track_audio("instrumental").samples, total, atol=1e-6)
    assert window.player.tracks["vocals"] is s.stems["vocals"]  # 재생도 비운 보컬
    assert np.array_equal(s.raw_stems["vocals"].samples, raw_v)
    # 내보내기 (WAV)
    out = tmp_path / "v.wav"
    h = s.export([("vocals", str(out))], ExportOptions("wav", wav_subtype="FLOAT"))
    qtbot.waitSignal(h.ended, timeout=30_000)
    qtbot.waitUntil(out.exists, timeout=10_000)
    y, _ = sf.read(out, always_2d=True)
    assert np.abs(y[a:b]).max() == 0 and np.abs(y[int(2.1 * sr):int(2.9 * sr)]).max() > 0
    # 분리 결과 파일은 바꾸지 않는다
    assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.paths.stems.glob("*.wav")} == disk
    # 끄면 분리 결과 그대로
    window.inspector.analysis.mute_no_vocal.setChecked(False)
    qtbot.waitUntil(lambda: s._applied_mask == (), timeout=10_000)
    assert np.array_equal(s.track_audio("vocals").samples, raw_v)
    assert window.errors == []


def test_analysis_tracks_export_and_edit_protection(qtbot, window, song, monkeypatch):
    monkeypatch.setattr("amp.app.session.TranscriptionPipeline", IdentityPipeline)
    folder = create(qtbot, window, song)
    window.run_analysis()
    qtbot.waitUntil(lambda: window.doc.project.analysis is not None and not window.session.busy, timeout=120_000)
    qtbot.waitUntil(lambda: "vocals" in window.player.tracks, timeout=20_000)
    assert [n.pitch for n in window.doc.score.notes()] == [64, 67, 69]
    assert window.tracks.rows["vocals"].property("available")
    # 트랙 솔로·음소거
    window.tracks.rows["vocals"].solo.setChecked(True)
    window.tracks.rows["original"].mute.setChecked(True)
    assert window.player.track_state("vocals")["solo"] and window.player.track_state("original")["mute"]
    # 내보내기 (분리를 다시 하지 않고 stems/ 결과를 형식만 바꿔 저장)
    from amp.project.export import ExportOptions

    jobs = [("vocals", str(folder.paths.exports / "v.mp3")), ("instrumental", str(folder.paths.exports / "i.wav"))]
    h = window.session.export(jobs, ExportOptions("mp3", mp3_bitrate=192))
    qtbot.waitSignal(h.ended, timeout=30_000)
    qtbot.waitUntil(lambda: (folder.paths.exports / "i.wav").exists(), timeout=10_000)
    assert (folder.paths.exports / "v.mp3").stat().st_size > 0
    # 편집 후 음표만 다시 검출 → 편집 보존 (수정 유지하며 적용)
    first = window.doc.score.notes()[0].id
    window.doc.move_notes([first], 0.0, 2)
    monkeypatch.setattr(dialogs.ReanalysisDialog, "exec", lambda self: (setattr(self, "mode", "keep_edits"), 1)[1])
    window.inspector.analysis.set_settings(AnalysisSettings.for_sensitivity("simple"))
    window.redetect_notes()
    qtbot.waitUntil(lambda: not window.session.busy, timeout=20_000)
    qtbot.wait(50)
    pitches = [n.pitch for n in window.doc.score.notes()]
    assert 66 in pitches  # 사용자가 올린 음표가 남아 있다
    window.doc.undo_stack.undo()  # 재분석 반영도 실행 취소된다
    assert 66 in [n.pitch for n in window.doc.score.notes()]


def test_legacy_ampproj_is_migrated(qtbot, window, song, tmp_path):
    p = Project(audio=AudioRef(song, "fp", 5.0, SR, 2), score=Score(notes=[note("a", 0.5, 1.0, 62)]))
    old = tmp_path / "예전.ampproj"
    save_project(p, str(old))
    before = old.read_bytes()
    assert window.open_project(str(old))
    qtbot.waitUntil(lambda: window.session.audio is not None, timeout=20_000)
    assert [n.pitch for n in window.doc.score.notes()] == [62]
    assert old.read_bytes() == before
    assert any(f.name.endswith("예전.ampproj") for f in window.session.folder.paths.backup.iterdir())


def test_timeline_sync_between_views(qtbot, window, song):
    """요구 테스트 5: 파형·눈금자·피아노 롤·재생 커서가 같은 시간축을 쓴다."""
    create(qtbot, window, song)
    window.view.zoom_time(3.0, 2.0)
    window.view.horizontalScrollBar().setValue(int(window.view.mapper.time_to_x(1.0)))
    qtbot.wait(20)
    t = 2.345
    x_roll = window.view.mapper.time_to_x(t) - window.view.horizontalScrollBar().value()
    assert window.timeline.time_to_x(t) == pytest.approx(x_roll, abs=1.0)
    assert window.view.mapToScene(int(x_roll), 0).x() == pytest.approx(window.view.mapper.time_to_x(t), abs=1.5)
    window.seek(t)
    assert window.view.roll.playhead.pos().x() == pytest.approx(window.view.mapper.time_to_x(t), abs=0.5)
    window._show_track_waveform("original")
    assert window.current_time() == pytest.approx(t, abs=0.01)  # 트랙 표시를 바꿔도 위치 유지


def test_copied_open_project_opens_in_second_window(qtbot, make_window, song, tmp_path):
    """열려 있는 프로젝트 폴더를 탐색기로 복사한 상황: 복사본은 다른 창에서 독립적으로 열린다."""
    import shutil

    w = make_window("a")
    folder = create(qtbot, w, song)
    w.doc.add_note(0.5, 1.0, 64)
    assert w.save()
    copy_root = tmp_path / "복사본" / folder.root.name
    shutil.copytree(folder.root, copy_root)
    w2 = make_window("b")
    assert w2.open_project(str(copy_root / "project.json"))
    assert w2.session.folder.meta.id != w.session.folder.meta.id
    assert [n.pitch for n in w2.doc.score.notes()] == [64]
    w3 = make_window("c")
    assert not w3.open_project(str(folder.root))  # 원본은 여전히 보호된다


def test_analysis_runs_are_recorded_and_compared(qtbot, window, song, monkeypatch):
    """STEP 2.5: 성공한 분석만 analysis/runs/에 남고, 최근 두 실행 비교 보고서가 만들어진다."""
    from amp.project import runs

    monkeypatch.setattr("amp.app.session.TranscriptionPipeline", IdentityPipeline)
    folder = create(qtbot, window, song)
    window.run_analysis()
    qtbot.waitUntil(lambda: window.doc.project.analysis is not None and not window.session.busy, timeout=120_000)
    first = window.doc.score.notes()[0].id
    window.doc.move_notes([first], 0.0, 2)  # 사용자 편집
    monkeypatch.setattr(dialogs.ReanalysisDialog, "exec", lambda self: (setattr(self, "mode", "keep_edits"), 1)[1])
    window.redetect_notes()
    qtbot.waitUntil(lambda: not window.session.busy, timeout=20_000)
    qtbot.wait(50)

    records = runs.list_runs(folder.paths.analysis)
    assert [r.kind for r in records] == ["full", "redetect"]
    full, again = records
    assert {"pitch", "tempo", "notes", "total"} <= set(full.timings_s) and full.timings_s["total"] > 0
    assert full.models["pitch"]["name"] == "pyin" and full.models["notes"]["version"] == NOTES_VERSION
    assert [n["pitch"] for n in full.notes] == [64, 67, 69]
    assert all(0.0 <= n["confidence"] <= 1.0 for n in full.notes)
    assert again.score_summary["modified"] == 1  # 실행 시점 편집 현황은 개수만 기록
    assert 66 not in [n["pitch"] for n in again.notes]  # 기록은 자동 분석 결과만

    before = [(n.start, n.end, n.pitch) for n in window.doc.score.notes()]
    window.compare_recent_runs()
    reports = list((folder.paths.analysis / "reports").glob("compare-*.md"))
    assert len(reports) == 1 and "일치: 3개" in reports[0].read_text(encoding="utf-8")
    assert [(n.start, n.end, n.pitch) for n in window.doc.score.notes()] == before  # 비교는 악보를 바꾸지 않는다


def test_failed_analysis_is_not_recorded(qtbot, window, song, monkeypatch):
    from amp.core.errors import AnalysisError
    from amp.project import runs

    class Failing:
        def run(self, *a, **k):
            raise AnalysisError("시험용 실패")

    monkeypatch.setattr("amp.app.session.TranscriptionPipeline", Failing)
    folder = create(qtbot, window, song)
    window.run_analysis()
    qtbot.waitUntil(lambda: not window.session.busy and bool(window.errors), timeout=20_000)
    assert runs.list_runs(folder.paths.analysis) == []
    assert window.doc.project.analysis is None


def test_save_conflict_asks_before_overwriting(qtbot, window, song, monkeypatch):
    folder = create(qtbot, window, song)
    assert window.save()
    data = json.loads(folder.paths.project_json.read_text(encoding="utf-8"))
    data["name"] = "다른 곳에서 바꾼 이름"
    folder.paths.project_json.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    asked = []

    def answer(choice):
        return lambda *a, **k: (asked.append(a[1]), choice)[1]

    monkeypatch.setattr(QMessageBox, "question", answer(QMessageBox.StandardButton.No))
    assert window.save() is False and asked == ["저장 충돌"]
    assert json.loads(folder.paths.project_json.read_text(encoding="utf-8"))["name"] == "다른 곳에서 바꾼 이름"
    assert not window.errors
    monkeypatch.setattr(QMessageBox, "question", answer(QMessageBox.StandardButton.Yes))
    assert window.save() is True


def test_run_record_failure_does_not_block_analysis(qtbot, window, song, monkeypatch):
    """실제 곡에서 발견: 실행 기록 저장이 예외를 내자 분석 결과가 반영되지 않았다."""
    def broken(*a, **k):
        raise ValueError("Out of range float values are not JSON compliant: nan")

    monkeypatch.setattr("amp.app.session.TranscriptionPipeline", IdentityPipeline)
    monkeypatch.setattr("amp.project.runs.save_run", broken)
    create(qtbot, window, song)
    window.run_analysis()
    qtbot.waitUntil(lambda: window.doc.project.analysis is not None and not window.session.busy, timeout=120_000)
    assert [n.pitch for n in window.doc.score.notes()] == [64, 67, 69]
    assert window.save()


def test_no_vocal_range_removes_auto_notes_keeps_edits_and_is_saved(qtbot, make_window, song, monkeypatch):
    """보컬 없는 구간: 지정하면 음표를 다시 검출해 그 구간의 자동 음표를 없애고, 사용자가 고친 음표는 남긴다."""
    monkeypatch.setattr("amp.app.session.TranscriptionPipeline", IdentityPipeline)
    monkeypatch.setattr(dialogs.ReanalysisDialog, "exec", lambda self: (setattr(self, "mode", "keep_edits"), 1)[1])
    w = make_window("a")
    folder = create(qtbot, w, song)
    w.run_analysis()
    qtbot.waitUntil(lambda: w.doc.project.analysis is not None and not w.session.busy, timeout=120_000)
    first, second, third = w.doc.score.notes()  # 64(1.0~1.8), 67(1.9~2.7), 69(2.8~4.0)
    w.doc.move_notes([third.id], 0.0, 1)  # 사용자가 고친 음표 (70)
    w.mark_no_vocal(first.start - 0.05, first.end + 0.05)
    qtbot.waitUntil(lambda: not w.session.busy, timeout=20_000)
    qtbot.wait(50)
    assert w.inspector.analysis.settings().no_vocal_ranges and w.view.roll.no_vocal_ranges
    assert w.inspector.analysis.no_vocal_info.text().startswith("1개")
    w.mark_no_vocal(2.75, 4.1)  # 사용자가 고친 음표가 있는 곳도 지정
    qtbot.waitUntil(lambda: not w.session.busy, timeout=20_000)
    qtbot.wait(50)
    pitches = [n.pitch for n in w.doc.score.notes()]
    assert 64 not in pitches and 67 in pitches and 70 in pitches  # 자동 음표만 사라지고 고친 음표는 남는다
    assert w.doc.project.analysis.settings["no_vocal_ranges"]
    assert w.save()
    stored = json.loads(folder.paths.project_json.read_text(encoding="utf-8"))["analysis_settings"]["no_vocal_ranges"]
    assert len(stored) == 2
    assert w.settings.value("analysis/settings", {}).get("no_vocal_ranges", []) in ([], None) or \
        not AnalysisSettings.from_dict(w.settings.value("analysis/settings") or {}).no_vocal_ranges
    root = str(folder.root)
    w.doc.mark_saved(w.doc.file_path or "")
    w.close()
    w2 = make_window("b")
    assert w2.open_project(root)
    qtbot.waitUntil(lambda: w2.session.audio is not None, timeout=20_000)
    assert len(w2.inspector.analysis.settings().no_vocal_ranges) == 2 and len(w2.view.roll.no_vocal_ranges) == 2


def test_no_vocal_ranges_do_not_carry_over_to_another_project(qtbot, window, song, tmp_path):
    folder = create(qtbot, window, song)
    window.inspector.analysis.set_no_vocal_ranges([(0.0, 1.0)])
    assert window.save()
    other = tmp_path / "다른 곡.wav"
    import shutil

    shutil.copy(song, other)
    window.doc.mark_saved(window.doc.file_path or "")
    create(qtbot, window, str(other))
    qtbot.waitUntil(lambda: window.session.folder is not None and window.session.folder.root != folder.root, timeout=20_000)
    assert window.inspector.analysis.settings().no_vocal_ranges == ()
    assert window.view.roll.no_vocal_ranges == ()


def test_no_vocal_dialog_parses_and_rejects_bad_rows(qtbot, monkeypatch):
    from PySide6.QtWidgets import QTableWidgetItem

    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2]))
    dlg = dialogs.NoVocalRangesDialog([(0.0, 28.0)], duration=60.0, playhead=40.0)
    qtbot.addWidget(dlg)
    dlg._add()
    assert dlg.table.rowCount() == 2 and dlg.table.item(1, 0).text() == "0:40.00"
    dlg.accept()
    assert dlg.ranges() == ((0.0, 28.0), (40.0, 45.0))
    dlg.table.setItem(1, 1, QTableWidgetItem("0:39"))  # 끝이 시작보다 앞
    dlg.accept()
    assert shown and "끝" in shown[0]


def test_event_loop_stall_is_logged_with_running_task(qtbot, window, caplog):
    import time

    window._stall_clock.restart()
    time.sleep(0.7)  # 화면 스레드를 막음
    with caplog.at_level("WARNING"):
        window._check_stall()
    assert window.stalls and window.stalls[-1][0] >= 500 and window.stalls[-1][1] == "작업 없음"
    assert any("멈췄습니다" in r.message for r in caplog.records)
    window._stall_clock.restart()
    window._check_stall()  # 정상 간격이면 남기지 않는다
    assert len(window.stalls) == 1


def test_large_pitch_change_setting_shows_warning(qtbot, window):
    """사용자 실행 기록에서 '음높이 변화 기준'이 9반음이었다. 3반음을 넘기면 패널에 경고를 보인다."""
    panel = window.inspector.analysis
    panel.change.setValue(9.0)
    assert panel.change_warn.isVisibleTo(panel) and "9.0반음" in panel.change_warn.text()
    panel.change.setValue(1.0)
    assert not panel.change_warn.isVisibleTo(panel)
    assert "합쳐집니다" in panel.change.toolTip()


class CountingPipeline(IdentityPipeline):
    commands: list = []

    def _call(self, command, *a, **k):
        CountingPipeline.commands.append(command)
        return super()._call(command, *a, **k)


def test_import_external_stems_backs_up_and_reanalyses_without_separating(qtbot, window, song, monkeypatch, tmp_path):
    """외부 분리 결과 가져오기: 기존 분리 결과는 stems/models/<키>/에 그대로 남기고(덮어쓰지 않음), 트랙·파형을 바꾸고,
    재분석은 분리를 건너뛴다. 직접 고친 음표는 '수정 유지'로 남는다. 다른 곡 파일은 거부하고 기존 결과를 건드리지 않는다."""
    import hashlib

    import numpy as np
    import soundfile as sf

    CountingPipeline.commands = []
    monkeypatch.setattr("amp.app.session.TranscriptionPipeline", CountingPipeline)
    monkeypatch.setattr(dialogs.ReanalysisDialog, "exec", lambda self: (setattr(self, "mode", "keep_edits"), 1)[1])
    folder = create(qtbot, window, song)
    window.run_analysis()
    qtbot.waitUntil(lambda: window.doc.project.analysis is not None and not window.session.busy, timeout=120_000)
    qtbot.waitUntil(lambda: "vocals" in window.session.stems, timeout=20_000)
    assert CountingPipeline.commands.count("separate") == 1
    def stem_hashes():
        return {str(p.relative_to(folder.paths.stems)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in folder.paths.stems.rglob("*.wav")}

    old_hash = stem_hashes()
    assert len(old_hash) == 2 and all(k.startswith("models/identity-") for k in old_hash)
    first = window.doc.score.notes()[0].id
    window.doc.move_notes([first], 0.0, 2)  # 사용자 편집 (64 → 66)

    # 다른 곡 → 거부, stems/는 그대로
    y, sr = sf.read(song, dtype="float32", always_2d=True)
    other = np.random.default_rng(1).standard_normal(y.shape).astype(np.float32) * 0.1
    sf.write(tmp_path / "other.wav", other, sr)
    h = window.session.import_stems(str(tmp_path / "other.wav"))
    qtbot.waitSignal(h.ended, timeout=30_000)
    qtbot.waitUntil(lambda: window.errors != [], timeout=5_000)
    assert "맞지 않습니다" in window.errors[0]
    qtbot.waitUntil(lambda: not window.session.busy, timeout=5_000)  # 오류 알림 다음에 끝남 신호가 온다. 그 전에는 새 작업을 받지 않는다
    assert stem_hashes() == old_hash
    assert not list(folder.paths.stems.glob("models/external-*"))
    window.errors.clear()

    # 같은 곡의 보컬 (앞에 20ms 무음이 붙은 파일) → 맞춰서 가져온다
    vox = np.concatenate([np.zeros((int(0.02 * sr), 2), np.float32), y * 0.8])
    sf.write(tmp_path / "vox.wav", vox, sr, subtype="FLOAT")
    imported = []
    window.session.stemsImported.connect(imported.append)
    analyses_before = window.doc.project.analysis
    h = window.session.import_stems(str(tmp_path / "vox.wav"), None, "시험 도구")
    assert h is not None and window.session.busy
    qtbot.waitUntil(lambda: imported != [], timeout=30_000)
    rep = imported[0]
    assert rep.lag_ms == pytest.approx(-20.0, abs=0.05) and rep.instrumental == "original_minus_vocals"
    assert window.session.manifest.model == "external"
    v = window.session.raw_stems["vocals"].samples
    assert np.allclose(v, y * 0.8, atol=2 ** -21)
    assert np.allclose(window.session.raw_stems["instrumental"].samples, y * 0.2, atol=2 ** -20)
    assert window.player.tracks["vocals"] is window.session.stems["vocals"]
    assert "가져옴: 시험 도구" in window.tracks.rows["vocals"].toolTip() + window.tracks.rows["vocals"].info.text()
    now = stem_hashes()
    assert {k: v for k, v in now.items() if k in old_hash} == old_hash  # 앞 분리 결과는 그대로
    assert sum(k.startswith("models/external-") for k in now) == 2

    # 가져온 뒤 '다시 분석할까요?' → 예 (conftest가 예로 답한다) → 분리 없이 피치부터
    qtbot.waitUntil(lambda: window.doc.project.analysis is not analyses_before and not window.session.busy,
                    timeout=120_000)
    assert CountingPipeline.commands.count("separate") == 1  # 처음 한 번뿐
    assert window.doc.project.analysis.models["separation"].name == "external"
    pitches = sorted(n.pitch for n in window.doc.score.notes())
    assert pitches == [66, 67, 69]  # 고친 음표 유지
    assert window.errors == []

    # 다시 분리해도 가져온 결과는 그대로 남는다 (같은 모델·설정 결과만 새로 바뀜)
    imported_files = {k: v for k, v in stem_hashes().items() if k.startswith("models/external-")}
    window.reseparate()
    qtbot.waitUntil(lambda: CountingPipeline.commands.count("separate") == 2 and not window.session.busy,
                    timeout=120_000)
    assert window.session.manifest.model == "_identity"
    assert {k: v for k, v in stem_hashes().items() if k.startswith("models/external-")} == imported_files


def test_stem_import_dialog_validates_files(qtbot, tmp_path):
    d = dialogs.StemImportDialog(str(tmp_path))
    qtbot.addWidget(d)
    d._accept()
    assert d.result() == 0 and "보컬 파일" in d.error.text()
    f = tmp_path / "v.wav"
    f.write_bytes(b"x")
    d.vocals.setText(str(f))
    d.instrumental.setText(str(f))
    d._accept()
    assert "같은 파일" in d.error.text()
    d.instrumental.setText(str(tmp_path / "없음.wav"))
    d._accept()
    assert "찾을 수 없습니다" in d.error.text()
    d.instrumental.setText("")
    d.tool.setText(" UVR ")
    d._accept()
    assert d.result() == 1 and d.values() == (str(f), None, "UVR")


def _tiny_roformer(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("librosa")
    from amp.engine.dsp import roformer as R

    torch.manual_seed(0)
    m = R.build_model(R.RoformerConfig(dim=16, depth=1, num_bands=16, heads=2, dim_head=8, mlp_expansion_factor=1,
                                       mask_estimator_depth=1, ff_mult=2))
    path = tmp_path / "tiny_roformer.ckpt"
    torch.save(m.state_dict(), str(path))
    return str(path)


def test_roformer_model_file_choice_check_and_analysis(qtbot, window, song, monkeypatch, tmp_path):
    """RoFormer: 모델 파일 행은 RoFormer를 골랐을 때만 보이고, 파일을 고르면 작업 프로세스에서 확인하고,
    파일 없이 분석하려 하면 먼저 고르게 하고, 고른 파일로 분리·분석한다(무작위 가중치 — 품질이 아니라 경로 시험)."""
    ckpt = _tiny_roformer(tmp_path)
    panel = window.inspector.analysis
    assert not panel._model_row.isVisibleTo(panel)
    panel.separation.setCurrentIndex(panel.separation.findData("mel_roformer"))
    assert panel._model_row.isVisibleTo(panel) and "고르지 않았습니다" in panel.model_file_info.text()
    folder = create(qtbot, window, song)

    # 파일 없이 분석 → 고르는 창이 뜨고, 취소하면 분석하지 않는다
    asked = []
    monkeypatch.setattr(dialogs.RoformerModelDialog, "exec", lambda self: (asked.append(1), 0)[1])
    window.run_analysis()
    assert asked == [1] and not window.session.busy and window.doc.project.analysis is None

    # 고르면 저장하고 작업 프로세스에서 확인한다
    def choose(self):
        self.checkpoint.setText(ckpt)
        return 1

    monkeypatch.setattr(dialogs.RoformerModelDialog, "exec", choose)
    assert window.choose_model_files()
    assert window.session.model_files == {"checkpoint": ckpt, "config": ""}
    assert window.settings.value("separation/roformer")["checkpoint"] == ckpt
    qtbot.waitUntil(lambda: "확인됨" in panel.model_file_info.text(), timeout=120_000)
    assert "대역 16개" in panel.model_file_info.text()

    # 분석: 실제 작업 프로세스에서 RoFormer로 분리
    window.run_analysis()
    qtbot.waitUntil(lambda: window.doc.project.analysis is not None and not window.session.busy, timeout=300_000)
    assert window.errors == []
    m = window.session.manifest
    assert m.model == "mel_roformer" and m.model_info["checkpoint"] == "tiny_roformer.ckpt"
    assert m.model_info["checkpoint_identity"]["size"] == os.path.getsize(ckpt)
    assert window.doc.project.analysis.models["separation"].name == "mel_roformer"
    assert "RoFormer (tiny_roformer.ckpt)" in window.tracks.rows["vocals"].info.text()
    assert (folder.paths.stems / m.files["vocals"]["path"]).is_file()
    assert m.files["vocals"]["path"].startswith("models/mel_roformer-")  # 모델별 폴더


def test_roformer_bad_model_file_shows_reason(qtbot, window, tmp_path):
    pytest.importorskip("torch")
    bad = tmp_path / "bad.ckpt"
    bad.write_bytes(b"not a checkpoint")
    window._set_model_files({"checkpoint": str(bad), "config": ""}, "확인 중…")
    window._check_model_files(window.session.model_files)
    panel = window.inspector.analysis
    qtbot.waitUntil(lambda: panel.model_file_info.text().count("⚠") == 1, timeout=120_000)
    assert "읽지 못했습니다" in panel.model_file_info.text()
    assert window.errors and "읽지 못했습니다" in window.errors[0]


def test_addons_menu_only_in_setup_install(qtbot, window, monkeypatch):
    """추가 기능 설치 메뉴: 저장소 판에는 숨기고, Setup 판에서는 물어본 뒤 SONATLAS.exe --addons를 띄운다."""
    from amp.app import main_window as M

    assert not window.act_addons.isVisible()
    started = []
    monkeypatch.setattr(M, "install_launcher", lambda: "C:/SONATLAS/SONATLAS.exe")
    monkeypatch.setattr(M.QProcess, "startDetached", lambda exe, args: started.append((exe, args)) or (True, 1))
    monkeypatch.setattr(M.QMessageBox, "question", lambda *a, **k: M.QMessageBox.StandardButton.No)
    window.open_addons()
    assert started == []
    monkeypatch.setattr(M.QMessageBox, "question", lambda *a, **k: M.QMessageBox.StandardButton.Yes)
    window.open_addons()
    assert started == [("C:/SONATLAS/SONATLAS.exe", ["--addons"])] and window.errors == []
    monkeypatch.setattr(M, "install_launcher", lambda: None)
    window.open_addons()
    assert len(started) == 1 and window.errors  # 실행 파일이 없으면 알린다
    window.errors.clear()


def test_open_and_close_without_changes_writes_nothing(qtbot, make_window, song):
    """v0.7.4.1 (명세 8장): 열어 보기만 한 프로젝트의 파일은 그대로다. 재생 위치를 옮기면 그때는 기억한다."""
    w = make_window("a")
    folder = create(qtbot, w, song)
    w.doc.add_note(0.5, 1.0, 64)
    w.seek(1.0)
    assert w.save()
    root = folder.root
    w.close()

    def files():
        return {str(p.relative_to(root)): (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}

    def reopen(name):
        win = make_window(name)
        assert win.open_project(str(root / "project.json"))
        return win

    before = files()
    w2 = reopen("b")
    qtbot.waitUntil(lambda: w2._opened is not None, timeout=20_000)
    w2.harmony.open_panel()  # 다른 탭을 봤다가 돌아와도 바꾼 것이 아니다
    w2._show_side_path(w2._opened[1]["right_panel"])
    w2.close()
    w3 = reopen("c")  # 소리를 다 읽기 전에 닫아도 저장된 배치를 처음 값으로 덮지 않는다
    w3.close()
    assert files() == before
    w4 = reopen("d")
    qtbot.waitUntil(lambda: w4._opened is not None, timeout=20_000)
    w4.seek(0.25)
    w4.close()
    changed = {k for k, v in files().items() if v != before.get(k)}
    assert changed == {"project.json", "project.json.bak"}
    w5 = reopen("e")
    qtbot.waitUntil(lambda: w5._opened is not None, timeout=20_000)
    assert w5.current_time() == pytest.approx(0.25, abs=0.01)
    assert [n.pitch for n in w5.doc.score.notes()] == [64]


def test_track_rows_sit_on_the_panel_color(qtbot):
    """트랙 줄 뒤의 스크롤 영역이 패널과 같은 색이다. 창 바탕색으로 칠해져 '원본·분리 트랙'부터 검은 상자로 보였다."""
    from amp.app.theme import stylesheet
    from amp.app.theme import tokens as T
    from amp.app.widgets.track_panel import TrackPanel

    tp = TrackPanel()
    qtbot.addWidget(tp)
    tp.setStyleSheet(stylesheet())
    tp.resize(260, 800)
    tp.show()
    holder = tp.rows["original"].parentWidget()
    assert holder.grab().toImage().pixelColor(holder.width() // 2, 2).name() == T.BG_PANEL.lower()


def test_a_long_windows_path_does_not_push_the_left_panel(window):
    """Windows 경로는 \\에서 줄이 바뀌지 않아 글이 패널보다 넓어졌고, 트랙 줄과 단추의 오른쪽이 잘렸다."""
    from PySide6.QtTest import QTest

    from amp.app.widgets.track_panel import breakable

    tp = window.tracks
    window.resize(1500, 900)
    window.show()
    window.splitter.setSizes([tp.minimumWidth(), 900, 380])
    path = "…\\somebody\\Documents\\MyMusicProjects\\노래제목하나둘셋"
    tp.project_info.setText(path + "\n원본: 프로젝트에 복사 · 노래.wav")
    tp.project_name.setText("빈칸_없이_아주_길게_지은_프로젝트이름입니다정말로길어요")
    tp.rows["vocals"].set_available(True, "아주긴파일이름을빈칸없이붙여쓴노래의보컬트랙.wav", "✓ 가져옴", "ok")
    QTest.qWait(50)
    for w in (tp.rows["original"], tp.mute_all, tp.open_folder):
        assert w.mapTo(tp, w.rect().topRight()).x() < tp.width() - 5
    assert path in tp.project_info.text() and "아주긴파일이름을" in tp.rows["vocals"].info.text()  # 읽으면 원래 글 그대로
    assert breakable("짧은 이름.wav") == "짧은 이름.wav" and "\u200b" in breakable(path) and breakable(path).replace("\u200b", "") == path
