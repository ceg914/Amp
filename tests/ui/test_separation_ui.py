"""v0.7.5 '음원 분리' 쪽: 모델 상태, 실행·취소·실패, 도는 중에 프로젝트 바꾸기·창 닫기·디스크 부족(T31), 결과·대응, 듣기(T29), WAV 내보내기(T30), 다시 채보와 반영(T33), 모델 없이 다시 열기(T32).

분리 결과는 손으로 만든 파형이다. 실제 모델은 돌리지 않는다. 실제 가중치로 도는 시험은 test_separation_real_ui.py에 따로 있다."""

import os
import threading
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QDialog, QMessageBox

from amp.app.harmony_dialogs import VoiceApplyDialog
from amp.app.widgets import separation_page as SPG
from amp.engine.harmony import edits as E
from amp.engine.harmony import revoice as RV
from amp.engine.harmony import vespa as V
from amp.engine.worker_client import WorkerError
from amp.export import separated_export as SX
from amp.project import separation_store as SS
from tests import separation_fixture as FX
from tests.ui.test_harmony_ui import hz, names, win  # noqa: F401

ROWS = [(0, [(1.0, 1.8, hz(64)), (1.9, 2.7, hz(65)), (2.8, 3.6, hz(67))]), (2, [(1.0, 1.8, hz(72)), (1.9, 2.7, hz(74)), (2.8, 3.6, hz(76))])]
DOUBTS = [{"kind": "link", "start": 1.8, "end": 1.95, "slots": [0, 2], "text": "두 성부가 뒤바뀌었을 수 있습니다"}]


def tones(sr, n, offset, rows=ROWS, amp=0.2):
    y = np.zeros((V.SLOTS, n), np.float32)
    t = (offset + np.arange(n)) / sr
    for slot, spans in rows:
        for a, b, f in spans:
            m = (t >= a) & (t < b)
            y[slot, m] = amp * np.sin(2 * np.pi * f * t[m]) + 0.3 * amp * np.sin(4 * np.pi * f * t[m])
    return y


def add(w, start=0.8, end=4.0, **kw):
    sr = w.session.audio.sample_rate
    a, b = round(start * sr), round(end * sr)
    src = w.session.pitch_source()
    args = dict(waves=tones(sr, b - a, a), sr=sr, offset=a, rows=ROWS, sounding=(0, 2), doubts=DOUBTS, input_id=src["input_id"], input_kind=src["kind"])
    s = FX.make(w.session.folder.paths.harmony, **{**args, **kw})
    return s


def settle(qtbot, w):
    qtbot.waitUntil(lambda: not w.session.busy and w.runner.active_count == 0, timeout=20_000)


@pytest.fixture
def sep(qtbot, win):  # noqa: F811
    s = add(win)
    win.harmony.sep.reload()
    win.harmony.show_page(win.harmony.sep.page)
    qtbot.waitUntil(lambda: bool(win.harmony.sep._waves.get(s.sid)), timeout=10_000)
    return win


def ready(monkeypatch, w, on=True):
    monkeypatch.setattr(w.session, "model_status", lambda m: NS(name=m, reason="" if on else "없음", usable=on))
    w.harmony._refresh_models()


# --- 모델 상태와 실행 ------------------------------------------------------------------------------


def test_page_says_what_is_missing_and_does_not_run(qtbot, win, monkeypatch):  # noqa: F811
    w, c = win, win.harmony.sep
    p = c.page
    assert names(w.harmony.tabs)[-1] == "음원 분리"
    w.harmony._refresh_models()
    assert not p.run.isEnabled() and "PQ-STFT" in p.model_state.text() and "분리 헤드" in p.model_state.text() and "미연결" in p.model_state.text()
    st = {"m0tet": NS(name="M0TET", reason="", usable=True)}
    monkeypatch.setattr(w.session, "model_status", lambda m: st.get(m, NS(name=m, reason="폴더를 정하지 않았습니다", usable=False)))
    w.harmony._refresh_models()
    assert "linear는 화음 분석에 계속" in p.model_state.text() and not p.run.isEnabled()  # linear만 있으면 분리는 켜지 않는다
    calls = []
    monkeypatch.setattr(w.session, "run_separation", lambda *a, **k: calls.append(a))
    c.run()
    assert not calls and "연결되지 않아" in p.status.text()
    ready(monkeypatch, w)
    assert p.run.isEnabled() and "비상업" in p.model_state.text() and "합성 가이드가 아닙니다" in "".join(x.text() for x in p.findChildren(type(p.status)))


class Handle(QObject):
    progress, finished, failed, cancelled, ended = Signal(float, str), Signal(object), Signal(str, str), Signal(), Signal()

    def __init__(self):
        super().__init__()
        self.error_code, self.stopped = "", False

    def cancel(self):
        self.stopped = True


def test_run_cancel_fail_and_finish(qtbot, win, monkeypatch):  # noqa: F811
    w, c = win, win.harmony.sep
    p = c.page
    ready(monkeypatch, w)
    runs = []

    def start(a, b, device, force, rid, wanted):
        runs.append((a, b, device, force, rid, wanted, Handle()))
        return runs[-1][-1]

    monkeypatch.setattr(w.session, "run_separation", start)
    p.use_region.click()
    assert p.span() == (0.8, 4.0) and "MB" in p.size.text()
    p.set_span(3.0, 3.0)
    p.run.click()
    assert not runs and p.status.text()
    p.set_span(0.8, 4.0)
    p.run.click()
    a, b, device, force, rid, wanted, h = runs[-1]
    assert (a, b, device, force, rid) == (0.8, 4.0, "auto", False, w.harmony.current().region_id) and wanted() and p.cancel.isEnabled()
    h.progress.emit(0.5, "성부를 나누는 중")
    assert "성부를 나누는 중 (50%)" in p.status.text()
    p.cancel.click()
    assert h.stopped
    h.cancelled.emit(), h.ended.emit()
    assert "취소했습니다" in p.status.text() and not p.cancel.isEnabled() and not c.items
    p.run.click()
    h = runs[-1][-1]
    h.error_code = "oom_gpu"
    h.failed.emit("GPU 메모리가 모자랍니다", "")
    h.ended.emit()
    box = c.failed_box
    assert "합성 가이드로 대신하지 않습니다" in p.status.text() and [x.text() for x in box.buttons() if "CPU" in x.text()] == ["CPU로 다시 분리"] and len(runs) == 2
    next(x for x in box.buttons() if "CPU" in x.text()).click()  # 고르기 전에는 다시 돌리지 않는다
    assert len(runs) == 3 and runs[-1][2] == "cpu"
    before = w.doc.project.harmony
    s = add(w)
    runs[-1][-1].finished.emit(s)
    runs[-1][-1].ended.emit()
    assert c.sep.sid == s.sid and "보관했습니다" in p.status.text() and w.doc.project.harmony is before  # 음표는 바뀌지 않는다
    w.harmony.remove_region(rid)
    assert not wanted()  # 분리하는 동안 구간을 지웠으면 결과를 올리지 않는다


def test_original_input_asks_first(qtbot, win, monkeypatch):  # noqa: F811
    w, c = win, win.harmony.sep
    ready(monkeypatch, w)
    monkeypatch.setattr(w.session, "pitch_source", lambda: {"path": "x", "kind": "original", "input_id": "", "label": "원본"})
    c.refresh()
    assert "아카펠라" in c.page.source_warning.text()
    runs, asked = [], []
    monkeypatch.setattr(w.session, "run_separation", lambda *a, **k: runs.append(a))
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: asked.append(a) or QMessageBox.StandardButton.No)
    c.page.set_span(0.8, 4.0)
    c.page.run.click()
    assert asked and not runs
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: asked.append(a) or QMessageBox.StandardButton.Yes)
    c.page.run.click()
    c.page.run.click()
    assert len(runs) == 2 and len(asked) == 2


# --- 결과·대응 -----------------------------------------------------------------------------------


def test_result_rows_show_mapping_activity_doubts_and_file_state(qtbot, sep):
    c, r = sep.harmony.sep, sep.harmony.current()
    p, s = c.page, c.sep
    a, b = r.voices[0].voice_id, r.voices[1].voice_id
    assert list(p.rows) == [0, 2] and c.mapping() == {0: b, 2: a}  # 번호가 아니라 음높이로 잇는다
    row = p.rows[0]
    assert "활성 3.2초" in row.info.text() and "의심 1곳" in row.info.text() and "정상" in row.info.text() and row.wave.env is not None and row.wave.doubts == ((1.8, 1.95),)
    assert "잔차" in p.info.text() and "자동 제안" in p.map_state.text() and "4번" in p.quiet.text() and p.doubts.rowCount() == 1
    p.doubts.selectRow(0)
    assert abs(sep.current_time() - 1.8) < 0.05
    row.wave.seekRequested.emit(2.5)
    assert abs(sep.current_time() - 2.5) < 0.05
    data = s.path(0).read_bytes()
    s.path(0).write_bytes(data[:-4] + b"\0\0\0\x3f")  # 크기가 같아도 내용이 다르면 알린다
    c._waves.clear()
    c.refresh()
    qtbot.waitUntil(lambda: isinstance((c._waves.get(s.sid) or {}).get(0), str), timeout=10_000)
    assert "깨짐" in p.rows[0].info.text() and "정상" in p.rows[2].info.text() and not p.revoice.isEnabled()


def test_changing_the_mapping_changes_names_colors_and_export_together(qtbot, sep):
    h, c = sep.harmony, sep.harmony.sep
    r, p = h.current(), c.page
    a = r.voices[0].voice_id
    c.export()
    dlg = c.export_dlg
    label = lambda slot: next(i.label for i in dlg.items if i.slot == slot)  # noqa: E731
    assert "슬롯 1 → Voice 02 → Voice_02_separated.wav" == label(0) and "Voice_01_separated.wav" in label(2)
    hashes = [x["sha256"] for x in c.sep.slots]
    c.set_mapping(0, a)
    assert c.mapping() == {0: a} and p.rows[0].bar.color.name().lower() == r.color(a).lower() and p.rows[2].voice.currentData() == ""
    assert "Voice_01_separated.wav" in label(0) and "이어 둔 성부 없음 → Voice_03_separated.wav" in label(2) and "직접 정한" in p.map_state.text()
    assert SS.read_map(c.sep)[r.region_id] == {"voices": {0: a}, "auto": False}
    c.reload(c.sep.sid)
    c._maps.clear()
    c.refresh()
    assert c.mapping() == {0: a}  # 다시 읽어도 직접 정한 대응을 자동 제안이 덮지 않는다
    assert [x["sha256"] for x in c.sep.slots] == hashes and c.sep.read(0) is not None
    dlg.reject()


def test_note_exchange_marks_only_notes_and_keeps_the_wav(qtbot, sep):
    h, c = sep.harmony, sep.harmony.sep
    r = h.current()
    before = {i: c.sep.path(i).read_bytes() for i in (0, 2)}
    assert not any(x.swapped.text() for x in c.page.rows.values())
    assert h.swap(r.voices[0].voice_id, r.voices[1].voice_id, 1.85, 2.75)
    c.notes_changed()
    assert all("음표만 교환됨: 다른 성부에서 온 음표 1개" in x.swapped.text() for x in c.page.rows.values())
    assert before == {i: c.sep.path(i).read_bytes() for i in (0, 2)}
    c.export()
    assert "교환하지 않은 분리 파형" in c.export_dlg.swapped.text()
    c.export_dlg.reject()
    h.space().stack.undo()
    c.notes_changed()
    assert not any(x.swapped.text() for x in c.page.rows.values())


def test_other_input_and_other_region_are_told_apart(qtbot, sep, monkeypatch):
    c = sep.harmony.sep
    assert c.page.stale.text() == ""
    monkeypatch.setattr(sep.session, "pitch_source", lambda: {"path": "x", "kind": "vocals", "input_id": "stems:new", "label": "보컬 (새로 분리)"})
    c.refresh()
    assert "보컬 (새로 분리)" in c.page.stale.text() and c.page.export.isEnabled()
    s2 = add(sep, 4.2, 4.9, rows=[(1, [(4.3, 4.8, 300.0)])], waves=None, frames=1000, sounding=(1,), doubts=())
    c.reload(s2.sid)
    assert c.sep.sid == s2.sid and c.region is None and c.mapping() == {} and "겹치지 않아" in c.page.map_state.text()
    assert [c.page.results.itemData(i) for i in range(2)][1] == s2.sid  # 지금 구간과 겹치는 결과가 먼저다


def test_removing_a_result_needs_a_yes(qtbot, sep, monkeypatch):
    c = sep.harmony.sep
    folder, project = c.sep.folder, sep.doc.project.harmony
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.No)
    c.page.remove.click()
    assert folder.exists()
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    c.page.remove.click()
    assert not folder.exists() and c.sep is None and sep.doc.project.harmony is project and not c.page.export.isEnabled()


# --- 듣기 (T29) ---------------------------------------------------------------------------------


def pick(p, mode):
    p.listen.setCurrentIndex(p.listen.findData(mode))


def heard(w, at=2.0, n=4000):
    """지금 트랙 상태로 재생기의 믹서가 내는 소리 (모노)."""
    from amp.audio.pcm import PcmMixer, SampleFormat

    tracks, sr = w.player.tracks, w.session.audio.sample_rate
    m = PcmMixer({k: v.samples for k, v in tracks.items()}, sr, sr, 1, SampleFormat.FLOAT32)
    m.set_states({k: w.player.track_state(k) for k in tracks})
    m.read_float(int(at * sr) - 4 * sr // 100, 4 * sr // 100)  # 음량 바꾸는 짧은 경사를 지나서
    return m.read_float(int(at * sr), n)[:, 0]


def test_listening_switches_only_gains_and_keeps_the_position(qtbot, sep):
    w, c = sep, sep.harmony.sep
    p, sr = c.page, sep.session.audio.sample_rate
    w.seek(2.0)
    pick(p, SPG.VOICES)
    qtbot.waitUntil(lambda: len(c.listen.track_names()) == 3, timeout=10_000)
    tracks = c.listen.track_names()
    assert abs(w.current_time() - 2.0) < 0.02 and all(t.startswith("separated:") for t in tracks) and not any(t.startswith("harmony:") for t in tracks)
    st = lambda k: w.player.track_state(c.listen._tracks[k])  # noqa: E731
    assert (st(0)["gain"], st(2)["gain"], st("mix")["gain"]) == (1.0, 1.0, 0.0) and st(0)["solo"]
    p.rows[0].solo.setChecked(True)
    assert (st(0)["gain"], st(2)["gain"]) == (1.0, 0.0)
    p.rows[0].solo.setChecked(False)
    p.rows[0].mute.setChecked(True)
    p.rows[2].gain.setValue(-6)
    assert st(0)["gain"] == 0.0 and abs(st(2)["gain"] - 10 ** (-6 / 20)) < 1e-9
    pick(p, SPG.SUM)  # 합산은 솔로·음소거·레벨을 쓰지 않는다
    assert (st(0)["gain"], st(2)["gain"], st("mix")["gain"]) == (1.0, 1.0, 0.0) and c.listen.track_names() == tracks
    pick(p, SPG.INPUT)
    assert (st(0)["gain"], st(2)["gain"], st("mix")["gain"]) == (0.0, 0.0, 1.0) and c.listen.track_names() == tracks and abs(w.current_time() - 2.0) < 0.02
    k = int(2.0 * sr) - c.sep.offset
    mix = heard(w)
    assert np.allclose(mix, c.sep.read_mix()[k:k + 4000], atol=1e-3)  # 원곡 없이 분리에 쓴 보컬만 들린다
    pick(p, SPG.SUM)
    assert np.allclose(heard(w), mix, atol=1e-3)
    audio = {k: w.player.tracks[n].samples[:, 0] for k, n in c.listen._tracks.items()}
    a = c.sep.offset
    assert np.array_equal(audio[0][a:a + c.sep.frames], c.sep.read(0)) and not audio[0][:a].any() and not audio[0][a + c.sep.frames:].any()
    assert np.allclose(audio[0] + audio[2], audio["mix"], atol=1e-6) and len(audio[0]) == w.session.audio.frames and sr
    p.loop.click()
    assert w.player.loop_region == (c.sep.start, c.sep.end)
    w.player.stop()
    pick(p, SPG.OFF)
    assert c.listen.track_names() == [] and not any(t.startswith("separated:") for t in w.player.tracks)


def test_level_matching_is_for_listening_only(qtbot, sep, tmp_path):
    c = sep.harmony.sep
    p = c.page
    pick(p, SPG.VOICES)
    qtbot.waitUntil(lambda: len(c.listen.track_names()) == 3, timeout=10_000)
    x = c.sep.slots[0]
    x.update(rms_db=-30.0, peak=0.05)
    p.level.setChecked(True)
    assert abs(sep.player.track_state(c.listen._tracks[0])["gain"] - 10 ** (10 / 20)) < 1e-9  # 입력 −20dB에 맞춘다
    p.rows[0].gain.setValue(-12)
    SX.export(c.sep, [i for i in c.export_items() if i.slot == 0], tmp_path / "o")
    y = sf.read(tmp_path / "o" / c.export_items()[1].file, dtype="float32")[0]
    assert np.array_equal(y, c.sep.read(0))  # 듣는 크기는 파일에 들어가지 않는다
    pick(p, SPG.SUM)
    assert sep.player.track_state(c.listen._tracks[0])["gain"] == 1.0


def test_unreadable_file_falls_back_to_the_song_not_to_the_guide(qtbot, sep):
    c = sep.harmony.sep
    c.sep.path(0).unlink()
    pick(c.page, SPG.VOICES)
    qtbot.waitUntil(lambda: "재생하지 못했습니다" in c.page.listen_status.text(), timeout=10_000)
    assert c.page.listen.currentData() == SPG.OFF and c.listen.track_names() == [] and not sep.harmony.guide.on


def test_place_keeps_the_song_position_when_rates_differ():
    from amp.app.separation_listen import place

    y = np.zeros(48000, np.float32)
    y[24000] = 1.0
    out = place(y, 48000, 96000, 44100 * 5, 44100)
    assert int(np.argmax(out)) == round(2.5 * 44100) and len(out) == 44100 * 5


# --- 내보내기 (T30) ------------------------------------------------------------------------------


def test_export_dialog_checks_first_and_reports_what_it_reread(qtbot, sep, tmp_path):
    c = sep.harmony.sep
    c.page.rows[0].save.click()
    dlg = c.export_dlg
    assert [i.slot for i in dlg.chosen()] == [0] and os.sep.join(("exports", "separated")) in dlg.folder.text() and "합성 가이드 WAV와는 다른" in dlg.findChildren(type(dlg.info))[0].text()
    dlg.all.click()
    assert len(dlg.chosen()) == 5
    dlg.sounding.click()
    assert [i.slot for i in dlg.chosen()] == [2, 0]
    dlg.folder.setText(str(tmp_path / "wav"))
    dlg.basis.setCurrentIndex(dlg.basis.findData(SX.SONG))
    assert f"{sep.session.audio.frames}샘플" in dlg.info.text() and "0.800초부터" in dlg.info.text()
    dlg.save.click()
    qtbot.waitUntil(lambda: dlg.last is not None, timeout=20_000)
    got = sorted(x.name for x in (tmp_path / "wav").iterdir())
    assert got == ["Voice_01_separated.wav", "Voice_02_separated.wav", SX.MANIFEST] and "다시 읽어" in dlg.state.text()
    y, sr = sf.read(tmp_path / "wav" / "Voice_02_separated.wav", dtype="float32")
    assert len(y) == sep.session.audio.frames and np.array_equal(y[c.sep.offset:c.sep.offset + c.sep.frames], c.sep.read(0))
    dlg.basis.setCurrentIndex(dlg.basis.findData(SX.SELECTION))  # 다시 저장하려면 있는 파일을 바꿔도 되는지 고른다
    assert not dlg.save.isEnabled() and "같은 이름의 파일" in dlg.problem.text()
    dlg.overwrite.setChecked(True)
    assert dlg.save.isEnabled()
    dlg.reject()


def test_export_dialog_asks_for_the_common_cut(qtbot, sep, tmp_path):
    c = sep.harmony.sep
    c.sep.slots[0]["peak"] = 1.5
    c.export([0])
    dlg = c.export_dlg
    dlg.folder.setText(str(tmp_path / "pcm"))
    assert dlg.save.isEnabled() and not dlg.cut.isVisible()
    dlg.fmt.setCurrentIndex(dlg.fmt.findData(SX.PCM16))
    assert not dlg.save.isEnabled() and "3.6dB" in dlg.cut.text() and "넘칩니다" in dlg.problem.text()
    dlg.cut.setChecked(True)
    assert dlg.save.isEnabled()
    dlg.reject()


# --- 다시 채보·반영 (T33) ---------------------------------------------------------------------------


def take(s, slot, notes, rid="t1"):
    """다시 채보한 결과를 손으로 만들어 보관한다."""
    from dataclasses import replace

    from amp.engine.harmony.analysis import RegionResult

    base = FX.f0_result([(slot, notes)], s.start, s.end)
    v = replace(base.voices[0], voice_id=f"{rid}v", notes=tuple(n.with_(id=f"{rid}{n.id}") for n in base.voices[0].notes))
    r = RegionResult(rid, s.start, s.end, base.start_frame, (v,), meta={"model": {"id": RV.MODEL_ID, "name": RV.MODEL_NAME, "version": "1"}, "versions_code": {}, "device": "cpu",
                                                                       "separation": {"id": s.sid, "slot": slot}, "input": {"kind": "separated", "id": "x", "hash": "h", "label": f"분리 파형 슬롯 {slot + 1}"}})
    SS.save_take(s, slot, {}, r)
    return r


def choose(monkeypatch, mode, ok=True, hook=None):
    def run(dlg):
        assert dlg.mode == E.SEPARATE  # 처음에는 '따로 보관'
        dlg.radios[mode].setChecked(True)
        if hook:
            hook(dlg)
        return QDialog.DialogCode.Accepted if ok else QDialog.DialogCode.Rejected

    monkeypatch.setattr(VoiceApplyDialog, "exec", run)


NEW = [(1.0, 1.8, hz(64)), (1.9, 2.3, hz(65)), (2.3, 2.7, hz(66)), (2.8, 3.6, hz(67))]


def test_retranscription_is_kept_apart_then_applied_to_one_voice_with_one_undo(qtbot, sep, monkeypatch):
    h, c = sep.harmony, sep.harmony.sep
    r = h.current()
    a, b = r.voices
    take(c.sep, 0, NEW)
    c._takes.clear()
    c.refresh()
    p = c.page
    assert [p.compare.item(i, 0).text() for i in range(3)] == ["작업본 · Voice 02", RV.F0_NAME, RV.MODEL_NAME] and p.compare.item(2, 1).text() == "4" and p.compare.item(0, 1).text() == "3"
    choose(monkeypatch, E.SEPARATE)
    n = h.space().stack.count()
    p.apply.click()
    assert h.current() is r and h.space().stack.count() == n  # 기본값은 아무것도 바꾸지 않는다
    seen = {}
    choose(monkeypatch, E.PROTECT, hook=lambda d: seen.update(counts=d.counts.text(), text=d.preview.text()))
    p.apply.click()
    now = h.current()
    assert "교체" in seen["counts"] and [round(x.start, 2) for x in now.voice(b.voice_id).notes] == [1.0, 1.9, 2.3, 2.8] and now.voice(a.voice_id).notes == a.notes
    assert h.space().stack.count() == n + 1 and "실행 취소" in p.revoice_status.text()
    h.space().stack.undo()
    back = h.current()
    assert back.voice(b.voice_id).notes == b.notes and back.voice(a.voice_id).notes == a.notes and back.voice(b.voice_id).lyrics == b.lyrics
    h.space().stack.redo()
    assert len(h.current().voice(b.voice_id).notes) == 4


def test_stale_preview_is_refused(qtbot, sep, monkeypatch):
    h, c = sep.harmony, sep.harmony.sep
    r = h.current()
    take(c.sep, 0, NEW)
    c._takes.clear()
    c.refresh()

    def edit(_dlg):
        h.rename(r.voices[1].voice_id, "알토")

    choose(monkeypatch, E.PROTECT, hook=edit)
    c.page.apply.click()
    assert len(h.current().voices[1].notes) == 3 and h.current().voices[1].name == "알토" and "바뀌어 반영하지 않았습니다" in c.page.revoice_status.text()


def test_stored_voice_result_never_replaces_the_whole_region(qtbot, sep, monkeypatch):
    h, c = sep.harmony, sep.harmony.sep
    res = take(c.sep, 0, NEW)
    c._takes.clear()
    c.refresh()
    choose(monkeypatch, E.AUTO_ONLY)
    c.page.apply.click()
    r = h.current()
    assert r.result(res.result_id) is not None and r.active_result == "r1"  # 작업본의 바탕은 그대로다
    a_notes = r.voices[0].notes
    opened = []
    choose(monkeypatch, E.SEPARATE, hook=lambda d: opened.append(d.vid))
    assert h.analyze_page.results.findData(res.result_id) < 0  # v0.7.5.1: 구간 전체의 결과 목록에는 나오지 않는다
    h.apply_stored(res.result_id)  # 다른 길로 들어와도 그 성부에만 반영하는 창이 열린다
    assert opened == [r.voices[1].voice_id] and h.current().voices[0].notes == a_notes


def test_compare_page_takes_the_separated_sources(qtbot, sep):
    h, c = sep.harmony, sep.harmony.sep
    ip = h.interval_page
    keys = lambda: [ip.side_a.itemData(i) for i in range(ip.side_a.count())]  # noqa: E731
    vid = c.mapping()[0]
    assert f"voice:{vid}" in keys() and f"sep:{c.sep.sid}:0:f0" in keys() and not any(k.endswith(":pitch") for k in keys())
    take(c.sep, 0, NEW)
    c._takes.clear()
    c.refresh()
    c.page.compare_roll.click()
    assert ip.side_a.currentData() == f"voice:{vid}" and ip.side_b.currentData() == f"sep:{c.sep.sid}:0:pitch" and h._compare is not None
    assert [x.names for x in h._compare[:2]] == [("Voice 02",), ("슬롯 1",)] and sep.right_tabs.currentWidget() is h.tabs
    c.select_slot(2)  # 다른 슬롯을 골라도 이미 한 비교는 남는다
    assert h._compare is not None
    h.rename(vid, "알토")
    assert "바뀌었습니다" in ip.stale.text()


def test_revoice_runs_the_real_pitch_worker(qtbot, sep):
    h, c = sep.harmony, sep.harmony.sep
    before, p = h.current(), c.page
    p.revoice.click()
    assert "채보하는 중" in p.revoice_status.text()
    qtbot.waitUntil(lambda: c.take(0) is not None, timeout=90_000)
    settle(qtbot, sep)
    got = c.take(0).voices[0].notes
    assert [n.pitch for n in got] == [64, 65, 67] and all(abs(n.start - s) < 0.05 for n, s in zip(got, (1.0, 1.9, 2.8))) and h.current() is before
    assert p.apply.isEnabled() and "따로 보관했습니다" in p.revoice_status.text()


# --- 닫기·다시 열기 (T32) --------------------------------------------------------------------------


def test_results_survive_reopening_without_the_model(qtbot, sep, make_window):
    w, c = sep, sep.harmony.sep
    vid = c.mapping()[0]
    c.set_mapping(2, "")
    pick(c.page, SPG.VOICES)
    qtbot.waitUntil(lambda: len(c.listen.track_names()) == 3, timeout=10_000)
    assert w.save()
    settle(qtbot, w)
    root, sid = w.session.folder.root, c.sep.sid
    w.close()
    w2 = make_window("w2")
    assert w2.open_project(str(root))
    qtbot.waitUntil(lambda: w2.doc.project.harmony is not None and w2.harmony.sep.sep is not None, timeout=20_000)
    c2 = w2.harmony.sep
    assert c2.sep.sid == sid and c2.mapping() == {0: vid} and not c2.page.run.isEnabled() and "미연결" in c2.page.model_state.text()
    pick(c2.page, SPG.SUM)
    qtbot.waitUntil(lambda: len(c2.listen.track_names()) == 3, timeout=10_000)
    c2.export([0])
    assert c2.export_dlg.save.isEnabled() and c2.page.revoice.isEnabled()
    c2.export_dlg.reject()


def test_switching_projects_clears_the_page_and_does_not_touch_the_old_store(qtbot, sep, tmp_path, song):
    c = sep.harmony.sep
    c.mapping()
    store = {p: p.read_bytes() for p in c.sep.folder.iterdir()}
    pick(c.page, SPG.VOICES)
    qtbot.waitUntil(lambda: len(c.listen.track_names()) == 3, timeout=10_000)
    c.export()
    sep.doc.mark_saved(sep.doc.file_path or "")
    old = sep.session.folder
    sep.create_project_from_audio(song, None, "copy")
    qtbot.waitUntil(lambda: sep.session.folder is not old and sep.session.audio is not None, timeout=20_000)
    settle(qtbot, sep)
    assert c.sep is None and c.items == [] and c.listen.track_names() == [] and c.export_dlg is None and c.page.listen.currentData() == SPG.OFF
    assert store == {p: p.read_bytes() for p in store}


class Stuck:
    """작업 프로세스 대신. 파일을 반쯤 쓴 데서 멈춰 있다가, 취소되면 그만두거나(deaf=False) 취소를 듣지 못하고 끝까지 쓴다(deaf=True)."""

    def __init__(self, tv, error=None, deaf=False):
        self.tv, self.error, self.deaf, self.half, self.go, self.out = tv, error, deaf, threading.Event(), threading.Event(), None

    def __call__(self, command, args, progress=None, token=None, numba=None):
        self.out = Path(args["out_dir"])
        (self.out / "slot_1.wav").write_bytes(b"RIFF")
        self.half.set()
        assert self.go.wait(20)
        if self.error is not None:
            raise self.error
        if not self.deaf:
            token.raise_if_cancelled()
        return self.tv.echo_runner(command, args)


@pytest.fixture
def stuck(qtbot, sep, monkeypatch, tmp_path):
    """분리가 도는 중인 창. 세션의 작업 스레드·폴더·취소는 실제 코드이고 모델 계산만 가짜다."""
    tv = pytest.importorskip("tests.test_vespa")
    ready(monkeypatch, sep)
    dirs = {"transcriber": str(tv.pq(tmp_path / "models" / "t")), "head": str(tv.head(tmp_path / "models" / "head"))}
    monkeypatch.setattr(sep.session, "vespa_dirs", lambda: dirs)

    def start(**kw):
        run = Stuck(tv, **kw)
        monkeypatch.setattr("amp.app.session.run_worker", run)
        sep.harmony.sep.page.set_span(1.0, 3.0)
        sep.harmony.sep.run()
        qtbot.waitUntil(run.half.is_set, timeout=20_000)
        root = SS.root_of(sep.session.folder.paths.harmony)
        return run, root, {f: f.read_bytes() for f in sep.harmony.sep.sep.folder.iterdir()}

    return start


def kept_only(root, store):
    """전에 보관한 결과 하나만 남았고 내용도 그대로다."""
    bad: list[str] = []
    good = SS.listing(root.parent, bad)
    return len(good) == 1 and not bad and [x.name for x in root.iterdir() if x.is_dir()] == [good[0].sid] and store == {f: f.read_bytes() for f in store}


@pytest.mark.parametrize("deaf", [False, True])
def test_switching_projects_while_it_runs_drops_the_unfinished_result(qtbot, sep, stuck, song, deaf):
    c = sep.harmony.sep
    run, root, store = stuck(deaf=deaf)
    assert sep.session.busy and c.page.cancel.isEnabled()
    sep.doc.mark_saved(sep.doc.file_path or "")
    old = sep.session.folder
    sep.create_project_from_audio(song, None, "copy")
    qtbot.waitUntil(lambda: sep.session.folder not in (old, None), timeout=20_000)
    run.go.set()
    settle(qtbot, sep)
    qtbot.waitUntil(lambda: sep.session.audio is not None, timeout=20_000)
    assert kept_only(root, store) and not run.out.exists()
    assert c.sep is None and c.items == [] and SS.listing(sep.session.folder.paths.harmony) == [] and sep.errors == []


def test_closing_the_window_while_it_runs_leaves_the_stored_result(qtbot, sep, stuck, make_window):
    run, root, store = stuck()
    folder = str(sep.session.folder.root)
    sep.doc.mark_saved(sep.doc.file_path or "")
    threading.Timer(0.2, run.go.set).start()
    sep.close()
    w = make_window("again")
    assert w.open_project(folder)
    qtbot.waitUntil(lambda: w.session.audio is not None, timeout=20_000)
    settle(qtbot, w)
    assert len(w.harmony.sep.items) == 1 and kept_only(root, store)


@pytest.mark.parametrize("code,word", [("disk_full", "디스크 공간이 모자라"), ("killed", "비정상 종료")])  # 작업 프로세스가 실제로 알리는 코드
def test_full_disk_and_a_killed_worker_keep_the_stored_result(qtbot, sep, stuck, code, word):
    c, notes = sep.harmony.sep, sep.doc.project.harmony
    run, root, store = stuck(error=WorkerError(code, "분석 프로세스가 비정상 종료했습니다 (종료 코드 -9)."))
    run.go.set()
    settle(qtbot, sep)
    qtbot.waitUntil(lambda: "분리하지 못했습니다" in c.page.status.text(), timeout=10_000)
    assert word in c.failed_box.informativeText() and "합성 가이드로 대신하지 않습니다" in c.page.status.text()
    assert kept_only(root, store) and len(c.items) == 1 and sep.doc.project.harmony is notes and c.page.run.isEnabled()
    c.failed_box.close()


def test_long_choices_do_not_widen_the_window(qtbot, sep):
    """A/B 비교 항목('음원 분리 …')과 성부 이름이 길어도 오른쪽 패널이 창을 밀어내지 않는다. 0.7.4.5는 화음 분석만 해도 1700px을 넘겼다."""
    h = sep.harmony
    h.rename(h.current().voices[0].voice_id, "아주 긴 성부 이름 " * 6)
    qtbot.waitUntil(lambda: any(str(h.interval_page.side_a.itemData(i)).startswith("sep:") for i in range(h.interval_page.side_a.count())), timeout=5_000)
    sep.resize(1200, 800)
    for i in range(h.tabs.count()):
        h.tabs.setCurrentIndex(i)
        assert h.tabs.minimumSizeHint().width() < 520, h.tabs.tabText(i)


def test_model_manager_buttons_set_the_folder_of_the_chosen_model(qtbot, sep, monkeypatch, tmp_path):
    """두 구성 요소의 폴더를 linear와 섞지 않고 따로 정하고 푼다. 폴더 안 파일은 건드리지 않는다."""
    from PySide6.QtWidgets import QFileDialog

    from amp.app.model_manager_dialog import ModelManagerDialog

    s, d = sep.session, tmp_path / "빈 폴더"
    d.mkdir()
    (d / "x.txt").write_text("그대로")
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: str(d))
    dlg = ModelManagerDialog(sep, s.model_registry(save=False))
    qtbot.addWidget(dlg)
    linear = s.m0tet_dir()
    for mid, part, text in (("vespa_transcriber", "transcriber", "PQ-STFT"), ("vespa_head", "head", "헤드")):
        dlg.select(mid)
        assert text in dlg.btn_folder.text()
        dlg.btn_folder.click()
        qtbot.waitUntil(lambda: s.vespa_dirs()[part] == str(d) and dlg.message.text().startswith("모델 "), timeout=30_000)
        st = next(x for x in dlg.statuses if x.model_id == mid)
        assert not st.usable and st.reason  # 폴더를 정한 것과 쓸 수 있는 것은 다르다
        dlg.btn_forget.click()
        qtbot.waitUntil(lambda: not s.vespa_dirs()[part] and dlg.message.text().startswith("모델 "), timeout=30_000)
    assert s.m0tet_dir() == linear and (d / "x.txt").read_text() == "그대로"
    settle(qtbot, sep)
