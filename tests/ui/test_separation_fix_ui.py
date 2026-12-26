"""T55: '30초 경계 클릭 고치기' 화면 (v0.7.5.2, 실험). 원본을 고른 채로 두고, 같은 자리에서 견주고, 고른 파형만 내보낸다. 모델은 돌리지 않는다."""

import json

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtWidgets import QMessageBox

from amp.app.widgets import separation_page as SPG
from amp.engine import worker_client
from amp.engine.harmony import patches as P
from amp.engine.harmony import repair as RP
from amp.export import separated_export as SX
from amp.project import separation_fix as SF
from amp.project import separation_store as SS
from tests.test_patches import scene
from tests.test_separation_fix import files
from tests.ui.test_harmony_ui import win  # noqa: F401
from tests.ui.test_separation_ui import add, heard, pick, sep, settle  # noqa: F401


@pytest.fixture
def cut(qtbot, sep, monkeypatch):  # noqa: F811
    """30초 경계 한 곳에서 슬롯 1이 튀는 결과를 고른 창. 모델 작업을 부르면 시험이 깨진다."""
    w = sep
    sr = w.session.audio.sample_rate
    waves, _mix, at = scene(sr)
    s = add(w, waves=waves, rows=[(0, [(1.0, 2.5, 220.0)])], sounding=(0, 1), doubts=[{"kind": "join", "start": 0.8 + at / sr - 0.05, "end": 0.8 + at / sr + 0.05, "slots": [], "text": "30초마다 나눈 자리"}])
    p = s.folder / SS.META
    p.write_text(json.dumps({**json.loads(p.read_text(encoding="utf-8")), "joins": [{"sample": at, "perm": [0, 1, 2, 3, 4], "short": False}]}, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(worker_client, "_run_once", lambda *a, **k: pytest.fail("모델 작업을 불렀다"))
    w.harmony.sep.reload(s.sid)
    qtbot.waitUntil(lambda: bool(w.harmony.sep._waves.get(s.sid)), timeout=10_000)
    w.at = at
    return w


def fix(qtbot, w):
    c = w.harmony.sep
    c.page.fix.click()
    qtbot.waitUntil(lambda: not c._fixing, timeout=20_000)
    settle(qtbot, w)


def choose(c, sid):
    c.page.results.setCurrentIndex(c.page.results.findData(sid))
    c.page.results.activated.emit(c.page.results.currentIndex())


def test_button_is_only_for_results_with_a_30s_boundary(qtbot, cut):
    c = cut.harmony.sep
    plain = next(s for s in c.items if not s.meta["joins"])
    assert c.page.fix_box.isVisibleTo(c.page) and "실험" in c.page.fix.text() and c.page.fix.isEnabled()
    choose(c, plain.sid)
    assert not c.page.fix_box.isVisibleTo(c.page)


def test_fix_keeps_the_original_chosen_and_offers_the_fixed_one_as_b(qtbot, cut):
    w, c, p = cut, cut.harmony.sep, cut.harmony.sep.page
    s, was, notes = c.sep, files(cut.harmony.sep.sep.folder), cut.doc.project.harmony
    fix(qtbot, w)
    assert c.sep.sid == s.sid and "원본은 그대로" in p.fix_state.text() and P.STATES[P.APPLIED] in p.fix_state.text() and "슬롯 1" in p.fix_state.text()
    assert {n: files(s.folder)[n] for n in was} == was and w.doc.project.harmony is notes and not w.errors
    assert p.other.currentData() == s.sid + SF.TAG and p.swap.isEnabled() and p.other.currentText().startswith("경계 보정본")
    pick(p, SPG.VOICES)
    qtbot.waitUntil(lambda: len(c.listen.track_names()) >= 4, timeout=10_000)
    sr, f = w.session.audio.sample_rate, SF.load(s)
    t = round((0.8 + w.at / sr - 0.02) * 1000) / 1000
    k = int(t * sr) - s.offset
    a, b = ([x.read(i)[k:k + 4000] for i in range(2)] for x in (s, f))
    assert np.abs(a[0] - b[0]).max() > 0.01  # 들려준 구간에 고친 자리가 들어 있다
    assert np.allclose(heard(w, t), a[0] + a[1], atol=2e-3)
    w.seek(t)
    p.rows[0].solo.click()
    x = heard(w, t)
    p.swap.setChecked(True)
    assert abs(w.current_time() - t) < 0.02
    y = heard(w, t)
    assert np.allclose(x, a[0], atol=2e-3) and np.allclose(y, b[0], atol=2e-3) and np.abs(x - y).max() > 0.01
    fix(qtbot, w)  # 다시 눌러도 같은 보정본을 쓴다
    assert c.sep.sid == s.sid and files(s.folder)[SF.NPZ] and p.other.currentData() == s.sid + SF.TAG


def test_the_chosen_fixed_version_is_what_is_shown_saved_and_reopened(qtbot, cut, tmp_path, make_window):
    w, c = cut, cut.harmony.sep
    s = c.sep
    vid = c.w.doc.project.harmony.regions[0].voices[0].voice_id
    c.set_mapping(0, vid)
    fix(qtbot, w)
    choose(c, s.sid + SF.TAG)
    qtbot.waitUntil(lambda: bool(c._waves.get(c.sep.sid)), timeout=10_000)
    assert isinstance(c.sep, SF.Fixed) and "경계 보정본 (실험)" in c.page.info.text() and not c.page.fix.isVisibleTo(c.page) and c.mapping()[0] == vid  # 슬롯과 성부의 대응은 원본과 함께 쓴다
    assert "튄 소리를 고쳤습니다" in "".join(c.page.doubts.item(i, 3).text() for i in range(c.page.doubts.rowCount()))
    c.export([0])
    dlg = c.export_dlg
    assert "보정본" in dlg.waveform.text()
    dlg.folder.setText(str(tmp_path / "wav"))
    dlg.basis.setCurrentIndex(dlg.basis.findData(SX.SELECTION))
    dlg.save.click()
    qtbot.waitUntil(lambda: dlg.last is not None, timeout=20_000)
    f = SF.load(s)
    name = next(x["file"] for x in dlg.last["files"])
    assert name.endswith("_separated_fixed.wav") and np.array_equal(sf.read(tmp_path / "wav" / name, dtype="float32")[0], f.read(0)) and not np.array_equal(f.read(0), s.read(0))
    dlg.reject()
    assert w.save()
    settle(qtbot, w)
    root = w.session.folder.root
    w.close()
    w2 = make_window("w2")
    assert w2.open_project(str(root))
    c2 = w2.harmony.sep
    qtbot.waitUntil(lambda: any(x.sid == f.sid for x in c2.items), timeout=20_000)
    assert not isinstance(c2.sep, SF.Fixed)  # 다시 열면 원본이 먼저다
    again = next(x for x in c2.items if x.sid == f.sid)
    assert np.array_equal(again.read(0), f.read(0)) and np.array_equal(again.base.read(0), s.read(0))


def test_broken_fix_is_told_and_nothing_is_swapped_in_silently(qtbot, cut):
    w, c = cut, cut.harmony.sep
    s = c.sep
    fix(qtbot, w)
    choose(c, s.sid + SF.TAG)
    (s.folder / SF.NPZ).write_bytes(b"x")
    c.export([0])
    dlg = c.export_dlg
    dlg.save.click()
    qtbot.waitUntil(lambda: dlg._handle is None, timeout=20_000)
    assert dlg.last is None and "저장하지 못했습니다" in dlg.state.text() and "보정본을 읽지 못했습니다" in dlg.state.text()  # 원본을 대신 저장하지 않는다
    dlg.reject()
    (s.folder / SF.JSON).write_text("{", encoding="utf-8")
    c.reload(c.sep.sid)
    assert c.sep.sid == s.sid and "원본 분리 결과로 바꿨습니다" in c.page.status.text() and "읽지 못했습니다" in c.page.fix_state.text() and c.page.fix.isEnabled()
    fix(qtbot, w)
    assert SF.load(s).read(0) is not None and any(x.sid == s.sid + SF.TAG for x in c.items)


def test_removing_only_the_fixed_version(qtbot, cut, monkeypatch):
    w, c = cut, cut.harmony.sep
    s, was = c.sep, files(cut.harmony.sep.sep.folder)
    fix(qtbot, w)
    choose(c, s.sid + SF.TAG)
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: asked.append(a[2]) or QMessageBox.StandardButton.No)
    c.page.remove.click()
    assert SF.exists(s) and "보정본" in asked[0]
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    c.page.remove.click()
    assert files(s.folder) == was and c.sep.sid == s.sid and c.page.other.findData(s.sid + SF.TAG) < 0 and not c.listen.other


def test_nothing_fixed_and_failures_are_told_and_nothing_is_listed(qtbot, cut, monkeypatch):
    w, c = cut, cut.harmony.sep
    s, was, n = c.sep, files(cut.harmony.sep.sep.folder), len(c.items)
    monkeypatch.setattr(P, "judge", lambda *a: P.W_HOLE)
    fix(qtbot, w)
    assert "만들지 않았습니다" in c.page.fix_state.text() and P.W_HOLE in c.page.fix_state.text() and len(c.items) == n and files(s.folder) == was

    def full(*a, **k):
        raise OSError(28, "디스크가 가득 찼습니다")
    monkeypatch.setattr(RP, "run", full)
    fix(qtbot, w)
    assert "고치지 못했습니다" in c.page.fix_state.text() and "원본 분리 결과는 그대로" in c.page.fix_state.text() and c.page.fix.isEnabled() and files(s.folder) == was


def test_switching_projects_while_fixing_writes_nothing(qtbot, cut, song, tmp_path, monkeypatch):
    import threading

    from tests.ui.test_main_window import create

    w, c = cut, cut.harmony.sep
    s, was, go, real = c.sep, files(cut.harmony.sep.sep.folder), threading.Event(), P.repair

    def slow(*a, **k):
        go.wait(20)
        return real(*a, **k)
    monkeypatch.setattr(P, "repair", slow)
    c.page.fix.click()
    assert not c.page.remove.isEnabled() and not c.page.fix.isEnabled()
    assert w.save()
    before = w.session.folder
    create(qtbot, w, song)
    qtbot.waitUntil(lambda: w.session.folder is not None and w.session.folder is not before, timeout=20_000)  # 바뀌기 전에 놓아주면 옛 프로젝트에 쓰는 것이 맞다
    go.set()
    settle(qtbot, w)
    assert files(s.folder) == was and not c._fixing and not any(isinstance(x, SF.Fixed) for x in c.items)
