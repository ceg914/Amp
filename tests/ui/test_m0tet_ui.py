"""M0TET을 화면에서 고르고 돌리고 저장하고 다시 여는 시험 (v0.7.4.4).

앞의 두 시험은 가중치 없이 화면의 상태와 실패 안내만 본다. real 시험은 환경 변수 SONATLAS_M0TET_DIR의 실제 가중치로 버튼을 눌러 돌린다.
가중치가 없으면 건너뛴 것으로 남는다."""

import os
import shutil
from types import SimpleNamespace as NS

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog

from amp.app.model_manager_dialog import ModelManagerDialog
from amp.engine import model_registry as R
from amp.engine.harmony import edits as E
from amp.engine.harmony import m0tet as M
from tests.ui.test_harmony_ui import win  # noqa: F401
from tests.ui.test_v0743_acceptance import answer, content, duet, idle, ready, unfinished  # noqa: F401

REAL = os.environ.get("SONATLAS_M0TET_DIR", "")
real = pytest.mark.skipif(not REAL, reason="SONATLAS_M0TET_DIR에 M0TET 폴더를 지정하면 실제 가중치로 돌린다")


def pick(page, backend):
    page.backend.setCurrentIndex(page.backend.findData(backend))


def test_backend_and_device_open_only_when_the_model_is_ready(qtbot, win, monkeypatch):  # noqa: F811
    w, h = win, win.harmony
    page = h.analyze_page
    i = page.backend.findData("m0tet")
    item = page.backend.model().item(i)
    assert not item.isEnabled() and "연결 필요" in page.backend.itemText(i) and page.run_options() == {} and page.device.currentData() == "cpu"
    pick(page, "m0tet")
    runs = []
    monkeypatch.setattr(w.session, "run_harmony", lambda a, b, s, force=False, device=None: runs.append((s.backend, device)))
    page.set_span(1.0, 3.6)
    page.run_again.click()
    assert not runs and "실행할 수 없습니다" in page.status.text()  # 준비되지 않았으면 돌리지 않는다
    pick(page, "harmonic_v2")
    monkeypatch.setattr(w.session, "model_status", lambda _m: NS(reason="필요한 파일이 있습니다.", usable=True))
    h._refresh_models()
    assert item.isEnabled() and "연결" not in page.backend.itemText(i) and "비상업" in page.model_state.text() and "실행할 수 있음" in page.model_state.text()
    assert page.backend.currentData() == "harmonic_v2" and not page.device.isEnabled()  # 준비돼도 저절로 고르지 않는다
    pick(page, "m0tet")
    assert page.device.isEnabled() and page.device.currentData() == "auto" and not page.sensitivity.isEnabled() and not page.max_voices.isEnabled()
    assert "비상업" in page.backend_note.text() and "실제 가수" in page.backend_note.text() and "30초" in page.limits.text()
    page.run_again.click()
    assert runs == [("m0tet", "auto")]
    pick(page, "harmonic_v3")
    assert not page.device.isEnabled() and page.device.currentData() == "cpu" and page.run_options() == {}


def test_gpu_memory_shortage_asks_before_using_the_cpu(qtbot, win, monkeypatch):  # noqa: F811
    w, h = win, win.harmony
    page = h.analyze_page
    monkeypatch.setattr(w.session, "model_status", lambda _m: NS(reason="", usable=True))
    h._refresh_models()
    pick(page, "m0tet")
    page.set_span(1.0, 3.6)
    before, runs = w.doc.project.harmony, []

    def fake(a, b, s, force=False, device="auto"):
        runs.append((s.backend, device))
        if len(runs) > 1:
            return None

        def job(_p, _t):
            raise M.ModelError("oom_gpu", "GPU 메모리가 부족합니다.")
        return w.session._submit("화음 구간 분석", job)

    monkeypatch.setattr(w.session, "run_harmony", fake)
    page.run_again.click()
    qtbot.waitUntil(lambda: getattr(h, "failed_box", None) is not None and h.failed_box.isVisible(), timeout=10_000)
    qtbot.waitUntil(lambda: not w.session.busy, timeout=10_000)
    texts = {b.text(): b for b in h.failed_box.buttons()}
    assert {"CPU로 다시 분석", "Harmonic v2로 분석", "모델 설정 열기"} <= set(texts) and runs == [("m0tet", "auto")] and w.doc.project.harmony is before
    texts["CPU로 다시 분석"].click()
    assert runs == [("m0tet", "auto"), ("m0tet", "cpu")] and page.backend.currentData() == "m0tet"


@real
def test_real_model_from_folder_choice_to_reopen_and_removal(qtbot, ready, make_window, tmp_path, monkeypatch):  # noqa: F811
    """T02·T13: 폴더 고르기 → 같은 구간 비교 → 반영 → 저장 → 다시 열기. 취소, 내용이 깨진 파일, 모델 제거 뒤의 편집과 재추론."""
    w, h = ready, ready.harmony
    page = h.analyze_page
    copy = tmp_path / "받은 모델"
    shutil.copytree(M.inspect_folder(REAL).path, copy / "linear")
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: str(copy))
    dlg = ModelManagerDialog(w, w.session.model_registry(save=False))
    qtbot.addWidget(dlg)
    dlg.btn_folder.click()
    qtbot.waitUntil(lambda: dlg.message.text().startswith("모델 "), timeout=30_000)
    st = R.status_of(dlg.statuses, "m0tet")
    assert st.usable and w.session.m0tet_dir() == str(copy) and "비상업" in st.weights_license
    dlg.close()
    h.refresh()
    assert page.backend.model().item(page.backend.findData("m0tet")).isEnabled()
    before, count = content(h.current()), h.space().stack.count()

    pick(page, "m0tet")
    page.device.setCurrentIndex(page.device.findData("cpu"))
    page.compare_same.click()  # 취소: 아무것도 남지 않는다
    assert w.session.busy
    w.session.cancel_analysis()
    idle(qtbot, w)
    assert content(h.current()) == before and len(h.current().results) == 1 and not unfinished(w.session.folder)

    page.compare_same.click()
    qtbot.waitUntil(lambda: h._compare is not None, timeout=120_000)
    idle(qtbot, w)
    r = h.current()
    res = next(x for x in r.results if x.settings.backend == "m0tet")
    assert content(r)[0] == before[0] and h.space().stack.count() == count and res.raw is not None and res.raw["f0"].shape[0] == 5
    assert sorted([n.pitch for n in v.notes] for v in res.voices) == [[64, 67, 69], [72, 74, 76]]
    assert "M0TET" in page.status.text() and "장치 CPU" in page.status.text() and "추론" in page.status.text()

    page.results.setCurrentIndex(page.results.findData(res.result_id))
    answer(E.PROTECT, picked := [])
    page.apply_result.click()
    qtbot.waitUntil(lambda: bool(picked), timeout=10_000)
    h.view.roll.select_ids([h.doc.score.notes()[0].id])
    h.refresh_details()
    assert "유성 확률" in h.voices_page.note_info.text() and "규칙 점수" not in h.voices_page.note_info.text()
    want, root = content(h.current()), w.session.folder.root
    w.act_save.trigger()
    idle(qtbot, w)

    f = copy / "linear" / "model.safetensors"  # 크기는 그대로, 내용 1바이트만 다른 파일
    data = bytearray(f.read_bytes())
    data[-1000] ^= 0xFF
    f.write_bytes(data)
    page.force.setChecked(True)
    pick(page, "m0tet")
    page.run_again.click()
    qtbot.waitUntil(lambda: getattr(h, "failed_box", None) is not None and h.failed_box.isVisible(), timeout=60_000)
    assert "공식 파일과 다릅니다" in h.failed_box.informativeText() and content(h.current()) == want
    h.failed_box.reject()
    idle(qtbot, w)
    shutil.rmtree(copy)  # 열어 둔 채 모델을 지움: 다시 추론할 때 알린다
    page.run_again.click()
    qtbot.waitUntil(lambda: h.failed_box.isVisible(), timeout=30_000)
    assert "폴더가 없습니다" in h.failed_box.informativeText() and content(h.current()) == want
    h.failed_box.reject()
    idle(qtbot, w)
    w.close()

    w2 = make_window("w2")
    assert w2.open_project(str(root))
    qtbot.waitUntil(lambda: w2.session.audio is not None and not w2.session.busy, timeout=30_000)
    h2 = w2.harmony
    r2 = h2.current()
    back = next(x for x in r2.results if x.settings.backend == "m0tet")
    assert content(r2) == want and not w2.errors and all(np.array_equal(back.raw[k], res.raw[k]) for k in ("times", "f0", "voicing"))
    assert back.meta["model_run"]["weights_sha256"] == M.WEIGHTS_SHA256 and str(copy) not in str(back.meta)
    h2.set_active(True)
    assert not h2.analyze_page.backend.model().item(h2.analyze_page.backend.findData("m0tet")).isEnabled() and "없습니다" in h2.analyze_page.model_state.text()
    first = h2.doc.score.notes()[0]
    h2.view.roll.select_ids([first.id])
    qtbot.keyClick(h2.view, Qt.Key.Key_Up)
    assert next(n for n in h2.doc.score.notes() if n.id == first.id).pitch == first.pitch + 1  # 모델이 없어도 고칠 수 있다
    from amp.export import harmony_export as X

    files = X.build_package(X.prepare(h2.current(), w2.doc.score.tempo, X.HarmonyExportOptions(), 6.0, "시험"), tuple(X.LABELS))
    assert len({f.fmt for f in files}) == len(X.LABELS)
