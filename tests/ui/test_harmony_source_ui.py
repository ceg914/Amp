"""v0.7.4.1 화음 분석 소스 선택과 작업 안정성: 원본으로 분석할 때 묻기, 실패·취소·종료 중에도 이전 결과 보존."""

from __future__ import annotations

import time

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtWidgets import QMessageBox

from amp.devtools.synth import SR, sung
from amp.engine.harmony import cautions as CA
from tests.ui.test_harmony_ui import result
from tests.ui.test_main_window import create

YES, NO = QMessageBox.StandardButton.Yes, QMessageBox.StandardButton.No


@pytest.fixture
def two(tmp_path):
    a = sung([(1.0, 2.0, 72), (2.1, 3.2, 74)], 5.0, vibrato_cents=15)
    b = sung([(1.0, 2.0, 64), (2.1, 3.2, 67)], 5.0, vibrato_cents=15)
    y = 0.5 * (a + b) / np.abs(a + b).max()
    d = tmp_path / "한글 폴더"
    d.mkdir()
    for name, x in (("두 목소리.wav", y), ("보컬만.wav", y * 0.9), ("반주만.wav", y * 0.1)):
        sf.write(d / name, np.stack([x, x], 1), SR)
    return d


@pytest.fixture
def opened(qtbot, make_window, two):
    w = make_window()
    create(qtbot, w, str(two / "두 목소리.wav"))
    qtbot.waitUntil(lambda: not w.session.busy, timeout=20_000)
    w.harmony.request_span(0.8, 3.4)
    return w


def answers(monkeypatch, *seq):
    asked, left = [], list(seq)

    def question(_parent, title, text, *a, **k):
        if title != "원본 음원으로 분석":  # 창을 닫을 때의 저장 확인 등
            return YES
        asked.append((title, text))
        return left.pop(0)

    monkeypatch.setattr(QMessageBox, "question", question)
    return asked


def run(qtbot, w):
    w.harmony.analyze_page.run_new.click()
    qtbot.waitUntil(lambda: not w.session.busy, timeout=60_000)


def test_original_is_used_only_after_the_user_agrees(qtbot, opened, monkeypatch):
    w, h, page = opened, opened.harmony, opened.harmony.analyze_page
    started = []
    w.session.taskStarted.connect(lambda _h, label: started.append(label))
    assert not page.no_vocals.isHidden() and "반주 음이 성부로" in page.no_vocals.text() and "원본" in page.source.text()
    asked = answers(monkeypatch, NO, YES)
    run(qtbot, w)
    assert len(asked) == 1 and "반주 음이 성부로" in asked[0][1] and "분석하지 않았습니다" in page.status.text()
    assert started == [] and w.doc.project.harmony is None
    run(qtbot, w)
    qtbot.waitUntil(lambda: h.current() is not None, timeout=10_000)
    assert len(asked) == 2 and started == ["화음 구간 분석"]  # 보컬 분리를 대신 돌리지 않는다
    res = h.current().result()
    assert res.meta["input"]["kind"] == "original" and CA.FROM_ORIGINAL in page.status.text() and CA.FROM_ORIGINAL in page.result_info.text()
    assert w.session.manifest is None
    h.request_span(1.0, 3.0)
    run(qtbot, w)
    assert len(asked) == 2 and len(h.state.regions) == 2  # 같은 프로젝트에서는 다시 묻지 않는다


def test_separated_vocals_are_used_without_asking(qtbot, opened, two, monkeypatch):
    w, page = opened, opened.harmony.analyze_page
    w.session.import_stems(str(two / "보컬만.wav"), str(two / "반주만.wav"), "시험")
    qtbot.waitUntil(lambda: w.session.manifest is not None and not w.session.busy, timeout=30_000)
    asked = answers(monkeypatch)
    w.harmony.open_panel()
    assert page.no_vocals.isHidden() and page.source.text().startswith("분석할 소리: 보컬")
    run(qtbot, w)
    qtbot.waitUntil(lambda: w.harmony.current() is not None, timeout=10_000)
    assert asked == [] and w.harmony.current().result().meta["input"]["kind"] == "external"
    assert CA.FROM_ORIGINAL not in page.status.text()


def test_failure_keeps_the_region_and_the_next_run_works(qtbot, opened, monkeypatch):
    w, h, page = opened, opened.harmony, opened.harmony.analyze_page
    h.add_region(result(start=0.8, end=3.4))
    before = h.current()
    real = w.session.pitch_source()
    monkeypatch.setattr(w.session, "pitch_source", lambda: {**real, "path": real["path"] + ".없음"})
    answers(monkeypatch, YES, YES)
    page.run_again.click()
    qtbot.waitUntil(lambda: not w.session.busy, timeout=60_000)
    qtbot.waitUntil(lambda: "분석하지 못했습니다" in page.status.text(), timeout=5_000)
    assert h.current() is before and w.errors
    monkeypatch.setattr(w.session, "pitch_source", lambda: real)
    n = len(h.state.regions)
    run(qtbot, w)
    qtbot.waitUntil(lambda: len(h.state.regions) == n + 1, timeout=10_000)


def test_cancel_then_run_again_immediately(qtbot, opened, monkeypatch):
    w, h, page = opened, opened.harmony, opened.harmony.analyze_page
    answers(monkeypatch, YES)
    page.run_new.click()
    assert w.session.busy
    w.session.cancel_analysis()
    qtbot.waitUntil(lambda: not w.session.busy, timeout=60_000)
    assert h.current() is None
    run(qtbot, w)
    qtbot.waitUntil(lambda: h.current() is not None, timeout=10_000)
    assert len(h.current().voices) == 2


def test_closing_during_analysis_ends_the_job_and_keeps_the_saved_project(qtbot, make_window, opened, monkeypatch):
    w, h = opened, opened.harmony
    h.add_region(result(start=0.8, end=3.4))
    assert w.save()
    root = w.session.folder.root
    files = {p: p.read_bytes() for p in root.rglob("*") if p.is_file() and "harmony" in p.parts}
    assert files
    answers(monkeypatch, YES, YES)
    h.analyze_page.force.setChecked(True)
    h.analyze_page.run_new.click()
    qtbot.wait(300)
    assert w.session.busy
    t0 = time.monotonic()
    w.close()
    assert time.monotonic() - t0 < 6 and w.runner.wait(0)  # 작업 스레드가 남지 않는다
    assert {p: p.read_bytes() for p in files} == files
    again = make_window("again")
    assert again.open_project(str(root / "project.json"))
    qtbot.waitUntil(lambda: again.session.audio is not None and not again.session.busy, timeout=20_000)
    assert len(again.doc.project.harmony.regions) == 1 and len(again.harmony.current().voices) == 2


def test_missing_voices_show_up_in_the_review_list_and_survive_reopen(qtbot, opened, make_window):
    from dataclasses import replace

    from amp.engine.harmony.analysis import HarmonySettings

    w, h = opened, opened.harmony
    h.add_region(replace(result(start=0.8, end=3.4), settings=HarmonySettings(expected_voices=3)))

    def row(win):
        win.harmony.refresh_details()
        return next((it, s) for it, s in win.review._all_rows() if it.kind == "hm_count_short")

    item, status = row(w)
    assert status == "open" and "성부 3개를 지정했지만 2개만" in item.reason and w.harmony.analyze_page.limits.text().startswith("한계")
    h.review_mark([item], "checked")
    assert row(w)[1] == "checked"
    w.act_undo.trigger()
    assert row(w)[1] == "open"
    w.act_redo.trigger()
    assert w.save()
    root = w.session.folder.root
    w.close()
    again = make_window("again")
    assert again.open_project(str(root / "project.json"))
    qtbot.waitUntil(lambda: again.session.audio is not None and not again.session.busy, timeout=20_000)
    assert row(again)[1] == "checked"
