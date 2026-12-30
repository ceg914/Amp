"""프로젝트를 열고 음표를 고를 때 파일을 되풀이해 읽지 않는다. 캐시 용량은 화면 밖에서 잰다."""

from __future__ import annotations

import threading

from PySide6.QtWidgets import QMessageBox

from amp.engine.cache import AnalysisCache
from amp.engine.model_store import ModelStore
from tests.ui.test_main_window import create


def _fill(folder, n: int, name: str = "x") -> None:
    d = folder.paths.cache / "k" / name
    d.mkdir(parents=True)
    for i in range(n):
        (d / f"{i}.npz").write_bytes(b"0" * 100_000)


def _label(w) -> str:
    return w.inspector.analysis.cache_info.text()


def test_picking_notes_does_not_walk_the_cache(qtbot, window, song, monkeypatch):
    folder = create(qtbot, window, song)
    qtbot.waitUntil(lambda: window.cache_meter.size is not None, timeout=5000)
    on_screen = []
    real = AnalysisCache.size_bytes
    monkeypatch.setattr(AnalysisCache, "size_bytes",
                        lambda self: on_screen.append(threading.current_thread() is threading.main_thread()) or real(self))
    _fill(folder, 3)
    for _ in range(20):
        window._on_selection_changed()
    assert on_screen == []
    window.cache_meter.soon()
    qtbot.waitUntil(lambda: _label(window) == "캐시 0.3 MB", timeout=5000)
    assert on_screen == [False]  # 재는 것은 한 번, 화면 스레드가 아니다


def test_the_size_is_measured_after_a_task_and_after_clearing(qtbot, window, song, monkeypatch):
    folder = create(qtbot, window, song)
    qtbot.waitUntil(lambda: _label(window) == "캐시 0.0 MB", timeout=5000)
    h = window.runner.submit("시험 작업", lambda _p, _t: _fill(folder, 5))
    qtbot.waitUntil(lambda: _label(window) == "캐시 0.5 MB", timeout=5000)
    assert h.done
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    window.clear_cache()
    qtbot.waitUntil(lambda: _label(window) == "캐시 0.0 MB", timeout=5000)
    window.session.close()
    window._update_actions()
    assert _label(window) == "캐시 —"  # 닫은 프로젝트의 값을 남기지 않는다


def test_a_late_measure_of_the_closed_project_is_dropped(qtbot, window, song, tmp_path):
    create(qtbot, window, song)
    m = window.cache_meter
    qtbot.waitUntil(lambda: m.size is not None, timeout=5000)
    old = m.root
    m.watch(tmp_path / "다른 프로젝트")
    m._done(old, 123_000_000)
    assert m.size is None and _label(window) == "캐시 —"
    qtbot.waitUntil(lambda: m.size == 0, timeout=5000)


def test_opening_reads_the_list_of_separations_once_per_step(qtbot, window, song, monkeypatch):
    folder = create(qtbot, window, song)
    (folder.paths.stems / "models").mkdir(parents=True, exist_ok=True)
    window.session.close()
    reads = []
    real = ModelStore._read_entries
    monkeypatch.setattr(ModelStore, "_read_entries", lambda self: reads.append(1) or real(self))
    assert window.session.open_folder(str(folder.root))
    during = len(reads)
    qtbot.waitUntil(lambda: window.session.audio is not None, timeout=10_000)
    qtbot.waitUntil(lambda: window.runner.active_count == 0, timeout=10_000)
    assert during == 1 and len(reads) == 3  # 열 때, 소리를 다 읽었을 때, 분리한 소리를 올렸을 때 한 번씩 (앞에서는 10번)
