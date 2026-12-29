"""가중치도 PyTorch도 없이 처음부터 끝까지 (T132).

    PYTHONPATH=<소스 폴더> python docs/eval_v100/no_models.py <빈 폴더>

음원 열기 → 분석(분리 안 함) → 가사 직접 입력 → 음표와 잇기 → 음표 고치기 → 저장 → 다른 창에서 다시 열기 → 일곱 형식 내보내기.
torch·whisper·demucs·torchaudio는 있어도 없는 것처럼 막고, 네트워크 연결은 시도하는 순간 실패로 적는다. 화면은 offscreen이다 (실제 창에서 누른 것이 아니다)."""

from __future__ import annotations

import json
import os
import socket
import sys
import time
from pathlib import Path

BLOCKED = ("torch", "torchaudio", "whisper", "demucs", "torchcrepe", "torchfcpe", "transformers")
TEXT = "가 나 다 라 마"


def close_doors(work: Path, tried: list) -> None:
    import importlib.util

    real = importlib.util.find_spec
    importlib.util.find_spec = lambda name, *a: None if name.split(".")[0] in BLOCKED else real(name, *a)

    class Missing:  # import하면 없는 패키지처럼
        @staticmethod
        def find_spec(name, path=None, target=None):
            if name.split(".")[0] in BLOCKED:
                raise ModuleNotFoundError(f"No module named {name!r}", name=name)

    sys.meta_path.insert(0, Missing)
    connect = socket.socket.connect

    def guard(self, address):
        if self.family in (socket.AF_INET, socket.AF_INET6) and not str(address[0]).startswith(("127.", "::1")):
            tried.append("연결")
            raise OSError("시험: 네트워크를 막음")
        return connect(self, address)

    socket.socket.connect = guard
    os.environ |= {"QT_QPA_PLATFORM": "offscreen", "HOME": str(work / "home"), "XDG_DATA_HOME": str(work / "home/data"), "XDG_CACHE_HOME": str(work / "home/cache"),
                   "XDG_CONFIG_HOME": str(work / "home/config"), "LOCALAPPDATA": str(work / "home/data"), "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    (work / "home").mkdir(parents=True, exist_ok=True)


def main() -> int:
    work = Path(sys.argv[1]).resolve()
    work.mkdir(parents=True, exist_ok=True)
    tried: list = []
    close_doors(work, tried)
    import numpy as np
    import soundfile as sf
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication, QMessageBox

    from amp import __version__
    from amp.app.main_window import MainWindow
    from amp.devtools.synth import SR, sung
    from amp.export import single
    from amp.export.formats import ExportOptions
    from amp.lyrics import guard

    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(work / "ini"))
    app = QApplication.instance() or QApplication([])
    boxes, errors = [], []
    QMessageBox.question = staticmethod(lambda *a, **k: boxes.append(a[1]) or QMessageBox.StandardButton.Yes)
    QMessageBox.information = QMessageBox.warning = staticmethod(lambda *a, **k: boxes.append(a[1]) or QMessageBox.StandardButton.Ok)
    MainWindow._show_error = lambda self, title, msg, details="": errors.append(title)

    def wait(cond, limit=240.0):
        end = time.monotonic() + limit
        while not cond():
            if time.monotonic() > end:
                raise TimeoutError(cond.__code__.co_consts)
            app.processEvents()
            time.sleep(0.005)

    def window(name):
        w = MainWindow(recovery_dir=str(work / name), autosave_interval_ms=3_600_000, projects_root=str(work / "projects"))
        w.show()
        return w

    steps = {}
    song = work / "시험 노래.wav"
    y = sung([(1.0, 1.6, 64), (1.7, 2.3, 67), (2.4, 3.0, 69), (3.1, 3.7, 67), (3.8, 4.8, 64)], 6.0, vibrato_cents=20)
    sf.write(song, np.stack([y, y], 1), SR)
    w = window("r1")
    w.session.create_from_audio(str(song))
    wait(lambda: w.session.audio is not None and not w.session.busy)
    steps["열기"] = True
    panel = w.inspector.analysis
    panel.separation.setCurrentIndex(panel.separation.findData("none"))
    w.run_analysis()
    wait(lambda: not w.session.busy and len(w.doc.score.notes()) > 0)
    steps["분석"] = len(w.doc.score.notes())
    w.doc.push_lyrics(guard.set_text(w.doc.lyrics, TEXT), "가사 입력")
    w.view.scene().select_ids([n.id for n in w.doc.score.notes()])
    w.lyrics.on_syllable_action("link_sequential", [s.id for s in w.doc.lyrics.text.syllables])
    app.processEvents()
    steps["가사"] = len(w.doc.lyrics.text.syllables)
    steps["이은 음절"] = sum(bool(v) for v in w.doc.lyrics.alignment.links.values())
    first = w.doc.score.notes()[0]
    w.doc.move_notes([first.id], 0.0, 1)
    steps["편집"] = w.doc.score.notes()[0].pitch == first.pitch + 1
    assert w.save()
    folder = w.session.folder.root
    before = [(n.id, n.start, n.end, n.pitch) for n in w.doc.score.notes()], (w.doc.lyrics.text, dict(w.doc.lyrics.alignment.links))
    w.close()
    w2 = window("r2")
    assert w2.open_project(str(folder))
    wait(lambda: w2.session.audio is not None and not w2.session.busy)
    after = [(n.id, n.start, n.end, n.pitch) for n in w2.doc.score.notes()], (w2.doc.lyrics.text, dict(w2.doc.lyrics.alignment.links))
    steps["저장·다시 열기가 같음"] = before == after
    made = {}
    for kind in ("ustx", "ufdata", "midi", "musicxml", "json", "csv", "lrc"):
        files = single.build(kind, w2.doc.project, ExportOptions())
        made[kind] = [len(f.data) for f in files]
    steps["내보내기(바이트)"] = made
    w2.doc.mark_saved(w2.doc.file_path or "")
    w2.close()
    ok = steps["저장·다시 열기가 같음"] and steps["이은 음절"] == 5 and steps["편집"] and all(all(v) and v for v in made.values()) and not errors and not tried
    print(json.dumps({"version": __version__, "ok": ok, "steps": steps, "error_boxes": errors, "network_attempts": len(tried), "blocked": BLOCKED, "display": "offscreen"}, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
