"""화음 보호 구간의 버전 왕복 시험 (v0.7.4.3): 저장할 때마다 그 버전의 코드로 만든 메인 창을 따로 띄운다.

    git archive <커밋> amp | tar -x -C <폴더>
    QT_QPA_PLATFORM=offscreen python -m amp.devtools.protect_roundtrip --old 0.7.4=<폴더> --old 0.7.4.1=<폴더> --old 0.7.4.2=<폴더>

구버전은 배포판 설치 파일이 아니라 그 커밋의 파이썬 코드다. 소리·음표·가사는 모두 합성이고 임시 폴더에서만 쓴다.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

LYRICS_OLD, LYRICS_NEW = "가 나 다", "바 꾼 말"


# --- 한 버전의 창에서 하는 일. PYTHONPATH로 고른 amp를 쓴다 --------------------------------------------


def _wait(app, cond, seconds: float = 30.0) -> None:
    end = time.monotonic() + seconds
    while not cond():
        if time.monotonic() > end:
            raise TimeoutError("창이 제때 끝나지 않았습니다")
        app.processEvents()
        time.sleep(0.005)


def _window(tmp: Path):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication, QMessageBox

    app = QApplication.instance() or QApplication([])
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp / "settings"))
    said = []
    for k in ("question", "warning", "information", "critical"):
        setattr(QMessageBox, k, staticmethod(lambda *a, **_k: (said.append(a[2] if len(a) > 2 else ""), QMessageBox.StandardButton.Yes)[1]))
    from amp.app.main_window import MainWindow

    w = MainWindow(recovery_dir=str(tmp / "recovery"), autosave_interval_ms=3_600_000, projects_root=str(tmp / "projects"))
    w.show()
    return app, w, said


def _open(app, w, root: str) -> None:
    if not w.session.open_folder(root):
        raise RuntimeError("프로젝트를 열지 못했습니다")
    _wait(app, lambda: not w.session.busy)
    for _ in range(20):
        app.processEvents()


def _content(h) -> dict:
    r = h.current()
    return {"notes": [[(n.start, n.end, n.pitch) for n in v.notes] for v in r.voices], "lyrics": [" ".join(s.text for s in v.lyrics.text.syllables) for v in r.voices],
            "spans": [[s.span_id, s.start, s.end, s.kind, s.status, list(s.voice_ids)] for s in getattr(r, "protect", None).spans] if hasattr(r, "protect") else None,
            "gone": sorted(k for k in r.marks if k.startswith("gone:"))}  # 0.7.4.3이 적는 '사용자가 지운 자동 음표'. 구버전은 뜻을 모른 채 들고 있는다


def step(name: str, root: str, tmp: Path) -> dict:
    app, w, said = _window(tmp)
    import amp

    out = {"version": amp.__version__}
    h = w.harmony
    if name == "create":
        import numpy as np
        import soundfile as sf

        from amp.core.model import Note
        from amp.engine.harmony.analysis import AutoVoice, HarmonySettings, NoteInfo, RegionResult

        sr = 22050
        t = np.arange(sr * 5) / sr
        wav = tmp / "합성음.wav"
        sf.write(wav, 0.2 * np.sin(2 * np.pi * 220 * t) + 0.15 * np.sin(2 * np.pi * 330 * t), sr)
        w.session.create_from_audio(str(wav))
        _wait(app, lambda: w.session.folder is not None and not w.session.busy)
        voices = []
        for k, base in enumerate((60, 67)):
            f, ns, info = np.full(321, np.nan, np.float32), [], {}
            for i, (a, b) in enumerate(((1.0, 1.7), (2.0, 2.6), (3.0, 3.8))):
                p = base + (0, 2, 4)[i]
                f[int(a * 100) - 80:int(b * 100) - 80] = 440 * 2 ** ((p - 69) / 12)
                ns.append(Note(f"r1v{k}n{i}", a, b, p, confidence=0.8))
                info[ns[-1].id] = NoteInfo(0.8, ())
            voices.append(AutoVoice(f"r1a{k}", f"Voice {k + 1:02d}", f, np.where(np.isfinite(f), 0.8, 0).astype(np.float32), np.zeros(321, np.uint8), tuple(ns), info))
        h.add_region(RegionResult("r1", 0.8, 4.0, 80, tuple(voices), (), HarmonySettings(), {"model": {"id": "harmonic_v2", "name": "합성", "version": "1"}}))
        for v, spans in zip(h.current().voices, (((1.72, 1.98, "breath"), (2.62, 2.98, "rest")), ((1.72, 1.98, "breath"),))):
            h.select_voice(v.voice_id)
            h.set_active(True)
            h.apply_lyrics(LYRICS_OLD)
            for a, b, kind in spans:
                w.protect.add(a, b, kind)
        h.doc.delete_notes([h.doc.score.notes()[-1].id])  # 둘째 성부의 마지막 자동 음표를 지운다
        out["root"] = str(w.session.folder.root)
    else:
        _open(app, w, root)
        h.set_active(True)
    if name == "lyrics":  # 첫 성부의 가사를 고친다
        h.select_voice(h.current().voices[0].voice_id)
        h.apply_lyrics(LYRICS_NEW)
    elif name == "drop_one":  # 보호 구간 하나를 지운다
        w.protect.delete([w.protect.spans()[0].span_id])  # 고른 성부에 보이는 것만 지울 수 있다
    elif name == "clear":  # 보이는 성부마다 모두 지운다
        for v in h.current().voices:
            h.select_voice(v.voice_id)
            w.protect.delete([s.span_id for s in w.protect.spans()])
    elif name in ("restore", "later"):
        d = w.protect_recovery.dlg
        out["dialog"] = None if d is None else {"title": d.windowTitle(), "rows": d.table.rowCount(), "picked": sum(map(len, d.picked().values())),
                                                  "evidence": sorted({r.lost.evidence for r in w.doc.project.harmony.regions if r.lost is not None})}
        if d is not None:
            (d.put if name == "restore" else d.later).click()
    out["dirty"] = w.doc.is_dirty
    if name not in ("look", "later"):
        out["saved"] = bool(w.save())
    out |= _content(h) | {"messages": [x for x in said if x]}
    if hasattr(w, "protect_recovery"):
        out["asks"] = w.protect_recovery.dlg is not None and w.protect_recovery.dlg.isVisible()
    w.session.close()
    return out


# --- 왕복 -----------------------------------------------------------------------------


def run(where: str, name: str, root: str, tmp: Path) -> dict:
    env = {**os.environ, "PYTHONPATH": where, "QT_QPA_PLATFORM": os.environ.get("QT_QPA_PLATFORM", "offscreen"), "PYTHONUTF8": "1"}
    p = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--step", name, "--root", root, "--tmp", str(tmp)], capture_output=True, text=True, env=env, cwd=str(tmp), encoding="utf-8", timeout=120)
    line = next((x for x in reversed(p.stdout.splitlines()) if x.startswith("RESULT ")), None)
    if p.returncode or line is None:
        raise RuntimeError(f"{name} 실패: {p.stderr[-1500:]}")
    return json.loads(line[7:])


def roundtrip(new: str, version: str, old: str) -> list[tuple[str, bool, str]]:
    """(확인한 것, 통과, 참고)."""
    out = []
    with tempfile.TemporaryDirectory(prefix="protect-roundtrip-") as d:
        tmp = Path(d)
        a = run(new, "create", "", tmp)
        root = a["root"]
        out.append((f"{a['version']}에서 저장", a["saved"] and len(a["spans"]) == 3 and len(a["gone"]) == 1, f"보호 구간 {len(a['spans'])}개, 지운 음표 표시 {len(a['gone'])}개"))
        knows = version == "0.7.4.2"
        b = run(old, "lyrics", root, tmp)
        out.append((f"{b['version']} 창에서 열어 가사 수정·저장", b["version"] == version and b["saved"] and b["lyrics"][0] == LYRICS_NEW, f"메시지 {len(b['messages'])}개"))
        if knows:
            c = run(new, "look", root, tmp)
            out.append(("다시 열어도 보호 구간이 그대로고 묻지 않는다", c["spans"] == a["spans"] and not c["asks"] and c["lyrics"][0] == LYRICS_NEW, ""))
            out.append((f"{version}가 저장해도 지운 음표의 표시가 남는다", c["gone"] == a["gone"], f"{len(c['gone'])}개"))
            run(new, "resave", root, tmp)
            b = run(old, "drop_one", root, tmp)
            c = run(new, "look", root, tmp)
            out.append((f"{version}에서 하나를 지우고 저장 → 지운 채로 열린다", c["spans"] == b["spans"] and len(c["spans"]) == 2 and not c["asks"], f"남은 {len(c['spans'])}개"))
            run(new, "resave", root, tmp)
            run(old, "clear", root, tmp)
            c = run(new, "later", root, tmp)
            ok = c["spans"] == [] and c["dialog"] is not None and c["dialog"]["picked"] == 0 and c["dialog"]["evidence"] == ["unclear"]
            out.append((f"{version}에서 모두 비우고 저장 → 저절로 되돌리지 않고 확인만 청한다", ok, str(c["dialog"])))
            return out
        region = Path(root) / "analysis/harmony/region_001/region.json"
        out.append((f"{version}가 저장하면 보호 구간이 사라진다 (결함 재현)", "protect" not in json.loads(region.read_text(encoding="utf-8")), ""))
        files = {p: p.read_bytes() for p in (Path(root) / "analysis").rglob("*") if p.is_file()}
        c = run(new, "later", root, tmp)
        same = files == {p: p.read_bytes() for p in (Path(root) / "analysis").rglob("*") if p.is_file()}
        out.append(("새 버전에서 열면 알려 주고, 나중에 정하면 파일이 그대로다", c["dialog"] is not None and same and not c["dirty"], str(c["dialog"])))
        out.append((f"{version}가 저장해도 지운 음표의 표시가 남는다", c["gone"] == a["gone"], f"{len(c['gone'])}개"))
        c = run(new, "restore", root, tmp)
        out.append(("보호 구간만 되돌아온다", c["spans"] == a["spans"], f"{len(c['spans'])}개"))
        out.append(("구버전에서 고친 가사와 음표는 그대로다", c["lyrics"] == b["lyrics"] and c["notes"] == b["notes"], c["lyrics"][0]))
        c = run(new, "look", root, tmp)
        out.append(("저장하고 다시 열어도 같고 묻지 않는다", c["spans"] == a["spans"] and c["lyrics"] == b["lyrics"] and not c["asks"], ""))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--old", action="append", default=[], metavar="버전=폴더")
    ap.add_argument("--step")
    ap.add_argument("--root", default="")
    ap.add_argument("--tmp", default="")
    a = ap.parse_args()
    if a.step:
        print("RESULT " + json.dumps(step(a.step, a.root, Path(a.tmp)), ensure_ascii=False), flush=True)
        os._exit(0)  # 창을 닫는 순서에 기대지 않는다
    new, bad = str(Path(__file__).resolve().parents[2]), 0
    for x in a.old:
        version, folder = x.split("=", 1)
        print(f"\n### 0.7.4.3 → {version} → 0.7.4.3\n\n| 확인 | 결과 | 참고 |\n|---|---|---|")
        for what, ok, note in roundtrip(new, version, str(Path(folder).resolve())):
            bad += not ok
            print(f"| {what} | {'통과' if ok else '실패'} | {note} |", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
