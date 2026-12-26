"""경계 보정본이 든 프로젝트를 이전 버전에서 열고 저장하고 지운다 (v0.7.5.2, T55).

    python docs/eval_v0752/fixed.py --old 0.7.5.1=<폴더> --old 0.7.5=<폴더> --old 0.7.4.5=<폴더>

이 버전의 창에서 손으로 만든 분리 결과(30초 경계 한 곳에서 튐)를 고쳐 저장한다. 이전 버전에서 열어 목록과 파형을 읽고 저장한 뒤 이 버전에서 다시 연다. 분리 기능이 있는 버전에서는 결과를 지워 남는 파일이 없는지도 본다.
모델은 돌리지 않는다. 이전 버전은 설치 파일이 아니라 그 커밋의 파이썬 코드다. 임시 폴더에서만 쓴다.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("sonatlas_joined", ROOT / "docs/eval_v0751/joined.py")
J = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(J)
B = J.B
SR = 44100


def step(name: str, root: str, tmp: Path) -> dict:
    app, w, said = B._window(tmp)
    import amp

    out = {"version": amp.__version__}
    if name == "make":
        import numpy as np
        import soundfile as sf

        sys.path.insert(0, str(ROOT))
        from amp.project import separation_store as SS
        from tests import separation_fixture as FX
        from tests.test_patches import scene

        waves, _mix, at = scene(SR)
        y = np.pad(waves.sum(0), (SR, SR)).astype(np.float32)
        sf.write(tmp / "합성음.wav", np.stack([y, y], 1), SR, subtype="FLOAT")
        w.create_project_from_audio(str(tmp / "합성음.wav"), None, "copy")
        B._wait(app, lambda: w.session.audio is not None and not w.session.busy and w.runner.active_count == 0)
        s = FX.make(w.session.folder.paths.harmony, waves, SR, SR, sounding=(0, 1))
        p = s.folder / SS.META
        n = waves.shape[1]
        p.write_text(json.dumps({**json.loads(p.read_text(encoding="utf-8")), "window": {"selection": [SR, SR + n], "read": [SR, SR + n]}, "joins": [{"sample": at, "perm": [0, 1, 2, 3, 4], "short": False}]},
                                ensure_ascii=False), encoding="utf-8")
        c = w.harmony.sep
        c.reload(s.sid)
        w.harmony.set_active(True)
        c.page.fix.click()
        B._wait(app, lambda: not c._fixing)
        out["fix_text"] = c.page.fix_state.text()
    else:
        B._open(app, w, root)
    c = getattr(w.harmony, "sep", None)
    if c is not None:
        B._wait(app, lambda: c.sep is not None and bool(c._waves.get(c.sep.sid)))
        out["first"] = c.sep.sid
        out["items"] = {x.sid: J.digest(x) for x in list(c.items)}
        if name == "remove":
            from PySide6.QtWidgets import QMessageBox

            QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes)
            c.remove()
            out["left"] = len(c.items)
    if name not in ("check",):
        out["saved"] = w.save()
    out |= {"root": str(w.session.folder.root), "said": said}
    w.session.close()
    return out


def run(where: str, name: str, root: str, tmp: Path) -> dict:
    tmp.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONPATH": where, "QT_QPA_PLATFORM": "offscreen", "PYTHONUTF8": "1"}
    p = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--step", name, "--root", root, "--tmp", str(tmp)], capture_output=True, text=True, env=env, cwd=str(tmp), encoding="utf-8", timeout=200)
    line = next((x for x in reversed(p.stdout.splitlines()) if x.startswith("RESULT ")), None)
    if p.returncode or line is None:
        raise RuntimeError(f"{name} 실패: {p.stderr[-2500:]}")
    return json.loads(line[7:])


def main() -> int:
    q = argparse.ArgumentParser()
    q.add_argument("--old", action="append", default=[])
    q.add_argument("--step")
    q.add_argument("--root", default="")
    q.add_argument("--tmp")
    ns = q.parse_args()
    if ns.step:
        print("RESULT " + json.dumps(step(ns.step, ns.root, Path(ns.tmp)), ensure_ascii=False))
        return 0
    bad = 0
    with tempfile.TemporaryDirectory() as d:
        t = Path(d)
        a = run(str(ROOT), "make", "", t / "make")
        files = J.tree(a["root"])
        first, second = a["items"]
        assert second == first + "+fix" and a["items"][first] != a["items"][second], a
        print(f"만든 버전 {a['version']}: 원본과 보정본, 파일 {len(files)}개\n")
        print("| 이전 버전 | 보이는 분리 결과 | 저장 뒤 분리 폴더 | 이 버전에서 다시 열기 | 그 버전에서 결과를 지운 뒤 | 판정 |\n|---|---|---|---|---|---|")
        for i, x in enumerate(ns.old):
            v, where = x.split("=", 1)
            root = str(t / f"p{i}" / Path(a["root"]).name)
            shutil.copytree(a["root"], root)
            b = run(where, "open", root, t / f"o{i}")
            same = J.tree(root) == files
            c = run(str(ROOT), "check", root, t / f"c{i}")
            see = "items" in b
            ok = [b["version"] == v, not see or b["items"] == {first: a["items"][first]}, same, c["items"] == a["items"] and c["first"] == first]
            gone = "기능 없음"
            if see:
                r = run(where, "remove", root, t / f"r{i}")
                left = J.tree(root)
                ok.append(r["left"] == 0 and not left)
                gone = f"남은 파일 {len(left)}개"
            bad += not all(ok)
            print(f"| {v} | {'원본만, 파형 같음' if see and ok[1] else '다름' if see else '기능 없음'} | {'파일까지 같음' if same else '다름'} | {'원본과 보정본 모두 같음, 처음 고른 것은 원본' if ok[3] else '다름'} | {gone} | {'통과' if all(ok) else '실패'} |")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
