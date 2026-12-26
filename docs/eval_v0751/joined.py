"""겹쳐 이은 분리 결과가 든 프로젝트를 구버전에서 열고 저장한다 (v0.7.5.1).

    SONATLAS_VESPA_TRANSCRIBER_DIR=… SONATLAS_VESPA_HEAD_DIR=… python docs/eval_v0751/joined.py --old 0.7.5=<폴더> --old 0.7.4.5=<폴더>

이 버전의 창에서 34초 합성음을 실제 가중치로 분리하고(공식 방식), 앱에서는 고를 수 없는 겹쳐 잇기의 결과를 엔진으로 하나 더 만들어 저장한다. 구버전 창에서 열어 목록·파형·이은 자리를 읽고 저장한 뒤, 이 버전에서 다시 연다.
구버전은 설치 파일이 아니라 그 커밋의 파이썬 코드다. 임시 폴더에서만 쓴다.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("sonatlas_roundtrip_base", ROOT / "amp/devtools/protect_roundtrip.py")
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)
SR = 44100
TMO = 180


def tree(root: str) -> dict[str, str]:
    b = Path(root) / "analysis/harmony/separations"
    return {p.relative_to(b).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in sorted(b.rglob("*")) if p.is_file()}


def digest(s) -> str:
    return hashlib.sha256(b"".join(s.read(k).tobytes() for k in range(5))).hexdigest()[:16]


def step(name: str, root: str, tmp: Path) -> dict:
    app, w, said = B._window(tmp)
    import amp

    out = {"version": amp.__version__}
    if name == "make":
        import numpy as np
        import soundfile as sf

        from amp.devtools import voice_sep_cases as CS
        from amp.engine.harmony import joins as J
        from amp.engine.harmony import separate as SP
        from amp.engine.worker_client import run_worker

        y = np.asarray(CS.make("30초 경계", "dev", 0).y, np.float32)[: 34 * SR]
        sf.write(tmp / "합성음.wav", np.stack([y, y], 1), SR, subtype="FLOAT")
        w.create_project_from_audio(str(tmp / "합성음.wav"), None, "copy")
        B._wait(app, lambda: w.session.audio is not None and not w.session.busy and w.runner.active_count == 0)
        c = w.harmony.sep
        w.session.set_vespa_dir("transcriber", os.environ["SONATLAS_VESPA_TRANSCRIBER_DIR"])
        w.session.set_vespa_dir("head", os.environ["SONATLAS_VESPA_HEAD_DIR"])
        w.harmony._refresh_models()
        c.page.set_span(0.0, 34.0)
        c.page.device.setCurrentIndex(c.page.device.findData("cpu"))
        c.page.run.click()
        try:
            B._wait(app, lambda: len(c.items) == 1 and not w.session.busy and w.runner.active_count == 0, TMO)
        except TimeoutError:
            raise RuntimeError(f"분리하지 못했습니다: {c.page.status.text()} / {c.page.model_state.text()} / {c.page.run.isEnabled()} / {said}") from None
        b = SP.run_separation(w.session._pitch_input_job()(), 0.0, 34.0, w.session.folder.paths.harmony, run_worker, os.environ["SONATLAS_VESPA_TRANSCRIBER_DIR"], os.environ["SONATLAS_VESPA_HEAD_DIR"], "cpu", method=J.OVERLAP)
        c.reload(b.sid)
    elif root:
        B._open(app, w, root)
    c = getattr(w.harmony, "sep", None)
    if c is not None:
        B._wait(app, lambda: c.sep is not None and bool(c._waves.get(c.sep.sid)))
        out["items"] = {}
        for x in list(c.items):
            c.select(x.sid)
            B._wait(app, lambda: c.sep.sid == x.sid and bool(c._waves.get(x.sid)))
            out["items"][x.sid] = {"waves": digest(c.sep), "bad": [v for v in c._waves[x.sid].values() if isinstance(v, str)], "joins": [round(j["sample"] / SR, 3) for j in x.meta["joins"]], "text": c.page.info.text().splitlines()[1:2]}
    if name != "check":
        out["saved"] = w.save()
    out["root"] = str(w.session.folder.root)
    out["said"] = said
    w.session.close()
    return out


def run(where: str, name: str, root: str, tmp: Path) -> dict:
    tmp.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONPATH": where, "QT_QPA_PLATFORM": "offscreen", "PYTHONUTF8": "1"}
    p = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--step", name, "--root", root, "--tmp", str(tmp)], capture_output=True, text=True, env=env, cwd=str(tmp), encoding="utf-8", timeout=400)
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
        files = tree(a["root"])
        print(f"만든 버전 {a['version']}: 결과 {len(a['items'])}개, 이은 자리(초) {[x['joins'] for x in a['items'].values()]}, 파일 {len(files)}개\n")
        print("| 구버전 | 분리 결과 목록 | 파형 | 이은 자리 | 저장 뒤 분리 폴더 | 이 버전에서 다시 열기 | 판정 |\n|---|---|---|---|---|---|---|")
        for i, x in enumerate(ns.old):
            v, where = x.split("=", 1)
            root = str(t / f"p{i}" / Path(a["root"]).name)
            shutil.copytree(a["root"], root)
            b = run(where, "open", root, t / f"o{i}")
            same = tree(root) == files
            c = run(str(ROOT), "check", root, t / f"c{i}")
            pick = lambda r, k: {s: q[k] for s, q in r["items"].items()}  # noqa: E731
            see = "items" in b
            ok = [not see or (pick(b, "waves") == pick(a, "waves") and not any(pick(b, "bad").values())), not see or pick(b, "joins") == pick(a, "joins"), same, all(pick(c, k) == pick(a, k) for k in ("waves", "joins", "text")), b["version"] == v]
            bad += not all(ok)
            yes = lambda z: "같음" if z else "다름"  # noqa: E731
            print(f"| {v} | {str(len(b['items'])) + '개' if see else '기능 없음'} | {yes(ok[0]) if see else '-'} | {yes(ok[1]) if see else '-'} | {yes(same)} | {yes(ok[3])} | {'통과' if all(ok) else '실패'} |")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
