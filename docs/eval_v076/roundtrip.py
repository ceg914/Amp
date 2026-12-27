"""성부 가사의 원문·잠금·지운 가사·초안이 구버전 왕복에서 남는지 본다 (v0.7.6, T62·T76).

    git archive <커밋> amp | tar -x -C <폴더>
    QT_QPA_PLATFORM=offscreen python docs/eval_v076/roundtrip.py --old 0.7.4=<폴더> … --old 0.7.5.2=<폴더>

저장할 때마다 그 버전의 코드로 메인 창을 따로 띄운다. 구버전은 설치 파일이 아니라 그 커밋의 파이썬 코드다. 소리와 가사는 손으로 만든 것이고 임시 폴더에서만 쓴다."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("sonatlas_roundtrip_base", ROOT / "amp/devtools/protect_roundtrip.py")
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)
RAW = "  가 나  Ｄa \n\n라 마"
AFTER = "  가 나  Ｄa "  # '라 마'를 지운 뒤


def content(h) -> dict:
    out = []
    for v in h.current().voices:
        st = v.lyrics
        g = getattr(st, "guard", None)
        row = {"id": v.voice_id, "text": st.text.text, "times": [[s.text, t.start, t.end] for s in st.text.syllables for t in [st.alignment.timing(s.id)]],
               "links": [[s.text, len(st.alignment.links.get(s.id, ()))] for s in st.text.syllables], "pron": [[s.text, st.pronunciation[s.id].text] for s in st.text.syllables if s.id in st.pronunciation]}
        if g is not None:
            row |= {"raw": g.raw, "locked": [s.text for s in st.text.syllables if s.id in g.locks], "removed": [[r.text, r.start, r.end] for r in g.removed]}
        out.append(row)
    return {"voices": out}


def files(root: str) -> dict:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(Path(root).rglob("*")) if p.is_file() and "cache" not in p.parts}


def step(name: str, root: str, tmp: Path) -> dict:
    app, w, said = B._window(tmp)
    import amp

    h, out = w.harmony, {"version": amp.__version__}
    if name == "make":
        import numpy as np
        import soundfile as sf

        from amp.core.model import Note
        from amp.engine.harmony.analysis import AutoVoice, HarmonySettings, NoteInfo, RegionResult
        from amp.lyrics import draft as DR
        from amp.lyrics import guard, linking, ops, pronunciation
        from amp.project import voice_lyrics as VL

        sr = 22050
        t = np.arange(sr * 5) / sr
        sf.write(tmp / "합성음.wav", 0.2 * np.sin(2 * np.pi * 220 * t), sr)
        w.session.create_from_audio(str(tmp / "합성음.wav"))
        B._wait(app, lambda: w.session.folder is not None and not w.session.busy)
        voices = []
        for k, base in enumerate((60, 67)):
            f, ns, info = np.full(321, np.nan, np.float32), [], {}
            for i in range(5):
                ns.append(Note(f"v{k}n{i}", 1.0 + 0.5 * i, 1.4 + 0.5 * i, base + i, confidence=0.8))
                info[ns[-1].id] = NoteInfo(0.8, ())
            voices.append(AutoVoice(f"a{k}", f"Voice {k + 1:02d}", f, np.zeros(321, np.float32), np.zeros(321, np.uint8), tuple(ns), info))
        h.add_region(RegionResult("r1", 0.8, 4.0, 80, tuple(voices), (), HarmonySettings(), {"model": {"id": "harmonic_v2", "name": "합성", "version": "1"}}))
        h.set_active(True)
        h.select_voice(h.current().voices[0].voice_id)
        h.apply_lyrics(RAW)
        ids = [s.id for s in h.doc.lyrics.text.syllables]
        push = h.doc.push_lyrics
        push(linking.link_sequential(h.doc.lyrics, ids, h.doc.score.notes()), "잇기")
        push(ops.set_times(h.doc.lyrics, {i: (1.0 + 0.5 * k, 1.4 + 0.5 * k) for k, i in enumerate(ids)}), "시각")
        push(pronunciation.set_user(h.doc.lyrics, ids[1], "낙"), "발음")
        push(guard.lock(h.doc.lyrics, ids[:2]), "잠금")
        h.apply_lyrics(AFTER)
        v = h.current().voices[0]
        VL.put(w.session.folder.paths.harmony, DR.new(DR.ASR, region_id=h.current().region_id, voice_id=v.voice_id, voice_name=v.name, start=0.8, end=4.0, input={"source": DR.SLOT, "wave": "S0"}, axis={}, lyrics=v.lyrics))
        out["root"] = str(w.session.folder.root)
    else:
        B._open(app, w, root)
        h.set_active(True)
        h.select_voice(h.current().voices[0].voice_id)
    if name == "edit":  # 구버전에서 할 만한 일: 잠근 음절의 시각과 다음 말을 고친다
        from amp.lyrics import ops

        sid = h.doc.lyrics.text.syllables[0].id
        h.doc.push_lyrics(ops.set_times(h.doc.lyrics, {sid: (1.1, 1.3)}), "시각")
        h.apply_lyrics("가 나 바\n사")
    if name == "copy":
        w.save()
        w.session.save_as(str(tmp / "사본"), "사본")
        B._wait(app, lambda: not w.session.busy and str(w.session.folder.root) != root)
        out["root"] = str(w.session.folder.root)
    elif name != "look":
        out["saved"] = bool(w.save())
    out |= content(h) | {"messages": [x for x in said if x]}
    try:
        from amp.project import voice_lyrics as VL

        out["drafts"] = len(VL.listing(w.session.folder.paths.harmony))
    except ImportError:  # 구버전
        pass
    w.session.close()
    return out


def run(where: str, name: str, root: str, tmp: Path) -> dict:
    env = {**os.environ, "PYTHONPATH": where, "QT_QPA_PLATFORM": os.environ.get("QT_QPA_PLATFORM", "offscreen"), "PYTHONUTF8": "1"}
    p = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--step", name, "--root", root, "--tmp", str(tmp)], capture_output=True, text=True, env=env, cwd=str(tmp), encoding="utf-8", timeout=240)
    line = next((x for x in reversed(p.stdout.splitlines()) if x.startswith("RESULT ")), None)
    if p.returncode or line is None:
        raise RuntimeError(f"{name} 실패: {p.stderr[-2500:]}")
    return json.loads(line[7:])


def case(version: str, old: str, made: str, base: dict) -> tuple[str, list[str]]:
    bad = []
    ok = lambda name, good, why="": bad.append(f"{version}: {name} {why}") if not good else None  # noqa: E731
    with tempfile.TemporaryDirectory(prefix="lyrics-roundtrip-") as d:
        tmp = Path(d)

        def new(name):
            dst = tmp / name
            shutil.copytree(made, dst)
            return str(dst)

        a = new("저장만")
        x = run(old, "save", a, tmp)
        ok("구버전에서 가사", x["voices"][0]["text"] == base["voices"][0]["text"])
        ok("구버전이 표시를 버림", version == "이 버전" or b'"voice_lyrics"' not in (Path(a) / "analysis/harmony/region_001/region.json").read_bytes())
        was = files(a)
        y = run(str(ROOT), "look", a, tmp)
        ok("저장만 한 뒤", y["voices"] == base["voices"], json.dumps(y["voices"][0], ensure_ascii=False))
        ok("열기만 했을 때 파일", files(a) == was)
        ok("초안", y["drafts"] == 1)
        run(str(ROOT), "save", a, tmp)
        ok("다시 저장한 뒤", run(str(ROOT), "look", a, tmp)["voices"] == base["voices"])
        b = new("고침")
        run(old, "edit", b, tmp)
        y = run(str(ROOT), "look", b, tmp)
        v = y["voices"][0]
        ok("고친 뒤: 구버전의 편집", v["text"] == "가 나 바\n사" and v["times"][0][1:] == [1.1, 1.3], json.dumps(v, ensure_ascii=False))
        ok("고친 뒤: 잠금·지운 가사", v["locked"] == ["가", "나"] and v["removed"] == base["voices"][0]["removed"], json.dumps(v, ensure_ascii=False))
        c = run(old, "copy", new("사본전"), tmp)["root"]
        y = run(str(ROOT), "look", c, tmp)
        ok("다른 이름으로 저장", y["voices"] == base["voices"] and y["drafts"] == 1)
    return version, bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", action="append", default=[], metavar="버전=폴더")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--step")
    ap.add_argument("--root", default="")
    ap.add_argument("--tmp", default="")
    a = ap.parse_args()
    if a.step:
        print("RESULT " + json.dumps(step(a.step, a.root, Path(a.tmp)), ensure_ascii=False), flush=True)
        os._exit(0)
    with tempfile.TemporaryDirectory(prefix="lyrics-roundtrip-") as d:
        base = run(str(ROOT), "make", "", Path(d))
        v = base["voices"][0]
        assert v["raw"] == AFTER and v["locked"] == ["가", "나"] and [r[0] for r in v["removed"]] == ["라 마"], v
        with ThreadPoolExecutor(a.jobs) as ex:
            got = list(ex.map(lambda x: case(x.split("=", 1)[0], str(Path(x.split("=", 1)[1]).resolve()), base["root"], base), a.old))
    print("| 구버전 | 저장만 | 가사를 고치고 저장 | 다른 이름으로 저장 |\n|---|---|---|---|")
    for version, bad in got:
        cell = lambda *ks: "실패" if any(k in b for b in bad for k in ks) else "남음"  # noqa: E731
        print(f"| {version} | {cell('저장만', '열기만', '초안', '다시 저장', '구버전에서', '버림')} | {cell('고친 뒤')} | {cell('다른 이름')} |")
    bad = [b for _v, bs in got for b in bs]
    print("\n".join(["", "어긋난 것:", *bad]) if bad else "\n어긋난 것 없음")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
