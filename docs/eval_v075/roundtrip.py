"""성부 음원 분리 결과가 든 프로젝트의 버전 왕복 (v0.7.5, T32). 저장할 때마다 그 버전의 코드로 만든 메인 창을 따로 띄운다.

    git archive <커밋> amp | tar -x -C <폴더>
    QT_QPA_PLATFORM=offscreen python docs/eval_v075/roundtrip.py --old 0.7.4.5=<폴더> --old 0.7.4.2=<폴더>

구버전은 설치 파일이 아니라 그 커밋의 파이썬 코드다. 소리·음표·가사·분리 파형은 모두 손으로 만든 것이고 임시 폴더에서만 쓴다. 모델은 돌리지 않는다.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("sonatlas_roundtrip_base", ROOT / "amp/devtools/protect_roundtrip.py")
B = importlib.util.module_from_spec(_spec)  # 창을 여닫는 부분만 함께 쓴다. 0.7.4.2 이전 코드에는 이 파일이 없어 경로로 읽는다
_spec.loader.exec_module(B)

SPANS = ((1.0, 1.7), (2.0, 2.6), (3.0, 3.8))


def files_of(root: str) -> dict[str, str]:
    base = Path(root) / "analysis/harmony/separations"
    return {p.relative_to(base).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in sorted(base.rglob("*")) if p.is_file()}


def notes_of(region) -> list:
    return [[[round(n.start, 3), round(n.end, 3), n.pitch] for n in v.notes] for v in region.voices]


# --- 한 버전의 창에서 하는 일. PYTHONPATH로 고른 amp를 쓴다 --------------------------------------------


def create(app, w, tmp: Path) -> str:
    """두 성부를 분석한 구간, 분리 결과, 첫 성부를 다시 채보해 반영한 상태로 저장한다. 둘째 성부의 첫 음표는 사용자가 고친 것이다."""
    from dataclasses import replace

    import numpy as np
    import soundfile as sf

    from amp.core.model import Note
    from amp.engine.harmony import edits as E
    from amp.engine.harmony import revoice as RV
    from amp.engine.harmony.analysis import AutoVoice, HarmonySettings, NoteInfo, RegionResult
    from amp.project import separation_store as SS
    from tests import separation_fixture as FX

    h, sr = w.harmony, 44100
    t = np.arange(sr * 5) / sr
    hz = lambda p: 440 * 2 ** ((p - 69) / 12)  # noqa: E731
    waves = np.zeros((5, len(t)), np.float32)
    voices = []
    for k, base in enumerate((60, 67)):
        f, ns, info = np.full(321, np.nan, np.float32), [], {}
        for i, (a, b) in enumerate(SPANS):
            p = base + (0, 2, 4)[i]
            f[int(a * 100) - 80:int(b * 100) - 80] = hz(p)
            waves[k] += (0.2 * np.sin(2 * np.pi * hz(p) * t) * ((t >= a) & (t < b))).astype(np.float32)
            ns.append(Note(f"r1v{k}n{i}", a, b, p, confidence=0.8))
            info[ns[-1].id] = NoteInfo(0.8, ())
        voices.append(AutoVoice(f"r1a{k}", f"Voice {k + 1:02d}", f, np.where(np.isfinite(f), 0.8, 0).astype(np.float32), np.zeros(321, np.uint8), tuple(ns), info))
    wav = tmp / "합성음.wav"
    sf.write(wav, waves.sum(0), sr)
    w.session.create_from_audio(str(wav))
    B._wait(app, lambda: w.session.folder is not None and not w.session.busy)
    h.add_region(RegionResult("r1", 0.8, 4.0, 80, tuple(voices), (), HarmonySettings(), {"model": {"id": "harmonic_v2", "name": "합성", "version": "1"}}))
    r = h.current()
    h.select_voice(r.voices[1].voice_id)
    h.set_active(True)
    h.apply_lyrics("가 나 다")
    h.doc.move_notes([h.doc.score.notes()[0].id], 0.0, 1)  # 사용자가 고친 음표

    a, b, src = round(0.8 * sr), round(4.0 * sr), w.session.pitch_source() or {"input_id": "stems:x", "kind": "vocals"}
    rows = [(k, [(x, y, hz(base + (0, 2, 4)[i])) for i, (x, y) in enumerate(SPANS)]) for k, base in enumerate((60, 67))]
    s = FX.make(w.session.folder.paths.harmony, waves=waves[:, a:b], sr=sr, offset=a, rows=rows, sounding=(0, 1), input_id=src["input_id"], input_kind=src["kind"], region_id=r.region_id)
    SS.write_map(s, r.region_id, {0: r.voices[0].voice_id, 1: r.voices[1].voice_id})
    one = FX.f0_result([(0, [(1.0, 1.7, hz(60)), (2.0, 2.3, hz(62)), (2.3, 2.6, hz(63)), (3.0, 3.8, hz(64))])], s.start, s.end)
    v = replace(one.voices[0], voice_id="t1v", notes=tuple(n.with_(id="t1" + n.id) for n in one.voices[0].notes))
    take = RegionResult("t1", s.start, s.end, one.start_frame, (v,), meta={"model": {"id": RV.MODEL_ID, "name": RV.MODEL_NAME, "version": "1"}, "versions_code": {}, "device": "cpu",
                                                                           "separation": {"id": s.sid, "slot": 0}, "input": {"kind": "separated", "id": "x", "hash": "h", "label": "분리 파형 슬롯 1"}})
    SS.save_take(s, 0, {}, take)
    if not h.apply(h.current(), RV.plan(h.current(), h.current().voices[0].voice_id, take, E.PROTECT), "분리 파형 재채보 반영"):
        raise RuntimeError("반영하지 못했습니다")
    return str(w.session.folder.root)


def step(name: str, root: str, tmp: Path) -> dict:
    app, w, said = B._window(tmp)
    import amp

    out, h = {"version": amp.__version__}, w.harmony
    if name == "create":
        root = out["root"] = create(app, w, tmp)
    else:
        B._open(app, w, root)
        h.set_active(True)
    r = h.current()
    out["results"] = [x.result_id for x in r.results]
    if name == "edit":  # 둘째 성부의 가사를 고치고, 캐시를 비우고, 다른 이름으로 저장한다
        h.select_voice(r.voices[1].voice_id)
        h.apply_lyrics("바 꾼 말")
        w.session.clear_cache()
        w.save()
        w.session.save_as(str(tmp / "사본"), "사본")
        B._wait(app, lambda: not w.session.busy and str(w.session.folder.root) != root)
        out["copy"] = str(w.session.folder.root)
    elif name in ("whole", "back"):  # 구간 전체에 반영: 한 성부만 있는 결과(구버전에서) / 처음 분석 결과(되찾기)
        from amp.engine.harmony import edits as E

        res = r.result("t1" if name == "whole" else "r1")
        h.apply(r, E.apply_result(r, res, E.PROTECT))  # 0.7.4.2는 결과를 알려 주지 않는다. 음표로 확인한다
    if name not in ("look", "refused"):
        out["saved"] = bool(w.save())
    if name == "refused":  # 새 버전은 한 성부만 있는 결과를 구간 전체에 반영하지 않는다
        from amp.core.errors import EditError
        from amp.engine.harmony import edits as E

        try:
            E.apply_result(r, r.result("t1"), E.PROTECT)
            out["blocked"] = False
        except EditError as e:
            out["blocked"] = str(e)
    if hasattr(h, "sep"):
        c = h.sep
        c.reload()
        s = c.sep
        out["map"] = c.mapping() if s is not None else None
        B._wait(app, lambda: s is None or bool(c._waves.get(s.sid)))
        out["waves"] = {i: x if isinstance(x, str) else "읽음" for i, x in c._waves[s.sid].items()} if s is not None else {}
        out["take"] = s is not None and c.take(0) is not None
    r = h.current()
    out |= {"notes": notes_of(r), "lyrics": [" ".join(x.text for x in v.lyrics.text.syllables) for v in r.voices], "messages": [x for x in said if x]}
    w.session.close()
    return out


# --- 왕복 -----------------------------------------------------------------------------


def run(where: str, name: str, root: str, tmp: Path) -> dict:
    env = {**os.environ, "PYTHONPATH": where, "QT_QPA_PLATFORM": os.environ.get("QT_QPA_PLATFORM", "offscreen"), "PYTHONUTF8": "1"}
    p = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--step", name, "--root", root, "--tmp", str(tmp)], capture_output=True, text=True, env=env, cwd=str(tmp), encoding="utf-8",
                       timeout=180)
    line = next((x for x in reversed(p.stdout.splitlines()) if x.startswith("RESULT ")), None)
    if p.returncode or line is None:
        raise RuntimeError(f"{name} 실패: {p.stderr[-1500:]}")
    return json.loads(line[7:])


def roundtrip(version: str, old: str) -> list[tuple[str, bool, str]]:
    """(확인한 것, 통과, 참고)."""
    new, out = str(ROOT), []
    with tempfile.TemporaryDirectory(prefix="sep-roundtrip-") as d:
        tmp = Path(d)
        a = run(new, "create", "", tmp)
        root, before = a["root"], files_of(a["root"])
        out.append((f"{a['version']}에서 분리 결과·재채보 반영을 저장", a["saved"] and len(a["notes"][0]) == 4 and a["notes"][1][0][2] == 68, f"분리 폴더의 파일 {len(before)}개"))
        b = run(old, "edit", root, tmp)
        out.append((f"{b['version']}에서 열기, 가사 수정, 캐시 비우기, 저장", b["version"] == version and b["saved"] and b["lyrics"][1] == "바 꾼 말" and b["notes"] == a["notes"], f"메시지 {len(b['messages'])}개"))
        out.append((f"{version}가 분리 폴더를 건드리지 않음", files_of(root) == before, "해시 같음"))
        out.append((f"{version}의 다른 이름으로 저장에도 분리 폴더가 따라감", files_of(b["copy"]) == before, ""))
        for where, r in (("원래 프로젝트", root), ("사본", b["copy"])):
            c = run(new, "look", r, tmp)
            ok = c["notes"] == a["notes"] and c["lyrics"][1] == "바 꾼 말" and c["map"] == a["map"] and c["take"] and len(c["waves"]) >= 2 and set(c["waves"].values()) == {"읽음"}
            out.append((f"다시 {a['version']}에서 {where}: 음표·가사, 파형, 슬롯 대응, 재채보 결과", ok, f"파형 {len(c['waves'])}개 읽음"))
        c = run(new, "refused", root, tmp)
        out.append((f"{a['version']}는 한 성부만 있는 결과를 구간 전체에 반영하지 않음", bool(c["blocked"]), str(c["blocked"])))
        b = run(old, "whole", root, tmp)
        n = lambda x: [len(v) for v in x["notes"]]  # noqa: E731
        lost = sum(y not in [z for v in b["notes"] for z in v] for v in a["notes"] for y in v)
        kept = any(y == a["notes"][1][0] for v in b["notes"] for y in v)
        out.append((f"[유실 위험] {version}에서 그 결과를 구간 전체에 반영하고 저장", lost > 0 and kept, f"성부별 음표 {n(a)} → {n(b)}, 사라진 음표 {lost}개, 고친 음표는 {'남음' if kept else '사라짐'}"))
        c = run(new, "back", root, tmp)
        again = [z for v in c["notes"] for z in v]
        out.append((f"[복구] {a['version']}에서 보관된 처음 분석 결과를 다시 반영", all(y in again for y in a["notes"][1]) and files_of(root).keys() == before.keys(),
                    f"성부별 음표 {n(c)}, 둘째 성부의 음표 {sum(y in again for y in a['notes'][1])}/{len(a['notes'][1])}개가 돌아옴"))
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
    bad = 0
    for x in a.old:
        version, folder = x.split("=", 1)
        print(f"\n### {version}\n\n| 확인 | 결과 | 참고 |\n|---|---|---|")
        for what, ok, note in roundtrip(version, str(Path(folder).resolve())):
            bad += not ok
            print(f"| {what} | {'통과' if ok else '실패'} | {note} |", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
