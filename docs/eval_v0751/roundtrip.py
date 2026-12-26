"""한 성부만 다시 채보한 결과가 구버전에서 다른 성부를 지우는지 본다 (v0.7.5.1, T42~T44).

    git archive <커밋> amp tests | tar -x -C <폴더>          v0.7.5는 tests도 함께 푼다 (프로젝트를 만들 때 쓴다)
    python docs/eval_v0751/roundtrip.py lost  --maker <0.7.5 폴더> --old 0.7.4=<폴더> --old 0.7.4.5=<폴더>     수정 전 유실 재현
    python docs/eval_v0751/roundtrip.py new   --old …                                                            이 버전에서 새로 만든 프로젝트
    python docs/eval_v0751/roundtrip.py damaged --maker <0.7.5 폴더> --old …                                     구버전이 이미 지운 프로젝트를 이 버전에서 되찾기
    python docs/eval_v0751/roundtrip.py moved --maker <0.7.5 폴더> --old …                                       0.7.5 프로젝트를 이 버전에서 저장해 옮긴 뒤
    python docs/eval_v0751/roundtrip.py back  --maker <0.7.5 폴더> --old …                                       옮긴 프로젝트를 0.7.5로 되돌아가 다른 성부를 다시 채보한 뒤 (남은 위험)

- 저장할 때마다 그 버전의 코드로 메인 창을 따로 띄운다. 구버전은 설치 파일이 아니라 그 커밋의 파이썬 코드다
- 반영은 그 버전의 '분석 결과 반영' 창에서 방식을 고르고 확인을 누른 것과 같은 길로 한다
- 소리·음표·가사·분리 파형은 모두 손으로 만든 것이고 임시 폴더에서만 쓴다. 모델은 돌리지 않는다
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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("sonatlas_roundtrip_base", ROOT / "amp/devtools/protect_roundtrip.py")
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)

SPANS = ((1.0, 1.5), (1.6, 2.1), (2.3, 2.8), (2.9, 3.4), (3.5, 3.9))
BASES = (60, 64, 67, 72)
STEPS = (0, 2, 4, 5, 7)
MODES = ("auto_only", "protect", "replace")
MODE_NAME = {"auto_only": "자동 음표만 교체", "protect": "편집을 보호하며 교체", "replace": "구간 전체 교체"}
FULL, TAKE, AGAIN, OTHER = "r1", "t1", "r2", "t2"


def note_rows(v) -> list:
    return [[round(n.start, 3), round(n.end, 3), n.pitch] for n in sorted(v.notes, key=lambda n: (n.start, n.pitch))]


def links(v) -> list:
    """가사 연결: 음절, 그 음표의 시작(성부에 없는 음표면 None), 확정했는지."""
    at = {n.id: round(n.start, 3) for n in v.notes}
    return [[x.text, at.get(k.note_id), k.confirmed] for x in v.lyrics.text.syllables for k in v.lyrics.alignment.links.get(x.id, ())]


def tree(root: str, sub: str) -> dict[str, str]:
    base = Path(root) / "analysis/harmony"
    return {p.relative_to(base).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in sorted((base / sub).rglob("*")) if p.is_file()}


# --- 한 버전의 창에서 하는 일. PYTHONPATH로 고른 amp를 쓴다 --------------------------------------------


def _full(rid: str, prefix: str):
    """네 성부를 모두 찾은 결과."""
    import numpy as np

    from amp.core.model import Note
    from amp.engine.harmony.analysis import AutoVoice, HarmonySettings, NoteInfo, RegionResult

    voices = []
    for k, base in enumerate(BASES):
        f, ns, info = np.full(321, np.nan, np.float32), [], {}
        for i, (a, b) in enumerate(SPANS):
            p = base + STEPS[i]
            f[round(a * 100) - 80:round(b * 100) - 80] = 440 * 2 ** ((p - 69) / 12)
            ns.append(Note(f"{prefix}v{k}n{i}", a, b, p, confidence=0.8))
            info[ns[-1].id] = NoteInfo(0.8, ())
        voices.append(AutoVoice(f"{prefix}a{k}", f"Voice {k + 1:02d}", f, np.where(np.isfinite(f), 0.8, 0).astype(np.float32), np.zeros(321, np.uint8), tuple(ns), info))
    return RegionResult(rid, 0.8, 4.0, 80, tuple(voices), (), HarmonySettings(), {"model": {"id": "harmonic_v2", "name": "합성", "version": "1"}})


def make(app, w, tmp: Path) -> str:
    """성부 넷. 1: 다시 채보해 반영 · 2: 음표를 고치고 지우고 가사를 이음 · 3: 잠금 · 4: 손대지 않은 자동 음표와 쉼표 보호 구간."""
    from dataclasses import replace

    import numpy as np
    import soundfile as sf

    from amp.lyrics import linking
    from amp.project import separation_store as SS
    from tests import separation_fixture as FX

    h, sr = w.harmony, 44100
    t = np.arange(sr * 5) / sr
    hz = lambda p: 440 * 2 ** ((p - 69) / 12)  # noqa: E731
    waves = np.zeros((5, len(t)), np.float32)
    for k, base in enumerate(BASES):
        for i, (a, b) in enumerate(SPANS):
            waves[k] += (0.1 * np.sin(2 * np.pi * hz(base + STEPS[i]) * t) * ((t >= a) & (t < b))).astype(np.float32)
    wav = tmp / "합성음.wav"
    sf.write(wav, waves.sum(0), sr)
    w.session.create_from_audio(str(wav))
    B._wait(app, lambda: w.session.folder is not None and not w.session.busy)
    h.add_region(_full(FULL, "r1"))
    r = h.current()
    ids = [v.voice_id for v in r.voices]
    h.set_active(True)
    h.select_voice(ids[1])
    h.apply_lyrics("가 나 다 라 마")
    ns = h.doc.score.notes()
    syl = [x.id for x in h.doc.lyrics.text.syllables]  # 앞의 네 음절을 음표와 잇는다. 셋째만 사용자가 확정한 연결이다
    h.doc.push_lyrics(linking.link_sequential(h.doc.lyrics, syl[:4], ns[:4]), "음표와 순서대로 연결")
    h.doc.push_lyrics(linking.confirm_links(h.doc.lyrics, syl[2:3]), "연결 확정")
    h.doc.move_notes([ns[0].id], 0.0, 1)
    h.doc.delete_notes([ns[4].id])
    h.select_voice(ids[3])
    w.protect.add(2.12, 2.28, "rest")
    h.set_voice_field(ids[2], "locked", True) if hasattr(h, "set_voice_field") else h._set_region(h.current().with_voice(replace(h.current().voice(ids[2]), locked=True)))

    a, b, src = round(0.8 * sr), round(4.0 * sr), w.session.pitch_source() or {"input_id": "stems:x", "kind": "vocals"}
    rows = [(k, [(x, y, hz(base + STEPS[i])) for i, (x, y) in enumerate(SPANS)]) for k, base in enumerate(BASES)]
    s = FX.make(w.session.folder.paths.harmony, waves=waves[:, a:b], sr=sr, offset=a, rows=rows, sounding=(0, 1, 2, 3), input_id=src["input_id"], input_kind=src["kind"], region_id=r.region_id)
    SS.write_map(s, r.region_id, dict(enumerate(ids)))
    take_one(h, s, 0, TAKE, [(1.0, 1.5, 60), (1.6, 1.8, 62), (1.8, 2.1, 63), (2.3, 2.8, 64), (2.9, 3.4, 65), (3.5, 3.9, 67)])
    return str(w.session.folder.root)


def take_one(h, s, slot: int, rid: str, rows) -> None:
    """슬롯 하나를 다시 채보한 결과를 만들어 그 순서의 성부에 반영한다."""
    from dataclasses import replace

    from amp.engine.harmony import edits as E
    from amp.engine.harmony import revoice as RV
    from amp.engine.harmony.analysis import RegionResult
    from amp.project import separation_store as SS
    from tests import separation_fixture as FX

    one = FX.f0_result([(0, [(a, b, 440 * 2 ** ((p - 69) / 12)) for a, b, p in rows])], s.start, s.end)
    v = replace(one.voices[0], voice_id=f"{rid}v", notes=tuple(n.with_(id=rid + n.id) for n in one.voices[0].notes))
    take = RegionResult(rid, s.start, s.end, one.start_frame, (v,), meta={
        "model": {"id": RV.MODEL_ID, "name": RV.MODEL_NAME, "version": "1"}, "versions_code": {}, "device": "cpu", "separation": {"id": s.sid, "slot": slot},
        "input": {"kind": "separated", "id": f"{s.sid}:{slot}", "hash": s.slots[slot]["sha256"], "label": f"분리 파형 슬롯 {slot + 1}"}})
    SS.save_take(s, slot, {}, take)
    r = h.current()
    plan = RV.plan(r, r.voices[slot].voice_id, take, E.PROTECT)
    if plan.blocked or not h.apply(r, plan, "분리 파형 재채보 반영"):
        raise RuntimeError(f"반영하지 못했습니다: {plan.blocked}")


def _apply(h, w, rid: str, mode: str) -> str:
    """그 버전의 '분석 결과 반영' 창에서 방식을 골라 확인을 누른 것과 같게 한다. 창에 보인 설명을 돌려준다."""
    from amp.app import harmony_controller as C

    shown = []

    def accept(dlg):
        dlg.radios[mode].setChecked(True)
        if hasattr(dlg, "consent") and dlg.plans[mode].needs_consent:
            dlg.consent.setChecked(True)
        shown.append(dlg.preview.text())
        return C.QDialog.DialogCode.Accepted

    old, C.ApplyDialog.exec = C.ApplyDialog.exec, accept
    try:
        h.apply_stored(rid)
    finally:
        C.ApplyDialog.exec = old
    return " / ".join(shown)


def lists(h, w) -> dict:
    """구간 전체의 결과를 고르는 자리마다 보이는 결과 id: 분석 화면, 비교 화면, 내보내기 창."""
    from amp.app import harmony_export_dialog as XD

    h.refresh()
    h.fill_sides() if hasattr(h, "fill_sides") else None
    items = lambda box: [box.itemData(i) for i in range(box.count())]  # noqa: E731
    out = {"분석": items(h.analyze_page.results), "비교": items(h.interval_page.side_a)}
    cls = next((getattr(XD, n) for n in dir(XD) if n.endswith("ExportDialog") and isinstance(getattr(XD, n), type)), None)
    try:
        d = cls(h, w)
        out["내보내기"] = items(d.version)
        d.deleteLater()
    except Exception as e:  # noqa: BLE001 - 창을 만드는 방법이 버전마다 조금 다르다
        out["내보내기"] = f"창을 만들지 못함: {type(e).__name__}: {e}"
    return out


def content(h) -> dict:
    r = h.current()
    by = lambda v: [s for s in getattr(r, "protect", None).spans if not s.voice_ids or v.voice_id in s.voice_ids] if hasattr(r, "protect") else []  # noqa: E731
    return {"voices": [{"id": v.voice_id, "name": v.name, "notes": note_rows(v), "locked": v.locked, "lyrics": " ".join(s.text for s in v.lyrics.text.syllables),
                        "linked": links(v), "spans": len(by(v)), "sources": [list(s) for s in v.sources],
                        "voiced": int(__import__("numpy").isfinite(v.curve.f0_hz).sum()) if v.curve is not None else 0} for v in r.voices],
            "results": [x.result_id for x in r.results], "takes": [x.result_id for x in getattr(r, "takes", ())], "active": r.active_result,
            "gone": sorted(k for k in r.marks if k.startswith("gone:")), "marks": len(r.marks)}


def step(name: str, root: str, tmp: Path, arg: str) -> dict:
    app, w, said = B._window(tmp)
    import amp

    out, h = {"version": amp.__version__}, w.harmony
    if name == "make":
        root = out["root"] = make(app, w, tmp)
    else:
        B._open(app, w, root)
        h.set_active(True)
    out["opened"] = content(h)
    out["missing"] = [list(r.missing) for r in w.doc.project.harmony.regions]
    if name in ("apply", "edit"):
        out["lists"] = lists(h, w)
    if name == "apply":  # 한 성부 결과가 목록에 있으면 구간 전체에 반영한다
        rid, mode = arg.split(":")
        out["found"] = rid in out["lists"]["분석"]
        if out["found"]:
            out["dialog"] = _apply(h, w, rid, mode)
    elif name == "edit":  # 구버전에서 할 만한 일: 재채보한 성부의 음표 하나를 지우고, 가사를 고치고, 캐시를 비우고, 다른 이름으로도 저장한다
        ids = [v.voice_id for v in h.current().voices]
        h.select_voice(ids[0])
        h.doc.delete_notes([next(n.id for n in h.doc.score.notes() if n.start > 2.8)])
        h.select_voice(ids[1])
        h.apply_lyrics("바 꾼 말 이 다")
        w.session.clear_cache()
        w.save()
        w.session.save_as(str(tmp / "사본"), "사본")
        B._wait(app, lambda: not w.session.busy and str(w.session.folder.root) != root)
        out["copy"] = str(w.session.folder.root)
    elif name == "again":  # 구간 전체를 새로 분석해 편집을 보호하며 반영한다
        from amp.engine.harmony import edits as E

        h._set_region(h.current().with_result(_full(AGAIN, "r2")))
        out["dialog"] = _apply(h, w, AGAIN, E.PROTECT)
    elif name == "retake":  # 이 버전: 같은 재채보 결과를 다시 반영한다
        from amp.engine.harmony import edits as E
        from amp.engine.harmony import revoice as RV
        from amp.project import separation_store as SS

        r = h.current()
        s = SS.listing(w.session.folder.paths.harmony, [])[0]
        h.apply(r, RV.plan(r, r.voices[0].voice_id, SS.load_take(s, 0), E.PROTECT), "다시 반영")
        out["after_apply"] = content(h)
        w.undo_group.undo()
        out["after_undo"] = content(h)
        w.undo_group.redo()
    elif name == "other":  # 0.7.5: 넷째 성부를 새로 다시 채보해 반영한다
        from amp.project import separation_store as SS

        take_one(h, SS.listing(w.session.folder.paths.harmony, [])[0], 3, OTHER, [(1.0, 1.5, 72), (1.6, 2.1, 74), (2.3, 2.8, 76), (2.9, 3.4, 77), (3.5, 3.9, 78)])
    elif name == "recover":  # 이 버전: 사라진 음표의 후보를 보고, 모두 골라 되돌리고, 취소하고, 다시 실행한다
        from amp.project import take_recovery as TR

        if w.protect_recovery.dlg is not None and w.protect_recovery.dlg.isVisible():  # 0.7.4·0.7.4.1은 보호 구간도 버렸다. 그 창을 닫으면 이어서 뜬다
            w.protect_recovery.dlg.later.click()
        for _ in range(20):
            app.processEvents()
        r = h.current()
        out["items"] = [[it.name, round(it.note.start, 3), it.note.pitch, it.level] for it in TR.items(r)]
        out["why"], out["dialog"] = r.misapplied.why if r.misapplied else None, w.take_recovery.dlg is not None and w.take_recovery.dlg.isVisible()
        out["picked"] = sum(map(len, w.take_recovery.dlg.picked().values())) if out["dialog"] else 0
        if out["dialog"]:
            w.take_recovery.dlg.all.click()
            w.take_recovery.dlg.put.click()
            out["restored"] = content(h)
            w.undo_group.undo()
            out["after_undo"] = content(h)
            w.undo_group.redo()
    if name != "look":
        out["saved"] = bool(w.save())
    out |= {"content": content(h), "messages": [x for x in said if x]}
    if hasattr(h, "sep"):
        c = h.sep
        if c.sep is None:  # 0.7.5는 파형을 읽는 동안 목록을 다시 읽으면 파형을 버린다 (0.7.5.1에서 고침). 이미 골라져 있으면 다시 읽지 않는다
            c.reload()
        s = c.sep
        B._wait(app, lambda: s is None or bool(c._waves.get(s.sid)))
        out["sep"] = {"map": len(c.mapping()), "waves": sum(not isinstance(x, str) for x in c._waves[s.sid].values()), "take": c.take(0) is not None} if s is not None else None
    w.session.close()
    return out


def run(where: str, name: str, root: str, tmp: Path, arg: str = "") -> dict:
    env = {**os.environ, "PYTHONPATH": where, "QT_QPA_PLATFORM": os.environ.get("QT_QPA_PLATFORM", "offscreen"), "PYTHONUTF8": "1"}
    p = subprocess.run([sys.executable, str(Path(__file__).resolve()), "step", "--step", name, "--root", root, "--tmp", str(tmp), "--arg", arg], capture_output=True, text=True, env=env, cwd=str(tmp),
                       encoding="utf-8", timeout=240)
    line = next((x for x in reversed(p.stdout.splitlines()) if x.startswith("RESULT ")), None)
    if p.returncode or line is None:
        raise RuntimeError(f"{name} 실패: {p.stderr[-2500:]}")
    return json.loads(line[7:])


# --- 견주기 ---------------------------------------------------------------------------------


def lost(before: dict, after: dict) -> list[list]:
    """성부마다 사라진 음표 (고친 음표·자동 음표 모두). 성부는 id로 찾고, 없어진 성부는 음표를 모두 잃은 것이다."""
    now = {v["id"]: v["notes"] for v in after["voices"]}
    return [[n for n in v["notes"] if n not in now.get(v["id"], [])] for v in before["voices"]]


def counts(c: dict) -> str:
    return "·".join(str(len(v["notes"])) for v in c["voices"])


def linked(c: dict) -> int:
    return sum(len(v["linked"]) for v in c["voices"])


def copy(root: str, tmp: Path, name: str) -> str:
    dst = tmp / name
    shutil.copytree(root, dst)
    return str(dst)


def case_lost(maker: str, version: str, old: str, tmp: Path) -> list[tuple]:
    """수정 전: 0.7.5가 만든 프로젝트를 구버전에서 열어 한 성부 결과를 구간 전체에 반영한다."""
    a, out = run(maker, "make", "", tmp), []
    base = a["content"]
    for m in MODES:
        b = run(old, "apply", copy(a["root"], tmp, f"p_{m}"), tmp, f"{TAKE}:{m}")
        gone = lost(base, b["content"])
        others = sum(map(len, gone[1:]))
        out.append((version, MODE_NAME[m], "보임" if b["found"] else "없음", f"{counts(base)} → {counts(b['content'])}", others, "유실" if others else "다른 성부 유지"))
    return out


def _listed(x: dict) -> list[str]:
    """한 성부 결과가 보이는 자리."""
    return [k for k, v in x["lists"].items() if not isinstance(v, list) or TAKE in v]


def case_kept(maker: str, version: str, old: str, tmp: Path, moved: bool) -> tuple[list, list[str]]:
    """이 버전이 저장한 프로젝트를 구버전에서 열고, 고치고, 저장하고, 다른 이름으로 저장하고, 다시 분석한 뒤 이 버전에서 연다. (표의 한 줄, 어긋난 것)"""
    bad: list[str] = []
    ok = lambda name, good, why="": bad.append(f"{version}: {name} {why}") if not good else None  # noqa: E731
    a = run(maker if moved else str(ROOT), "make", "", tmp)
    base, root = a["content"], a["root"]
    if moved:  # 열기만 하면 그대로, 저장하면 옮긴다
        was = tree(root, "")
        run(str(ROOT), "look", root, tmp)
        ok("열기만 했을 때 파일", tree(root, "") == was)
        b = run(str(ROOT), "resave", root, tmp)
        ok("옮긴 뒤 작업본", b["content"]["voices"] == base["voices"] and b["content"]["takes"] == [TAKE] and b["content"]["results"] == [FULL])
        ok("backup의 사본", len(list((Path(root) / "backup").rglob(f"{TAKE}.*"))) == 2)
        ok("옛 자리", not list(Path(root).glob(f"analysis/harmony/region_*/results/{TAKE}.*")))
        was = tree(root, "")
        run(str(ROOT), "resave", root, tmp)
        ok("다시 저장", {k: v for k, v in tree(root, "").items() if not k.endswith(".bak")} == {k: v for k, v in was.items() if not k.endswith(".bak")} and
           len(list((Path(root) / "backup").rglob(f"{TAKE}.*"))) == 2)
    keep = {**tree(root, "separations"), **tree(root, "voice_results"), **tree(root, "region_001/results")}
    # 1. 구버전에서 한 성부 결과를 찾아 구간 전체에 반영하려 한다
    p1 = copy(root, tmp, "p1")
    x = run(old, "apply", p1, tmp, f"{TAKE}:protect")
    ok("한 성부 결과가 목록에", not x["found"] and not _listed(x), str(x["lists"]))
    ok("저장", x["saved"] and x["missing"] == [[]], str(x["missing"]))
    y = run(str(ROOT), "look", p1, tmp)
    ok("저장만 한 뒤 음표", [v["notes"] for v in y["content"]["voices"]] == [v["notes"] for v in base["voices"]])
    ok("저장만 한 뒤 결과", y["content"]["takes"] == [TAKE] and y["content"]["results"] == [FULL] and y["content"]["active"] == FULL)
    # 2. 구버전에서 음표 하나를 지우고 가사를 바꾸고 캐시를 비우고 다른 이름으로도 저장한다
    p2 = copy(root, tmp, "p2")
    x = run(old, "edit", p2, tmp)
    z = run(str(ROOT), "look", x["copy"], tmp)
    y = run(str(ROOT), "retake", p2, tmp)
    for where, c, sep in (("저장", y["opened"], y["sep"]), ("다른 이름으로 저장", z["content"], z["sep"])):
        gone = lost(base, c)
        ok(f"{where}: 지운 음표 하나만", list(map(len, gone)) == [1, 0, 0, 0], str(gone))
        ok(f"{where}: 결과와 이력", c["takes"] == [TAKE] and c["results"] == [FULL] and any(k.startswith("gone:t1") for k in c["gone"]), str((c["takes"], c["results"], c["gone"])))
        ok(f"{where}: 가사·잠금", c["voices"][1]["lyrics"] == "바 꾼 말 이 다" and c["voices"][2]["locked"])
        ok(f"{where}: 분리 음원", bool(sep) and sep["map"] == 4 and sep["waves"] >= 4 and sep["take"], str(sep))
    ok("같은 결과를 다시 반영", [v["notes"] for v in y["after_apply"]["voices"]] == [v["notes"] for v in y["opened"]["voices"]], "지운 음표가 되살아남")
    ok("실행 취소 한 번", y["after_undo"]["voices"] == y["opened"]["voices"])
    now = {**tree(p2, "separations"), **tree(p2, "voice_results"), **tree(p2, "region_001/results")}
    ok("분리 음원·결과 파일", all(now.get(k) == v for k, v in keep.items() if "index.json" not in k and "voices.json" not in k), "바뀜")
    # 3. 구버전에서 구간 전체를 새로 분석해 편집을 보호하며 반영한다
    p3 = copy(root, tmp, "p3")
    x = run(old, "again", p3, tmp)
    y = run(str(ROOT), "look", p3, tmp)
    gone = lost(base, y["content"])
    ok("구버전의 전체 재분석 뒤", not any(gone), str(gone))
    ok("전체 재분석 뒤 결과", y["content"]["takes"] == [TAKE] and y["content"]["active"] == AGAIN)
    others = sum(len(g) for g in gone[1:])
    return [version, "없음" if not any("목록에" in b for b in bad) else "보임", counts(base), counts(z["content"]), counts(y["content"]), others, "통과" if not bad else "실패"], bad


def case_damaged(maker: str, version: str, old: str, tmp: Path) -> tuple[list[list], list[str]]:
    """0.7.5 프로젝트의 한 성부 결과를 구버전이 구간 전체에 반영한 뒤 이 버전에서 연다."""
    bad, rows = [], []
    ok = lambda name, good, why="": bad.append(f"{version}: {name} {why}") if not good else None  # noqa: E731
    a = run(maker, "make", "", tmp)
    base = a["content"]
    for m in MODES:
        p = copy(a["root"], tmp, f"d_{m}")
        hurt = run(old, "apply", p, tmp, f"{TAKE}:{m}")["content"]
        was = tree(p, "")
        run(str(ROOT), "look", p, tmp)
        ok(f"{m}: 열기만 했을 때 파일", tree(p, "") == was)
        y = run(str(ROOT), "recover", p, tmp)
        z = run(str(ROOT), "look", p, tmp)["content"]
        gone = sum(map(len, lost(base, hurt)[1:]))
        sure, hold = (sum(it[3] == k for it in y["items"]) for k in ("sure", "hold"))
        back = y.get("restored", y["content"])
        still = lost(base, back)
        others = [n for g in still[1:] for n in g]
        ok(f"{m}: 후보", (gone > 0) == bool(y["items"]) == y["dialog"], str(y["items"]))
        ok(f"{m}: 처음에 고른 것은 확실한 것만", y["picked"] == sure)
        if y["dialog"]:
            ok(f"{m}: 실행 취소 한 번", y["after_undo"]["voices"] == hurt["voices"])
        ok(f"{m}: 가사 연결", [v["linked"] for v in back["voices"]] == [v["linked"] for v in base["voices"]], str([v["linked"] for v in back["voices"]]))
        ok(f"{m}: 가사·잠금", [(v["lyrics"], v["locked"]) for v in back["voices"]] == [(v["lyrics"], v["locked"]) for v in base["voices"]])
        erased = [71]  # 처음에 직접 지운 음표(성부 2의 마지막 음, B4)
        ok(f"{m}: 직접 지운 음표", all(it[2] not in erased for it in y["items"]) or version in ("0.7.4", "0.7.4.1", "0.7.4.2") and m == "replace" or y["why"] != "", str(y["items"]))
        ok(f"{m}: 자동 음표", all(n[2] == 65 for n in others), str(others))  # 반음 올려 고친 음표는 자동 음표로만 돌아온다
        ok(f"{m}: 저장하고 다시 연 뒤", [(v["notes"], v["linked"]) for v in z["voices"]] == [(v["notes"], v["linked"]) for v in back["voices"]] and z["active"] == FULL and z["takes"] == [TAKE], str(z["active"]))
        rows.append([version, MODE_NAME[m], counts(base), counts(hurt), gone, f"{sure}·{hold}", counts(back), len(others), f"{linked(base)} → {linked(hurt)} → {linked(back)}", "통과" if not any(m in b for b in bad) else "실패"])
    return rows, bad


def case_back(maker: str, version: str, old: str, tmp: Path) -> tuple[list, list[str]]:
    """이 버전에서 옮긴 프로젝트를 0.7.5로 되돌아가 다른 성부를 새로 다시 채보하고 저장한다. 그대로 구버전에서 열 때와, 이 버전에서 한 번 더 저장하고 열 때."""
    a = run(maker, "make", "", tmp)
    run(str(ROOT), "resave", a["root"], tmp)
    before = run(maker, "other", a["root"], tmp)["content"]
    out = []
    for name in ("그대로", "다시 저장"):
        p = copy(a["root"], tmp, name)
        if name == "다시 저장":
            run(str(ROOT), "resave", p, tmp)
        x = run(old, "apply", p, tmp, f"{OTHER}:protect")
        out += ["보임" if x["found"] else "없음", sum(map(len, lost(before, x["content"])[:3]))]
    return [version, *out, "위험이 남음" if out[1] else "유실 없음"], [f"{version}: 다시 저장했는데 {out[2]}, {out[3]}개 사라짐"] if out[3] or out[2] != "없음" else []


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("lost", "new", "moved", "damaged", "back", "step"))
    ap.add_argument("--old", action="append", default=[], metavar="버전=폴더")
    ap.add_argument("--maker", default=str(ROOT))
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--step")
    ap.add_argument("--root", default="")
    ap.add_argument("--tmp", default="")
    ap.add_argument("--arg", default="")
    a = ap.parse_args()
    if a.what == "step":
        print("RESULT " + json.dumps(step(a.step, a.root, Path(a.tmp), a.arg), ensure_ascii=False), flush=True)
        os._exit(0)  # 창을 닫는 순서에 기대지 않는다
    olds = [(x.split("=", 1)[0], str(Path(x.split("=", 1)[1]).resolve())) for x in a.old]
    maker = str(Path(a.maker).resolve())

    def one(vo):
        with tempfile.TemporaryDirectory(prefix="take-roundtrip-") as d:
            return case_lost(maker, *vo, Path(d))

    if a.what != "lost":
        def two(vo):
            with tempfile.TemporaryDirectory(prefix="take-roundtrip-") as d:
                return case_kept(maker, *vo, Path(d), a.what == "moved")

        if a.what == "damaged":
            def three(vo):
                with tempfile.TemporaryDirectory(prefix="take-roundtrip-") as d:
                    return case_damaged(maker, *vo, Path(d))

            with ThreadPoolExecutor(a.jobs) as ex:
                got = list(ex.map(three, olds))
            print("| 구버전 | 반영 방식 | 만든 때 음표 | 구버전이 반영한 뒤 | 다른 성부에서 사라짐 | 후보 (사라짐·보류) | 모두 되돌린 뒤 | 돌아오지 않은 음표 | 가사 연결 (만든 때 → 사라진 뒤 → 되돌린 뒤) | 판정 |\n|---|---|---|---|---|---|---|---|---|---|")
            for rows, _bad in got:
                for r in rows:
                    print("| " + " | ".join(map(str, r)) + " |")
            bad = [b for _rows, bs in got for b in bs]
            print("\n".join(["", "어긋난 것:", *bad]) if bad else "\n어긋난 것 없음")
            return 1 if bad else 0
        if a.what == "back":
            def four(vo):
                with tempfile.TemporaryDirectory(prefix="take-roundtrip-") as d:
                    return case_back(maker, *vo, Path(d))

            with ThreadPoolExecutor(a.jobs) as ex:
                got = list(ex.map(four, olds))
            print("| 구버전 | 0.7.5에서 넷째 성부를 다시 채보해 저장한 뒤 전체 결과 목록에 | 다른 성부에서 사라진 음표 | 이 버전에서 한 번 더 저장한 뒤 목록에 | 사라진 음표 | 그대로 열면 |\n|---|---|---|---|---|---|")
            for row, _bad in got:
                print("| " + " | ".join(map(str, row)) + " |")
            bad = [b for _row, bs in got for b in bs]
            print("\n".join(["", "어긋난 것:", *bad]) if bad else "\n어긋난 것 없음")
            return 1 if bad else 0
        with ThreadPoolExecutor(a.jobs) as ex:
            got = list(ex.map(two, olds))
        print("| 구버전 | 한 성부 결과가 전체 결과 목록에 | 만든 때 음표 | 구버전에서 재채보 음표 하나를 지우고 저장 | 구버전에서 전체 재분석 반영 | 다른 성부에서 사라진 음표 | 판정 |\n|---|---|---|---|---|---|---|")
        for row, _bad in got:
            print("| " + " | ".join(map(str, row)) + " |")
        bad = [b for _row, bs in got for b in bs]
        print("\n".join(["", "어긋난 것:", *bad]) if bad else "\n어긋난 것 없음")
        return 1 if bad else 0
    with ThreadPoolExecutor(a.jobs) as ex:
        rows = [r for rs in ex.map(one, olds) for r in rs]
    print("| 구버전 | 반영 방식 | 한 성부 결과가 전체 결과 목록에 | 성부별 음표 수 (1 재채보·2 편집·3 잠금·4 자동) | 다른 성부에서 사라진 음표 | 판정 |\n|---|---|---|---|---|---|")
    for r in rows:
        print("| " + " | ".join(map(str, r)) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
