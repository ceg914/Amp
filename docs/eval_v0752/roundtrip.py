"""구버전이 구간 전체를 교체해 사라진 사용자 편집을 재현하고, 백업에서 되찾는지 본다 (v0.7.5.2, T56~T58).

    git archive <커밋> amp tests | tar -x -C <폴더>     0.7.5·0.7.5.1은 tests도 함께 푼다 (프로젝트를 만들 때 쓴다)
    python docs/eval_v0752/roundtrip.py before --maker <0.7.5> --prev <0.7.5.1> --old 0.7.4=<폴더> …    0.7.5.1이 되돌리지 못한 것 (수정 전)
    python docs/eval_v0752/roundtrip.py after  --maker <0.7.5> --prev <0.7.5.1> --old 0.7.4=<폴더> …    이 버전에서 백업으로 되찾기
    python docs/eval_v0752/roundtrip.py again  --maker <0.7.5> --prev <0.7.5.1> --old 0.7.4=<폴더> …    0.7.5.1로 저장한 뒤 0.7.5에서 다시 채보한 프로젝트
    python docs/eval_v0752/roundtrip.py trip   --prev <0.7.5.1> --old 0.7.4=<폴더> …                     되찾은 프로젝트를 이전 버전에서 저장하고 다시 열기

- 저장할 때마다 그 버전의 코드로 메인 창을 따로 띄운다. 구버전은 설치 파일이 아니라 그 커밋의 파이썬 코드다
- 소리·음표·가사·분리 파형은 모두 손으로 만든 것이고 임시 폴더에서만 쓴다. 모델은 돌리지 않는다
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("sonatlas_roundtrip_0751", ROOT / "docs/eval_v0751/roundtrip.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)
B = R.B
TAKE_ROWS = [(1.0, 1.5, 60), (1.6, 1.8, 62), (1.8, 2.1, 63), (2.3, 2.8, 64), (2.9, 3.4, 65), (3.5, 3.9, 67)]
OTHER_ROWS = [(1.0, 1.5, 72), (1.6, 2.1, 74), (2.3, 2.8, 76), (2.9, 3.4, 77), (3.5, 3.9, 78)]


# --- 한 버전의 창에서 하는 일. PYTHONPATH로 고른 amp를 쓴다 --------------------------------------------


def full(h) -> dict:
    """구간의 모든 것: 음표 값과 상태, 표시, 가사 연결, 발음, 잠금, 보호 구간, 지운 표시."""
    r = h.current()
    voices = []
    for v in r.voices:
        at = {n.id: round(n.start, 3) for n in v.notes}
        syl = {s.id: s.text for s in v.lyrics.text.syllables}
        voices.append({
            "id": v.voice_id, "name": v.name, "locked": v.locked,
            "notes": [[round(n.start, 3), round(n.end, 3), n.pitch, r.note_status(v, n), r.marks.get(n.id, "")] for n in sorted(v.notes, key=lambda n: (n.start, n.pitch))],
            "links": sorted([syl[sid], at.get(k.note_id), k.source, k.confirmed, k.role] for sid, ks in v.lyrics.alignment.links.items() if sid in syl for k in ks),
            "pron": sorted([syl[sid], p.text] for sid, p in v.lyrics.pronunciation.items() if sid in syl and p.user_edited),
            "lyrics": [s.text for s in v.lyrics.text.syllables]})
    spans = [[s.start, s.end, s.kind, s.status, list(s.voice_ids)] for s in r.protect.spans] if hasattr(r, "protect") else []
    return {"voices": voices, "spans": spans, "gone": sorted(k for k in r.marks if k.startswith("gone:")), "active": r.active_result,
            "results": [x.result_id for x in r.results], "takes": [x.result_id for x in getattr(r, "takes", ())]}


def make(app, w, tmp: Path) -> str:
    """성부 넷. 1: 다시 채보해 반영 · 2: 고치고 넣고 지운 음표, 가사·발음 연결 · 3: 고치고 잠금 · 4: 고치고 넣고 지운 음표, 확정 표시, 쉼표 보호 구간, 가사 없음."""
    from dataclasses import replace

    import numpy as np
    import soundfile as sf

    from amp.lyrics import linking
    from amp.lyrics import pronunciation as P
    from amp.project import separation_store as SS
    from tests import separation_fixture as FX

    h, sr = w.harmony, 44100
    t = np.arange(sr * 5) / sr
    hz = lambda p: 440 * 2 ** ((p - 69) / 12)  # noqa: E731
    waves = np.zeros((5, len(t)), np.float32)
    for k, base in enumerate(R.BASES):
        for i, (a, b) in enumerate(R.SPANS):
            waves[k] += (0.1 * np.sin(2 * np.pi * hz(base + R.STEPS[i]) * t) * ((t >= a) & (t < b))).astype(np.float32)
    wav = tmp / "합성음.wav"
    sf.write(wav, waves.sum(0), sr)
    w.session.create_from_audio(str(wav))
    B._wait(app, lambda: w.session.folder is not None and not w.session.busy)
    h.add_region(R._full(R.FULL, "r1"))
    r = h.current()
    ids = [v.voice_id for v in r.voices]
    h.set_active(True)
    auto = {k: [n.id for n in sorted(v.notes, key=lambda n: n.start)] for k, v in enumerate(r.voices)}

    h.select_voice(ids[1])
    h.apply_lyrics("가 나 다 라 마")
    n = auto[1]
    h.doc.move_notes([n[0]], 0.0, 1)  # 음높이
    h.doc.resize_notes([n[1]], "start", 0.06)  # 시작
    h.doc.resize_notes([n[2]], "end", -0.1)  # 끝
    h.doc.delete_notes([n[4]])
    mine = h.doc.add_note(3.6, 3.85, 70)
    syl = [x.id for x in h.doc.lyrics.text.syllables]
    ns = {x.id: x for x in h.doc.score.notes()}
    h.doc.push_lyrics(linking.link_sequential(h.doc.lyrics, syl, [ns[i] for i in (*n[:4], mine)]), "음표와 순서대로 연결")
    h.doc.push_lyrics(linking.confirm_links(h.doc.lyrics, syl[2:3]), "연결 확정")
    h.doc.push_lyrics(P.set_user(h.doc.lyrics, syl[3], "나"), "발음 수정")

    h.select_voice(ids[2])
    n = auto[2]
    h.doc.move_notes([n[1]], 0.0, -1)
    h.doc.resize_notes([n[3]], "end", -0.1)
    h.doc.add_note(0.85, 0.95, 65)

    h.select_voice(ids[3])
    n = auto[3]
    h.doc.move_notes([n[0]], 0.0, 2)
    h.doc.resize_notes([n[2]], "start", 0.05)
    h.doc.delete_notes([n[3]])
    h.doc.add_note(3.0, 3.2, 75)
    w.protect.add(2.12, 2.28, "rest")
    h._set_region(h.current().with_marks({n[1]: "confirmed"}))
    h._set_region(h.current().with_voice(replace(h.current().voice(ids[2]), locked=True)))

    a, b, src = round(0.8 * sr), round(4.0 * sr), w.session.pitch_source() or {"input_id": "stems:x", "kind": "vocals"}
    rows = [(k, [(x, y, hz(base + R.STEPS[i])) for i, (x, y) in enumerate(R.SPANS)]) for k, base in enumerate(R.BASES)]
    s = FX.make(w.session.folder.paths.harmony, waves=waves[:, a:b], sr=sr, offset=a, rows=rows, sounding=(0, 1, 2, 3), input_id=src["input_id"], input_kind=src["kind"], region_id=r.region_id)
    SS.write_map(s, r.region_id, dict(enumerate(ids)))
    R.take_one(h, s, 0, R.TAKE, TAKE_ROWS)
    return str(w.session.folder.root)


def recover(app, w, h, arg: str) -> dict:
    """이 버전의 '사라진 화음 음표 되돌리기' 창. 보호 구간 창이 먼저 떠 있으면 닫는다."""
    out: dict = {}
    if w.protect_recovery.dlg is not None and w.protect_recovery.dlg.isVisible():
        x = w.protect_recovery.dlg  # 0.7.4·0.7.4.1이 버린 보호 구간을 먼저 되돌린다
        out["protect_dialog"] = x.windowTitle()
        x.put.click() if hasattr(x, "put") else x.close()
        if x.isVisible():  # 되돌릴 수 있는 것이 없으면 창이 남는다. 닫아야 다음 창이 뜬다
            x.close()
        for _ in range(30):
            app.processEvents()
    d = w.take_recovery.dlg
    out["asked"] = d is not None and d.isVisible()  # 열 때 저절로 떴는가
    if not out["asked"]:
        w.take_recovery.act.trigger()
        d = w.take_recovery.dlg
    out["dialog"] = d is not None and d.isVisible()
    if not out["dialog"]:
        return out
    out["auto_only"] = all(c is None for c in d.source.values())
    out["about"], out["sources"] = d.about.text(), [b.itemText(i) for b in d.boxes.values() for i in range(b.count())]
    out["rows"] = [[d.table.item(i, c).text() for c in (7, 2, 3, 8, 9, 10, 5, 6)] for i in range(d.table.rowCount())]
    if arg == "all":
        d.all.click()
    out["picked"] = sum(map(len, d.picked().values()))
    if arg == "none":
        d.later.click()
        return out
    before = full(h)
    d.put.click()
    out["closed"], out["restored"] = not d.isVisible(), full(h)
    w.undo_group.undo()
    out["undo_ok"] = full(h) == before
    w.undo_group.redo()
    out["redo_ok"] = full(h) == out["restored"]
    return out


def step(name: str, root: str, tmp: Path, arg: str) -> dict:
    app, w, said = B._window(tmp)
    import amp

    out, h = {"version": amp.__version__}, w.harmony
    if name == "make":
        root = out["root"] = make(app, w, tmp)
    else:
        B._open(app, w, root)
        h.set_active(True)
    out["opened"] = full(h)
    if name == "apply":  # 그 버전의 '분석 결과 반영' 창에서 방식을 고르고 확인을 누른다
        rid, mode = arg.split(":")
        out["dialog"] = R._apply(h, w, rid, mode)
    elif name == "touch":  # 그 버전에서 그 뒤에 한 일: 첫 성부의 음표 하나를 옮긴다
        h.select_voice(h.current().voices[0].voice_id)
        n = sorted(h.doc.score.notes(), key=lambda n: n.start)[0]
        h.doc.move_notes([n.id], 0.0, 1)
    elif name == "old_recover":  # 0.7.5.1의 창에서 모두 골라 되돌리거나 그대로 둔다
        d = w.take_recovery.dlg
        out["dialog"] = d is not None and d.isVisible()
        if out["dialog"]:
            if arg == "all":
                d.all.click()
                d.put.click()
            else:
                d.leave.click()
    elif name == "save_note":  # 이 버전: 섞인 재채보 결과의 안내에서 '저장해서 옮기기'를 누른다
        x = w.take_recovery.note
        next(b for b in x.buttons() if "저장" in b.text()).click()
        for _ in range(20):
            app.processEvents()
    elif name == "try":  # 결과가 목록에 보이면 구간 전체에 반영한다
        rid, mode = arg.split(":")
        out["found"] = rid in R.lists(h, w)["분석"]
        if out["found"]:
            out["dialog"] = R._apply(h, w, rid, mode)
    elif name == "other":  # 0.7.5: 넷째 성부를 새로 다시 채보해 반영한다
        from amp.project import separation_store as SS

        vs = h.current().voices
        k = next(i for i, v in enumerate(vs) if v.name == "Voice 04")
        R.take_one(h, SS.listing(w.session.folder.paths.harmony, [])[0], k, R.OTHER, OTHER_ROWS)
    elif name == "recover":  # 이 버전: 창에 뜬 것을 보고(arg=default는 처음 골라진 것만, all은 모두) 되돌리고, 취소하고, 다시 실행한다
        out |= recover(app, w, h, arg)
    if name not in ("look",):
        out["saved"] = bool(w.save())
    out |= {"content": full(h), "messages": [x for x in said if x]}
    if hasattr(getattr(w, "take_recovery", None), "note"):
        out["mixed"] = w.take_recovery.note is not None and w.take_recovery.note.isVisible()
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


def edits_of(c: dict) -> dict:
    """사용자 편집을 하나씩: 고친 음표·넣은 음표·확정 표시·가사 연결·발음·보호 구간·지운 표시. 성부는 이름으로 찾는다."""
    out = {"고친 음표": [], "넣은 음표": [], "확정 표시": [], "가사 연결": [], "발음": [], "보호 구간": [list(s[:4]) for s in c["spans"]], "지운 표시": list(c["gone"])}
    for v in c["voices"]:
        for a, b, p, status, mark in v["notes"]:
            if status != "original":
                out["고친 음표" if status == "modified" else "넣은 음표"].append([v["name"], a, b, p])
            if mark:
                out["확정 표시"].append([v["name"], a, mark])
        out["가사 연결"] += [[v["name"], *k] for k in v["links"]]
        out["발음"] += [[v["name"], *k] for k in v["pron"]]
    return out


def missing(want: dict, got: dict) -> dict[str, list]:
    a, b = edits_of(want), edits_of(got)
    return {k: [x for x in v if x not in b[k]] for k, v in a.items()}


def kept(want: dict, got: dict) -> str:
    a, m = edits_of(want), missing(want, got)
    return " · ".join(f"{k} {len(v) - len(m[k])}/{len(v)}" for k, v in a.items())


def case_before(maker: str, prev: str, version: str, old: str, tmp: Path) -> list[list]:
    """수정 전: 구버전이 '구간 전체 교체'로 지운 편집을 0.7.5.1의 창에서 모두 되돌려도 자동 음표만 돌아온다."""
    a = run(maker, "make", "", tmp)
    want, root = a["content"], a["root"]
    hurt = run(old, "apply", root, tmp, f"{R.TAKE}:replace")["content"]
    back = run(prev, "old_recover", root, tmp, "all")
    return [[version, kept(want, hurt), kept(want, back["content"]), "편집 유실" if any(missing(want, back["content"]).values()) else "모두 돌아옴"]]


def tidy(c: dict) -> dict:
    """견줄 것만: 결과 목록의 차례와 바탕은 뺀다."""
    return {"voices": sorted(c["voices"], key=lambda v: v["name"]), "spans": c["spans"]}


def same(a: dict, b: dict) -> list[str]:
    """성부마다 다른 것."""
    x, y = tidy(a), tidy(b)
    out = [] if x["spans"] == y["spans"] else [f"보호 구간 {x['spans']} != {y['spans']}"]
    if [v["name"] for v in x["voices"]] != [v["name"] for v in y["voices"]]:
        return out + [f"성부 {[v['name'] for v in x['voices']]} != {[v['name'] for v in y['voices']]}"]
    for v, u in zip(x["voices"], y["voices"]):
        out += [f"{v['name']} {k}: {v[k]} != {u[k]}" for k in ("locked", "notes", "links", "pron", "lyrics") if v[k] != u[k]]
    return out


def files(root: str) -> dict:
    """분석·백업 파일. project.json은 뺀다: 복사한 폴더를 처음 열면 이전 버전과 마찬가지로 프로젝트 번호를 새로 매긴다."""
    base = Path(root)
    return {p.relative_to(base).as_posix(): p.read_bytes() for d in ("analysis", "backup") for p in sorted((base / d).rglob("*")) if p.is_file()}


PATHS = {
    "바로 열기": [],
    "0.7.5.1에서 모두 되돌린 뒤": [("prev", "old_recover", "all")],
    "0.7.5.1에서 그대로 둔 뒤": [("prev", "old_recover", "leave")],
    "정하지 않고 이 버전에서 저장한 뒤": [("here", "resave", "")],
    "구버전에서 한 번 더 저장한 뒤": [("old", "touch", "")],
}


def case_after(maker: str, prev: str, version: str, old: str, tmp: Path) -> tuple[list[list], list[str]]:
    a = run(maker, "make", "", tmp)
    want, rows, bad = a["content"], [], []
    for mode in ("replace", "protect"):
        q = R.copy(a["root"], tmp, f"h_{mode}")
        hurt = run(old, "apply", q, tmp, f"{R.TAKE}:{mode}")["content"]
        for k, (name, steps) in enumerate(PATHS.items() if mode == "replace" else [("바로 열기", [])]):
            ok = lambda what, good, why="": bad.append(f"{version} {R.MODE_NAME[mode]} · {name}: {what} {why}") if not good else None  # noqa: B023,E731
            p = R.copy(q, tmp, f"p_{mode}_{k}")
            touched = 0
            for who, what, arg in steps:
                run({"prev": prev, "here": str(ROOT), "old": old}[who], what, p, tmp, arg)
                touched += what == "touch"
            was = files(p)
            run(str(ROOT), "look", p, tmp)
            ok("열기만 했을 때 파일", files(p) == was)
            keep = {k: v for k, v in was.items() if k.startswith("backup/")}
            first = run(str(ROOT), "recover", R.copy(p, tmp, f"d_{mode}_{k}"), tmp, "default")
            y = run(str(ROOT), "recover", p, tmp, "all")
            z = run(str(ROOT), "look", p, tmp)["content"]
            got = y.get("restored", y["content"])
            ok("되돌리기", y["dialog"] and y["closed"] and y["undo_ok"] and y["redo_ok"], str(y.get("rows")))
            ok("저장하고 다시 연 뒤", not same(got, z), str(same(got, z)))
            now = files(p)
            ok("원본 백업", all(now.get(k) == v for k, v in keep.items()))
            ok("되돌리기 직전 작업본", any("before-edit-recovery" in k and k.endswith("region.json") for k in now))
            diff = same(want, got)
            if touched:  # 편집이 든 저장본이 밀려났다. 되찾았다고 하지 않는다
                ok("자동 음표만이라고 알림", y["auto_only"] and "자동 음표만 복원 가능" in y["about"], y["about"])
                ok("고친 값을 만들어 내지 않음", any(missing(want, got).values()))
            else:
                ok("편집 전부", not any(missing(want, got).values()), str({k: v for k, v in missing(want, got).items() if v}))
                ok("그 밖의 것", not diff, str(diff))
            rows.append([version, R.MODE_NAME[mode], name, kept(want, hurt), "떴음" if y["asked"] else "메뉴에서", kept(want, first.get("restored", first["content"])), kept(want, got),
                         "자동 음표만" if touched else "모두 일치" if not diff else "다름"])
    return rows, bad


def case_again(maker: str, prev: str, version: str, old: str, tmp: Path) -> tuple[list[list], list[str]]:
    """0.7.5.1로 저장해 옮긴 프로젝트를 0.7.5에서 열어 넷째 성부를 다시 채보했다. 이 버전에서 알아보고, 저장하면 구버전 목록에서 빠지는지 본다."""
    bad: list[str] = []
    ok = lambda what, good, why="": bad.append(f"{version}: {what} {why}") if not good else None  # noqa: E731
    a = run(maker, "make", "", tmp)
    run(prev, "resave", a["root"], tmp)
    mixed = run(maker, "other", a["root"], tmp)["content"]
    out = []
    for k, name in enumerate(("이 버전에서 저장하지 않음", "안내대로 저장함")):
        p = R.copy(a["root"], tmp, f"g{k}")
        was = files(p)
        x = run(str(ROOT), "look", p, tmp)
        ok("열기만 했을 때 파일", files(p) == was)
        ok("안내", x["mixed"], str(x.get("mixed")))
        if k:
            y = run(str(ROOT), "save_note", p, tmp)
            diff = same(_plain(mixed), _plain(y["content"]))
            ok("저장한 뒤 음표·편집", not diff, str(diff))
            ok("재채보와 구간 전체의 결과를 나눔", R.OTHER in y["content"]["takes"] and y["content"]["results"] == [R.FULL], str(y["content"]["takes"]))
            ok("옮기기 전 사본", any(f"results/{R.OTHER}.npz" in f for f in files(p) if f.startswith("backup/")))
            ok("다시 열 때 안내 없음", not run(str(ROOT), "look", p, tmp)["mixed"])
        z = run(old, "try", p, tmp, f"{R.OTHER}:replace")
        out += ["보임" if z["found"] else "없음", sum(map(len, R.lost(_rows(mixed), _rows(z["content"]))))]
    ok("저장한 뒤 구버전", out[2] == "없음" and out[3] == 0, str(out))
    return [[version, *out, "통과" if not bad else "실패"]], bad


def _plain(c: dict) -> dict:
    """음표의 상태(원본·수정)를 뺀다: 0.7.5는 옮겨 둔 재채보 결과를 찾지 못해 그 음표를 '수정'으로 보여 준다. 값은 같다."""
    return {**c, "voices": [{**v, "notes": [[*n[:3], n[4]] for n in v["notes"]]} for v in c["voices"]]}


def _rows(c: dict) -> dict:
    return {"voices": [{"id": v["id"], "notes": [n[:3] for n in v["notes"]]} for v in c["voices"]]}


def case_trip(maker: str, prev: str, version: str, old: str, tmp: Path) -> tuple[list[list], list[str]]:
    """되찾은 프로젝트를 이 버전에서 저장하고, 그 버전에서 열어 음표 하나를 고쳐 저장하고, 이 버전에서 다시 연다."""
    bad: list[str] = []
    ok = lambda what, good, why="": bad.append(f"{version}: {what} {why}") if not good else None  # noqa: E731
    a = run(maker, "make", "", tmp)
    want = a["content"]
    run(str(R.Path(dict(OLDS)["0.7.4.5"])), "apply", a["root"], tmp, f"{R.TAKE}:replace")
    back = run(str(ROOT), "recover", a["root"], tmp, "all")["content"]
    ok("되찾기", not same(want, back), str(same(want, back)))
    x = run(old, "touch", a["root"], tmp)
    ok("그 버전에서 저장", x["saved"])
    y = run(str(ROOT), "recover", a["root"], tmp, "none")
    got = y["content"]
    diff = [d for d in same(back, got) if not d.startswith("Voice 01 ")]
    spans = version in ("0.7.4", "0.7.4.1") and any(d.startswith("보호 구간") for d in diff)
    diff = [d for d in diff if not d.startswith("보호 구간")] if spans and "protect_dialog" in y else diff  # 그 두 버전은 보호 구간을 버린다. 복구 창이 뜬다 (v0.7.4.3)
    ok("다른 성부", not diff, str(diff))
    one = [n for n in got["voices"][0]["notes"] if n not in back["voices"][0]["notes"]]
    ok("그 버전에서 고친 음표 하나", len(one) == 1, str(one))
    ok("다시 묻지 않음", not y["asked"], str(y.get("rows")))
    return [[version, kept(want, back), "보호 구간은 복구 창으로" if spans else "그대로", len(one), "뜸" if y["asked"] else "뜨지 않음", "통과" if not bad else "실패"]], bad


OLDS: list[tuple[str, str]] = []
TABLES = {
    "after": (case_after, "| 구버전 | 반영 방식 | 이 버전에서 열기 전에 | 구버전이 반영한 뒤 남은 편집 | 창 | 처음 골라진 것만 되돌린 뒤 | 모두 골라 되돌린 뒤 | 만든 때와 견줌 |\n|---|---|---|---|---|---|---|---|"),
    "again": (case_again, "| 구버전 | 저장하지 않으면: 재채보 결과가 전체 결과 목록에 | 구버전이 반영하면 사라지는 음표 | 안내대로 저장하면: 목록에 | 사라지는 음표 | 판정 |\n|---|---|---|---|---|---|"),
    "trip": (case_trip, "| 되돌아간 버전 | 되찾은 뒤 저장한 편집 | 그 버전에서 저장한 뒤 다른 성부 | 그 버전에서 고친 음표 | 다시 열 때 되돌리기 창 | 판정 |\n|---|---|---|---|---|---|"),
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("before", "after", "again", "trip", "step"))
    ap.add_argument("--old", action="append", default=[], metavar="버전=폴더")
    ap.add_argument("--maker", default="")
    ap.add_argument("--prev", default="")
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
    maker, prev = str(Path(a.maker).resolve()), str(Path(a.prev).resolve())
    extra = [("0.7.5", maker), ("0.7.5.1", prev)]

    if a.what in TABLES:
        case, head = TABLES[a.what]
        OLDS[:] = olds

        def two(vo):
            with tempfile.TemporaryDirectory(prefix="edit-roundtrip-") as d:
                return case(maker, prev, *vo, Path(d))

        with ThreadPoolExecutor(a.jobs) as ex:
            got = list(ex.map(two, [*olds, *extra] if a.what == "trip" else olds))
        print(head)
        for rows, _bad in got:
            for r in rows:
                print("| " + " | ".join(map(str, r)) + " |")
        bad = [b for _rows, bs in got for b in bs]
        print("\n".join(["", "어긋난 것:", *bad]) if bad else "\n어긋난 것 없음")
        return 1 if bad else 0

    def one(vo):
        with tempfile.TemporaryDirectory(prefix="edit-roundtrip-") as d:
            return case_before(maker, prev, *vo, Path(d))

    with ThreadPoolExecutor(a.jobs) as ex:
        rows = [r for rs in ex.map(one, olds) for r in rs]
    print("| 구버전 | 구버전이 반영한 뒤 남은 편집 | 0.7.5.1에서 모두 되돌린 뒤 | 판정 |\n|---|---|---|---|")
    for r in rows:
        print("| " + " | ".join(map(str, r)) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
