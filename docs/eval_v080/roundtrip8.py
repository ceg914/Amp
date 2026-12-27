"""음소 시각과 누설 근거를 넣은 프로젝트가 구버전 왕복에서 남는지 본다 (v0.8.0, T103).

    git archive 24b79cf amp | tar -x -C <폴더>
    QT_QPA_PLATFORM=offscreen python docs/eval_v080/roundtrip8.py --old 0.7.6=<폴더> --old 0.7.5.2=<폴더> …

v0.7.6의 왕복 도구(docs/eval_v076/roundtrip.py)에 음소만 더했다. 저장할 때마다 그 버전의 코드로 메인 창을 따로 띄운다.
구버전은 설치 파일이 아니라 그 커밋의 파이썬 코드다. 소리와 가사는 손으로 만든 것이고 임시 폴더에서만 쓴다."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_s = importlib.util.spec_from_file_location("sonatlas_roundtrip_v076", ROOT / "docs/eval_v076/roundtrip.py")
O = importlib.util.module_from_spec(_s)
_s.loader.exec_module(O)
PLAIN = O.content


def stale(state, sid: str) -> bool:
    """발음이나 시각이 바뀌어 쓰지 않는 음소인가. 앱은 '맞지 않음'으로 보이고 내보내지 않는다."""
    from amp.lyrics import phones as PH

    return bool(PH.problem(state, sid))


def content(h) -> dict:
    d = PLAIN(h)
    for row, v in zip(d["voices"], h.current().voices, strict=True):
        got = getattr(getattr(v.lyrics, "guard", None), "phones", None)
        if got is not None:
            row["phones"] = [[s.text, list(got[s.id].symbols), [e.time for e in got[s.id].edges], got[s.id].locked, got[s.id].confirmed, stale(v.lyrics, s.id)] for s in v.lyrics.text.syllables if s.id in got]
    return d


def step(name: str, root: str, tmp: Path) -> dict:
    O.content = content
    if name == "edit":  # 잠금을 아는 버전에서는 사용자처럼 먼저 푼다
        app, w, said = O.B._window(tmp)
        O.B._open(app, w, root)
        h = w.harmony
        h.set_active(True)
        h.select_voice(h.current().voices[0].voice_id)
        from amp.lyrics import ops

        sid = h.doc.lyrics.text.syllables[0].id
        if hasattr(h.doc.lyrics, "guard"):
            from amp.lyrics import guard as GD

            h.doc.push_lyrics(GD.lock(h.doc.lyrics, [sid], False), "잠금 풀기")
        h.doc.push_lyrics(ops.set_times(h.doc.lyrics, {sid: (1.1, 1.3)}), "시각")
        h.apply_lyrics("가 나 바\n사")
        out = {"saved": bool(w.save()), "messages": [x for x in said if x]} | content(h)
        w.session.close()
        return out
    if name != "make":
        return O.step(name, root, tmp)
    from amp.lyrics import guard as GD
    from amp.lyrics import phones as PH

    lock = GD.lock

    def more(state, ids):  # 음소를 정하고 나서 음절을 잠근다
        st = state
        for k, s in enumerate(st.text.syllables[:4]):
            symbols, _why = PH.symbols_of(st, s.id)
            if len(symbols) > 1 and st.alignment.timing(s.id).aligned:
                st = PH.set_edge(st, s.id, 0, round(st.alignment.timing(s.id).start + 0.05 + 0.01 * k, 3))
        return lock(PH.lock(st, [ids[0]]), ids)

    GD.lock = more
    return O.step(name, root, tmp)


def leaks(root: str) -> Path:
    from amp.project import voice_lyrics as VL

    return VL._leaks_path(Path(root) / "analysis/harmony", "region_001")


def case(version: str, old: str, made: str, base: dict) -> tuple[str, list[str]]:
    bad: list[str] = []
    ok = lambda name, good, why="": bad.append(f"{version}: {name} {why}") if not good else None  # noqa: E731
    says = lambda y: json.dumps(y["voices"][0].get("phones"), ensure_ascii=False)  # noqa: E731
    with tempfile.TemporaryDirectory(prefix="phones-roundtrip-") as d:
        tmp = Path(d)

        def new(name):
            shutil.copytree(made, tmp / name)
            return str(tmp / name)

        a = new("저장만")
        O.run(old, "save", a, tmp)
        region = json.loads((Path(a) / "analysis/harmony/region_001/region.json").read_text(encoding="utf-8"))
        ok("구버전이 음소 표시를 버림", version == "이 버전" or "voice_phones" not in region)
        y = O.run(str(ROOT), "look", a, tmp)
        ok("저장만 한 뒤", y["voices"] == base["voices"], says(y))
        ok("누설 근거 파일", leaks(a).exists())
        O.run(str(ROOT), "save", a, tmp)
        ok("다시 저장한 뒤", O.run(str(ROOT), "look", a, tmp)["voices"] == base["voices"])
        b = new("고침")
        O.run(old, "edit", b, tmp)  # 첫 음절의 시각을 옮기고 가사를 고친다
        y = O.run(str(ROOT), "look", b, tmp)
        got, was = y["voices"][0].get("phones") or [], base["voices"][0]["phones"]
        ok("고친 뒤: 구버전의 편집", y["voices"][0]["text"] == "가 나 바\n사" and y["voices"][0]["times"][0][1:] == [1.1, 1.3])
        ok("고친 뒤: 글자가 같은 음절의 음소", [p[:5] for p in was if p[0] in ("가", "나")] == [p[:5] for p in got if p[0] in ("가", "나")], says(y))
        ok("고친 뒤: 바뀐 음절에 옛 음소가 쓰이지 않음", all(p[5] for p in got if p[0] not in ("가", "나")), says(y))
        c = O.run(old, "copy", new("사본전"), tmp)["root"]
        y = O.run(str(ROOT), "look", c, tmp)
        ok("다른 이름으로 저장", y["voices"] == base["voices"], says(y))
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
    O.__file__ = str(Path(__file__).resolve())  # 하위 프로세스가 이 파일을 다시 부르게 한다
    sys.path.insert(0, str(ROOT))
    with tempfile.TemporaryDirectory(prefix="phones-roundtrip-") as d:
        base = O.run(str(ROOT), "make", "", Path(d))
        was = base["voices"][0]["phones"]
        assert len(was) >= 3 and [p[0] for p in was if p[3]] == ["가"], was
        f = leaks(base["root"])
        f.parent.mkdir(parents=True, exist_ok=True)
        from amp.project import voice_lyrics as VL

        VL.write_leaks(Path(base["root"]) / "analysis/harmony", "region_001", {})
        with ThreadPoolExecutor(a.jobs) as ex:
            got = list(ex.map(lambda x: case(x.split("=", 1)[0], str(Path(x.split("=", 1)[1]).resolve()), base["root"], base), a.old))
    print(f"음소 시각을 정한 음절 {len(was)}개, 그 가운데 잠근 것 1개\n\n| 저장한 버전 | 저장만 | 가사와 시각을 고치고 저장 | 다른 이름으로 저장 |\n|---|---|---|---|")
    for version, bad in got:
        cell = lambda *ks: "실패" if any(k in b for b in bad for k in ks) else "남음"  # noqa: E731
        print(f"| {version} | {cell('저장만', '버림', '누설', '다시 저장')} | {cell('고친 뒤')} | {cell('다른 이름')} |")
    bad = [b for _v, bs in got for b in bs]
    print("\n".join(["", "어긋난 것:", *bad]) if bad else "\n어긋난 것 없음")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
