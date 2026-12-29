"""한 음절에 경계가 여럿인 음소와 구간만 다시 맞춘 초안이 구버전 왕복에서 남는지 본다 (v0.8.5, T124).

    git archive a800360 amp | tar -x -C <폴더>
    QT_QPA_PLATFORM=offscreen python docs/eval_v085/roundtrip85.py --old 0.8.0=<폴더> --old 0.7.6=<폴더> …

v0.8.0의 왕복 도구(docs/eval_v080/roundtrip8.py)를 그대로 쓰고 자료만 바꾼다. 저장할 때마다 그 버전의 코드로 메인 창을 따로 띄운다.
구버전은 설치 파일이 아니라 그 커밋의 파이썬 코드다. 소리와 가사는 손으로 만든 것이고 임시 폴더에서만 쓴다."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path

_s = importlib.util.spec_from_file_location("sonatlas_roundtrip_v080", Path(__file__).resolve().parents[1] / "eval_v080/roundtrip8.py")
R = importlib.util.module_from_spec(_s)
_s.loader.exec_module(R)
PLAIN, STEP, CASE = R.content, R.step, R.case


def content(h) -> dict:
    """음소마다 경계를 누가 정했는지까지 본다."""
    d = PLAIN(h)
    for row, v in zip(d["voices"], h.current().voices, strict=True):
        got = getattr(getattr(v.lyrics, "guard", None), "phones", None)
        if got is not None:
            row["edges"] = [[s.text, [[e.time, e.by, e.score] for e in got[s.id].edges]] for s in v.lyrics.text.syllables if s.id in got]
    return d


def step(name: str, root: str, tmp: Path) -> dict:
    R.content = content
    if name != "make":
        return STEP(name, root, tmp)
    from amp.engine.harmony import align_risk as AR
    from amp.lyrics import draft as DR
    from amp.lyrics import phones as PH
    from amp.project import voice_lyrics as VL

    put = VL.put

    def measured(st, sid, _k, t):  # 앱이 잰 것처럼 음절 안의 경계를 모두 채운다
        n = len(PH.symbols_of(st, sid)[0]) - 1
        return PH.put_measured(st, {sid: {q: (round(t + 0.1 * q, 3), 0.9, "시험") for q in range(n)}})[0]

    def both(folder, d):  # 구간만 다시 맞춘 초안을 하나 더 둔다
        put(folder, d)
        a, b = d.lyrics.text.syllables[:2]
        items = tuple({"id": s.id, "text": s.text, "old": [1.0, 1.4], "new": [1.2 + k, 1.5 + k], "raw": None, "score": 0.4, "start_source": src, "end_source": "model", "origin": o, "before": [1.0, 1.4]}
                      for k, (s, src, o) in enumerate(((a, "user", "pinned"), (b, "model", "range"))))
        why = {"kind": AR.RISK, "level": "check", "start": 1.2, "end": 1.5, "text": a.text, "ids": [a.id], "why": "시험"}
        put(folder, DR.new(DR.ALIGN, region_id=d.region_id, voice_id=d.voice_id, voice_name=d.voice_name, start=d.start, end=d.end, input=d.input, axis={}, lyrics=d.lyrics, items=items, reasons=(why,),
                           info={"mode": "range", "from": d.draft_id, "range": [1.2, 2.5], "pins": {a.id: 1.2}, "changed": [a.id, b.id]}))

    PH.set_edge, VL.put = measured, both
    return STEP(name, root, tmp)


def drafts(root: str) -> list:
    from amp.project import voice_lyrics as VL

    folder = Path(root) / "analysis/harmony"
    return sorted((d.kind, d.info.get("mode"), sorted((d.info.get("pins") or {}).values()), json.dumps(d.items, ensure_ascii=False)) for d in VL.listing(folder))


def case(version: str, old: str, made: str, base: dict) -> tuple[str, list[str]]:
    _v, bad = CASE(version, old, made, base)
    if version.startswith("0.8"):  # 이 버전부터는 음소를 알아서 저장할 때 함께 적는다. '모르고 버린다'는 앞 버전에만 묻는다
        bad = [b for b in bad if "구버전이 음소 표시를 버림" not in b]
    was = drafts(made)
    with tempfile.TemporaryDirectory(prefix="v085-roundtrip-") as d:
        tmp, a = Path(d), str(Path(d) / "열고 저장")
        shutil.copytree(made, a)
        x = R.O.run(old, "save", a, tmp)
        for name, good, why in (("구버전이 연 초안의 수", x.get("drafts", 2) == 2, x.get("drafts")), ("저장만: 초안", drafts(a) == was, ""), ("저장만: 구버전의 알림", not x["messages"] or version != "0.8.0", x["messages"])):
            if not good:
                bad.append(f"{version}: {name} {why}")
    n = [len(e) for _t, e in base["voices"][0]["edges"]]
    if max(n) < 2:
        bad.append(f"{version}: 경계가 둘인 음절이 없음 {n}")
    return version, bad


R.step, R.case, R.__file__ = step, case, str(Path(__file__).resolve())  # 하위 프로세스가 이 파일을 다시 부르게 한다

if __name__ == "__main__":
    sys.exit(R.main())
