"""음표 연결, 멜리스마, 같은 음 재발음을 v0.7.6의 채점 코드로 센다 (T96). 모델을 부르지 않는다. evaluate.py run의 결과를 읽는다.

    python docs/eval_v080/notes.py <작업> --split dev final [--regression] [--out <파일.json>]

재발음은 v0.7.6의 규칙과 지금 규칙을 나란히 낸다. 후보일 뿐이고, 앱은 사용자가 승인하기 전에 음표를 나누지 않는다."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE), str(HERE.parent / "eval_v076")]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work", type=Path)
    ap.add_argument("--split", nargs="+", default=["dev"])
    ap.add_argument("--regression", action="store_true", help="v0.7.6의 자료")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    import cases8

    import evaluate as E  # 이 폴더의 것이 새 자료를 쓰도록 바꾼다
    if a.regression:
        sys.modules["cases"] = cases8.OLD
        for m in (E, getattr(E, "OLD", E)):
            if hasattr(m, "C"):
                m.C = cases8.OLD
    import score
    from amp.engine.harmony import voice_evidence as VE

    for table in (cases8, cases8.OLD):
        score.SAID.update({x[1]: x[2] for group in table.LINES.values() for rows in group.values() for x in rows})
    now, out = (VE.LATE_S, VE.SIDE_DB), {}
    for split in a.split:
        got = {}
        for name, (late, side) in {"지금": now, "v0.7.6 규칙": (0.0, 1e9)}.items():
            VE.LATE_S, VE.SIDE_DB = late, side
            with tempfile.TemporaryDirectory() as t, contextlib.redirect_stdout(io.StringIO()):  # 채점이 찍는 표에는 가사가 있다
                f = Path(t) / "x.json"
                score.score(argparse.Namespace(work=a.work, split=split, scene=None, tag="", out=f, way=None))
                got[name] = json.loads(f.read_text(encoding="utf-8"))
        VE.LATE_S, VE.SIDE_DB = now
        x = got["지금"]
        out[split] = {"links": x["links"], "melisma": x["melisma"], "same_pitch": x["same_pitch"], "restarts": x["restarts"], "restarts_076": got["v0.7.6 규칙"]["restarts"]}
        print(f"\n== {split}")
        print("음표 연결 F1:", ", ".join(f"{k} {v['F1']}" for k, v in x["links"].items()))
        print("멜리스마:", x["melisma"], " 같은 음:", x["same_pitch"])
        for way, r in x["restarts"].items():
            o = out[split]["restarts_076"][way]
            print(f"재발음 {way}: v0.7.6 규칙 찾음 {o['찾음']} 헛짚음 {o['잘못 짚음']} → 지금 찾음 {r['찾음']} 헛짚음 {r['잘못 짚음']} (여러 박인 음절 안 {o['여러 박인 조각 안']} → {r['여러 박인 조각 안']})")
    if a.out:
        a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
