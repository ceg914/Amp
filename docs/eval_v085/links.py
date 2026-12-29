"""음표 연결, 멜리스마, 같은 음 재발음을 결과의 꼬리표마다 센다. 채점은 v0.7.6·v0.8.0과 같고 모델을 부르지 않는다. 음표의 정답이 있는 합성 자료에서만 쓴다.

    python docs/eval_v085/links.py <작업> --split final --tag "" _v085 [--out <파일.json>]

재발음은 후보일 뿐이다. 앱은 사용자가 승인하기 전에 음표를 나누지 않는다."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent / "eval_v080"), str(HERE.parent / "eval_v076")]
sys.path.append(str(HERE))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("work", type=Path)
    p.add_argument("--split", required=True)
    p.add_argument("--tag", nargs="+", default=[""])
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    import cases8

    import evaluate as E  # v0.8.0의 것이 cases를 새 자료로 바꾼다
    import cases85
    import score

    for m in (E, getattr(E, "OLD", E)):
        if hasattr(m, "C"):
            m.C = cases8
    sys.modules["cases"] = cases8
    if a.split.startswith("s") and a.split != "s":
        cases8.LINES[a.split] = cases85.LINES[a.split[1:]]
        cases8.SCENES[a.split] = [(x["name"], None, None) for x in json.loads((a.work / a.split / "scenes.json").read_text(encoding="utf-8"))]
    for table in (cases8, cases8.OLD):
        score.SAID.update({x[1]: x[2] for group in table.LINES.values() for rows in group.values() for x in rows})
    out = {}
    for tag in a.tag:
        with tempfile.TemporaryDirectory() as t, contextlib.redirect_stdout(io.StringIO()):  # 채점이 찍는 표에는 가사가 있다
            f = Path(t) / "x.json"
            score.score(argparse.Namespace(work=a.work, split=a.split, scene=None, tag=tag, out=f, way=None))
            x = json.loads(f.read_text(encoding="utf-8"))
        out[tag or "v0.8.0"] = {k: x[k] for k in ("links", "melisma", "same_pitch", "restarts")}
        print(tag or "(꼬리표 없음)", "연결 F1", {k: v["F1"] for k, v in x["links"].items()}, "멜리스마", x["melisma"], "같은 음", x["same_pitch"], "재발음", x["restarts"])
    if a.out:
        a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
