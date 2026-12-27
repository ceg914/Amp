"""'발성 경계 검토'의 제안을 모두 받았을 때 음절의 시작과 끝이 정답에 가까워지는지 따로 잰다 (T95). 모델을 부르지 않는다. evaluate.py run의 정렬 결과를 읽는다.

    python docs/eval_v080/ends.py <작업> --split dev vdev [--regression] [--fade 0] [--out <파일.json>]

--fade 0은 잦아드는 꼬리를 자르지 않은 v0.7.6의 규칙이다. 실가창은 주석을 믿기 어려운 조각을 뺀 표도 낸다(rules.md)."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE), str(HERE.parent / "eval_v076")]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work", type=Path)
    ap.add_argument("--split", nargs="+", default=["dev"])
    ap.add_argument("--regression", action="store_true", help="v0.7.6의 자료")
    ap.add_argument("--fade", type=float, help="FADE_DB를 바꿔 본다 (dev에서만)")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    import cases8

    if a.regression:
        sys.modules["cases"] = cases8.OLD
    import evaluate as E
    from amp.devtools import voice_lyrics_scores as S
    from amp.engine.harmony import voice_evidence as VE
    from amp.engine.harmony import voice_input as VI
    from amp.engine.harmony import voice_lyrics as VLY
    from amp.lyrics import draft as DR
    from amp.project import separation_store as SS
    from score8 import DOUBT_S, doubt, table

    O, C = getattr(E, "OLD", E), cases8.OLD if a.regression else cases8  # noqa: E741
    if a.fade is not None:
        VE.FADE_DB = a.fade
    got: dict[tuple, list] = {}
    for split in a.split:
        if not a.regression:
            E.NEW.names(a.work, split) if hasattr(E, "NEW") else E.names(a.work, split)
        for k in range(len(C.SCENES[split])):
            d = O.folder(a.work, split, k)
            if not (d / "result.json").exists():
                continue
            vs, res = pickle.loads((d / "voices.pkl").read_bytes()), json.loads((d / "result.json").read_text(encoding="utf-8"))
            region = O.region_of(vs, len(vs[0].wave) / C.SR)
            for way in "CT":
                if way + "0" not in res["drafts"]:
                    continue
                s, m = (SS.listing(d / "harmony")[0], {int(x): y for x, y in res["map"].items()}) if way == "C" else (O.truth_store(d, vs, C.SR), {i: f"voice_{i}" for i in range(len(vs))})
                for i, v in enumerate(vs):
                    if not v.lines:
                        continue
                    st = DR.from_dict(res["drafts"][f"{way}{i}"]["align"]).lyrics
                    inp = replace(VI.resolve(region, f"voice_{i}", s, {"voices": m, "auto": False}), confirmed=True)
                    r = region.with_voice(replace(region.voices[i], lyrics=st))
                    new = {x["id"]: x["new"] for x in VLY.check_bounds(inp, r.voices[i], r).items if not x["conflict"]}
                    sy, at = list(st.text.syllables), st.alignment.timing
                    sure = split[0] == "v" and not (lambda g, ring: ring >= DOUBT_S and ring >= 0.5 * g)(*doubt(v, C.SR))
                    name = "V" if split[0] == "v" else way
                    for x, g in zip(v.sounds, S.pieces([q.text for q in v.sounds], [q.text for q in sy])):
                        if not g or not at(sy[g[0]].id).aligned or not at(sy[g[-1]].id).aligned:
                            row = None
                        else:
                            p, q = sy[g[0]].id, sy[g[-1]].id
                            row = (at(p).start - x.start, new.get(p, [at(p).start])[0] - x.start, at(q).end - x.end, new.get(q, [0, at(q).end])[1] - x.end)
                        for w in (name, *(["V주석확인"] if sure else [])):
                            for lang in (v.lines[0][0], "전체"):
                                got.setdefault((split, w, lang), []).append(row)
    rows, data = [], {}
    for key, xs in got.items():
        e = np.round(np.abs(np.array([x for x in xs if x is not None])), 6)  # 0.1초에 딱 걸린 값을 소수 오차로 빼지 않는다
        for name, c in (("시작", 0), ("끝", 2)):
            f = lambda j, e=e, n=len(xs): {"n": n, "found": len(e), "within50": int((e[:, j] <= 0.05).sum()), "within100": int((e[:, j] <= 0.1).sum()), "median_ms": round(1000 * float(np.median(e[:, j])), 1), "p90_ms": round(1000 * float(np.percentile(e[:, j], 90)), 1), "p95_ms": round(1000 * float(np.percentile(e[:, j], 95)), 1)}  # noqa: E731
            x, y = f(c), f(c + 1)
            data.setdefault(" · ".join(key), {})[name] = {"정렬한 그대로": x, "제안대로": y}
            rows.append([*key, name, *(f"{x[q]} → {y[q]}" for q in ("within50", "within100")), x["n"], *(f"{x[q]:.0f} → {y[q]:.0f}" for q in ("median_ms", "p90_ms", "p95_ms"))])
    print(table(["자료", "길", "언어", "자리", "±50ms", "±100ms", "음절", "중앙값(ms)", "P90", "P95"], rows))
    if a.out:
        a.out.write_text(json.dumps({"fade_db": VE.FADE_DB, "result": data}, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
