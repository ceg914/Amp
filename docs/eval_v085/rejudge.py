"""저장한 정렬에 경고 규칙만 바꿔 다시 매긴다 (v0.8.1). 모델을 부르지 않는다. 같은 정렬에서 v0.8.0의 규칙과 v0.8.1의 규칙, 문턱을 견준다.

    python docs/eval_v085/rejudge.py <작업> --split vndev --way T --tag _v085 --rule v1 --rule v2:0 --rule v2:1.0 [--out <파일.json>]

v1은 v0.8.0의 규칙(조건을 바꿔 다시 놓은 시각을 읽지 않음)이고 앱의 기본값이다. v2는 채택하지 않은 v0.8.1의 규칙이다. v2 뒤의 수는 차례로 점수의 문턱(``align_risk.LEVEL``), ``HALF``, ``SOFT_NEAR``, ``TWIN`` 이다 (TWIN을 9로 주면 떨어진 다른 자리를 보지 않는다). 채점은 align_warn.py와 같다."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent / "eval_v080"), str(HERE.parent / "eval_v076")]
sys.path.append(str(HERE))


def rows(a, tag: str):
    """성부마다 (조각들, 경고를 다시 매기는 함수). 채점에 쓰는 값은 align_warn.facts와 같다."""
    import cases8

    sys.modules["cases"] = cases8
    import evaluate as E

    from amp.devtools import voice_lyrics_scores as S
    from amp.engine.harmony import align_risk as AR
    from amp.engine.harmony import voice_input as VI
    from amp.engine.harmony import voice_lyrics as VLY
    from amp.lyrics import draft as DR
    from amp.project import separation_store as SS

    O = getattr(E, "OLD", E)  # noqa: E741
    for d in sorted((a.work / a.split).glob("[0-9]*")):
        f = d / f"result{tag}.json"
        if not f.exists():
            continue
        vs, res = pickle.loads((d / "voices.pkl").read_bytes()), json.loads(f.read_text(encoding="utf-8"))
        region = O.region_of(vs, len(vs[0].wave) / 44100)
        for way in a.way:
            if not any(k[0] == way and "align" in g for k, g in res["drafts"].items()):
                continue
            store, m = (SS.listing(d / "harmony")[0], {int(x): y for x, y in res["map"].items()}) if way == "C" else (O.truth_store(d, vs, 44100), {i: f"voice_{i}" for i in range(len(vs))})
            for i, v in enumerate(vs):
                g = res["drafts"].get(f"{way}{i}")
                if not v.lines or not g or "align" not in g:
                    continue
                al = DR.from_dict(g["align"])
                inp = replace(VI.resolve(region, f"voice_{i}", store, {"voices": m, "auto": False}), confirmed=True)
                ev = VLY.evidence(inp)  # 이 평가의 음표는 정답에서 왔다. 위험 판정에 넣으면 정답을 본 것이 된다 (v0.8.0의 evaluate.py와 같다)
                times = {it["id"]: al.lyrics.alignment.timing(it["id"]) for it in al.items}
                rs, check, lead = VLY._rows(al.lyrics, times), al.raw.get("check") or {}, float((al.lyrics.alignment.settings or {}).get("lead_s", 0.0))

                def judged(old: bool, rs=rs, check=check, ev=ev, inp=inp, lead=lead):
                    c = {k: {x: y for x, y in q.items() if x not in ("cool", "star", "rival")} for k, q in check.items()} if old else check
                    return AR.ranges(rs, AR.judge(rs, c, lambda t: inp.axis.song(t) - lead, ev, scored=not old))

                sy = list(al.lyrics.text.syllables)
                own = S.pieces([s.text for s in v.sounds], [s.text for s in sy])
                got = []
                for q, (s, xs) in enumerate(zip(v.sounds, own)):
                    ok = [(sy[x].id, t) for x in xs if (t := al.lyrics.alignment.timing(sy[x].id)).aligned]
                    got.append({"scene": d.name, "voice": f"{way}{i}", "q": q, "err": round(float(ok[0][1].start - s.start), 3) if ok else None, "id": ok[0][0] if ok else "", "at": ok[0][1].start if ok else 0.0})
                yield got, sum(y - x for _l, _t, x, y in v.lines), judged, [r for r in al.reasons if r["kind"] == AR.RISK]


def by_song(old: list[dict], new: list[dict], scenes: list[dict]) -> dict:
    """앞 규칙과 뒤 규칙의 차이 (%p)를 곡 단위로 되뽑는다. 묶음과 씨앗은 final.py와 같다."""
    import final as F
    import numpy as np

    group, out = F.clusters(scenes), {}
    rng = np.random.default_rng(F.SEED)
    for name, pick, hit in (("탐지", lambda r: abs(r["err"]) > 1.0, lambda r: r["inside"] and r["warn_s"] <= F.WHOLE * r["sung"]), ("오경보", lambda r: abs(r["err"]) <= 0.1, lambda r: r["inside"])):
        sums: dict = {}
        for x, y in zip(old, new, strict=True):
            if x["err"] is None or not pick(x):
                continue
            c = sums.setdefault(group[int(x["scene"])], [0, 0, 0])
            c[0] += hit(x)
            c[1] += hit(y)
            c[2] += 1
        t = np.array(list(sums.values()), float).reshape(-1, 3)
        row = {"a": [int(t[:, 0].sum()), int(t[:, 2].sum())], "b": [int(t[:, 1].sum()), int(t[:, 2].sum())], "units": len(t)}
        if len(t) >= F.FEW:
            p = t[rng.integers(0, len(t), (F.ROUNDS, len(t)))].sum(1)
            row["ci_pp"] = [round(float(q), 2) for q in np.percentile(100 * (p[:, 1] - p[:, 0]) / p[:, 2], [2.5, 97.5])]
        out[name] = row
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("work", type=Path)
    p.add_argument("--split", required=True)
    p.add_argument("--way", nargs="+", default=["T"])
    p.add_argument("--tag", default="")
    p.add_argument("--rule", action="append", required=True)
    p.add_argument("--scenes", type=Path, help="장면마다의 곡 (scenes.json). 주면 첫 규칙과 마지막 규칙의 차이를 곡 단위로 되뽑는다")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    import align_warn as W

    from amp.engine.harmony import align_risk as AR

    out, was = {r: [] for r in a.rule}, (AR.LEVEL, AR.HALF, AR.SOFT_NEAR, AR.TWIN)
    same = [0, 0]
    for got, sung, judged, kept in rows(a, a.tag):
        for rule in a.rule:
            for name, x in zip(("LEVEL", "HALF", "SOFT_NEAR", "TWIN"), rule.split(":")[1:]):
                setattr(AR, name, float(x))
            risk = [r for r in judged(rule == "v1") if r["kind"] == AR.RISK]
            AR.LEVEL, AR.HALF, AR.SOFT_NEAR, AR.TWIN = was
            if rule == ("v2" if AR.SCORED else "v1"):
                same[0] += {i for r in risk for i in r["ids"]} == {i for r in kept for i in r["ids"]}
                same[1] += 1
            named, warn = {i for r in risk for i in r["ids"]}, round(sum(r["end"] - r["start"] for r in risk), 3)
            out[rule] += [{**g, "sung": round(sung, 3), "warn_s": warn, "named": g["id"] in named, "inside": g["err"] is not None and any(r["start"] - 1e-6 <= g["at"] <= r["end"] + 1e-6 for r in risk)} for g in got]
    done = {}
    for rule, R in out.items():
        done[rule] = {"범위": W.score(R, lambda r: r["inside"]), "음절": W.score(R, lambda r: r["named"])}
        done[rule]["60% 규칙 없이 탐지"] = [sum(r["inside"] for r in R if r["err"] is not None and abs(r["err"]) > 1), done[rule]["범위"]["탐지"][1]]
        print(f"{a.split:8s} {rule:8s} {json.dumps(done[rule], ensure_ascii=False)}")
    if same[1]:
        print(f"  지금 규칙으로 다시 매긴 것이 저장된 경고와 같은 성부: {same[0]}/{same[1]}")
    if a.scenes:
        done["곡 단위"] = {"from": a.rule[0], "to": a.rule[-1], **by_song(out[a.rule[0]], out[a.rule[-1]], json.loads(a.scenes.read_text(encoding="utf-8")))}
        print("  곡 단위", json.dumps(done["곡 단위"], ensure_ascii=False))
    if a.out:
        a.out.write_text(json.dumps({"rules": done, "rows": out}, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
