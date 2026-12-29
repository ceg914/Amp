"""구간 맞추기를 모의로 잰다: 자동, 시작점 1개, 2개, 그리고 시작점을 한두 음절 틀리게 찍었을 때 (v0.8.7, T133·T134).

    python docs/eval_v100/pins.py <작업> --split vnseal --way T --models <폴더> --out <파일.json>

- 사람이 찍은 것이 아니다. 정답의 시작에 표준편차 60ms의 흔들림을 더해 손을 흉내 냈다. 실제 사람의 정확도와 시간은 재지 못했다
- 고치는 곳: 1초 넘게 틀린 음절이 이어진 구간. 사람이 듣고 찾았다고 치고 전부 찾았다고 놓은 값이라, 실제로는 이보다 덜 고쳐진다
- 구간마다 처음 정렬에서 따로 출발한다(앞 구간의 결과를 물려받지 않는다). '나빠진 구간'은 찍은 음절을 뺀 나머지의 평균 오차가 50ms 넘게 는 구간이다
- 틀리게 찍기: 첫 음절의 시작점을 k음절 뒤(뒤가 없으면 앞)의 정답 자리에 놓는다. 한 음절을 헷갈린 사람과 같다
- 시작점이 이웃 음절을 넘으면 이웃도 다시 놓인다. 그 음절의 오차도 표와 '나빠진 구간'에 넣는다
- 이미 열어 본 자료다. 회귀 비교이며 독립 검증이 아니다. 기록에는 불투명한 번호와 수만 남긴다"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent / "eval_v085"), str(HERE.parent / "eval_v080"), str(HERE.parent / "eval_v076")]
HAND = 0.06
WAYS = {"자동": (0, 0), "1개": (1, 0), "2개": (2, 0), "1개, 한 음절 틀림": (1, 1), "1개, 두 음절 틀림": (1, 2), "2개, 첫 점이 한 음절 틀림": (2, 1)}


def table(rows: list[dict], how: str, pins: bool) -> dict:
    R = [r for r in rows if pins or not r["pinned"].get(how)]
    e = np.array([abs(r["off"][how]) if r["off"][how] is not None else np.inf for r in R])
    f = e[np.isfinite(e)]
    return {"how": how, "pinned_counted": pins, "n": len(e), "missing": int((~np.isfinite(e)).sum()), "in100": int((e <= .1).sum()), "over1s": int((f > 1).sum()),
            "p50_s": round(float(np.median(f)), 3), "p95_s": round(float(np.quantile(f, .95)), 3)} if len(f) else {"how": how, "pinned_counted": pins, "n": len(e)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work", type=Path)
    ap.add_argument("--split", required=True)
    ap.add_argument("--way", default="T")
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--part", default="0/1", help="장면을 나눠 함께 돌릴 때: 몇째/몇")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import cases8

    sys.modules.setdefault("cases", cases8)
    import evaluate as OLD
    from quick import Runner

    from amp.core.errors import AmpError
    from amp.devtools import voice_lyrics_scores as S
    from amp.engine.harmony import align_risk as AR
    from amp.engine.harmony import range_align as RA
    from amp.engine.harmony import voice_input as VI
    from amp.engine.harmony import voice_lyrics as VLY
    from amp.lyrics import engine as LE
    from amp.lyrics import guard as GD
    from amp.lyrics import pronunciation as PR
    from amp.lyrics.model import LyricsState
    from amp.lyrics.pronunciation import english
    from amp.project import separation_store as SS

    PR.enable_kanji()
    if (path := english.find_installed()) is not None:
        PR.enable_english(path)
    calls: list[str] = []
    run = Runner(1)
    eng = LE.LyricsEngine(lambda cmd, *x: (calls.append(cmd), run(cmd, *x))[1])
    k0, of = map(int, a.part.split("/"))
    rows, ranges, facts, took = [], [], defaultdict(int), []
    for n_scene, d in enumerate(sorted(x for x in (a.work / a.split).glob("[0-9]*") if (x / "voices.pkl").exists())):
        if n_scene % of != k0:
            continue
        vs = pickle.loads((d / "voices.pkl").read_bytes())
        region = OLD.region_of(vs, len(vs[0].wave) / 44100)
        if a.way == "C":
            s = SS.listing(d / "harmony")[0]
            m, _corr = OLD.slot_map(s, vs)
        else:
            s, m = OLD.truth_store(d, vs, 44100), {i: f"voice_{i}" for i in range(len(vs))}
        for i, v in enumerate(vs):
            if not v.lines:
                continue
            opt = VLY.Options("", str(a.models / "lyrics_align"), str(d / "cache"), language=v.lines[0][0], model="turbo", device="cpu")
            inp = replace(VI.resolve(region, f"voice_{i}", s, {"voices": m, "auto": False}), confirmed=True)
            st = PR.sync(GD.set_text(LyricsState(), "\n".join(x[1] for x in v.lines)))
            base = replace(region.voices[i], lyrics=st, notes=())
            r = region.with_voice(base)
            one, sy = VLY.align(inp, base, r, opt, engine=eng), list(st.text.syllables)
            true = {sy[g[0]].id: x.start for x, g in zip(v.sounds, S.pieces([q.text for q in v.sounds], [q.text for q in sy])) if g}
            order = [q.id for q in sy]
            heads = [k for k in order if k in true]
            pos = {k: j for j, k in enumerate(heads)}
            start = lambda dr: {k: (t.start if (t := dr.lyrics.alignment.timing(k)).aligned else None) for k in order}  # noqa: E731
            t0 = start(one)
            err = lambda T: {k: None if T[k] is None else T[k] - true[k] for k in heads}  # noqa: E731
            first = err(t0)
            groups: list[list[str]] = []
            for k in heads:
                if first[k] is not None and abs(first[k]) > 1.0:
                    if groups and pos[k] == pos[groups[-1][-1]] + 1:
                        groups[-1].append(k)
                    else:
                        groups.append([k])
            warned = {k for x in one.reasons if x["kind"] == AR.RISK for k in x["ids"]}
            result = {"그대로": dict(first)} | {w: dict(first) for w in WAYS}
            pinned: dict[str, set] = {w: set() for w in WAYS}
            for gi, g in enumerate(groups):
                ids = order[order.index(g[0]): order.index(g[-1]) + 1]
                row = {"scene": d.name, "voice": i, "lang": v.lines[0][0], "range": gi, "syllables": len(g), "warned": bool(set(g) & warned), "how": {}}
                for wi, (w, (n, wrong)) in enumerate(WAYS.items()):
                    rng = np.random.default_rng((871, n_scene, i, gi, wi))
                    at = {}
                    for q, k in enumerate(dict.fromkeys(([], g[:1], [g[0], g[-1]])[n])):
                        j = pos[k]
                        if wrong and q == 0:
                            j = j + wrong if j + wrong < len(heads) else max(0, j - wrong)
                        at[k] = max(0.0, float(true[heads[j]] + rng.normal(0, HAND)))
                    t = time.monotonic()
                    try:
                        got = start(RA.run(inp, base, r, opt, ids, at, over=one, engine=eng))
                    except AmpError as e:
                        why = re.sub(r"'.*'|-?[0-9.]+", "…", str(e)).split(". ")[0][:60]
                        row["how"][w] = {"refused": why}
                        facts[f"{w} 못 함"] += 1
                        continue
                    took.append(time.monotonic() - t)
                    x0, x1 = RA.plan([RA.Spot(q.id, q.text, t0[q.id], None if t0[q.id] is None else one.lyrics.alignment.timing(q.id).end, False) for q in sy], ids, at, max(inp.start, inp.axis.zero), min(inp.end, inp.axis.end))[1]
                    wide = order[x0:x1]  # 시작점이 이웃을 넘으면 앱은 이웃까지 넓혀 보인다
                    facts["이웃까지 넓힌 음절"] += len(set(wide) - set(ids))
                    out = [k for k in order if k not in wide and got[k] != t0[k]]
                    ts = [x for k in order if (x := got[k]) is not None]
                    facts["구간 밖이 움직임"] += len(out)
                    facts["순서 뒤집힘"] += any(y < x - 1e-6 for x, y in zip(ts, ts[1:]))
                    rest = [k for k in heads if k in wide and k not in at]
                    e0, e1 = ([abs(E[k]) if E[k] is not None else 10.0 for k in rest] for E in (first, err(got)))
                    d_mae = float(np.mean(e1) - np.mean(e0)) if rest else 0.0
                    row["how"][w] = {"mae_before": round(float(np.mean(e0)), 3) if rest else None, "mae_after": round(float(np.mean(e1)), 3) if rest else None,
                                     "verdict": "한 음절뿐" if not rest else "나빠짐" if d_mae > .05 else "나아짐" if d_mae < -.05 else "그대로"}
                    result[w].update({k: err(got)[k] for k in heads if k in wide})
                    pinned[w] |= set(at)
                ranges.append(row)
            rows += [{"lang": v.lines[0][0], "off": {w: result[w][k] for w in result}, "pinned": {w: k in p for w, p in pinned.items()}} for k in heads]
        print(a.split, d.name, len(rows), len(ranges), flush=True)
    assert "asr" not in calls
    a.out.write_text(json.dumps({"split": a.split, "way": a.way, "rows": rows, "ranges": ranges, "facts": dict(facts), "took": took, "asr": calls.count("asr")}), encoding="utf-8")
    return 0


def merge(parts: list[Path], out: Path) -> None:
    """나눠 돌린 것을 합쳐 표로 만든다. 음절마다의 값은 남기지 않는다."""
    P = [json.loads(p.read_text(encoding="utf-8")) for p in parts]
    rows, ranges = [r for p in P for r in p["rows"]], [r for p in P for r in p["ranges"]]
    facts: dict = defaultdict(int)
    for p in P:
        for k, v in p["facts"].items():
            facts[k] += v
    took = [x for p in P for x in p["took"]]
    hows = ["그대로", *WAYS]
    res = {"kind": "모의 (사람이 찍은 것이 아님)", "split": P[0]["split"], "way": P[0]["way"], "hand_sd_s": HAND, "opened_before": True, "asr_calls": sum(p["asr"] for p in P), "facts": dict(facts),
           "refit_s": {"p50": round(float(np.median(took)), 2), "p95": round(float(np.quantile(took, .95)), 2), "note": "정렬 모델의 출력을 다시 쓴 시간 (처음 한 번은 모델이 돈다)"} if took else {}, "languages": {}}
    for lang in [x for x in ("ko", "ja", "en", "zh") if any(r["lang"] == x for r in rows)] + ["전체"]:
        R, G = [r for r in rows if lang in (r["lang"], "전체")], [g for g in ranges if lang in (g["lang"], "전체")]
        v = {w: dict(sorted({x: sum(g["how"][w].get("verdict", "거절") == x for g in G) for x in ("나아짐", "그대로", "나빠짐", "거절", "한 음절뿐")}.items())) for w in WAYS}
        res["languages"][lang] = {"ranges": len(G), "ranges_warned": sum(g["warned"] for g in G), "table": [table(R, w, True) for w in hows] + [table(R, w, False) for w in hows[1:]], "ranges_by_result": v}
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for lang, x in res["languages"].items():
        for t in x["table"]:
            if t["pinned_counted"]:
                print(lang, t["how"], f"±100ms {t['in100']}/{t['n']}", "1초 초과", t["over1s"], "P95", t["p95_s"], x["ranges_by_result"].get(t["how"], ""))


if __name__ == "__main__":
    if sys.argv[1:2] == ["merge"]:
        merge([Path(x) for x in sys.argv[3:]], Path(sys.argv[2]))
    else:
        raise SystemExit(main())
