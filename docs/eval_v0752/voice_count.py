"""T59: Harmonic v2의 성부 수 정확도 0.000이 어디서 나오는가 (v0.7.5.2, 명세 6장). 진단용이다.

    python docs/eval_v0752/voice_count.py run --cache <context.py가 쓴 폴더> --jobs 3 --out voice_count.json
    python docs/eval_v0752/voice_count.py drops voice_count.json --jobs 3
    python docs/eval_v0752/voice_count.py show voice_count.json

자료는 v0.7.5.1의 최종 14곡이다 (이미 본 자료). 알고리즘과 채점기는 고치지 않고 부르기만 한다.

지표
    원래      추정 성부의 수(len) == 정답 성부의 수. 95초 전체에서 음표가 하나라도 있으면 한 성부로 센다. v0.7.4.5부터 쓴 값이다
    2초       모두 합쳐 2초 넘게 소리 내는 추정 성부만 센다
    5%        가장 오래 부르는 추정 성부의 5% 넘게 소리 내는 것만 센다
    동시      0.1초 넘게 이어진 동시 발성 수의 최댓값. 정답도 같은 법으로 센다
    프레임    10ms 프레임마다 동시 발성 수가 정답과 같은 비율 (정답이나 추정이 소리 내는 프레임)
남는 성부  정답과 일대일로 짝지은 뒤 남은 추정 성부. 그 소리가 같은 시각의 정답과 어떤 음정인지, 어디서 시작하는지 본다
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import context as CX  # noqa: E402

from amp.devtools import harmony_combine as X  # noqa: E402
from amp.devtools import harmony_eval as H  # noqa: E402
from amp.devtools import voice_join_cases as JC  # noqa: E402
from amp.devtools import voice_join_eval as JE  # noqa: E402
from amp.devtools import voice_sep_eval as EV  # noqa: E402

FR, SR, TOL = 100, JC.SR, 50.0
PATHS = {"A": "Harmonic v2 · 자동", "A지정": "Harmonic v2 · 정답 수를 지정", "A상한없음": "Harmonic v2 · 5% 기준의 0.6초 상한을 뺀 진단용", "B": "M0TET linear · 자동", "C": "모델 내부 F0 (S0)", "D0": "분리(S0) → 다시 채보", "E": "정답 파형 → 다시 채보"}
RATIOS = {"유니즌": 0.0, "옥타브 위": 1200.0, "옥타브 아래": -1200.0, "3배음": 1902.0, "두 옥타브 위": 2400.0, "3배음 아래": -1902.0}


def uncapped(y, sr: int, n: int):
    """성부를 하나 늘리는 기준(전체의 5%, 0.2~0.6초)에서 위쪽 상한만 뺀다. 원인을 확인하는 계산이고 앱에는 없다."""
    from amp.engine.harmony import tracking as TR

    def count(stems, max_voices, slack=TR.TRANSITION_FRAMES):
        w = [len(s) * s.score for s in stems]
        kept = [0.0] + [sum(w[i] for i in TR._depth_drop(stems, v, slack)[0]) for v in range(1, max_voices + 1)]
        return max([v for v in range(2, max_voices + 1) if kept[v] - kept[v - 1] >= max(20.0, 0.05 * sum(w))], default=min(1, len(stems)))
    was, TR.estimate_count = TR.estimate_count, count
    try:
        return X.analyze("harmonic_v2", y, sr, n)
    finally:
        TR.estimate_count = was


def drops(i: int) -> dict:
    """성부 수를 정답으로 지정했을 때 어느 줄기를 버리는지. 줄기 = 이어진 음 하나쯤. 추적기의 link를 그대로 부르고 들어온 것과 나간 것만 적는다."""
    from amp.engine.harmony import tracking as TR

    c = JC.make("final", i)
    y, V, got, was = np.ascontiguousarray(c.y), len(c.stems), [], TR.link

    def link(stems, v):
        out = was(stems, v)
        got.append((stems, v, out[1]))
        return out
    TR.link = link
    try:
        X.analyze("harmonic_v2", y, SR, c.max_voices, V)
    finally:
        TR.link = was
    stems, v, gone = got[0]
    n = max(s.b for s in stems) + 1
    depth = np.zeros(n + 1, int)
    for s in stems:
        depth[s.a] += 1
        depth[s.b + 1] -= 1
    over = np.cumsum(depth)[:n] > v
    ex = [int(over[stems[k].a: stems[k].b + 1].sum()) for k in gone]
    return {"song": i + 1, "V": v, "stems": len(stems), "dropped": len(gone), "all_s": round(sum(len(s) for s in stems) / FR, 1), "dropped_s": round(sum(len(stems[k]) for k in gone) / FR, 1),
            "dropped_median_s": round(float(np.median([len(stems[k]) for k in gone] or [0])) / FR, 2), "excess_median_s": round(float(np.median(ex or [0])) / FR, 2), "excess_share": round(sum(ex) / max(1, sum(len(stems[k]) for k in gone)), 3)}


def at_once(F: list[np.ndarray], T: int) -> np.ndarray:
    return sum((np.isfinite(H._pad(f, T)) & (np.nan_to_num(H._pad(f, T)) > 0)).astype(int) for f in F) if F else np.zeros(T, int)


def most(n: np.ndarray, need: int = 10) -> int:
    """need 프레임 넘게 이어진 동시 발성 수의 최댓값."""
    return max((k for k in range(1, int(n.max(initial=0)) + 1) if any(b - a >= need for a, b in H._runs(n >= k))), default=0)


def look(r, c, events: list[str]) -> dict:
    from scipy.optimize import linear_sum_assignment

    T = max(len(x) for x in (*c.refs, *(v.f0_hz for v in r.voices)))
    refs, est = [H._pad(x, T) for x in c.refs], [H._pad(v.f0_hz, T) for v in r.voices]
    est = [np.where(np.nan_to_num(e) > 0, e, np.nan) for e in est]
    with np.errstate(invalid="ignore"):
        hit = np.array([[int((np.abs(H._cents(e, q)) <= TOL).sum()) for e in est] for q in refs]).reshape(len(refs), len(est))
    ri, ej = linear_sum_assignment(-hit) if hit.size else ((), ())
    pair = {int(b): int(a) for a, b in zip(ri, ej) if hit[a, b]}
    voiced = [int(np.isfinite(e).sum()) for e in est]
    a, b = at_once(refs, T), at_once(est, T)
    on = (a > 0) | (b > 0)
    rows = []
    for j, e in enumerate(est):
        near = {}
        fr = np.isfinite(e)
        with np.errstate(invalid="ignore"):
            for name, d in RATIOS.items():
                near[name] = round(float((np.any([np.abs(H._cents(e, q) - d) <= TOL for q in refs], axis=0) & fr).sum() / max(1, fr.sum())), 3)
        ns = sorted(r.voices[j].notes, key=lambda n: n.start)
        t0 = float(np.flatnonzero(fr)[0] / FR) if fr.any() else None
        where = next((ev for m, ev in zip(JC.MARKS, events) if t0 is not None and m - JC.BEFORE <= t0 <= m + JC.AFTER + 1.0), "")
        rows.append({"voiced_s": round(voiced[j] / FR, 2), "notes": len(ns), "pair": pair.get(j), "first": t0, "first_event": where, "near": near,
                     "alone": round(float((fr & (a < b)).sum() / max(1, fr.sum())), 3), "median_hz": round(float(np.nanmedian(e)), 1) if fr.any() else None})
    edges = np.array(sorted({t for ns in c.notes for n in ns for t in (float(n[0]), float(n[1]))}))
    over = [(s, e) for s, e in H._runs(b > a)]  # 정답보다 많이 소리 내는 자리
    close = [bool(len(edges)) and float(np.abs(edges - (s + e) / 2 / FR).min()) <= 0.2 for s, e in over]
    return {"over_runs": len(over), "over_long": sum(e - s >= 16 for s, e in over), "over_median_s": round(float(np.median([e - s for s, e in over])) / FR, 3) if over else 0.0, "over_near_edge": sum(close),
            "sum_ref_s": round(float(a.sum()) / FR, 1), "sum_est_s": round(float(b.sum()) / FR, 1), "truth": len(refs), "est": len(est), "over2s": sum(v > 2 * FR for v in voiced), "over5": sum(v > 0.05 * max(voiced, default=0) for v in voiced),
            "most_ref": most(a), "most_est": most(b), "frame_ok": int((a == b)[on].sum()), "frame_n": int(on.sum()), "frame_over": int((b > a)[on].sum()), "frame_under": int((b < a)[on].sum()), "voices": rows,
            "info": {k: v for k, v in (r.meta or {}).items() if isinstance(v, (int, float))}}


def run(i: int, cache: str) -> dict:
    import torch

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS") or 1))
    t0 = time.perf_counter()
    c, ev = JC.make("final", i), JC.events("final", i)
    y = np.ascontiguousarray(c.y)
    s, _j, _r = JE.separate(CX.Cache(Path(cache)), y, SR, None)
    on = [x["slot"] for x in s.slots if x["sounding"]]
    got = {"A": X.analyze("harmonic_v2", y, SR, c.max_voices), "A지정": X.analyze("harmonic_v2", y, SR, c.max_voices, len(c.stems)), "A상한없음": uncapped(y, SR, c.max_voices),
           "B": X.analyze("m0tet", y, SR, c.max_voices), "C": s.result,
           "D0": EV.revoice(s.waves[on], SR, [f"slot{q + 1}" for q in on], len(y) / SR), "E": EV.analyze("stem_revoice", y, SR, c.stems, c.max_voices)}
    out = {"song": i + 1, "events": ev, "truth": len(c.stems), "paths": {k: look(r, c, ev) | {"notes": EV.notes_of(r, c)} for k, r in got.items()}}
    # 곡을 30초씩 잘라 따로 분석하면 (평가 구간의 길이 영향)
    out["windows"] = []
    for n in (6, 12, 30, 60):
        for k in range(min(3, int(95 // n))):
            a, z = int(k * 30 * SR), int((k * 30 + n) * SR)
            r = X.analyze("harmonic_v2", y[a:z], SR, c.max_voices)
            w = [q[k * 30 * FR: (k * 30 + n) * FR] for q in c.refs]
            out["windows"].append({"len": n, "start": k * 30, "truth": sum(bool(np.isfinite(q).sum() > 10) for q in w), "est": len(r.voices)})
    out["seconds"] = round(time.perf_counter() - t0, 1)
    print("곡", i + 1, out["seconds"], "초", {k: v["est"] for k, v in out["paths"].items()}, flush=True)
    return out


def main() -> int:
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("run", "drops", "show"))
    p.add_argument("file", nargs="?")
    p.add_argument("--cache")
    p.add_argument("--song", type=int, action="append")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--out")
    ns = p.parse_args()
    if ns.what == "show":
        print(show(json.loads(Path(ns.file).read_text(encoding="utf-8"))))
        return 0
    if ns.what == "drops":  # run이 쓴 파일에 더한다
        doc = json.loads(Path(ns.file).read_text(encoding="utf-8"))
        with ProcessPoolExecutor(ns.jobs, mp_context=get_context("spawn")) as ex:
            doc["drops"] = list(ex.map(drops, JC.names("final")))
        Path(ns.file).write_text(json.dumps(doc, ensure_ascii=False, separators=(",", ":"), default=float), encoding="utf-8")
        print(show(doc))
        return 0
    with ProcessPoolExecutor(ns.jobs, mp_context=get_context("spawn")) as ex:
        rows = [f.result() for f in [ex.submit(run, i, ns.cache) for i in (ns.song or JC.names("final"))]]
    doc = {"cases": rows, "digest": JE.DIGEST["final"]}
    if ns.out:
        Path(ns.out).write_text(json.dumps(doc, ensure_ascii=False, separators=(",", ":"), default=float), encoding="utf-8")
    print(show(doc))
    return 0


def show(doc: dict) -> str:
    rows, ks = doc["cases"], list(PATHS)
    n = len(rows)
    P = lambda k: [r["paths"][k] for r in rows]
    F1 = [m for m in EV.METRICS if m[0] in ("피치 F1", "성부 배정", "음표 시작·끝 F1")]
    share = lambda q, a, b="frame_n": f"{sum(x[a] for x in q) / max(1, sum(x[b] for x in q)):.3f}"
    right = lambda q, a, b="truth": f"{sum(x[a] == x[b] for x in q)}/{n}"
    out = [f"자료 {doc['digest']} · {n}곡", "", "**경로별 성부 수**", "", "| | " + " | ".join(f"{k} {PATHS[k]}" for k in ks) + " |", "|" + "---|" * (len(ks) + 1)]
    line = lambda name, f: out.append(f"| {name} | " + " | ".join(f(P(k)) for k in ks) + " |")
    line("원래 지표: 추정 성부 수 = 정답 수", lambda q: right(q, "est"))
    line("많이 셈 / 적게 셈 (곡)", lambda q: f"{sum(x['est'] > x['truth'] for x in q)} / {sum(x['est'] < x['truth'] for x in q)}")
    line("2초 넘게 부른 성부만", lambda q: right(q, "over2s"))
    line("가장 긴 성부의 5% 넘게 부른 것만", lambda q: right(q, "over5"))
    line("동시 최대 = 정답의 동시 최대", lambda q: right(q, "most_est", "most_ref"))
    line("프레임마다 동시 발성 수가 맞은 비율", lambda q: share(q, "frame_ok"))
    line("프레임: 많이 셈", lambda q: share(q, "frame_over"))
    line("프레임: 적게 셈", lambda q: share(q, "frame_under"))
    line("성부별 발성 시간의 합 (정답의 배수)", lambda q: f"{sum(x['sum_est_s'] for x in q) / sum(x['sum_ref_s'] for x in q):.2f}")
    for name, f, d in F1:
        out.append(f"| {name} | " + " | ".join(EV.cell(f(EV.total([x["notes"] for x in P(k)])), d) for k in ks) + " |")
    out += ["", "**곡별 (추정 / 정답 성부 수)**", "", "| 곡 | 정답 | 정답의 동시 최대 | " + " | ".join(ks) + " |", "|" + "---|" * (len(ks) + 3)]
    for r in rows:
        out.append(f"| {r['song']} | {r['truth']} | {r['paths']['A']['most_ref']} | " + " | ".join(f"{r['paths'][k]['est']} ({r['paths'][k]['est'] - r['truth']:+d})" for k in ks) + " |")
    out += ["", "**A의 곡별 내역**", "", "| 곡 | 정답 | 추정 | 성부별 발성 초 (짝 없는 것은 굵게) | 짝 없는 성부가 같은 시각의 정답 음과 같은 비율 | 처음 나온 자리 | 동시 최대 추정/정답 | 프레임 정확도 | 많이 센 구간 (0.16초 넘는 것) | 그 길이 중앙 | 음표 경계 0.2초 안 |", "|" + "---|" * 11]
    for r in rows:
        q = r["paths"]["A"]
        left = [v for v in q["voices"] if v["pair"] is None]
        out.append(f"| {r['song']} | {r['truth']} | {q['est']} | " + ", ".join(f"{v['voiced_s']:.0f}" if v["pair"] is not None else f"**{v['voiced_s']:.0f}**" for v in q["voices"]) + " | " + ", ".join(f"{v['near']['유니즌'] * 100:.0f}%" for v in left)
                   + " | " + ", ".join(f"{v['first']:.1f}초" for v in left) + f" | {q['most_est']}/{q['most_ref']} | {q['frame_ok'] / q['frame_n']:.3f} | {q['over_runs']} ({q['over_long']}) | {q['over_median_s']:.2f}초 | {q['over_near_edge'] / max(1, q['over_runs']) * 100:.0f}% |")
    out += ["", "**구간 길이에 따른 A의 성부 수**", "", "| 길이 | 구간 | 맞음 | 많이 셈 | 적게 셈 |", "|---|---|---|---|---|"]
    for L in (6, 12, 30, 60):
        w = [x for r in rows for x in r["windows"] if x["len"] == L]
        out.append(f"| {L}초 | {len(w)} | {sum(x['est'] == x['truth'] for x in w)} | {sum(x['est'] > x['truth'] for x in w)} | {sum(x['est'] < x['truth'] for x in w)} |")
    q = P("A")
    out.append(f"| 95초 전체 | {n} | {sum(x['est'] == x['truth'] for x in q)} | {sum(x['est'] > x['truth'] for x in q)} | {sum(x['est'] < x['truth'] for x in q)} |")
    if doc.get("drops"):
        out += ["", "**성부 수를 정답으로 지정했을 때 버린 줄기**", "", "| 곡 | 지정한 수 | 줄기 | 버린 줄기 | 줄기 길이의 합 | 버린 길이 | 버린 줄기 하나 (중앙) | 그 안에서 지정한 수를 넘은 시간 (중앙) | 비율 |", "|" + "---|" * 9]
        for d in doc["drops"]:
            out.append(f"| {d['song']} | {d['V']} | {d['stems']} | {d['dropped']} | {d['all_s']:.0f}초 | {d['dropped_s']:.0f}초 | {d['dropped_median_s']:.2f}초 | {d['excess_median_s']:.2f}초 | {d['excess_share'] * 100:.0f}% |")
        q = doc["drops"]
        out.append(f"| 합 | | {sum(d['stems'] for d in q)} | {sum(d['dropped'] for d in q)} | {sum(d['all_s'] for d in q):.0f}초 | {sum(d['dropped_s'] for d in q):.0f}초 | | | |")
    return "\n".join(out)


if __name__ == "__main__":
    raise SystemExit(main())
