"""정렬의 전후 표 (v0.8.3). score8.py --out의 결과 둘을 나란히 센다. 모델을 부르지 않는다.

    python docs/eval_v085/align_table.py <앞.json> <뒤.json> [--way V C T] [--out <파일.json>]

칸: ±50ms, ±100ms, 1초 초과, 찾지 못함은 개수다. 중앙값, P90, P95는 ms다. 찾지 못한 음절은 분모에 남긴다."""

import argparse
import json
from pathlib import Path

import numpy as np


def count(rows, side):
    e = np.array([np.inf if r[side] is None else abs(r[side]) for r in rows])
    q = lambda p: None if not np.isfinite(x := float(np.sort(e)[min(len(e) - 1, int(np.ceil(p * len(e))) - 1)])) else round(1000 * x)  # noqa: E731
    return {"n": len(e), "in50": int((e <= 0.05).sum()), "in100": int((e <= 0.1).sum()), "over1s": int((e > 1).sum()), "miss": int(np.isinf(e).sum()), "p50": q(0.5), "p90": q(0.9), "p95": q(0.95)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("files", type=Path, nargs=2)
    p.add_argument("--way", nargs="*", default=["V", "C", "T", "V주석확인"])
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    A, B = ([r for r in json.loads(f.read_text(encoding="utf-8"))["sounds"] if r["q"] is not None] for f in a.files)
    out = {}
    for w in a.way:
        for lang in ("ko", "ja", "en"):
            for side in ("start", "end"):
                x, y = ([r for r in R if r["way"] == w and r["lang"] == lang] for R in (A, B))
                if x and y:
                    out[f"{w} {lang} {side}"] = [count(x, side), count(y, side)]
    for k, (x, y) in out.items():
        print(f"| {k} | {x['n']} | {x['in50']} → {y['in50']} | {x['in100']} → {y['in100']} | {x['over1s']} → {y['over1s']} | {x['p50']} → {y['p50']} | {x['p90']} → {y['p90']} | {x['p95']} → {y['p95']} | {x['miss']} → {y['miss']} |")
    if a.out:
        a.out.write_text(json.dumps(out, ensure_ascii=False, indent=0) + "\n", encoding="utf-8")


main()
