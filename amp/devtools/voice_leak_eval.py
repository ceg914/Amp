"""독창에서 생기는 가짜 성부와 약한 화음의 유실을 짝지어 본다 (v0.7.5.1, 명세 5장). 앱은 이 파일을 쓰지 않는다.

    python -m amp.devtools.voice_leak_eval --jobs 3 --out 결과.json
    python -m amp.devtools.voice_leak_eval --show 결과.json

같은 선율 하나를 혼자 부른 것과, 거기에 3도 또는 옥타브의 약한 화음을 여러 크기로 더한 것을 분리한다. 앱의 의심 표시(suspects)를 지우는 규칙으로 썼다면
가짜가 몇 개 없어지고 진짜 약한 화음이 몇 개 없어졌을지 센다. 합성음이고, 규칙을 살펴보는 데 쓴 자료라 독립 검증이 아니다.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from amp.devtools import harmony_eval as H
from amp.devtools import harmony_track_eval as TE
from amp.devtools import voice_sep_eval as EV
from amp.devtools.synth import SR, VOWELS

SEED, SONGS, DUR = 752_100, 8, 8.0
LEVELS = (-6.0, -12.0, -18.0, -24.0)
SOLO, THIRD, OCTAVE = "독창", "3도", "옥타브"
FOUND = 0.5  # 정답 성부가 소리 내는 시간의 절반 넘게 같은 높이면 찾은 것으로 센다


def cases() -> list[tuple[int, str, float]]:
    return [(i, k, db) for i in range(SONGS) for k, db in [(SOLO, 0.0), *((k, db) for k in (THIRD, OCTAVE) for db in LEVELS)]]


def make(i: int, kind: str, level: float) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """(소리, 성부별 정답 F0, 성부별 파형). 같은 곡이면 큰 성부의 파형은 어느 조건에서나 같다."""
    rng = np.random.default_rng([SEED, i])
    root = int(rng.integers(50, 60))
    spans = H._rhythm(rng, 0.3, DUR - 0.3, 0.3, 0.85)
    top = TE._walk(rng, len(spans), 7, 11)
    vow = [int(x) for x in rng.integers(0, len(VOWELS), len(spans))]
    seeds = rng.integers(0, 2**31, 2)

    def sing(down: int, seed: int, tract: float, db: float):
        r = np.random.default_rng(int(seed))
        x, f, _n = TE._sing([(*s, H._deg(root, t - down)) for s, t in zip(spans, top)], DUR, r, tract, vow, db, float(r.uniform(8, 40)), float(r.uniform(4.6, 6.6)), float(r.uniform(0.04, 0.12)), 0.0)
        x = x[: int(DUR * SR)]
        return (H._reverb(x, r, 1.2, -9.0) if i % 2 else x), f

    got = [sing(0, seeds[0], 1.0, 0.0)]
    if kind != SOLO:
        got.append(sing(2 if kind == THIRD else 7, seeds[1], 0.92, level))
    s = np.array([x for x, _f in got])
    g = 0.5 / (np.abs(s.sum(0)).max() + 1e-12)
    return (g * s.sum(0)).astype(np.float32), [f for _x, f in got], [(g * x).astype(np.float32) for x in s]


def run(x: tuple[int, str, float]) -> dict:
    import torch

    from amp.engine.harmony import suspects as SU
    from amp.engine.harmony.match import agreement

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS") or 1))
    y, refs, _stems = make(*x)
    s = EV.separate(y, SR)
    of = {q["voice_id"]: q["slot"] for q in s.result.meta["slots"] if q["voice_id"]}
    flagged = SU.find(s.slots, s.result, DUR)
    n = min([s.result.frames, *(len(f) for f in refs)])
    F, R = np.array([v.f0_hz[:n] for v in s.result.voices]).reshape(-1, n), np.array([np.where(np.asarray(f[:n]) > 0, f[:n], np.nan) for f in refs], float)
    used: dict[int, int] = {}
    if len(F):
        share = agreement(R, F) / np.maximum(np.isfinite(R).sum(1), 1)[:, None]
        for r, v in sorted(np.ndindex(*share.shape), key=lambda k: -share[k]):
            slot = of[s.result.voices[v].voice_id]
            if share[r, v] >= FOUND and r not in used and slot not in used.values():
                used[r] = slot
    on = [q["slot"] for q in s.slots if q["sounding"]]
    return {"song": x[0], "kind": x[1], "level": x[2], "sounding": on, "found": {str(k): v for k, v in used.items()}, "false": [k for k in on if k not in used.values()], "flagged": {str(k): v for k, v in flagged.items()}}


def report(rows: list[dict]) -> str:
    out = ["| 조건 | 곡 | 큰 성부를 찾음 | 약한 화음을 찾음 | 그 가운데 의심 표시 | 가짜 슬롯 | 그 가운데 의심 표시 |", "|" + "---|" * 7]
    total = {"true": 0, "true_flag": 0, "false": 0, "false_flag": 0}
    for kind, db in [(SOLO, 0.0), *((k, d) for k in (THIRD, OCTAVE) for d in LEVELS)]:
        q = [r for r in rows if r["kind"] == kind and r["level"] == db]
        weak = [str(r["found"]["1"]) in r["flagged"] for r in q if "1" in r["found"]]
        fake = [str(k) in r["flagged"] for r in q for k in r["false"]]
        lead = sum(str(r["found"]["0"]) in r["flagged"] for r in q if "0" in r["found"])
        total["true"] += len(weak) + sum("0" in r["found"] for r in q)
        total["true_flag"] += sum(weak) + lead
        total["false"] += len(fake)
        total["false_flag"] += sum(fake)
        out.append(f"| {kind}{'' if kind == SOLO else f' {db:.0f}dB'} | {len(q)} | {sum('0' in r['found'] for r in q)} | {'-' if kind == SOLO else len(weak)} | {'-' if kind == SOLO else sum(weak)} | {len(fake)} | {sum(fake)} |")
    return "\n".join([*out, "", f"의심 표시를 그대로 지우는 규칙으로 썼다면: 가짜 {total['false']}개 가운데 {total['false_flag']}개가 없어지고, 찾은 진짜 성부 {total['true']}개 가운데 {total['true_flag']}개도 함께 없어진다."])


def main(argv=None) -> int:
    import argparse
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    p = argparse.ArgumentParser(description="독창의 가짜 성부와 약한 화음의 유실을 짝지은 비교")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--out")
    p.add_argument("--show")
    ns = p.parse_args(argv)
    if ns.show:
        print(report(json.loads(Path(ns.show).read_text(encoding="utf-8"))))
        return 0
    if ns.jobs > 1:
        os.environ["OMP_NUM_THREADS"] = "1"
    with ProcessPoolExecutor(ns.jobs, mp_context=get_context("spawn")) as ex:
        rows = list(ex.map(run, cases()))
    if ns.out:
        Path(ns.out).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(report(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
