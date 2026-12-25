"""화음 구간 분석의 처리 시간과 메모리 (v0.7.4.3). 앱과 같은 경로(워커 프로세스 → 캐시)로 돌린다.

    python -m amp.devtools.harmony_speed [--backends harmonic_v2 harmonic_v3 m0tet] [--seconds 10 30 60] [--repeat 3] [--json 파일]

- 최초: 빈 numba 캐시로 처음 돌린 한 번 (컴파일 포함). 재추론: 결과 캐시를 끄고(force) 반복한 중앙값과 범위. 캐시 적중: 저장된 결과를 읽는 시간
- 소리는 두 성부 합성음이다. 실제 노래의 속도나 정확도를 뜻하지 않는다. GPU는 쓰지 않는다 (내장 방식은 CPU 전용)
- M0TET은 환경 변수 SONATLAS_M0TET_DIR가 가리키는 폴더로 돌린다. 앱은 분석할 때마다 모델을 새로 불러오므로 재추론에도 불러오는 시간이 들어간다.
  모델을 메모리에 둔 채 다시 추론한 시간은 따로 잰다 (resident_s)"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from amp.devtools import m0tet_local as M0
from amp.devtools.synth import SR, sung
from amp.engine.harmony import run as HR
from amp.engine.harmony.analysis import HarmonySettings
from amp.engine.pitch_runs import PitchInput
from amp.engine.worker_client import run_worker

UP, LOW = (72, 74, 76, 74, 71), (64, 65, 60, 66, 55)


def material(seconds: int) -> np.ndarray:
    seg = [(k + 0.05, k + 0.95) for k in range(5)]
    y = sum(sung([(s, e, p[k]) for k, (s, e) in enumerate(seg)], 5.0, vibrato_cents=10) for p in (UP, LOW))
    return np.tile(y / np.abs(y).max() * 0.5, seconds // 5 + 1)[:seconds * SR].astype(np.float32)


def measure(backend: str, seconds: int, repeat: int, tmp: str) -> dict:
    wav = Path(tmp) / f"{seconds}.wav"
    if not wav.exists():
        y = material(seconds)
        sf.write(wav, np.stack([y, y], 1), SR)
    inp = PitchInput(str(wav), "original", "", f"{seconds:064d}", "", float(seconds))
    base = Path(tmp) / f"{backend}-{seconds}"
    extra = {"m0tet_dir": M0.folder(), "device": "cpu"} if backend == "m0tet" else {}

    def once(force: bool):
        t = time.perf_counter()
        r = HR.run_region(inp, 0.0, seconds, HarmonySettings(backend=backend), run_worker, base / "cache", numba_cache_dir=str(base / "numba"), force=force, **extra)
        return time.perf_counter() - t, r

    first, r = once(True)
    again = [once(True) for _ in range(repeat)]
    hits = [once(False) for _ in range(repeat)]
    assert all(x.meta["reused"] for _t, x in hits) and not any(x.meta["reused"] for _t, x in again)
    stat = lambda v: {"median": round(statistics.median(v), 3), "min": round(min(v), 3), "max": round(max(v), 3), "n": len(v)}  # noqa: E731
    more = {}
    if backend == "m0tet":
        y, times = material(seconds), []
        M0.network()
        for _ in range(repeat):
            t = time.perf_counter()
            M0.analyze_array(y, SR, HarmonySettings(backend=backend), 0.0, float(seconds))
            times.append(time.perf_counter() - t)
        runs = [x.meta["model_run"] for _t, x in again]
        more = {"load_s": stat([m["load_s"] for m in runs]), "infer_s": stat([m["infer_s"] for m in runs]), "resident_s": stat(times)}
    return {**more, "backend": backend, "seconds": seconds, "voices": len(r.voices), "first_s": round(first, 3), "again_s": stat([t for t, _r in again]),
            "analysis_only_s": stat([x.meta["elapsed_s"] for _t, x in again]), "cache_hit_s": stat([t for t, _r in hits]),
            "worker_peak_rss_mb": max(x.meta["resources"]["peak_rss_mb"] for _t, x in again), "device": r.meta["device"], "versions": r.meta["versions"]}


def main(argv=None) -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--backends", nargs="+", default=["harmonic_v2", "harmonic_v3"])
    a.add_argument("--seconds", nargs="+", type=int, default=[10, 30, 60])
    a.add_argument("--repeat", type=int, default=3)
    a.add_argument("--json")
    o = a.parse_args(argv)
    env = {"system": platform.system(), "machine": platform.machine(), "python": platform.python_version(), "cpus": os.cpu_count()}
    print("환경", env)
    print("방식 | 길이 | 최초 | 재추론 중앙값 (범위) | 분석만 | 캐시 적중 | 워커 최대 RAM")
    rows = []
    with tempfile.TemporaryDirectory(prefix="sonatlas-speed-") as tmp:
        for b in o.backends:
            for s in o.seconds:
                r = measure(b, s, o.repeat, tmp)
                rows.append(r)
                g, e, h = r["again_s"], r["analysis_only_s"], r["cache_hit_s"]
                print(f"{b} | {s}초 | {r['first_s']:.2f} | {g['median']:.2f} ({g['min']:.2f}~{g['max']:.2f}) | {e['median']:.2f} | "
                      f"{h['median']:.3f} | {r['worker_peak_rss_mb']:.0f}MB"
                      + (f" | 불러오기 {r['load_s']['median']:.2f}, 추론 {r['infer_s']['median']:.2f}, 메모리에 둔 재추론 {r['resident_s']['median']:.2f}"
                         f" ({r['resident_s']['min']:.2f}~{r['resident_s']['max']:.2f})" if "resident_s" in r else ""), flush=True)
    if rows:
        print("라이브러리", rows[0]["versions"])
    if o.json:
        Path(o.json).write_text(json.dumps({"env": env, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
