"""채점 결과를 모아 SONATLAS_V0_8_0_METRICS.json을 만든다. 모델을 부르지 않는다. 재지 않은 값은 null이고 까닭을 not_run에 적는다.

    python docs/eval_v080/metrics.py docs/eval_v080/results --extra docs/eval_v080/results/extra.json --out SONATLAS_V0_8_0_METRICS.json

results에서 읽는 것: s_*.json(score8.py), notes_*.json, ends_*.json, relisten_*.json, leak_*.json(leaks.py facts), phon_*.json, time_*.json(timing.py), borders.json, cond_*.json, inputs.json.
extra.json에는 다른 데서 오는 값(시험 수, 내보내기 비교, 코드의 커밋, 모델 파일의 해시, 돌리지 않은 까닭)을 사람이 적는다."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE), str(HERE.parent / "eval_v076")]

DATA = {"s_dev": "새 합성 개발 8장면", "s_final": "새 합성 최종 15장면", "s_vdev": "실가창 개발 30조각 (GTSinger, 혼자 부름)", "s_vfinal": "실가창 최종 51조각 (GTSinger, 혼자 부름)", "s_mdev": "실가창 두 조각을 더해 분리, 개발", "s_mfinal": "실가창 두 조각을 더해 분리, 최종",
        "s_rfinal": "회귀 11장면 (v0.7.6 최종 자료, 이미 공개됨)", "s_rfinal_076": "회귀 11장면, v0.7.6의 보관된 결과"}


def moved(rows: list) -> dict:
    """다시 듣기의 앞뒤. 값은 (시작 오차, 끝 오차) 초. 시각을 놓지 못한 음절(None)은 분모에 넣고 틀린 것으로 센다."""
    out = {}
    for name, c in (("start", 0), ("end", 1)):
        e = {w: np.abs([r[w][c] if r[w] else 1e9 for r in rows]) for w in ("before", "after")}
        out[name] = {w: {"n": len(rows), "unaligned": sum(not r[w] for r in rows), "within100": int((x <= 0.1).sum()), "over250": int((x > 0.25).sum()), "over1000": int((x > 1.0).sum())} for w, x in e.items()}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path)
    ap.add_argument("--extra", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import leaks
    import score8

    load = lambda f: json.loads(f.read_text(encoding="utf-8"))  # noqa: E731
    extra = load(a.extra)
    out: dict = {"schema": 1, "version": extra["version"], "code": extra["code"], "environment": extra["environment"], "models": extra["models"], "definitions": {
        "ways": "C 분리한 성부, T 섞기 전 합성 원음, V 혼자 부른 실가창, X 누설을 일부러 넣은 장면. B(따로 녹음한 성부)는 자료가 없다", "main_metric": score8.MAIN,
        "right_line": "정답 줄과의 글자 오류율이 30% 이하인 초안 줄", "whole_scene_warning": "경고가 가사 시간의 60%를 넘은 성부. 탐지로 세지 않는다", "null": "재지 않았다. 까닭은 not_run"}, "lyrics": {}, "links": {}, "bounds": {}, "relisten": {}, "leaks": {}, "phonemes": {}, "time": {}}
    for f in sorted(a.results.glob("s_*.json")):
        o = load(f)
        s = score8.summary(o)
        name = f.stem
        qwen = name.endswith("_qwen")
        voices = [{**{k: r[k] for k in ("way", "scene", "voice", "lang")}, "sub_del_ins_total": r["all"], "default_sub_del_ins_total": r["default"]} for r in o.get("voices", ())]
        secs = {w: {"voices": len(x), "audio_s": round(sum(r[3] for r in x), 1), "recognize_s": round(sum(r[1] for r in x), 1), "note": "두 작업을 함께 돌린 값이거나 보관본에서 읽은 값이다. 속도는 time을 본다"} for w in {r[0] for r in o["secs"]} if (x := [r for r in o["secs"] if r[0] == w])}
        out["lyrics"][name] = {"data": DATA.get(name.removesuffix("_qwen"), name), "model": "qwen3-asr-0.6b" if qwen else "whisper-turbo", "aligner": "MMS_FA", "device": "cpu", **s, "per_voice": voices, "seconds": secs, "left_out": o.get("uncertain")}
    for f in sorted(a.results.glob("notes_*.json")):
        out["links"][f.stem[6:]] = load(f)
    for f in sorted(a.results.glob("ends_*.json")):
        out["bounds"][f.stem[5:]] = load(f)
    for f in sorted(a.results.glob("relisten_*.json")):
        rows = load(f)
        out["relisten"][f.stem[9:]] = {w: moved([r for r in rows if r["way"] == w]) for w in sorted({r["way"] for r in rows})}
    for f in sorted(a.results.glob("leak_*.json")):
        out["leaks"][f.stem[5:]] = leaks.score(load(f))
    for f in sorted(a.results.glob("phon_*.json")):
        out["phonemes"][f.stem[5:]] = load(f)
    for f in sorted(a.results.glob("time_*.json")):
        o = load(f)
        keep = ("input", "wall_s", "audio_s", "rtf", "load_s", "transcribe_s", "first_pass_s", "again_s", "decode_calls", "retries", "peak_rss_mb", "cancel_returns_s", "worker_gone_s", "workers_left", "error")
        out["time"][f.stem[5:]] = {**{k: v for k, v in o.items() if k != "rows"}, "rows": [{**{k: r.get(k) for k in keep if k in r}, "peak_rss_mb": r.get("peak_rss_mb") or (r.get("stats") or {}).get("peak_rss_mb"), **({"unfinished": b.get("unfinished"), "skips": b.get("skips"), "stopped": b.get("stopped"), "limits_s": [b.get("window_limit_s"), b.get("total_limit_s")]} if (b := (r.get("budget") or (r.get("stats") or {}).get("budget"))) else {})} for r in o["rows"]]}
    out["device"] = extra["device"]
    for name in ("borders", "conditions", "limit_short"):
        out[name] = load(a.results / f"{name}.json") if (a.results / f"{name}.json").exists() else None
    if (a.results / "inputs.json").exists():
        i = load(a.results / "inputs.json")
        out["inputs"] = {k: {x: v[x] for x in ("scenes", "voices", "seconds")} for k, v in i["splits"].items()} | {"shared": {k: i.get(k) for k in ("shared_singers", "shared_songs")}, "shared_waves": sum(i["shared_waves"].values())}
    out["regression"], out["not_run"], out["unmeasured"] = extra["regression"], extra["not_run"], {k: None for k in extra["not_run"]}
    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)) + "\n", encoding="utf-8")
    print({k: list(v) if isinstance(v, dict) else v for k, v in out.items() if k in ("lyrics", "links", "bounds", "leaks", "phonemes", "time")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
