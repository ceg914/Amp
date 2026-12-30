"""results의 파일을 모아 SONATLAS_V1_0_CANDIDATE_METRICS.json을 만든다 (v0.9.9). 모델을 부르지 않고 아무것도 다시 재지 않는다.

    python docs/eval_v100/metrics.py            SONATLAS_V1_0_CANDIDATE_METRICS.json을 다시 쓴다

- 환경을 섞지 않는다. 값마다 어디서 쟀는지 적고, CUDA처럼 재지 못한 것은 null과 까닭을 적는다
- 분자와 분모가 있는 값은 [분자, 분모]다
- 사람이 적는 값(시험 수, 빌드, 커밋)은 results/final.json에만 있다"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
R, OUT = HERE / "results", HERE.parents[1] / "SONATLAS_V1_0_CANDIDATE_METRICS.json"


def load(name: str):
    p = R / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def tasks(name: str) -> list[dict]:
    keep = ("task", "ok", "clicks", "keys", "modals", "seconds", "lag_p95_ms", "lag_max_ms")
    return [{"version": r["version"], "screen": r["screen"], "scale": r["scale"], "models": r.get("models"), "tasks": [{k: t.get(k) for k in keep} for t in r["tasks"]]} for r in (load(name) or {"runs": []})["runs"]]


def fits(name: str) -> dict:
    rows = (load(name) or {"rows": []})["rows"]
    return {"fits": [sum(bool(r["fits"]) for r in rows), len(rows)], "not_fitting": [f"{r['screen']} {r['scale']}%" for r in rows if not r["fits"]]}


def windows(cuda: bool) -> dict | None:
    """실제 Windows의 결과를 CUDA로 돌린 것과 아닌 것으로 나눈다. CUDA로 돌린 묶음에도 GPU를 쓰지 않는 점검이 섞여 있다."""
    d = load("windows_real")
    runs = [r for r in (d or {}).get("runs", ()) if (r["system"]["device"] == "cuda") == cuda]
    return {k: v for k, v in d.items() if k != "runs"} | {"runs": runs} if runs else None


def main() -> int:
    final, long_run, stall, errors, align, pins, same, verdict, faults = (load(n) for n in (
        "final", "long_run", "stall_load", "ko_errors", "ko_align", "pins_ko_regression", "same_analysis", "verdict", "faults"))
    linux = "리눅스 CPU 4코어, 메모리 16GB, 가상 화면"
    out = {
        "schema": 3, "version": final["version"], "label": final["label"], "commit": final["commit"], "measured_at": final["measured_at"], "build": final["build"], "environments": final["environments"],
        "definitions": {"counts": "[분자, 분모]. 정렬하지 못한 음절은 분모에 남긴다", "null": "재지 않았다. 까닭은 not_run", "carried": "v0.8.5의 보고값이다. 관련 코드가 같음을 확인했고 다시 재지 않았다",
                        "regression": "이미 열어 본 자료의 회귀 비교다. 개선의 독립 근거가 아니다"},
        "tests": final["tests"],
        "output_regression": {"env": linux, "exports_same": final["exports_same"], "main_vocal_analysis_same": [same["compared"] - len(same["different"]), same["compared"]], "songs": same["songs"], "old_versions": final["old_versions"]},
        "alignment_ko_regression": {"env": linux, "kind": "regression", "errors_over_1s": errors, "candidates": align, "adopted": None},
        "user_anchors": {"env": linux, "kind": "모의 시작점. 사람이 찍은 것이 아니다", **pins},
        "ui": {"env": f"{linux}, 스크립트가 누름. 사람이 걸린 시간이 아니다", "tasks_before": tasks("ui_tasks_v085"), "tasks_after": tasks("ui_tasks_v090"), "screens_before": fits("fit_v085"), "screens_after": fits("fit_v090")},
        "stability": {"env": linux, "long_run": {k: v for k, v in long_run.items() if k != "series"} | {"series": "docs/eval_v100/results/long_run.json"} if long_run else None, "stall_test": stall, "faults": faults},
        "wine": final["wine"], "windows_cpu": windows(False), "windows_cuda": windows(True),
        "carried": final["carried"], "adoption": final["adoption"], "verdicts": {k: {"ok": v["ok"], "text": v["text"], "open": [c["condition"] for c in v["conditions"] if c["state"] != "충족"]} for k, v in verdict["verdicts"].items()},
        "not_run": final["not_run"], "unmeasured": dict.fromkeys(final["not_run"]),
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(OUT.name, OUT.stat().st_size, "없는 파일:", [k for k, v in {"long_run": long_run, "stall_load": stall, "ko_errors": errors, "ko_align": align, "pins": pins, "same": same, "faults": faults}.items() if v is None])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
