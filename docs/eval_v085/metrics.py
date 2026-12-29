"""결과를 모아 SONATLAS_V0_8_5_METRICS.json을 만든다. 모델을 부르지 않는다. 재지 않은 값은 null이고 까닭을 not_run에 적는다.

    python docs/eval_v085/metrics.py docs/eval_v085/results --extra docs/eval_v085/results/extra.json --out SONATLAS_V0_8_5_METRICS.json

results의 파일을 이름으로 묶는다. extra.json에는 다른 데서 오는 값(시험 수, 내보내기 비교, 커밋, 채택 판정, 돌리지 않은 까닭)을 사람이 적는다."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

GROUPS = {"seal_": "final_comparison", "public_": "public_regression", "warn_": "warnings", "false_": "false_words", "windows_": "repeats_and_windows", "leaks_": "leaks", "align_": "alignment", "pins_": "user_anchors",
          "phones_": "phonemes", "links_": "links", "free_ctc_": "recognizer_candidates", "time_": "time", "errors_": "large_error_causes"}
SKIP = {"sources", "setup", "inputs_dev", "extra"}


def slim(x):
    """행이 긴 목록은 METRICS에 옮기지 않는다. 원래 파일의 이름으로 찾아간다."""
    if isinstance(x, dict):
        return {k: slim(v) for k, v in x.items() if not (k in ("rows", "ranges", "facts") and isinstance(v, list) and len(v) > 40)}
    return x


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results", type=Path)
    p.add_argument("--extra", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    load = lambda f: json.loads(f.read_text(encoding="utf-8"))  # noqa: E731
    extra = load(a.extra)
    out: dict = {"schema": 2, "version": extra["version"], "code": extra["code"], "environment": extra["environment"], "models": extra["models"], "definitions": {
        "a": "v0.8.0", "b": "v0.8.5", "counts": "[분자, 분모]. 찾지 못한 음절과 실패는 분모에 남긴다", "units": "되뽑기의 단위인 곡 묶음의 수. 다섯보다 적으면 구간을 내지 않는다", "ci_pp": "비율 차이의 95% 구간 (%p, 곡 단위 짝지은 되뽑기 1만 번, 씨앗 850)",
        "public": "public_regression은 이미 본 자료다. 개선의 독립 근거가 아니다", "null": "재지 않았다. 까닭은 not_run"}, "adoption": extra["adoption"], "goals": extra["goals"]}
    files = {}
    for f in sorted(a.results.glob("*.json")):
        if f.stem in SKIP:
            continue
        head = next((g for g in GROUPS if f.stem.startswith(g)), None)
        x = load(f)
        out.setdefault(GROUPS[head] if head else "other", {})[f.stem.removeprefix(head) if head else f.stem] = slim(x) if isinstance(x, dict) else {"file": f"docs/eval_v085/results/{f.name}", "rows": len(x)} if len(x) > 80 else x
        files[f.name] = f.stat().st_size
    src = load(a.results / "sources.json")
    out["inputs"] = {k: src[k] for k in ("sets", "overlap") if k in src}
    out |= {k: extra[k] for k in ("device", "protection", "regression", "score_time", "not_run")}
    out["unmeasured"] = {k: None for k in extra["not_run"]}
    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print({k: list(v) if isinstance(v, dict) else v for k, v in out.items() if k in set(GROUPS.values()) | {"other"}}, a.out.stat().st_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
