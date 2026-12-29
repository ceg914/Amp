"""대화 기록의 usage 칸에서 토큰 수를 시간 구간마다 더한다. 단계가 겹쳐 진행되므로 단계별로 나누지 않고 겹치지 않는 구간으로만 센다.

    python -I docs/eval_v085/usage.py <대화 기록.jsonl> 시각1 시각2 [시각3 …]

같은 응답이 여러 줄에 나뉘어 적히므로 응답 번호마다 마지막 값 하나만 센다. 내용은 읽지도 적지도 않는다. 비용은 기록에 없어 셈하지 않는다."""

from __future__ import annotations

import json
import sys
from collections import Counter

KEYS = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")


def main() -> int:
    path, *cuts = sys.argv[1:]
    seen: dict[str, tuple[str, dict]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            m = d.get("message")
            if isinstance(m, dict) and isinstance(m.get("usage"), dict) and d.get("timestamp"):
                key = m.get("id") or d.get("uuid")
                seen[key] = (seen[key][0] if key in seen else d["timestamp"], m["usage"])
    for a, b in zip(cuts, cuts[1:]):
        c: Counter = Counter()
        for t, u in seen.values():
            if a <= t < b:
                c["responses"] += 1
                for k in KEYS:
                    c[k] += u.get(k) or 0
        print(json.dumps({"from": a, "to": b, **c}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
