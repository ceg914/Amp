"""VESPA 이식본과 공식 코드의 출력 비교 (v0.7.5, T26). 허용 오차는 docs/eval_v075/rules.md 1절에 먼저 적었다.

공식 코드는 앱과 분리된 환경에서 docs/eval_v075/official_run.py로 먼저 돌린다. 앱은 공식 패키지를 쓰지 않으므로 그 코드는 앱 패키지 밖에 둔다.
    python -m amp.devtools.vespa_parity --transcriber 폴더 --head 폴더 --ref 결과폴더
입력은 여기서 만드는 합성음이고, 가중치는 이미 받아 둔 폴더의 것만 읽는다.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

SPAN = 5168 * 256  # 30초 조각


def inputs() -> dict[str, tuple[np.ndarray, int]]:
    """이름 → (소리, 샘플레이트). 스테레오는 (샘플, 채널)."""
    import scipy.signal as sg

    from amp.devtools import voice_sep_cases as C

    a, b, u, r = (C.make(k, "dev", 0).y for k in ("세 성부", "30초 경계", "유니즌", "잔여 반주"))
    s48 = lambda y: sg.resample_poly(y, 160, 147).astype(np.float32)  # noqa: E731
    stereo = np.stack([a, 0.5 * r], 1)
    out = {"세 성부 8초": (a, 44100), "유니즌 8초": (u, 44100), "스테레오 8초": (stereo, 44100), "48kHz 스테레오 8초": (np.stack([s48(a), s48(0.5 * r)], 1), 48000),
           "무음 4초": (np.zeros(4 * 44100, np.float32), 44100), "29.9초": (b[: int(29.9 * 44100)], 44100), "한 조각": (b[:SPAN], 44100),
           "꼬리 8193": (b[: SPAN + 8193], 44100), "꼬리 8192": (b[: SPAN + 8192], 44100), "꼬리 1": (b[: SPAN + 1], 44100),
           "60초": (b[: 60 * 44100], 44100), "48kHz 40초": (s48(b)[: 40 * 48000], 48000)}
    # 조각마다 다른 노래라 음색으로 이을 때 슬롯 자리가 바뀐다. 세 조각이라 앞 조각들의 음색을 쌓아 견주는 계산도 거친다
    c, d = (C.make(k, "dev", v).y for k, v in (("두 성부", 0), ("교차", 1)))
    out["자리바꿈 68초"] = (np.concatenate([np.resize(c, SPAN), np.resize(d, SPAN), C.make("세 성부", "dev", 1).y]), 44100)
    return out


def judge(o: dict, r: dict, n: int) -> dict:
    """이식본 o와 공식 출력 r. n: 조각 수. 공식 출력에서 조각마다 하나 더 남은 프레임을 빼고 견준다."""
    keep = np.ones(r["f0"].shape[1], bool)
    keep[[(k + 1) * (SPAN // 256 + 1) - 1 for k in range(n - 1)]] = False
    f, g = o["f0"], r["f0"][:, keep]
    row = {"length": o["sources"].shape == r["sources"].shape, "frames": f.shape == g.shape, "active": bool((o["active"] == r["active"]).all())}
    if not (row["length"] and row["frames"]):
        return {**row, "ok": False}
    both = (f > 0) & (g > 0)
    row["voicing"] = float(((f > 0) != (g > 0)).mean())
    row["f0_bins"] = int((np.abs(1200 * np.log2(f[both] / g[both])) > 1).sum()) if both.any() else 0
    err = [10 * np.log10((np.square(a.astype(np.float64) - b).sum() + 1e-30) / (np.square(b.astype(np.float64)).sum() + 1e-30))
           for a, b, on in zip(o["sources"], r["sources"], r["active"]) if on]
    row["error_db"] = round(max(err), 1) if err else None
    row["ok"] = bool(row["active"] and row["voicing"] <= 1e-3 and row["f0_bins"] == 0 and (not err or max(err) <= -80))
    return row


def compare(args) -> int:
    import torch

    from amp.engine.harmony import vespa_model as VM

    net = VM.load(args.transcriber, args.head)
    ref, rows = Path(args.ref), []
    print(f"이식본, torch {torch.__version__}")
    for i, (name, (y, sr)) in enumerate(inputs().items()):
        if args.only and args.only not in name:
            continue
        mono = y if y.ndim == 1 else y.mean(1)
        t = time.perf_counter()
        o = VM.separate(net, mono, sr)
        dt = time.perf_counter() - t
        pieces = len(o["slot_perms"])
        if (ref / f"{i}.npz").is_file():
            with np.load(ref / f"{i}.npz") as z:
                row = judge(o, dict(z), pieces)
        else:
            row = {"official": (ref / f"{i}.txt").read_text(encoding="utf-8"), "length": o["sources"].shape[1] == len(mono), "finite": bool(np.isfinite(o["sources"]).all())}
        rows.append({"input": name, "pieces": pieces, "perms": o["slot_perms"].tolist(), "seconds": round(dt, 1), **row})
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps({"torch": torch.__version__, "rows": rows}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    bad = [r["input"] for r in rows if r.get("ok") is False]
    print("허용 오차를 벗어남: " + ", ".join(bad) if bad else "모두 허용 오차 안")
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="VESPA 이식본과 공식 코드 비교")
    ap.add_argument("--transcriber", required=True)
    ap.add_argument("--head", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out")
    ap.add_argument("--only", default="", help="이름에 이 말이 든 입력만")
    return compare(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
