"""공식 VESPA 코드를 돌려 이식본과 견줄 출력을 만든다 (v0.7.5, T26). 앱은 이 파일을 쓰지 않는다. 가중치는 이미 받아 둔 폴더의 것만 읽는다.

앱과 분리된 환경(torch, torchaudio, safetensors, 앱의 numpy·scipy·soundfile·librosa)에서:
    python docs/eval_v075/official_run.py --code <vespa 소스> <m0tet 소스> --transcriber <PQ-STFT 폴더> --head <head 폴더> --out <결과 폴더>
그다음 앱의 환경에서:
    python -m amp.devtools.vespa_parity --transcriber <PQ-STFT 폴더> --head <head 폴더> --ref <결과 폴더>
공식 코드의 커밋은 models.md에 있다.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np


def official(args) -> int:
    sys.path[:0] = [*args.code, str(Path(__file__).resolve().parents[2])]
    import torch
    import torchaudio
    from vespa import VESPA

    from amp.devtools.vespa_parity import inputs

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    head = Path(args.head)
    m = VESPA.from_pretrained(str(head.parent if head.name == "head" else head), transcriber=args.transcriber, device="cpu")
    print(f"공식 코드, torch {torch.__version__}, torchaudio {torchaudio.__version__}")
    for i, (name, (y, sr)) in enumerate(inputs().items()):
        if args.only and args.only not in name:
            continue
        t = time.perf_counter()
        try:
            o = m.separate(y, sr)
            np.savez(out / f"{i}.npz", **o)
            state = "실행"
        except RuntimeError as e:
            (out / f"{i}.txt").write_text(str(e).splitlines()[0][:200], encoding="utf-8")
            state = "오류: " + str(e).splitlines()[0][:70]
        print(f"{name}: {state} ({time.perf_counter() - t:.1f}초)", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="공식 VESPA 코드 실행")
    ap.add_argument("--code", nargs="+", required=True, help="공식 소스 폴더 (vespa, m0tet)")
    ap.add_argument("--transcriber", required=True)
    ap.add_argument("--head", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="", help="이름에 이 말이 든 입력만")
    return official(ap.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
