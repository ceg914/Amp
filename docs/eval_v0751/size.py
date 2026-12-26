"""분리 결과 보관본의 구성과 무손실 압축 실험 (v0.7.5.1, 명세 7장). 앱은 이 파일을 쓰지 않는다.

    SONATLAS_VESPA_TRANSCRIBER_DIR=... SONATLAS_VESPA_HEAD_DIR=... python docs/eval_v0751/size.py <빈 작업 폴더>

합성 노래 60초를 앱과 같은 길로 분리해 보관하고, 파일마다 크기를 잰다. 압축은 임시 폴더에서만 하고, 풀어서 원본과 비트까지 같은지 본다. 보관본은 바꾸지 않는다.
"""

import io
import json
import lzma
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def shuffled(y: np.ndarray) -> bytes:
    """float32의 바이트를 자리별로 모은다 (지수끼리, 가수끼리). 값은 바뀌지 않는다."""
    return np.asarray(y, "<f4").view(np.uint8).reshape(-1, 4).T.tobytes()


def back(b: bytes) -> np.ndarray:
    return np.frombuffer(b, np.uint8).reshape(4, -1).T.copy().view("<f4").ravel()


def main(work: str) -> int:
    from amp.devtools import voice_sep_cases as VC
    from amp.devtools.m0tet_check import _input
    from amp.engine.harmony import joins as J
    from amp.engine.harmony import separate as SP
    from amp.engine.worker_client import run_worker

    w = Path(work)
    c = VC.make("30초 경계", "final", 0)  # 회귀 자료
    wav = w / "in.wav"
    y = c.y[: 60 * VC.SR]
    sf.write(wav, np.stack([y, y], 1), VC.SR, subtype="FLOAT")
    for m in (J.OFFICIAL, J.OVERLAP):
        s = SP.run_separation(_input(wav, 60.0, "aa"), 0.0, 60.0, w / m, run_worker, os.environ["SONATLAS_VESPA_TRANSCRIBER_DIR"], os.environ["SONATLAS_VESPA_HEAD_DIR"], "cpu", method=m)
        files = {p.name: p.stat().st_size for p in sorted(s.folder.iterdir())}
        print(f"\n## {m}: {sum(files.values()) / 1e6:.2f}MB\n\n| 파일 | 크기(MB) | 비율 |\n|---|---|---|")
        for k, n in files.items():
            print(f"| {k} | {n / 1e6:.3f} | {n / sum(files.values()):.1%} |")
    x = {**{f"slot_{q['slot'] + 1}": s.read(q["slot"]) for q in s.slots}, "input": s.read_mix()}
    print("\n들리는 슬롯:", [q["slot"] + 1 for q in s.slots if q["sounding"]], "/ 정확히 0인 표본:", {k: f"{np.mean(v == 0):.1%}" for k, v in x.items()})
    raw = sum(v.nbytes for v in x.values())
    print("\n| 무손실 후보 | 크기(MB) | 원래의 | 압축(초) | 풀기(초) | 비트까지 같음 |\n|---|---|---|---|---|---|")
    for name, pack, unpack in (
            ("zlib 6", lambda v: zlib.compress(np.asarray(v, "<f4").tobytes(), 6), lambda b: np.frombuffer(zlib.decompress(b), "<f4")),
            ("바이트 자리 모으기 + zlib 6", lambda v: zlib.compress(shuffled(v), 6), lambda b: back(zlib.decompress(b))),
            ("바이트 자리 모으기 + lzma 1", lambda v: lzma.compress(shuffled(v), preset=1), lambda b: back(lzma.decompress(b)))):
        t = time.perf_counter()
        z = {k: pack(v) for k, v in x.items()}
        a = time.perf_counter()
        same = all(np.array_equal(unpack(z[k]).view(np.uint32), np.asarray(x[k], "<f4").view(np.uint32)) for k in x)
        b = time.perf_counter()
        n = sum(map(len, z.values()))
        print(f"| {name} | {n / 1e6:.2f} | {n / raw:.1%} | {a - t:.1f} | {b - a:.1f} | {'예' if same else '아니요'} |")
    f = io.BytesIO()
    sf.write(f, x["input"], s.sample_rate, format="FLAC", subtype="PCM_24")
    f.seek(0)
    print(f"\n24비트 FLAC(참고, 후보 아님): float32를 24비트로 바꾸므로 무손실이 아니다. 최대 차이 {float(np.abs(sf.read(f, dtype='float32')[0] - x['input']).max()):.1e}, 1을 넘는 표본은 잘린다")
    print(json.dumps({"frames": s.frames, "sr": s.sample_rate}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
