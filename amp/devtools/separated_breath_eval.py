"""v0.7.2 호흡 검출을 실제 분리기(htdemucs)가 낸 보컬에서 재는 평가 (spec 6.6).

    python -m amp.devtools.separated_breath_eval <작업 폴더> [반주 크기 dB …]

- 합성 노래 8곡 × 20초(숨 32개)에 합성 반주를 섞고, 이미 받아 둔 htdemucs로 분리한 보컬에서 v1·v2를 견준다
- 반주 크기(0·−10·−20dB)마다 노래와 숨은 같은 것이다: 독립 자료 세 벌이 아니라 한 벌을 세 조건으로 잰 것
- 숨이 분리 과정에서 얼마나 남았는지도 잰다 (분리 결과에서 깨끗한 숨과 같은 성분의 크기, dB)
- htdemucs는 사람 목소리로 배운 모델이라 합성 목소리를 반주로 보내기도 한다. 실제 노래의 성능이 아니다
- 모델을 내려받지 않는다. 결과는 docs/eval_v072/breath_htdemucs.json
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from amp.devtools import acoustic_cases as C
from amp.devtools import acoustic_eval as E

SEED, SONGS, DUR = 642560, 8, 20.0
KINDS = (("guitar", "drums", "hats"), ("organ", "drums", "shaker"), ("backing", "hats"), ("guitar", "shaker"))
SOURCES = ("분리 전 원본", "htdemucs 보컬", "깨끗한 목소리")


def cases() -> list[C.Case]:
    specs = [{"residual": "none", "level": None, "breath_db": (-20.0, -25.0, -30.0, -36.0)[i % 4], "reverb": i % 3 == 1, "vary": False,
              "no_breath": False} for i in range(SONGS)]
    return list(C.breath_cases("final", specs=specs, base_seed=SEED))


def _parts(cs, spans: str):
    n = len(cs[0].y)
    return [(i, slice(i * n + int(a * C.SR), i * n + int(b * C.SR))) for i, c in enumerate(cs) for a, b in c.truth[spans]]


def _score(job):
    from amp.engine.acoustics import breath as B
    from amp.engine.acoustics import breath2 as B2
    from amp.engine.acoustics.features import frame_features
    from amp.engine.dsp.pitch import to_pitch_sr, track_pitch

    src, y, c = job
    y = np.ascontiguousarray(y, dtype=np.float32)
    f0 = track_pitch(y, C.SR).f0_hz
    _cls, v1 = B.classify(frame_features(to_pitch_sr(y, C.SR), f0), np.isfinite(f0))
    c.y = y
    return src, E.score_breath(c, [(b.start, b.end) for b in v1]), E.score_breath(c, [(b.start, b.end) for b in B2.detect(y, C.SR, f0).breaths])


def kept_db(voc: np.ndarray, clean: np.ndarray, cs) -> list[float]:
    """숨마다 분리 결과에 남은 크기 (0 = 그대로, −20 = 10분의 1)."""
    v, c = C._band(voc, 500, 9000, 2), C._band(clean, 500, 9000, 2)
    return [20 * np.log10(max(abs(float(np.dot(v[s], c[s]) / np.dot(c[s], c[s]))), 1e-4)) for _i, s in _parts(cs, "breaths")]


def run(work: Path, level: float) -> dict:
    import soundfile as sf

    from amp.engine.worker_client import run_worker

    cs = cases()
    n = len(cs[0].y)
    clean = np.concatenate([c.y for c in cs]).astype(np.float64)
    mix = clean.copy()
    phr = _parts(cs, "phrases")
    for i in range(SONGS):
        r = np.zeros(n)
        for j, k in enumerate(KINDS[i % 4]):
            x = C.residual(k, DUR, 990000 + i * 7 + j, 96 + 9 * i)
            r += x / C.rms(x)
        voice = C.rms(np.concatenate([clean[s] for q, s in phr if q == i]))
        mix[i * n:(i + 1) * n] += r / C.rms(r) * voice * C.db(level)
    g = 0.9 / np.abs(mix).max()
    mix, clean = mix * g, clean * g
    out = work / f"level{level:g}"
    out.mkdir(parents=True, exist_ok=True)
    sf.write(out / "mix.wav", np.stack([mix, mix], 1), C.SR)
    run_worker("separate", {"input": str(out / "mix.wav"), "out_dir": str(out), "model": "htdemucs", "device": "cpu", "extras": []})
    voc = sf.read(out / "vocals.wav", always_2d=True)[0].mean(1)
    voc = np.pad(voc, (0, max(0, len(clean) - len(voc))))[: len(clean)]
    kept = kept_db(voc, clean, cs)
    jobs = [(k, x[i * n:(i + 1) * n], c) for k, x in zip(SOURCES, (mix, voc, clean)) for i, c in enumerate(cs)]
    with ProcessPoolExecutor(3) as ex:
        rows = list(ex.map(_score, jobs))
    return {"반주 크기(dB, 노래 기준)": level, "숨": len(kept), "분리 뒤 남은 숨 중앙(dB)": round(float(np.median(kept)), 1),
            "10dB 넘게 줄어든 숨": int(sum(k < -10 for k in kept)),
            "프레이즈 보존율 중앙": round(float(np.median([np.dot(voc[s], clean[s]) / np.dot(clean[s], clean[s]) for _i, s in phr])), 2),
            "summary": {k: {v: E.summarize_breath([r[1 + j] for r in rows if r[0] == k])["all"] for j, v in enumerate(("v1", "v2"))} for k in SOURCES}}


def main(argv: list[str]) -> int:
    work, levels = Path(argv[0]), [float(x) for x in argv[1:]] or [0.0, -10.0, -20.0]
    for lv in levels:
        r = run(work, lv)
        (work / f"level{lv:g}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps({k: v for k, v in r.items() if k != "summary"}, ensure_ascii=False), flush=True)
        for s, x in r["summary"].items():
            for v, a in x.items():
                print(f"  {s} {v}: R {a['recall']} P {a['precision']} F1 {a['f1']} 분당 오검출 {a['fp_per_min']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
