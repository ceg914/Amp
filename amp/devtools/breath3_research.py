"""호흡 검출 v3 연구: 여러 소스를 함께 쓰면 분리에서 줄어든 숨을 더 찾는가 (v0.7.4.2). 앱은 이 파일을 쓰지 않는다.

    python -m amp.devtools.breath3_research separate <작업 폴더> dev|final [반주 크기 dB]
    python -m amp.devtools.breath3_research score <작업 폴더> dev|final

- 자료: 합성 노래 8곡 × 20초에 합성 반주를 섞어 htdemucs(이미 받아 둔 것)로 실제로 분리한다. 규칙은 dev로만 정하고 final은 정한 뒤에 잰다
- 소스: 원본(mix) · 보컬(htdemucs) · 반주를 이루는 드럼·베이스·나머지(htdemucs)
- 노래가 나는 자리는 언제나 분리한 보컬의 음높이로 정한다. 숨의 근거만 다른 소스에서 더 찾는다
- Mel-Band RoFormer는 가중치를 쓰지 않아 재지 않았다. Hybrid는 두 분리 결과를 구간마다 골라 붙인 것이라 새 근거를 더하지 않는다
- 합성 자료이며 실제 노래의 성능이 아니다"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from amp.devtools import acoustic_cases as C
from amp.devtools import acoustic_eval as E
from amp.devtools.separated_breath_eval import KINDS

SEEDS = {"dev": 752100, "final": 864200}  # v0.7.2 자료(5100·640700·642560)와 겹치지 않는다
SONGS, DUR = 8, 20.0
LEVELS = (0.0, -10.0, -20.0)  # 반주 크기 (노래 기준 dB). 같은 노래를 세 조건으로 잰 것
STEMS = ("vocals", "drums", "bass", "other")
METHODS = ("v2 보컬", "v2 드럼·베이스 뺀 원본", "합침", "합침+드럼 확인")


def cases(which: str) -> list[C.Case]:
    levels = (-22.0, -27.0, -32.0, -38.0) if which == "dev" else (-20.0, -25.0, -30.0, -36.0)
    specs = [{"residual": "none", "level": None, "breath_db": levels[i % 4], "reverb": i % 3 == 1, "vary": False, "no_breath": False} for i in range(SONGS)]
    return list(C.breath_cases("dev" if which == "dev" else "final", specs=specs, base_seed=SEEDS[which]))


def separate(work: Path, which: str, level: float) -> None:
    import soundfile as sf

    from amp.engine.worker_client import run_worker

    out = work / f"{which}{level:g}"
    if (out / "done").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    cs = cases(which)
    n = len(cs[0].y)
    y = np.concatenate([c.y for c in cs]).astype(np.float64)
    mix = y.copy()
    for i, c in enumerate(cs):
        r = np.zeros(n)
        for j, k in enumerate(KINDS[i % 4]):
            x = C.residual(k, DUR, SEEDS[which] + 5000 + i * 7 + j, 92 + 7 * i)
            r += x / C.rms(x)
        voice = C.rms(np.concatenate([c.y[int(a * C.SR):int(b * C.SR)] for a, b in c.truth["phrases"]]))
        mix[i * n:(i + 1) * n] += r / C.rms(r) * voice * C.db(level)
    mix *= 0.9 / np.abs(mix).max()
    sf.write(out / "mix.wav", np.stack([mix, mix], 1), C.SR, subtype="PCM_24")
    run_worker("separate", {"input": str(out / "mix.wav"), "out_dir": str(out), "model": "htdemucs", "device": "cpu", "extras": list(STEMS[1:])})
    (out / "done").write_text("ok")


def _pick(events, vocal_kinds=("breath_candidate",)):
    return [e for e in events if e.kind in vocal_kinds]


def drum_hit(drums: np.ndarray, sr: int, a: float, b: float) -> bool:
    """그 자리에서 드럼 소리가 갑자기 커지는가 (하이햇·스네어가 숨처럼 보이는 것을 거른다)."""
    from amp.engine.acoustics.breath2 import CORE, FRAME_RATE, band_levels

    lv, _ = band_levels(drums, sr, int(len(drums) / sr * FRAME_RATE))
    s = 10 * np.log10(np.sum(10 ** (lv[CORE] / 10), 0) + 1e-12)
    i, j = int(a * FRAME_RATE), int(b * FRAME_RATE)
    pre = np.percentile(s[max(0, i - 30):max(1, i)], 30) if i > 3 else s[0]
    return bool(np.max(s[i:j]) - pre > 9.0 and np.max(np.diff(s[max(0, i - 2):j + 1], prepend=s[max(0, i - 2)])) > 5.0)


def detect(stems: dict[str, np.ndarray], sr: int) -> dict[str, list[tuple[float, float]]]:
    """방법마다 찾은 숨."""
    from amp.engine.acoustics import breath2 as B2
    from amp.engine.dsp.pitch import track_pitch

    f0 = track_pitch(stems["vocals"], sr).f0_hz
    v = _pick(B2.detect(stems["vocals"], sr, f0).breaths)
    rest = np.ascontiguousarray(stems["mix"] - stems["drums"] - stems["bass"], dtype=np.float32)
    o = _pick(B2.detect(rest, sr, f0).breaths)
    add = [e for e in o if not any(min(e.end, x.end) > max(e.start, x.start) for x in v)]
    checked = [e for e in add if not drum_hit(stems["drums"], sr, e.start, e.end)]
    span = lambda es: sorted((e.start, e.end) for e in es)  # noqa: E731
    return dict(zip(METHODS, (span(v), span(o), span(v + add), span(v + checked)), strict=True))


def _score(job) -> list[tuple[str, dict]]:
    folder, i, which = job
    import soundfile as sf

    c = cases(which)[i]
    n = len(c.y)
    stems = {}
    for k in ("mix", *STEMS):
        y = sf.read(folder / f"{k}.wav", start=i * n, frames=n, always_2d=True, dtype="float32")[0].mean(1)
        stems[k] = np.ascontiguousarray(np.pad(y, (0, n - len(y))), dtype=np.float32)
    return [(m, E.score_breath(c, s)) for m, s in detect(stems, C.SR).items()]


def score(work: Path, which: str) -> dict:
    out = {}
    with ProcessPoolExecutor(4) as ex:
        for lv in LEVELS:
            folder = work / f"{which}{lv:g}"
            if not (folder / "done").exists():
                continue
            rows = [r for got in ex.map(_score, [(folder, i, which) for i in range(SONGS)]) for r in got]
            out[f"{lv:g}dB"] = {m: E.summarize_breath([r for k, r in rows if k == m])["all"] for m in METHODS}
    return out


def main(argv: list[str]) -> int:
    cmd, work, which = argv[0], Path(argv[1]), argv[2]
    if cmd == "separate":
        for lv in [float(x) for x in argv[3:]] or LEVELS:
            separate(work, which, lv)
            print(which, lv, "분리함", flush=True)
        return 0
    got = score(work, which)
    (work / f"{which}.json").write_text(json.dumps(got, ensure_ascii=False, indent=1), encoding="utf-8")
    for lv, by in got.items():
        print(f"[{which}] 반주 {lv}, 숨 {next(iter(by.values()))['true']}개")
        for m, a in by.items():
            print(f"  {m:16} R {a['recall']:.3f} P {a['precision']:.3f} F1 {a['f1']:.3f} 분당 오검출 {a['fp_per_min']:.2f} {a['fp_kinds']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
