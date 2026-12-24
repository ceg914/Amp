"""호흡 검출 v3 연구: 여러 소스를 함께 쓰면 분리에서 줄어든 숨을 더 찾는가 (v0.7.4.2). 앱은 이 파일을 쓰지 않는다.

    python -m amp.devtools.breath3_research separate <작업 폴더> dev|final [반주 크기 dB]
    python -m amp.devtools.breath3_research detect <작업 폴더> dev|final      # 후보와 근거를 <이름>_events.json에
    python -m amp.devtools.breath3_research score <작업 폴더> dev|final       # 규칙마다 채점

- 자료: 합성 노래 8곡 × 20초에 합성 반주를 섞어 htdemucs(이미 받아 둔 것)로 실제로 분리한다. 규칙은 dev로만 정하고 final은 정한 뒤에 잰다
- 소스: 원본(mix) · 보컬(htdemucs) · 반주를 이루는 드럼·베이스·나머지(htdemucs)
- 노래가 나는 자리는 언제나 분리한 보컬의 음높이로 정한다. 숨의 근거만 다른 소스에서 더 찾는다
- Mel-Band RoFormer는 가중치를 쓰지 않아 재지 않았다. Hybrid는 두 분리 결과를 구간마다 골라 붙인 것이라 새 근거를 더하지 않는다
- 합성 자료이며 실제 노래의 성능이 아니다"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):  # 네 프로세스가 스레드를 다투지 않게
    os.environ.setdefault(_k, "1")

import numpy as np  # noqa: E402

from amp.devtools import acoustic_cases as C  # noqa: E402
from amp.devtools import acoustic_eval as E  # noqa: E402
from amp.devtools.separated_breath_eval import KINDS  # noqa: E402

SEEDS = {"dev": 752100, "final": 864200}  # v0.7.2 자료(5100·640700·642560)와 겹치지 않는다
SONGS, DUR = 8, 20.0
LEVELS = (0.0, -10.0, -20.0)  # 반주 크기 (노래 기준 dB). 같은 노래를 세 조건으로 잰 것
STEMS = ("vocals", "drums", "bass", "other")
DRUM_RISE_DB, DRUM_STEP_DB = 9.0, 5.0  # 이보다 크면 타악기로 본다. dev에서 맞는 후보까지 모두 걸러 내 쓰지 않기로 함 (분리한 드럼이 거의 무음이라 작은 누설도 크게 오른다)
ADD_SCORE = 0.6  # 다른 소스에서 더할 후보의 최소 점수 (dev에서 정함)
QUIET_DB = -9.0  # 반주가 보컬보다 이만큼 작으면 분리한 보컬 대신 드럼·베이스 뺀 원본을 쓴다 (dev에서 정함)
METHODS = ("v2 보컬", "v2 드럼·베이스 뺀 원본", "합침", "합침+드럼 확인", "합침+점수", "소스 고르기")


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


def drum_level(drums: np.ndarray, sr: int) -> np.ndarray:
    """드럼 stem의 1~6.8kHz 세기 (dB, 100프레임/초)."""
    from amp.engine.acoustics.breath2 import CORE, FRAME_RATE, band_levels

    lv, _ = band_levels(drums, sr, int(len(drums) / sr * FRAME_RATE))
    return 10 * np.log10(np.sum(10 ** (lv[CORE] / 10), 0) + 1e-12)


def drum_change(s: np.ndarray, a: float, b: float) -> tuple[float, float]:
    """(그 자리의 드럼이 앞 0.3초보다 커진 dB, 10ms 사이 가장 크게 오른 dB). 하이햇·스네어는 둘 다 크다."""
    i = min(len(s) - 2, int(a * 100))
    j = max(i + 1, min(len(s), int(b * 100)))
    pre = np.percentile(s[max(0, i - 30):max(1, i)], 30) if i > 3 else s[0]
    k = max(0, i - 2)
    return float(np.max(s[i:j]) - pre), float(np.max(np.diff(s[k:j + 1], prepend=s[k])))


def _find(job) -> dict:
    """한 곡에서 v2가 두 소스에서 찾은 숨 후보와 판단 근거. 규칙은 여기서 정하지 않는다."""
    import soundfile as sf

    from amp.engine.acoustics import breath2 as B2
    from amp.engine.dsp.pitch import track_pitch

    folder, i, which = job
    n = len(cases(which)[i].y)
    st = {}
    for k in ("mix", *STEMS):
        y = sf.read(folder / f"{k}.wav", start=i * n, frames=n, always_2d=True, dtype="float32")[0].mean(1)
        st[k] = np.ascontiguousarray(np.pad(y, (0, n - len(y))), dtype=np.float32)
    f0 = track_pitch(st["vocals"], C.SR).f0_hz  # 노래가 나는 자리는 언제나 분리한 보컬로
    drums = drum_level(st["drums"], C.SR)
    out = {"backing_db": round(20 * float(np.log10(C.rms(st["mix"] - st["vocals"]) / C.rms(st["vocals"]))), 1)}
    for name, y in (("vocal", st["vocals"]), ("rest", st["mix"] - st["drums"] - st["bass"])):
        ev = [e for e in B2.detect(np.ascontiguousarray(y, dtype=np.float32), C.SR, f0).breaths if e.kind == "breath_candidate"]
        out[name] = [{"start": e.start, "end": e.end, "score": e.score, "snr_db": e.snr_db, "peak_pos": e.peak_pos, "drum": drum_change(drums, e.start, e.end)} for e in ev]
    return out


def detect(work: Path, which: str) -> None:
    """찾은 후보를 <which>_events.json에 남긴다 (오래 걸리는 계산은 한 번만)."""
    todo = [(work / f"{which}{lv:g}", i, which) for lv in LEVELS if (work / f"{which}{lv:g}" / "done").exists() for i in range(SONGS)]
    with ProcessPoolExecutor(4) as ex:
        got = list(ex.map(_find, todo))
    (work / f"{which}_events.json").write_text(json.dumps([{"level": f"{f.name[len(which):]}dB", "song": i, **g} for (f, i, _w), g in zip(todo, got, strict=True)]), encoding="utf-8")


def rules(ev: dict) -> dict[str, list[tuple[float, float]]]:
    """방법마다 고른 숨."""
    v, o = ev["vocal"], ev["rest"]
    add = [e for e in o if not any(min(e["end"], x["end"]) > max(e["start"], x["start"]) for x in v)]
    checked = [e for e in add if not (e["drum"][0] > DRUM_RISE_DB and e["drum"][1] > DRUM_STEP_DB)]
    good = [e for e in add if e["score"] >= ADD_SCORE]
    span = lambda es: sorted((e["start"], e["end"]) for e in es)  # noqa: E731
    pick = o if ev["backing_db"] < QUIET_DB else v + good
    return dict(zip(METHODS, (span(v), span(o), span(v + add), span(v + checked), span(v + good), span(pick)), strict=True))


def score(work: Path, which: str) -> dict:
    cs, rows = cases(which), {}
    for ev in json.loads((work / f"{which}_events.json").read_text(encoding="utf-8")):
        for m, found in rules(ev).items():
            rows.setdefault(ev["level"], {}).setdefault(m, []).append(E.score_breath(cs[ev["song"]], found))
    return {lv: {m: E.summarize_breath(r)["all"] for m, r in by.items()} for lv, by in rows.items()}


def main(argv: list[str]) -> int:
    cmd, work, which = argv[0], Path(argv[1]), argv[2]
    if cmd == "separate":
        for lv in [float(x) for x in argv[3:]] or LEVELS:
            separate(work, which, lv)
            print(which, lv, "분리함", flush=True)
        return 0
    if cmd == "detect":
        detect(work, which)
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
