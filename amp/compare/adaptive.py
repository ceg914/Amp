"""구간별 피치 모델 추천과 합성 곡선 (v0.7.2 Feature E, 실험). Qt 비의존.

추천은 다수결이 아니다. 후보 곡선마다 원본 파형에서 근거를 잰다.
- 옥타브: 홀수 배음이 비어 있으면(짝수 배음보다 18dB 넘게 작음) 한 옥타브 낮게 잡은 것, 배음 사이 가운데(1.5, 2.5배…)에
  배음만큼 센 성분이 있으면 한 옥타브 높게 잡은 것으로 본다
- 음높이: 파형에서 다시 잰 값(refine)과의 거리(센트 중앙값)
- 유성 판정: 유성이라고 한 프레임을 파형에서 배음으로 잴 수 있는 비율
근거가 갈리지 않거나, 둘레 노래보다 18dB 넘게 작은 구간(반주 잔여일 수 있음)이면 추천하지 않는다. 추천은 자동으로 쓰지 않고, 사용자가 채택한 구간만 pitch_policy의 regions에 남는다.
합성 곡선은 pYIN 위에 채택한 구간만 바꿔 끼운 새 결과로 저장한다 (원래 결과는 그대로, 이음매를 섞거나 보간하지 않음).
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

from amp.core import result_meta as RM
from amp.engine import pitch_policy as PP
from amp.engine import pitch_runs as PR

EXPERIMENTAL = True
ODD_EMPTY_DB = -18.0
HALF_FULL_DB = -8.0
MIN_GAIN_CENTS = 5.0
VOICED_OK, VOICED_BAD = 0.7, 0.35
QUIET_DB = 18.0


def octave_evidence(y16: np.ndarray, f0: np.ndarray, frames: np.ndarray) -> tuple[float, float]:
    """(홀수 배음 − 짝수 배음 dB, 배음 가운데 − 배음 dB) 중앙값. 프레임마다 64ms Hann 창."""
    n = 1024
    w = np.hanning(n)
    t = (np.arange(n) - n / 2) / 16000.0
    odd, half = [], []
    for i in frames:
        f = float(f0[i])
        if not np.isfinite(f) or f <= 0:
            continue
        c = int(i) * 160
        x = np.zeros(n)
        a, b = max(0, c - n // 2), min(len(y16), c + n // 2)
        if b - a < n // 2:
            continue
        x[a - (c - n // 2):b - (c - n // 2)] = y16[a:b]
        x = x * w
        amp = lambda h: abs(np.dot(x, np.exp(-2j * np.pi * f * h * t))) ** 2  # noqa: E731
        hs = [h for h in range(1, 9) if f * h < 7000]
        if len(hs) < 2:
            continue
        P = {h: amp(h) for h in hs}
        e = np.mean([P[h] for h in hs if h % 2 == 0])
        o = np.mean([P[h] for h in hs if h % 2 == 1])
        m = np.mean([amp(h - 0.5) for h in hs if h > 1])
        al = np.mean(list(P.values()))
        odd.append(10 * np.log10((o + 1e-15) / (e + 1e-15)))
        half.append(10 * np.log10((m + 1e-15) / (al + 1e-15)))
    if not odd:
        return float("nan"), float("nan")
    return float(np.median(odd)), float(np.median(half))


def evidence(y16: np.ndarray, curves: np.ndarray, regions: list[tuple[float, float]]) -> list[list[dict]]:
    """구간마다 모델마다 근거. curves: (모델, 프레임) Hz, 무성 NaN, 100fps 곡 처음부터."""
    from amp.engine.acoustics import refine as RF

    out = [[] for _ in regions]
    n = curves.shape[1]
    lev = np.array([10 * np.log10(np.mean(np.square(y16[max(0, i * 160 - 400):i * 160 + 400], dtype=np.float64)) + 1e-12)
                    if i * 160 - 400 < len(y16) else -120.0 for i in range(0, n, 2)])
    voiced = np.isfinite(curves).any(0)[::2][: len(lev)]
    for m in range(curves.shape[0]):
        f = np.asarray(curves[m], dtype=np.float64)
        ref = RF.refine(y16, f, iterations=2, spans=[(a - 0.05, b + 0.05) for a, b in regions])
        for k, (a, b) in enumerate(regions):
            j0, j1 = int(a * 50), max(int(a * 50) + 1, int(np.ceil(b * 50)))
            w0, w1 = max(0, j0 - 250), min(len(lev), j1 + 250)  # 앞뒤 5초
            near = lev[w0:w1][voiced[w0:w1]]
            below = float(np.percentile(near, 90) - np.median(lev[j0:j1])) if len(near) and len(lev[j0:j1]) else 0.0
            i0, i1 = max(0, int(a * 100)), min(len(f), int(np.ceil(b * 100)))
            idx = np.arange(i0, i1)
            v = np.isfinite(f[idx])
            got = v & np.isfinite(ref.f0_hz[idx])
            d = np.abs(1200 * np.log2(ref.f0_hz[idx][got] / f[idx][got])) if got.any() else np.array([])
            pick = idx[v][:: max(1, int(v.sum() // 24))]
            odd, half = octave_evidence(y16, f, pick)
            clean = lambda x: None if not np.isfinite(x) else round(float(x), 1)  # noqa: E731
            out[k].append({"voiced": round(float(v.mean()) if len(v) else 0.0, 3),
                           "measurable": round(float(got.sum() / v.sum()), 3) if v.any() else 0.0,
                           "distance_cents": round(float(np.median(d)), 1) if len(d) else None, "odd_db": clean(odd), "half_db": clean(half),
                           "below_vocal_db": round(below, 1)})
    return out


def recommend(ev: list[dict], run_ids, model_ids, labels, kinds) -> dict | None:
    """근거로 고른 추천 {"run_id", "model_id", "label", "reasons", "rejected"} 또는 None(근거가 갈리지 않음)."""
    M = len(ev)
    base = next((i for i, m in enumerate(model_ids) if m == "pyin"), 0)
    rejected, reasons = {}, []
    if ev and ev[0].get("below_vocal_db", 0.0) > QUIET_DB:
        return None
    if "octave" in kinds:
        for i, e in enumerate(ev):
            if e["voiced"] < 0.3 or e["odd_db"] is None:
                continue
            if e["odd_db"] < ODD_EMPTY_DB:
                rejected[i] = f"{labels[i]}: 홀수 배음이 짝수보다 {-e['odd_db']:.0f}dB 작음 → 한 옥타브 낮게 잡은 모양"
            elif e["half_db"] > HALF_FULL_DB:
                rejected[i] = f"{labels[i]}: 배음 사이 가운데에 {e['half_db']:+.0f}dB 성분 → 한 옥타브 높게 잡은 모양"
        if len(rejected) in (0, M):
            return None
    voicing = {"only_one", "voicing"} & set(kinds) and not {"octave", "pitch"} & set(kinds)
    if voicing:
        yes = [i for i in range(M) if ev[i]["voiced"] >= 0.5]
        no = [i for i in range(M) if ev[i]["voiced"] < 0.5]
        if not yes or not no:
            return None
        q = max(ev[i]["measurable"] for i in yes)
        if q >= VOICED_OK:
            pick = min(yes, key=lambda i: (ev[i]["distance_cents"] is None, ev[i]["distance_cents"] or 0.0))
            reasons.append(f"유성이라고 한 프레임의 {100 * q:.0f}%를 파형에서 배음으로 잴 수 있음 → 소리가 있음")
        elif q <= VOICED_BAD:
            pick = base if base in no else no[0]
            reasons.append(f"유성이라고 한 프레임의 {100 * q:.0f}%만 배음으로 잴 수 있음 → 음정이 있는 소리로 보기 어려움")
        else:
            return None
    else:
        ok = [i for i in range(M) if i not in rejected and ev[i]["voiced"] >= 0.5 and ev[i]["distance_cents"] is not None]
        if not ok:
            return None
        pick = min(ok, key=lambda i: ev[i]["distance_cents"])
        if base in ok and ev[base]["distance_cents"] - ev[pick]["distance_cents"] < MIN_GAIN_CENTS:
            pick = base
        if not rejected:
            other = max(ev[i]["distance_cents"] for i in ok)
            if len(ok) < 2 or other - ev[pick]["distance_cents"] < MIN_GAIN_CENTS:
                return None
        reasons.append(f"파형에서 다시 잰 값과 {ev[pick]['distance_cents']:.0f}센트 차이"
                       + "".join(f", {labels[i]} {ev[i]['distance_cents']:.0f}" for i in ok if i != pick))
    reasons += list(rejected.values())
    return {"run_id": run_ids[pick], "model_id": model_ids[pick], "label": labels[pick], "reasons": reasons,
            "rejected": [run_ids[i] for i in rejected], "experimental": True}


def no_recommendation_reason(ev: list[dict]) -> str:
    if ev and ev[0].get("below_vocal_db", 0.0) > QUIET_DB:
        return f"둘레 노래보다 {ev[0]['below_vocal_db']:.0f}dB 작아 반주 잔여일 수 있습니다. 추천하지 않습니다."
    return "파형 근거가 어느 한쪽으로 기울지 않아 추천하지 않습니다. 들어 보고 고르세요."


def composite_run(store: PR.PitchRunStore, inp, policy: PP.PitchPolicy, base_f0: np.ndarray) -> PR.PitchRun | None:
    """pYIN 위에 채택한 구간을 끼운 결과. 같은 조합이 있으면 그것을 쓴다. 쓸 수 있는 구간이 없으면 None."""
    base = np.asarray(base_f0, dtype=np.float32)
    n = len(base)
    used, missing = [], []
    f0, conf = base.copy(), np.zeros(n, dtype=np.float32)
    for r in policy.regions:
        run = store.load(r.run_id)
        if r.model_id != "pyin" and (run is None or run.meta.status == RM.STALE or run.meta.input_hash != inp.input_hash):
            missing.append(r.to_dict())
            continue
        a, b = max(0, round(r.start * 100)), min(n, round(r.end * 100))
        if b <= a:
            continue
        if run is not None and r.model_id != "pyin":
            f, v, c = run.window(a, b)
            f0[a:b] = np.where(v, f, np.nan)
            conf[a:b] = c
        used.append(r.to_dict())
    if not used:
        return None
    ident = {"input": inp.input_hash, "source": inp.source_sha256, "base": "pyin",
             "regions": [[u["start"], u["end"], u["model_id"], u["run_id"]] for u in used]}
    rid = "composite-" + hashlib.sha1(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:10]
    old = store.load(rid)
    if old is not None and old.meta.status != RM.STALE:
        return old
    meta = RM.make_meta(PR.SCHEMA, PR.SCHEMA_VERSION, inp.source_sha256, input_kind=inp.kind, input_id=inp.input_id,
                        input_hash=inp.input_hash, model_id=PP.COMPOSITE, analysis_version="1", analysis_settings=ident,
                        dependencies={"base": "pyin", "runs": sorted({u["run_id"] for u in used if u["run_id"]})})
    run = PR.PitchRun(rid, meta, 0, f0, conf, np.isfinite(f0),
                      {"model_name": "합성 곡선", "confidence_kind": "mixed", "regions": used, "missing_regions": missing,
                       "experimental": True, "input_label": inp.label, "device": "", "warnings": []})
    store.save(run)
    return run
