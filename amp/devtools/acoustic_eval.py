"""v0.7.2 비브라토·호흡 채점 (합성 정답). 앱 실행에는 쓰지 않는다. 자료는 acoustic_cases.

    python -m amp.devtools.acoustic_eval vibrato dev --models pyin fcpe
    python -m amp.devtools.acoustic_eval breath dev
    python -m amp.devtools.acoustic_eval vibrato final      # 규칙을 굳힌 뒤 한 번만

비브라토: 오차를 두 단계로 나눈다. '정답 곡선'에 분석기를 적용한 오차 = 분석기 오차, 모델 곡선으로 잰 오차 = 추출까지 합친 오차.
호흡: 사건 단위. 검출과 정답이 정답 길이의 절반 이상 겹치고 서로의 IoU가 0.2 이상이면 맞은 것으로 센다(한 정답에 하나).
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

MIN_TRUE_EXTENT = 10.0  # 센트. 참 진폭이 이보다 커진 곳부터 비브라토 시작으로 본다


# --- 비브라토 -----------------------------------------------------------------------------------------


def score_vibrato(case, segments) -> dict:
    """segments: start·end·rate_hz·extent_cents·status를 가진 것. '완료'만 센다."""
    tr = case.truth
    done = [s for s in segments if s.status == "completed"]
    t = np.arange(len(tr["f0"])) / 100.0
    row = {"name": case.name, "kind": case.group, **case.tags, "found": len(done)}
    if not tr["is_vibrato"]:
        row["false"] = len(done)
        return row
    on = np.isfinite(tr["f0"]) & (tr["ext"] >= MIN_TRUE_EXTENT)
    t0, t1 = t[on][0], t[on][-1]
    hit = [s for s in done if min(s.end, t1) - max(s.start, t0) > 0.3 * min(s.end - s.start, t1 - t0)]
    row["false"] = len(done) - len(hit)
    cover = sum(max(0.0, min(s.end, t1) - max(s.start, t0)) for s in hit) / (t1 - t0)
    row["detected"] = bool(hit) and cover >= 0.4
    row["cover"] = round(cover, 3)
    if hit:
        d = np.array([s.end - s.start for s in hit])
        rt, et = [], []
        for s in hit:
            m = on & (t >= s.start) & (t <= s.end)
            rt.append(float(np.mean(tr["rate"][m])) if m.any() else np.nan)
            et.append(float(np.mean(tr["ext"][m])) if m.any() else np.nan)
        w = d / d.sum()
        row["rate_err"] = round(float(np.nansum(w * np.abs([s.rate_hz - x for s, x in zip(hit, rt)]))), 3)
        row["ext_err"] = round(float(np.nansum(w * np.abs([s.extent_cents - x for s, x in zip(hit, et)]))), 2)
        row["ext_bias"] = round(float(np.nansum(w * [s.extent_cents - x for s, x in zip(hit, et)])), 2)
        row["ext_ratio"] = round(float(np.nansum(w * [s.extent_cents / x for s, x in zip(hit, et)])), 3)
        row["start_err"] = round(abs(min(s.start for s in hit) - t0), 3)
        row["end_err"] = round(abs(max(s.end for s in hit) - t1), 3)
    return row


def summarize_vibrato(rows: list[dict]) -> dict:
    pos = [r for r in rows if "detected" in r]
    neg = [r for r in rows if "detected" not in r]
    tp = sum(r["detected"] for r in pos)
    fp = sum(r["false"] for r in rows)
    out = {"positives": len(pos), "detected": tp, "false": fp, "false_trill": sum(r["false"] for r in neg if r["kind"] == "trill"),
           "false_portamento": sum(r["false"] for r in neg if r["kind"] == "portamento"), "false_flat": sum(r["false"] for r in neg if r["kind"] == "flat"),
           "recall": round(tp / max(1, len(pos)), 3), "precision": round(tp / max(1, tp + fp), 3)}
    out["f1"] = round(2 * out["recall"] * out["precision"] / max(1e-9, out["recall"] + out["precision"]), 3)

    def err(rs, tag):
        rs = [r for r in rs if r.get("detected") and "ext_err" in r]
        if not rs:
            return
        e, v = np.array([r["ext_err"] for r in rs]), np.array([r["rate_err"] for r in rs])
        out[tag] = {"n": len(rs), "ext_median": round(float(np.median(e)), 1), "ext_max": round(float(e.max()), 1), "ext_bias": round(float(np.mean([r["ext_bias"] for r in rs])), 1),
                    "ext_within10": int((e <= 10).sum()), "rate_median": round(float(np.median(v)), 3), "rate_max": round(float(v.max()), 3), "rate_within0.3": int((v <= 0.3).sum()),
                    "start_median": round(float(np.median([r["start_err"] for r in rs])), 3), "end_median": round(float(np.median([r["end_err"] for r in rs])), 3)}

    err(pos, "all")
    err([r for r in pos if r["quality_ok"]], "quality_ok")
    for c in sorted({r["cond"] for r in pos}):
        err([r for r in pos if r["cond"] == c], f"cond:{c}")
    q = [r for r in pos if r["quality_ok"]]
    out["quality_ok_total"] = len(q)  # 놓친 것까지 분모에 넣어 본 달성률
    out["quality_ok_within10_of_total"] = round(sum(1 for r in q if r.get("detected") and r["ext_err"] <= 10) / max(1, len(q)), 3)
    return out


def curve_error(case, f0) -> dict:
    """모델 곡선 자체의 오차: 센트 RMS, 유성 누락률."""
    ref = case.truth["f0"]
    n = min(len(ref), len(f0))
    r, f = ref[:n], np.asarray(f0, dtype=float)[:n]
    v = np.isfinite(r)
    v[1:] &= np.isfinite(r[:-1])
    v[:-1] &= np.isfinite(r[1:])
    ok = v & np.isfinite(f)
    c = 1200 * np.log2(f[ok] / r[ok]) if ok.any() else np.array([np.nan])
    return {"rms_cents": round(float(np.sqrt(np.mean(np.clip(c, -1300, 1300) ** 2))), 1), "median_abs_cents": round(float(np.median(np.abs(c))), 1),
            "missing": round(float(np.mean(~np.isfinite(f[v]))), 3)}


# --- 호흡 --------------------------------------------------------------------------------------------


def match_events(truth, found, min_cover: float = 0.5, min_iou: float = 0.2) -> tuple[list, list, list]:
    """(짝 [(정답 i, 검출 j, iou)], 놓친 정답, 남은 검출)."""
    cand = []
    for i, (a, b) in enumerate(truth):
        for j, (s, e) in enumerate(found):
            inter = min(b, e) - max(a, s)
            if inter <= 0:
                continue
            iou = inter / (max(b, e) - min(a, s))
            if inter >= min_cover * (b - a) and iou >= min_iou:
                cand.append((iou, i, j))
    cand.sort(reverse=True)
    ti, fj, pairs = set(), set(), []
    for iou, i, j in cand:
        if i not in ti and j not in fj:
            ti.add(i)
            fj.add(j)
            pairs.append((i, j, iou))
    return pairs, [i for i in range(len(truth)) if i not in ti], [j for j in range(len(found)) if j not in fj]


def score_breath(case, found: list[tuple[float, float]]) -> dict:
    tr = case.truth["breaths"]
    pairs, miss, extra = match_events(tr, found)
    first = case.truth["phrases"][0][0] if case.truth["phrases"] else case.truth["duration"]
    kinds = {"consonant": 0, "backing_only": 0, "rest": 0, "voice": 0}
    for j in extra:
        a, b = found[j]
        if any(min(b, e) - max(a, s) > 0.4 * min(b - a, e - s) for s, e, _k in case.truth["consonants"]):
            kinds["consonant"] += 1
        elif b <= first + 0.05:
            kinds["backing_only"] += 1
        elif any(min(b, e) - max(a, s) > 0.5 * (b - a) for s, e in case.truth["phrases"]):
            kinds["voice"] += 1
        else:
            kinds["rest"] += 1
    return {"name": case.name, "residual": case.group, **case.tags, "true": len(tr), "found": len(found), "tp": len(pairs), "fp": len(extra), "fp_kinds": kinds,
            "iou": [round(p[2], 3) for p in pairs], "start_err": [round(found[j][0] - tr[i][0], 3) for i, j, _ in pairs],
            "end_err": [round(found[j][1] - tr[i][1], 3) for i, j, _ in pairs], "minutes": case.truth["duration"] / 60}


def summarize_breath(rows: list[dict]) -> dict:
    def agg(rs):
        t, tp, fp = sum(r["true"] for r in rs), sum(r["tp"] for r in rs), sum(r["fp"] for r in rs)
        rec, pre = tp / max(1, t), tp / max(1, tp + fp)
        iou = [x for r in rs for x in r["iou"]]
        k = {}
        for r in rs:
            for a, b in r["fp_kinds"].items():
                k[a] = k.get(a, 0) + b
        return {"songs": len(rs), "true": t, "tp": tp, "fp": fp, "recall": round(rec, 3), "precision": round(pre, 3), "f1": round(2 * rec * pre / max(1e-9, rec + pre), 3),
                "iou_mean": round(float(np.mean(iou)), 3) if iou else None,
                "start_abs_median": round(float(np.median(np.abs([x for r in rs for x in r["start_err"]]))), 3) if iou else None,
                "end_abs_median": round(float(np.median(np.abs([x for r in rs for x in r["end_err"]]))), 3) if iou else None,
                "fp_per_min": round(fp / max(1e-9, sum(r["minutes"] for r in rs)), 2), "fp_kinds": {a: b for a, b in k.items() if b}}

    out = {"all": agg(rows)}
    for lv in (None, -40, -30, -20):
        rs = [r for r in rows if r["level"] == lv]
        if rs:
            out["clean" if lv is None else f"{lv}dB"] = agg(rs)
    for k in sorted({r["residual"] for r in rows}):
        out[f"잡음:{k}"] = agg([r for r in rows if r["residual"] == k])
    for b in sorted({r["breath_db"] for r in rows}):
        out[f"숨 크기:{b:.0f}"] = agg([r for r in rows if r["breath_db"] == b])
    return out


# --- 실행 --------------------------------------------------------------------------------------------


def model_curve(model: str, y, sr: int):
    from amp.engine.dsp.pitch import to_pitch_sr, track_pitch

    if model == "pyin":
        return np.asarray(track_pitch(y, sr).f0_hz, dtype=float)
    from amp.engine.dsp import pitch_models as PM

    r = PM.run(model, to_pitch_sr(y, sr), "auto", 55.0, 1400.0, None, lambda *a: None)
    return np.where(r["voiced"], r["f0_hz"], np.nan).astype(float)


def run_vibrato(which: str, models=("pyin",)) -> dict:
    from amp.devtools import acoustic_cases as C
    from amp.engine.acoustics import vibrato as VB
    from amp.engine.dsp.pitch import to_pitch_sr

    rows: dict[str, list] = {}
    secs: dict[str, float] = {}
    for c in C.vibrato_cases(which):
        y16 = to_pitch_sr(c.y, C.SR)
        rows.setdefault("정답 곡선", []).append(score_vibrato(c, VB.analyze_curve(c.truth["f0"], 100.0)))
        for m in models:
            t = time.perf_counter()
            f = model_curve(m, c.y, C.SR)
            secs[m] = secs.get(m, 0.0) + time.perf_counter() - t
            rows.setdefault(m, []).append(score_vibrato(c, VB.analyze_curve(f, 100.0)))
            rows.setdefault(f"{m}+파형", []).append(score_vibrato(c, VB.analyze(f, y16)))
    return {"set": which, "seconds": {k: round(v, 1) for k, v in secs.items()}, "summary": {k: summarize_vibrato(v) for k, v in rows.items()}, "rows": rows}


def run_breath(which: str) -> dict:
    from amp.devtools import acoustic_cases as C
    from amp.engine.acoustics import breath as B
    from amp.engine.acoustics import breath2 as B2
    from amp.engine.acoustics.features import frame_features
    from amp.engine.dsp.pitch import to_pitch_sr, track_pitch

    rows = {"v1": [], "v2": []}
    for c in C.breath_cases(which):
        f0 = track_pitch(c.y, C.SR).f0_hz
        _cls, br = B.classify(frame_features(to_pitch_sr(c.y, C.SR), f0), np.isfinite(f0))
        rows["v1"].append(score_breath(c, [(b.start, b.end) for b in br]))
        res = B2.detect(c.y, C.SR, f0)
        rows["v2"].append(score_breath(c, [(b.start, b.end) for b in res.breaths]))
    return {"set": which, "summary": {k: summarize_breath(v) for k, v in rows.items()}, "rows": rows}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=("vibrato", "breath"))
    ap.add_argument("which", choices=("dev", "final"))
    ap.add_argument("--models", nargs="+", default=["pyin"])
    ap.add_argument("--rows", action="store_true", help="사례별 결과도 출력")
    a = ap.parse_args(argv)
    r = run_vibrato(a.which, a.models) if a.what == "vibrato" else run_breath(a.which)
    if not a.rows:
        r.pop("rows")
    print(json.dumps(r, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
