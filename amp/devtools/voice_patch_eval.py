"""30초 경계의 클릭을 좁게 고치는 방식의 비교 (v0.7.5.2, 명세 4장). 규칙은 docs/eval_v0752/rules.md에 적는다. 앱은 이 파일을 쓰지 않는다.

    python -m amp.devtools.voice_patch_eval dev   --jobs 3 --cache 폴더 --out 개발.json     방식과 설정을 고를 때 (분리 결과를 폴더에 두고 다시 쓴다)
    python -m amp.devtools.voice_patch_eval final --jobs 3 --out 최종.json                  코드·규칙을 커밋한 뒤 한 번
    python -m amp.devtools.voice_patch_eval show  결과.json

    S0 앱의 공식 출력 · S3 v0.7.5.1의 후보 · L1 경계 양쪽의 마스크를 늘려 잇기 · L2 보조 조각으로 바꾸기 · L3 L2에 좌우 대응 확인

- 클릭·상쇄 판정기는 v0.7.5.1의 것(voice_sep_score.click, voice_join_eval.holes)을 고치지 않고 부른다. 그 판정기가 보지 않는 자리(고친 구간의 모든 표본)는 따로 세고 채택에도 쓴다
- L1~L3는 S0의 같은 파형에서 출발한다. S0를 다시 분리하지 않는다. S3만 따로 분리한다
- 합성 자료다. 실제 노래의 음질이나 정확도로 쓰지 않는다
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from amp.devtools import voice_join_eval as JE
from amp.devtools import voice_patch_cases as PC
from amp.devtools import voice_sep_eval as EV
from amp.devtools import voice_sep_score as SC
from amp.engine.harmony import joins as J
from amp.engine.harmony import patches as P

SR, HOP, RATE = PC.SR, J.V.HOP, J.V.RATE
CONTEXTS = (1.0, 2.0, 4.0, 14.9)
NEAR_S = 1.0
CANDIDATES = {  # 맨 앞의 것만 최종 평가에 쓴다
    "L1": P.Setting(),
    "L2": P.Setting(method=P.AUX, context=4.0),
    "L3": P.Setting(method=P.AUX_CHECKED, context=14.9),
}
NOTES = {"A": "harmonic_v2", "B": "m0tet", "C": "vespa_f0", "D0": "vespa_revoice", "D1": "vespa_revoice", "E": "stem_revoice"}


@dataclass
class Base:
    """한 곡의 S0와 보조 조각. 여기까지가 추론이고 뒤는 모두 계산이다."""

    s: EV.Separated
    joins: list
    f0: np.ndarray
    times: np.ndarray
    aux: dict  # {문맥: {경계: Aux}}
    aux_seconds: dict  # {문맥: [초]}


def base_of(net, y: np.ndarray, sr: int, contexts) -> Base:
    import torch

    from amp.engine.harmony import m0tet as M
    from amp.engine.harmony import separate as SP
    from amp.engine.harmony import vespa_model as VM

    y = np.ascontiguousarray(np.asarray(y, np.float32))
    w = M.model_window(len(y), sr, 0.0, len(y) / sr, 0.0)
    t0 = time.perf_counter()
    out = VM.separate(net, y[w.read_start:w.read_end], sr)
    cut, r, rec = SP.build(out, w, y, sr)
    s = EV.Separated(cut, r, rec["slots"], [int(j["sample"]) for j in rec["joins"]], round(time.perf_counter() - t0, 3))
    x = VM.resample(torch.from_numpy(y), sr, RATE).numpy() if sr != RATE else y
    aux, took = {}, {}
    for c in contexts:
        reach, aux[c], took[c] = int(round(c * RATE / HOP)) * HOP, {}, []
        for at in s.joints:
            b = int(round(at * RATE / sr / HOP)) * HOP
            lo, hi = max(0, b - reach), min(len(x), b + reach)
            if hi - lo > J.SPAN:
                raise ValueError("보조 조각이 모델의 한 조각보다 깁니다.")
            t0 = time.perf_counter()
            with torch.inference_mode():
                q, f, _v, _z = net(torch.from_numpy(x[lo:hi].copy()))
            took[c].append(round(time.perf_counter() - t0, 3))
            q = q[:, : hi - lo]
            if sr != RATE:
                q = torch.stack([VM.resample(k, RATE, sr) for k in q])
            aux[c][at] = P.Aux(int(round(lo * sr / RATE)), q.numpy(), f.numpy(), (lo + np.arange(f.shape[1]) * HOP) / RATE)
    return Base(s, rec["joins"], out["f0"], out["times"], aux, took)


# --- 재기 ------------------------------------------------------------------------------------------


def near(swaps: list[dict], bounds: list[int], sr: int) -> dict:
    """뒤바뀜 초: 전체, 경계에 닿은 것, 경계 앞뒤 1초 안, 그 밖."""
    iv = [(s["start"], s["end"]) for s in swaps]
    inside = sum(max(0.0, min(b, c / sr + NEAR_S) - max(a, c / sr - NEAR_S)) for a, b in iv for c in bounds)
    total = sum(b - a for a, b in iv)
    return {"total": total, "touch": sum(b - a for a, b in iv if any(a <= c / sr <= b for c in bounds)), "near": inside, "rest": total - inside}


def patched(b: Base, y: np.ndarray, st: P.Setting, sr: int) -> tuple[np.ndarray, list[P.Patch], list[dict], float]:
    s0 = b.s.waves
    keep = s0.copy()
    keep.setflags(write=False)
    t0 = time.perf_counter()
    ps, log = P.repair(keep, y, b.s.joints, sr, st, (lambda at: b.aux[st.context][at]) if st.method in (P.AUX, P.AUX_CHECKED) else None, b.f0, b.times)
    return P.applied(keep, ps), ps, log, time.perf_counter() - t0


def frozen_holes(ps: list[P.Patch], est: np.ndarray, sr: int) -> list[dict]:
    """v0.7.5.1의 상쇄 판정기를 고친 자리마다 그대로 부른다."""
    out = []
    for p in ps:
        for a, b in p.mixes:
            raw = {k: est[:, p.start:p.end].astype(np.float64).copy() for k in ("before", "after")}
            raw["before"][p.slot], raw["after"][p.slot] = p.before, p.after
            out += JE.holes([{"from": a, "to": b, "overlap": [p.start, p.end]}], [raw], est, sr)
    return out


def inspect(b: Base, est: np.ndarray, ps: list[P.Patch], log: list[dict], stems, y: np.ndarray, sr: int) -> dict:
    """고친 자리의 모든 표본을 훑은 클릭, 상쇄, 고음, 밖의 표본, 정답과 견준 변화."""
    s0, m = b.s.waves, sr // 20
    outside = np.ones(est.shape, bool)
    left, burst, worse = [], [], []
    for p in ps:
        outside[p.slot, p.start:p.end] = False
        at, r = P.worst_click(est[p.slot], y, p.start - m, p.end + m, sr, 64)
        if r >= SC.CLICK_RATIO and (p.start <= at <= p.end or SC.click(s0[p.slot], at, sr) < SC.CLICK_RATIO):
            left.append({"at": at, "slot": p.slot, "ratio": round(r, 2)})
        burst.append(P.high(est[p.slot], p.start - 128, p.end + 128, sr) - max(P.high(s0[p.slot], p.start - m, p.at, sr), P.high(s0[p.slot], p.at, p.end + m, sr), P.CLICK_DB))
        q = slice(max(0, p.at - sr // 10), p.at + sr // 10)  # 경계 앞뒤 0.1초에서 정답 성부 가운데 가장 가까운 것까지의 SI-SDR
        a, z = (max(SC.si_sdr(w[p.slot][q], r[q]) for r in stems) for w in (s0, est))
        worse.append(round(z - a, 3))
    return {"changed_outside": int((est != s0)[outside].sum()), "scan_patch": left, "holes": frozen_holes(ps, est, sr), "holes_1ms": sum(len(P.holes(p, sr)) for p in ps), "burst_db": [round(x, 1) for x in burst],
            "near_sdr": worse, "log": [x for x in log if x["state"] != P.CLEAN], "patched": len(ps), "samples": sum(p.end - p.start for p in ps), "length": [est.shape[1], len(y)]}


def measure(b: Base, est: np.ndarray, stems, y: np.ndarray, what: list[str], sr: int = SR) -> dict:
    out = JE.measure(replace(b.s, waves=est), b.joins, [], stems, y, what, sr)
    out["where"] = near(out["sound"]["swaps"], b.s.joints, sr)
    return out


def base_from(split: str, i: int, net, y, contexts, cache: str | None) -> Base:
    f = Path(cache) / f"{split}_{i}.pkl" if cache else None
    if f is not None and f.is_file():
        return pickle.loads(f.read_bytes())  # 이 도구가 방금 만든 파일만 읽는다
    b = base_of(net(), y, SR, contexts)
    if f is not None:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(pickle.dumps(b))
    return b


def run_song(split: str, i: int, columns: tuple, cache: str | None, candidates: dict, with_s3: bool) -> dict:
    import torch

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS") or 1))
    c, what, kept = PC.make(split, i), PC.events(split, i), []

    def net():
        if not kept:
            kept.append(JE.Memo(EV.network()))
        return kept[0]
    y, stems = np.ascontiguousarray(c.y), c.stems
    b = base_from(split, i, net, y, sorted({st.context for st in candidates.values() if st.method in (P.AUX, P.AUX_CHECKED)}) if split == "final" else CONTEXTS, cache)
    out = {"name": c.name, "song": i, "voices": len(stems), "events": what, "dur": len(y) / SR, "methods": {"S0": measure(b, b.s.waves, stems, y, what)}, "notes": {}, "aux_seconds": b.aux_seconds}
    waves = {"S0": b.s.waves}
    if with_s3:
        s, joins, raw = JE.separate(net(), y, SR, JE.METHODS["S3"])
        out["methods"]["S3"] = JE.measure(s, joins, raw, stems, y, what)
        out["methods"]["S3"]["where"] = near(out["methods"]["S3"]["sound"]["swaps"], b.s.joints, SR)
        out["methods"]["S3"]["own"] = near(out["methods"]["S3"]["sound"]["swaps"], [int(j["sample"]) for j in joins], SR)
    for name, st in candidates.items():
        est, ps, log, took = patched(b, y, st, SR)
        waves[name] = est
        out["methods"][name] = {**measure(b, est, stems, y, what), **inspect(b, est, ps, log, stems, y, SR), "seconds": took}
        out["methods"][name]["again"] = bool(np.array_equal(est, patched(b, y, st, SR)[0]))
    for col in columns:
        k = NOTES[col]
        if k == "vespa_f0":
            r = b.s.result
        elif k == "vespa_revoice":
            on = [x["slot"] for x in b.s.slots if x["sounding"]]
            r = EV.revoice(waves["S0" if col == "D0" else next(iter(candidates))][on], SR, [f"slot{q + 1}" for q in on], len(y) / SR)
        else:
            r = EV.analyze(k, y, SR, stems, c.max_voices)
        out["notes"][col] = EV.notes_of(r, c)
    print(c.name, "끝", flush=True)
    return out


def prep(split: str, i: int, cache: str) -> str:
    """개발용: S0와 보조 조각만 만들어 폴더에 둔다."""
    import torch

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS") or 1))
    c = PC.make(split, i)
    base_from(split, i, EV.network, np.ascontiguousarray(c.y), CONTEXTS, cache)
    f = Path(cache) / f"{split}_{i}.case.pkl"
    f.write_bytes(pickle.dumps(c))
    return c.name


# --- 표와 판정 -------------------------------------------------------------------------------------

LIMIT = {"click_rate": 0.10, "si_sdr_drop": 0.2, "note_drop": 0.01, "voice_drop": 3.0}
DIGEST = {"dev": "bca9951358c922ec", "final": "111d68bf0379db98"}  # rules.md


def summary(rows: list[dict], m: str, events=None) -> dict:
    s = JE.summary(rows, m)
    q = [r["methods"][m] for r in rows]
    b = [x for r in q for x in r["bounds"] if events is None or x["event"] in events]
    s |= {"bounds": len(b), "hit": sum(bool(x["clicked"]) for x in b)}
    s |= {"rate": s["hit"] / max(1, len(b))} | {f"swap_{k}": sum(x["where"][k] for x in q) for k in ("total", "touch", "near", "rest")}
    if "changed_outside" in q[0]:
        s |= {"outside": sum(x["changed_outside"] for x in q), "new_clicks": sum(len(x["scan_patch"]) for x in q), "holes": sum(len(x["holes"]) for x in q), "holes_1ms": sum(x["holes_1ms"] for x in q),
              "burst": max((v for x in q for v in x["burst_db"]), default=0.0), "patched": sum(x["patched"] for x in q), "samples": sum(x["samples"] for x in q),
              "again": all(x["again"] for x in q), "near_sdr": float(np.median([v for x in q for v in x["near_sdr"]] or [0.0]))}
        for st in (P.APPLIED, P.HELD, P.FAILED):
            s[st] = sum(y["state"] == st for x in q for y in x["log"])
    return s


ROWS = (("시간 경계", "bounds", 0), ("클릭이 있는 경계", "hit", 0), ("경계당 비율", "rate", 3), ("분당 클릭 경계", "per_min", 2), ("슬롯까지 나눈 클릭", "clicks", 0), ("슬롯 × 경계", "slot_bounds", 0), ("파일 전체 클릭", "scan", 0),
        ("고친 자리의 새 클릭 (모든 표본)", "new_clicks", 0), ("새 무음·상쇄 (5ms, 고정한 판정기)", "holes", 0), ("새 무음·상쇄 (1ms씩 옮김)", "holes_1ms", 0), ("고친 자리의 고음 증가 최대 (dB)", "burst", 1),
        ("고친 슬롯", "applied", 0), ("보류", "held", 0), ("실패해 버림", "failed", 0), ("고친 표본", "samples", 0), ("고친 구간 밖에서 바뀐 표본", "outside", 0), ("시간축 어긋남 (표본)", "shift", 0),
        ("SI-SDR, 성부 평균 (누락 포함)", "si_sdr", 3), ("경계 ±0.1초의 SI-SDR 변화 (중앙, dB)", "near_sdr", 2), ("누락 성부", "missed", 0), ("초과 성부", "extra", 0), ("뒤바뀜 초, 전체", "swap_total", 2),
        ("뒤바뀜 초, 경계에 닿은 구간", "swap_touch", 2), ("뒤바뀜 초, S0 경계 ±1초", "swap_near", 2), ("뒤바뀜 초, 나머지", "swap_rest", 2), ("쉬는 동안 누설 (중앙, dB)", "leak", 1), ("발성 누락 비율", "drop", 4))


def method_table(rows: list[dict]) -> str:
    ms = list(rows[0]["methods"])
    s = {m: summary(rows, m) for m in ms}
    f = lambda v, d: "-" if v is None or np.isnan(v) else f"{v:.{d}f}"
    return "\n".join(["| | " + " | ".join(ms) + " |", "|" + "---|" * (len(ms) + 1), *(f"| {n} | " + " | ".join(f(s[m].get(k), d) for m in ms) + " |" for n, k, d in ROWS)])


def worst_voice(rows: list[dict], m: str) -> tuple[float, str]:
    """S0보다 가장 많이 나빠진 성부 하나 (dB, 어디)."""
    out = (0.0, "-")
    for r in rows:
        a, b = ({v["ref"]: SC.FLOOR_DB if v["si_sdr"] is None else v["si_sdr"] for v in r["methods"][k]["sound"]["voices"]} for k in ("S0", m))
        for k in a:
            d = b.get(k, SC.FLOOR_DB) - a[k]
            if d < out[0]:
                out = (d, f"{r['name']} 성부 {k + 1}: {a[k]:.2f} → {b.get(k, SC.FLOOR_DB):.2f}")
    return out


def judge(rows: list[dict], m: str) -> list[tuple[str, str, bool]]:
    """명세 4.3의 기준과 미리 적은 추가 기준. (항목, 값, 넘었는가)."""
    a, b = summary(rows, "S0"), summary(rows, m)
    loud = summary(rows, m, [e for e in PC.EVENTS if e not in PC.QUIET])
    w, where = worst_voice(rows, m)
    out = [("시간 경계 40곳 이상", str(b["bounds"]), b["bounds"] >= 40), ("클릭 경계 10% 이하", f"{b['hit']}/{b['bounds']} ({b['rate'] * 100:.1f}%)", b["rate"] <= LIMIT["click_rate"]),
           ("소리가 이어지는 경계만 세어도 40곳 이상·10% 이하", f"{loud['hit']}/{loud['bounds']} ({loud['rate'] * 100:.1f}%)", loud["bounds"] >= 40 and loud["rate"] <= LIMIT["click_rate"]),
           ("분당 클릭이 S0보다 적음", f"{a['per_min']:.2f} → {b['per_min']:.2f}", b["per_min"] < a["per_min"]), ("고친 자리의 새 클릭 0", str(b["new_clicks"]), b["new_clicks"] == 0),
           ("새 무음·상쇄 0 (두 가지 세는 법)", f"{b['holes']}, {b['holes_1ms']}", b["holes"] == 0 and b["holes_1ms"] == 0), ("고음 증가 3dB 이하", f"{b['burst']:.1f}", b["burst"] <= P.BURST_DB),
           ("고친 구간 밖의 변경 0표본", str(b["outside"]), b["outside"] == 0), ("시간축 어긋남 0, 길이 같음", f"{b['shift']}표본, {'같음' if b['length_ok'] else '다름'}", b["shift"] <= a["shift"] and b["length_ok"]),
           ("뒤바뀜 시간이 늘지 않음 (전체)", f"{a['swap_total']:.2f} → {b['swap_total']:.2f}초", b["swap_total"] <= a["swap_total"] + 1e-9),
           ("뒤바뀜 시간이 늘지 않음 (경계 ±1초)", f"{a['swap_near']:.2f} → {b['swap_near']:.2f}초", b["swap_near"] <= a["swap_near"] + 1e-9), ("누락 성부가 늘지 않음", f"{a['missed']} → {b['missed']}", b["missed"] <= a["missed"]),
           ("SI-SDR 하락 0.2dB 이내", f"{a['si_sdr']:.3f} → {b['si_sdr']:.3f}", b["si_sdr"] >= a["si_sdr"] - LIMIT["si_sdr_drop"]), ("성부 하나가 3dB 넘게 나빠지지 않음", f"{w:+.2f}dB ({where})", w >= -LIMIT["voice_drop"]),
           ("두 번 돌려 비트까지 같음", "같음" if b["again"] else "다름", b["again"])]
    if "D1" in rows[0]["notes"]:
        f = dict((n, g) for n, g, _d in EV.METRICS)["음표 시작·끝 F1"]
        x, y = (f(EV.total([r["notes"][k] for r in rows])) for k in ("D0", "D1"))
        out.append(("음표 시작·끝 F1 하락 0.01 이내", f"{x:.3f} → {y:.3f}", y >= x - LIMIT["note_drop"]))
    return out


def event_table(rows: list[dict]) -> str:
    ms = list(rows[0]["methods"])
    out = ["| 상황 | 경계 | " + " | ".join(f"{m} 클릭" for m in ms) + " |", "|" + "---|" * (len(ms) + 2)]
    for e in PC.EVENTS:
        n = {m: [b for r in rows for b in r["methods"][m]["bounds"] if b["event"] == e] for m in ms}
        if n["S0"]:
            out.append(f"| {e} | {len(n['S0'])} | " + " | ".join(str(sum(bool(b["clicked"]) for b in n[m])) for m in ms) + " |")
    return "\n".join(out)


def song_table(rows: list[dict], m: str) -> str:
    out = [f"| 곡 | 성부 | 길이 | 경계 상황 | 클릭 S0 → {m} | SI-SDR S0 → {m} | 뒤바뀜 초 S0 → {m} | 누락·초과 S0 → {m} | 음표 시작·끝 F1 D0 → D1 |", "|" + "---|" * 9]
    f = dict((n, g) for n, g, _d in EV.METRICS)["음표 시작·끝 F1"]
    for r in rows:
        a, b = (SC.aggregate([r["methods"][k]["sound"]]) for k in ("S0", m))
        c = [sum(bool(x["clicked"]) for x in r["methods"][k]["bounds"]) for k in ("S0", m)]
        n = f"{f(r['notes']['D0']):.3f} → {f(r['notes']['D1']):.3f}" if "D1" in r["notes"] else "-"
        out.append(f"| {r['name']} | {r['voices']} | {r['dur']:.1f} | {'·'.join(r['events'])} | {c[0]} → {c[1]} | {a['si_sdr_all']:.2f} → {b['si_sdr_all']:.2f} | {a['swap_s']:.2f} → {b['swap_s']:.2f} "
                   f"| {a['missed']}·{a['extra']} → {b['missed']}·{b['extra']} | {n} |")
    return "\n".join(out)


def note_table(rows: list[dict]) -> str:
    names = {"A": "harmonic_v2", "B": "M0TET linear", "C": "모델 내부 F0 (S0)", "D0": "분리(S0) → 다시 채보", "D1": "분리(후보) → 다시 채보", "E": "정답 파형 → 다시 채보"}
    cols = [c for c in NOTES if c in rows[0]["notes"]]
    out = ["| 열 | " + " | ".join(m[0] for m in EV.METRICS) + " |", "|" + "---|" * (len(EV.METRICS) + 1)]
    for c in cols:
        t = EV.total([r["notes"][c] for r in rows])
        out.append(f"| {c} {names[c]} | " + " | ".join(EV.cell(f(t), d) for _n, f, d in EV.METRICS) + " |")
    for a, b in (("D0", "D1"), ("A", "D0"), ("A", "D1"), ("B", "D1"), ("D1", "E")):
        if a in cols and b in cols:
            out += ["", f"**{b} − {a}** (곡을 다시 뽑은 95% 구간)", "", "| 지표 | 차이 | 95% 구간 | 오름/같음/내림 (곡) | 판정 |", "|---|---|---|---|---|"]
            for n, d, x, lo, hi, up, same, down in EV.compare([r["notes"][a] for r in rows], [r["notes"][b] for r in rows]):
                out.append(f"| {n} | - | | | |" if x is None else f"| {n} | {x:+.{d}f} | {lo:+.{d}f} ~ {hi:+.{d}f} | {up}/{same}/{down} | {EV.verdict(n, lo, hi, len(rows), b == 'E')} |")
    return "\n".join(out)


def log_table(rows: list[dict], m: str) -> str:
    """경계 × 슬롯마다의 처리. 튀지 않은 슬롯은 적지 않는다."""
    out = ["| 곡 | 시각(초) | 상황 | 슬롯 | S0 튐 | 처리 | 이유 | 고친 뒤 | 섞은 폭 | 고친 범위 (표본) |", "|" + "---|" * 10]
    for r in rows:
        ev = {b["at"]: b["event"] for b in r["methods"]["S0"]["bounds"]}
        for x in r["methods"][m]["log"]:
            span = f"{x['from']}~{x['to']}" if "from" in x else ""
            out.append(f"| {r['name']} | {x['t']:.3f} | {ev.get(x['at'], '')} | {x['slot'] + 1} | {x['ratio']:.1f} | {P.STATES[x['state']]} | {x['why']} | {x.get('after', '')} | {x.get('width', '')} | {span} |")
    return "\n".join(out)


def report(doc: dict) -> str:
    rows, first = doc["cases"], doc["chosen"]
    out = [f"### {doc['what']} · {len(rows)}곡 · 커밋 {doc['commit']} · 자료 {doc['cases_digest']}", "", method_table(rows), "", event_table(rows), "", song_table(rows, first), ""]
    for m in [first, *(k for k in rows[0]["methods"] if k not in ("S0", "S3", first))]:
        if "log" in rows[0]["methods"][m]:
            got = judge(rows, m)
            out += [f"**{m} 판정: {'모두 넘음' if all(ok for _n, _v, ok in got) else '미달'}**", "", "| 기준 | 값 | |", "|---|---|---|", *(f"| {n} | {v} | {'넘음' if ok else '미달'} |" for n, v, ok in got), ""]
    if rows[0]["notes"]:
        out += [note_table(rows), ""]
    return "\n".join([*out, f"**{first}가 한 일**", "", log_table(rows, first)])


def main(argv=None) -> int:
    import argparse
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    from amp.devtools.harmony_real_eval import _commit
    from amp.engine.worker import _versions

    p = argparse.ArgumentParser(description="30초 경계의 국소 보정 비교")
    p.add_argument("what", choices=(*PC.SEED, "show"))
    p.add_argument("file", nargs="?")
    p.add_argument("--song", type=int, action="append")
    p.add_argument("--no-notes", action="store_true", help="채보 열을 내지 않는다")
    p.add_argument("--no-s3", action="store_true", help="S3를 내지 않는다")
    p.add_argument("--cache", help="분리 결과를 두고 다시 쓸 폴더 (dev만)")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--out")
    ns = p.parse_args(argv)
    if ns.what == "show":
        print(report(json.loads(Path(ns.file).read_text(encoding="utf-8"))))
        return 0
    if ns.jobs > 1:
        os.environ["OMP_NUM_THREADS"] = "1"
    final, why = ns.what == "final", []
    with ProcessPoolExecutor(ns.jobs, mp_context=get_context("spawn")) as ex:
        digest = PC.digest(ns.what, ex.map)
    if final:  # 한 번만 돌린다. 일부만 돌리거나 앞의 결과를 덮지 않는다
        why += ["--out이 필요합니다."] if not ns.out else ["결과 파일이 이미 있습니다."] if Path(ns.out).exists() else []
        why += ["final은 모든 곡을 모든 열로 돌리고 보관한 분리 결과를 쓰지 않습니다."] if ns.song or ns.no_notes or ns.no_s3 or ns.cache else []
        why += [f"자료 식별값이 {digest}입니다."] if digest != DIGEST["final"] else []
        why += [f"{c} 열을 돌릴 수 없습니다: {w}" for c, w in EV.ready(list(dict.fromkeys(NOTES.values())))[1].items()]
    if why:
        print("시작하지 않았습니다.", *why)
        return 2
    chosen = next(iter(CANDIDATES))
    use = {chosen: CANDIDATES[chosen]} if final else CANDIDATES
    with ProcessPoolExecutor(ns.jobs, mp_context=get_context("spawn")) as ex:
        rows = [f.result() for f in [ex.submit(run_song, ns.what, i, () if ns.no_notes else tuple(NOTES), ns.cache, use, not ns.no_s3) for i in (ns.song or PC.names(ns.what))]]
    here = Path(__file__).parent
    sha = lambda q: hashlib.sha256(q.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    doc = {"what": ns.what, "commit": _commit(), "cases_digest": digest, "libraries": _versions(), "vespa": J.V.versions(), "chosen": chosen, "settings": {k: v.record() for k, v in use.items()},
           "files_sha256": {**{n: sha(here / n) for n in ("voice_patch_eval.py", "voice_patch_cases.py", "voice_join_eval.py", "voice_sep_score.py", "voice_sep_eval.py")},
                            **{n: sha(here.parent / "engine" / "harmony" / n) for n in ("patches.py", "joins.py", "vespa_model.py", "separate.py")}}, "cases": rows}
    if ns.out:
        Path(ns.out).write_text(json.dumps(doc, ensure_ascii=False, separators=(",", ":"), default=float), encoding="utf-8")
    print(report(doc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
