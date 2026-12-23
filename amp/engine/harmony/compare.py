"""화음 결과 A/B 비교 (v0.7.4). Qt 비의존.

비교 대상은 저장된 자동 결과(백엔드·설정·소스가 다른 것)나 작업본(교정한 뒤)이다. 성부 번호는 결과마다 다시 매겨지므로 먼저 대응을
찾고(match.match_voices), 대응이 있는 성부끼리만 피치·음표 차이를 잰다. 어느 쪽이 맞는지는 판단하지 않는다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from amp.core.model import Note
from amp.engine.harmony import match as MT
from amp.engine.harmony import state as ST
from amp.engine.harmony.analysis import REASONS, RegionResult

ONSET_TOL_S = 0.05
PITCH_DIFF_CENTS = 50.0
MIN_DIFF_S = 0.08


@dataclass(frozen=True, eq=False)
class Side:
    """비교할 한쪽."""

    label: str
    start: float
    end: float
    start_frame: int
    F: np.ndarray  # (V, T) Hz
    names: tuple[str, ...]
    notes: tuple[tuple[Note, ...], ...]
    uncertain: tuple[tuple[float, float, str], ...] = ()
    crossings: tuple[tuple[float, float], ...] = ()
    info: dict = field(default_factory=dict)
    frame_rate: float = 100.0


def _info(r: RegionResult) -> dict:
    m = r.meta
    res = m.get("resources") or {}
    return {"model": (m.get("model") or {}).get("name", r.settings.backend), "input": (m.get("input") or {}).get("label", ""),
            "input_hash": (m.get("input") or {}).get("hash", ""), "settings": r.settings.to_dict(), "elapsed_s": m.get("elapsed_s"),
            "peak_rss_mb": res.get("peak_rss_mb"), "gpu_peak_mb": res.get("gpu_peak_mb"), "device": m.get("device"), "created": m.get("created", "")}


def side_of_result(r: RegionResult, label: str = "") -> Side:
    unc, cross = [], []
    for v in r.voices:
        for n in v.notes:
            i = v.info.get(n.id)
            if i and any(REASONS[k][1] >= 2 for k in i.reasons):
                unc.append((n.start, n.end, v.name))
            if i and "crossing" in i.reasons:
                cross.append((n.start, n.end))
    unc += [(it["start"], it["end"], "") for it in r.items if REASONS.get(it["kind"], ("", 0))[1] >= 2]
    F = np.stack([v.f0_hz for v in r.voices]).astype(float) if r.voices else np.zeros((0, r.frames))
    return Side(label or _info(r)["model"], r.start, r.end, r.start_frame, F, tuple(v.name for v in r.voices),
                tuple(v.notes for v in r.voices), tuple(sorted(unc)), _merge(cross), _info(r), r.frame_rate)


def side_of_region(region: ST.HarmonyRegion, label: str = "작업본") -> Side:
    unc, cross = [], []
    for v in region.voices:
        for n in v.notes:
            if region.note_state(v, n) in (ST.UNCERTAIN, ST.REDO):
                unc.append((n.start, n.end, v.name))
            i = region.info(n)
            if i and "crossing" in i.reasons:
                cross.append((n.start, n.end))
    base = region.result()
    return Side(label, region.start, region.end, region.start_frame, region.matrix(), tuple(v.name for v in region.voices),
                tuple(region.used_notes(v) for v in region.voices), tuple(sorted(unc)), _merge(cross),
                {**(_info(base) if base else {}), "elapsed_s": None, "peak_rss_mb": None, "gpu_peak_mb": None}, region.frame_rate)


def _merge(spans, gap: float = 0.05) -> tuple[tuple[float, float], ...]:
    out: list[list[float]] = []
    for s, e in sorted(spans):
        if out and s <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return tuple((a, b) for a, b in out)


def _match_notes(A, B) -> tuple[list[tuple[Note, Note]], list[Note], list[Note]]:
    """같은 음높이로 절반 넘게 겹치는 음표끼리 하나씩."""
    used, pairs, only_a = set(), [], []
    for a in sorted(A, key=lambda n: n.start):
        best, score = None, 0.0
        for b in B:
            if b.id in used or a.pitch != b.pitch:
                continue
            ov = min(a.end, b.end) - max(a.start, b.start)
            if ov > 0.5 * min(a.duration, b.duration) and ov > score:
                best, score = b, ov
        if best is None:
            only_a.append(a)
        else:
            used.add(best.id)
            pairs.append((a, best))
    return pairs, only_a, [b for b in B if b.id not in used]


def _runs(mask: np.ndarray, g0: int, fr: float) -> list[tuple[float, float]]:
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return [((g0 + s) / fr, (g0 + e) / fr) for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)) if (e - s) / fr >= MIN_DIFF_S]


def compare(a: Side, b: Side) -> dict:
    """두 결과의 차이. 두 구간이 겹치는 시간에서만 비교한다."""
    fr = a.frame_rate
    g0, g1 = max(a.start_frame, b.start_frame), min(a.start_frame + a.F.shape[1], b.start_frame + b.F.shape[1])
    if g1 - g0 < 10:
        raise ValueError("두 결과의 시간이 겹치지 않아 비교할 수 없습니다.")
    A, B = a.F[:, g0 - a.start_frame:g1 - a.start_frame], b.F[:, g0 - b.start_frame:g1 - b.start_frame]
    t0, t1 = g0 / fr, g1 / fr
    clip = lambda ns: [n for n in ns if n.end > t0 and n.start < t1]  # noqa: E731
    pairs = MT.match_voices(A, B)
    rows, diffs = [], []
    ca, cb = MT.cents(A), MT.cents(B)
    on_da, off_da = [], []
    note_same = only_a = only_b = 0
    for p in pairs:
        both = np.isfinite(ca[p.a]) & np.isfinite(cb[p.b])
        d = cb[p.b] - ca[p.a]
        far = both & (np.abs(np.nan_to_num(d)) > PITCH_DIFF_CENTS)
        one = np.isfinite(ca[p.a]) ^ np.isfinite(cb[p.b])
        name = f"{a.names[p.a]} ↔ {b.names[p.b]}"
        diffs += [{"start": s, "end": e, "kind": "pitch", "voices": name} for s, e in _runs(far, g0, fr)]
        diffs += [{"start": s, "end": e, "kind": "activity", "voices": name} for s, e in _runs(one, g0, fr)]
        m, xa, xb = _match_notes(clip(a.notes[p.a]), clip(b.notes[p.b]))
        note_same += len(m)
        only_a += len(xa)
        only_b += len(xb)
        on_da += [y.start - x.start for x, y in m]
        off_da += [y.end - x.end for x, y in m]
        rows.append({"a": a.names[p.a], "b": b.names[p.b], "same_share": round(p.share, 3),
                     "median_abs_cents": round(float(np.median(np.abs(d[both]))), 1) if both.any() else None,
                     "notes_same": len(m), "notes_only_a": len(xa), "notes_only_b": len(xb)})
    ua = [i for i in range(len(A)) if i not in {p.a for p in pairs}]
    ub = [j for j in range(len(B)) if j not in {p.b for p in pairs}]
    for i in ua:
        diffs += [{"start": s, "end": e, "kind": "only_a", "voices": a.names[i]} for s, e in _runs(np.isfinite(A[i]), g0, fr)]
        only_a += len(clip(a.notes[i]))
    for j in ub:
        diffs += [{"start": s, "end": e, "kind": "only_b", "voices": b.names[j]} for s, e in _runs(np.isfinite(B[j]), g0, fr)]
        only_b += len(clip(b.notes[j]))
    ms = lambda x: round(1000 * float(np.median(np.abs(x))), 1) if x else None  # noqa: E731

    def summary(s: Side) -> dict:
        return {"label": s.label, "voices": len(s.names), "notes": sum(len(clip(n)) for n in s.notes),
                "uncertain_s": round(sum(max(0.0, min(e, t1) - max(b_, t0)) for b_, e in _merge([(x[0], x[1]) for x in s.uncertain])), 2),
                "crossings": [list(x) for x in s.crossings if x[1] > t0 and x[0] < t1], **s.info}

    return {"range": [t0, t1], "a": summary(a), "b": summary(b), "pairs": rows, "only_a": [a.names[i] for i in ua], "only_b": [b.names[j] for j in ub],
            "notes_same": note_same, "notes_only_a": only_a, "notes_only_b": only_b, "onset_diff_ms": ms(on_da), "offset_diff_ms": ms(off_da),
            "onset_far": sum(abs(x) > ONSET_TOL_S for x in on_da), "same_input": bool(a.info.get("input_hash")) and a.info.get("input_hash") == b.info.get("input_hash"),
            "differences": sorted(diffs, key=lambda x: (x["start"], x["kind"]))}


KIND_LABELS = {"pitch": "피치가 다름", "activity": "한쪽만 소리 냄", "only_a": "A에만 있는 성부", "only_b": "B에만 있는 성부"}
