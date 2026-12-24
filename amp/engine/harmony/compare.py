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
END_TOL_S = 0.10  # 끝은 시작보다 넓게 본다 (소리가 잦아드는 곳이라 어느 방식이든 흔들린다)
JOIN_S = 0.20  # 같은 묶음·같은 성부의 차이가 이보다 가까우면 한 항목으로 합친다

# v0.7.4.3 불일치 검토의 묶음
ONE_ONLY, PITCH, EDGE, CROSS, OCTAVE, JOINT = "one_only", "pitch", "edge", "cross", "octave", "joint"
GROUP_LABELS = {ONE_ONLY: "한쪽만 감지", PITCH: "피치 차이", EDGE: "시작·끝 차이", CROSS: "교차·분기", OCTAVE: "옥타브 의심", JOINT: "경계 연결 불확실"}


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
    marks: tuple[tuple[float, float, str, str], ...] = ()  # 그 결과가 스스로 남긴 표시: (시작, 끝, 묶음, 성부 이름)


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
                tuple(v.notes for v in r.voices), tuple(sorted(unc)), _merge(cross), _info(r), r.frame_rate, _marks(r))


def _marks(r: RegionResult) -> tuple[tuple[float, float, str, str], ...]:
    """결과가 남긴 교차·옥타브·이음매 표시 (구간 항목과 음표 사유)."""
    of = {"crossing": CROSS, "ambiguous": CROSS, "octave": OCTAVE}
    names = {v.voice_id: v.name for v in r.voices}
    out = [(it["start"], it["end"], JOINT if (it.get("path") or {}).get("kind") == "chunk" else of[it["kind"]],
            ", ".join(names[x] for x in it.get("voice_ids", ()) if x in names)) for it in r.items if it["kind"] in of]
    out += [(n.start, n.end, of[k], v.name) for v in r.voices for n in v.notes for k in (v.info[n.id].reasons if n.id in v.info else ()) if k in of]
    return tuple(sorted(set(out)))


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
                {**(_info(base) if base else {}), "elapsed_s": None, "peak_rss_mb": None, "gpu_peak_mb": None}, region.frame_rate,
                _marks(base) if base else ())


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
            "differences": sorted(diffs, key=lambda x: (x["start"], x["kind"])), "review": review(a, b, pairs, g0, g1)}


def review(a: Side, b: Side, pairs, g0: int, g1: int) -> list[dict]:
    """확인할 차이를 시간 순서로 모은 목록 (v0.7.4.3): {start, end, group, voices, text}. 어느 쪽이 맞는지는 적지 않는다.

    성부 짝은 구간 전체에서 한 번 정한 것(pairs)을 쓴다. 피치가 다른 곳은 셋으로 나눈다: A의 성부가 B에서는 다른 성부로 이어지면 '교차·분기',
    12·24반음 차이면 '옥타브 의심', 나머지는 '피치 차이'. 같은 음표의 시작·끝 차이로 설명되는 '한쪽만'과, 피치 차이로 설명되는 시작·끝 차이는 따로 적지 않는다."""
    fr = a.frame_rate
    ca = MT.cents(a.F[:, g0 - a.start_frame:g1 - a.start_frame])
    cb = MT.cents(b.F[:, g0 - b.start_frame:g1 - b.start_frame])
    t0, t1 = g0 / fr, g1 / fr
    clip = lambda ns: [n for n in ns if n.end > t0 and n.start < t1]  # noqa: E731
    found: list[dict] = []

    def add(group, spans, voices, text):
        found.extend({"start": s, "end": e, "group": group, "voices": voices, "text": text} for s, e in spans)

    for p in pairs:
        x, y = ca[p.a], cb[p.b]
        name = f"{a.names[p.a]} ↔ {b.names[p.b]}"
        on_a, on_b = np.isfinite(x), np.isfinite(y)
        d = np.abs(np.nan_to_num(y - x))
        far = on_a & on_b & (d > PITCH_DIFF_CENTS)
        traded = np.zeros(len(x), bool)
        for q in pairs:
            if q is not p:
                with np.errstate(invalid="ignore"):
                    traded |= far & (np.abs(cb[q.b] - x) <= PITCH_DIFF_CENTS)
        octave = far & ~traded & ((np.abs(d - 1200) <= PITCH_DIFF_CENTS) | (np.abs(d - 2400) <= PITCH_DIFF_CENTS))
        add(CROSS, _runs(traded, g0, fr), name, "두 결과가 이 뒤를 서로 다른 성부로 이었습니다")
        add(OCTAVE, _runs(octave, g0, fr), name, "한 옥타브 또는 두 옥타브 차이입니다")
        add(PITCH, _runs(far & ~traded & ~octave, g0, fr), name, "같은 성부의 높이가 50센트 넘게 다릅니다")
        same, _xa, _xb = _match_notes(clip(a.notes[p.a]), clip(b.notes[p.b]))
        edges = []
        for m, n in same:
            ds, de = n.start - m.start, n.end - m.end
            parts = ([("시작", ds, m.start, n.start)] if abs(ds) > ONSET_TOL_S else []) + ([("끝", de, m.end, n.end)] if abs(de) > END_TOL_S else [])
            for what, dt, u, v in parts:
                if _runs(far[max(0, int(min(u, v) * fr) - g0):max(0, int(max(u, v) * fr) - g0)], 0, fr):
                    continue  # 그 자리의 피치가 달라서 음표가 갈린 것: 피치 쪽 항목이 이미 있다
                edges.append((min(u, v), max(u, v)))
                add(EDGE, [edges[-1]], name, f"같은 음의 {what}이 B에서 {abs(dt) * 1000:.0f}ms {'늦습니다' if dt > 0 else '빠릅니다'}")
        for mask, side in ((on_a & ~on_b, "A"), (on_b & ~on_a, "B")):
            spans = [(s, e) for s, e in _runs(mask, g0, fr) if not any(s >= u - 0.03 and e <= v + 0.03 for u, v in edges)]
            add(ONE_ONLY, spans, name, f"{side}에서만 소리가 있습니다")
    for i in sorted(set(range(len(ca))) - {p.a for p in pairs}):
        add(ONE_ONLY, _runs(np.isfinite(ca[i]), g0, fr), a.names[i], "B에서 짝을 찾지 못한 A의 성부입니다")
    for j in sorted(set(range(len(cb))) - {p.b for p in pairs}):
        add(ONE_ONLY, _runs(np.isfinite(cb[j]), g0, fr), b.names[j], "A에서 짝을 찾지 못한 B의 성부입니다")
    for side, other, label in ((a, b, "A"), (b, a, "B")):
        for s, e, group, voices in side.marks:  # 둘 다 표시한 곳은 차이가 아니다 (구간의 검토 목록에 이미 있다)
            if e > t0 and s < t1 and not any(g == group and u < e and v > s for u, v, g, _n in other.marks):
                add(group, [(max(s, t0), min(e, t1))], f"{label} {voices}".strip(), f"{label}만 확인이 필요하다고 표시한 곳입니다")
    out: list[dict] = []
    for x in sorted(found, key=lambda x: (x["group"], x["voices"], x["start"], x["end"])):
        y = out[-1] if out else None
        if y is not None and x["group"] == y["group"] != EDGE and x["voices"] == y["voices"] and x["start"] <= y["end"] + JOIN_S:
            y["end"] = max(y["end"], x["end"])
            if x["text"] not in y["text"]:
                y["text"] += " · " + x["text"]
        else:
            out.append(dict(x))
    order = list(GROUP_LABELS)
    return sorted(out, key=lambda x: (round(x["start"], 3), order.index(x["group"]), x["voices"]))


KIND_LABELS = {"pitch": "피치가 다름", "activity": "한쪽만 소리 냄", "only_a": "A에만 있는 성부", "only_b": "B에만 있는 성부"}
