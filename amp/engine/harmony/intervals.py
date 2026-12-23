"""성부 사이 음정 간격 (v0.7.4). Qt 비의존.

음표 두 개가 함께 소리 나는 시간마다 음정 이름(음표 음높이 기준)과 실제 센트 차이(피치 궤적의 중앙값)를 적는다.
조성·화음 기능은 정하지 않는다. 음표 상태가 검토 필요·불확실이면 그 음정도 불확실로 표시한다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from amp.engine.harmony import state as ST
from amp.engine.harmony.match import cents

NAMES = ("유니즌", "단2도", "장2도", "단3도", "장3도", "완전4도", "트라이톤", "완전5도", "단6도", "장6도", "단7도", "장7도", "옥타브")
_COMPOUND = ("단9도", "장9도", "단10도", "장10도", "완전11도", "증11도", "완전12도", "단13도", "장13도", "단14도", "장14도", "두 옥타브")
MIN_OVERLAP_S = 0.05


def interval_name(semitones: int) -> str:
    s = abs(int(semitones))
    if s <= 12:
        return NAMES[s]
    if s <= 24:
        return f"{_COMPOUND[s - 13]} (복합 음정)"
    octs, rest = divmod(s, 12)
    return f"{octs}옥타브" + (f" + {NAMES[rest]}" if rest else "")


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    note_a: str
    note_b: str
    semitones: int  # b 음높이 − a 음높이
    cents: float | None  # 겹친 동안 실제 피치 차이의 중앙값. 궤적이 없으면 None
    uncertain: bool

    @property
    def name(self) -> str:
        return interval_name(self.semitones)

    @property
    def duration(self) -> float:
        return self.end - self.start


def segments(region: ST.HarmonyRegion, a: str, b: str) -> list[Segment]:
    va, vb = region.voice(a), region.voice(b)
    A, B = (cents(x) for x in region.matrix((va, vb)))
    diff = B - A
    fr, g = region.frame_rate, region.start_frame
    doubtful = {ST.REVIEW, ST.UNCERTAIN, ST.REDO}
    state = {n.id: region.note_state(v, n) for v in (va, vb) for n in v.notes}
    out = []
    nb = region.used_notes(vb)
    for x in region.used_notes(va):
        for y in nb:
            s, e = max(x.start, y.start), min(x.end, y.end)
            if e - s < MIN_OVERLAP_S:
                continue
            d = diff[max(0, int(np.ceil(s * fr)) - g):max(0, int(np.floor(e * fr)) - g)]
            d = d[np.isfinite(d)]
            out.append(Segment(s, e, x.id, y.id, y.pitch - x.pitch, round(float(np.median(d)), 1) if len(d) >= 3 else None,
                               state[x.id] in doubtful or state[y.id] in doubtful))
    return sorted(out, key=lambda q: (q.start, q.end))


def distribution(segs: list[Segment]) -> list[tuple[str, float, float]]:
    """(음정 이름, 합친 시간(초), 그중 불확실한 시간). 긴 것부터."""
    total: dict[str, list[float]] = {}
    for s in segs:
        t = total.setdefault(s.name, [0.0, 0.0])
        t[0] += s.duration
        t[1] += s.duration if s.uncertain else 0.0
    return sorted(((k, round(v[0], 3), round(v[1], 3)) for k, v in total.items()), key=lambda x: -x[1])


def of_notes(region: ST.HarmonyRegion, id_a: str, id_b: str) -> dict | None:
    """고른 음표 두 개의 간격. 같은 성부여도 된다."""
    found = {}
    for v in region.voices:
        for n in v.notes:
            if n.id in (id_a, id_b):
                found[n.id] = (v, n)
    if len(found) != 2:
        return None
    (va, a), (vb, b) = found[id_a], found[id_b]
    A, B = region.matrix((va, vb))
    fr, g = region.frame_rate, region.start_frame

    def med(row, n):
        x = cents(row[max(0, int(np.ceil(n.start * fr)) - g):max(0, int(np.floor(n.end * fr)) - g)])
        x = x[np.isfinite(x)]
        return float(np.median(x)) if len(x) >= 3 else None

    ca, cb = med(A, a), med(B, b)
    overlap = max(0.0, min(a.end, b.end) - max(a.start, b.start))
    return {"voice_a": va.name, "voice_b": vb.name, "name": interval_name(b.pitch - a.pitch), "semitones": b.pitch - a.pitch,
            "cents": None if ca is None or cb is None else round(cb - ca, 1), "overlap_s": round(overlap, 3)}
