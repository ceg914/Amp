"""화음 구간의 검토 항목 (v0.7.4). 기존 검토 목록(amp.compare.review)의 형식으로 만든다. Qt 비의존.

이유와 점수는 SONATLAS 규칙이 정한 값이며 모델이 준 신뢰도나 확률이 아니다. 처리 상태는 구간의 표시(marks)와 편집 여부에서 바로 읽으므로
검토 목록과 피아노 롤이 서로 다른 상태를 보일 수 없다.

성부 연결 경고(v0.7.4.5): 경고는 자동 결과에(links), 사용자의 결정은 구간의 표시(marks)에 따로 있다. 결정의 열쇠에는 편집하는 성부 쌍·시각·근거가
들어간다. 같은 조건으로 다시 분석하거나 다시 열면 같은 열쇠가 되어 결정이 이어지고, 근거가 달라지면 새 경고로 나온다. 예전 결정은 지우지 않고 남겨 둔다.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from amp.compare.review import ReviewItem
from amp.engine.harmony import cautions as CA
from amp.engine.harmony import links as LK
from amp.engine.harmony import state as ST
from amp.engine.harmony.analysis import REASONS

CATEGORY = "harmony"
PREFIX = "hm_"
_SEVERITY = {2: "high", 1: "medium", 0: "low"}
_CLIP = {"start": "앞", "end": "뒤", "both": "앞뒤"}


def region_item_key(region: ST.HarmonyRegion, item: dict) -> str:
    voices = ",".join(sorted(item.get("voice_ids", ())))
    return f"{PREFIX}{item['kind']}:{region.region_id}:{item['start']:.2f}:{voices}"


LINK = "link"
LINK_TITLES = {LK.SUSPECT: "⇄ 성부 뒤바뀜 의심", LK.UNSURE: "?⇄ 성부 연결 불확실"}  # 항목의 종류는 전과 같이 교차·애매함이다
# 결정 → 표시. 표시의 종류를 늘리지 않아 구버전이 다시 저장해도 결정이 남는다
KEEP, SWAPPED, HOLD = "keep", "swapped", "hold"
DECISIONS = {KEEP: ST.CONFIRMED, SWAPPED: ST.EXCLUDED, HOLD: ST.REDO}
DECISION_NAMES = {KEEP: "유지", SWAPPED: "교환·수정함", HOLD: "보류"}


@dataclass(frozen=True)
class LinkRow:
    """성부 연결 경고 하나를 작업본의 성부로 옮겨 본 것."""

    key: str
    region_id: str
    a: str  # 작업본 성부 id
    b: str
    item: dict
    mark: str | None

    @property
    def at(self) -> float:
        return float(self.item["link"]["at"])

    @property
    def suspect(self) -> bool:
        return self.item["link"]["state"] == LK.SUSPECT

    @property
    def decision(self) -> str:
        """keep / swapped / hold / ignored / ''(정하지 않음)"""
        if self.mark == ST.IGNORED:
            return "ignored"
        return next((k for k, m in DECISIONS.items() if m == self.mark), "")

    @property
    def open(self) -> bool:
        return self.decision in ("", HOLD)


def link_rows(region: ST.HarmonyRegion) -> list[LinkRow]:
    """이 구간의 연결 경고. 두 성부가 작업본에 따로 남아 있을 때만 (합치거나 지웠으면 교환할 것이 없다)."""
    r = region.result()
    out = []
    for it in LK.of(r):
        ids = _working_ids(region, r, it)
        if len(ids) != 2 or ids[0] == ids[1]:
            continue
        key = f"{PREFIX}{LINK}:{region.region_id}:{it['link']['at']:.2f}:{','.join(sorted(ids))}:{it['link']['print']}"
        out.append(LinkRow(key, region.region_id, *sorted(ids, key=region.index), it, region.marks.get(key)))
    return sorted(out, key=lambda x: (x.at, x.key))


def pair_midi(region: ST.HarmonyRegion, a: str, b: str, t0: float, t1: float) -> tuple[np.ndarray, np.ndarray]:
    """[t0, t1]의 (시각, (2, T) MIDI 높이). 작업본의 두 성부다. 무성은 NaN."""
    i0 = max(0, int(round(t0 * region.frame_rate)) - region.start_frame)
    i1 = min(region.frames, int(round(t1 * region.frame_rate)) - region.start_frame)
    f = region.matrix([region.voice(a), region.voice(b)])[:, i0:max(i0, i1)]
    with np.errstate(divide="ignore", invalid="ignore"):
        m = np.where(np.isfinite(f) & (f > 0), 69 + 12 * np.log2(f / 440.0), np.nan)
    return (region.start_frame + np.arange(i0, max(i0, i1))) / region.frame_rate, m


def exchanged(region: ST.HarmonyRegion, row: LinkRow) -> bool:
    """이 자리의 연결이 자동 결과와 반대로 되어 있는가 (이 자리에서 또는 앞자리에서 교환해 여기 연결까지 바뀐 경우)."""
    r = region.result()
    src = {v.voice_id: dict(v.sources).get(r.result_id) for v in (region.voice(row.a), region.voice(row.b))}
    auto = {v.voice_id: v.f0_hz for v in r.voices}
    if any(x not in auto for x in src.values()):
        return False
    at = int(round(row.at * region.frame_rate))
    side = []
    now = region.matrix([region.voice(row.a), region.voice(row.b)])
    for lo, hi in ((at - 40, at - 3), (at + 3, at + 40)):
        w = [_mid(x, lo - region.start_frame, hi - region.start_frame) for x in now]
        a = [_mid(auto[src[x]], lo - r.start_frame, hi - r.start_frame) for x in (row.a, row.b)]
        same, cross = _far(w[0], a[0]) + _far(w[1], a[1]), _far(w[0], a[1]) + _far(w[1], a[0])
        side.append(None if same == cross else cross < same)
    return None not in side and side[0] != side[1]


def _mid(f, lo: int, hi: int) -> float:
    x = np.asarray(f[max(0, lo):max(0, hi)], dtype=float)
    x = x[np.isfinite(x) & (x > 0)]
    return float(np.median(1200 * np.log2(x))) if len(x) else float("nan")


def _far(a: float, b: float) -> float:
    return abs(a - b) if np.isfinite(a) and np.isfinite(b) else 0.0 if not np.isfinite(a) and not np.isfinite(b) else 1200.0


def is_link(key: str) -> bool:
    return key.startswith(f"{PREFIX}{LINK}:")


def next_event(region: ST.HarmonyRegion, row: LinkRow) -> float:
    """이 자리부터 같은 두 성부의 다음 경고까지, 없으면 구간 끝까지. 교환할 범위의 처음 값이다."""
    return min([x.at for x in link_rows(region) if {x.a, x.b} == {row.a, row.b} and x.at > row.at + 0.05], default=region.end)


def _fp(*x) -> str:
    return hashlib.sha1(repr(x).encode()).hexdigest()[:12]


def items_of(region: ST.HarmonyRegion) -> list[tuple[ReviewItem, str]]:
    """(항목, 처리 상태). 상태는 amp.compare.review.STATUSES 의 열쇠."""
    out = []
    for v in region.voices:
        for n in v.notes:
            info = region.info(n)
            state = region.note_state(v, n)
            reasons = [k for k in info.reasons if REASONS[k][1] >= 1] if info is not None else []
            if state != ST.REDO and not reasons:
                continue
            reasons.sort(key=lambda k: -REASONS[k][1])
            kind = reasons[0] if reasons else "redo"
            sev = max((REASONS[k][1] for k in reasons), default=1)
            text = f"{region.name} · {v.name}: " + (", ".join(REASONS[k][0] for k in reasons) or "다시 분석할 음으로 표시함")
            if info is not None and info.score is not None:
                text += f" ({info.score_text()}, {'음높이가 맞을 확률 아님' if info.score_kind else '확률 아님'})"
            if info is not None and info.clipped:
                text += f" · 구간 경계에서 {_CLIP[info.clipped]}이 잘림"
            status = {ST.CONFIRMED: "checked", ST.IGNORED: "ignored", ST.EXCLUDED: "fixed", ST.EDITED: "fixed", ST.REDO: "recheck"}.get(state, "open")
            out.append((ReviewItem(f"{PREFIX}{kind}:{n.id}", PREFIX + kind, CATEGORY, n.start, n.end, text, _SEVERITY[sev], (n.id,), (),
                                   _fp(kind, n.start, n.end, n.pitch)), status))
    r = region.result()
    filled = sum(1 for v in region.voices if region.used_notes(v))
    for x in link_rows(region):
        k = x.item["link"]
        status = {ST.CONFIRMED: "checked", ST.IGNORED: "ignored", ST.EXCLUDED: "fixed", ST.REDO: "recheck"}.get(x.mark, "open")
        text = f"{region.name}: {region.voice(x.a).name} ↔ {region.voice(x.b).name} — {x.item['text']}" + (f" · {DECISION_NAMES[x.decision]}" if x.decision in DECISION_NAMES else "")
        out.append((ReviewItem(x.key, PREFIX + x.item["kind"], CATEGORY, float(x.item["start"]), float(x.item["end"]), text, "high" if x.suspect else "medium",
                               (), (), k["print"], LINK_TITLES[k["state"]]), status))
    for it in [*(LK.base_items(r) if r is not None else ()), *CA.region_items(region)]:
        key = region_item_key(region, it)
        names = [region.voice(x).name for x in _working_ids(region, r, it)]
        text = f"{region.name}: {REASONS[it['kind']][0]}" + (f" ({', '.join(names)})" if names else "") + (f" — {it['text']}" if it.get("text") else "")
        mark = region.marks.get(key)
        status = {ST.CONFIRMED: "checked", ST.IGNORED: "ignored", ST.REDO: "recheck"}.get(mark, "open")
        if it["kind"] == "count_short" and status == "open" and filled >= it["wanted"]:
            status = "fixed"  # 사용자가 성부를 더해 지정한 수를 채웠다
        out.append((ReviewItem(key, PREFIX + it["kind"], CATEGORY, float(it["start"]), float(it["end"]), text,
                               _SEVERITY[REASONS[it["kind"]][1]], (), (), _fp(key)), status))
    return sorted(out, key=lambda x: (x[0].start, x[0].kind))


def _working_ids(region: ST.HarmonyRegion, result, item: dict) -> list[str]:
    """자동 결과의 성부 id → 그 결과를 받아들인 작업본 성부 id."""
    of = {src: v.voice_id for v in region.voices for src in v.sources}
    return [of[(result.result_id, x)] for x in item.get("voice_ids", ()) if (result.result_id, x) in of]


def items(state: ST.HarmonyState | None) -> list[tuple[ReviewItem, str]]:
    return [x for r in (state.regions if state is not None else ()) for x in items_of(r)]


def find(state: ST.HarmonyState | None, item: ReviewItem) -> tuple[ST.HarmonyRegion, ST.Voice | None] | None:
    """항목이 가리키는 (구간, 성부)."""
    for r in (state.regions if state is not None else ()):
        if item.note_ids:
            v = r.voice_of_note(item.note_ids[0])
            if v is not None:
                return r, v
        elif f":{r.region_id}:" in item.key:
            return r, None
    return None


MARK_OF = {"checked": ST.CONFIRMED, "fixed": ST.CONFIRMED, "ignored": ST.IGNORED, "open": None}


def mark_updates(items_: list[ReviewItem], status: str) -> dict:
    """검토 목록의 단추 → 구간 표시. 음표 항목은 음표 id에, 구간 항목은 항목 열쇠에 표시한다."""
    m = MARK_OF[status]
    return {(it.note_ids[0] if it.note_ids else it.key): ST.EXCLUDED if status == "fixed" and is_link(it.key) else m for it in items_}
