"""화음 구간의 검토 항목 (v0.7.4). 기존 검토 목록(amp.compare.review)의 형식으로 만든다. Qt 비의존.

이유와 점수는 SONATLAS 규칙이 정한 값이며 모델이 준 신뢰도나 확률이 아니다. 처리 상태는 구간의 표시(marks)와 편집 여부에서 바로 읽으므로
검토 목록과 피아노 롤이 서로 다른 상태를 보일 수 없다.
"""

from __future__ import annotations

import hashlib

from amp.compare.review import ReviewItem
from amp.engine.harmony import cautions as CA
from amp.engine.harmony import state as ST
from amp.engine.harmony.analysis import REASONS

CATEGORY = "harmony"
PREFIX = "hm_"
_SEVERITY = {2: "high", 1: "medium", 0: "low"}
_CLIP = {"start": "앞", "end": "뒤", "both": "앞뒤"}


def region_item_key(region: ST.HarmonyRegion, item: dict) -> str:
    voices = ",".join(sorted(item.get("voice_ids", ())))
    return f"{PREFIX}{item['kind']}:{region.region_id}:{item['start']:.2f}:{voices}"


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
    for it in [*(r.items if r is not None else ()), *CA.region_items(region)]:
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
    return {(it.note_ids[0] if it.note_ids else it.key): m for it in items_}
