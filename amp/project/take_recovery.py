"""구버전이 성부 하나짜리 재채보 결과를 구간 전체에 반영해 사라진 음표를 찾고 되돌린다 (v0.7.5.1). Qt 비의존.

- 알아보는 법: 작업본의 바탕(active_result)이 재채보 결과다. 0.7.5와 이 버전은 재채보 결과를 바탕으로 삼지 않으므로, 구버전이 구간 전체에 반영한 것이다
- 후보는 최초 분석 결과의 자동 음표 가운데 작업본에 없는 것뿐이다. 사용자가 지웠다고 표시된 것, 고치거나 옮겨서 남아 있는 것은 넣지 않는다
- '사라졌다'고 말하는 것은 반영하기 직전의 저장본(region.json.bak)에 있었고 지운 표시를 남기는 버전(0.7.4.3부터)이 저장했을 때만이다.
  나머지는 '보류'다. 직접 지운 것과 가릴 수 없다는 이유를 함께 보여 주고, 사용자가 고를 때만 되돌린다
- 그 음표에 이어 둔 가사 연결도 함께 끊겼다. 직전 저장본에 연결이 있으면 음표와 같이 되돌린다. 그 뒤에 다른 음표로 다시 이은 음절은 그대로 둔다
- 열 때는 표시만 달고 아무것도 바꾸지 않는다. 되돌리기와 그대로 두기는 실행 취소할 수 있는 편집 하나다
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from amp.core.model import Note
from amp.engine.harmony import edits as E
from amp.engine.harmony import state as ST
from amp.lyrics import io as lyrics_io
from amp.lyrics.model import LyricsState, NoteLink
from amp.project import schema

SURE, HOLD, BLOCKED = "sure", "hold", "blocked"
LEVELS = {SURE: "사라짐", HOLD: "보류", BLOCKED: "되돌릴 수 없음"}
MARKING = (0, 7, 4, 3)  # 이 버전부터 사용자가 지운 자동 음표를 표시한다
NO_BEFORE, NO_MARKS, REPLACED, UNKNOWN = "no_before", "no_marks", "replaced", "unknown_writer"
WHY = {
    "": "반영하기 직전의 저장본에 있던 음표입니다.",
    NO_BEFORE: "반영하기 전의 저장본이 남아 있지 않아, 구버전이 지운 음표와 직접 지운 음표를 가릴 수 없습니다.",
    NO_MARKS: "0.7.4~0.7.4.2는 직접 지운 음표를 표시하지 않습니다. 그 버전에서 지운 음표가 섞여 있을 수 있습니다.",
    REPLACED: "'구간 전체 교체'로 반영했습니다. 이 방식은 직접 지웠다는 표시도 함께 없애므로 가릴 수 없습니다.",
    UNKNOWN: "어느 버전이 저장했는지 알 수 없어, 직접 지운 음표와 가릴 수 없습니다.",
}


def _row_links(d) -> dict[str, list[dict]]:
    return {str(sid): [{"note": str(x["note"]), "origin": str(x["origin"]), "confidence": None if x.get("confidence") is None else float(x["confidence"]),
                        "source": str(x["source"]), "confirmed": bool(x["confirmed"]), "role": str(x.get("role") or "")} for x in rows] for sid, rows in d.items()}


def _links(v: dict) -> dict:
    """저장된 성부의 가사 연결: 음절 → 이어 둔 음표(작업 음표 id와 자동 음표 id). 여러 조각으로 나눈 음표는 자동 음표 하나로 돌아오므로 넣지 않는다."""
    if not v.get("alignment"):
        return {}
    try:
        al = lyrics_io.alignment_from_dict(schema.migrate(schema.ALIGNMENT, v["alignment"])[0], [])
    except Exception:  # noqa: BLE001 - 연결을 읽지 못해도 음표의 판단은 그대로다
        return {}
    whose = {str(n["id"]): [str(o) for o in n.get("origin_ids") or ()] for n in v["notes"]}
    n = Counter(o for os in whose.values() for o in os)
    origin = {i: os[0] for i, os in whose.items() if len(os) == 1 and n[os[0]] == 1}
    out = {sid: [{"note": k.note_id, "origin": origin.get(k.note_id, ""), "confidence": k.confidence, "source": k.source, "confirmed": k.confirmed, "role": k.role} for k in ks]
           for sid, ks in al.links.items() if any(k.note_id in origin for k in ks)}
    return {"links": out} if out else {}


@dataclass(frozen=True, eq=False)
class Misapplied:
    """재채보 결과가 구간 전체에 반영된 구간의 기록."""

    take: str
    base: str  # 그 전에 작업본의 바탕이던 구간 전체의 결과
    writer: str = ""
    why: str = NO_BEFORE  # ''이면 확실하다
    before: tuple[dict, ...] = ()  # 반영하기 직전 저장본의 성부: id·이름·색·출처·음표 id, 있으면 가사 연결

    def to_dict(self) -> dict:
        return {"take": self.take, "base": self.base, "writer": self.writer, "why": self.why, "before": list(self.before)}

    @classmethod
    def from_dict(cls, d) -> "Misapplied | None":
        try:
            before = tuple({"voice_id": str(v["voice_id"]), "name": str(v["name"]), "color": str(v.get("color") or ""),
                            "sources": [[str(a), str(b)] for a, b in v["sources"]], "notes": [str(x) for x in v["notes"]],
                            **({"links": _row_links(v["links"])} if v.get("links") else {})} for v in d.get("before", ()))
            return cls(str(d["take"]), str(d["base"]), str(d.get("writer") or ""), str(d["why"]) if d["why"] in WHY else NO_BEFORE, before)
        except (KeyError, TypeError, ValueError, AttributeError):
            return None


@dataclass(frozen=True, eq=False)
class Item:
    result_id: str
    source_voice: str  # 결과 안의 성부 id
    note: Note
    voice_id: str  # 되돌릴 작업본 성부. 성부째 사라졌으면 ''
    name: str
    level: str
    why: str

    @property
    def ok(self) -> bool:
        return self.level != BLOCKED


def _version(text: str) -> tuple[int, ...]:
    try:
        return tuple(int(x) for x in text.split("."))
    except ValueError:
        return ()


def look(region: ST.HarmonyRegion, read: Callable[[str], bytes], writer: str) -> ST.HarmonyRegion:
    """막 읽은 구간을 본다. 사라진 음표의 후보가 있으면 ``misapplied`` 를 달고, 없으면 바탕만 구간 전체의 결과로 본다. 파일은 바꾸지 않는다."""
    if region.misapplied is not None or not any(t.result_id == region.active_result for t in region.takes) or not region.results:
        return region
    old, base = None, ""
    try:
        d = json.loads(read(f"{region.region_id}/region.json.bak").decode("utf-8"))
        if d["region_id"] == region.region_id and region.whole(str(d["active_result"])) is not None:
            old, base = d, str(d["active_result"])
            before = tuple({"voice_id": str(v["voice_id"]), "name": str(v.get("name") or ""), "color": str(v.get("color") or ""),
                            "sources": [[str(s["result_id"]), str(s["voice_id"])] for s in v.get("sources", ())],
                            "notes": sorted({str(o) for n in v["notes"] for o in n.get("origin_ids") or ()}), **_links(v)} for v in d["voices"])
    except Exception:  # noqa: BLE001 - 직전 저장본이 없거나 읽지 못하면 없는 것으로 본다
        old = None
    if old is None:
        used = {r for v in region.voices for r, _v in v.sources}
        base, before = next((r.result_id for r in reversed(region.results) if r.result_id in used), region.results[0].result_id), ()
        why = NO_BEFORE
    else:
        now = {n.id for v in region.voices for n in v.notes}
        locked = {str(v["voice_id"]) for v in old["voices"] if v.get("locked")}
        held = [str(n["id"]) for v in old["voices"] if str(v["voice_id"]) not in locked for n in v["notes"] if n.get("status") != "original" or n.get("state") == ST.CONFIRMED]
        swept = [k for k in (old.get("marks") or {}) if k.startswith(ST.GONE) and k not in region.marks]
        ver = _version(writer)
        why = UNKNOWN if not ver else NO_MARKS if ver < MARKING else REPLACED if swept or any(i not in now for i in held) else ""
    got = replace(region, misapplied=Misapplied(region.active_result, base, writer, why, before))
    own = {v.voice_id for v in region.voices if any(r == region.active_result for r, _v in v.sources)}  # 다시 채보한 성부. 직전 저장본이 없으면 재채보가 뺀 음표와 가릴 수 없다
    return got if any(before or it.voice_id not in own for it in items(got)) else replace(region, active_result=base)


def items(region: ST.HarmonyRegion) -> list[Item]:
    """작업본에 없는 자동 음표. 반영한 재채보 결과의 범위 안만 본다 (밖은 그 반영이 건드리지 않았다)."""
    m = region.misapplied
    take = region.result(m.take) if m is not None else None
    if take is None:
        return []
    have = {o for v in region.voices for n in v.notes for o in n.origin_ids}
    owner = {s: v for v in region.voices for s in v.sources}
    before = {tuple(s): v for v in m.before for s in v["sources"]}
    then = {i for v in m.before for i in v["notes"]}
    names = {v.voice_id for v in region.voices}
    full = take.start <= region.start + 0.011 and take.end >= region.end - 0.011
    used = {r for r, _v in owner} | {r for r, _v in before} | {m.base}
    out = []
    for r in (x for x in region.results if x.result_id in used):
        for av in r.voices:
            key = (r.result_id, av.voice_id)
            was = before.get(key)
            v = owner.get(key) or (region.voice(was["voice_id"]) if was is not None and was["voice_id"] in names else None)
            for n in av.notes:
                if n.id in have or ST.GONE + n.id in region.marks or (m.before and n.id not in then):
                    continue
                if not full and not (n.start >= take.start - E.EPS and n.end <= take.end + E.EPS):
                    continue
                clash = [k for k in (v.notes if v is not None else ()) if E._ov(n, k) > E.OVERLAP_LIMIT * min(n.duration, k.duration)]
                level, why = (SURE if not m.why else HOLD), WHY[m.why]
                if v is not None and any(s[0] == m.take for s in v.sources) and not m.before:
                    if clash:
                        continue  # 재채보한 음표가 그 자리를 대신한다
                    level, why = HOLD, "다시 채보한 성부의 이전 음표입니다. 다시 채보하면서 뺀 것일 수 있습니다."
                elif clash:
                    level, why = BLOCKED, "그 자리에 다른 음표가 있습니다."
                elif v is not None and v.locked:
                    level, why = BLOCKED, "잠긴 성부입니다. 잠금을 풀면 되돌릴 수 있습니다."
                out.append(Item(r.result_id, av.voice_id, n, v.voice_id if v is not None else "", v.name if v is not None else (was or {}).get("name") or av.name, level, why))
    return sorted(out, key=lambda x: (x.note.start, x.name, x.note.pitch))


def lost_regions(state) -> list[ST.HarmonyRegion]:
    return [] if state is None else [r for r in state.regions if r.misapplied is not None and items(r)]


def _relink(lyrics: LyricsState, links: dict[str, list[dict]], back: dict[str, str]) -> LyricsState:
    """되돌린 음표(자동 음표 id → 작업 음표 id)의 가사 연결을 다시 잇는다. 음절이 없어졌거나 다른 음표로 이어져 있으면 두지 않는다."""
    new = {}
    for sid, rows in links.items():
        now = {k.note_id: k for k in lyrics.alignment.links.get(sid, ())}
        ids = [back.get(x["origin"]) or x["note"] for x in rows]
        if sid not in lyrics.text.index or not set(now) <= set(ids) or not any(x["origin"] in back for x in rows):
            continue
        ks = [now.get(i) or NoteLink(i, x["confidence"], x["source"], x["confirmed"], x["role"]) for i, x in zip(ids, rows) if i in now or x["origin"] in back]
        new[sid] = ks if any(k.role != "approach" for k in ks) else [replace(k, role="") for k in ks]  # 주 음표를 고르지 않았으면 접근음만 남기지 않는다
    return replace(lyrics, alignment=lyrics.alignment.with_links(new)).with_history("되돌린 음표의 연결", f"{len(new)}음절") if new else lyrics


def restore(region: ST.HarmonyRegion, note_ids) -> ST.HarmonyRegion:
    """고른 음표와 그 음표에 이어 둔 가사 연결만 되돌린다. 있던 음표·가사·표시는 그대로다. 작업본의 바탕도 구간 전체의 결과로 되돌린다. 고르지 않은 것은 후보로 남는다."""
    m = region.misapplied
    if m is None:
        return region
    ids = set(note_ids)
    todo: dict[tuple[str, str], list[Item]] = {}
    for it in items(region):
        if it.ok and it.note.id in ids:
            todo.setdefault((it.result_id, it.source_voice), []).append(it)
    taken = {n.id for v in region.voices for n in v.notes}
    for (rid, av_id), its in todo.items():
        r = region.whole(rid)
        av = r.voice(av_id)
        notes = [ST.working_note(it.note) if it.note.id not in taken else ST.working_note(it.note).with_(id=ST.new_id()) for it in its]
        taken |= {n.id for n in notes}
        was = next((v for v in m.before if [rid, av_id] in v["sources"]), None)
        vid = next((it.voice_id for it in its), "")
        if vid:
            v = region.voice(vid)
        else:
            free = was is not None and all(v.voice_id != was["voice_id"] for v in region.voices)
            name = (was or {}).get("name") or av.name
            if any(v.name == name for v in region.voices):
                name = region.next_voice_name()
            v = ST.Voice(was["voice_id"] if free else ST.new_voice_id(), name, was["color"] if was else "")
            region = replace(region, voices=region.voices + (v,))
        f, c = E._arrays(region, v)
        nf, nc = np.full(region.frames, np.nan, np.float32), np.zeros(region.frames, np.float32)
        ST.paste(nf, region.start_frame, av.f0_hz, r.start_frame)
        ST.paste(nc, region.start_frame, av.confidence, r.start_frame)
        put = E._covered(region, notes) & ~np.isfinite(f)  # 지금 있는 궤적은 덮지 않는다
        src = v.sources if (rid, av_id) in v.sources else (*v.sources, (rid, av_id))
        links = _relink(v.lyrics, (was or {}).get("links") or {}, {it.note.id: n.id for it, n in zip(its, notes)})
        v = replace(v, notes=tuple(sorted([*v.notes, *notes], key=lambda n: (n.start, n.pitch, n.id))), sources=src, lyrics=links)
        region = region.with_voice(E._with_curve(region, v, np.where(put, nf, f), np.where(put, nc, c)))
    region = replace(region, active_result=m.base)
    return region if any(it.ok for it in items(region)) else replace(region, misapplied=None)


def dismiss(region: ST.HarmonyRegion) -> ST.HarmonyRegion:
    """남은 후보를 되돌리지 않기로 했다. 음표는 바꾸지 않고 바탕만 구간 전체의 결과로 되돌린다. 다시 묻지 않는다."""
    m = region.misapplied
    return region if m is None else replace(region, active_result=m.base, misapplied=None)
