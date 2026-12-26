"""저장된 사본에서 사용자가 고친 화음 음표와 가사 연결을 되찾는다 (v0.7.5.2). Qt 비의존.

v0.7.5.1의 되돌리기(take_recovery)는 자동 음표만 돌려준다. 구버전이 '구간 전체 교체'로 지운 고친 음표·넣은 음표·확정한 연결은 여기서 사본과 견줘 되찾는다.

사본을 찾는 자리 (읽기만 한다):
    analysis/harmony/region_XXX/region.json.bak        바로 앞의 저장본
    backup/<시각>-…/region_XXX/region.json, .bak       v0.7.5.1이 옮기기 전에, 이 버전이 구버전의 저장본을 바꾸기 전에 남긴 것
    backup/<시각>-before-edit-recovery/region_XXX/     되찾기 직전의 작업본(region.json)과 그때 쓴 사본(source.json)

- 시각만 보고 고르지 않는다. 구간 id·범위·분석 결과·성부 id가 지금 작업본과 이어지고 자동 음표의 값까지 같아야 이 구간의 사본으로 본다
- '사라졌다'고 말하는 것은 사본 바로 다음의 저장본이 재채보 결과를 구간 전체에 반영한 것이고, 거기서 편집이 통째로 빠졌을 때만이다. 나머지는 보류한다
- 음표는 id와 자동 음표 id로 잇는다. 하나가 여럿이 되었거나 여럿이 하나가 된 것은 보류한다
- 사본 뒤에 고치거나 지운 것, 새로 이은 음절, 잠근 성부, 다른 성부의 음표는 바꾸지 않는다
- 찾은 것을 되돌리기 직전에 지금 작업본과 쓴 사본을 backup/에 따로 남긴다. 남기지 못하면 되돌리지 않는다
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path

import numpy as np

from amp.core.errors import ProjectFormatError, StorageError
from amp.core.fileio import atomic_write_bytes, long_path, storage_error
from amp.core.model import Note
from amp.core.protect import Span
from amp.engine.harmony import edits as E
from amp.engine.harmony import state as ST
from amp.lyrics.model import LyricsState, NoteLink
from amp.project import schema
from amp.project import take_recovery as TR

SURE, HOLD, BLOCKED, KEPT = TR.SURE, TR.HOLD, TR.BLOCKED, "kept"
LEVELS = {**TR.LEVELS, KEPT: "지금 것 유지"}
EDITED, ADDED, MARKED, MOVED, AUTO, LINK, DELETED, LYRICS, SPAN = "edited", "added", "marked", "moved", "auto", "link", "deleted", "lyrics", "span"
KINDS = {EDITED: "고친 음표", ADDED: "넣은 음표", MARKED: "표시한 음표", MOVED: "성부가 바뀐 음표", AUTO: "자동 음표", LINK: "가사 연결·표시", DELETED: "지운 음표", LYRICS: "가사·발음", SPAN: "보호 구간"}
OK, FOREIGN, BROKEN = "ok", "foreign", "broken"
COPY_STATES = {OK: "이 구간의 사본", FOREIGN: "다른 곡이나 구간의 사본", BROKEN: "읽지 못한 사본"}
FOLDER = "before-edit-recovery"
UPGRADE = "before-harmony-save"
SOURCE = "source.json"
FROM = (0, 7, 5, 2)  # 이 버전부터 저장하기 전에 구버전의 사본을 남긴다

W_WIPED = "구버전이 재채보 결과로 구간 전체를 바꾸면서 편집을 함께 지웠습니다. 그 직전에 직접 지운 것이 있으면 빼세요."
W_KEPT_MODE = "구버전이 재채보 결과를 반영한 뒤 없어졌지만 다른 편집은 남아 있습니다. 직접 바꿨을 수 있습니다."
W_LATER = "구버전이 반영한 뒤에도 그대로 있던 것입니다. 그 뒤에 직접 바꿨을 수 있습니다."
W_UNKNOWN = "저장본과 지금이 다릅니다. 직접 바꾼 것인지 알 수 없으니 견줘 보고 고르세요."
W_DECIDED = "저장본에는 있고 지금은 없는 자동 음표입니다. 이전 버전에서 되돌리지 않기로 했거나 직접 지웠을 수 있습니다."
W_SPLIT = "나누거나 합친 음표라 지금 음표와 하나씩 짝지을 수 없습니다. 고르면 저장본의 모양으로 바꿉니다."
W_NO_ORIGIN = "이 음표가 온 분석 결과가 없어 출처를 확인하지 못했습니다."
W_NEW_LINK = "이 음표의 음절을 지금 다른 음표에 새로 이어 두었습니다. 음표를 되돌려도 새 연결은 그대로 둡니다."
W_CLASH = "그 자리에 지금 다른 음표가 있습니다."
W_LOCKED = "잠긴 성부입니다. 잠금을 풀면 되돌릴 수 있습니다."
W_EDITED = "저장본 뒤에 다시 고친 음표입니다. 지금 것을 지킵니다."
W_ERASED = "저장본 뒤에 직접 지운 음표입니다. 되돌리지 않습니다."
W_BACK = "저장본에서는 직접 지운 음표인데 지금 자동 음표로 다시 있습니다. 고르면 다시 지웁니다."
W_MARK = "직접 지웠다는 표시만 되돌립니다. 음표는 바뀌지 않고, 다시 분석해도 이 음표를 도로 넣지 않습니다."
W_VOICE = "구버전이 이 성부를 없애면서 함께 빠졌습니다."


# --- 사본 -----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Copy:
    """찾은 사본 하나."""

    path: Path
    where: str  # 화면에 보일 자리
    saved: float  # 파일에 적힌 시각 (고르는 근거로는 쓰지 않는다)
    digest: str
    state: str
    why: str = ""
    region: ST.HarmonyRegion | None = None
    after: ST.HarmonyRegion | None = None  # 바로 다음 저장본이 재채보 결과를 구간 전체에 반영한 것이면 그것

    @property
    def generation(self) -> int:
        g = self.region.protect_file[1] if self.region is not None else None
        return -1 if g is None else g


def _parse(data: bytes, now: ST.HarmonyRegion) -> tuple[str, str, ST.HarmonyRegion | None]:
    """(상태, 이유, 구간). 분석 결과는 지금 구간의 것을 쓴다. 사본의 id가 가리키는 자동 음표와 값이 다르면 다른 곡의 것으로 본다."""
    from amp.project import harmony_io as HIO

    try:
        d, _ = schema.migrate(schema.HARMONY_REGION, json.loads(data.decode("utf-8")))
        rid, a, b = str(d["region_id"]), float(d["start"]), float(d["end"])
        own = {str(v["voice_id"]) for v in d["voices"]}
        used = {str(s["result_id"]) for v in d["voices"] for s in v.get("sources", ())} | {str(x) for x in d.get("results", ())}
    except Exception as e:  # noqa: BLE001 - 읽지 못하는 사본은 쓰지 않는다
        return BROKEN, f"내용을 읽지 못했습니다 ({type(e).__name__})", None
    if rid != now.region_id:
        return FOREIGN, "구간 번호가 다릅니다", None
    if abs(a - now.start) > 0.011 or abs(b - now.end) > 0.011:
        return FOREIGN, "구간의 시각이 다릅니다", None
    results = (*now.results, *now.takes)
    if not used & {r.result_id for r in results} and not own & {v.voice_id for v in now.voices}:
        return FOREIGN, "이 구간의 분석 결과·성부와 이어지지 않습니다", None
    auto = {n.id: n for r in results for v in r.voices for n in v.notes}
    try:
        warnings: list[str] = []
        voices = HIO.voices_from(d, results, warnings)
        for v in d["voices"]:
            for n in v["notes"]:
                src = auto.get(str((n.get("origin_ids") or [""])[0])) if n.get("status") == "original" else None
                if src is not None and (abs(src.start - float(n["start"])) > 2e-3 or abs(src.end - float(n["end"])) > 2e-3 or src.pitch != int(n["pitch"])):
                    return FOREIGN, "번호가 같은 자동 음표와 값이 다릅니다", None
        marks = {str(k): str(m) for k, m in (d.get("marks") or {}).items() if m in ST.MARKS}
        kept = d.get("protect") if isinstance(d.get("protect"), dict) else None
        gen = kept.get("generation") if kept is not None else None
        from amp.core import protect as PT

        region = ST.HarmonyRegion(rid, str(d.get("name") or rid), a, b, voices, now.results, str(d.get("active_result") or ""), marks, (), PT.from_dict(kept or {}, warnings),
                                  (kept is not None, gen if isinstance(gen, int) else None), takes=now.takes)
    except Exception as e:  # noqa: BLE001
        return BROKEN, f"내용이 온전하지 않습니다 ({type(e).__name__})", None
    return OK, "", region


def _read(path: Path) -> bytes | None:
    try:
        with open(long_path(path), "rb") as f:
            return f.read()
    except OSError:
        return None


def _misapplied(r: ST.HarmonyRegion | None) -> bool:
    return r is not None and any(t.result_id == r.active_result for t in r.takes)


def scan(harmony: Path, backup: Path, now: ST.HarmonyRegion) -> list[Copy]:
    """이 구간의 사본. 쓸 수 있는 것, 다른 곡의 것, 깨진 것을 모두 돌려준다. 내용이 같은 사본은 하나만 남긴다."""
    rid = now.region_id
    spots = [(harmony / rid, "바로 앞의 저장본", ("region.json.bak",))]
    if backup.is_dir():
        spots += [(d / rid, f"{backup.name}/{d.name}", ("region.json.bak", SOURCE, "region.json")) for d in sorted(backup.iterdir()) if (d / rid).is_dir()]
    out: dict[str, Copy] = {}
    for d, where, names in spots:
        nxt = _read(d / "region.json")
        after = _parse(nxt, now)[2] if nxt is not None else None
        for name in names:
            p = d / name
            data = _read(p)
            if data is None:
                continue
            state, why, r = _parse(data, now)
            dig = hashlib.sha256(data).hexdigest()
            c = Copy(p, where, p.stat().st_mtime, dig, state, why, r, after if name != "region.json" and _misapplied(after) and not _misapplied(r) else None)
            old = out.get(dig)
            if old is None or old.after is None and c.after is not None:
                out[dig] = c
    return list(out.values())


# --- 견주기 -----------------------------------------------------------------------------


Placed = tuple[str, Note]  # (성부 id, 음표)


@dataclass(frozen=True, eq=False)
class Item:
    """되돌릴 것 하나. was를 넣고 now를 뺀다."""

    key: str
    kind: str
    level: str
    why: str
    voice_id: str  # 사본에서의 성부
    name: str
    start: float
    was: tuple[Placed, ...] = ()
    now: tuple[Placed, ...] = ()
    auto: tuple[Note, ...] = ()  # 최초 자동 분석의 음표
    gone: tuple[str, ...] = ()  # '직접 지웠다'고 다시 표시할 자동 음표
    links: tuple[str, ...] = ()  # 사본에서 이어 두었던 음절의 글자
    span: Span | None = None

    @property
    def ok(self) -> bool:
        return self.level in (SURE, HOLD)


def _links_of(v: ST.Voice) -> dict[str, list[str]]:
    """음표 id → 이어진 음절."""
    out: dict[str, list[str]] = {}
    for sid, ks in v.lyrics.alignment.links.items():
        if sid in v.lyrics.text.index:
            for k in ks:
                out.setdefault(k.note_id, []).append(sid)
    return out


def _voice_map(now: ST.HarmonyRegion, old: ST.HarmonyRegion) -> dict[str, str]:
    """사본의 성부 id → 지금 성부 id. id가 같거나, 같은 자동 성부에서 온 것이 하나뿐일 때만 잇는다."""
    here = {v.voice_id for v in now.voices}
    out = {v.voice_id: v.voice_id for v in old.voices if v.voice_id in here}
    for v in old.voices:
        if v.voice_id not in out:
            c = [w.voice_id for w in now.voices if w.voice_id not in out.values() and set(w.sources) & set(v.sources)]
            if len(c) == 1:
                out[v.voice_id] = c[0]
    return out


def _user_made(r: ST.HarmonyRegion, v: ST.Voice, n: Note) -> bool:
    return r.note_status(v, n) != "original" or r.marks.get(n.id) in ST.MARKS


def _value(n: Note) -> tuple:
    return round(n.start, 6), round(n.end, 6), n.pitch


class _Groups:
    """음표를 잇는 묶음 (서로소 집합)."""

    def __init__(self) -> None:
        self.up: dict = {}

    def find(self, x):
        self.up.setdefault(x, x)
        while self.up[x] != x:
            self.up[x] = x = self.up[self.up[x]]
        return x

    def join(self, a, b) -> None:
        self.up[self.find(a)] = self.find(b)


def _wiped(copy: Copy, take: ST.HarmonyRegion) -> bool:
    """구버전이 편집을 통째로 지웠는가: 잠기지 않은 성부의 편집이 다음 저장본에 하나도 남지 않았다."""
    old = copy.region
    left = {n.id for v in take.voices for n in v.notes}
    held = [n.id for v in old.voices if not v.locked for n in v.notes if _user_made(old, v, n)]
    return bool(held) and not any(i in left for i in held)


def compare(now: ST.HarmonyRegion, copy: Copy) -> list[Item]:
    """지금 작업본과 사본의 차이 가운데 되돌릴 수 있거나 알려야 할 것. 아무것도 바꾸지 않는다."""
    old, after = copy.region, copy.after
    if old is None:
        return []
    N = {n.id: (v, n) for v in now.voices for n in v.notes}
    W = {n.id: (v, n) for v in old.voices for n in v.notes}
    A = {n.id: (v, n) for v in after.voices for n in v.notes} if after is not None else {}
    vmap = _voice_map(now, old)
    auto = {n.id: n for r in (*now.results, *now.takes) for v in r.voices for n in v.notes}
    wiped = after is not None and _wiped(copy, after)
    swept = after is not None and any(k.startswith(ST.GONE) and k not in after.marks for k in old.marks)
    new_links, old_links, after_links = ({v.voice_id: _links_of(v) for v in r.voices} if r is not None else {} for r in (now, old, after))
    voices = {v.voice_id: v for v in now.voices}
    gone_now = {k[len(ST.GONE):] for k in now.marks if k.startswith(ST.GONE)}
    gone_then = {k[len(ST.GONE):] for k in old.marks if k.startswith(ST.GONE)}

    g = _Groups()
    first: dict[str, tuple] = {}
    for side, at in (("w", W), ("n", N)):
        for i, (_v, n) in at.items():
            g.find((side, i))
            for o in n.origin_ids:
                g.join((side, i), first.setdefault(o, (side, i)))
            if side == "n" and i in W:
                g.join(("n", i), ("w", i))

    def same(i: str) -> bool:
        """사본의 음표가 지금도 같은 성부에 같은 값으로 있다."""
        return i in W and i in N and vmap.get(W[i][0].voice_id) == N[i][0].voice_id and _value(W[i][1]) == _value(N[i][1])

    def untouched(i: str) -> bool:
        return not _user_made(now, *N[i])

    def groups() -> list[tuple[list[str], list[str]]]:
        out: dict = {}
        for side, at in ((0, W), (1, N)):
            for i in at:
                out.setdefault(g.find(("wn"[side], i)), ([], []))[side].append(i)
        return [(sorted(a, key=lambda i: W[i][1].start), sorted(b, key=lambda i: N[i][1].start)) for a, b in out.values()]

    def settled(ws, ns) -> bool:
        """이 묶음은 사본과 지금이 같다."""
        return len(ws) == len(ns) and (all(map(same, ws)) or sorted((vmap.get(W[i][0].voice_id), *_value(W[i][1])) for i in ws) == sorted((N[i][0].voice_id, *_value(N[i][1])) for i in ns))

    # 되돌릴 자리에 다른 묶음의 자동 음표가 있으면 함께 다룬다 (사본에서는 없앤 음표일 때)
    while True:
        gs, joined = groups(), False
        removable = {i for ws, ns in gs if ns and all(map(untouched, ns)) and not settled(ws, ns) and (ws or any(o in gone_then for i in ns for o in N[i][1].origin_ids)) for i in ns}
        for ws, ns in gs:
            if not ws or settled(ws, ns) or not all(map(untouched, ns)):
                continue
            for i in ws:
                tv = voices.get(vmap.get(W[i][0].voice_id, ""))
                for k in tv.notes if tv is not None else ():
                    if k.id not in ns and k.id in removable and not same(k.id) and _clash(W[i][1], k):
                        g.join(("w", i), ("n", k.id))
                        joined = True
        if not joined:
            break

    out: list[Item] = []
    texts = lambda v, sids: tuple(v.lyrics.text.syllable(s).text for s in sids)  # noqa: E731

    def proof(ws, edited: bool) -> tuple[str, str]:
        """(수준, 이유): 구버전이 지웠다는 근거가 있는가."""
        if after is None:
            return HOLD, W_UNKNOWN if edited or now.misapplied is None else TR.WHY[now.misapplied.why]
        if all(i in A and _value(A[i][1]) == _value(W[i][1]) and A[i][0].voice_id == W[i][0].voice_id for i in ws):
            return HOLD, W_LATER
        if edited:
            return (SURE, W_WIPED) if wiped else (HOLD, W_KEPT_MODE)
        m = now.misapplied
        return (HOLD, W_DECIDED) if m is None else (HOLD if m.why else SURE, TR.WHY[m.why])

    for ws, ns in groups():
        w, n = [(W[i][0].voice_id, W[i][1]) for i in ws], [(N[i][0].voice_id, N[i][1]) for i in ns]
        origins = tuple(dict.fromkeys(o for _v, x in (*w, *n) for o in x.origin_ids))
        autos = tuple(auto[o] for o in origins if o in auto)
        if not ws:  # 지금만 있는 음표
            dead = tuple(o for o in origins if o in gone_then)
            if dead and all(map(untouched, ns)):
                v = N[ns[0]][0]
                level, why = (BLOCKED, W_LOCKED) if v.locked else (HOLD, W_BACK)
                out.append(Item("del:" + dead[0], DELETED, level, why, v.voice_id, v.name, n[0][1].start, (), tuple(n), autos, dead))
            continue
        v, a = W[ws[0]]
        sids = [s for i in ws for s in old_links[W[i][0].voice_id].get(i, ())]
        said = tuple(t for i in ws for t in texts(W[i][0], old_links[W[i][0].voice_id].get(i, ())))
        base = dict(voice_id=v.voice_id, name=v.name, start=a.start, was=tuple(w), now=tuple(n), auto=autos, links=said)
        edited = any(_user_made(old, *W[i]) for i in ws)
        if settled(ws, ns):  # 음표는 같다. 끊긴 연결과 빠진 표시만 본다
            pairs = [(i, i if i in ns else next(k for k in ns if _value(N[k][1]) == _value(W[i][1]) and N[k][0].voice_id == vmap[W[i][0].voice_id])) for i in ws]
            cut, taken, marks = [], [], []
            for i, k in pairs:
                nv = N[k][0]
                for s in old_links[W[i][0].voice_id].get(i, ()):
                    if s in new_links[nv.voice_id].get(k, ()) or s not in nv.lyrics.text.index:
                        continue
                    (taken if _relinked(nv, s, {y for _x, y in pairs}) else cut).append((i, s))
                if old.marks.get(i) in ST.MARKS and k not in now.marks:
                    marks.append(i)
            if not cut and not marks:
                continue
            lost = after is not None and all(s not in after_links.get(W[i][0].voice_id, {}).get(i, ()) for i, s in cut) and all(i not in after.marks for i in marks)
            level, why = (SURE, W_WIPED) if lost and wiped else (HOLD, W_UNKNOWN)
            if any(N[k][0].locked for _i, k in pairs):
                level, why = BLOCKED, W_LOCKED
            out.append(Item("link:" + ws[0], LINK, level, why, **{**base, "links": tuple(t for i, s in cut for t in texts(W[i][0], [s]))}))
            continue
        if not all(map(untouched, ns)):  # 사본 뒤에 고친 것이 있다
            if edited:
                out.append(Item("note:" + ws[0], EDITED, KEPT, W_EDITED, **base))
            continue
        if not ns and any(o in gone_now for o in origins):
            if edited:
                out.append(Item("note:" + ws[0], EDITED, KEPT, W_ERASED, **base))
            continue
        kind = (ADDED if all(not x.origin_ids for _v, x in w) else EDITED if any(old.note_status(*W[i]) != "original" for i in ws) else MARKED) if edited else MOVED if ns else AUTO
        level, why = proof(ws, edited or bool(ns))
        if len(ws) > 1 or len(ns) > 1:
            level, why = HOLD, W_SPLIT
        if level == SURE and any(o not in auto for o in origins):
            level, why = HOLD, W_NO_ORIGIN
        tv = [voices.get(vmap.get(vid, "")) for vid, _x in w]
        if level == SURE and any(t is not None and s in t.lyrics.text.index and _relinked(t, s, set(ns) | set(ws)) for t in tv for s in sids):
            level, why = HOLD, W_NEW_LINK
        if any(t is not None and t.locked for t in tv) or any(N[i][0].locked for i in ns):
            level, why = BLOCKED, W_LOCKED
        elif any(k.id not in ns and not same(k.id) and _clash(x, k) for t, (_v, x) in zip(tv, w) if t is not None for k in t.notes):
            level, why = BLOCKED, W_CLASH
        back = {o for _v, x in w for o in x.origin_ids}
        out.append(Item("note:" + ws[0], kind, level, why, gone=tuple(o for o in origins if o not in back and o in gone_then), **base))

    have = {o for _v, x in N.values() for o in x.origin_ids}
    owner = {(rid, av.voice_id): r for r in (*now.results, *now.takes) for rid in [r.result_id] for av in r.voices}
    where = {x.id: (key, x) for key, r in owner.items() for x in r.voice(key[1]).notes}
    for o in sorted(gone_then - gone_now - have, key=lambda o: (auto[o].start if o in auto else 0.0, o)):
        if o in auto:
            v = next((v for v in old.voices if where[o][0] in v.sources), None)
            out.append(Item("mark:" + o, DELETED, SURE if swept and ST.GONE + o not in after.marks else HOLD, W_MARK, v.voice_id if v else "", v.name if v else "", auto[o].start, auto=(auto[o],), gone=(o,)))

    for v in old.voices:
        nv, av = voices.get(vmap.get(v.voice_id, "")), next((x for x in after.voices if x.voice_id == v.voice_id), None) if after is not None else None
        if not v.lyrics.text.is_empty and (nv is None or nv.lyrics.text.is_empty):
            lost = after is not None and (av is None or av.lyrics.text.is_empty)
            level, why = (SURE, W_VOICE) if lost else (HOLD, W_UNKNOWN)
        elif nv is not None and _lost_words(v.lyrics, nv.lyrics):
            lost = av is not None and set(_lost_words(v.lyrics, av.lyrics)) >= set(_lost_words(v.lyrics, nv.lyrics))
            level, why = (SURE, W_WIPED) if lost and wiped else (HOLD, W_UNKNOWN)
        else:
            continue
        if nv is not None and nv.locked:
            level, why = BLOCKED, W_LOCKED
        out.append(Item("lyrics:" + v.voice_id, LYRICS, level, why, v.voice_id, v.name, now.start, links=tuple(s.text for s in v.lyrics.text.syllables)))
    if after is not None:  # 성부가 없어지면서 그 성부의 보호 구간도 빠졌다. 성부가 없으면 protect_recovery는 되돌리지 못하므로 여기서 성부와 함께 되돌린다
        alive = {v.voice_id for v in after.voices}
        for s in old.protect.spans:
            dead = [i for i in s.voice_ids if i not in alive]
            here, then = now.protect.get(s.span_id), after.protect.get(s.span_id)
            if not dead or (here is not None and all(vmap.get(i, i) in here.voice_ids for i in dead)) or (then is not None and here is None):
                continue
            v = old.voice(dead[0])
            out.append(Item("span:" + s.span_id, SPAN, SURE, W_VOICE, v.voice_id, v.name, s.start, span=s))
    return sorted(out, key=lambda x: (x.start, x.name, x.key))


def _clash(a: Note, b: Note) -> bool:
    return E._ov(a, b) > E.OVERLAP_LIMIT * min(a.duration, b.duration)


def _relinked(v: ST.Voice, sid: str, own: set[str]) -> bool:
    """이 음절을 사용자가 다른 음표에 이어 두었는가. 재분석이 저절로 옮긴 연결(remapped)은 치지 않는다."""
    return any(k.note_id not in own and (k.confirmed or k.source != "remapped") for k in v.lyrics.alignment.links.get(sid, ()))


def _lost_words(old: LyricsState, now: LyricsState) -> list[str]:
    """음절은 그대로인데 사용자가 정한 발음이 빠진 음절."""
    if now.text.is_empty:
        return []
    return [s for s, p in old.pronunciation.items() if p.user_edited and s in now.text.index and s in old.text.index and now.text.syllable(s).text == old.text.syllable(s).text
            and not (now.pronunciation.get(s) is not None and now.pronunciation[s].user_edited)]


# --- 되돌리기 ---------------------------------------------------------------------------


def apply(now: ST.HarmonyRegion, copy: Copy, keys: Iterable[str]) -> ST.HarmonyRegion:
    """고른 것만 되돌린 구간. 다른 음표·가사·표시·보호 구간은 그대로다. 되돌릴 수 없는 것은 골라도 건너뛴다."""
    keys, old = set(keys), copy.region
    its = [it for it in compare(now, copy) if it.ok and it.key in keys]
    if not its:
        return now
    vmap, region = _voice_map(now, old), now
    voices = {v.voice_id: v for v in now.voices}
    order = [v.voice_id for v in now.voices]

    def home(vid: str) -> str:
        """되돌릴 성부. 없어졌으면 사본의 이름·색·설정으로 다시 만든다."""
        if vid not in vmap:
            ov = old.voice(vid)
            name = ov.name if all(v.name != ov.name for v in voices.values()) else replace(now, voices=tuple(voices.values())).next_voice_name()
            nid = vid if vid not in voices else ST.new_voice_id()
            voices[nid] = replace(ov, voice_id=nid, name=name, notes=(), curve=None, curve_edited=True, lyrics=LyricsState())
            order.append(nid)
            vmap[vid] = nid
        return vmap[vid]

    out_ids = {n.id for it in its if it.kind != LINK for _v, n in it.now}
    renamed: dict[str, str] = {}  # 사본의 음표 id → 작업본의 id. 값은 같고 id만 다른 음표에 연결을 되돌릴 때 달라진다
    moved: dict[str, str] = {}  # 뺀 음표 id → 대신 넣은 음표 id (하나씩 짝지은 것만)
    cover: dict[str, tuple[list[Note], list[Note]]] = {}
    marks: dict[str, str | None] = {}
    for it in its:
        marks |= {ST.GONE + o: ST.EXCLUDED for o in it.gone}
        if it.kind == LINK:
            for (_vid, w) in it.was:
                k = next((n for _v, n in it.now if n.id == w.id), None) or next(n for _v, n in it.now if _value(n) == _value(w))
                renamed[w.id] = k.id
                if old.marks.get(w.id) in ST.MARKS and k.id not in now.marks:
                    marks[k.id] = old.marks[w.id]
            continue
        for vid, n in it.now:
            v = voices[vid]
            voices[vid] = replace(v, notes=tuple(x for x in v.notes if x.id != n.id))
            cover.setdefault(vid, ([], []))[1].append(n)
        for vid, w in it.was:  # id가 같은 음표는 언제나 한 묶음이라, 여기서 넣는 id는 비어 있다 (check가 확인한다)
            t = home(vid)
            renamed[w.id] = w.id
            v = voices[t]
            src = tuple(s for s in old.voice(vid).sources if s not in v.sources and any(o in {x.id for x in _auto_notes(now, s)} for o in w.origin_ids))
            voices[t] = replace(v, notes=tuple(sorted((*v.notes, w), key=lambda x: (x.start, x.pitch, x.id))), sources=v.sources + src)
            cover.setdefault(t, ([], []))[0].append(w)
            if old.marks.get(w.id) in ST.MARKS:
                marks[w.id] = old.marks[w.id]
        if len(it.was) == len(it.now) == 1:
            moved[it.now[0][1].id] = it.was[0][1].id
        marks |= {i: None for i in (n.id for _v, n in it.now) if i in now.marks and i not in renamed.values()}

    for it in its:
        if it.kind == LYRICS:
            t = home(it.voice_id)
            voices[t] = replace(voices[t], lyrics=_words(old.voice(it.voice_id).lyrics, voices[t].lyrics))
        elif it.kind == SPAN:
            ids = tuple(home(i) if old.index(i) >= 0 else i for i in it.span.voice_ids)
            here = region.protect.get(it.span.span_id)
            region = replace(region, protect=region.protect.put(replace(here, voice_ids=tuple(dict.fromkeys((*here.voice_ids, *ids)))) if here is not None else replace(it.span, voice_ids=ids)))
            if region.lost is not None:  # 보호 구간 복구 창에 두 번 나오지 않게 한다
                left = [x for x in region.lost.entry.get("spans", ()) if x.get("id") != it.span.span_id]
                region = replace(region, lost=replace(region.lost, entry={**region.lost.entry, "spans": left}) if left else None)
    words = {it.voice_id for it in its if it.kind == LYRICS}
    for ov in old.voices:
        if ov.voice_id in vmap and vmap[ov.voice_id] in voices:
            v = voices[vmap[ov.voice_id]]
            voices[v.voice_id] = _with_links(v, ov, renamed, moved, out_ids, ov.voice_id in words)
    for t, (put, cut) in cover.items():
        ov = next((v for v in old.voices if vmap.get(v.voice_id) == t), None)
        voices[t] = _curve(now, voices[t], ov, put, cut)
    region = replace(region, voices=tuple(voices[i] for i in order)).with_marks(marks)
    m = region.misapplied
    if m is not None:
        region = replace(region, active_result=m.base)
        region = region if any(x.ok for x in TR.items(region)) else replace(region, misapplied=None)
    check(region)
    return region


def _auto_notes(r: ST.HarmonyRegion, source: tuple[str, str]) -> tuple[Note, ...]:
    res = r.result(source[0])
    v = res.voice(source[1]) if res is not None else None
    return v.notes if v is not None else ()


def _words(old: LyricsState, now: LyricsState) -> LyricsState:
    """가사 전체(지금 비어 있을 때) 또는 빠진 발음만 되돌린다. 음표 연결은 _with_links가 잇는다."""
    if now.text.is_empty:
        return replace(old, alignment=replace(old.alignment, links={}, melisma={})).with_history("저장본의 가사 되돌리기", f"{len(old.text.syllables)}음절")
    lost = _lost_words(old, now)
    return replace(now, pronunciation={**now.pronunciation, **{s: old.pronunciation[s] for s in lost}}, pron_dictionary=now.pron_dictionary or old.pron_dictionary).with_history(
        "저장본의 발음 되돌리기", f"{len(lost)}음절")


def _with_links(v: ST.Voice, ov: ST.Voice, renamed: dict[str, str], moved: dict[str, str], removed: set[str], whole: bool) -> ST.Voice:
    """되돌린 음표에 이어 두었던 음절을 다시 잇는다. 음절이 없어졌거나 다른 음표에 새로 이어져 있으면 두지 않는다. whole: 가사째 되돌렸다."""
    here, al = {n.id for n in v.notes}, v.lyrics.alignment
    new: dict[str, list[NoteLink]] = {}
    for sid, ks in al.links.items():  # 자동 음표를 고친 음표로 바꾸면 그 음표의 연결은 따라간다
        kept = [replace(k, note_id=moved.get(k.note_id, k.note_id)) for k in ks if k.note_id not in removed or k.note_id in moved or k.note_id in here]
        if [k.note_id for k in kept] != [k.note_id for k in ks]:
            new[sid] = kept
    n = 0
    for sid, ks in ov.lyrics.alignment.links.items():
        if sid not in v.lyrics.text.index or sid not in ov.lyrics.text.index or v.lyrics.text.syllable(sid).text != ov.lyrics.text.syllable(sid).text:
            continue
        ids = [renamed.get(k.note_id, k.note_id) for k in ks]
        back = [k.note_id in renamed or whole for k in ks]
        cur = {k.note_id: k for k in (new[sid] if sid in new else al.links.get(sid, ()))}
        if not any(back) or any(k.note_id not in ids and (k.confirmed or k.source != "remapped") for k in cur.values()):
            continue
        rows = [replace(k, note_id=i) if b else cur[i] for k, i, b in zip(ks, ids, back) if i in here and (b or i in cur)]
        if rows and all(k.role == "approach" for k in rows):  # 주 음표를 고르지 않았으면 접근음만 남기지 않는다
            rows = [replace(k, role="") for k in rows]
        if rows and rows != list(al.links.get(sid, ())):
            new[sid] = rows
            n += 1
    mel = {}
    for sid, d in ov.lyrics.alignment.melisma.items():
        cur = al.melisma.get(sid)
        ids = tuple(renamed.get(i, i) for i in d.note_ids)
        if sid in v.lyrics.text.index and (cur is None and whole or cur is not None and cur.needs_review and cur != d and any(i in renamed for i in d.note_ids)) and set(ids) <= here:
            mel[sid] = replace(d, note_ids=ids)
    if not new and not mel:
        return v
    ly = replace(v.lyrics, alignment=al.with_links(new).with_melisma(mel))
    return replace(v, lyrics=ly.with_history("저장본의 음표 연결 되돌리기", f"{n}음절") if n else ly)


def _curve(region: ST.HarmonyRegion, v: ST.Voice, ov: ST.Voice | None, put: list[Note], cut: list[Note]) -> ST.Voice:
    """되돌린 음표 자리의 피치 궤적. 지금 있는 궤적은 덮지 않는다 (바꾼 음표의 자리는 빼고)."""
    if ov is None or ov.curve is None:
        return v
    f, c = E._arrays(region, v)
    of, oc = E._arrays(region, ov)
    take = E._covered(region, put) & np.isfinite(of) & (~np.isfinite(f) | E._covered(region, cut))
    if {_value(n) for n in ov.notes} <= {_value(n) for n in v.notes}:  # 성부의 음표가 모두 돌아왔으면 음표 밖의 빈 자리도 채운다
        take |= np.isfinite(of) & ~np.isfinite(f)
    take &= ~(np.isfinite(f) & (f == of))
    return E._with_curve(region, v, np.where(take, of, f), np.where(take, oc, c)) if take.any() or v.curve is None else v


def check(region: ST.HarmonyRegion) -> None:
    """음표 id가 겹치지 않고, 되돌린 뒤의 연결·보호 구간이 있는 것만 가리키는지 본다."""
    ids = [n.id for v in region.voices for n in v.notes]
    if len(set(ids)) != len(ids):
        raise ProjectFormatError("되돌린 뒤 음표 번호가 겹쳐 반영하지 않았습니다.")
    vids = {v.voice_id for v in region.voices}
    if len(vids) != len(region.voices):
        raise ProjectFormatError("되돌린 뒤 성부 번호가 겹쳐 반영하지 않았습니다.")


def settle(region: ST.HarmonyRegion, copies: Iterable[Copy]) -> ST.HarmonyRegion:
    """남은 것을 되돌리지 않기로 했다. 이 사본들로는 다시 묻지 않는다 (메뉴에서는 언제나 볼 수 있다)."""
    return replace(TR.dismiss(region), settled=tuple(dict.fromkeys((*region.settled, *(c.digest for c in copies)))))


# --- 고르기 ------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Offer:
    """구간 하나에 내놓을 것."""

    region: ST.HarmonyRegion  # 견준 작업본. 그 뒤에 바뀌었으면 다시 견준다
    copies: list[tuple[Copy, list[Item]]] = field(default_factory=list)  # 쓸 수 있는 사본. 앞이 낫다
    unusable: list[Copy] = field(default_factory=list)

    @property
    def asks(self) -> bool:
        """열 때 물을 일이 있다: 구버전이 지운 근거가 있고 아직 정하지 않았다."""
        return any(it.level == SURE for c, its in self.copies if c.digest not in self.region.settled for it in its) or bool(TR.items(self.region))


def offer(harmony: Path, backup: Path, now: ST.HarmonyRegion) -> Offer:
    found = scan(harmony, backup, now)
    good = [(c, compare(now, c)) for c in found if c.state == OK]
    good = [(c, its) for c, its in good if any(it.ok for it in its)]

    def rank(x):
        c, its = x
        n = sum(it.level == SURE for it in its)
        return n > 0, sum(it.level == SURE and it.kind != AUTO for it in its), n, c.after is not None, c.generation, c.saved

    return Offer(now, sorted(good, key=rank, reverse=True), [c for c in found if c.state != OK])


# --- 사본 남기기 ----------------------------------------------------------------------------


def _new_folder(backup: Path, label: str) -> Path:
    d = backup / f"{datetime.now():%Y%m%d-%H%M%S}-{label}"
    n = 1
    while d.exists():
        n += 1
        d = d.with_name(f"{d.name.split('_')[0]}_{n}")
    return d


def _put(path: Path, data: bytes) -> None:
    atomic_write_bytes(path, data)
    if _read(path) != data:
        raise StorageError(f"다시 읽은 사본이 다릅니다: {path}")


def keep(backup: Path, region: ST.HarmonyRegion, copy: Copy | None) -> Path:
    """되돌리기 직전의 작업본과 쓴 사본을 backup/에 따로 남긴다. 원래 사본은 건드리지 않는다. 남기지 못하면 StorageError."""
    from amp.project import harmony_io as HIO

    data = None
    if copy is not None:
        data = _read(copy.path)
        if data is None or hashlib.sha256(data).hexdigest() != copy.digest:
            raise StorageError(f"견준 뒤 저장본이 바뀌었거나 없어졌습니다: {copy.path}")
    d = _new_folder(backup, FOLDER) / region.region_id
    try:
        _put(d / "region.json", HIO._dump(HIO.region_to_dict(region)))
        if data is not None:
            _put(d / SOURCE, data)
    except OSError as e:
        raise storage_error(e, d) from e
    return d


def _raw(data: bytes | None) -> tuple[dict[str, tuple], dict] | None:
    """(음표 id → (성부, 시작, 끝, 음높이, 상태), marks). 읽지 못하면 None."""
    try:
        d = json.loads(data.decode("utf-8"))
        return {str(n["id"]): (str(v["voice_id"]), n["start"], n["end"], n["pitch"], n.get("status")) for v in d["voices"] for n in v["notes"]}, dict(d.get("marks") or {})
    except Exception:  # noqa: BLE001
        return None


def keep_before_save(harmony: Path, backup: Path, writer: str) -> Path | None:
    """구버전이 마지막으로 저장한 프로젝트를 처음 저장하기 직전에 부른다. 바로 앞의 저장본(.bak)에만 있는 편집이 있으면 두 파일을 backup/에 남긴다.

    저장하면 .bak이 밀려나 그 편집을 되찾을 곳이 없어지기 때문이다. 재채보 결과를 읽지 못해 유실을 알아보지 못한 프로젝트에서도 남긴다."""
    ver = TR._version(writer)
    if ver and ver >= FROM:
        return None
    todo = []
    known = {hashlib.sha256(d).hexdigest() for p in backup.glob("*/region_*/region.json.bak") for d in [_read(p)] if d is not None} if backup.is_dir() else set()
    for p in sorted(harmony.glob("region_*/region.json.bak")):
        data, cur = _read(p), _read(p.with_name("region.json"))
        a, b = _raw(data), _raw(cur)
        if a is None or b is None or hashlib.sha256(data).hexdigest() in known:
            continue
        if any((row[4] != "original" or a[1].get(i) in ST.MARKS) and b[0].get(i) != row for i, row in a[0].items()):
            todo.append((p.parent.name, data, cur))
    if not todo:
        return None
    d = _new_folder(backup, UPGRADE)
    try:
        for rid, data, cur in todo:
            _put(d / rid / "region.json.bak", data)
            _put(d / rid / "region.json", cur)
    except OSError as e:
        raise storage_error(e, d) from e
    return d
