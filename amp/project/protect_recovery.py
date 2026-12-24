"""화음 보호 구간의 복구 자료 (v0.7.4.3). Qt 비의존.

v0.7.4와 v0.7.4.1은 region.json의 보호 구간을 모르고, 저장할 때 버린다. 그 버전들이 건드리지 않는 자리에 같은 내용을 한 벌 더 둔다.

    analysis/harmony/protect_recovery.json   구간마다 보호 구간·성부·저장 세대, 원본 소리의 해시, 내용 검증값 (.bak 한 세대)
    analysis/protect.json의 harmony_generation   마지막으로 0.7.4.3이 저장한 세대. 0.7.4·0.7.4.1은 이 파일을 건드리지 않고,
                                             0.7.4.2는 저장할 때마다 이 값을 지운다 → 사이에 어느 버전이 저장했는지 가린다
    region.json의 protect.generation         그 구간의 보호 내용이 마지막으로 바뀐 세대. 비어 있어도 적는다(직접 비운 것과 빠진 것을 가른다)

- 열 때는 대조만 하고 파일을 쓰지 않는다. 빠진 것이 있으면 ``HarmonyRegion.lost`` 에 달아 두고 사용자가 정하게 한다
- 정하기 전에 저장하면 빠진 내용을 복구 자료에 그대로 옮겨 적고, region.json에는 '비웠다'고 적지 않는다
- 고른 것만 되돌리면 나머지는 정하지 않은 채로 남는다. 묻기를 끝내는 것은 '비워 두기'뿐이다
- 정한 뒤 처음 저장할 때 이전 복구 자료를 backup/에 남긴다
- 소리·구간·성부가 그대로인 항목만 되돌릴 수 있다. 나머지는 이유와 함께 보여 주기만 한다
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path

from amp import __version__
from amp.core import protect as PT
from amp.core.errors import ProjectFormatError
from amp.core.fileio import atomic_write_json, read_json
from amp.engine.harmony.state import HarmonyRegion, HarmonyState
from amp.project import schema

FILE = "protect_recovery.json"  # analysis/harmony/ 아래. 구버전은 region_* 와 manifest.json만 읽고 쓴다
STAMP = "harmony_generation"  # protect.json에 덧붙이는 값
TIME_BASE = "source_seconds"  # 원곡의 처음을 0으로 한 초
AUTOSAVE = 0  # 자동 저장(복구 파일)의 region.json에 적는 세대: 그때 화면에 있던 그대로다

# 왜 빠졌다고 보는가
OLD_APP, UNCLEAR, STALE, OLDER = "old_app", "unclear", "stale", "older"
EVIDENCE = {
    OLD_APP: "보호 구간을 모르는 버전(0.7.4 또는 0.7.4.1)이 저장하면서 빠졌습니다.",
    UNCLEAR: "0.7.4.2에서 직접 비웠는지, 더 옛 버전이 저장하면서 빠졌는지 파일만으로는 알 수 없습니다. 직접 비웠다면 그대로 두세요.",
    STALE: "복구 자료의 저장 세대가 마지막 저장과 다릅니다. 오래된 내용일 수 있으니 하나씩 확인하세요.",
    OLDER: "구간 파일이 복구 자료보다 먼저 저장된 것입니다 (백업에서 되돌렸거나 저장이 중간에 멈췄습니다).",
}


@dataclass(frozen=True, eq=False)
class Lost:
    """빠진 보호 구간. entry는 복구 자료의 그 구간 기록 그대로다."""

    entry: dict
    evidence: str
    source: str = ""  # 기록할 때의 원본 소리 sha256

    @property
    def spans(self) -> tuple[PT.Span, ...]:
        return PT.from_dict(self.entry).spans

    @property
    def region_id(self) -> str:
        return str(self.entry.get("region_id") or "")

    def to_dict(self) -> dict:
        return {"entry": self.entry, "evidence": self.evidence, "source": self.source}

    @classmethod
    def from_dict(cls, d) -> Lost | None:
        if not isinstance(d, dict) or not isinstance(d.get("entry"), dict) or not d["entry"].get("region_id"):
            return None
        ev = str(d.get("evidence") or UNCLEAR)
        return cls(d["entry"], ev if ev in EVIDENCE else UNCLEAR, str(d.get("source") or ""))


@dataclass(frozen=True)
class Item:
    """복구 창의 한 줄."""

    span: PT.Span
    problem: str = ""  # 비어 있으면 되돌릴 수 있다
    note: str = ""  # 되돌릴 수 있지만 알아 둘 것

    @property
    def ok(self) -> bool:
        return not self.problem


# --- 읽기 -----------------------------------------------------------------------------


def _digest(body: dict) -> str:
    text = json.dumps({k: v for k, v in body.items() if k != "checksum"}, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True, eq=False)
class Record:
    """읽은 복구 자료."""

    body: dict
    from_bak: bool = False

    @property
    def generation(self) -> int:
        return int(self.body["generation"])

    @property
    def source(self) -> str:
        return str((self.body.get("source") or {}).get("sha256") or "")

    @property
    def entries(self) -> dict[str, dict]:
        return {str(e["region_id"]): e for e in self.body["regions"]}


def _parse(path: Path) -> dict:
    d, _ = schema.migrate(schema.HARMONY_PROTECT, read_json(path, what="보호 구간 복구 자료"))
    if d.get("checksum") != _digest(d):
        raise ProjectFormatError("보호 구간 복구 자료의 내용이 검증값과 다릅니다.")
    regions = d.get("regions")
    if not isinstance(d.get("generation"), int) or not isinstance(regions, list) or not all(isinstance(e, dict) and e.get("region_id") for e in regions):
        raise ProjectFormatError("보호 구간 복구 자료의 형식이 올바르지 않습니다.")
    return d


def read(root: Path) -> tuple[Record | None, str]:
    """(복구 자료 또는 None, 읽지 못한 이유). 본 파일이 깨졌으면 직전 세대(.bak)를 읽는다."""
    path = root / FILE
    if not path.exists() and not (root / (FILE + ".bak")).exists():
        return None, ""
    try:
        return Record(_parse(path)), ""
    except Exception as e:  # noqa: BLE001 - 복구 자료를 읽지 못해도 프로젝트는 연다
        problem = "본 파일이 없습니다." if isinstance(e, FileNotFoundError) else str(e)
    try:
        return Record(_parse(root / (FILE + ".bak")), True), problem
    except Exception:  # noqa: BLE001
        return None, problem


def stamp_of(protect_json: Path) -> int | None:
    try:
        v = read_json(protect_json).get(STAMP)
    except Exception:  # noqa: BLE001 - 없거나 깨졌으면 모른다
        return None
    return v if isinstance(v, int) else None


# --- 대조 -----------------------------------------------------------------------------


def _judge(r: HarmonyRegion, e: dict, rec: Record, stamp: int | None) -> str:
    """복구 자료에 있는 보호 구간이 지금 구간에서 저절로 빠졌는가. 아니면 ''."""
    old = PT.from_dict(e).spans
    if not old:
        return ""
    has, gen = r.protect_file
    if not has:
        return STALE if rec.from_bak or (stamp is not None and stamp != rec.generation) else OLD_APP if stamp is not None else UNCLEAR
    if gen is None:  # 0.7.4.2가 저장했다. 옛 버전이 버리면 하나도 남지 않으므로, 하나라도 남았으면 그 버전에서 고친 것이다
        return "" if {s.span_id for s in old} & {s.span_id for s in r.protect.spans} else UNCLEAR
    if gen != AUTOSAVE and gen < int(e.get("generation") or 0) and set(old) != set(r.protect.spans):
        return OLDER
    return ""


def _find(r: HarmonyRegion, e: dict, rec: Record, stamp: int | None) -> Lost | None:
    if r.protect_file == (True, AUTOSAVE):  # 0.7.4.3의 자동 저장본: 정하지 않은 것이 있으면 거기에 이미 담겨 있다
        return None
    before, ev = Lost.from_dict(e.get("lost")), _judge(r, e, rec, stamp)
    if not ev:
        return before
    entry = {k: v for k, v in e.items() if k != "lost"}
    if before is None:
        return Lost(entry, ev, rec.source)
    have = {s["id"] for s in entry["spans"]}  # 정하기 전에 새로 넣은 것까지 빠졌다: 함께 보여 준다
    return Lost({**entry, "spans": entry["spans"] + [s for s in before.entry.get("spans", ()) if s.get("id") not in have]}, UNCLEAR,
                rec.source if rec.source == before.source else "")


def attach(root: Path, protect_json: Path, state: HarmonyState | None, warnings: list[str] | None = None, autosave: bool = False) -> HarmonyState | None:
    """연 상태를 복구 자료와 대조해 빠진 것을 달아 준다. 파일은 바꾸지 않는다.

    autosave: state가 자동 저장본에서 왔다. 폴더에 적힌 세대는 그것을 어느 버전이 만들었는지 말해 주지 않으므로 '확실히 버려졌다'고 하지 않는다."""
    if state is None:
        return None
    rec, problem = read(root)
    if problem and warnings is not None:
        warnings.append(f"화음 보호 구간의 복구 자료를 읽지 못했습니다{' (직전 세대로 대조합니다)' if rec else ''}. 파일은 그대로 둡니다: {root / FILE} — {problem}")
    if rec is None:
        return state
    stamp, entries = None if autosave else stamp_of(protect_json), rec.entries
    return replace(state, regions=tuple(r if r.lost is not None or r.region_id not in entries else replace(r, lost=_find(r, entries[r.region_id], rec, stamp))
                                        for r in state.regions))


def lost_regions(state: HarmonyState | None) -> list[HarmonyRegion]:
    return [] if state is None else [r for r in state.regions if r.lost is not None]


def at_risk(root: Path, state: HarmonyState | None) -> bool:
    """보호 구간이 있는데 복구 자료가 아직 없다 (0.7.4.2에서 만든 프로젝트)."""
    return state is not None and any(len(r.protect) for r in state.regions) and not (root / FILE).exists()


def check(r: HarmonyRegion, sha256: str) -> list[Item]:
    """빠진 항목마다 지금 구간에 되돌릴 수 있는지."""
    lost = r.lost
    if lost is None:
        return []
    e = lost.entry
    whole = ""
    if not lost.source or lost.source != sha256:
        whole = "원본 소리가 기록할 때와 다릅니다"
    elif abs(float(e.get("start", -1)) - r.start) > 1e-6 or abs(float(e.get("end", -1)) - r.end) > 1e-6:
        whole = f"구간의 시작·끝이 바뀌었습니다 (기록 {float(e.get('start', 0)):.2f}~{float(e.get('end', 0)):.2f}초)"
    elif lost.evidence == OLDER:
        whole = "구간 파일과 복구 자료의 저장 세대가 다릅니다"
    then = {str(v["voice_id"]): v for v in e.get("voices", ())}
    owner = {n: vid for vid, v in then.items() for n in v.get("notes", ())}
    now = {v.voice_id: v for v in r.voices}
    mixed = {x for vid, v in now.items() for n in v.notes if n.id in owner and owner[n.id] != vid for x in (vid, owner[n.id])}  # 성부 사이에 음표가 오갔다
    name = lambda vid: str(then[vid].get("name") or vid) if vid in then else vid  # noqa: E731
    have = {s.span_id for s in r.protect.spans}
    out = []
    for s in lost.spans:
        gone = [v for v in s.voice_ids if v not in now]
        moved = [v for v in (s.voice_ids or tuple(now)) if v in mixed]
        problem = whole
        if not problem and gone:
            problem = f"성부가 없어졌습니다 ({', '.join(map(name, gone))})"
        if not problem and not s.voice_ids and set(then) != set(now):
            problem = "성부가 늘거나 줄었습니다 (모든 성부에 걸린 구간)"
        if not problem and moved:
            problem = f"성부 사이에 음표가 옮겨졌습니다 ({', '.join(now[v].name for v in moved)})"
        if not problem and s.span_id in have:
            problem = "이미 들어 있습니다"
        if not problem and any(x.kind == s.kind and x.voice_ids == s.voice_ids and PT.same_place((x.start, x.end), (s.start, s.end)) >= PT.MATCH for x in r.protect.spans):
            problem = "같은 자리에 새로 정한 보호 구간이 있습니다"
        hit = 0 if problem else sum(1 for v in r.voices if s.applies_to(v.voice_id) for n in v.notes if PT.overlap(n.start, n.end, s.start, s.end) > 1e-6)
        out.append(Item(s, problem, f"지금 이 자리에 음표 {hit}개가 걸칩니다" if hit else ""))
    return out


def restore(r: HarmonyRegion, sha256: str, span_ids) -> HarmonyRegion:
    """고른 보호 구간만 되돌린다. 음표·가사·성부는 지금 것 그대로다. 고르지 않았거나 되돌릴 수 없는 것은 계속 '빠진 것'으로 남는다."""
    if r.lost is None:
        return r
    ids, state = set(span_ids), r.protect
    for it in check(r, sha256):
        if it.ok and it.span.span_id in ids:
            state = state.put(it.span)
    have = {s.span_id for s in state.spans}
    left = [s for s in r.lost.entry.get("spans", ()) if s.get("id") not in have]
    return replace(r, protect=state, lost=replace(r.lost, entry={**r.lost.entry, "spans": left}) if left else None)


def dismiss(r: HarmonyRegion) -> HarmonyRegion:
    """남은 것을 모두 빠진 채로 두기로 했다. 다음 저장이 새 세대에 적는다."""
    return replace(r, lost=None)


# --- 쓰기 -----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Plan:
    """이번 저장에서 쓸 것. generation이 0이면 복구 자료가 필요 없는 프로젝트다."""

    generation: int = 0
    marks: dict[str, int] = field(default_factory=dict)  # region.json에 적을 세대. 없으면 적지 않는다 (정한 적이 없거나 아직 정하지 않음)
    body: dict | None = None  # None이면 복구 자료를 다시 쓰지 않는다
    keep_bak: bool = False  # 본 파일이 깨져 있다: 그것으로 .bak을 덮지 않는다
    to_backup: str = ""  # 다시 쓰기 전에 backup/에 남길 파일


_STAMPS = ("generation", "saved")


def _entry(r: HarmonyRegion) -> dict:
    e = {"region_id": r.region_id, "name": r.name, "start": r.start, "end": r.end,
         "voices": [{"voice_id": v.voice_id, "name": v.name, "notes": sorted(n.id for n in v.notes)} for v in r.voices], **PT.to_dict(r.protect)}
    if r.lost is not None:
        e["lost"] = r.lost.to_dict()
    return e


def _on_disk(root: Path, r: HarmonyRegion) -> HarmonyRegion:
    """r의 보호 구간을 지금 디스크에 있는 것으로 바꾼 것 (이번 저장이 무엇을 덮는지 볼 때)."""
    try:
        d = read_json(root / r.region_id / "region.json").get("protect")
    except Exception:  # noqa: BLE001
        d = None
    gen = d.get("generation") if isinstance(d, dict) else None
    return replace(r, protect=PT.from_dict(d or {}), protect_file=(isinstance(d, dict), gen if isinstance(gen, int) else None))


def plan(root: Path, protect_json: Path, state: HarmonyState | None, project_id: str, source: dict) -> Plan:
    """지금 디스크의 복구 자료와 저장할 상태로 이번 세대를 정한다. 쓰지는 않는다."""
    if state is None:
        return Plan()
    rec, problem = read(root)
    prev = rec.entries if rec is not None else {}
    if rec is None and not any(len(r.protect) or r.lost is not None for r in state.regions):
        return Plan()  # 보호 구간을 쓰지 않았다. 깨진 복구 자료만 있으면 그대로 둔다
    if "더 새로운 버전" in problem:
        return Plan()  # 더 새 버전이 만든 자료는 덮어쓰지 않는다
    stamp, now = stamp_of(protect_json), datetime.now().astimezone().isoformat(timespec="seconds")
    gen = max([rec.generation if rec else 0, stamp or 0, *(r.protect_file[1] or 0 for r in state.regions)]) + 1
    entries, marks, settled = [], {}, False
    for r in state.regions:
        old = prev.get(r.region_id)
        if old is None and not len(r.protect) and r.lost is None:
            continue
        e = _entry(r)
        same = old is not None and {k: v for k, v in old.items() if k not in _STAMPS} == json.loads(json.dumps(e))
        e = old if same else {**e, "generation": gen, "saved": now}
        entries.append(e)
        if r.lost is None or len(r.protect):
            marks[r.region_id] = int(e["generation"])
        if old is not None and not same and r.lost is None:  # 빠졌던 것을 되돌렸거나 비운 채로 두기로 했다
            settled |= "lost" in old or bool(_judge(_on_disk(root, r), old, rec, stamp))
    unread = {str(x.get("region_id")) for x in state.unread}
    removed = [dict(x) for x in (rec.body.get("removed") or ())] if rec else []
    here = {r.region_id for r in state.regions}
    for rid, old in prev.items():
        if rid in here:
            continue
        if rid in unread:
            entries.append(old)
        else:  # 구간을 지웠다. 이 버전에서든 옛 버전에서든 사용자가 지울 때만 목록에서 빠진다
            removed.append({"region_id": rid, "generation": gen, "saved": now})
            settled |= "lost" in old or bool(old.get("spans"))
    body = {"project_id": project_id, "source": source, "time_base": TIME_BASE, "regions": entries, "removed": removed}
    if rec is not None and not problem and all(rec.body.get(k) == json.loads(json.dumps(v)) for k, v in body.items()):
        return Plan(rec.generation, marks)
    body = schema.stamp(schema.HARMONY_PROTECT, {"generation": gen, "saved": now, "app_version": __version__, **body})
    body["checksum"] = _digest(json.loads(json.dumps(body)))
    path = root / FILE
    return Plan(gen, marks, body, bool(problem), str(path) if path.exists() and (problem or settled) else "")


def write(root: Path, p: Plan) -> None:
    if p.body is not None:
        atomic_write_json(root / FILE, p.body, backup=not p.keep_bak)


def write_stamp(protect_json: Path, generation: int) -> None:
    """메인 보컬 보호 구간 파일에 세대만 덧붙인다 ('복구본 만들기'). 읽을 수 없는 파일은 건드리지 않는다."""
    if protect_json.exists():
        try:
            d = read_json(protect_json)
            schema.migrate(schema.PROTECT, dict(d))
        except Exception:  # noqa: BLE001
            return
    else:
        d = schema.stamp(schema.PROTECT, PT.to_dict(PT.ProtectState()))
    atomic_write_json(protect_json, {**d, STAMP: generation}, backup=protect_json.exists())
