"""성부 하나에만 반영한 재채보 결과의 보관소 (v0.7.5.1). Qt 비의존.

    analysis/harmony/voice_results/
    ├── <결과 id>.npz, .json    재채보 결과. 화음 분석 결과와 같은 형식이고 한 번 쓰면 고치지 않는다 (json이 완료 표시)
    └── index.json              어느 구간의 어느 성부에 반영했는지, 작업본에 들어 있는 음표 (저장할 때마다, .bak 한 세대)

왜 따로 두는가: 0.7.4~0.7.4.5는 region.json의 results에 적힌 것을 모두 구간 전체의 결과로 본다. 0.7.5는 재채보 결과도 거기에 적었고, 구버전에서
그 결과를 고르면 다른 성부의 자동 음표가 사라졌다. 구버전은 region_* 폴더와 manifest.json만 읽으므로 여기 있는 것은 목록에 나오지 않는다.

- region.json의 성부에는 sources로 결과 id가 남는다. 구버전은 이 값을 뜻을 모른 채 지키고, 그 음표를 '사용자가 고친 음표'로 다뤄 재분석이 덮어쓰지 않는다
- 0.7.5 프로젝트는 열기만 해서는 바뀌지 않는다. 다음 저장 때 옮긴다: backup/에 사본 → 여기에 쓰기 → 다시 읽어 대조 → region.json 교체 → 색인 → 옛 자리 정리.
  어디서 멈춰도 region.json은 이전 것이거나 새것이고, 다시 저장하면 이어서 끝난다
- 구버전에서 이 결과의 음표를 지우면 '지웠다'는 표시가 남지 않는다 (그 버전은 이 음표가 어디서 왔는지 모른다). 열 때 색인과 견줘 표시한다
- 색인이 깨지거나 없으면 결과 파일에 적힌 구간으로 되찾는다
"""

from __future__ import annotations

import json
import logging
import shutil
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path

import numpy as np

from amp.core.errors import ProjectFormatError, StorageError
from amp.core.fileio import atomic_write_bytes, long_path, storage_error
from amp.engine.harmony import state as ST
from amp.engine.harmony.analysis import RegionResult
from amp.project import schema

log = logging.getLogger(__name__)
FOLDER = "voice_results"
INDEX = f"{FOLDER}/index.json"


def rel(result_id: str) -> tuple[str, str]:
    return f"{FOLDER}/{result_id}.npz", f"{FOLDER}/{result_id}.json"


def _owner(region: ST.HarmonyRegion, result_id: str) -> ST.Voice | None:
    return next((v for v in region.voices if any(r == result_id for r, _v in v.sources)), None)


def origins(region: ST.HarmonyRegion) -> set[str]:
    return {o for v in region.voices for n in v.notes for o in n.origin_ids}


def entry(region: ST.HarmonyRegion, take: RegionResult) -> dict:
    """색인의 한 줄."""
    v, at, sep = _owner(region, take.result_id), take.meta.get(ST.APPLIED) or {}, take.meta.get("separation") or {}
    have = origins(region)
    return {"result_id": take.result_id, "region_id": region.region_id, "voice_id": v.voice_id if v else str(at.get("voice_id") or ""),
            "voice_name": v.name if v else str(at.get("voice_name") or ""), "applied": v is not None,
            "separation": {"id": str(sep.get("id") or ""), "slot": sep.get("slot")}, "start": take.start, "end": take.end,
            "options": take.meta.get("versions_code") or {}, "notes": sorted(n.id for av in take.voices for n in av.notes if n.id in have),
            "active_result": region.active_result}


# --- 읽기 -----------------------------------------------------------------------------


@dataclass
class Shelf:
    """폴더(또는 자동 저장본)에서 읽은 색인과 결과."""

    entries: list[dict] = field(default_factory=list)
    misapplied: dict[str, dict] = field(default_factory=dict)  # 구간 → 구버전이 재채보 결과를 구간 전체에 반영한 기록. 정하기 전까지 옮겨 적는다
    settled: dict[str, list[str]] = field(default_factory=dict)  # v0.7.5.2: 구간 → 편집을 되돌리지 않기로 한 사본. 구버전은 이 칸을 모르고 버린다 (다시 묻게 될 뿐이다)
    takes: dict[str, RegionResult] = field(default_factory=dict)
    unread: set[str] = field(default_factory=set)

    def of(self, region_id: str) -> list[RegionResult]:
        ids = [e["result_id"] for e in self.entries if e["region_id"] == region_id]
        return [self.takes[i] for i in ids if i in self.takes]


def _index(data: bytes) -> tuple[list[dict], dict[str, dict], dict[str, list[str]]]:
    d, _ = schema.migrate(schema.HARMONY_VOICE_RESULTS, json.loads(data.decode("utf-8")))
    es = [dict(e) for e in d["entries"]]
    if any(not isinstance(e.get("result_id"), str) or not isinstance(e.get("region_id"), str) or not isinstance(e.get("notes"), list) for e in es):
        raise ProjectFormatError("재채보 결과 색인의 형식이 올바르지 않습니다.")
    settled = d.get("settled") if isinstance(d.get("settled"), dict) else {}
    return es, dict(d.get("misapplied") or {}), {str(k): [str(x) for x in v] for k, v in settled.items() if isinstance(v, list)}


def read(reader: Callable[[str], bytes], names: Iterable[str], warnings: list[str]) -> Shelf:
    """reader: analysis/harmony 기준 상대 경로 → 내용. names: 실제로 있는 이 폴더의 파일."""
    from amp.project import harmony_io

    names = set(names)
    ids = sorted({Path(n).stem for n in names if n.endswith(".json") and n != INDEX and not Path(n).name.startswith(".")})
    out, problem = Shelf(), ""
    if INDEX in names or INDEX + ".bak" in names:
        for name in (INDEX, INDEX + ".bak"):
            try:
                out.entries, out.misapplied, out.settled = _index(reader(name))
                break
            except Exception as e:  # noqa: BLE001 - 색인을 못 읽어도 프로젝트는 연다
                problem = problem or f"{type(e).__name__}: {e}"
        if problem:
            warnings.append(f"재채보 결과의 색인을 읽지 못해 {'직전 저장본으로' if out.entries else '결과 파일에서'} 되찾습니다. 파일은 그대로 둡니다: {INDEX} ({problem})")
    for i in dict.fromkeys([e["result_id"] for e in out.entries] + ids):
        npz, js = rel(i)
        try:
            r = harmony_io.result_from_bytes(reader(npz), json.loads(reader(js).decode("utf-8")))
            if r.result_id != i or ST.scope_of(r) != ST.TAKE:
                raise ProjectFormatError("재채보 결과가 아닙니다")
            out.takes[i] = r
        except Exception as e:  # noqa: BLE001 - 결과 하나가 깨져도 작업본은 연다
            out.unread.add(i)
            warnings.append(f"재채보 결과 {i}을(를) 읽지 못했습니다 (음표·가사 작업본은 그대로 엽니다): {type(e).__name__}")
    known = {e["result_id"] for e in out.entries}
    for i, r in out.takes.items():
        at = r.meta.get(ST.APPLIED)
        if i not in known and isinstance(at, dict) and at.get("region_id"):  # 색인을 쓰기 전에 멈췄거나 색인이 없다
            out.entries.append({"result_id": i, "region_id": str(at["region_id"]), "voice_id": str(at.get("voice_id") or ""), "notes": [], "active_result": None})
    return out


def attach(region: ST.HarmonyRegion, shelf: Shelf, warnings: list[str] | None = None) -> ST.HarmonyRegion:
    """읽은 구간에 보관소의 결과를 잇는다. region.results에 섞여 있던 재채보 결과(0.7.5가 저장했다)도 takes로 옮긴다. 파일은 바꾸지 않는다."""
    from amp.project import take_recovery as TR

    old = [r for r in region.results if ST.scope_of(r) == ST.TAKE]
    region = replace(region, results=tuple(r for r in region.results if ST.scope_of(r) != ST.TAKE),
                     misapplied=TR.Misapplied.from_dict(shelf.misapplied.get(region.region_id)), settled=tuple(shelf.settled.get(region.region_id, ())))
    for t in [*shelf.of(region.region_id), *old]:  # 같은 id면 보관소의 것을 쓴다
        region = region.with_take(t)
    here = {t.result_id for t in region.takes} | shelf.unread
    region = replace(region, missing=tuple(x for x in region.missing if x not in here))
    for r in region.results:
        if ST.scope_of(r) == ST.UNCLEAR and warnings is not None:
            warnings.append(f"{region.name}의 결과 {r.result_id}({r.start:.2f}~{r.end:.2f}초, 성부 {len(r.voices)}개)는 성부 하나만 채보한 결과일 수 있으나 기록이 맞지 않아 확정하지 못했습니다. "
                            "결과는 그대로 두고 구간 전체에는 반영하지 않습니다. 0.7.4~0.7.4.5에서 이 결과를 반영하면 다른 성부의 음표가 사라질 수 있습니다.")
    now, marks = origins(region), {}
    for e in shelf.entries:
        if e["region_id"] != region.region_id or e.get("active_result") != region.active_result or _owner(region, e["result_id"]) is None:
            continue  # 그사이 다른 결과를 구간 전체에 반영했으면 사용자가 지운 것인지 알 수 없다
        marks |= {ST.GONE + i: ST.EXCLUDED for i in e["notes"] if i not in now and ST.GONE + i not in region.marks}
    return region.with_marks(marks) if marks else region


# --- 쓰기 -----------------------------------------------------------------------------


def members(state: ST.HarmonyState, previous: Shelf | None = None) -> tuple[list[tuple[str, bytes]], tuple[str, bytes] | None]:
    """([(상대 경로, 내용)] 결과 파일, 색인 또는 None). previous: 디스크의 색인. 지운 구간이나 읽지 못한 결과의 기록을 버리지 않는다."""
    from amp.project import harmony_io

    files, entries, misapplied, settled = [], [], {}, {}
    for r in state.regions:
        for t in r.takes:
            files += list(zip(rel(t.result_id), harmony_io.result_to_bytes(t)))
            entries.append(entry(r, t))
        if r.misapplied is not None:
            misapplied[r.region_id] = r.misapplied.to_dict()
        if r.settled:
            settled[r.region_id] = list(r.settled)
    have = {e["result_id"] for e in entries}
    entries += [e for e in (previous.entries if previous else ()) if e["result_id"] not in have]
    if not entries:
        return [], None
    body = schema.stamp(schema.HARMONY_VOICE_RESULTS, {"entries": entries, "misapplied": misapplied, **({"settled": settled} if settled else {})})
    return files, (INDEX, json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8"))


def names_in(root: Path) -> list[str]:
    d = root / FOLDER
    return [f"{FOLDER}/{p.name}" for p in sorted(d.iterdir()) if p.is_file()] if d.is_dir() else []


def _same(a: RegionResult, b: RegionResult) -> bool:
    return (a.result_id == b.result_id and (a.start, a.end, a.start_frame) == (b.start, b.end, b.start_frame) and len(a.voices) == len(b.voices)
            and all([(n.id, n.start, n.end, n.pitch) for n in x.notes] == [(n.id, n.start, n.end, n.pitch) for n in y.notes]
                    and np.array_equal(x.f0_hz, y.f0_hz, equal_nan=True) and np.array_equal(x.confidence, y.confidence, equal_nan=True) for x, y in zip(a.voices, b.voices))
            and a.meta.get("separation") == b.meta.get("separation"))


def _load(root: Path, result_id: str) -> RegionResult:
    from amp.project import harmony_io

    npz, js = rel(result_id)
    with open(long_path(root / npz), "rb") as f, open(long_path(root / js), "rb") as g:
        return harmony_io.result_from_bytes(f.read(), json.loads(g.read().decode("utf-8")))


def put(root: Path, state: ST.HarmonyState) -> None:
    """재채보 결과를 쓰고 다시 읽어 대조한다. region.json보다 먼저 부른다. 다르면 StorageError이고 region.json은 아직 그대로다."""
    for r in state.regions:
        for t in r.takes:
            try:
                if _same(_load(root, t.result_id), t):
                    continue  # 한 번 쓴 결과는 고치지 않는다
            except Exception:  # noqa: BLE001 - 없거나 깨졌다. 다시 쓴다
                pass
            from amp.project import harmony_io

            for name, data in zip(rel(t.result_id), harmony_io.result_to_bytes(t)):
                atomic_write_bytes(root / name, data, backup=(root / name).exists())
            try:
                ok = _same(_load(root, t.result_id), t)
            except Exception as e:  # noqa: BLE001
                raise StorageError(f"다시 읽어 보니 재채보 결과를 읽을 수 없어 저장을 멈췄습니다. 화음 구간 파일은 그대로입니다: {root / rel(t.result_id)[1]}") from e
            if not ok:
                raise StorageError(f"다시 읽은 재채보 결과가 달라 저장을 멈췄습니다. 화음 구간 파일은 그대로입니다: {root / rel(t.result_id)[1]}")


def left_behind(root: Path, state: ST.HarmonyState) -> list[Path]:
    """구간 전체의 결과 폴더에 남아 있는 재채보 결과 파일 (0.7.5가 썼다)."""
    out = []
    for r in state.regions:
        for t in r.takes:
            out += [p for p in (root / r.region_id / "results" / f"{t.result_id}{x}" for x in (".json", ".npz")) if p.exists()]
    return out


@dataclass
class Move:
    """이번 저장에서 옮길 것. files: (옛 자리, backup/의 사본)."""

    folder: Path | None = None
    files: list[tuple[Path, Path]] = field(default_factory=list)


def start(root: Path, state: ST.HarmonyState, backup_dir: Path | None) -> Move:
    """옮기기 전의 사본을 backup/에 만든다: 옮길 결과와 그 구간의 region.json(.bak까지). 옮길 것이 없으면 아무것도 하지 않는다."""
    old = left_behind(root, state)
    if not old or backup_dir is None:
        return Move()
    d = backup_dir / f"{datetime.now():%Y%m%d-%H%M%S}-before-voice-results"
    n = 1
    while d.exists():
        n += 1
        d = d.with_name(f"{d.name.split('_')[0]}_{n}")
    out = Move(d)
    regions = dict.fromkeys(p.parent.parent for p in old)
    try:
        for p in [*(x / name for x in regions for name in ("region.json", "region.json.bak")), *old]:  # .bak: 구버전이 반영하기 직전의 저장본일 수 있다
            if not p.exists():
                continue
            dst = d / p.relative_to(root)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(long_path(p), long_path(dst))
            if p in old:
                out.files.append((p, dst))
    except OSError as e:
        raise storage_error(e, d) from e
    return out


def finish(root: Path, state: ST.HarmonyState, move: Move, previous: Shelf) -> None:
    """region.json을 바꾼 뒤: 색인을 쓰고, 사본과 새 자리를 확인한 옛 파일을 치운다."""
    _files, index = members(state, previous)
    if index is not None:
        path = root / index[0]
        try:
            with open(long_path(path), "rb") as f:
                same = f.read() == index[1]
        except OSError:
            same = False
        if not same:
            atomic_write_bytes(path, index[1], backup=path.exists())
    for p, copy in move.files:
        try:
            if p.read_bytes() == copy.read_bytes() and (root / rel(p.stem)[1]).exists():
                p.unlink()
        except OSError as e:  # 다른 프로그램이 잡고 있다. region.json에는 이미 없으므로 다음 저장 때 다시 치운다
            log.warning("옮긴 재채보 결과의 옛 파일을 치우지 못했습니다: %s (%s)", p, e)


def previous(root: Path) -> Shelf:
    """저장하기 전 디스크의 색인."""
    out = Shelf()
    for name in (INDEX, INDEX + ".bak"):
        try:
            with open(long_path(root / name), "rb") as f:
                out.entries, out.misapplied, out.settled = _index(f.read())
            return out
        except Exception:  # noqa: BLE001 - 없거나 깨졌다
            continue
    return out

