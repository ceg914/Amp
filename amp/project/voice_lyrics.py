"""성부 가사의 초안 보관소와 사용자 기록의 사본 (v0.7.6). Qt 비의존.

    analysis/harmony/voice_lyrics/
    ├── drafts/<초안 id>.json   인식·정렬·경계 검토의 결과 하나. 작업이 끝나는 즉시 쓰고 고치지 않는다 (프로젝트 저장과 따로)
    └── index.json             성부마다 원문·잠금·지운 가사·구간 언어의 사본. 저장할 때마다, .bak 한 세대

- 작업본(글자·시간·연결·발음)의 주인은 언제나 region.json이다. 원문·잠금·지운 가사도 region.json의 가사 안(guard)에 적는다
- 0.7.4~0.7.5.2는 guard를 모르고 저장할 때 버린다. 그 버전이 저장했는지는 region.json의 ``voice_lyrics`` 표시로 가린다: 표시가 있으면 region.json을 믿고,
  없으면 사본에서 되찾는다. 음절이 그대로 있는 것만 되찾고, 그사이 바뀐 것은 알린다
- 구버전은 region_* 폴더와 manifest.json만 읽는다. 초안은 어느 구간의 results에도 적지 않으므로 구간 전체의 결과로 오인하지 않는다
- 열기만 해서는 아무것도 쓰지 않는다
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from amp.core.errors import ProjectFormatError, StorageError
from amp.core.fileio import atomic_write_bytes, long_path, storage_error
from amp.engine.harmony import state as ST
from amp.lyrics import draft as DR
from amp.lyrics import guard as GD
from amp.lyrics import io as LIO
from amp.lyrics.model import LyricGuard, LyricsState
from amp.project import schema

log = logging.getLogger(__name__)
FOLDER = "voice_lyrics"
INDEX = f"{FOLDER}/index.json"
DRAFTS = f"{FOLDER}/drafts"
MARK = "voice_lyrics"  # region.json에 적는 표시. 구버전이 저장하면 사라진다


def _dump(x) -> bytes:
    return json.dumps(x, ensure_ascii=False, allow_nan=False).encode("utf-8")


# --- 초안 -----------------------------------------------------------------------------


def path_of(harmony: Path, draft_id: str) -> Path:
    if Path(draft_id).name != draft_id or not draft_id.startswith("draft_"):
        raise ProjectFormatError("초안 이름이 올바르지 않습니다.")
    return Path(harmony) / DRAFTS / f"{draft_id}.json"


def put(harmony: Path, d: DR.Draft) -> DR.Draft:
    """초안을 쓰고 다시 읽어 확인한다. 임시 파일에 쓴 뒤 이름을 바꾸므로 도중에 멈춰도 반쪽 초안은 목록에 나오지 않는다."""
    p, body = path_of(harmony, d.draft_id), schema.stamp(schema.HARMONY_LYRIC_DRAFT, DR.to_dict(d))
    if p.exists():
        raise StorageError(f"같은 이름의 초안이 있습니다: {p.name}")
    data = _dump(body)
    atomic_write_bytes(p, data)
    try:
        got = load(p)
        if DR.to_dict(got) != DR.to_dict(d):
            raise ProjectFormatError("다시 읽은 내용이 다릅니다")
    except Exception as e:  # noqa: BLE001 - 확인하지 못한 초안은 남기지 않는다
        p.unlink(missing_ok=True)
        raise StorageError(f"가사 초안을 다시 읽어 보니 쓴 것과 달라 저장하지 않았습니다. 작업본은 그대로입니다: {p}") from e
    return got


def load(p: Path) -> DR.Draft:
    try:
        with open(long_path(p), "rb") as f:
            d = json.loads(f.read().decode("utf-8"))
        d, _ = schema.migrate(schema.HARMONY_LYRIC_DRAFT, d)
        out = DR.from_dict(d)
    except ProjectFormatError:
        raise
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise ProjectFormatError(f"가사 초안을 읽지 못했습니다: {p.name}") from e
    if out.draft_id != p.stem:
        raise ProjectFormatError(f"가사 초안의 이름과 내용이 다릅니다: {p.name}")
    return out


def listing(harmony: Path, region_id: str = "", warnings: list[str] | None = None) -> list[DR.Draft]:
    """보관한 초안, 새로 만든 것부터. 읽지 못한 것은 알리기만 하고 그대로 둔다. 성부가 없어진 초안도 나온다."""
    root, out = Path(harmony) / DRAFTS, []
    for p in sorted(root.glob("draft_*.json")) if root.is_dir() else ():
        try:
            d = load(p)
        except ProjectFormatError as e:
            log.warning("%s", e)
            if warnings is not None:
                warnings.append(f"{e} 파일은 그대로 둡니다.")
            continue
        if not region_id or d.region_id == region_id:
            out.append(d)
    return sorted(out, key=lambda d: (d.created, d.draft_id), reverse=True)


def remove(harmony: Path, draft_id: str) -> None:
    """사용자가 확인하고 지울 때만 부른다."""
    p = path_of(harmony, draft_id)
    try:
        p.unlink()
    except OSError as e:
        raise storage_error(e, p) from e


# --- 사용자 기록의 사본 -------------------------------------------------------------------


def _held(st: LyricsState) -> dict:
    """잠근 음절의 값. 구버전에서 바뀌었는지 견줄 때 쓴다."""
    out = {}
    for s in st.text.syllables:
        if s.id in st.guard.locks:
            t, p = st.alignment.timing(s.id), st.pronunciation.get(s.id)
            out[s.id] = {"text": s.text, "start": t.start, "end": t.end, "notes": sorted(st.alignment.linked_notes(s.id)), "pronunciation": p.text if p is not None else ""}
    return out


def _entries(state: ST.HarmonyState) -> dict:
    return {r.region_id: {v.voice_id: {"name": v.name, "guard": LIO.guard_to_dict(v.lyrics), "locked": _held(v.lyrics)} for v in r.voices if v.lyrics.guard}
            for r in state.regions}


def _index(data: bytes) -> dict:
    d, _ = schema.migrate(schema.HARMONY_VOICE_LYRICS, json.loads(data.decode("utf-8")))
    regions = d["regions"]
    if not isinstance(regions, dict) or not all(isinstance(x, dict) for x in regions.values()):
        raise ProjectFormatError("성부 가사 기록의 형식이 올바르지 않습니다.")
    return regions


def read(reader: Callable[[str], bytes], warnings: list[str] | None = None) -> dict:
    """{구간 id: {성부 id: 기록}}. 없으면 빈 것. 본 파일이 깨졌으면 직전 세대를 읽는다."""
    problem = ""
    for name in (INDEX, INDEX + ".bak"):
        try:
            return _index(reader(name))
        except (FileNotFoundError, KeyError):
            continue
        except Exception as e:  # noqa: BLE001 - 사본을 못 읽어도 프로젝트는 연다
            problem = problem or f"{type(e).__name__}: {e}"
    if problem and warnings is not None:
        warnings.append(f"성부 가사 기록의 사본을 읽지 못했습니다. 파일은 그대로 둡니다: {INDEX} ({problem})")
    return {}


def read_folder(harmony: Path, warnings: list[str] | None = None) -> dict:
    def get(rel: str) -> bytes:
        with open(long_path(Path(harmony) / rel), "rb") as f:
            return f.read()

    return read(get, warnings)


def tracked(state: ST.HarmonyState, before: dict) -> set[str]:
    """region.json에 표시를 적을 구간: 지금 기록이 있거나 사본에 적힌 적이 있는 구간. 이 기능을 쓰지 않은 프로젝트의 파일은 그대로다."""
    return {r.region_id for r in state.regions if r.region_id in before or any(v.lyrics.guard for v in r.voices)}


def attach(region: ST.HarmonyRegion, marked: bool, saved: dict, warnings: list[str]) -> ST.HarmonyRegion:
    """구버전이 저장하며 버린 원문·잠금·지운 가사를 사본에서 되찾는다. marked: region.json에 이 버전의 표시가 있다 (그러면 그 내용이 맞다)."""
    mine = saved.get(region.region_id)
    if marked or not mine:
        return region
    voices, gone, changed = [], 0, []
    here = {v.voice_id for v in region.voices}
    for v in region.voices:
        e = mine.get(v.voice_id)
        if not isinstance(e, dict) or v.lyrics.guard:
            voices.append(v)
            continue
        g = LIO.guard_from_dict(e.get("guard"), warnings)
        st, locked = v.lyrics, e.get("locked") if isinstance(e.get("locked"), dict) else {}
        keep = {i for i in g.locks if i in st.text.index}
        gone += len(g.locks) - len(keep)
        now = _held(replace(st, guard=LyricGuard(locks=frozenset(keep))))
        diff = [i for i in keep if i in locked and now[i] != locked[i]]
        if diff:
            changed.append(f"{v.name}의 {', '.join(repr(now[i]['text']) for i in sorted(diff, key=st.text.order.get)[:5])}")
        voices.append(replace(v, lyrics=GD.tidy(replace(st, guard=replace(g, locks=frozenset(keep))))))
    gone += sum(len((e.get("guard") or {}).get("locks") or ()) for vid, e in mine.items() if vid not in here and isinstance(e, dict))
    text = f"{region.name}: 이전 버전에서 저장해 빠진 성부 가사의 원문·잠금·지운 가사 기록을 되찾았습니다."
    if changed:
        text += f" 그사이 잠근 음절의 값이 바뀌었습니다: {'; '.join(changed)}. 지금 값을 그대로 두고 다시 잠갔습니다."
    if gone:
        text += f" 잠근 음절 {gone}개는 이전 버전에서 없어져 되찾지 못했습니다. 화음 탭의 '사본에서 되찾기'로 견줘 볼 수 있습니다."
    warnings.append(text)
    return replace(region, voices=tuple(voices), lyrics_marked=True)  # 여기서 다시 지운 것은 지운 것이다


def attach_state(harmony: Path, state: ST.HarmonyState | None, warnings: list[str]) -> ST.HarmonyState | None:
    """자동 저장본에서 되살린 상태를 폴더의 사본과 대조한다 (구버전이 만든 자동 저장본일 수 있다). 파일은 바꾸지 않는다."""
    if state is None:
        return None
    saved = read_folder(harmony, warnings)
    return replace(state, regions=tuple(attach(r, r.lyrics_marked, saved, warnings) for r in state.regions)) if saved else state


def write(harmony: Path, state: ST.HarmonyState, before: dict) -> None:
    """region.json을 다 쓴 뒤에 부른다. 읽지 못한 구간의 기록은 그대로 둔다."""
    unread = {str(x.get("region_id")) for x in state.unread}
    body = {**{k: v for k, v in before.items() if k in unread}, **{k: v for k, v in _entries(state).items() if v or k in before}}
    p = Path(harmony) / INDEX
    if not any(body.values()) and not p.exists():
        return
    if body == before and p.exists():
        return
    atomic_write_bytes(p, _dump(schema.stamp(schema.HARMONY_VOICE_LYRICS, {"regions": body})), backup=p.exists())
