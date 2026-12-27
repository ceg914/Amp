"""사용자 공통 발음 사전 (v0.7.6). 모든 프로젝트에 쓰는 사전 파일 하나. 앱 설정 폴더에 두고 프로젝트·설치본·진단 묶음에는 넣지 않는다.

- 파일은 백업 → 임시 파일 → 다시 읽어 확인 → 교체 순서로 저장한다. 깨진 파일은 지우지 않고 옆에 남긴다
- 가사에는 그 가사에 나오는 항목만 함께 저장한다(``LyricGuard.common``). 공통 사전을 고쳐도 열려 있거나 저장된 가사의 발음은 '발음 다시 계산'을
  해야 바뀐다. 새로 넣은 낱말에만 지금 사전을 쓴다(``adopt``)
"""

from __future__ import annotations

import logging
import os
from datetime import datetime
from pathlib import Path

from amp.core.fileio import atomic_write_json, long_path, storage_error
from amp.lyrics import pronunciation as P
from amp.lyrics.model import LyricsState, PronDictEntry
from amp.lyrics.pronunciation import dictionary as D

log = logging.getLogger(__name__)
FILE = "common" + D.FILE_SUFFIX

_path: Path | None = None
_entries: tuple[PronDictEntry, ...] = ()
problem = ""  # 파일을 읽지 못했으면 그 까닭


def use(path: str | Path | None) -> str:
    """이 파일을 공통 사전으로 쓴다(None이면 쓰지 않음). 읽지 못했으면 까닭을 돌려준다. 파일은 만들지 않는다."""
    global _path, _entries, problem
    _path, _entries, problem = Path(path) if path else None, (), ""
    if _path is None:
        return ""
    for p in (_path, _path.with_name(_path.name + ".bak")):
        try:
            _entries = D.read(long_path(p)).as_tuple()
            break
        except FileNotFoundError:
            continue
        except (OSError, ValueError) as e:
            log.warning("공통 발음 사전을 읽지 못함: %s", type(e).__name__)
            problem = f"공통 발음 사전을 읽지 못했습니다. 파일은 그대로 두었습니다: {_path.name}"
    if problem and _entries:
        problem += " (직전에 저장한 사전을 씁니다)"
    return problem


def entries() -> tuple[PronDictEntry, ...]:
    return _entries


def save(new) -> None:
    """공통 사전을 바꾼다. 실패하면 앞의 사전을 그대로 쓴다."""
    global _entries, problem
    if _path is None:
        raise ValueError("공통 사전을 둘 폴더가 없습니다.")
    d = D.PronDictionary.of(new)
    try:
        os.makedirs(long_path(_path.parent), exist_ok=True)
        if problem and os.path.exists(long_path(_path)):  # 깨진 파일은 백업을 덮지 않게 이름을 바꿔 남긴다
            os.replace(long_path(_path), long_path(_path.with_name(f"{_path.name}.broken-{datetime.now():%Y%m%d-%H%M%S}")))
        atomic_write_json(_path, d.to_json(), backup=True)
        if D.read(long_path(_path)).as_tuple() != d.as_tuple():
            raise ValueError("저장한 사전을 다시 읽으니 내용이 다릅니다.")
    except OSError as e:
        raise storage_error(e, _path) from e
    _entries, problem = d.as_tuple(), ""


def _more(old: LyricsState, new: LyricsState, source, held) -> tuple[PronDictEntry, ...]:
    """새로 들어온 낱말에 걸리고, 있던 낱말에는 걸리지 않는 source의 항목. held에 이미 있는 것은 뺀다."""
    had = {w.id for ln in old.text.lines for w in ln.words}
    lines = tuple(P.replace(ln, words=ws) for ln in new.text.lines if (ws := tuple(w for w in ln.words if w.id not in had)))
    key = lambda e: (e.scope, e.key)  # noqa: E731
    skip = {key(e) for e in held} | {key(e) for e in P.used(old.text, source)}  # 있던 낱말에도 걸리는 항목은 다시 계산할 때 쓴다
    return tuple(e for e in P.used(P.LyricsText(new.text.language, lines), source) if key(e) not in skip)


def adopt(old: LyricsState, new: LyricsState, project=()) -> LyricsState:
    """새로 들어온 낱말에 지금 공통 사전을 쓴다. 이미 있던 낱말의 발음은 바꾸지 않는다. project: 성부 가사가 따를 프로젝트 사전."""
    if new.text is old.text or not (_entries or project):
        return new
    from amp.lyrics import guard as GD

    if more := _more(old, new, _entries, new.guard.common):
        new = GD.with_guard(new, common=new.guard.common + more)
    if more := _more(old, new, project, new.pron_dictionary):
        new = P.replace(new, pron_dictionary=new.pron_dictionary + more)
    return new


def outdated(state: LyricsState, project=None) -> bool:
    """이 가사에 쓴 사전 항목이 지금 공통 사전(과 프로젝트 사전)과 다른가."""
    return P.used(state.text, _entries) != P.used(state.text, state.guard.common) or (project is not None and P.used(state.text, project) != P.used(state.text, state.pron_dictionary))
