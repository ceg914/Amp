"""원본 보존 사본 (v0.7.6.1): 프로젝트 폴더를 저장된 그대로 다른 폴더에 복사하고, 파일마다 다시 읽어 대조한다. Qt 비의존.

'다른 이름으로 저장'과 다르다. 그쪽은 지금 편집을 담은 새 프로젝트를 만들고 이 버전의 형식으로 저장한다. 여기서는 한 바이트도 고치지 않는다.
구버전에서 열기 전에 남겨 두면, 구버전이 무엇을 지우든 되돌아갈 곳이 있다.

- 원래 폴더에는 아무것도 쓰지 않는다
- cache/ 와 잠금 파일, 쓰다 만 임시 파일은 옮기지 않는다
- 이름 뒤에 .part를 붙인 폴더에 쓰고, 모두 대조한 뒤에 이름을 바꾼다. 중간에 멈추거나 실패하면 그 폴더만 지운다
- 사본의 목록(이름·크기·SHA-256)을 폴더 안에 남긴다. 나중에 사본이 그대로인지 check()로 볼 수 있다
- 프로젝트가 바깥의 음원을 가리키기만 하면(링크) 그 음원은 사본에 없다
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from amp import __version__
from amp.core.errors import StorageError
from amp.core.fileio import long_path, storage_error
from amp.project.layout import CACHE_DIR, LOCK_FILE, unique_folder
from amp.project.lock import OWNER_FILE
from amp.project.workspace import now_iso

LIST = "원본 보존 사본.json"
SKIP = (LOCK_FILE, OWNER_FILE, "*.part", ".sonatlas-*.tmp", ".tmp-*")
SPARE = 16 * 2**20  # 디스크에 이만큼은 남긴다


@dataclass(frozen=True)
class Kept:
    folder: Path
    files: int
    bytes: int


def _files(root: Path) -> list[Path]:
    out = []
    for d, names, files in os.walk(root):
        if Path(d) == root and CACHE_DIR in names:
            names.remove(CACHE_DIR)
        names.sort()
        out += [Path(d) / f for f in sorted(files) if not any(fnmatch.fnmatch(f, p) for p in SKIP)]
    return out


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(long_path(path), "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def make(root: str | os.PathLike, parent: str | os.PathLike, name: str, progress: Callable[[float, str], None] | None = None, stop: Callable[[], None] | None = None) -> Kept:
    """root를 parent 안의 새 폴더에 그대로 복사한다. 이미 있는 폴더는 쓰지 않는다. stop은 취소했으면 예외를 낸다."""
    root, parent = Path(root), Path(parent)
    try:
        if parent.resolve().is_relative_to(root.resolve()):
            raise StorageError("프로젝트 폴더 안에는 사본을 만들 수 없습니다. 다른 위치를 고르세요.")
        files = _files(root)
        sizes = {p: p.stat().st_size for p in files}
        total = sum(sizes.values())
        if shutil.disk_usage(parent).free < total + SPARE:
            raise StorageError(f"디스크 공간이 부족해 사본을 만들지 않았습니다. {(total + SPARE) / 2**20:.0f}MB가 필요합니다.")
    except OSError as e:
        raise storage_error(e, parent) from e
    dst = unique_folder(parent, name)
    part = dst.with_name(dst.name + ".part")
    if part.exists():
        raise StorageError(f"이전에 만들다 만 폴더가 있습니다. 확인하고 지운 뒤 다시 하세요: {part}")
    done, rows = 0, {}
    try:
        part.mkdir()
        for p in files:
            if stop:
                stop()
            rel = p.relative_to(root)
            to = part / rel
            to.parent.mkdir(parents=True, exist_ok=True)
            was = _sha(p)
            shutil.copy2(long_path(p), long_path(to))
            if _sha(to) != was:
                raise StorageError(f"복사한 파일이 원래 파일과 다릅니다. 사본을 만들지 않았습니다: {rel.as_posix()}")
            rows[rel.as_posix()] = {"bytes": sizes[p], "sha256": was}
            done += sizes[p]
            if progress:
                progress(done / max(1, total), f"원본 보존 사본 {len(rows)}/{len(files)}")
        for d in sorted(x for x in root.rglob("*") if x.is_dir() and x.relative_to(root).parts[0] != CACHE_DIR):  # 빈 폴더도 그대로
            (part / d.relative_to(root)).mkdir(parents=True, exist_ok=True)
        (part / LIST).write_text(json.dumps({"made": now_iso(), "app": __version__, "files": rows}, ensure_ascii=False, indent=1), "utf-8")
        os.replace(part, dst)
    except OSError as e:
        shutil.rmtree(part, ignore_errors=True)
        raise storage_error(e, dst) from e
    except BaseException:
        shutil.rmtree(part, ignore_errors=True)
        raise
    return Kept(dst, len(rows), total)


def check(folder: str | os.PathLike) -> list[str]:
    """사본의 목록과 지금 파일을 견준다. 없거나 달라진 파일의 이름을 돌려준다."""
    d = Path(folder)
    try:
        rows = json.loads((d / LIST).read_text("utf-8"))["files"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise StorageError(f"사본의 목록을 읽지 못했습니다: {d}") from e
    return [k for k, r in rows.items() if not (d / k).is_file() or _sha(d / k) != r["sha256"]]
