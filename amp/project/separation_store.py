"""성부 음원 분리 결과 보관소 (v0.7.5). Qt·PyTorch 비의존.

    analysis/harmony/separations/
    └── sep_0123456789/
        ├── slot_1.wav … slot_5.wav   모델 슬롯별 추정 파형. 고른 구간만큼, 모노 32비트 부동소수점. 한 번 쓰면 고치지 않는다
        ├── mix.wav                   모델에 넣은 보컬의 같은 구간(모노). 합산과 번갈아 듣고 잔차를 재는 기준
        ├── result.npz, result.json   모델이 분리에 쓴 F0와 그것으로 만든 음표 (화음 분석 결과와 같은 형식)
        ├── pitch_1.npz, pitch_1.json 슬롯 1의 파형을 다시 채보한 결과 (실행한 슬롯만). 다시 채보하면 바뀐다
        ├── voices.json               슬롯과 편집 성부의 대응. 사용자가 바꾸는 유일한 파일 (.bak 한 세대)
        └── meta.json                 입력·범위·모델·장치·슬롯별 길이와 해시. 마지막에 쓴다

- 폴더마다 meta.json이 있어야 결과로 본다. 만드는 동안은 .tmp- 폴더에 두고, 다시 읽어 확인한 뒤 이름을 바꾼다
- region.json이나 자동 저장에 파형을 넣지 않는다. 구버전은 이 폴더를 읽지 않고 지우지도 않는다
- cache/ 밖이라 '캐시 비우기'로 지워지지 않는다. 모델 폴더를 지워도 재생·내보내기를 할 수 있다
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from amp.core.errors import ProjectFormatError
from amp.core.fileio import atomic_write_bytes, long_path, storage_error

log = logging.getLogger(__name__)
FOLDER, META, VOICES, TMP = "separations", "meta.json", "voices.json", ".tmp-"
SCHEMA = 1
OK, GONE, CHANGED = "ok", "gone", "changed"
FILE_LABELS = {OK: "정상", GONE: "파일 없음", CHANGED: "파일이 바뀌었거나 깨짐"}


@dataclass(frozen=True, eq=False)
class Separation:
    sid: str
    folder: Path
    meta: dict

    take_name, wave_label = "pitch", "분리 파형"  # 다시 채보한 결과의 파일 이름과 입력 이름표 (경계 보정본은 다르다)

    @property
    def start(self) -> float:
        return float(self.meta["start"])

    @property
    def end(self) -> float:
        return float(self.meta["end"])

    @property
    def sample_rate(self) -> int:
        return int(self.meta["sample_rate"])

    @property
    def frames(self) -> int:
        return int(self.meta["frames"])

    @property
    def offset(self) -> int:
        """구간이 시작하는 입력 소리의 샘플 번호."""
        return int(self.meta["window"]["selection"][0])

    @property
    def slots(self) -> list[dict]:
        return self.meta["slots"]

    def path(self, slot: int) -> Path:
        return self.folder / self.slots[slot]["file"]

    def file_state(self, slot: int) -> str:
        """있는지와 크기만 본다. 내용은 읽을 때 해시로 확인한다."""
        try:
            return OK if os.stat(long_path(self.path(slot))).st_size == self.slots[slot]["bytes"] else CHANGED
        except OSError:
            return GONE

    def wave_file(self, slot: int, folder: Path) -> Path:
        """작업 프로세스에 넘길 슬롯 파형 파일. folder: 파일을 만들어야 할 때 쓸 임시 폴더."""
        return self.path(slot)

    def _wav(self, rec: dict, name: str) -> np.ndarray:
        import io

        import soundfile as sf

        try:
            with open(long_path(self.folder / rec["file"]), "rb") as f:
                data = f.read()
        except OSError as e:
            raise ProjectFormatError(f"{name}을 읽지 못했습니다. 지웠거나 옮겼다면 다시 분리해 주세요.") from e
        if hashlib.sha256(data).hexdigest() != rec["sha256"]:
            raise ProjectFormatError(f"{name}이 저장할 때와 다릅니다. 다시 분리해 주세요.")
        return sf.read(io.BytesIO(data), dtype="float32")[0]

    def read(self, slot: int) -> np.ndarray:
        """슬롯 파형 (frames,) float32. 저장할 때와 내용이 다르면 ProjectFormatError."""
        return self._wav(self.slots[slot], f"슬롯 {slot + 1}의 분리 파일")

    def read_mix(self) -> np.ndarray:
        """모델에 넣은 보컬의 같은 구간 (모노)."""
        return self._wav(self.meta["mix"], "분리에 쓴 보컬의 사본 파일")

    def result(self):
        """분리에 쓴 F0의 화음 결과(RegionResult)."""
        from amp.project import harmony_io

        with open(long_path(self.folder / "result.npz"), "rb") as f, open(long_path(self.folder / "result.json"), encoding="utf-8") as g:
            return harmony_io.result_from_bytes(f.read(), json.load(g))


def root_of(harmony: Path) -> Path:
    return Path(harmony) / FOLDER


def load(folder: Path) -> Separation:
    """폴더 하나. meta.json이 없거나 모양이 다르면 ProjectFormatError."""
    try:
        with open(long_path(folder / META), encoding="utf-8") as f:
            m = json.load(f)
        if int(m["schema"]) > SCHEMA:
            raise ProjectFormatError(f"더 새로운 버전에서 만든 분리 결과입니다: {folder.name}")
        s = Separation(folder.name, Path(folder), m)
        _ = s.start, s.end, s.sample_rate, s.frames, s.offset, [(x["file"], x["sha256"], x["bytes"], x["voiced_s"]) for x in s.slots], m["key"], m["input"]["hash"]
        if any(Path(x["file"]).name != x["file"] for x in (*s.slots, m["mix"])):
            raise ValueError("파일 이름")
        return s
    except ProjectFormatError:
        raise
    except (OSError, ValueError, KeyError, TypeError, IndexError) as e:
        raise ProjectFormatError(f"분리 결과를 읽지 못했습니다: {Path(folder).name}") from e


def listing(harmony: Path, warnings: list[str] | None = None) -> list[Separation]:
    """보관한 결과, 새로 만든 것부터. 읽지 못한 폴더는 경고만 남기고 그대로 둔다."""
    root, out = root_of(harmony), []
    for d in sorted(root.iterdir()) if root.is_dir() else ():
        if d.name.startswith(".") or not d.is_dir():
            continue
        try:
            out.append(load(d))
        except ProjectFormatError as e:
            log.warning("%s", e)
            if warnings is not None:
                warnings.append(str(e))
    return sorted(out, key=lambda s: str(s.meta.get("created", "")), reverse=True)


def find(harmony: Path, key: dict) -> Separation | None:
    """같은 조건으로 만든 온전한 결과."""
    return next((s for s in listing(harmony) if s.meta["key"] == key and all(s.file_state(i) == OK for i in range(len(s.slots)))), None)


def begin(harmony: Path) -> Path:
    """만드는 동안 쓸 폴더. 목록에 나오지 않는다."""
    d = root_of(harmony) / f"{TMP}{uuid.uuid4().hex[:10]}"
    try:
        os.makedirs(long_path(d))
    except OSError as e:
        raise storage_error(e, d) from e
    return d


def verify(folder: Path, meta: dict) -> None:
    """쓴 파일을 다시 읽어 형식·길이·값·해시를 본다. 다르면 ProjectFormatError."""
    import soundfile as sf

    s = Separation(folder.name, folder, meta)
    for rec, x in [(s.meta["mix"], s.read_mix()), *((s.slots[i], s.read(i)) for i in range(len(s.slots)))]:
        info = sf.info(long_path(s.folder / rec["file"]))
        if x.shape != (s.frames,) or info.samplerate != s.sample_rate or info.subtype != "FLOAT" or not np.isfinite(x).all():
            raise ProjectFormatError(f"{rec['file']}을 다시 읽은 내용이 다릅니다.")
    s.result()


def publish(tmp: Path, meta: dict, harmony: Path) -> Separation:
    """확인을 끝낸 폴더를 목록에 올린다. meta.json을 마지막에 쓰고 이름을 한 번에 바꾼다."""
    verify(tmp, meta)
    sid = f"sep_{uuid.uuid4().hex[:10]}"
    atomic_write_bytes(tmp / META, json.dumps(meta, ensure_ascii=False, allow_nan=False, indent=1).encode("utf-8"))
    dst = root_of(harmony) / sid
    try:
        os.replace(long_path(tmp), long_path(dst))
    except OSError as e:
        raise storage_error(e, dst) from e
    return load(dst)


def discard(tmp: Path) -> None:
    shutil.rmtree(long_path(tmp), ignore_errors=True)


def remove(s: Separation) -> None:
    """사용자가 확인하고 지울 때만 부른다. 먼저 목록에서 빼고 지운다."""
    away = s.folder.with_name(f"{TMP}gone-{uuid.uuid4().hex[:8]}")
    try:
        os.replace(long_path(s.folder), long_path(away))
    except OSError as e:
        raise storage_error(e, s.folder) from e
    discard(away)


# --- 분리 파형을 다시 채보한 결과 --------------------------------------------------------------


def _take(s: Separation, slot: int) -> tuple[Path, Path]:
    return s.folder / f"{s.take_name}_{slot + 1}.npz", s.folder / f"{s.take_name}_{slot + 1}.json"


def save_take(s: Separation, slot: int, key: dict, result) -> None:
    from amp.project import harmony_io

    npz, js = harmony_io.result_to_bytes(result)
    a, b = _take(s, slot)
    atomic_write_bytes(a, npz)
    atomic_write_bytes(b, json.dumps({"schema": SCHEMA, "key": key, "npz_sha256": hashlib.sha256(npz).hexdigest(), "result": json.loads(js)},
                                     ensure_ascii=False).encode("utf-8"))  # 나중에 쓴다. 해시가 맞아야 읽는다


def load_take(s: Separation, slot: int, key: dict | None = None):
    """다시 채보한 결과(RegionResult). 없거나, 깨졌거나, key(설정·버전)가 다르면 None."""
    from amp.project import harmony_io

    a, b = _take(s, slot)
    try:
        with open(long_path(a), "rb") as f, open(long_path(b), encoding="utf-8") as g:
            npz, d = f.read(), json.load(g)
        if d["npz_sha256"] != hashlib.sha256(npz).hexdigest() or (key is not None and d["key"] != key):
            return None
        return harmony_io.result_from_bytes(npz, d["result"])
    except (OSError, ValueError, KeyError, TypeError, ProjectFormatError):
        return None


# --- 슬롯과 편집 성부의 대응 -----------------------------------------------------------------


def read_map(s: Separation) -> dict[str, dict]:
    """{구간 id: {"voices": {슬롯: 성부 id}, "auto": bool}}. 파일이 깨졌으면 직전 백업을 읽는다."""
    for p in (s.folder / VOICES, s.folder / (VOICES + ".bak")):
        try:
            with open(long_path(p), encoding="utf-8") as f:
                d = json.load(f)
            return {str(r): {"voices": {int(k): str(v) for k, v in x["voices"].items() if 0 <= int(k) < len(s.slots)}, "auto": bool(x.get("auto"))}
                    for r, x in d["regions"].items()}
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    return {}


def write_map(s: Separation, region_id: str, voices: dict[int, str], auto: bool = False) -> None:
    """한 성부에는 슬롯 하나만 잇는다."""
    if len(set(voices.values())) != len(voices):
        raise ValueError("한 성부에 슬롯을 둘 이상 이을 수 없습니다.")
    d = read_map(s)
    d[region_id] = {"voices": {str(k): v for k, v in sorted(voices.items())}, "auto": auto}
    body = {"schema": SCHEMA, "regions": {r: {"voices": {str(k): v for k, v in x["voices"].items()}, "auto": x["auto"]} for r, x in d.items()}}
    atomic_write_bytes(s.folder / VOICES, json.dumps(body, ensure_ascii=False, indent=1).encode("utf-8"), backup=True)
