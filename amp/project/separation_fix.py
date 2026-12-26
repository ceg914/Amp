"""분리 결과의 '경계 클릭 보정본' 보관 (v0.7.5.2, 실험). Qt·PyTorch 비의존.

    separations/sep_0123456789/
        ├── fix.npz                    고친 조각만 (슬롯마다 몇십 ms, float32)
        ├── fix.json                   원본 슬롯의 해시, 입력·모델, 설정·판, 자리, 적용·보류·실패 기록, 고친 파형의 해시. 나중에 쓴다
        └── fixed_pitch_1.npz, .json   보정본을 다시 채보한 결과 (원본의 pitch_1과 따로)

- slot_N.wav와 meta.json은 읽기만 한다. 보정한 파형 전체를 저장하지 않고 부를 때마다 원본에 조각을 끼워 만든다
- 원본의 해시가 기록과 다르거나, 조각이 깨졌거나, 만든 파형이 저장할 때와 다르면 오류를 낸다. 원본을 대신 내주지 않는다
- 고친 자리가 하나도 없으면 저장하지 않는다. 구버전은 이 파일을 읽지 않고, 분리 결과를 지우면 함께 지워진다
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from amp.core.errors import ProjectFormatError
from amp.core.fileio import atomic_write_bytes, long_path, storage_error
from amp.core.result_meta import now_iso
from amp.project import separation_store as SS

log = logging.getLogger(__name__)
JSON, NPZ, TAKES = "fix.json", "fix.npz", "fixed_pitch"
SCHEMA, TAG = 1, "+fix"
BAD = "경계 보정본을 읽지 못했습니다. 원본 분리 결과는 그대로 있습니다. '경계 클릭 고치기'로 다시 만들 수 있습니다."


def sha(y: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(y, np.float32).tobytes()).hexdigest()


@dataclass(frozen=True, eq=False)
class Fixed(SS.Separation):
    """원본 분리 결과에 조각을 끼운 것. 듣기·내보내기·다시 채보가 원본과 같은 방법으로 읽는다. 음표·F0·슬롯 대응은 원본의 것이다."""

    base: SS.Separation = field(repr=False)
    fix: dict = field(repr=False)

    take_name, wave_label = TAKES, "경계 보정본"

    @property
    def patches(self) -> list[dict]:
        return self.fix["patches"]

    def path(self, slot: int) -> Path:
        raise ProjectFormatError("보정본은 파일 하나로 저장돼 있지 않습니다.")  # 원본의 경로를 내주면 고치지 않은 소리를 쓰게 된다

    def file_state(self, slot: int) -> str:
        return self.base.file_state(slot) if all(os.path.isfile(long_path(self.folder / n)) for n in (JSON, NPZ)) else SS.GONE

    def read(self, slot: int) -> np.ndarray:
        y = self.base.read(slot).copy()
        try:
            with open(long_path(self.folder / NPZ), "rb") as f:
                data = f.read()
            if hashlib.sha256(data).hexdigest() != self.fix["npz_sha256"] or self.base.slots[slot]["sha256"] != self.fix["source"]["slots"][slot]:
                raise ProjectFormatError(BAD)
            with np.load(io.BytesIO(data), allow_pickle=False) as z:
                for k, p in enumerate(self.patches):
                    if p["slot"] == slot:
                        y[p["from"]:p["to"]] = z[f"p{k}"]
        except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
            raise ProjectFormatError(BAD) from e
        if sha(y) != self.fix["slots"][slot]["wave_sha256"]:
            raise ProjectFormatError(BAD)
        return y

    def wave_file(self, slot: int, folder: Path) -> Path:
        import soundfile as sf

        p = Path(folder) / f"fixed_{slot + 1}.wav"
        sf.write(long_path(p), self.read(slot), self.sample_rate, format="WAV", subtype="FLOAT")
        return p


def _view(s: SS.Separation, d: dict) -> Fixed:
    slots = [{**x, "sha256": y["wave_sha256"], "peak": y["peak"], "rms_db": y["rms_db"]} for x, y in zip(s.slots, d["slots"], strict=True)]
    return Fixed(s.sid + TAG, s.folder, {**s.meta, "slots": slots, "doubts": d["doubts"], "residual_db": d["residual_db"], "created": d["created"]}, s, d)


def exists(s: SS.Separation) -> bool:
    return os.path.exists(long_path(s.folder / JSON))


def load(s: SS.Separation) -> Fixed:
    """보관한 보정본. 없거나, 깨졌거나, 다른 원본의 것이면 ProjectFormatError. 파형은 읽을 때 확인한다."""
    try:
        with open(long_path(s.folder / JSON), encoding="utf-8") as f:
            d = json.load(f)
        if int(d["schema"]) > SCHEMA:
            raise ProjectFormatError("더 새로운 버전에서 만든 경계 보정본입니다. 원본 분리 결과는 그대로 쓸 수 있습니다.")
        if d["source"]["separation"] != s.sid or d["source"]["slots"] != [x["sha256"] for x in s.slots] or d["source"]["mix"] != s.meta["mix"]["sha256"]:
            raise ValueError("다른 원본")
        if not d["patches"] or any(not (0 <= p["slot"] < len(s.slots) and 0 <= p["from"] < p["to"] <= s.frames) for p in d["patches"]):
            raise ValueError("고친 자리")
        _ = d["npz_sha256"], d["setting"]["version"], [(x["state"], x["why"], x["t"]) for x in d["log"]]
        return _view(s, d)
    except ProjectFormatError:
        raise
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as e:
        raise ProjectFormatError(BAD) from e


def save(s: SS.Separation, patches, log_rows: list[dict], setting: dict, waves: np.ndarray, doubts: list[dict], residual_db: float) -> Fixed:
    """고친 조각을 원본 옆에 쓴다. 다시 읽어 waves와 같은지 확인한 뒤에만 남긴다. 고친 자리가 없으면 ValueError."""
    if not patches:
        raise ValueError("고친 자리가 없습니다.")
    buf = io.BytesIO()
    np.savez_compressed(buf, **{f"p{k}": p.y for k, p in enumerate(patches)})
    level = lambda y: round(float(10 * np.log10(np.mean(np.square(y, dtype=np.float64)) + 1e-20)), 1)
    d = {"schema": SCHEMA, "created": now_iso(), "kind": "boundary_fix", "experimental": True, "setting": setting,
         "source": {"separation": s.sid, "slots": [x["sha256"] for x in s.slots], "mix": s.meta["mix"]["sha256"], "input": s.meta["input"]["hash"], "model": s.meta["model"], "key": s.meta["key"]},
         "patches": [{"slot": p.slot, "at": p.at, "from": p.start, "to": p.end} for p in patches], "log": log_rows, "npz_sha256": hashlib.sha256(buf.getvalue()).hexdigest(),
         "slots": [{"wave_sha256": sha(y), "peak": round(float(np.abs(y).max(initial=0.0)), 6), "rms_db": level(y)} for y in waves], "doubts": doubts, "residual_db": residual_db}
    old = [(s.folder / n, _bytes(s.folder / n)) for n in (NPZ, JSON)]
    try:
        atomic_write_bytes(s.folder / NPZ, buf.getvalue())
        atomic_write_bytes(s.folder / JSON, json.dumps(d, ensure_ascii=False, allow_nan=False, indent=1).encode("utf-8"))
        got = load(s)
        if not all(np.array_equal(got.read(i), y) for i, y in enumerate(waves)):
            raise ProjectFormatError("쓴 보정본을 다시 읽은 내용이 다릅니다.")
        return got
    except BaseException:  # 쓰다가 막히면 앞의 상태로 되돌린다
        for p, data in old:
            try:
                atomic_write_bytes(p, data) if data is not None else p.unlink(missing_ok=True)
            except OSError:
                log.exception("보정본을 되돌리지 못했습니다")
        raise


def _bytes(p: Path) -> bytes | None:
    try:
        with open(long_path(p), "rb") as f:
            return f.read()
    except OSError:
        return None


def remove(s: SS.Separation) -> None:
    """보정본과 그것을 다시 채보한 결과만 지운다. 원본은 그대로다. 사용자가 확인하고 지울 때만 부른다."""
    try:
        for n in (JSON, NPZ, *(f"{TAKES}_{i + 1}.{e}" for i in range(len(s.slots)) for e in ("json", "npz"))):
            Path(long_path(s.folder / n)).unlink(missing_ok=True)
    except OSError as e:
        raise storage_error(e, s.folder) from e
