"""분리한 성부 파형을 WAV로 내보낸다 (v0.7.5). Qt 비의존.

- 여기서 나오는 파일은 모델이 추정한 파형이다. 음표·피치로 만든 합성 가이드(harmony_export의 WAV)와는 다른 결과이고, 분리하지 못했을 때 가이드로 대신하지 않는다.
  파일명은 Voice_01_separated.wav, 저장 자리는 exports/separated/, 목록은 separated_manifest.json이다 (가이드는 Voice_01_guide.wav, exports/harmony/)
- 길이: 선택 구간 기준이면 정확히 고른 샘플 수, 원곡 기준이면 원곡 전체 길이이고 구간 밖은 0이다. 성부별로 앞뒤 무음을 자르지 않는다
- 음량: 성부마다 따로 맞추지 않는다. 정수 PCM에서 넘칠 값이 있으면 모든 파일에 같은 감쇠를 쓰며, 부르는 쪽이 미리 승인을 받아야 한다
- 임시 이름으로 쓰고 다시 읽어 확인한 뒤 이름을 바꾼다. 하나라도 어긋나면 아무것도 남기지 않는다
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from amp.core.errors import AnalysisCancelled, EditError, StorageError
from amp.core.fileio import _replace, long_path, storage_error
from amp.core.result_meta import now_iso

FLOAT32, PCM24, PCM16 = "float32", "pcm24", "pcm16"
FORMATS = {FLOAT32: "WAV 32비트 부동소수점 (내부 파형 그대로)", PCM24: "WAV 24비트 PCM", PCM16: "WAV 16비트 PCM"}
SELECTION, SONG = "selection", "song"
BASES = {SELECTION: "선택 구간 (고른 길이 그대로)", SONG: "원곡 전체 길이 (구간 밖은 무음)"}
_SUBTYPE = {FLOAT32: ("FLOAT", 4), PCM24: ("PCM_24", 3), PCM16: ("PCM_16", 2)}
MANIFEST, FIXED_MANIFEST = "separated_manifest.json", "separated_fixed_manifest.json"
SUFFIX, FIXED_SUFFIX = "_separated.wav", "_separated_fixed.wav"
WAVEFORMS = {False: "분리한 원본 그대로", True: "30초 경계의 클릭을 고친 보정본 (실험)"}
NOTICE = "분리 모델이 추정한 파형입니다. 가수별 원래 녹음이 아니며 다른 성부가 섞이거나 빠질 수 있습니다"
TMP = ".sonatlas-"


@dataclass(frozen=True)
class Item:
    """내보낼 파일 하나."""

    slot: int  # 모델의 슬롯 (0부터)
    number: int  # 파일명의 번호
    voice_id: str = ""  # 이어 둔 편집 성부. 없으면 ''
    voice_name: str = ""
    sounding: bool = True
    fixed: bool = False  # 경계 보정본. 원본과 이름이 달라 서로 덮어쓰지 않는다

    @property
    def file(self) -> str:
        return f"Voice_{self.number:02d}{FIXED_SUFFIX if self.fixed else SUFFIX}"

    @property
    def label(self) -> str:
        return f"슬롯 {self.slot + 1} → " + (self.voice_name or "이어 둔 성부 없음") + f" → {self.file}"


def items(slots: list[dict], voices: list[tuple[str, str]], mapping: dict[int, str], fixed: bool = False) -> list[Item]:
    """슬롯마다 파일 하나. voices: 작업본 성부의 (id, 이름), 순서대로. 이은 슬롯은 그 성부의 번호를, 나머지는 성부 수 다음 번호를 쓴다 (소리가 있는 슬롯부터)."""
    ids = [v for v, _n in voices]
    names = dict(voices)
    linked = {s: v for s, v in mapping.items() if v in names}
    free = iter(range(len(ids) + 1, len(ids) + len(slots) + 1))
    out = [Item(x["slot"], ids.index(linked[x["slot"]]) + 1 if x["slot"] in linked else next(free), linked.get(x["slot"], ""), names.get(linked.get(x["slot"], ""), ""),
                bool(x["sounding"]), fixed) for x in sorted(slots, key=lambda x: not x["sounding"])]
    return sorted(out, key=lambda i: i.number)


def length(s, basis: str, song_duration: float) -> tuple[int, int]:
    """(파일의 프레임 수, 파일에서 구간이 시작하는 프레임)."""
    if basis == SELECTION:
        return s.frames, 0
    return max(int(round(song_duration * s.sample_rate)), s.offset + s.frames), s.offset


def size_bytes(count: int, frames: int, fmt: str) -> int:
    return count * (frames * _SUBTYPE[fmt][1] + 128) + 16384


def pcm_cut_db(peaks: list[float], fmt: str) -> float:
    """정수 PCM에서 넘치지 않으려면 모든 파일에 똑같이 줄여야 하는 양 (dB, 0.1 단위로 올림). 넘치지 않으면 0."""
    peak = max(peaks, default=0.0)
    return 0.0 if fmt == FLOAT32 or peak < 1.0 else math.ceil(20 * math.log10(peak * (1 + 1e-4)) * 10 + 1e-9) / 10


def manifest_of(fixed: bool) -> str:
    return FIXED_MANIFEST if fixed else MANIFEST


def conflicts(folder: str | os.PathLike, chosen: list[Item]) -> list[str]:
    return [n for n in (*(i.file for i in chosen), *sorted({manifest_of(i.fixed) for i in chosen})) if os.path.exists(long_path(Path(folder) / n))]


def _encode(y: np.ndarray, sr: int, fmt: str) -> bytes:
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV", subtype=_SUBTYPE[fmt][0])
    return buf.getvalue()


def _db(y: np.ndarray) -> float | None:
    p = float(np.mean(np.square(y, dtype=np.float64))) if len(y) else 0.0
    return round(10 * math.log10(p), 2) if p > 1e-14 else None


def _recheck(path: Path, want: np.ndarray, sr: int, fmt: str, start: int, n: int) -> dict:
    """쓴 파일을 다시 읽어 견준다. 다르면 StorageError."""
    import soundfile as sf

    with open(long_path(path), "rb") as f:
        data = f.read()
    info = sf.info(io.BytesIO(data))
    y = sf.read(io.BytesIO(data), dtype="float64")[0]
    tol = 0.0 if fmt == FLOAT32 else 1.01 / 2 ** (8 * _SUBTYPE[fmt][1] - 1)
    why = ("샘플레이트" if info.samplerate != sr else "형식" if info.subtype != _SUBTYPE[fmt][0] or info.channels != 1 else "길이" if y.shape != want.shape else
           "구간 밖의 무음" if np.any(y[:start]) or np.any(y[start + n:]) else "값" if np.abs(y - want).max(initial=0.0) > tol else "")
    if why:
        raise StorageError(f"쓴 파일을 다시 읽은 {why}이(가) 달라 내보내기를 멈췄습니다: {path.name}")
    return {"sample_rate": sr, "frames": len(y), "subtype": info.subtype, "silent_before": start, "silent_after": len(y) - start - n, "rms_db": _db(y[start:start + n]),
            "peak": round(float(np.abs(y).max(initial=0.0)), 6), "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


def export(s, chosen: list[Item], folder: str | os.PathLike, fmt: str = FLOAT32, basis: str = SELECTION, song_duration: float = 0.0, cut_db: float = 0.0,
           overwrite: bool = False, title: str = "", progress=None, is_cancelled=None) -> dict:
    """고른 슬롯을 folder에 쓴다 → 목록(manifest)의 내용. cut_db: 승인받은 공통 감쇠. overwrite: 같은 이름의 파일을 바꿔도 된다고 확인받았는가."""
    report = progress or (lambda f, m: None)
    if not chosen:
        raise EditError("내보낼 성부를 고르세요.")
    if fmt not in FORMATS or basis not in BASES:
        raise ValueError("알 수 없는 형식")
    fix = getattr(s, "fix", None)
    if any(i.fixed != (fix is not None) for i in chosen):  # 고른 것과 다른 파형을 쓰지 않는다
        raise EditError("고른 파형(원본·보정본)과 내보낼 목록이 다릅니다. 창을 닫고 다시 여세요.")
    folder = Path(folder)
    total, start = length(s, basis, song_duration)
    waves = {i.slot: s.read(i.slot) for i in chosen}  # 여기서 저장할 때와 같은 파일인지 확인한다
    need = pcm_cut_db([float(np.abs(y).max(initial=0.0)) for y in waves.values()], fmt)
    if need > cut_db + 1e-9:
        raise EditError(f"{FORMATS[fmt]}에서 소리가 넘칩니다. 모든 파일을 {need:.1f}dB 줄이는 데 동의하거나 32비트 부동소수점을 고르세요.")
    made = not folder.exists()
    tag, tmps, done, ok = f"{TMP}{uuid.uuid4().hex[:8]}-", [], [], False

    def put(name: str, data: bytes) -> Path:
        p = folder / (tag + name)
        tmps.append((p, folder / name))
        with open(long_path(p), "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        return p

    try:
        os.makedirs(long_path(folder), exist_ok=True)
        free, size = shutil.disk_usage(folder).free, size_bytes(len(chosen), total, fmt)
        if free < size * 1.05:
            raise StorageError(f"디스크 공간이 모자랍니다. 약 {size / 1e6:.0f}MB가 필요하고 {free / 1e6:.0f}MB가 남아 있습니다.")
        files = []
        for k, i in enumerate(chosen):
            if is_cancelled and is_cancelled():
                raise AnalysisCancelled("내보내기를 취소했습니다.")
            report(k / len(chosen), f"{i.file} 쓰는 중")
            y = np.zeros(total, np.float32)
            y[start:start + s.frames] = waves[i.slot] if not cut_db else waves[i.slot] * np.float32(10 ** (-cut_db / 20))
            check = _recheck(put(i.file, _encode(y, s.sample_rate, fmt)), y, s.sample_rate, fmt, start, s.frames)
            files.append({"file": i.file, "slot": i.slot + 1, "voice_number": i.number, "voice_name": i.voice_name, "sounding": i.sounding, **check})
        m = s.meta["model"]
        doc = {"schema": "sonatlas.separated_wav", "schema_version": 1, "kind": "separated", "about": NOTICE, "title": title, "created": now_iso(),
               "separation": s.sid, "start_s": s.start, "end_s": s.end, "basis": basis, "offset_samples": s.offset, "sample_rate": s.sample_rate, "format": FORMATS[fmt],
               "common_cut_db": cut_db, "normalized": False, "model": m, "input": {"kind": s.meta["input"]["kind"], "label": s.meta["input"]["label"]},
               "residual_db": s.meta.get("residual_db"), "residual_note": "잔차는 분리에 쓴 보컬에서 다섯 슬롯의 합을 뺀 값입니다. 반주나 제거된 성부를 뜻하지 않습니다",
               "waveform": WAVEFORMS[fix is not None], "files": files}
        if fix is not None:
            doc["boundary_fix"] = {"source": fix["source"]["separation"], "created": fix["created"], "setting": fix["setting"], "patches": [{**p, "slot": p["slot"] + 1} for p in fix["patches"]],
                                   "left": [{"t": x["t"], "slot": x["slot"] + 1, "state": x["state"], "why": x["why"]} for x in fix["log"] if x["state"] != "applied"]}
        put(manifest_of(fix is not None), json.dumps(doc, ensure_ascii=False, indent=1).encode("utf-8"))
        hit = conflicts(folder, chosen)
        if hit and not overwrite:
            raise EditError(f"같은 이름의 파일이 이미 있어 저장하지 않았습니다: {', '.join(hit)}")
        if is_cancelled and is_cancelled():
            raise AnalysisCancelled("내보내기를 취소했습니다.")
        try:
            for a, b in tmps:
                old = folder / (tag + "old-" + b.name) if os.path.exists(long_path(b)) else None
                if old is not None:
                    _replace(long_path(b), long_path(old))
                done.append((b, old))
                _replace(long_path(a), long_path(b))
        except OSError:  # 도중에 막히면 (다른 프로그램이 파일을 열고 있는 경우 등) 바꾼 것을 되돌린다
            for b, old in reversed(done):
                if old is not None:
                    os.replace(long_path(old), long_path(b))
                elif os.path.exists(long_path(b)):
                    os.unlink(long_path(b))
            raise
        for _b, old in done:
            if old is not None:
                os.unlink(long_path(old))
        tmps, ok = [], True
    except OSError as e:
        raise storage_error(e, folder) from e
    finally:
        for a, _b in tmps:
            try:
                os.unlink(long_path(a))
            except OSError:
                pass
        if made and not ok:
            try:
                os.rmdir(long_path(folder))  # 새로 만든 빈 폴더만 지운다
            except OSError:
                pass
    report(1.0, f"파일 {len(files)}개")
    return doc
