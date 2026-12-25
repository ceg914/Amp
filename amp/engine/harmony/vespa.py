"""성부 음원 분리 모델(VESPA + M0TET PQ-STFT)의 폴더 검사와 정해진 값 (v0.7.5). numpy만 쓰고 PyTorch를 불러오지 않는다.

모델은 두 부분이고 파일도 두 곳에서 받는다.
- 채보기: solbon1212/m0tet 저장소의 맨 위에 있는 PQ-STFT 가중치. 화음 분석에 쓰는 linear 폴더와 이름이 같은 다른 파일이다
- 분리 헤드: solbon1212/vespa 저장소의 head 폴더
둘 다 있어야 분리할 수 있다. linear만 있으면 무엇이 빠졌는지 적고, linear로 대신하지 않는다. 내려받지 않는다.
linear의 폴더 설정·해시·캐시 키는 m0tet.py에 있고 여기서 건드리지 않는다.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from amp.engine.harmony import m0tet as M
from amp.engine.harmony.m0tet import BROKEN, FILES_OK, MISSING, NOT_SET, WRONG_FOLDER, Folder, ModelError

CODE, CODE_COMMIT = "Junst/vespa", "fcde7bfbd0ccf0e1ed90c166fc0736ac98057f35"  # 옮겨 온 공식 코드
PORT_VERSION = "1"  # vespa_model.py의 계산이 바뀌면 올린다 (캐시 키)
RATE, HOP, SEGMENT_HOPS, SLOTS, VOICING = M.RATE, M.HOP, M.SEGMENT_HOPS, M.SLOTS, M.VOICING
N_FFT = 2048
SHORT = 8192  # 조각이 이 샘플 수 이하면 공식 코드의 16384 STFT가 오류로 끝난다
LEAD_HOPS = 172  # 마지막 조각이 짧을 때 앞에서 함께 읽는 길이 (0.998초)
MIN_ACTIVE = 0.02  # 공식 기본값: 유성 프레임이 2% 이상인 슬롯이 '활성'
LICENSE_NOTE = M.WEIGHTS_LICENSE


@dataclass(frozen=True)
class Part:
    """모델 구성 요소 하나."""

    key: str
    name: str
    repo: str
    revision: str
    sha256: str  # 공개된 값과 받은 파일에서 계산한 값이 같다
    size: int
    files: tuple[str, ...]  # 첫 번째가 가중치
    where: str  # 저장소 안의 자리


TRANSCRIBER = Part("transcriber", "M0TET PQ-STFT 채보기", M.WEIGHTS, M.WEIGHTS_REVISION, "11146077de012b896a43271985dc4309cd9df83a52d54b881bcd1b8b4cf38399", 78_176_412,
                   M.FILES, "저장소 맨 위")
HEAD = Part("head", "VESPA 분리 헤드", "solbon1212/vespa", "08e1ae1386e04ef4d4130cb025641bd99cb32621", "c1b072d17a844e51edc7e0d55f0f7493a5e6c3bc32634c3b8fb9b56865e91fc6",
            14_208_984, ("model.safetensors", "config.json"), "head 폴더")
PARTS = (TRANSCRIBER, HEAD)
# 옮긴 계산이 다루는 구조. 설정 파일의 값이 다르면 실행하지 않는다
CONFIG = {
    "data": {"sample_rate": RATE},
    "features": {"hop_length": HOP, "scales": [4096, 16384], "harmonics": [1.0], "blend_mode": "concat", "use_phase": True},
    "model": M.CONFIG["model"],
}
HEAD_CONFIG = {"n_fft": N_FFT, "hidden": 512, "temporal": "lstm", "n_temporal": 2, "mask_type": "mag"}


# --- 폴더 -----------------------------------------------------------------------------------


def _files(part: Part, d: Path) -> Folder:
    missing = [n for n in part.files if not (d / n).is_file()]
    if missing:
        return Folder(MISSING, f"{part.name}에 없는 파일: {', '.join(missing)}", str(d))
    sizes = tuple((n, (d / n).stat().st_size) for n in part.files)
    try:
        why = M._check_safetensors(d / part.files[0])
        if why:
            return Folder(BROKEN, f"{part.files[0]}: {why}. 다시 받아 주세요.", str(d), sizes)
        size = sizes[0][1]
        if size != part.size:
            return Folder(BROKEN, f"{part.files[0]}의 크기({size:,}바이트)가 확인해 둔 {part.name} 파일({part.size:,}바이트)과 다릅니다. 다른 모델이거나 받다가 끊긴 파일입니다.",
                          str(d), sizes)
        text = (d / part.files[1]).read_text(encoding="utf-8")
        check_config(text) if part is TRANSCRIBER else check_head_config(text)
    except UnicodeDecodeError:
        return Folder(BROKEN, "설정 파일의 글자를 읽지 못했습니다. 다시 받아 주세요.", str(d), sizes)
    except ModelError as e:
        return Folder(BROKEN, str(e), str(d), sizes)
    except OSError as e:
        return Folder(BROKEN, f"파일을 읽지 못했습니다: {e.strerror or e}", str(d), sizes)
    return Folder(FILES_OK, "필요한 파일이 있고 크기와 설정이 맞습니다. 내용은 실행할 때 해시로 확인합니다.", str(d), sizes)


def _size(p: Path) -> int:
    try:
        return p.stat().st_size if p.is_file() else -1
    except OSError:
        return -1


def inspect_transcriber(path: str | os.PathLike | None) -> Folder:
    """PQ-STFT 가중치가 바로 들어 있는 폴더 (solbon1212/m0tet를 통째로 받은 폴더면 그 맨 위)."""
    ask = f"{TRANSCRIBER.repo} 저장소의 맨 위에 있는 파일 3개({', '.join(TRANSCRIBER.files)})가 든 폴더를 골라 주세요."
    if not path:
        return Folder(NOT_SET, f"PQ-STFT 폴더를 정하지 않았습니다. {ask}")
    p = Path(path)
    if not p.is_dir():
        return Folder(MISSING, "고른 폴더가 없습니다. 옮겼거나 지웠다면 다시 골라 주세요.")
    w = TRANSCRIBER.files[0]
    if _size(p / w) == M.WEIGHTS_SIZE:
        up = p.parent
        if _size(up / w) == TRANSCRIBER.size:
            return _files(TRANSCRIBER, up)  # 통째로 받은 폴더에서 linear를 골랐다
        return Folder(WRONG_FOLDER, f"이 폴더에는 화음 분석용 linear 가중치만 있습니다. 성부 분리에는 PQ-STFT 가중치가 따로 필요합니다. {ask}", str(p))
    if _size(p / w) < 0:
        if _size(p / M.SUBFOLDER / w) == M.WEIGHTS_SIZE:
            return Folder(WRONG_FOLDER, f"이 폴더에는 linear만 있고 맨 위의 PQ-STFT 가중치가 없습니다. {ask}", str(p))
        if _size(p / "head" / w) == HEAD.size:
            return Folder(WRONG_FOLDER, f"VESPA 분리 헤드의 폴더입니다. {ask}", str(p))
        return Folder(WRONG_FOLDER, f"이 폴더에 {w}가 없습니다. {ask}", str(p))
    if _size(p / w) == HEAD.size:
        return Folder(WRONG_FOLDER, f"VESPA 분리 헤드의 폴더입니다. {ask}", str(p))
    return _files(TRANSCRIBER, p)


def inspect_head(path: str | os.PathLike | None) -> Folder:
    """분리 헤드가 든 head 폴더나 그 위 폴더."""
    ask = f"{HEAD.repo} 저장소의 head 폴더({', '.join(HEAD.files)})를 골라 주세요."
    if not path:
        return Folder(NOT_SET, f"VESPA 분리 헤드 폴더를 정하지 않았습니다. {ask}")
    p = Path(path)
    if not p.is_dir():
        return Folder(MISSING, "고른 폴더가 없습니다. 옮겼거나 지웠다면 다시 골라 주세요.")
    d = p / "head" if (p / "head").is_dir() and p.name.lower() != "head" else p
    size = _size(d / HEAD.files[0])
    if size in (M.WEIGHTS_SIZE, TRANSCRIBER.size):
        return Folder(WRONG_FOLDER, f"M0TET 채보기의 폴더입니다. {ask}", str(p))
    if size < 0 and not (d / HEAD.files[1]).is_file():
        return Folder(WRONG_FOLDER, f"이 폴더에 분리 헤드 파일이 없습니다. {ask}", str(p))
    return _files(HEAD, d)


def inspect(transcriber_dir, head_dir) -> dict[str, Folder]:
    return {TRANSCRIBER.key: inspect_transcriber(transcriber_dir), HEAD.key: inspect_head(head_dir)}


def missing_text(found: dict[str, Folder], linear_ok: bool = False) -> str:
    """분리할 수 없는 이유. 모두 있으면 ''."""
    bad = [f"{p.name}: {found[p.key].reason}" for p in PARTS if found[p.key].state != FILES_OK]
    if bad and linear_ok:
        bad.append("설치된 M0TET linear는 화음 분석에 계속 쓸 수 있지만 성부 분리에는 쓰지 않습니다.")
    return "\n".join(bad)


def require(transcriber_dir, head_dir) -> tuple[str, str]:
    """실행 직전 확인. (채보기 폴더, 헤드 폴더). 하나라도 없거나 다르면 이유를 담은 ModelError."""
    found = inspect(transcriber_dir, head_dir)
    why = missing_text(found)
    if why:
        raise ModelError("vespa_broken" if any(f.state == BROKEN for f in found.values()) else "vespa_missing", why)
    return found[TRANSCRIBER.key].path, found[HEAD.key].path


def check_config(text: str) -> None:
    """채보기의 train_config.yaml이 PQ-STFT 구성인지 본다. 다르면 ModelError."""
    import yaml

    try:
        got = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise ModelError("vespa_broken", "train_config.yaml을 읽지 못했습니다. 다시 받아 주세요.") from e
    got = got if isinstance(got, dict) else {}
    bad = [f"{a}.{k}" for a, d in CONFIG.items() for k, v in d.items() if (got.get(a) or {}).get(k) != v]
    if bad:
        raise ModelError("vespa_broken", f"train_config.yaml의 값이 PQ-STFT 설정과 다릅니다: {', '.join(bad[:6])}. 저장소 맨 위의 파일인지 확인해 주세요.")


def check_head_config(text: str) -> None:
    try:
        got = json.loads(text)
    except ValueError as e:
        raise ModelError("vespa_broken", "head/config.json이 JSON 형식이 아닙니다. 다시 받아 주세요.") from e
    bad = [k for k, v in HEAD_CONFIG.items() if not isinstance(got, dict) or got.get(k) != v]
    if bad:
        raise ModelError("vespa_broken", f"head/config.json의 값이 확인해 둔 설정과 다릅니다: {', '.join(bad)}. 다시 받아 주세요.")


def versions() -> dict:
    """캐시 키와 기록에 들어가는 값. 폴더 경로와 장치는 넣지 않는다."""
    return {"transcriber": TRANSCRIBER.sha256[:16], "head": HEAD.sha256[:16], "code": CODE_COMMIT[:12], "port": PORT_VERSION, "decoder": f"viterbi/{VOICING}/{SEGMENT_HOPS}"}


def record() -> dict:
    """결과에 남기는 모델 기록."""
    return {"code": CODE, "code_commit": CODE_COMMIT, "transcriber_code_commit": M.CODE_COMMIT, "port": PORT_VERSION, "weights_license": LICENSE_NOTE,
            **{p.key: {"repo": p.repo, "revision": p.revision, "sha256": p.sha256} for p in PARTS},
            "preprocess": {"channels": "mean", "rate": RATE, "resample": "sinc_interp_hann/6/0.99", "features": "PQ-STFT 4096+16384"},
            "decoder": {"f0": "viterbi", "voicing": VOICING, "segment_hops": SEGMENT_HOPS, "hop": HOP, "min_active": MIN_ACTIVE, "phase": "mixture"}}
