"""M0TET 출력을 화음 구간 결과로 바꾸는 어댑터와 모델 폴더 검사 (v0.7.4.3). numpy만 쓰고 모델 코드를 불러오지 않는다.

상태: 미연결. 공식 코드(Junst/M0TET)와 가중치(solbon1212/m0tet)를 이 프로그램에서 실행해 본 적이 없다. 여기 있는 것은 두 가지다.
- 폴더 검사(inspect_folder): 사용자가 받아 둔 linear/ 폴더에 필요한 세 파일이 있고 깨지지 않았는지 본다. 내려받지 않는다
- 변환(to_result): 작업 지시서에 적힌 출력 모양(times (T,), f0 (5,T), voicing (5,T), timbre (5,64))을 받아 시간축·슬롯을 바꾼다.
  손으로 만든 배열로만 시험했다. 실제 출력으로 확인한 것이 아니다

시간: 원곡 시각 = 실제 입력 시작 + 모델 시각 − 왼쪽 패딩. 모델 시각은 times를 그대로 쓴다. 프레임 번호에 10ms를 곱하지 않는다.
격자: 비교·음표 검출에 쓰는 10ms 격자는 유성 구간 안에서 가장 가까운 원시 프레임을 고른다. 섞거나 이어 붙이지 않으므로 없던 음높이가 생기지 않고,
     무성·누락·다른 슬롯을 건너가지 않는다. 원시 시각·피치·유성 확률은 결과에 따로 남는다.
"""

from __future__ import annotations

import json
import os
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from amp.core.errors import AmpError
from amp.engine.harmony import analysis as HA
from amp.engine.harmony import tracking as TR

ADAPTER_VERSION = "1"
CODE, WEIGHTS, SUBFOLDER = "Junst/M0TET", "solbon1212/m0tet", "linear"
WEIGHTS_LICENSE = "CC BY-NC 4.0 (비상업)"
FILES = ("model.safetensors", "train_config.yaml", "checkpoint_info.json")
SLOTS = 5
VOICING = 0.5  # 공식 기본값이라고 지시서에 적힌 유성 문턱
CHUNK_S = 30.0
FR = HA.FR
MIN_VOICED_S, MIN_RUN_S = HA.MIN_VOICE_S, 0.10  # 슬롯을 성부로 쓰려면 구간 안에서 이만큼 소리 내고, 한 번은 이만큼 이어져야 한다
JOIN_S, JOIN_CENTS = 0.3, 300.0  # 30초 경계: 앞뒤 이만큼의 높이로 견줘, 다른 슬롯과 바꿔 이은 쪽이 이만큼 넘게 매끄러우면 확인할 곳

# 폴더 상태
NOT_SET, WRONG_FOLDER, MISSING, BROKEN, FILES_OK = "not_set", "wrong_folder", "missing", "broken", "files_ok"


# --- 모델 폴더 ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Folder:
    state: str
    reason: str
    path: str = ""  # linear/ 폴더
    sizes: tuple[tuple[str, int], ...] = ()

    @property
    def root(self) -> str:
        """공식 로딩 예시의 local_root (linear/의 위 폴더)."""
        return str(Path(self.path).parent) if self.path else ""


def _check_safetensors(p: Path) -> str:
    """머리말만 읽어 파일이 끝까지 있는지 본다. 문제가 없으면 ''. 값은 읽지 않고, 코드도 실행하지 않는다."""
    size = p.stat().st_size
    with open(p, "rb") as f:
        head = f.read(8)
        if len(head) < 8:
            return "파일이 너무 짧습니다"
        n = struct.unpack("<Q", head)[0]
        if not 2 <= n <= min(size - 8, 100 << 20):
            return "safetensors 머리말의 길이가 파일과 맞지 않습니다"
        try:
            h = json.loads(f.read(n).decode("utf-8"))
        except ValueError:
            return "safetensors 머리말을 읽지 못했습니다"
    if not isinstance(h, dict):
        return "safetensors 머리말의 형식이 다릅니다"
    try:
        ends = [(int(t["data_offsets"][0]), int(t["data_offsets"][1])) for k, t in h.items() if k != "__metadata__"]
    except (KeyError, TypeError, ValueError, IndexError):
        return "safetensors 머리말의 형식이 다릅니다"
    if not ends or any(a < 0 or b < a for a, b in ends):
        return "safetensors에 가중치가 없습니다"
    if max(b for _a, b in ends) != size - 8 - n:
        return "가중치 파일이 중간에 끊겼거나 내용이 더 붙었습니다"
    return ""


def inspect_folder(path: str | os.PathLike | None) -> Folder:
    """사용자가 고른 폴더. linear/ 자체나 그 위 폴더를 받는다. 파일을 읽기만 한다."""
    if not path:
        return Folder(NOT_SET, f"모델 폴더를 정하지 않았습니다. 모델 카드({WEIGHTS})의 {SUBFOLDER} 폴더를 받아 두었다면 그 폴더를 골라 주세요.")
    p = Path(path)
    if not p.is_dir():
        return Folder(MISSING, "고른 폴더가 없습니다. 옮겼거나 지웠다면 다시 골라 주세요.")
    d = p if p.name.lower() == SUBFOLDER else p / SUBFOLDER
    if not d.is_dir():
        found = [n for n in FILES if (p / n).is_file()]
        why = (f"이 폴더의 파일이 {SUBFOLDER} 계열인지 알 수 없습니다. " if found else "") + f"{SUBFOLDER} 폴더나 그 위 폴더를 골라 주세요."
        return Folder(WRONG_FOLDER, why)
    missing = [n for n in FILES if not (d / n).is_file()]
    if missing:
        return Folder(MISSING, f"{SUBFOLDER} 폴더에 없는 파일: {', '.join(missing)}", str(d))
    sizes = tuple((n, (d / n).stat().st_size) for n in FILES)
    try:
        why = _check_safetensors(d / FILES[0])
        if why:
            return Folder(BROKEN, f"{FILES[0]}: {why}. 다시 받아 주세요.", str(d), sizes)
        if ":" not in (d / FILES[1]).read_text(encoding="utf-8"):
            return Folder(BROKEN, f"{FILES[1]}: 내용이 비었거나 설정 파일이 아닙니다. 다시 받아 주세요.", str(d), sizes)
        if not isinstance(json.loads((d / FILES[2]).read_text(encoding="utf-8")), dict):
            raise ValueError
    except UnicodeDecodeError:
        return Folder(BROKEN, "설정 파일의 글자를 읽지 못했습니다. 다시 받아 주세요.", str(d), sizes)
    except ValueError:
        return Folder(BROKEN, f"{FILES[2]}: JSON 형식이 아닙니다. 다시 받아 주세요.", str(d), sizes)
    except OSError as e:
        return Folder(BROKEN, f"파일을 읽지 못했습니다: {e.strerror or e}", str(d), sizes)
    return Folder(FILES_OK, "필요한 파일 3개가 있습니다. 내용이 공식 배포본과 같은지는 확인하지 않았습니다.", str(d), sizes)


# --- 입력 구간 ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Window:
    """모델에 넣은 소리. 모두 원본 샘플 번호이고 반열린 구간이다."""

    sample_rate: int
    start: int  # 고른 구간
    end: int
    read_start: int  # 문맥을 넣어 실제로 읽은 범위
    read_end: int
    left_pad: int = 0  # 파일 밖이라 0으로 채운 샘플
    right_pad: int = 0

    def song_time(self, t):
        """모델 시각(초) → 원곡 시각(초)."""
        return (self.read_start - self.left_pad) / self.sample_rate + np.asarray(t, dtype=np.float64)

    def model_time(self, t):
        return np.asarray(t, dtype=np.float64) - (self.read_start - self.left_pad) / self.sample_rate

    def to_dict(self) -> dict:
        return {"sample_rate": self.sample_rate, "selection": [self.start, self.end], "read": [self.read_start, self.read_end],
                "pad": [self.left_pad, self.right_pad]}


def window(total: int, sr: int, start_s: float, end_s: float, context_s: float = HA.PAD_S) -> Window:
    """고른 시간 → 샘플 구간. 앞뒤 문맥은 기존 방식과 같은 길이를 읽고 파일 밖은 채우지 않는다."""
    a, b = int(round(start_s * sr)), min(int(round(end_s * sr)), total)
    if not 0 <= a < b:
        raise ValueError("구간이 소리 길이를 벗어났습니다.")
    c = int(round(context_s * sr))
    return Window(int(sr), a, b, max(0, a - c), min(total, b + c))


# --- 출력 검사와 변환 ------------------------------------------------------------------------


class BadOutput(AmpError):
    """모델 출력의 모양이나 값이 잘못됐다. 결과로 저장하지 않는다."""


@dataclass(frozen=True, eq=False)
class Raw:
    times: np.ndarray  # (T,) 모델 시각, 초
    f0: np.ndarray  # (S, T) Hz, 0 = 무성
    voicing: np.ndarray  # (S, T) 유성 확률
    timbre: np.ndarray | None = None
    slot_perms: tuple | None = None


def read_output(out: Mapping) -> Raw:
    """출력 사전을 검사한다. 잘못된 값이 하나라도 있으면 BadOutput."""
    def arr(k):
        if out.get(k) is None:
            raise BadOutput(f"모델 출력에 {k}가 없습니다.")
        try:
            return np.array(out[k], dtype=np.float64)
        except (TypeError, ValueError) as e:
            raise BadOutput(f"모델 출력의 {k}를 숫자 배열로 읽지 못했습니다.") from e

    t, f, v = arr("times"), arr("f0"), arr("voicing")
    if t.ndim != 1 or t.size == 0:
        raise BadOutput("모델 출력이 비었습니다." if t.size == 0 else "times는 1차원이어야 합니다.")
    if f.ndim != 2 or f.shape != v.shape or f.shape[1] != t.size or not 1 <= f.shape[0] <= SLOTS:
        raise BadOutput(f"모델 출력의 크기가 맞지 않습니다: times {t.shape}, f0 {f.shape}, voicing {v.shape}")
    for name, x in (("times", t), ("f0", f), ("voicing", v)):
        if not np.isfinite(x).all():
            raise BadOutput(f"모델 출력의 {name}에 숫자가 아닌 값이나 무한대가 있습니다.")
    if (np.diff(t) <= 0).any():
        raise BadOutput("모델 출력의 시각이 겹치거나 거꾸로 갑니다.")
    if (f < 0).any() or (v < -1e-3).any() or (v > 1 + 1e-3).any():
        raise BadOutput("모델 출력의 값이 범위를 벗어났습니다 (f0 ≥ 0, voicing 0~1).")
    z = out.get("timbre")
    if z is not None:
        z = np.asarray(z, dtype=np.float32)
        if z.ndim != 2 or z.shape[0] != f.shape[0] or not np.isfinite(z).all():
            raise BadOutput(f"모델 출력의 timbre 크기나 값이 맞지 않습니다: {z.shape}")
    p = out.get("slot_perms")
    return Raw(t, f, np.clip(v, 0.0, 1.0), z, None if p is None else tuple(tuple(int(x) for x in row) for row in p))


def voiced_runs(raw: Raw, slot: int, threshold: float = VOICING) -> list[tuple[int, int]]:
    """유성 프레임이 끊기지 않고 이어진 [시작, 끝) 원시 프레임. 시각이 건너뛴 곳(누락)에서도 끊는다."""
    on = (raw.f0[slot] > 0) & (raw.voicing[slot] >= threshold)
    hop = float(np.median(np.diff(raw.times))) if len(raw.times) > 1 else 0.0
    jump = np.r_[False, np.diff(raw.times) > 1.5 * hop]
    out = []
    for s, e in TR._runs(on):
        cuts = [s, *(s + np.flatnonzero(jump[s:e])).tolist(), e]
        out += [(int(a), int(b)) for a, b in zip(cuts, cuts[1:]) if b > a]
    return out


def to_grid(raw: Raw, w: Window, slot: int, first: int, frames: int, threshold: float = VOICING) -> tuple[np.ndarray, np.ndarray]:
    """10ms 격자(first번부터 frames개)의 (f0 Hz, 유성 확률). 유성 구간 안의 격자점마다 가장 가까운 원시 프레임을 고른다."""
    f, c = np.full(frames, np.nan, np.float32), np.zeros(frames, np.float32)
    t = w.song_time(raw.times)
    for s, e in voiced_runs(raw, slot, threshold):
        a, b = max(first, int(np.ceil(t[s] * FR - 1e-6))), min(first + frames, int(np.floor(t[e - 1] * FR + 1e-6)) + 1)
        if a >= b:
            continue
        g = np.arange(a, b)
        x = np.clip(np.searchsorted(t[s:e], g / FR), 1, max(1, e - s - 1)) + s if e - s > 1 else np.full(len(g), s)
        if e - s > 1:
            x = np.where(np.abs(t[x - 1] - g / FR) <= np.abs(t[x] - g / FR), x - 1, x)
        f[g - first], c[g - first] = raw.f0[slot][x], raw.voicing[slot][x]
    return f, c


def boundary_items(raw: Raw, w: Window, voice_of: dict[int, str], threshold: float = VOICING, chunk_s: float = CHUNK_S) -> list[dict]:
    """30초 단위의 이음매에서 슬롯이 바뀌었을 수 있는 자리. 다시 잇지 않고 확인할 곳으로만 남긴다."""
    out = []
    t = raw.times
    on = (raw.f0 > 0) & (raw.voicing >= threshold)
    c = np.full(raw.f0.shape, np.nan)
    c[on] = 1200 * np.log2(raw.f0[on] / 440.0)
    for k in range(1, int(t[-1] // chunk_s) + 1):
        T = k * chunk_s
        near = [(t >= T - JOIN_S) & (t < T), (t >= T) & (t < T + JOIN_S)]
        level = [[float(np.nanmedian(c[s][m])) if on[s][m].any() else np.nan for s in range(len(c))] for m in near]
        for i in voice_of:
            for j in voice_of:
                x = [level[0][i], level[0][j], level[1][i], level[1][j]]
                if j <= i or not np.isfinite(x).all():
                    continue
                gain = abs(x[0] - x[2]) + abs(x[1] - x[3]) - abs(x[0] - x[3]) - abs(x[1] - x[2])
                at = float(w.song_time(T))
                if gain >= JOIN_CENTS and w.start / w.sample_rate <= at < w.end / w.sample_rate:
                    out.append({"kind": "ambiguous", "start": at - 0.05, "end": at + 0.05, "voice_ids": [voice_of[i], voice_of[j]],
                                "text": f"두 성부가 {int(at // 60):02d}:{at % 60:05.2f}에서 30초 단위로 이어집니다. 앞뒤의 연결을 확인해 주세요",
                                "path": {"kind": "chunk", "margin": round(gain / 100.0, 2), "chosen": "stay"}})
    return out


def to_result(out: Mapping, w: Window, settings: HA.HarmonySettings, threshold: float = VOICING) -> HA.RegionResult:
    """모델 출력 → 화음 구간 결과. 고른 범위로 자르고, 쓸 슬롯을 골라 성부별 음표를 만든다.

    성부 수를 정했는데 쓸 슬롯이 모자라면 있는 것만 넣는다 (화면이 '요청 3 · 감지 2'로 알린다). 남으면 소리 낸 시간이 긴 순서로 고르고, 뺀
    슬롯과 이유는 meta['slots']에, 원시 값은 raw에 남긴다. 성부별 음량이 없으므로 섞인 소리의 온셋으로 음표를 나누지 않는다."""
    raw = read_output(out)
    start, end = w.start / w.sample_rate, w.end / w.sample_rate
    ctx0, ctx1 = w.read_start / w.sample_rate, w.read_end / w.sample_rate
    first, last = int(np.ceil(ctx0 * FR - 1e-6)), int(np.floor(ctx1 * FR - 1e-6))
    g0, g1 = int(np.ceil(start * FR - 1e-6)), int(np.floor(end * FR + 1e-6)) + 1
    n = max(last + 1, g1) - first
    a, b = g0 - first, g1 - first
    t = w.song_time(raw.times)
    slots, tracks = [], {}
    for s in range(len(raw.f0)):
        f, c = to_grid(raw, w, s, first, n, threshold)
        runs = [(max(x, a), min(y, b)) for x, y in TR._runs(np.isfinite(f)) if min(y, b) > max(x, a)]
        voiced, longest = sum(y - x for x, y in runs) / FR, max((y - x for x, y in runs), default=0) / FR
        inside = (t >= start) & (t < end) & (raw.f0[s] > 0) & (raw.voicing[s] >= threshold)
        why = "" if voiced >= MIN_VOICED_S and longest >= MIN_RUN_S else "소리 낸 시간이 없음" if not voiced else "소리 낸 시간이 짧음"
        slots.append({"slot": s, "voiced_s": round(voiced, 2), "longest_s": round(longest, 2),
                      "mean_voicing": round(float(raw.voicing[s][inside].mean()), 3) if inside.any() else None, "used": not why, "reason": why})
        tracks[s] = (f, c)
    want = settings.expected_voices or settings.max_voices
    for x in sorted((x for x in slots if x["used"]), key=lambda x: (-x["voiced_s"], x["slot"]))[want:]:
        x.update(used=False, reason=f"정한 성부 수({want})를 넘음")
    voices, of = [], {}
    for x in slots:
        if not x["used"]:
            continue
        f, c = tracks[x["slot"]]
        pairs = HA.clip_notes(HA.voice_notes(f, c, np.zeros(n, np.uint8), [], np.zeros(n), first, settings), start, end, first / FR, (first + n - 1) / FR)
        if not pairs:
            x.update(used=False, reason="음표로 만들 만큼 이어지지 않음")
            continue
        voices.append((float(np.nanmedian(f[a:b])), x["slot"], f, c, pairs))
    made = []
    for k, (_m, s, f, c, pairs) in enumerate(sorted(voices, key=lambda x: (-x[0], x[1])), 1):
        of[s] = HA._new("v")
        made.append(HA.AutoVoice(of[s], HA.VOICE_NAMES.format(k), f[a:b], c[a:b], np.zeros(b - a, np.uint8), tuple(p[0] for p in pairs), {p[0].id: p[1] for p in pairs}))
    for x in slots:
        x["voice_id"] = of.get(x["slot"], "")
    F = np.array([v.f0_hz for v in made]).reshape(len(made), b - a)
    items = sorted([*HA._count_changes(F, g0), *boundary_items(raw, w, of, threshold)], key=lambda i: (i["start"], i["kind"]))
    meta = {"info": {"algorithm": {"adapter": ADAPTER_VERSION, "analysis": HA.VERSION, "notes": HA.NOTES_ALGORITHM}, "context": [round(ctx0, 3), round(ctx1, 3)]},
            "window": w.to_dict(), "slots": slots, "score": "voicing", "decoder": {"voicing_threshold": threshold, "chunk_s": CHUNK_S},
            "timbre": raw.timbre is not None, "slot_perms": [list(p) for p in raw.slot_perms] if raw.slot_perms is not None else None}
    keep = {"times": raw.times, "f0": raw.f0.astype(np.float32), "voicing": raw.voicing.astype(np.float32)}
    if raw.timbre is not None:
        keep["timbre"] = raw.timbre
    return HA.RegionResult(HA._new("r"), start, end, g0, tuple(made), tuple(items), settings, meta, raw=keep)
