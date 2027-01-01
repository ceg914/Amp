"""보컬 리버브 제거 (실험). 사용자가 고른 Mel-Band RoFormer 리버브 제거 모델을 돌리고, 뒤에 남은 소리를 지운다.

- 모델은 마른 목소리(noreverb)를 내는 것만 쓴다. 보컬 분리 모델을 고르면 계산하기 전에 멈춘다
- 남은 소리 지우기: 리버브는 목소리가 끝나면 모델이 0.15초 안에 없앤다. 코러스처럼 모델이 덜 지운 소리는 그보다 오래 남는다.
  모든 대역이 함께 6dB 넘게 줄어든 채 0.3초 넘게 이어지면, 앞 0.15초(꼬리)를 남기고 그 뒤를 지운다. 나머지는 모델 출력 그대로다
- 이 값들은 노래 한 곡을 들으며 정했다. 메인과 같은 음으로 겹친 코러스는 모델도 이 규칙도 지우지 못한다
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np

from amp.engine.dsp import roformer as R

DRY = ("noreverb", "no_reverb", "dereverb", "dry")
WET = ("reverb",)
# 2027-01-01에 받아 이 기능을 확인한 파일. 설정 파일 없이 골라도 알아본다
KNOWN = {"9262877b87e9ebb0": "anvuew dereverb_mel_band_roformer (sdr 19.1729)"}
EDGES = (0, 800, 2000, 4000, 8000, 22051)  # 대역 경계 (Hz)
SIZE, HOP = 2048, 441  # 44.1kHz에서 46ms 창, 10ms 간격
DROP_DB, LONG, TAIL = -6.0, 30, 15  # 줄어든 양, 이어진 길이, 남길 꼬리 (뒤 둘은 10ms 단위)
AUDIBLE_DB = -60.0  # 모델 출력이 이보다 작은 구간은 지울 것이 없다


def find_config(checkpoint: str) -> str:
    """체크포인트와 같은 폴더에 있는 설정 파일. 이름이 이어지는 것만 고른다 (…_anvuew.yaml ↔ …_anvuew_sdr_19.1729.ckpt). 없으면 ''."""
    p = Path(checkpoint)
    try:
        found = [y for y in p.parent.iterdir() if y.suffix.lower() in (".yaml", ".yml") and p.stem.lower().startswith(y.stem.lower())]
    except OSError:
        return ""
    return str(max(found, key=lambda y: len(y.stem))) if found else ""


def check_outputs(checkpoint: str, config: str, names: list, sha256: str) -> list:
    """이 모델의 출력 이름. 리버브 제거 모델이 아니면 RoformerError."""
    if config:
        if any(str(n).lower() in DRY + WET for n in names):
            return [str(n).lower() for n in names]
        raise R.RoformerError("model_config", f"리버브 제거 모델이 아닙니다 (이 모델이 내는 소리: {', '.join(map(str, names))}).")
    if len(names) == 1 and (sha256[:16] in KNOWN or re.search(r"de-?_?reverb|no_?reverb", os.path.basename(checkpoint).lower())):
        return ["noreverb"]
    raise R.RoformerError("model_config", "리버브 제거 모델인지 알 수 없습니다. 모델과 함께 받은 .yaml 파일을 같은 폴더에 두고 다시 고르세요.")


def dry_vocals(wav: np.ndarray, checkpoint: str, config: str, device: str, report, cpu_fallback: bool = True) -> tuple[np.ndarray, dict]:
    """44.1kHz (2, frames) → (마른 목소리 (2, frames), 정보)."""
    est, names, mix, info = R.infer(wav, checkpoint, config or None, device, report, cpu_fallback, "리버브 제거",
                                    lambda _cfg, names, info: check_outputs(checkpoint, config, names, info["checkpoint_sha256"]))
    dry = next((i for i, n in enumerate(names) if n in DRY), None)
    out = est[dry] if dry is not None else mix - est[next(i for i, n in enumerate(names) if n in WET)]
    return (np.repeat(out, 2, axis=0) if out.shape[0] == 1 else out).astype(np.float32), info


def _bands(x: np.ndarray) -> np.ndarray:
    """(2, frames) → (대역, 10ms 칸) 에너지. 대역을 모두 더하면 두 채널의 평균 세기다 (1 = 0dBFS). 150ms로 부드럽게 한다."""
    n = -(-x.shape[1] // HOP)
    fr = np.fft.rfftfreq(SIZE, 1 / R.MODEL_RATE)
    sel = [(fr >= a) & (fr < b) for a, b in zip(EDGES, EDGES[1:])]
    w = np.hanning(SIZE).astype(np.float32)
    p = np.pad(x, ((0, 0), (SIZE // 2, SIZE)))
    out = np.zeros((len(sel), n))
    for s in range(0, n, 2000):  # 20초씩: 긴 곡에서 메모리를 적게 쓴다
        k = np.arange(s, min(n, s + 2000))
        for c in p:
            e = np.abs(np.fft.rfft(c[k[:, None] * HOP + np.arange(SIZE)] * w, axis=1)) ** 2
            for i, b in enumerate(sel):
                out[i, k] += e[:, b].sum(1)
    h = np.hanning(17)[1:-1]
    out /= float((w ** 2).sum()) * SIZE
    return np.array([np.convolve(e, h / h.sum(), "same") if n >= len(h) else e for e in out])


def leftovers(before: np.ndarray, after: np.ndarray) -> list[tuple[float, float]]:
    """모델이 목소리가 아니라고 보았지만 다 지우지 못한 구간 [(시작, 끝)] (초). 앞의 꼬리는 뺐다."""
    x, y = _bands(before), _bands(after)
    r = 10 * np.log10((y + 1e-15) / (x + 1e-15))
    loud = x > x.max(0) * 1e-3  # 그 순간 가장 큰 대역보다 30dB 넘게 작은 대역은 보지 않는다
    low = np.where(loud, r, -99.0).max(0) < DROP_DB
    b = np.flatnonzero(np.diff(np.r_[0, low.astype(int), 0]))
    heard, out = y.sum(0) > 10 ** (AUDIBLE_DB / 10), []
    for s, e in zip(b[::2].tolist(), b[1::2].tolist()):
        k = np.flatnonzero(heard[s + TAIL:e]) if e - s >= LONG else ()
        if len(k) >= 10:  # 들리는 소리가 0.1초 넘게 남았을 때만. 끝의 무음은 구간에 넣지 않는다
            out.append((round((s + TAIL + int(k[0])) / 100, 2), round((s + TAIL + int(k[-1]) + 1) / 100, 2)))
    return out


def clean(samples: np.ndarray, sr: int, checkpoint: str, config: str = "", device: str = "auto", report=None,
          cpu_fallback: bool = True, tidy: bool = True, no_vocal=()) -> tuple[np.ndarray, dict]:
    """(frames, 채널) 보컬 → (같은 길이·샘플레이트의 마른 보컬, 정보). tidy: 남은 소리 지우기. no_vocal: 사용자가 정한 보컬 없는 구간 (초)."""
    from amp.audio.mask import keep_gain
    from amp.engine.dsp.separation import _fit_length, _resample

    report = report or (lambda f, m: None)
    frames, ch = samples.shape
    g = keep_gain(frames, sr, no_vocal)
    wav = (samples if g is None else samples * g[:, None]).T.astype(np.float32)
    wav = np.repeat(wav, 2, axis=0) if ch == 1 else wav[:2]
    wav = _resample(wav, sr, R.MODEL_RATE)
    if float(np.abs(wav).max(initial=0.0)) < 1e-6:
        raise R.RoformerError("no_vocal", "보컬이 비어 있어 지울 리버브가 없습니다.")
    y, info = dry_vocals(wav, checkpoint, config or find_config(checkpoint), device, lambda f, m: report(0.97 * f, m), cpu_fallback)
    if tidy:
        report(0.97, "뒤에 남은 소리 찾는 중")
    info["silenced"] = [list(s) for s in leftovers(wav, y)] if tidy else []
    y = _fit_length(_resample(y, R.MODEL_RATE, sr), frames)
    g = keep_gain(frames, sr, [*info["silenced"], *no_vocal])
    if g is not None:
        y = y * g
    y = y.mean(axis=0, keepdims=True) if ch == 1 else y
    return np.ascontiguousarray(y.T, dtype=np.float32), info
