"""성부별 가이드 소리 (v0.7.4). 음표나 피치 궤적으로 만든 합성음이다. 원래 가수의 목소리를 분리한 소리가 아니다. Qt 비의존.

- 음표 기반: 음표 음높이 그대로 · 피치 기반: 성부의 피치 궤적을 따라감 (궤적이 없는 곳은 음표 음높이)
- 음색: 사인파, 삼각파(대역 제한), 가벼운 배음
- 길이는 언제나 요청한 표본 수와 같다. 여러 성부를 같은 시간축에 놓기 위한 것이다
"""

from __future__ import annotations

import io
from typing import Sequence

import numpy as np

from amp.audio.synth import RELEASE_S, envelope, midi_to_hz

TIMBRES = {"soft": "가벼운 배음", "sine": "사인파", "triangle": "삼각파"}
MODES = {"notes": "음표 높이", "pitch": "피치 곡선을 따라"}
GAIN = 0.3
_PARTIALS = {"sine": ((1, 1.0),), "soft": ((1, 1.0), (2, 0.22), (3, 0.07)),
             "triangle": tuple((k, (-1) ** ((k - 1) // 2) / k**2) for k in range(1, 16, 2))}
MAX_OFF_CENTS = 250.0  # 음표 높이에서 이보다 먼 궤적은 음표 높이로 부른다 (검출 오류로 튀는 소리를 막는다)
NOTICE = "합성 가이드 (음표·피치로 만든 소리이며 원래 가수의 목소리가 아님)"


def _note_hz(note, curve, n: int, sr: int, offset: float, follow: bool) -> np.ndarray:
    """음표 하나의 표본별 주파수. offset: 출력 0초에 해당하는 곡 시각."""
    base = midi_to_hz(note.pitch)
    if not follow or curve is None:
        return np.full(n, base)
    fr = curve.frame_rate
    i0 = max(0, int(np.floor((note.start + offset - curve.start_time) * fr)) - 1)
    i1 = min(len(curve.f0_hz), int(np.ceil((note.end + offset - curve.start_time) * fr)) + 2)
    if i1 - i0 < 3:
        return np.full(n, base)
    f = np.asarray(curve.f0_hz[i0:i1], dtype=np.float64)
    cents = np.full(len(f), np.nan)
    ok = np.isfinite(f) & (f > 0)
    cents[ok] = 1200 * np.log2(f[ok] / base)
    ok = np.isfinite(cents) & (np.abs(np.nan_to_num(cents, nan=1e9)) <= MAX_OFF_CENTS)
    if ok.sum() < 3:
        return np.full(n, base)
    t = curve.start_time + np.arange(i0, i1) / fr - offset - note.start
    return base * 2 ** (np.interp(np.arange(n) / sr, t[ok], cents[ok]) / 1200)


def render_voice(notes: Sequence, curve, total_frames: int, sr: int, *, offset: float = 0.0, timbre: str = "soft", mode: str = "pitch",
                 gain: float = GAIN) -> np.ndarray:
    """모노 float32, 길이 total_frames. notes의 시각은 출력 기준(0초 = 출력 처음), curve는 곡 기준이며 offset으로 맞춘다."""
    if timbre not in _PARTIALS or mode not in MODES:
        raise ValueError("알 수 없는 가이드 음색 또는 방식입니다.")
    out = np.zeros(int(total_frames), np.float32)
    parts = _PARTIALS[timbre]
    norm = sum(abs(a) for _k, a in parts)
    for note in notes:
        i = int(round(note.start * sr))
        if note.end <= max(0.0, note.start) or i >= out.size:
            continue
        dur = max(note.end - note.start, 0.02)
        n = int(round((dur + RELEASE_S) * sr))
        hz = _note_hz(note, curve, n, sr, offset, mode == "pitch")
        phase = 2 * np.pi * np.cumsum(hz) / sr
        top = float(hz.max())
        y = np.zeros(n)
        for k, a in parts:
            if top * k >= sr * 0.45:
                break
            y += a * np.sin(k * phase)
        y *= envelope(n, int(round(dur * sr)), sr) / norm
        a, b = max(0, i), min(out.size, i + n)
        out[a:b] += y[a - i:b - i].astype(np.float32)
    return np.clip(out * gain, -1.0, 1.0)


def mix(tracks: Sequence[np.ndarray], gains_db: Sequence[float] | None = None, peak: float = 0.98) -> tuple[np.ndarray, float]:
    """(합친 모노, 줄인 양 dB). 넘칠 때만 전체를 줄인다."""
    if not tracks:
        return np.zeros(0, np.float32), 0.0
    out = np.zeros_like(tracks[0], dtype=np.float64)
    for i, t in enumerate(tracks):
        out += t * 10 ** ((gains_db[i] if gains_db else 0.0) / 20)
    top = float(np.abs(out).max()) if out.size else 0.0
    cut = 0.0
    if top > peak:
        out *= peak / top
        cut = 20 * np.log10(peak / top)
    return out.astype(np.float32), round(float(cut), 2)


def wav_bytes(y: np.ndarray, sr: int, title: str) -> bytes:
    """24비트 WAV. 제목·설명에 합성 가이드임을 적는다."""
    import soundfile as sf

    buf = io.BytesIO()
    with sf.SoundFile(buf, "w", int(sr), 1, "PCM_24", format="WAV") as f:
        for key, value in (("title", title), ("comment", NOTICE), ("software", "SONATLAS")):
            try:
                setattr(f, key, value)
            except (RuntimeError, AttributeError):  # libsndfile이 메타데이터를 못 쓰면 소리만 저장한다
                pass
        f.write(np.clip(y, -1.0, 1.0))
    return buf.getvalue()
