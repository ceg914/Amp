"""VOX Factory에서 받은 WAV 다듬기 (실험). Qt 비의존. 맞추기와 부를 음높이는 vox_align에 있다.

발음과 목소리는 VOX가 부른 것 그대로다. 바꾸는 것은 시각, 음높이, 끝음의 여림, 튀는 고음의 대역, 약한 자음의 크기, 긴 음의 크기 움직임이다.
한 곡을 들으며 맞춘 값이라 다른 곡·다른 목소리에서 나아진다고 확인하지 못했다. 소리가 비어 있는 음은 지어내지 않고 알리기만 한다.

VOX는 높은 음(대략 71 이상)을 길게 끌 때 거칠어진다. 악보를 몇 반음 낮춰 넣고 여기서 되올리면 낮은 음의 결이 남는다.
음높이는 목소리의 한 주기씩을 떼어 다시 놓아 바꾼다(TD-PSOLA). 8배 촘촘한 격자에서 놓는다. 표본 단위로 놓으면 반올림 때문에 떨렸다.
"""

from __future__ import annotations

import io
import os
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from amp.core.errors import RenderError
from amp.core.fileio import atomic_write_bytes
from amp.export import vox_align as A
from amp.export.vox_align import H, Note, smooth

SR = 44100
F0_SR = 16000
UP = 8  # 주기를 놓는 격자의 배율
MAX_SHIFT = 4.0  # 되올리는 몫 말고 더 바꾸는 음높이의 한도 (반음)
SILENT = 0.15  # 목소리가 이만큼도 없는 음은 빈 음으로 본다
HIGH = 73  # 이 높이부터 고음으로 보고 같은 모음의 중간 음(MIDDLE)과 견준다
MIDDLE = (66, 71)
EDGES = (80, 700, 1500, 3000, 4200, 5200, 6500, 8000, 10000, 14000)
_CENTERS = np.array([400.0, *(np.sqrt(a * b) for a, b in zip(EDGES[1:], EDGES[2:]))])
CONSONANT_DB = -13.0  # 무성 자음을 모음보다 이만큼 작은 크기까지만 키운다
CONSONANT_MAX_DB = 6.0
LONG_S = 0.9
_CLOSED = {1, 2, 3, 7, 17, 18, 19, 20, 22, 23, 24, 25, 26, 27}  # 소리를 막아 끝내는 받침. 여리게 늘이지 않는다


@dataclass
class Report:
    offset: float = 0.0
    up: int = 0
    notes: int = 0
    paired: int = 0
    moved: list = field(default_factory=list)  # 자리를 옮긴 덩어리 (Block)
    shifts: list = field(default_factory=list)  # Shift
    silent: list = field(default_factory=list)  # (노래 시각, 가사)
    off_pitch: list = field(default_factory=list)  # (노래 시각, 가사, 반음 차이)
    tails: int = 0
    softened: int = 0
    consonants: int = 0
    clicks: list = field(default_factory=list)  # 노래 시각
    peak_db: float = 0.0
    path: str = ""

    def lines(self) -> list[str]:
        def at(t: float) -> str:
            return f"{int(t // 60)}:{t % 60:04.1f}"

        def some(xs: list[str]) -> str:
            return ", ".join(xs[:12]) + (f" 외 {len(xs) - 12}곳" if len(xs) > 12 else "")

        out = [f"음표 {self.notes}개, 노래와 짝지은 음절 {self.paired}개" + (f", {self.up:+d}반음 되돌림" if self.up else "")]
        if self.shifts:
            v = np.array([abs(s.move) for s in self.shifts]) * 1000
            out.append(f"시각을 노래에 맞춤: 옮긴 시간의 가운데 값 {np.median(v):.0f}ms, 열에 아홉은 {np.quantile(v, 0.9):.0f}ms 이하")
        for b in self.moved:
            out.append(f"{at(b.start - self.offset)}~{at(b.end - self.offset)}의 소리가 {abs(b.moved):.2f}초 {'이른' if b.moved < 0 else '늦은'} 자리에 있어 제자리로 옮김")
        out.append(f"끝음 {self.tails}개를 여리게 끝내고, 튀는 고음 {self.softened}개의 대역과 약한 자음 {self.consonants}개의 크기를 고침")
        if self.silent:
            out.append(f"소리가 거의 없는 음 {len(self.silent)}개 (비워 둠): " + some([f"{at(t)} '{x}'" for t, x in self.silent]) + ". VOX에서 이 부분을 다시 생성하세요.")
        if self.off_pitch:
            out.append(f"VOX가 악보와 다른 높이로 부른 음 {len(self.off_pitch)}개: " + some([f"{at(t)} '{x}' {d:+.1f}반음" for t, x, d in self.off_pitch]))
        if self.clicks:
            out.append(f"처리하면서 파형이 튄 곳 {len(self.clicks)}곳: " + some([at(t) for t in self.clicks]) + ". 들어 보세요.")
        return out


@dataclass(frozen=True)
class Result:
    samples: np.ndarray  # float32 모노, 표본 0 = 노래 0초
    sample_rate: int
    report: Report


# --- 재기 ----------------------------------------------------------------------------------


def pitch_of(y: np.ndarray, sr: int, tick: Callable[[float], None] = lambda _f: None) -> np.ndarray:
    """5ms마다의 음높이 (반음, 목소리가 없으면 빈칸). 앱의 분석(10ms, 0.1반음)보다 촘촘해야 바꾼 음높이가 떨리지 않는다."""
    import librosa

    x = librosa.resample(np.asarray(y, np.float32), orig_sr=sr, target_sr=F0_SR)
    hop, chunk, pad = round(H * F0_SR), 30 * F0_SR, F0_SR
    out = np.full(1 + len(x) // hop, np.nan)
    for a in range(0, len(x), chunk):
        tick(a / len(x))
        i0 = max(0, a - pad)
        seg = x[i0:a + chunk + pad]
        if len(seg) < 1024 or np.max(np.abs(seg)) < 1e-4:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f, voiced, _p = librosa.pyin(seg, fmin=80, fmax=1000, sr=F0_SR, frame_length=1024, hop_length=hop, resolution=0.05)
        g0, g1 = a // hop, min(len(out), (a + chunk) // hop) if a + chunk < len(x) else len(out)
        j = g0 - i0 // hop
        take = slice(j, j + g1 - g0)
        out[g0:g1] = np.where(voiced[take], 69 + 12 * np.log2(np.where(voiced[take], f[take], 440.0) / 440), np.nan)
    return out


def _fill(m: np.ndarray) -> np.ndarray:
    i = np.flatnonzero(np.isfinite(m))
    return np.interp(np.arange(len(m)), i, m[i])


def _hz(m):
    return 440.0 * 2 ** ((np.asarray(m) - 69) / 12)


def _bands(y: np.ndarray, sr: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """(자음 대역 2~10kHz 가운데 큰 쪽, 전체)의 5ms마다 크기(dB). 긴 곡에서 메모리를 아끼려고 20초씩 잰다."""
    import librosa

    win, hop, step = int(0.012 * sr) // 2 * 2, int(0.004 * sr), 5000
    f = np.fft.rfftfreq(2048, 1 / sr)
    masks = [(f >= a) & (f < b) for a, b in ((2000, 5000), (5000, 10000), (80, 12000))]
    rows = []
    x = np.pad(np.asarray(y, np.float32), 1024)
    frames = 1 + len(y) // hop
    for a in range(0, frames, step):
        k = min(step, frames - a)
        S = np.abs(librosa.stft(x[a * hop:(a + k - 1) * hop + 2048], n_fft=2048, win_length=win, hop_length=hop, center=False)) ** 2
        rows.append([10 * np.log10(S[w].sum(0) + 1e-9) for w in masks])
    mid, high, whole = np.concatenate(rows, 1)
    t = np.arange(n) * H
    at = np.arange(len(mid)) * hop / sr
    return np.interp(t, at, np.maximum(mid, high)), np.interp(t, at, whole)


def _hangul(c: str) -> int | None:
    return ord(c) - 0xAC00 if c and "가" <= c <= "힣" else None


def _hard(lyric: str) -> bool:
    """목소리 없이 시작하는 한글 첫소리 (ㄴㄹㅁㅇ가 아닌 것). 다른 글자는 판단하지 않는다."""
    i = _hangul(lyric[:1])
    return i is not None and i // 588 not in (2, 5, 6, 11)


def _open(lyric: str) -> bool:
    """여리게 끝낼 수 있는 음절: 한글은 막는 받침이 없을 때, 가나는 늘. 다른 글자는 건드리지 않는다."""
    i = _hangul(lyric[-1:])
    return i % 28 not in _CLOSED if i is not None else bool(lyric) and "ぁ" <= lyric[-1] <= "ヺ"


def _hums(lyric: str) -> bool:
    """목소리로 끝나는 한글 받침(ㄴㄹㅁㅇ)이 있다."""
    i = _hangul(lyric[-1:])
    return i is not None and i % 28 not in _CLOSED | {0}


def _vowel(lyric: str) -> int:
    i = _hangul(lyric[-1:])
    return i % 588 // 28 if i is not None else -1


# --- 음높이와 시각 바꾸기 -------------------------------------------------------------------


def _best(x: np.ndarray, ref: np.ndarray, lo: int, hi: int) -> int:
    """x에서 ref와 가장 닮은 자리의 시작 [lo, hi]."""
    w = np.lib.stride_tricks.sliding_window_view(x[lo:hi + len(ref)], len(ref))
    return lo + int(np.argmax(w @ ref / (np.linalg.norm(w, axis=1) + 1e-9)))


def periods(y: np.ndarray, sr: int, f0: np.ndarray) -> list[np.ndarray]:
    """목소리가 이어진 구간마다 한 주기에 하나씩 찍은 표시 (표본). f0: 5ms마다 Hz, 목소리가 아니면 0."""
    step = H * sr
    out: list[list[int]] = []
    n, i = len(y), 0

    def at(j: int) -> float:
        return f0[min(int(j / step + 0.5), len(f0) - 1)]

    while i < n - 2000:
        f = at(i)
        if not f > 0:
            i += 40
            continue
        p = int(sr / f)
        if not out or i - out[-1][-1] > 1.6 * p or not at(out[-1][-1]) > 0:
            out.append([i + int(np.argmax(y[i:i + p]))])
        q = out[-1][-1]
        f = at(q)
        if not f > 0:
            i = q + 40
            continue
        p = int(sr / f)
        half = p // 2
        lo, hi = int(q + p - 0.12 * p), int(q + p + 0.12 * p)
        if q - p < 0:
            out.pop()
            i = q + p
            continue
        if hi + p >= n:
            break
        b = _best(y, y[q - half:q + half], lo - half, hi - half) + half
        out[-1].append(b)
        i = b if at(b) > 0 else b + 41
    return [np.array(s) for s in out if len(s) > 4]


def _refine(s: np.ndarray, x: np.ndarray) -> np.ndarray:
    """표시를 UP배 신호에서 앞 주기와 가장 닮은 자리로 다시 맞춘다."""
    r = [int(s[0]) * UP]
    for a, b in zip(s[:-1], s[1:]):
        w = int(b - a) * UP // 2
        c = int(b) * UP
        if r[-1] - w < 0 or c + w + 2 * UP >= len(x):
            r.append(c)
            continue
        r.append(_best(x, x[r[-1] - w:r[-1] + w], c - 2 * UP - w, c + 2 * UP - w) + w)
    return np.array(r)


def _sing(y: np.ndarray, sr: int, s: np.ndarray, move: np.ndarray, tm: A.TimeMap) -> tuple[int, np.ndarray, np.ndarray, float, float]:
    """목소리 구간 하나를 노래 시각에 새 음높이로 놓는다. (시작 표본, 소리, 덮은 정도, 처음, 끝 [초]). move: 5ms마다 바꿀 반음 (노래 시각)."""
    from scipy.signal import resample_poly

    fine = sr * UP
    pad = int(2.5 * np.max(np.diff(s))) + 64
    i0 = max(0, int(s[0]) - pad)
    x = resample_poly(y[i0:int(s[-1]) + pad], UP, 1)
    S = _refine(s - i0, x)
    size = np.gradient(S.astype(float))
    mid = (S[1:] + S[:-1]) / 2
    t0, t1 = float(tm.to_out((S[0] / UP + i0) / sr)), float(tm.to_out((S[-1] / UP + i0) / sr))
    pick = lambda t: int(np.searchsorted(mid, (float(tm.to_src(t)) * sr - i0) * UP))  # noqa: E731
    ratio = 2 ** (move / 12)
    ts = [t0]
    while ts[-1] < t1:
        t = ts[-1]
        j = min(t / H, len(ratio) - 1.001)
        k = int(max(0, j))
        ts.append(t + size[pick(t)] / fine / (ratio[k] + (ratio[k + 1] - ratio[k]) * (j - k)))
    ts = np.array(ts)
    if len(ts) > 2 and abs(ts[-2] - t1) < abs(ts[-1] - t1):
        ts = ts[:-1]
    if len(ts) > 2 and abs(1200 * np.log2((ts[-1] - t0) / (t1 - t0))) < 15:  # 남는 어긋남(반 주기 이하)을 고루 편다
        ts = t0 + (ts - t0) * (t1 - t0) / (ts[-1] - t0)
    o0 = int(t0 * sr) - pad
    out, w = np.zeros(int((t1 - t0) * fine) + (2 * pad + 2) * UP), np.zeros(int((t1 - t0) * fine) + (2 * pad + 2) * UP)
    for t in ts:
        k = pick(t)
        p = int(round(size[k]))
        a, b = int(S[k]) - p, int(round(t * fine)) - o0 * UP - p
        if a >= 0 and b >= 0 and a + 2 * p + 1 < len(x) and b + 2 * p + 1 < len(out):
            g = np.hanning(2 * p + 1)
            out[b:b + 2 * p + 1] += x[a:a + 2 * p + 1] * g
            w[b:b + 2 * p + 1] += g
    return o0, resample_poly(out / np.maximum(w, 0.1), 1, UP), w[::UP] > 0.1, t0, t1


def _between(y: np.ndarray, a: int, b: int, size: int, sr: int) -> np.ndarray:
    """목소리가 아닌 조각 y[a:b]를 size 길이로. 길이가 다르면 양 끝은 그대로 두고 조용한 가운데에서 이어 붙인다."""
    if size <= 0:
        return np.zeros(0)
    if abs(size - (b - a)) <= 2:
        return y[a:b] if size == b - a else np.interp(np.linspace(a, b - 1, size), np.arange(a, b), y[a:b])
    u = np.arange(size)
    head, tail = y[np.clip(a + u, 0, len(y) - 1)], y[np.clip(b - size + u, 0, len(y) - 1)]
    q = min(int(0.004 * sr), (size - 1) // 2)
    power = np.convolve(head ** 2 + tail ** 2, np.ones(2 * q + 1), "same")
    lo, hi = min(size // 2, q), max(size // 2 + 1, size - q)
    m = lo + int(np.argmin(power[lo:hi]))
    w = np.clip((u - m) / max(1, min(m, size - m, 132)) + 0.5, 0, 1)
    return head * (1 - w) + tail * w


def resing(y: np.ndarray, sr: int, segs: Sequence[np.ndarray], move: np.ndarray, tm: A.TimeMap, size: int, step: Callable[[float], None]) -> tuple[np.ndarray, list]:
    """소리 전체를 노래 시각으로 옮기며 음높이를 바꾼다. (소리, 목소리 구간마다 (처음, 끝) 초)."""
    out = np.zeros(size)
    marks = [0] + [int(q) for s in segs for q in (s[0], s[-1])] + [len(y)]
    spot = lambda q: int(round(float(tm.to_out(q / sr)) * sr))  # noqa: E731
    for a, b in zip(marks[::2], marks[1::2]):
        i0, i1 = spot(a), spot(b)
        d = _between(y, a, b, i1 - i0, sr)
        c0, c1 = max(0, i0), min(size, i1)
        if c1 > c0:
            out[c0:c1] = d[c0 - i0:c1 - i0]
    spans, ramp = [], int(0.004 * sr)
    edge = int(0.006 * sr)
    for i, s in enumerate(segs):
        if i % 8 == 0:
            step(i / len(segs))
        o0, z, w, t0, t1 = _sing(y, sr, s, move, tm)
        spans.append((t0, t1))
        a, b = spot(s[0]) - o0, spot(s[-1]) - o0
        dry = np.zeros(len(z))
        i0, i1 = max(0, o0), min(size, o0 + len(z))
        if i1 <= i0:
            continue
        dry[i0 - o0:i1 - o0] = out[i0:i1]
        k = min(edge, len(y) - int(s[0]), max(0, len(z) - a))
        dry[a:a + k] = y[s[0]:s[0] + k]
        k = min(edge, int(s[-1]), b)
        dry[b - k:b] = y[s[-1] - k:s[-1]]
        c = np.zeros(len(z))
        c[a:b] = 1
        c = np.convolve(c, np.ones(ramp) / ramp, "same") * w[:len(z)]
        out[i0:i1] = (z * c + dry * (1 - c))[i0 - o0:i1 - o0]
    return out, spans


# --- 다듬기 --------------------------------------------------------------------------------


def _fade_out(src: np.ndarray, sr: int, hz: float, seconds: float) -> np.ndarray | None:
    """끝나기 직전 목소리의 주기를 오가며 seconds초 동안 이어 붙인다. 음높이는 0.3반음 내려간다."""
    from scipy.signal import resample_poly

    x = resample_poly(src, UP, 1)
    p = sr / hz * UP
    count = min(12, int(len(x) / p) - 2)
    if count < 3:
        return None
    marks = [len(x) - 1.05 * p]
    half = int(p / 2)
    for _ in range(count - 1):
        c = int(marks[-1] - p)
        lo, hi = c - int(0.06 * p) - half, c + int(0.06 * p) - half
        if lo < 0:
            break
        marks.append(_best(x, x[int(marks[-1]) - half:int(marks[-1]) + half], lo, hi) + half)
    marks = [c for c in marks if c - p >= 0]
    if len(marks) < 2:
        return None
    order = [*range(len(marks)), *range(len(marks) - 2, 0, -1)]
    n, w, t, j = int((seconds + 0.01) * sr * UP), int(p), 0.0, 0
    out, cover = np.zeros(n + 4 * w), np.zeros(n + 4 * w)
    while t < n:
        c = int(round(marks[order[j % len(order)]]))
        g = x[c - w:c + w + 1]
        h = np.hanning(2 * w + 1)[:len(g)]
        b = int(round(t))
        out[b:b + len(g)] += g * h
        cover[b:b + len(g)] += h
        t += p * 2 ** (0.3 * t / n / 12)
        j += 1
    return resample_poly(out / np.maximum(cover, 0.1), 1, UP)[w // UP:][:int(seconds * sr)]


def soften_ends(o: np.ndarray, sr: int, notes: Sequence[Note], syllable: Sequence[str], spans: Sequence, sung: np.ndarray, silent: set) -> int:
    """쉼 앞의 끝음을 0.15초(곡의 마지막은 0.3초) 동안 여리게 끝낸다."""
    last = [i for i, q in enumerate(notes) if i not in silent and _open(syllable[i]) and (i + 1 == len(notes) or notes[i + 1].start - q.end > 0.2)]
    whole = _bands(o, sr, len(sung))[1]
    done = 0
    for j, (t0, t1) in enumerate(spans):
        after = next((a for a, b in spans[j + 1:] if b - a > 0.07), None)
        mine = [i for i in last if notes[i].end - 0.25 < t1 < notes[i].end + 0.15 and t0 < notes[i].end - 0.1]
        if (after is not None and after - t1 <= 0.14) or not mine:
            continue
        w = np.arange(max(0, int((t1 - 0.3) / H)), min(len(whole), int((t1 + 0.05) / H)))
        if len(w) < 10:
            continue
        drop = 14.0 if _hums(syllable[mine[-1]]) else 2.5  # 모음보다 작은 ㄴ·ㅁ·ㅇ·ㄹ 받침을 모음으로 덮지 않고 받침부터 여리게 한다
        loud = w[whole[w] >= np.percentile(whole[w[:40]], 60) - drop]
        if not len(loud):
            continue
        at = min(loud[-1] * H - 0.004, t1 - 0.01)
        hz = float(_hz(np.interp(at - 0.02, np.arange(len(sung)) * H, sung)))
        i0, lag = int(at * sr), int(sr / hz)
        seconds = 0.3 if t1 > notes[-1].end - 0.6 else 0.15
        if i0 < int(0.07 * sr) or i0 + lag >= len(o):
            continue
        x = _fade_out(o[i0 - int(0.07 * sr):i0], sr, hz, seconds)
        if x is None or len(x) < 3 * lag:
            continue
        x = x[_best(x, o[i0:i0 + lag], 0, lag):]
        x = x[:len(o) - i0]
        n = len(x)
        u = np.arange(n) / (seconds * sr)
        level = np.sqrt(np.mean(o[i0 - lag * 3:i0] ** 2)) / (np.sqrt(np.mean(x[:lag * 3] ** 2)) + 1e-9)
        x = x * level * 10 ** (-36 * u / 20) * np.clip((1 - u) / 0.2, 0, 1)
        into = 0.5 - 0.5 * np.cos(np.pi * np.clip(np.arange(n) / (0.006 * sr), 0, 1))
        voice_end = max(int(t1 * sr) - i0, int(0.02 * sr))
        keep = np.clip((np.arange(n) - voice_end) / (0.012 * sr), 0, 1)  # 목소리가 끝난 뒤의 숨소리는 남긴다
        o[i0:i0 + n] = o[i0:i0 + n] * np.maximum(1 - into, keep) + x * into
        done += 1
    return done


def _shape(o: np.ndarray, sr: int, q: Note) -> np.ndarray:
    """음 가운데의 대역별 크기 (전체와 견준 dB)."""
    import librosa

    a, b = q.start + 0.3 * (q.end - q.start), q.start + 0.85 * (q.end - q.start)
    s = o[int(a * sr):int(b * sr)].astype(np.float32)
    s = np.pad(s, max(0, (2100 - len(s) + 1) // 2))
    S = (np.abs(librosa.stft(s, n_fft=4096, hop_length=512, pad_mode="constant")) ** 2).mean(1)
    f = np.fft.rfftfreq(4096, 1 / sr)
    return np.array([10 * np.log10(S[(f >= x) & (f < y)].sum() + 1e-9) for x, y in zip(EDGES, EDGES[1:])]) - 10 * np.log10(S.sum() + 1e-9)


def _gain(o: np.ndarray, sr: int, a: float, b: float, n_fft: int, gain: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> None:
    """[a, b]초의 크기를 시간·주파수마다 gain(dB)만큼 바꾼다. 그 둘레만 변환해 메모리를 아낀다."""
    import librosa

    hop = n_fft // 8
    i0 = max(0, int((a - 0.1) * sr) // hop * hop)
    x = o[i0:int((b + 0.1) * sr)]
    if len(x) < n_fft:
        return
    S = librosa.stft(x, n_fft=n_fft, hop_length=hop, pad_mode="constant")
    g = gain(np.fft.rfftfreq(n_fft, 1 / sr), i0 / sr + np.arange(S.shape[1]) * hop / sr)
    o[i0:i0 + len(x)] += librosa.istft(S * (10 ** (g / 20) - 1), hop_length=hop, length=len(x))


def tame_high(o: np.ndarray, sr: int, notes: Sequence[Note], syllable: Sequence[str], silent: set) -> int:
    """고음에서 같은 모음의 중간 음보다 튀는 대역만 두 번에 나눠 낮춘다 (한 번에 8dB까지). 견줄 음이 4개가 안 되면 두지 않고 넘어간다."""
    use = [i for i in range(len(notes)) if i not in silent]
    middle = [i for i in use if MIDDLE[0] <= notes[i].pitch <= MIDDLE[1] and notes[i].end - notes[i].start > 0.25]
    high = [i for i in use if notes[i].pitch >= HIGH]
    if len(middle) < 4 or not high:
        return 0
    changed = set()
    for amount in (0.8, 0.7):
        base = {i: _shape(o, sr, notes[i]) for i in middle}
        now = {i: _shape(o, sr, notes[i]) for i in high}
        for i in high:
            same = [base[j] for j in middle if _vowel(syllable[j]) == _vowel(syllable[i])]
            over = now[i] - np.median(same if len(same) >= 4 else list(base.values()), 0)
            c = -np.clip(amount * (over - 1.5), 0, 8) * (over > 3)
            c[:2] = 0
            c[2:] = np.convolve(np.r_[c[2], c[2:], c[-1]], [0.15, 0.7, 0.15], "valid")
            if c.min() > -0.5:
                continue
            a, b = notes[i].start, notes[i].end
            _gain(o, sr, a, b, 2048, lambda f, t: np.interp(np.log(f + 1), np.log(_CENTERS), c)[:, None] * np.clip(np.minimum((t - a) / 0.025 + 0.5, (b - t) / 0.025 + 0.5), 0, 1)[None])
            changed.add(i)
    return len(changed)


def lift_consonants(o: np.ndarray, sr: int, notes: Sequence[Note], voiced: np.ndarray, silent: set) -> int:
    """모음보다 너무 작은 무성 자음을 6dB까지 키운다. voiced: 5ms마다 목소리가 있는가 (노래 시각)."""
    n = len(voiced)
    edge, whole = _bands(o, sr, n)
    c, count = np.zeros(n), 0
    for i, q in enumerate(notes):
        if i in silent or q.carry or not _hard(q.lyric):
            continue
        i0, i1 = int(q.start / H), min(n, int(q.end / H))
        on = next((j for j in range(max(1, i0 - 8), min(n - 3, i0 + 30)) if voiced[j:j + 3].all() and not voiced[j - 1]), None)
        if on is None:
            continue
        a = on
        while a > max(0, on - 26) and not voiced[a - 1]:
            a -= 1
        body = whole[i0 + int(0.3 * (i1 - i0)):i0 + int(0.85 * (i1 - i0))]
        if on - a < 3 or not len(body):
            continue
        level = edge[a:on].max() - np.percentile(body, 60)
        if level >= -40:
            c[a:on] = np.clip(CONSONANT_DB - level, 0, CONSONANT_MAX_DB)
            count += c[a] > 0.5
    o *= 10 ** (np.interp(np.arange(len(o)) / sr, np.arange(n) * H, smooth(c, 3)) / 20)
    return int(count)


def breathe(o: np.ndarray, sr: int, notes: Sequence[Note], sung: np.ndarray) -> None:
    """긴 음의 크기와 밝기를 조금 움직이고 끝으로 갈수록 여리게 한다. 떨림과 맞물리는 몫은 실제로 떨리는 만큼만."""
    rng = np.random.default_rng(5)  # 같은 입력이면 같은 소리
    for q in notes:
        a, b = int(q.start / H), min(len(sung), int(q.end / H))
        n = b - a
        if q.end - q.start < LONG_S or n < 60 or not np.isfinite(sung[a:b]).all():
            continue
        u = np.arange(n) * H
        e = sung[a:b] - q.pitch
        fast = smooth(e - smooth(e, 41), 3)
        s = np.std(fast[30:-15]) + 1e-6
        z = 0.6 * np.clip(fast / s, -2, 2) * min(1, s / 0.08)

        def slow(every: float) -> np.ndarray:
            k = max(4, int(u[-1] / every) + 2)
            return smooth(np.interp(u, np.linspace(0, u[-1], k), rng.uniform(-1, 1, k)), 41)

        on = np.clip((u - 0.2) / 0.25, 0, 1) * np.clip((u[-1] - u) / 0.08, 0, 1)
        down = rng.uniform(1.4, 2.4) * np.clip((u / u[-1] - 0.45) / 0.55, 0, 1) ** 1.3 * np.clip((u[-1] - u) / 0.03, 0, 1)
        loud = smooth((0.45 * z + 0.7 * slow(0.7)) * on - down, 7)
        bright = smooth((0.5 * z + 0.9 * slow(0.6)) * on - 0.8 * down, 7)
        _gain(o, sr, q.start, q.end, 1024, lambda f, t: np.interp(t - a * H, u, loud, 0, 0)[None]
              + np.clip(np.log2((f + 1) / 1200), 0, 1)[:, None] * np.interp(t - a * H, u, bright, 0, 0)[None])


def _clicks(before: np.ndarray, after: np.ndarray, sr: int, tm: A.TimeMap) -> list[float]:
    """처리한 뒤에 새로 튄 자리 (노래 시각): 파형의 꺾임이 둘레의 6배를 넘고, 받은 소리의 같은 자리보다 1.5배 넘게 큰 곳."""
    from scipy.ndimage import maximum_filter, median_filter

    h = sr // 200

    def rough(x):
        d = np.abs(np.diff(x, 2))
        return d[:len(d) // h * h].reshape(-1, h).max(1)

    r, was = rough(after), maximum_filter(rough(before), 5)
    if len(r) < 30:
        return []
    t = (np.arange(len(r)) + 0.5) * h / sr
    same = was[np.clip((tm.to_src(t) * sr / h).astype(int), 0, len(was) - 1)]
    hit = t[(r / (median_filter(r, 21) + 1e-3) > 6) & (r > 1.5 * same)]
    return [float(x) for i, x in enumerate(hit) if not i or x - hit[i - 1] > 0.02]


# --- 전체 ----------------------------------------------------------------------------------


def polish(samples: np.ndarray, sr: int, score: Sequence[Note], ref: Sequence[Note], curve: np.ndarray, known: Sequence[float] = (0.0,), follow: bool = True,
           progress: Callable[[float, str], None] | None = None, check: Callable[[], None] = lambda: None) -> Result:
    """받은 소리를 노래에 맞춰 다듬는다.

    samples: (표본, 채널) 또는 모노. score: VOX에 넣은 악보, ref: 프로젝트의 음표 (vox_align.Note).
    curve: 프로젝트의 음높이 (반음, 5ms, 목소리가 없으면 빈칸). follow: 시각을 노래에 맞춘다. 끄면 악보의 시각을 그대로 둔다.
    check: 취소했으면 예외를 던진다."""
    import librosa

    def say(f: float, text: str) -> None:
        check()
        if progress is not None:
            progress(f, text)

    if not score or not ref:
        raise RenderError("악보나 프로젝트에 음표가 없습니다.")
    say(0.0, "받은 소리 읽는 중")
    y = np.asarray(samples, np.float32)
    y = (y.mean(1) if y.ndim == 2 else y).astype(np.float64)
    if not np.isfinite(y).all():
        raise RenderError("받은 WAV에 읽을 수 없는 값이 있습니다.")
    if sr != SR:
        y, sr = librosa.resample(y, orig_sr=sr, target_sr=SR), SR
    fit = A.locate(score, ref, known)
    if fit.share < 0.3:
        raise RenderError(f"고른 악보가 이 프로젝트와 맞지 않습니다. 시작과 높이가 맞는 음표가 {fit.share:.0%}입니다. VOX에 넣은 UFData를 고르세요.")
    lead = 1.0 + max(0.0, -fit.offset)  # 앞에 여유를 둬 음원 0초보다 앞을 읽지 않게 한다
    heard_at = pitch_of(y, sr, lambda f: say(0.02 + 0.53 * f, "받은 소리의 음높이 재는 중"))
    say(0.55, "소리를 악보 자리에 맞추는 중")
    y, blocks = A.place(y, sr, heard_at, score)
    total = sum(b.share * (b.end - b.start) for b in blocks) / sum(b.end - b.start for b in blocks)
    if total < A.MIN_MATCH:
        raise RenderError(f"받은 WAV가 고른 악보와 맞지 않습니다. 음높이가 맞은 자리가 {total:.0%}입니다. 이 WAV를 만든 악보인지 확인하세요.")
    score = [Note(n.start + lead, n.end + lead, n.pitch, n.lyric, n.carry) for n in score]
    fit = A.Fit(fit.offset + lead, fit.up, fit.share)
    y = np.r_[np.zeros(round(lead * sr)), y]
    m = A.placed_pitch(heard_at, blocks, lead, len(y) / sr) + fit.up
    pairs = A.pair(score, ref, fit)
    moves = A.shifts(score, ref, pairs, fit, m, curve)
    kept = moves if follow else [A.Shift(s.at, 0.0, s.kind, s.rest) for s in moves]
    tm = A.time_map(kept, fit, len(y) / sr)
    if follow:
        song = curve
    else:  # 악보의 시각을 그대로 두면, 노래의 음높이를 악보 쪽으로 옮겨 읽는다
        there = A.time_map(moves, fit, len(y) / sr)
        t = there.to_out(tm.to_src(np.arange(len(curve)) * H)) / H
        near = np.clip(np.round(t).astype(int), 0, len(curve) - 1)
        song = np.where((t >= 0) & (t < len(curve)), curve[near], np.nan)
    notes = [Note(max(0.0, float(tm.to_out(n.start + A.LATE))), max(0.01, float(tm.to_out(n.end + A.LATE))), n.pitch + fit.up, n.lyric, n.carry) for n in score]
    size = int((notes[-1].end + 1.0) * sr)
    n = int(size / sr / H) + 1
    song = np.r_[song[:n], np.full(max(0, n - len(song)), np.nan)]
    want = A.target(notes, song)
    grid = np.arange(n) * H
    src = tm.to_src(grid) / H
    voiced = np.isfinite(m)
    if voiced.sum() < 20:
        raise RenderError("받은 WAV에서 노랫소리를 찾지 못했습니다.")
    now = np.interp(src, np.arange(len(m)), _fill(m))  # 노래 시각으로 옮긴 VOX의 음높이 (되올린 뒤의 높이로)
    heard = np.interp(src, np.arange(len(m)), voiced.astype(float)) > 0.5
    move = np.clip(want - now, -MAX_SHIFT, MAX_SHIFT)
    ok = np.flatnonzero(np.isfinite(move))
    filled = np.interp(np.arange(n), ok, move[ok])
    j = np.clip(np.searchsorted(ok, np.arange(n)), 1, max(1, len(ok) - 1))
    away = np.minimum(abs(ok[j - 1] - np.arange(n)), abs(ok[j] - np.arange(n)))
    move = smooth(fit.up + filled * np.clip(1 - away / 20, 0, 1), 3)  # 음표 밖에서는 0.1초 안에 VOX의 움직임으로 돌아간다
    rep = Report(fit.offset - lead, fit.up, len(notes), len(pairs), [b for b in blocks if abs(b.moved) > 0.06], moves if follow else [])
    syllable, silent = [], set()
    for i, q in enumerate(notes):
        syllable.append(syllable[-1] if q.carry and syllable else q.lyric)
        inside = slice(int((q.start + 0.02) / H), max(int((q.start + 0.02) / H) + 1, int((q.end - 0.04) / H)))
        core = slice(int((q.start + 0.3 * (q.end - q.start)) / H), int((q.end - 0.04) / H) + 1)
        got = now[core][heard[core]]
        d = float(np.median(got)) - q.pitch if len(got) > 5 else 0.0
        share = heard[inside].mean() if heard[inside].size else 0.0
        if share < SILENT or (share < 0.5 and abs(d) > 6):  # 잡음에서 엉뚱한 높이가 조금 잡힌 것도 빈 음이다
            silent.add(i)
            rep.silent.append((q.start, syllable[-1]))
        elif abs(d) > 0.7:
            rep.off_pitch.append((q.start, syllable[-1], d))
    say(0.6, "목소리의 주기를 찾는 중")
    segs = periods(y, sr, np.where(voiced, _hz(_fill(m) - fit.up), 0.0))
    if not segs:
        raise RenderError("받은 WAV에서 노랫소리를 찾지 못했습니다.")
    o, spans = resing(y, sr, segs, move, tm, size, lambda f: say(0.65 + 0.2 * f, "음높이와 시각을 바꾸는 중"))
    sung = np.where(np.isfinite(want), want, now)
    say(0.86, "끝음과 고음을 다듬는 중")
    rep.tails = soften_ends(o, sr, notes, syllable, spans, sung, silent)
    check()
    rep.softened = tame_high(o, sr, notes, syllable, silent)
    say(0.92, "자음과 긴 음의 크기를 다듬는 중")
    rep.clicks = _clicks(y, o, sr, tm)  # 자음을 키우기 전에 센다. 키운 파열음은 튄 것이 아니다
    rep.consonants = lift_consonants(o, sr, notes, heard, silent)
    breathe(o, sr, notes, sung)
    peak = float(np.max(np.abs(o)))
    rep.peak_db = 20 * np.log10(peak + 1e-9)
    say(0.98, "마무리하는 중")
    return Result((o * min(1.0, 0.97 / max(peak, 1e-9))).astype(np.float32), sr, rep)


def score_options(lower: int):
    """VOX에 넣을 악보의 내보내기 설정: VOX Factory 프리셋 + 발음대로 + 짧은 조각 합치기, 피치 곡선 없음. 격자에 맞추지 않아 노래의 시각이 그대로 남는다."""
    from dataclasses import replace

    from amp.export import presets as P
    from amp.export import sung
    from amp.export.common import ExportOptions

    vox = next(p for p in P.builtins(P.SINGLE) if p.id == P.VOX).values
    return ExportOptions(pitch="none", transpose=-int(lower), extend_lyric=vox["extend_ufdata"], sing_as=sung.READING, synth=replace(vox["synth"], join="short", grid_beats=0.0))


def run(project, wav: str, score: str, out: str, follow: bool = True, progress: Callable[[float, str], None] | None = None, check: Callable[[], None] = lambda: None) -> Report:
    """받은 WAV를 다듬어 out에 쓴다. 프로젝트는 읽기만 한다."""
    from amp.audio.decoder import load_audio
    from amp.export.common import ExportOptions, pick_notes
    from amp.export.ufdata import tick_map

    if os.path.exists(out) and os.path.samefile(out, wav):
        raise RenderError("받은 WAV 위에는 저장하지 않습니다. 다른 이름을 고르세요.")
    notes = A.read_score(score)
    curve = curve_of(project.analysis.pitch_curve if project.analysis is not None else None)
    tm = tick_map(project, score_options(0))
    known = (0.0, tm.tick_float(0.0) / 480 * 60 / tm.tempo_ticks()[0][1])
    ref = A.project_notes(pick_notes(project, ExportOptions())[0])
    audio = load_audio(wav)
    check()
    got = polish(audio.samples, audio.sample_rate, notes, ref, curve, known, follow, progress, check)
    save(got, out, wav)
    return got.report


def curve_of(pitch_curve, min_conf: float = 0.05) -> np.ndarray:
    """프로젝트의 피치 곡선 → 5ms마다 반음."""
    if pitch_curve is None or not len(pitch_curve):
        raise RenderError("이 프로젝트에는 노래의 피치 곡선이 없습니다. 먼저 보컬을 분석하세요.")
    f = np.asarray(pitch_curve.f0_hz, float)
    m = np.where(np.isfinite(f) & (f > 0) & (np.asarray(pitch_curve.confidence, float) >= min_conf), f, np.nan)
    m = 69 + 12 * np.log2(m / 440)
    t = np.arange(int((pitch_curve.start_time + len(m) / pitch_curve.frame_rate) / H) + 1) * H
    x = (t - pitch_curve.start_time) * pitch_curve.frame_rate
    i = np.clip(np.floor(x).astype(int), 0, len(m) - 1)
    k = np.minimum(i + 1, len(m) - 1)
    w = np.clip(x - i, 0, 1)
    out = m[i] * (1 - w) + m[k] * w
    out = np.where(np.isfinite(out), out, np.where(w < 0.5, m[i], m[k]))
    out[(x < 0) | (x > len(m))] = np.nan
    return out


def save(result: Result, path: str | os.PathLike, source: str | os.PathLike) -> None:
    """24비트 WAV로 쓴다. 받은 WAV 위에는 쓰지 않는다."""
    import soundfile as sf

    if os.path.exists(path) and os.path.samefile(path, source):
        raise RenderError("받은 WAV 위에는 저장하지 않습니다. 다른 이름을 고르세요.")
    b = io.BytesIO()
    sf.write(b, result.samples, result.sample_rate, format="WAV", subtype="PCM_24")
    atomic_write_bytes(path, b.getvalue())
    result.report.path = str(path)
