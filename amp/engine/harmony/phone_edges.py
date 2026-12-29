"""음절 안의 음소 경계를 소리의 변화에서 재기 (v0.8.4).

- 5ms마다 앞뒤 40ms의 소리(40대역 로그 멜)와 주기성을 견준다. 자음에서 모음으로 갈 때와 모음에서 받침으로 갈 때는 바뀌는 방향이 다르다
- 음절의 음소가 차례대로 놓인다고 보고, 유형마다 정한 가중치와 자음의 흔한 길이를 더해 경계마다 '어디쯤인가'의 분포를 구한다.
  가장 그럴듯한 자리의 ±40ms 안에 분포가 SURE 넘게 모여 있을 때만 값을 낸다. 나머지는 빈칸과 까닭으로 남긴다
- 음절을 똑같이 나누지 않고, 가사 정렬 모델의 글자 시각도 쓰지 않는다. 음절의 시각이 틀리면 이 값도 틀린다
- 점수는 분포가 모인 정도다. 맞을 확률이 아니다. 여기서는 가사도 음절 시각도 고치지 않는다

가중치는 개발 자료에서 정했고 정확도는 유형마다 다르다 (docs/eval_v085/phonemes.md). 50ms 안에 든 비율이 낮은 유형은 재지 않는다."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from amp.engine.harmony import phone_timing as T
from amp.engine.harmony import phone_weights as W
from amp.lyrics import phones as PH

VERSION = "edges-1"
SR, HOP, STEP = T.SR, T.HOP, T.STEP
WIN, NFFT, BANDS = 400, 1024, 40
FLOOR_DB = -5.0  # 가장 큰 소리보다 약 40dB 작은 자리에서 자른다. 조용한 자리의 잡음이 큰 변화로 보이지 않게 한다
SIDE = 8  # 견주는 앞뒤 프레임
PAD = 16  # 음절 앞뒤로 더 보는 프레임. 음절의 시각이 조금 어긋났을 수 있다
LAG = 80  # 가운데 자음의 가장 긴 길이 (프레임)
NEAR = 8  # ±40ms
BUMP = 5  # 25ms
SURE = 0.7
AGREED = 0.5  # 성대가 울리기 시작한 자리를 따로 찾은 값(phone_timing)과 TOGETHER_S 안에서 같으면 이만큼만 모여 있어도 된다
TOGETHER_S = 0.05
OFF = ("VV", "Vt", "CC")  # 개발 자료의 교차 검증에서 50ms 안에 든 비율이 85%에 못 미친 유형
LONGEST_S = 30.0
NEG = -1e9

NAMES = {"TV": "무성 자음에서 모음으로", "SV": "무성 마찰음에서 모음으로", "NV": "콧소리에서 모음으로", "LV": "흐름소리에서 모음으로", "GV": "반모음에서 모음으로", "DV": "유성 자음에서 모음으로", "ZV": "유성 마찰음에서 모음으로",
         "VN": "모음에서 콧소리 받침으로", "VL": "모음에서 흐름소리로", "VK": "모음에서 막힌 받침으로", "Vt": "모음에서 무성 자음으로", "Vd": "모음에서 유성 자음으로", "VV": "모음에서 다른 모음으로", "CC": "자음에서 자음으로"}
UNSURE = "자리가 여럿이라 정하지 않았습니다"
SKIPPED = "이 유형은 자동으로 잰 값이 자주 틀려 재지 않습니다"
OUTSIDE = "가장 그럴듯한 자리가 음절 밖이라 정하지 않았습니다. 음절의 시각을 먼저 살펴보세요"
SPLIT = "성대가 울리기 시작한 자리와 어긋나 정하지 않았습니다"
CROSSED = "이웃 경계와 겹쳐 정하지 않았습니다"
NO_SOUND = "이 음절의 소리가 거의 없습니다"

_FRICATIVE = {"s", "ɕ", "ʃ", "h", "ç", "x", "f", "θ", "ɸ"}
_CLASS = ({c: "N" for c in "mnŋɲɴɱ"} | {c: "L" for c in "ɾlɭrɹʎɫ"} | {c: "G" for c in "jwɥɰ"} | {c: "Z" for c in "zvðʑβɣʝʒ"})


def sort_of(symbol: str) -> str:
    """음소의 갈래: V 모음, N 콧소리, L 흐름소리, G 반모음, D 유성 파열·파찰, Z 유성 마찰, T 무성 파열·파찰, S 무성 마찰, K 막힌 받침, : 늘임."""
    if "̚" in symbol:
        return "K"
    kind, b = PH.kind(symbol), PH.base(symbol)
    if kind == PH.LONG:
        return ":"
    if kind == PH.VOWEL:
        return "V"
    if kind == PH.VOICELESS:
        return "S" if b in _FRICATIVE else "T"
    return _CLASS.get(b[:1], "D") if len(b) == 1 else "D"


def type_of(a: str, b: str) -> str:
    """두 갈래 사이 경계의 유형."""
    if b == "V" and a + "V" in NAMES and a != "V":
        return a + "V"
    if a in "V:":
        return "V" + b if b in "NLK" else "Vt" if b in "TS" else "Vd" if b in "DZ" else "VV"
    return "CC"


_bank: list[np.ndarray] = []


def _filters() -> np.ndarray:
    if not _bank:
        def mel(f):
            return 2595 * np.log10(1 + f / 700)

        e = 700 * (10 ** (np.linspace(mel(80), mel(7600), BANDS + 2) / 2595) - 1)
        f = np.arange(NFFT // 2 + 1) * SR / NFFT
        _bank.append(np.maximum(0, np.minimum((f - e[:-2, None]) / (e[1:-1] - e[:-2])[:, None], (e[2:, None] - f) / (e[2:] - e[1:-1])[:, None])).T)
    return _bank[0]


def spectrum(y: np.ndarray, a: int, b: int) -> np.ndarray:
    """프레임 [a, b)의 로그 멜 (dB). 프레임 k의 가운데는 k×5ms."""
    i0, need = a * HOP - WIN // 2, (b - a) * HOP + WIN
    x = np.zeros(need)
    s, e = max(0, i0), min(len(y), i0 + need)
    if e > s:
        x[s - i0:e - i0] = y[s:e]
    frames = np.lib.stride_tricks.sliding_window_view(x, WIN)[::HOP][:b - a] * np.hanning(WIN)
    return np.maximum(10 * np.log10(np.abs(np.fft.rfft(frames, NFFT)) ** 2 @ _filters() + 1e-10), FLOOR_DB)


def _turns(ac: np.ndarray) -> np.ndarray:
    """프레임마다 (성대가 울리기 시작한 자리, 멎은 자리)에 얼마나 가까운가. 자리에서 1, BUMP 프레임 떨어지면 0. 짧은 토막은 앞뒤와 같은 것으로 본다."""
    ok = ac > T.STRONG
    for value, least in ((True, T.MIN_VOICED), (False, T.MIN_GAP)):
        for i, j in T._runs(ok == value):
            if j - i < least and i > 0 and j < len(ok):
                ok[i:j] = not value
    out, t = np.zeros((len(ac), 2)), np.arange(len(ac))
    for i, j in T._runs(ok):
        for c, at in ((0, i), (1, j)):
            if 0 < at < len(ok):
                out[:, c] = np.maximum(out[:, c], 1 - np.abs(t - at) / BUMP)
    return out


def changes(y: np.ndarray, a: int, b: int) -> np.ndarray:
    """프레임 [a, b)마다 (소리가 바뀐 크기, 중간 대역, 높은 대역, 주기성의 변화, 울리기 시작한 자리, 멎은 자리). 앞의 넷은 뒤에서 앞을 뺀 값이다."""
    m = SIDE + 1 + 2 * T.MIN_GAP
    M, (ac, _db) = spectrum(y, a - m, b + m), T.voicing(y, a - m, b + m)
    c, v = np.concatenate([np.zeros((1, BANDS)), np.cumsum(M, 0)]), np.concatenate([[0.0], np.cumsum(ac)])
    t = np.arange(m, m + b - a)
    d = ((c[t + 1 + SIDE] - c[t + 1]) - (c[t] - c[t - SIDE])) / SIDE
    n = 6
    p = ((v[t + 1 + n] - v[t + 1]) - (v[t] - v[t - n])) / n
    return np.stack([np.sqrt((d ** 2).mean(1)) / 6, d[:, 8:18].mean(1) / 6, d[:, 28:].mean(1) / 6, 4 * p, *_turns(ac)[t].T], 1)


def _sum(x: np.ndarray, axis: int) -> np.ndarray:
    top = x.max(axis=axis, keepdims=True)
    return np.squeeze(top, axis) + np.log(np.exp(x - top).sum(axis=axis))


def _prior(where: int, sort: str, lag: np.ndarray) -> np.ndarray:
    """자음의 길이 (로그 정규). where: 0 첫소리, 1 가운데, 2 끝소리."""
    mu, sd = W.LENGTH[where].get(sort, W.LENGTH[where]["D"])
    x = np.log(lag)
    return -0.5 * ((x - mu) / sd) ** 2 - np.log(sd) - x


def spread(F: np.ndarray, sorts: list[str]) -> np.ndarray:
    """경계마다 자리의 분포 [경계, 프레임]. F: 음절 앞뒤 PAD를 더한 프레임의 changes."""
    n, size = len(sorts) - 1, len(F)
    e = np.stack([F @ np.array(W.CHANGE[type_of(sorts[q], sorts[q + 1])]) for q in range(n)])
    t = np.arange(size)
    near = np.maximum(1, t - PAD + W.SHIFT)
    head = np.where(t - PAD + W.SHIFT >= 1, _prior(0, sorts[0], near), NEG)
    left = size - PAD - t + W.SHIFT
    tail = np.where(left >= 1, _prior(2, sorts[-1], np.maximum(1, left)), NEG) if sorts[-1] != "V" else np.where(left >= W.SHIFT // 2, 0.0, np.where(left >= 1, -8.0, NEG))
    lag = np.arange(2, LAG)

    def step(p: np.ndarray, sort: str) -> np.ndarray:
        """p의 자리에서 sort가 이어진 뒤의 자리. 모음은 길이를 가리지 않는다."""
        if sort == "V":
            out = np.full(size, NEG)
            top = np.maximum.accumulate(p)
            run = np.log(np.maximum(np.cumsum(np.exp(np.clip(p - p.max(), -700, 0))), 1e-300)) + p.max()
            out[4:] = np.maximum(run, top)[:-4]
            return out
        view = np.lib.stride_tricks.sliding_window_view(np.concatenate([np.full(LAG, NEG), p]), LAG)[:size, ::-1]  # [t, j] = p[t - 1 - j]
        return _sum(view[:, 1:LAG - 1] + _prior(1, sort, lag)[None], 1)

    A = [head + e[0]]
    for q in range(1, n):
        A.append(step(A[-1], sorts[q]) + e[q])
    B = [tail]
    for q in range(n - 1, 0, -1):
        B.insert(0, step((B[0] + e[q])[::-1], sorts[q])[::-1])
    out = []
    for x, z in zip(A, B, strict=True):
        s = x + z
        s = np.exp(s - s.max())
        out.append(s / s.sum())
    return np.stack(out)


def edges(y: np.ndarray, start: float, end: float, symbols: tuple[str, ...], sure: float = SURE, off=OFF) -> dict[int, tuple[float | None, float | None, str]]:
    """y: to16을 거친 파형, 시각 0부터. 경계 번호 → (시각 또는 None, 점수, 까닭)."""
    sorts = [sort_of(s) for s in symbols]
    kinds = [type_of(a, b) for a, b in zip(sorts, sorts[1:])]
    if not kinds:
        return {}
    a, b = round(start / STEP) - PAD, round(start / STEP) + round(max(0.03, min(LONGEST_S, end - start)) / STEP) + PAD
    F = changes(y, a, b)
    i, j = max(0, round(start * SR)), max(0, round(end * SR))
    if j <= i or not len(y[i:j]) or 20 * np.log10(np.abs(y[i:j]).max() + 1e-12) < T.QUIET_DB + 10:
        return {q: (None, None, NO_SOUND) for q in range(len(kinds))}
    P, t, out = spread(F, sorts), np.arange(b - a), {}
    first = PH.onset(symbols)
    heard = T.onset(y, start, end) if first is not None else None
    for q, kind in enumerate(kinds):
        c = np.concatenate([[0.0], np.cumsum(P[q])])
        mass = c[np.minimum(len(t), t + NEAR + 1)] - c[np.maximum(0, t - NEAR)]
        k = int(mass.argmax())
        lo, hi, m = max(0, k - NEAR), min(len(t), k + NEAR + 1), float(mass[k])
        at = (a + float((P[q, lo:hi] * t[lo:hi]).sum() / m)) * STEP
        if kind in off:
            out[q] = (None, None, f"{NAMES[kind]} 가는 자리: {SKIPPED}")
        elif not start + PH.MIN_S * (q + 1) <= at <= end - PH.MIN_S * (len(kinds) - q):
            out[q] = (None, round(m, 3), f"{NAMES[kind]} 가는 자리: {OUTSIDE}")
        elif q == first and heard is not None and abs(heard[0] - at) > TOGETHER_S:
            out[q] = (None, round(m, 3), f"{NAMES[kind]} 가는 자리: {SPLIT}")
        elif m < (min(sure, AGREED) if q == first and heard is not None else sure):
            out[q] = (None, round(m, 3), f"{NAMES[kind]} 가는 자리: {UNSURE}")
        else:
            out[q] = (at, round(m, 3), f"{NAMES[kind]} 바뀌는 자리")
    while True:  # 차례가 뒤집히거나 붙은 경계는 점수가 낮은 쪽을 비운다
        got = [q for q in out if out[q][0] is not None]
        bad = next(((p, q) for p, q in zip(got, got[1:]) if out[q][0] - out[p][0] < (q - p) * PH.MIN_S), None)
        if bad is None:
            return out
        q = min(bad, key=lambda x: out[x][1])
        out[q] = (None, out[q][1], f"{NAMES[kinds[q]]} 가는 자리: {CROSSED}")


def measure(y: np.ndarray, sr: int, zero: float, spans: dict[str, tuple[float, float, tuple[str, ...]]], check: Callable[[], None] | None = None,
            tell: Callable[[float], None] | None = None) -> dict[str, dict[int, tuple[float | None, float | None, str]]]:
    """음절마다 경계를 잰다. spans: 음절 id → (시작, 끝, 음소들). zero: 파형의 첫 표본이 놓이는 원곡 시각(초)."""
    x, out = T.to16(y, sr), {}
    for k, (sid, (a, b, symbols)) in enumerate(spans.items()):
        if check is not None:
            check()
        out[sid] = {q: (None if t is None else t + zero, s, why) for q, (t, s, why) in edges(x, a - zero, b - zero, symbols).items()}
        if tell is not None and k % 8 == 0:
            tell((k + 1) / len(spans))
    return out
