"""성부 가사 인식에서 한 줄로 뭉개졌거나 빠진 자리를 찾아 짧게 다시 듣는다 (v0.8.1). torch·whisper 비의존 순수 함수.

같은 말을 여러 번 부르면 Whisper가 한 번만 적고 시각을 그 전체에 걸쳐 놓는 일이 있다. 결과가 있으니 v0.8.0의 '빈 구간'에는 잡히지 않는다.
또 3초가 안 되는 줄이 쉼을 두고 이어지면 줄마다 따로 재어 3초를 못 채우므로 역시 잡히지 않는다 (docs/eval_v085/repeats.md).

- 얇은 줄: 소리는 긴데 글자가 몇 없는 줄. 길게 끈 음절일 수도 있으므로 다시 들을 뿐이고, 더 나은 결과가 있을 때만 바꾼다
- 덮지 못한 소리: 글자 수로 볼 때 어떤 낱말도 맡을 수 없는 소리. 가까운 것끼리 모아 잰다
- 다시 들을 창은 쉼에서 끊고 짧게 둔다. 짧은 창에는 되풀이가 두세 번만 들어가 뭉개지지 않는다
부른 횟수를 짐작해 글자를 늘리지 않는다. 다시 들어 나온 것만 쓴다."""

from __future__ import annotations

import math

import numpy as np

VERSION = 3
DT = 0.02
SYL_S = 1.4  # 글자 하나가 맡을 수 있는 가장 긴 소리 (초). 이보다 긴 소리는 다시 듣는다
THIN_MIN_S = 6.0  # 이보다 짧은 줄은 얇다고 보지 않는다
THIN_S = 1.1  # 소리가 글자마다 이보다 길면 얇은 줄
NEED_S = 1.5  # 덮지 못한 소리가 가까이 모여 이만큼은 되어야 다시 듣는다
APART_S = 1.2  # 이만큼까지 떨어진 것은 한자리로 센다
WINDOW_S = 9.0  # 다시 들을 창의 가장 긴 길이
PHRASE_S = 4.5  # 뭉개진 자리에서는 쉼에서 끊은 소절 하나씩. 소절 둘을 한 창에 넣으면 또 하나로 적었다
PAD_S = 0.3
BESIDE_S = 3.0  # 다시 들어 말이 나온 자리에서 이만큼 안이면 한 번 더 듣는다
LEFT_S = 5.0  # 다시 듣지 않더라도 덮지 못한 소리가 가까이 모여 이만큼이면 알린다
MORE = 1.3  # 다시 들은 글자가 이만큼(배)은 늘어야 얇은 줄을 바꾼다


def letters(text: str) -> int:
    return sum(c.isalnum() for c in text)


def size(text: str) -> float:
    """음절 수의 어림. 영어는 글자 셋을 한 음절로, 한자는 두 음절로 센다."""
    return sum(1 / 3 if c.isascii() else 2 if "\u4e00" <= c <= "\u9fff" else 1 for c in text if c.isalnum())


def voiced(active: np.ndarray, a: float, b: float) -> float:
    return float(np.count_nonzero(active[max(0, int(a / DT)): max(0, int(math.ceil(b / DT)))])) * DT


def thin(active: np.ndarray, seg: dict) -> bool:
    """소리에 견줘 글자가 너무 적은 줄."""
    v = voiced(active, seg["start"], seg["end"])
    return v >= THIN_MIN_S and v > THIN_S * size(seg["text"])


def covered(active: np.ndarray, segments: list[dict]) -> np.ndarray:
    """낱말이 맡은 소리. 낱말마다 글자 수로 정한 길이까지만 (앞에서부터)."""
    out = np.zeros(len(active), dtype=bool)
    for s in segments:
        for w in s.get("words") or [{"text": s["text"], "start": s["start"], "end": s["end"]}]:
            left = int(SYL_S * max(1.0, size(w["text"])) / DT)
            for i in range(max(0, int(w["start"] / DT)), min(len(active), int(math.ceil(w["end"] / DT)) + 1)):
                if left <= 0:
                    break
                out[i] = True
                left -= bool(active[i])
    return out


def places(active: np.ndarray, segments: list[dict]) -> list[tuple[float, float, bool]]:
    """다시 들을 자리 (시작 초, 끝 초, 얇은 줄이 있는가). 얇은 줄은 통째로, 나머지는 덮지 못한 소리만."""
    active = np.asarray(active, dtype=bool)
    need = active & ~covered(active, segments)
    flat = [s for s in segments if thin(active, s)]
    for s in flat:
        a, b = int(s["start"] / DT), int(math.ceil(s["end"] / DT))
        need[a:b] |= active[a:b]
    at = np.flatnonzero(need)
    if not len(at):
        return []
    cut = np.flatnonzero(np.diff(at) * DT > APART_S) + 1
    spans = [(float(g[0]) * DT, float(g[-1] + 1) * DT) for g in np.split(at, cut) if len(g) * DT >= NEED_S]
    return [(a, b, any(min(b, s["end"]) > max(a, s["start"]) for s in flat)) for a, b in spans]


def left(active: np.ndarray, segments: list[dict]) -> list[list[float]]:
    """소리는 긴데 적힌 글자가 너무 적은 자리. 다시 듣지 않고 알리기만 한다. 줄이 그 자리를 덮고 있어 '글자가 없는 구간'에는 잡히지 않는다."""
    out: list[list[float]] = []  # 시작, 끝, 덮지 못한 소리
    for a, b, _flat in places(active, segments):
        if out and a - out[-1][1] <= BESIDE_S:
            out[-1] = [out[-1][0], b, out[-1][2] + b - a]
        else:
            out.append([a, b, b - a])
    return [[round(a, 3), round(b, 3)] for a, b, s in out if s >= LEFT_S]


def rest(active: np.ndarray, segments: list[dict]) -> list[tuple[float, float, bool]]:
    """한 번 다시 들은 뒤에도 남은 자리. 다시 들어 말이 나온 자리의 곁만 소절 하나씩 한 번 더 듣는다. 말이 나오지 않은 자리(허밍·숨)는 되풀이해 듣지 않는다."""
    new = [s for s in segments if s.get("second_pass")]
    return [(a, b, True) for a, b, _flat in places(active, segments) if any(s["start"] < b + BESIDE_S and s["end"] > a - BESIDE_S for s in new)]


def windows(active: np.ndarray, spots: list[tuple[float, float, bool]]) -> list[tuple[float, float]]:
    """자리마다 쉼에서 끊은 짧은 창. 창끼리 겹치지 않는다."""
    from amp.lyrics.asr import phrase_clips

    out: list[tuple[float, float]] = []
    for a, b, flat in spots:
        lo, hi = max(0, int(a / DT)), min(len(active), int(math.ceil(b / DT)))
        for x, y in phrase_clips(np.asarray(active[lo:hi], dtype=bool), longest=PHRASE_S if flat else WINDOW_S, pad=PAD_S, rest=0.25):
            x, y = max(0.0, a + x - (PAD_S if not x else 0.0)), min(len(active) * DT, a + y + (PAD_S if y >= (hi - lo) * DT - 1e-6 else 0.0))
            if out:
                x = max(x, out[-1][1])
            if y - x > 0.3:
                out.append((round(x, 3), round(y, 3)))
    return out


def choose(first: list[dict], again: list[dict], active: np.ndarray, suspect) -> tuple[list[dict], int]:
    """(줄들, 새로 넣은 수). suspect(줄): 믿지 못할 줄인가. 앞에서 믿을 만하게 들은 자리는 바꾸지 않는다. 얇은 줄은 다시 들어 글자가 분명히 늘었을 때만 바꾼다."""
    active = np.asarray(active, dtype=bool)
    good = [s for s in again if not suspect(s) and s["text"].strip() and not held(s["text"])]
    out, used = [], []
    for s in first:
        if not thin(active, s):
            out.append(s)
            continue
        got = [g for g in good if _shared(g, s) > 0.5 * max(1e-3, g["end"] - g["start"])]
        if got and size("".join(g["text"] for g in got)) >= MORE * size(s["text"]):
            used += got
        else:
            out.append(s)
    base = list(out)
    for g in good:
        if not any(g is u for u in used):
            kept = [s for s in base if not suspect(s)]
            if any(_words_shared(g, s) > 0.3 * max(1e-3, g["end"] - g["start"]) or _same(g, s) for s in kept):
                continue
        out.append({**g, "second_pass": True})
    out = [s for s in out if s.get("second_pass") or not (suspect(s) and any(_shared(s, g) > 0 for g in out if g.get("second_pass") and g is not s))]
    return sorted(out, key=lambda s: s["start"]), sum(bool(s.get("second_pass")) for s in out) - sum(bool(s.get("second_pass")) for s in first)


def _shared(a: dict, b: dict) -> float:
    return max(0.0, min(a["end"], b["end"]) - max(a["start"], b["start"]))


def held(text: str) -> bool:
    """모음 하나만 셋 넘게 이어 적은 글(ああああ, 아아아, oh oh oh). 길게 끈 음절을 다시 들으면 이렇게 나온다. 다시 들어 새로 넣을 말로 쓰지 않는다."""
    s = [c for c in text.lower() if c.isalnum() or c in "ー〜"]
    kinds = {c for c in s if c not in "hー〜"}
    if len(s) < 3 or len(kinds) != 1:
        return False
    c = kinds.pop()
    return c in "aeiouあいうえおアイウエオ" or "가" <= c <= "힣" and (ord(c) - 0xAC00) // 588 == 11 and (ord(c) - 0xAC00) % 28 == 0


def _same(g: dict, s: dict) -> bool:
    """g가 s의 낱말을 같은 때에 다시 들은 것인가 (길게 끈 음절). 시각이 다르면 같은 말이라도 다른 발화다."""
    over = [w for w in s.get("words") or [s] if _shared(g, w) > 0]
    text = "".join(c for c in g["text"] if c.isalnum()).lower()
    return bool(over) and text in "".join(c for w in over for c in w["text"] if c.isalnum()).lower() and sum(_shared(g, w) for w in over) > 0.5 * max(1e-3, g["end"] - g["start"])


def _words_shared(g: dict, s: dict) -> float:
    """g가 s의 낱말과 겹치는 길이. 줄의 시각은 앞뒤의 빈 자리까지 덮기도 한다."""
    return sum(_shared(g, {"start": w["start"], "end": min(w["end"], w["start"] + SYL_S * max(1.0, size(w["text"])))}) for w in s.get("words") or [s])
