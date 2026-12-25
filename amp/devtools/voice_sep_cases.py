"""성부 분리 평가의 합성 자료 (v0.7.5, 명세 6장). 성부마다 따로 만든 파형이 있어 분리 결과를 채점할 수 있다.

노래 비슷한 합성음이다. 사람이 부른 녹음이 아니므로 여기서 나온 값을 실제 노래의 음질이나 정확도로 적지 않는다.
목소리를 만드는 함수는 harmony_track_eval의 것을 그대로 부른다 (고정한 자료·채점기는 손대지 않는다). 씨앗은 앞선 묶음들과 겹치지 않는다.
- dev: 채점기와 앱 연결을 볼 때 쓴다 · final: 코드·설정·채점기를 커밋한 뒤 한 번 돌린다
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from amp.devtools import harmony_eval as H
from amp.devtools import harmony_track_eval as TE
from amp.devtools.synth import SR, VOWELS

KINDS = ("두 성부", "세 성부", "네 성부", "다섯 성부", "교차", "합류·분기", "유니즌", "옥타브", "긴 쉼", "잔향", "잔여 반주", "30초 경계", "독창", "무음")
SEED = {"dev": 750_100, "final": 7_500_900}
VARIANTS = {"dev": 2, "final": 5}
FEWER = {"30초 경계": {"dev": 1, "final": 3}, "독창": {"dev": 1, "final": 4}, "무음": {"dev": 1, "final": 2}}
LONG_S, SHORT_S = 64.0, 8.0


@dataclass
class Case(TE.Case):
    stems: np.ndarray | None = None  # (V, L) 정답 파형. 합과 noise를 더하면 y
    kind: str = ""


def count(kind: str, split: str) -> int:
    return FEWER.get(kind, VARIANTS)[split]


def names(split: str, kinds=None) -> list[tuple[str, int]]:
    return [(k, v) for k in KINDS if not kinds or k in kinds for v in range(count(k, split))]


def _cross(rng, n: int, k: int, meet: int = 0, back: bool = False) -> tuple[list[int], list[int]]:
    """두 선율이 k번째 음에서 만난다. meet: 같은 음을 함께 부르는 수, back: 만난 뒤 제자리로 돌아간다."""
    lo, hi = TE._walk(rng, n, 3, 6), TE._walk(rng, n, 9, 12)
    for i in range(n):
        d = i - k
        if meet and 0 <= d < meet:
            lo[i] = hi[i] = 7 + d % 2
        elif not meet and d in (-1, 0):
            lo[i], hi[i] = 6 - d, 9 + d
        elif d >= max(meet, 1) and not back:
            lo[i], hi[i] = hi[i], lo[i]
    return lo, hi


def make(kind: str, split: str, variant: int) -> Case:
    rng = np.random.default_rng([SEED[split], KINDS.index(kind), variant])
    dur = LONG_S if kind == "30초 경계" else SHORT_S
    root = int(rng.integers(50, 60))
    spans = H._rhythm(rng, 0.3, dur - 0.3, 0.3, 0.85)
    n = len(spans)
    vow = [int(x) for x in rng.integers(0, len(VOWELS), n)]
    mid = int(rng.integers(n // 3, 2 * n // 3 + 1))
    parts: list[tuple[list, list, float]] = []
    level = lambda: float(rng.uniform(-5, 0))  # noqa: E731

    def mel(degs, keep=lambda i: True):
        at = [i for i in range(n) if keep(i)]
        return [(*spans[i], H._deg(root, degs[i])) for i in at], [vow[i] for i in at]

    lines = {"두 성부": 2, "세 성부": 3, "네 성부": 4, "다섯 성부": 5, "잔향": 3, "잔여 반주": 3, "30초 경계": 3, "독창": 1}
    if kind in lines:
        v = lines[kind]
        top = TE._walk(rng, n, 8, 12)
        offs = {1: (0,), 2: (0, -4), 3: (0, -3, -7), 4: (0, -2, -5, -9), 5: (0, -2, -4, -7, -11)}[v]
        wander = [TE._walk(rng, n, -1, 1) if i else [0] * n for i in range(v)]  # 나란히만 움직이지 않게
        parts = [(*mel([t + o + w for t, w in zip(top, wander[i])]), level()) for i, o in enumerate(offs)]
    elif kind in ("교차", "합류·분기"):
        a, b = _cross(rng, n, mid, 0 if kind == "교차" else 1 + variant % 3, back=kind == "합류·분기" and variant % 2 == 0)
        parts = [(*mel(a), level()), (*mel(b), level())]
        if variant % 2:
            parts.append((*mel([d - 7 for d in TE._walk(rng, n, 2, 5)]), level()))
    elif kind == "유니즌":
        d = TE._walk(rng, n, 4, 9)
        parts = [(*mel(d), level()), (*mel(d), level())]
    elif kind == "옥타브":
        d = TE._walk(rng, n, 1, 5)
        parts = [(*mel(d), level()), (*mel([x + 7 for x in d]), level() - 3)]
    elif kind == "긴 쉼":  # 가운데 성부가 앞뒤로만 부른다. 쉬는 동안의 누설을 잰다
        a, b = spans[max(1, n // 4)][0], spans[min(n - 1, 3 * n // 4)][0]
        parts = [(*mel(TE._walk(rng, n, 9, 12)), level()), (*mel(TE._walk(rng, n, 5, 7), lambda i: not a <= spans[i][0] < b), level()), (*mel(TE._walk(rng, n, 0, 3)), level())]
    elif kind != "무음":
        raise ValueError(kind)
    L = int(dur * SR)
    singers = rng.permutation(np.linspace(0.88, 1.14, max(2, len(parts))))
    stems, refs, notes = [], [], []
    for i, (m, v, db) in enumerate(parts):
        x, f, nn = TE._sing(m, dur, rng, float(singers[i]), v, db, float(rng.uniform(8, 40)), float(rng.uniform(4.6, 6.6)), float(rng.uniform(0.04, 0.12)), 0.0)
        stems.append(H._reverb(x[:L], rng, 1.2, -9.0) if kind == "잔향" else x[:L])
        refs.append(f)
        notes.append(nn)
    noise = H._residue(dur, rng, -18.0)[:L] if kind == "잔여 반주" else 0.002 * rng.standard_normal(L) if kind == "무음" else np.zeros(L)
    s = np.array(stems).reshape(len(stems), L)
    y = s.sum(0) + noise
    g = 0.5 / (np.abs(y).max() + 1e-12) if len(s) else 1.0
    c = Case(f"{kind} {variant + 1}", split, (g * y).astype(np.float32), refs, notes, (), 5, stems=(g * s).astype(np.float32), kind=kind)
    c.meets = TE.meetings(refs)
    return c


def cases(split: str = "dev", kinds=None) -> list[Case]:
    return [make(k, split, v) for k, v in names(split, kinds)]


def digest(split: str) -> str:
    """자료가 고정된 그대로인지 보는 값."""
    import hashlib

    h = hashlib.sha256()
    for c in cases(split):
        h.update(c.name.encode())
        h.update(np.round(c.y * 32767).astype("<i2").tobytes())
        h.update(repr(c.notes).encode())
    return h.hexdigest()[:16]
