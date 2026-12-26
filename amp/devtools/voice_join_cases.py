"""30초 경계의 연결을 보는 긴 합성 자료 (v0.7.5.1, 명세 3장). 성부마다 따로 만든 파형이 있다.

노래 비슷한 합성음이다. 사람이 부른 녹음이 아니다. 기존 자료(voice_sep_cases의 dev·final)는 손대지 않고 씨앗도 겹치지 않는다.
- 한 곡이 95초라 어느 방식으로 나눠도 경계가 세 번 온다. 경계마다 다른 상황(EVENTS)을 둔다
- 나누는 위치는 방식마다 다르다. 30초마다 자르면 30·60·90초, 1초씩 겹치면 29·58·87초 근처다. 그래서 상황은 경계 3.5초 앞에서 1초 뒤까지 이어진다
- dev: 중첩 길이·규칙을 정할 때 본다 · final: 후보와 채점기를 커밋한 뒤 한 번 돌린다
"""

from __future__ import annotations

import hashlib

import numpy as np

from amp.devtools import harmony_eval as H
from amp.devtools import harmony_track_eval as TE
from amp.devtools.synth import SR, VOWELS
from amp.devtools.voice_sep_cases import Case

EVENTS = ("평상", "지속음", "빠른 음", "교차", "유니즌", "옥타브", "퇴장·재진입")
SEED = {"dev": 751_100, "final": 7_511_900}
SONGS = {"dev": 7, "final": 14}
DUR = 95.0
MARKS = (30.0, 60.0, 90.0)
BEFORE, AFTER = 3.5, 1.0


def names(split: str) -> list[int]:
    return list(range(SONGS[split]))


def events(split: str, i: int) -> list[str]:
    """이 곡의 경계 셋에 둘 상황. 곡 일곱 개마다 상황이 세 번씩 고르게 온다."""
    k = len(EVENTS)
    return [EVENTS[(i + m * 2 + i // k) % k] for m in range(3)]


def make(split: str, i: int) -> Case:
    rng = np.random.default_rng([SEED[split], i])
    what = events(split, i)
    lines = 2 + i % 3  # 둘, 셋, 넷
    root = int(rng.integers(50, 60))
    level = [float(rng.uniform(-5, 0)) for _ in range(lines)]
    areas = [(m - BEFORE, m + AFTER) for m in MARKS]
    spans, area_of, t = [], [], 0.3
    for k, (a, b) in enumerate(areas):  # 경계 둘레와 그 사이를 따로 채운다
        for x in H._rhythm(rng, t, a, 0.3, 0.85):
            spans.append(x)
            area_of.append(-1)
        lo, hi = {"지속음": (4.4, 4.5), "빠른 음": (0.14, 0.24), "교차": (0.6, 0.8)}.get(what[k], (0.3, 0.85))
        for x in [(a, b)] if what[k] == "지속음" else H._rhythm(rng, a, b, lo, hi):
            spans.append(x)
            area_of.append(k)
        t = b
    for x in H._rhythm(rng, t, DUR - 0.3, 0.3, 0.85):
        spans.append(x)
        area_of.append(-1)
    n = len(spans)
    top = TE._walk(rng, n, 8, 12)
    offs = {2: (0, -4), 3: (0, -3, -7), 4: (0, -2, -5, -9)}[lines]
    degs = [[t + o + w for t, w in zip(top, TE._walk(rng, n, -1, 1) if j else [0] * n)] for j, o in enumerate(offs)]
    keep = np.ones((lines, n), bool)
    for q in range(n):
        ev = what[area_of[q]] if area_of[q] >= 0 else ""
        if ev == "교차" and q % 2:  # 위 두 성부가 음마다 자리를 바꾼다
            degs[0][q], degs[1][q] = degs[1][q], degs[0][q]
        elif ev == "유니즌":
            degs[1][q] = degs[0][q]
        elif ev == "옥타브":
            degs[1][q] = degs[0][q] - 7
        elif ev == "퇴장·재진입":
            keep[1, q] = False
    vow = [int(x) for x in rng.integers(0, len(VOWELS), n)]
    singers = rng.permutation(np.linspace(0.88, 1.14, lines))
    L = int(DUR * SR)
    stems, refs, notes = [], [], []
    for j in range(lines):
        at = [q for q in range(n) if keep[j, q]]
        x, f, nn = TE._sing([(*spans[q], H._deg(root, degs[j][q])) for q in at], DUR, rng, float(singers[j]), [vow[q] for q in at], level[j],
                            float(rng.uniform(8, 40)), float(rng.uniform(4.6, 6.6)), float(rng.uniform(0.04, 0.12)), 0.0)
        stems.append(H._reverb(x[:L], rng, 1.2, -9.0) if i % 4 == 3 else x[:L])
        refs.append(f)
        notes.append(nn)
    s = np.array(stems)
    y = s.sum(0)
    g = 0.5 / (np.abs(y).max() + 1e-12)
    c = Case(f"긴 곡 {i + 1}", split, (g * y).astype(np.float32), refs, notes, (), 5, stems=(g * s).astype(np.float32), kind="긴 곡")
    c.meets = TE.meetings(refs)
    return c


def _part(x: tuple[str, int]) -> bytes:
    c = make(*x)
    return hashlib.sha256(np.round(c.y * 32767).astype("<i2").tobytes() + repr((c.notes, events(*x))).encode()).digest()


def digest(split: str, run=map) -> str:
    """자료의 식별값. run: 여러 프로세스로 나눠 만들 때 쓸 map."""
    return hashlib.sha256(b"".join(run(_part, [(split, i) for i in names(split)]))).hexdigest()[:16]
