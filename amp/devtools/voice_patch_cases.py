"""30초 경계의 국소 보정을 보는 긴 합성 자료 (v0.7.5.2, 명세 4장). 성부마다 따로 만든 파형이 있다.

노래 비슷한 합성음이다. 사람이 부른 녹음이 아니다. voice_join_cases(v0.7.5.1의 7곡·14곡)와는 씨앗·상황·길이가 다른 새 곡이고, 그 곡을 고쳐 만들지 않았다.
- 경계는 앱이 실제로 끊는 표본(SPAN의 배수, 약 30.0002초마다)이다. 상황은 경계 3.5초 앞에서 1초 뒤까지 둔다
- v0.7.5.1의 일곱 상황에 셋을 더했다: 자음(원본에 순간음이 있다), 쉼(모두 쉰다), 한쪽 쉼(경계에서 모두 멈추거나 시작한다)
- 다섯 곡에 하나는 마지막 경계 뒤가 0.12~0.6초뿐이다 (짧은 꼬리)
- dev: 방식·설정을 고를 때 · final: 코드와 규칙을 커밋한 뒤 한 번
"""

from __future__ import annotations

import hashlib

import numpy as np

from amp.devtools import harmony_eval as H
from amp.devtools import harmony_track_eval as TE
from amp.devtools.synth import SR, VOWELS
from amp.devtools.voice_sep_cases import Case
from amp.engine.harmony import joins as J

EVENTS = ("평상", "지속음", "빠른 음", "교차", "유니즌", "옥타브", "퇴장·재진입", "자음", "쉼", "한쪽 쉼")
QUIET = ("자음", "쉼", "한쪽 쉼")  # 보정기가 클릭을 고칠 일이 적은 상황. 비율을 따로도 적는다
SEED = {"dev": 7_521_000, "final": 75_219_000}
SONGS = {"dev": 10, "final": 20}
DUR = 95.0
BOUNDS = tuple(J.SPAN * k for k in (1, 2, 3))  # 44.1kHz 표본
BEFORE, AFTER = 3.5, 1.0


def names(split: str) -> list[int]:
    return list(range(SONGS[split]))


def events(split: str, i: int) -> list[str]:
    """이 곡의 경계 셋에 둘 상황. 열 곡마다 상황이 세 번씩 고르게 온다."""
    k = len(EVENTS)
    return [EVENTS[(i + m * 3 + i // k) % k] for m in range(3)]


def _burst(rng, at: int, n: int) -> np.ndarray:
    """파열음처럼 한 표본에서 시작해 6ms 동안 사라지는 잡음."""
    x, L = np.zeros(n), int(0.03 * SR)
    m = min(L, n - at)
    e = np.exp(-np.arange(m) / (0.006 * SR))
    x[at:at + m] = rng.standard_normal(m) * e
    x[at] = np.sign(x[at] or 1.0) * 2.5
    return x


def make(split: str, i: int) -> Case:
    rng = np.random.default_rng([SEED[split], i])
    what = events(split, i)
    lines = 2 + (i * 2 + i // 3) % 3  # 둘, 셋, 넷
    root = int(rng.integers(48, 62))
    level = [float(rng.uniform(-6, 0)) for _ in range(lines)]
    dur = BOUNDS[2] / SR + float(rng.uniform(0.12, 0.6)) if i % 5 == 4 else DUR
    areas = [(b / SR - BEFORE, min(b / SR + AFTER, dur - 0.05)) for b in BOUNDS]
    spans, area_of, t = [], [], float(rng.uniform(0.2, 0.6))
    side = [int(x) for x in rng.integers(0, 2, 3)]  # 한쪽 쉼: 0 = 경계에서 멈춘다, 1 = 경계에서 시작한다
    for k, (a, b) in enumerate(areas):
        at = BOUNDS[k] / SR
        for x in H._rhythm(rng, t, a, 0.28, 0.9):
            spans.append(x)
            area_of.append(-1)
        lo, hi = {"지속음": (4.4, 4.5), "빠른 음": (0.13, 0.25), "교차": (0.55, 0.85)}.get(what[k], (0.28, 0.9))
        got = [(a, b)] if what[k] == "지속음" else H._rhythm(rng, a, b, lo, hi)
        rest = {"쉼": (at - 0.35, at + 0.25), "한쪽 쉼": (at - 0.3, at) if side[k] else (at, at + 0.45)}.get(what[k])
        if rest is not None:  # 그 자리의 음표를 잘라 낸다
            got = [y for p, q in got for y in ((p, min(q, rest[0])), (max(p, rest[1]), q)) if y[1] - y[0] > 0.08]
        for x in got:
            spans.append((round(x[0], 3), round(x[1], 3)))
            area_of.append(k)
        t = b
    if dur - 0.3 - t > 0.3:
        for x in H._rhythm(rng, t, dur - 0.3, 0.28, 0.9):
            spans.append(x)
            area_of.append(-1)
    n = len(spans)
    top = TE._walk(rng, n, 8, 12)
    offs = {2: (0, -3), 3: (0, -2, -6), 4: (0, -3, -5, -8)}[lines]
    degs = [[t + o + w for t, w in zip(top, TE._walk(rng, n, -1, 1) if j else [0] * n)] for j, o in enumerate(offs)]
    keep = np.ones((lines, n), bool)
    for q in range(n):
        ev = what[area_of[q]] if area_of[q] >= 0 else ""
        if ev == "교차" and q % 2:
            degs[0][q], degs[1][q] = degs[1][q], degs[0][q]
        elif ev == "유니즌":
            degs[1][q] = degs[0][q]
        elif ev == "옥타브":
            degs[1][q] = degs[0][q] - 7
        elif ev == "퇴장·재진입":
            keep[lines - 1, q] = False
    vow = [int(x) for x in rng.integers(0, len(VOWELS), n)]
    singers = rng.permutation(np.linspace(0.86, 1.16, lines))
    L = int(dur * SR)
    stems, refs, notes = [], [], []
    for j in range(lines):
        at = [q for q in range(n) if keep[j, q]]
        x, f, nn = TE._sing([(*spans[q], H._deg(root, degs[j][q])) for q in at], dur, rng, float(singers[j]), [vow[q] for q in at], level[j],
                            float(rng.uniform(6, 45)), float(rng.uniform(4.4, 6.8)), float(rng.uniform(0.04, 0.12)), 0.0)
        x = np.pad(x[:L], (0, max(0, L - len(x))))
        for k, ev in enumerate(what):
            if ev == "자음" and j == k % lines:  # 하나는 경계 표본에 바로, 나머지는 3ms 안에
                x = x + 0.6 * np.abs(x).max() * _burst(rng, BOUNDS[k] + (0 if i % 2 else int(rng.integers(-130, 131))), L)
        stems.append(H._reverb(x, rng, 1.2, -9.0)[:L] if i % 4 == 2 else x)
        refs.append(f)
        notes.append(nn)
    s = np.array(stems)
    y = s.sum(0)
    g = 0.5 / (np.abs(y).max() + 1e-12)
    c = Case(f"새 곡 {i + 1}", split, (g * y).astype(np.float32), refs, notes, (), 5, stems=(g * s).astype(np.float32), kind="새 곡")
    c.meets = TE.meetings(refs)
    return c


def _part(x: tuple[str, int]) -> bytes:
    c = make(*x)
    return hashlib.sha256(np.round(c.y * 32767).astype("<i2").tobytes() + repr((c.notes, events(*x))).encode()).digest()


def digest(split: str, run=map) -> str:
    """자료의 식별값. run: 여러 프로세스로 나눠 만들 때 쓸 map."""
    return hashlib.sha256(b"".join(run(_part, [(split, i) for i in names(split)]))).hexdigest()[:16]
