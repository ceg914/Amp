"""프레임별 피치 후보 → 성부 (v0.7.4). numpy·scipy만 쓴다.

v0.7.0의 voices.track_voices는 줄기를 시작한 순서대로 가까운 성부에 붙인다. 음이 바뀌는 순간에는 분석 창(128ms) 때문에
앞 음과 뒤 음이 0.1초쯤 겹쳐 잡히는데, 그때 뒤 음이 다른 성부로 넘어가는 일이 잦았다. 여기서는 구간 전체를 보고 한 번에 잇는다.

1. 음 줄기(stem): 이어지는 후보를 묶는다. 한 후보를 두 줄기가 나눠 갖는 프레임(유니즌·교차)은 표시한다
2. 가짜 줄기 빼기: 더 센 줄기의 한 옥타브(또는 옥타브+5도) 아래에 붙어 다니는 약한 줄기
3. 성부 수: 겹치는 줄기를 V개로 나눌 때 버려지는 양이 얼마 안 되는 가장 작은 V (또는 사용자가 정한 수 이하).
   겹치는 소리가 없으면 예상 성부 수를 크게 줘도 성부를 만들지 않는다
4. 연결: 줄기 끝 → 다음 줄기 시작의 비용(음정 + 쉰 시간) 합이 구간 전체에서 가장 작은 V개의 길 (최소 비용 할당).
   겹침은 TRANSITION_FRAMES까지 허용하고, 겹친 곳은 두 줄기의 신뢰도가 뒤집히는 프레임에서 자른다
5. 표시: 유니즌·교차·연결 애매함·성부 수를 넘은 줄기

점수(confidence)는 배음 합의 상대 크기 × 배음 근거로 만든 규칙 점수다. 모델이 낸 확률이 아니다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from amp.engine.dsp.multipitch import PITCH_SR, Candidates

VERSION = "1"
# 프레임 표시 (비트)
UNISON = 1  # 다른 성부와 같은 높이 (두 성부가 후보 하나를 나눠 가짐)
CROSSING = 2  # 다른 성부와 높이 순서가 바뀌는 곳 근처
AMBIGUOUS = 4  # 다른 성부에 이어도 비용이 비슷함
UNISON_GAP = 8  # 이 성부는 비어 있지만 다른 성부와 같은 음을 부르고 있을 수 있음
OCTAVE = 16  # 옥타브 위·아래 성부가 가려져 있을 수 있음
LOW_SCORE = 32  # 규칙 점수가 낮음

MAX_STEP_CENTS = 80.0
MAX_SHARED_FRAMES = 30  # 두 줄기가 후보 하나를 이보다 오래 나눠 가지면 한 줄기로 본다 (긴 유니즌은 빈 구간 + 표시로)
EDGE_DB, EDGE_IN = 6.0, (9, 26)  # trim_edges: 안쪽 기준 구간(프레임)보다 이만큼 작으면 끝을 자른다
TRANSITION_FRAMES = 16  # 음이 바뀔 때 앞뒤 줄기가 겹칠 수 있는 최대 프레임 (분석 창 128ms + 여유)
UNISON_CENTS = 50.0
GAP_FRAMES = {"weak": 3, "normal": 6, "strong": 12}  # 추적 강도: 줄기가 끊기지 않고 건너는 빈 프레임
MIN_STEM = {"low": 12, "normal": 8, "high": 6}  # 민감도: 줄기로 보는 최소 프레임
MIN_SCORE = {"low": 0.4, "normal": 0.3, "high": 0.2}  # 민감도: 줄기 평균 점수 하한
REL_SALIENCE = {"low": 0.35, "normal": 0.25, "high": 0.16}  # 민감도: 후보 하한 (첫 후보 대비)
REL_HARMONIC = 0.3  # 배음 자리 후보를 프레임에서는 너그럽게 받고, 줄기 단위로 다시 거른다
HARM_SCORE = 0.65  # 배음 자리 줄기를 점수만으로 받아들이는 기준 (v0.7.0의 프레임 기준과 같은 값)
OCTAVE_SCORE = 0.38  # 배음 자리 줄기의 점수 하한
OCTAVE_DB = 8.0  # 아래 성부의 짝수(3배) 배음이 이웃 배음보다 이만큼 크면 그 자리에 다른 성부가 있다고 본다
START_COST = 14.0  # 성부를 하나 더 여는 비용 (반음)
GAP_COST_PER_S = 1.5
AMBIGUOUS_COST = 1.0
BIG = 1e6
CROSS_COST = 2.0  # 가만히 있는 성부 하나를 뛰어넘을 때
CONVEX = 0.03  # 도약을 두 성부에 나눠 싣게 하는 정도: 나란히 움직이는 두 성부가 서로 뒤바뀌지 않는다


@dataclass(frozen=True)
class TrackParams:
    max_voices: int = 4
    expected: int | None = None  # 예상 성부 수 (상한으로 쓴다. 없는 성부를 만들지 않는다)
    sensitivity: str = "normal"
    strength: str = "normal"


@dataclass
class Stem:
    frames: np.ndarray
    cents: np.ndarray
    conf: np.ndarray
    shared: np.ndarray  # 다른 줄기와 후보를 나눠 가진 프레임인지
    piece: tuple[int, int] = (-1, 0)  # split_at_exchanges로 나눈 조각: (원래 줄기, 순서)

    @property
    def a(self) -> int:
        return int(self.frames[0])

    @property
    def b(self) -> int:
        return int(self.frames[-1])

    def __len__(self) -> int:
        return len(self.frames)

    @property
    def score(self) -> float:
        return float(np.mean(self.conf))

    def fit(self, tail: bool, n: int = 30) -> tuple[float, float]:
        """끝(또는 처음) 부분의 높이와 기울기(센트/프레임). 비브라토가 고르게 지워지도록 0.3초로 맞춘다."""
        sl = slice(-n, None) if tail else slice(None, n)
        fr, ce = self.frames[sl].astype(float), self.cents[sl]
        if len(fr) < 10:
            return float(np.median(ce)), 0.0
        ref = fr[-1] if tail else fr[0]
        k, _b = np.polyfit(fr - ref, ce, 1)
        near = ce[-10:] if tail else ce[:10]
        return float(np.median(near)), float(np.clip(k, -20.0, 20.0))


@dataclass
class Tracked:
    """성부 배열 (V, T). 성부 순서는 높이 중앙값이 높은 순서이며 표시 순서일 뿐이다."""

    f0_hz: np.ndarray
    confidence: np.ndarray
    flags: np.ndarray  # (V, T) uint8
    unassigned: list = field(default_factory=list)  # 성부 수를 넘어 넣지 못한 줄기: (시작 프레임, 끝 프레임, 센트, 점수)
    links: list = field(default_factory=list)  # 애매한 연결: (프레임, 성부, 다른 성부)
    info: dict = field(default_factory=dict)


def _cents(f):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1200.0 * np.log2(f / 440.0) + 6900.0


def _hz(cents):
    return 440.0 * 2.0 ** ((np.asarray(cents) - 6900.0) / 1200.0)


def harmonic_suspects(c: Candidates) -> np.ndarray:
    """(T, K) 먼저 고른 더 센 후보의 2·3·4배 자리에 있으면서 점수가 HARM_SCORE보다 작은 후보."""
    cents = _cents(c.f0_hz)
    out = np.zeros(cents.shape, bool)
    for k in range(1, c.k):
        for j in range(k):
            d = cents[:, k] - cents[:, j]
            for m in (1200, 1902, 2400):
                out[:, k] |= np.abs(d - m) < 40
    return out & (c.salience < HARM_SCORE * np.maximum(c.salience[:, :1], 1e-9))


def add_octave_stems(stems: list[Stem], c: Candidates, sus: np.ndarray, mag: np.ndarray, gap: int, min_frames: int) -> list[Stem]:
    """배음 자리 후보만으로 줄기를 따로 만들고, 아래 성부의 배음 근거(harmonic_excess)가 있는 것만 받아들인다.
    이미 있는 줄기와 같은 높이면 그 줄기의 빈 프레임을 메운다."""
    extra = trim_edges(build_stems(c, gap, min_frames, ~sus & np.isfinite(c.f0_hz)), mag)
    T = c.n
    grid = np.full((len(stems), T), np.nan)
    for i, s in enumerate(stems):
        grid[i, s.frames] = s.cents
    out = list(stems)
    for s in extra:
        if s.score < OCTAVE_SCORE:
            continue
        low = grid[:, s.frames]
        for m, cents in ((2, 1200), (3, 1902), (2, 2400)):
            on = np.abs(s.cents - low - cents) < 45
            if not len(on) or on.sum(axis=1).max() < 0.6 * len(s):
                continue
            j = int(np.argmax(on.sum(axis=1)))
            fr = s.frames[on[j]]
            others = [_hz(np.where(np.isfinite(grid[o][fr]), grid[o][fr], 40000.0)) for o in range(len(stems))
                      if o != j and np.isfinite(grid[o][fr]).any() and np.nanmedian(np.abs(grid[o][fr] - s.cents[on[j]])) > 80]
            ex = harmonic_excess(mag, fr, _hz(grid[j][fr]), m, others=others)
            if np.isfinite(ex).sum() < min_frames or np.nanmedian(ex) < OCTAVE_DB:
                break
            for n, o in enumerate(out):  # 같은 높이의 줄기에 붙인다
                both = min(o.b, s.b) - max(o.a, s.a)
                if both > -gap and abs(float(np.median(o.cents)) - float(np.median(s.cents))) < 80:
                    new = ~np.isin(s.frames, o.frames)
                    fr2 = np.r_[o.frames, s.frames[new]]
                    k = np.argsort(fr2)
                    out[n] = Stem(fr2[k], np.r_[o.cents, s.cents[new]][k], np.r_[o.conf, s.conf[new]][k], np.r_[o.shared, s.shared[new]][k])
                    break
            else:
                out.append(s)
            break
    return sorted(out, key=lambda s: (s.a, -s.cents[0]))


def build_stems(c: Candidates, gap: int = 6, min_frames: int = 5, skip: np.ndarray | None = None) -> list[Stem]:
    """이어지는 후보를 줄기로 묶는다. 후보가 하나로 합쳐진 곳(유니즌·교차)은 두 줄기가 같은 후보를 나눠 갖는다.
    skip: 쓰지 않을 후보 (T, K)."""
    cents = _cents(c.f0_hz)
    if skip is not None:
        cents = np.where(skip, np.nan, cents)
    first = np.maximum(c.salience[:, :1], 1e-9)
    conf = np.clip(c.salience / first, 0, 1) * np.clip(c.evidence, 0, 1)
    active: list[dict] = []
    done: list[dict] = []
    for t in range(c.n):
        cand = [k for k in range(c.k) if np.isfinite(cents[t, k])]
        pairs = []
        for ai, a in enumerate(active):
            g = t - a["f"][-1]
            pred = a["c"][-1] + a["s"] * g
            lim = MAX_STEP_CENTS + 10.0 * (g - 1)
            pairs += [(abs(cents[t, k] - pred), ai, k) for k in cand if abs(cents[t, k] - pred) <= lim]
        pairs.sort()
        used_a: set[int] = set()
        taker: dict[int, int] = {}
        for _d, ai, k in pairs:
            if ai not in used_a and k not in taker:
                taker[k] = ai
                used_a.add(ai)
        frozen: set[int] = set()
        for ai, a in enumerate(active):  # 나눠 갖는 동안 기울기는 그대로 둔다 (갈라진 뒤 가던 방향으로 이어지게)
            if ai in used_a:
                continue
            pred = a["c"][-1] + a["s"] * (t - a["f"][-1])
            near = [(abs(cents[t, k] - pred), k) for k in taker if abs(cents[t, k] - pred) <= UNISON_CENTS * 1.5]
            if near:
                k = min(near)[1]
                a["f"].append(t)
                a["c"].append(cents[t, k])
                a["p"].append(conf[t, k])
                frozen.update((ai, taker[k]))
                used_a.add(ai)
        for k, ai in taker.items():
            a = active[ai]
            x = cents[t, k]
            if ai not in frozen:
                step = (x - a["c"][-1]) / max(1, t - a["f"][-1])
                a["s"] = float(np.clip(0.6 * a["s"] + 0.4 * step, -30, 30))
            a["f"].append(t)
            a["c"].append(x)
            a["p"].append(conf[t, k])
        active += [{"f": [t], "c": [cents[t, k]], "p": [conf[t, k]], "s": 0.0} for k in cand if k not in taker]
        keep = []
        for a in active:
            (keep if t - a["f"][-1] <= gap else done).append(a)
        active = keep
    done += active
    stems = [Stem(np.asarray(a["f"]), np.asarray(a["c"], float), np.asarray(a["p"], float), np.zeros(len(a["f"]), bool))
             for a in done if len(a["f"]) >= min_frames]
    return _resolve_shared(stems, c.n, gap, min_frames)


def _runs(mask) -> list[tuple[int, int]]:
    d = np.diff(np.r_[0, np.asarray(mask, dtype=np.int8), 0])
    return [(int(a), int(b)) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))]


def _resolve_shared(stems: list[Stem], T: int, gap: int, min_frames: int) -> list[Stem]:
    """같은 후보를 나눠 가진 부분 정리. 붙었다가 다시 갈라진 짧은 구간(교차·짧은 유니즌)만 두 줄기에 남긴다.
    갈라지지 않고 끝나거나 처음부터 붙어 있거나 MAX_SHARED_FRAMES보다 길면 근거가 약한 쪽에서 그 부분을 지운다."""
    n = len(stems)
    C = [np.full(s.b - s.a + 1, np.nan) for s in stems]  # 줄기마다 자기 구간만 담은 배열 (긴 구간에서 메모리·시간을 아낀다)
    P = [np.zeros(s.b - s.a + 1) for s in stems]
    base = [s.a for s in stems]
    last = [s.b for s in stems]
    for c, p, s in zip(C, P, stems):
        c[s.frames - s.a], p[s.frames - s.a] = s.cents, s.conf
    near: list[list[int]] = [[] for _ in range(n)]
    active: list[int] = []
    for i in range(n) if all(x <= y for x, y in zip(base, base[1:])) else sorted(range(n), key=lambda i: base[i]):
        active = [j for j in active if last[j] >= base[i]]
        for j in active:
            near[i].append(j)
            near[j].append(i)
        active.append(i)

    def same(i, j) -> tuple[int, np.ndarray]:
        a, b = max(base[i], base[j]), min(last[i], last[j]) + 1
        return a, np.abs(C[i][a - base[i]:b - base[i]] - C[j][a - base[j]:b - base[j]]) < 1.0

    own = []
    for i in range(n):
        other = np.zeros(len(C[i]), bool)
        for j in near[i]:
            a, m = same(i, j)
            other[a - base[i]:a - base[i] + len(m)] |= m
        own.append(P[i][~other].sum())
    rank = {i: k for k, i in enumerate(sorted(range(n), key=lambda i: own[i]))}  # 자기만의 근거가 적은 줄기부터 양보한다
    for i in sorted(range(n), key=lambda i: rank[i]):
        for j in sorted((j for j in near[i] if rank[j] > rank[i]), key=lambda j: -rank[j]):
            a0, m = same(i, j)
            if not m.any():
                continue
            fi, fj = np.flatnonzero(np.isfinite(C[i])) + base[i], np.flatnonzero(np.isfinite(C[j])) + base[j]
            for a, b in _runs(np.convolve(m, np.ones(3), mode="same") > 0):
                if (b + a0 >= fi[-1] - gap or b + a0 >= fj[-1] - gap or a + a0 <= fi[0] + gap or b - a > MAX_SHARED_FRAMES):
                    k = np.flatnonzero(m[a:b]) + a + a0 - base[i]
                    C[i][k] = np.nan
    out = []
    for i in range(n):
        on = np.flatnonzero(np.isfinite(C[i]))
        if not len(on):
            continue
        shared = np.zeros(len(C[i]), bool)
        for j in near[i]:
            a, m = same(i, j)
            shared[a - base[i]:a - base[i] + len(m)] |= m
        for fr in np.split(on, np.flatnonzero(np.diff(on) > gap + 1) + 1):
            if len(fr) >= min_frames:
                h = shared[fr]
                out.append(Stem(fr + base[i], C[i][fr], P[i][fr] * np.where(h, 0.5, 1.0), h))
    return sorted(out, key=lambda s: (s.a, -s.cents[0]))


def harmonic_level(mag: np.ndarray, frames: np.ndarray, f0: np.ndarray, sr: int = PITCH_SR, n_harm: int = 5) -> np.ndarray:
    """줄기의 배음(1~5배) 음량 dB. 평탄화하지 않은 스펙트럼에서 잰다."""
    F = mag.shape[0]
    df = sr / (2 * (F - 1))
    p = np.zeros(len(frames))
    for h in range(1, n_harm + 1):
        i = np.round(f0 * h / df).astype(int)
        ok = i < F - 1
        i = np.clip(i, 1, F - 2)
        v = np.maximum(np.maximum(mag[i - 1, frames], mag[i, frames]), mag[i + 1, frames])
        p += np.where(ok, v.astype(float) ** 2, 0.0)
    return 10 * np.log10(np.maximum(p, 1e-20))


def trim_edges(stems: list[Stem], mag: np.ndarray, min_frames: int = 5) -> list[Stem]:
    """줄기 앞뒤의 번짐과 잔향 꼬리를 자른다.
    창 가운데가 소리의 끝에 오면 크기가 절반(-6dB)이 된다. 그래서 0.1~0.25초 안쪽보다 6dB 넘게 작은 끝부분을 버린다."""
    out = []
    for s in stems:
        L = harmonic_level(mag, s.frames, _hz(s.cents))
        a, b = 0, len(s)
        while b - a > min_frames + EDGE_IN[1] and L[b - 1] < np.median(L[b - EDGE_IN[1]:b - EDGE_IN[0]]) - EDGE_DB:
            b -= 1
        while b - a > min_frames + EDGE_IN[1] and L[a] < np.median(L[a + EDGE_IN[0]:a + EDGE_IN[1]]) - EDGE_DB:
            a += 1
        out.append(Stem(s.frames[a:b], s.cents[a:b], s.conf[a:b], s.shared[a:b], s.piece))
    return out


def split_at_exchanges(stems: list[Stem], margin: int = 8) -> list[Stem]:
    """한 성부가 떠난 높이에 다른 성부가 같은 때 들어오면 한 줄기로 붙는다 (예: 위 73→76, 아래 69→73 이면 73이 이어짐).
    줄기의 위아래에서 하나가 끝나고 반대쪽에서 하나가 시작하는 때에 그 줄기를 나눠, 연결 단계에서 두 해석을 비교한다."""
    A, B = np.array([s.a for s in stems]), np.array([s.b for s in stems])
    pairs = []  # (앞 줄기, 뒤 줄기, 시각, 앞 높이, 뒤 높이)
    for x in range(len(stems)):
        for y in np.flatnonzero(np.abs(A - B[x]) <= TRANSITION_FRAMES + 4):
            if y != x:
                pairs.append((x, int(y), (int(B[x]) + int(A[y])) // 2, stems[x].fit(True)[0], stems[int(y)].fit(False)[0]))
    out = []
    for i, s in enumerate(stems):
        cuts = set()
        for x, y, t, hx, hy in pairs:
            if i in (x, y) or not (s.a + margin <= B[x] <= s.b - margin and s.a + margin <= A[y] <= s.b - margin):
                continue
            at = float(np.interp(t, s.frames, s.cents))
            if (hx - at) * (hy - at) < 0:
                cuts.add(t)
        edges, prev = [], None
        for t in sorted(cuts):
            if prev is None or t - prev >= margin:
                edges.append(t)
                prev = t
        idx = [0, *(int(np.searchsorted(s.frames, t)) for t in edges), len(s)]
        for n, (u, v) in enumerate(zip(idx, idx[1:])):
            if v > u:
                out.append(Stem(s.frames[u:v], s.cents[u:v], s.conf[u:v], s.shared[u:v], (i, n)))
    return sorted(out, key=lambda s: (s.a, -s.cents[0]))


def harmonic_excess(mag: np.ndarray, frames: np.ndarray, f0: np.ndarray, m: int = 2, sr: int = PITCH_SR,
                    others: list[np.ndarray] | None = None) -> np.ndarray:
    """m의 배수 배음이 이웃 배음 평균보다 얼마나 큰지 (dB, 프레임마다). 한 목소리만 있으면 0 근처에서 모음에 따라 오르내리고,
    m배 높이에 다른 목소리가 있으면 커진다. others: 함께 울리는 다른 성부의 f0 — 그 배음과 겹치는 배음은 빼고 잰다."""
    F = mag.shape[0]
    df = sr / (2 * (F - 1))

    def level(h):
        i = np.round(f0 * h / df).astype(int)
        ok = i < F - 1
        i = np.clip(i, 1, F - 2)
        v = np.maximum(np.maximum(mag[i - 1, frames], mag[i, frames]), mag[i + 1, frames]).astype(float)
        L = np.where(ok, 20 * np.log10(v + 1e-9), np.nan)
        for o in others or ():
            k = np.round(f0 * h / o)
            with np.errstate(invalid="ignore"):
                L = np.where((k >= 1) & (k <= 10) & (np.abs(k * o - f0 * h) < 30.0), np.nan, L)
        return L

    parts = [level(h) - 0.5 * (level(h - 1) + level(h + 1)) for h in range(m, 4 * m, m) if h <= 8]
    a = np.array(parts)
    n = np.isfinite(a).sum(axis=0)
    return np.where(n > 0, np.nansum(a, axis=0) / np.maximum(n, 1), np.nan)


def drop_ghosts(stems: list[Stem], T: int, min_score: float) -> tuple[list[Stem], list[Stem]]:
    """가짜 줄기를 뺀다: 점수가 낮은 줄기, 더 센 줄기의 옥타브(옥타브+5도) 아래에 붙어 다니는 약한 줄기."""
    keep, ghosts = [], []
    grid = np.full((len(stems), T), np.nan)
    for i, s in enumerate(stems):
        grid[i, s.frames] = s.cents
    score = np.array([s.score for s in stems])
    for i, s in enumerate(stems):
        bad = s.score < min_score
        if not bad and s.score < 0.55:
            strong = grid[score > 1.4 * s.score][:, s.frames]
            if strong.size:
                d = strong - s.cents
                near = (np.abs(d - 1200) < 60) | (np.abs(d - 1902) < 60) | (np.abs(d - 2400) < 60)
                bad = near.any(axis=0).mean() >= 0.6
        (ghosts if bad else keep).append(s)
    return keep, ghosts


def _depth_drop(stems: list[Stem], V: int, slack: int) -> tuple[list[int], list[int]]:
    """겹침이 V를 넘지 않게 약한 줄기부터 뺀다. (남긴 번호, 뺀 번호). stems는 시작 순서."""
    h = np.array([min(slack // 2, max(0, (len(s) - 1) // 2)) for s in stems])
    A, B = np.array([s.a for s in stems]) + h, np.array([s.b for s in stems]) - h
    weight = np.array([len(s) * s.score for s in stems])
    alive = np.ones(len(stems), bool)
    for t in np.unique(A):
        here = np.flatnonzero(alive & (A <= t) & (t <= B))
        if len(here) > V:
            alive[here[np.argsort(weight[here])[:len(here) - V]]] = False
    return np.flatnonzero(alive).tolist(), np.flatnonzero(~alive).tolist()


def estimate_count(stems: list[Stem], max_voices: int, slack: int = TRANSITION_FRAMES) -> int:
    """V를 하나 늘려 더 담을 수 있는 소리(프레임 × 점수)가 전체의 5% (0.2~0.6초)보다 적으면 늘리지 않는다."""
    if not stems:
        return 0
    weight = [len(s) * s.score for s in stems]
    total = sum(weight)
    kept = [0.0]
    for v in range(1, max_voices + 1):
        alive, _d = _depth_drop(stems, v, slack)
        kept.append(sum(weight[i] for i in alive))
    v = 1
    for n in range(2, max_voices + 1):
        if kept[n] - kept[n - 1] >= max(20.0, min(60.0, 0.05 * total)):
            v = n
    return v


def _cost_matrix(stems: list[Stem]) -> np.ndarray:
    """(앞 줄기, 뒤 줄기) 연결 비용 (반음 단위). 이을 수 없으면 BIG."""
    A, B = np.array([s.a for s in stems], float), np.array([s.b for s in stems], float)
    N = np.array([len(s) for s in stems], float)
    tail, head = np.array([s.fit(True) for s in stems]), np.array([s.fit(False) for s in stems])
    g = A[None, :] - B[:, None] - 1
    y0, k0, y1, k1 = tail[:, 0][:, None], tail[:, 1][:, None], head[:, 0][None, :], head[:, 1][None, :]
    d = np.abs(y0 - y1)
    half = (g + 1) / 2.0
    pred = np.minimum(np.abs((y0 + k0 * half) - (y1 - k1 * half)), d + 30.0)  # 짧게 끊긴 곳은 가던 방향으로 이어 본다 (교차)
    d = np.where((g >= 0) & (g <= 20), pred, d) / 100.0
    C = d + CONVEX * d * d + GAP_COST_PER_S * np.minimum(np.maximum(0.0, g) / 100.0, 4.0)
    bad = (g < -TRANSITION_FRAMES) | (A[None, :] <= A[:, None]) | (B[None, :] <= B[:, None])
    bad |= (g < 0) & (-g > 0.7 * np.minimum(N[:, None], N[None, :]))
    for i, j in np.argwhere(~bad & (g <= 100)):  # 가만히 있는 다른 성부를 뛰어넘는 도약은 드물다
        lo, hi = sorted((tail[i, 0], head[j, 0]))
        if hi - lo <= 100:
            continue
        t = int(B[i] + A[j]) // 2
        C[i, j] += CROSS_COST * sum(1 for k in _holding(stems, t, A, B) if k not in (i, j)
                                    and lo + 50 < float(np.interp(t, stems[k].frames, stems[k].cents)) < hi - 50)
    return np.where(bad, BIG, C)


def _holding(stems: list[Stem], t: int, A: np.ndarray, B: np.ndarray, margin: int = 8) -> list[int]:
    """t 앞뒤로 소리가 이어지는 줄기 (split_at_exchanges가 나눈 두 조각의 이음매도 포함)."""
    out = set(np.flatnonzero((A + margin <= t) & (t <= B - margin)).tolist())
    out |= {k for k in np.flatnonzero(np.abs(A - t) <= 12).tolist() if stems[k].piece[1] > 0}
    return sorted(out)


def link(stems: list[Stem], V: int) -> tuple[list[list[int]], list[int], np.ndarray]:
    """V개 이하의 길로 잇는다. (길마다 줄기 번호, 넣지 못한 번호, 비용 행렬)."""
    from scipy.optimize import linear_sum_assignment

    alive, dropped = _depth_drop(stems, V, TRANSITION_FRAMES)
    C = _cost_matrix(stems)
    while alive:
        n = len(alive)
        M = np.zeros((n + V, n + V))
        M[:n, :n] = C[np.ix_(alive, alive)]
        M[n:, :n] = START_COST
        r, q = linear_sum_assignment(M)
        bad = [i for i, j in zip(r, q) if i < n and j < n and M[i, j] >= BIG]
        if not bad:
            nxt = {alive[i]: alive[j] for i, j in zip(r, q) if i < n and j < n}
            heads = [alive[j] for i, j in zip(r, q) if i >= n and j < n]
            chains = []
            for h in sorted(heads):
                ch = [h]
                while ch[-1] in nxt:
                    ch.append(nxt[ch[-1]])
                chains.append(ch)
            return chains, sorted(dropped), C
        # 이을 수 없는 줄기가 남았다: 겹치는 무리에서 가장 약한 것을 뺀다
        cand = {alive[i] for i in bad} | {alive[q[list(r).index(i)]] for i in bad}
        worst = min(cand, key=lambda i: len(stems[i]) * stems[i].score)
        alive.remove(worst)
        dropped.append(worst)
    return [], sorted(dropped), C


def _render(stems: list[Stem], chain: list[int], T: int):
    f = np.full(T, np.nan)
    p = np.zeros(T)
    h = np.zeros(T, bool)
    prev = None
    for i in chain:
        s = stems[i]
        a = s.a
        if prev is not None and s.a <= prev.b:  # 겹친 곳: 점수가 뒤집히는 프레임에서 바꾼다
            x = np.full(T, 0.0)
            y = np.full(T, 0.0)
            x[prev.frames] = prev.conf
            y[s.frames] = s.conf
            lo, hi = s.a, prev.b + 1
            gain = [x[lo:k].sum() + y[k:hi].sum() for k in range(lo, hi + 1)]
            a = lo + int(np.argmax(gain))
            f[a:hi] = np.nan
            p[a:hi] = 0.0
            h[a:hi] = False
        m = s.frames >= a
        fr = s.frames[m]
        f[fr], p[fr], h[fr] = s.cents[m], s.conf[m], s.shared[m]
        prev = s
    return f, p, h


def track(c: Candidates, params: TrackParams = TrackParams(), mag: np.ndarray | None = None) -> Tracked:
    """mag: 같은 격자의 크기 스펙트럼(stft_mag). 주면 줄기 끝의 번짐·잔향을 자른다."""
    T = c.n
    min_len, min_score = MIN_STEM[params.sensitivity], MIN_SCORE[params.sensitivity]
    gap, sus = GAP_FRAMES[params.strength], harmonic_suspects(c)
    raw = build_stems(c, gap, skip=sus)
    if mag is not None:
        raw = trim_edges(raw, mag)
    stems, ghosts = drop_ghosts(raw, T, min_score)
    if mag is not None and sus.any():
        stems = add_octave_stems(stems, c, sus, mag, gap, 5)
    stems = [s for s in stems if len(s) >= min_len]
    limit = max(1, min(params.max_voices, params.expected or params.max_voices))
    V = estimate_count(stems, limit)
    if V > 1:
        stems = split_at_exchanges(stems)
    info = {"stems": len(raw), "ghosts": len(ghosts), "estimated_voices": V}
    if V == 0:
        return Tracked(np.full((0, T), np.nan), np.zeros((0, T)), np.zeros((0, T), np.uint8), [], [], info)
    chains, dropped, C = link(stems, V)
    voices = [_render(stems, ch, T) for ch in chains]
    order = sorted(range(len(voices)), key=lambda i: -np.nanmedian(voices[i][0]))
    chains = [chains[i] for i in order]
    voices = [voices[i] for i in order]
    F = np.array([v[0] for v in voices])
    P = np.array([v[1] for v in voices])
    flags = np.zeros(F.shape, np.uint8)
    for k, v in enumerate(voices):
        flags[k][v[2]] |= UNISON
        flags[k][np.isfinite(F[k]) & (P[k] < min_score)] |= LOW_SCORE
    links = _ambiguous(stems, chains, C, flags, F)
    if mag is not None:
        _mark_octaves(F, flags, mag)
    _mark_pairs(F, flags)
    un = [(stems[i].a, stems[i].b, float(np.median(stems[i].cents)), stems[i].score) for i in dropped]
    return Tracked(np.where(np.isfinite(F), _hz(F), np.nan), P, flags, un, links, info)


def _ambiguous(stems, chains, C, flags, F) -> list:
    """두 성부의 연결을 서로 바꿔도 비용이 비슷한 곳 (같은 때 두 성부가 함께 움직인 자리)."""
    out = []
    seg = []  # (성부, 앞 줄기, 뒤 줄기, 시각)
    for v, ch in enumerate(chains):
        seg += [(v, i, j, stems[j].a) for i, j in zip(ch, ch[1:])]
    for x in range(len(seg)):
        for y in range(x + 1, len(seg)):
            va, i, j, ta = seg[x]
            vb, k, m, tb = seg[y]
            if va == vb or abs(ta - tb) > 100 or C[i, m] >= BIG or C[k, j] >= BIG:
                continue
            if C[i, m] + C[k, j] - C[i, j] - C[k, m] < AMBIGUOUS_COST:
                t = max(0, min(ta, tb) - 5)
                for v, s in ((va, j), (vb, m)):
                    e = min(F.shape[1], stems[s].a + 30)
                    flags[v][t:e] |= AMBIGUOUS
                out.append((min(ta, tb), va, vb))
    return out


def _mark_octaves(F: np.ndarray, flags: np.ndarray, mag: np.ndarray, min_frames: int = 20) -> None:
    """옥타브 위 성부가 가려졌을 수 있는 곳: 짝수 배음이 뚜렷이 큰데 옥타브 위 성부는 찾지 못한 구간."""
    V, T = F.shape
    for v in range(V):
        fr = np.flatnonzero(np.isfinite(F[v]))
        if len(fr) < min_frames:
            continue
        others = [_hz(np.where(np.isfinite(F[o][fr]), F[o][fr], 40000.0)) for o in range(V) if o != v]
        ex = np.full(T, np.nan)
        ex[fr] = harmonic_excess(mag, fr, _hz(F[v][fr]), 2, others=others)
        have = np.zeros(T, bool)
        for o in range(V):
            have |= np.abs(F[o] - F[v] - 1200) < 60
        x = np.where(np.isfinite(ex) & ~have, ex, -99.0)
        k = 15
        pad = np.pad(x, k // 2, mode="edge")
        med = np.median(np.lib.stride_tricks.sliding_window_view(pad, k), axis=1)
        for a, b in _runs(med >= OCTAVE_DB):
            if b - a >= min_frames:
                flags[v][a:b] |= OCTAVE


def _mark_pairs(F: np.ndarray, flags: np.ndarray) -> None:
    """유니즌·교차·유니즌으로 비었을 수 있는 곳."""
    V, T = F.shape
    for a in range(V):
        for b in range(a + 1, V):
            d = F[a] - F[b]
            close = np.abs(d) < UNISON_CENTS
            flags[a][close] |= UNISON
            flags[b][close] |= UNISON
            both = np.flatnonzero(np.isfinite(d))
            if len(both) > 1:
                sg = np.sign(d[both])
                for i in np.flatnonzero(sg[1:] * sg[:-1] < 0):
                    if both[i + 1] - both[i] > 50:
                        continue
                    lo, hi = max(0, both[i] - 10), min(T, both[i + 1] + 11)
                    flags[a][lo:hi] |= CROSSING
                    flags[b][lo:hi] |= CROSSING
    for b in range(V):
        on = np.isfinite(F[b])
        gap = np.diff(np.r_[1, on.astype(np.int8), 1])
        for s, e in zip(np.flatnonzero(gap == -1), np.flatnonzero(gap == 1)):
            if e - s < 8 or s == 0 or e >= T:
                continue
            ends = (F[b][s - 1], F[b][e])
            for a in range(V):
                if a == b:
                    continue
                seg = F[a][s:e]
                if np.isfinite(seg).mean() < 0.7:
                    continue
                if min(np.nanmin(np.abs(seg - x)) for x in ends) <= 450:
                    flags[b][s:e] |= UNISON_GAP
                    break
