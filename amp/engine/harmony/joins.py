"""30초를 넘는 분리에서 조각을 겹쳐 읽고 잇는 계산 (v0.7.5.1, 평가 도구용). numpy·scipy만 쓴다. 모델은 부르지 않는다.

**앱은 쓰지 않는다.** 최종 평가에서 클릭은 없앴지만 새 상쇄 3곳과 뒤바뀜 시간 증가로 채택 기준에 미달했다 (docs/eval_v0751/final.md).

공식 추론은 30초 조각을 겹치지 않고 이어 붙인다. 모델이 내는 파형은 '혼합음의 STFT × 마스크'라서, 조각이 바뀌는 표본에서 마스크가 갑자기 달라지면
파형이 튄다. 같은 곡 시간을 두 번 읽으면 두 조각의 파형은 같은 혼합음에 다른 마스크를 씌운 것이다. 위상이 같으므로 더해서 1이 되는 가중치로 섞는다.

- 이 방식의 출력은 공식 구현의 출력과 다르다. 평가·점검 도구가 견줄 때만 쓴다
- 겹쳐 읽는 길이(문맥)와 섞는 폭은 따로 정한다. 조각의 끝 PAD 표본은 STFT가 바깥의 0을 보는 자리라 섞는 데 쓰지 않는다
- 모든 시각은 정수 표본이고 조각은 홉 격자에서 시작한다. 시간을 밀거나, 위상을 뒤집거나, 경계를 줄이거나, 음량을 맞추지 않는다
- 슬롯 대응은 공식 방식과 같이 조각 전체의 음색으로 정하고, 겹친 구간의 파형·F0·유성·에너지로 확인한다. 음색만으로 가르기 어려운 슬롯만 겹친 구간의 근거로 정한다.
  둘이 엇갈리면 음색 대응을 그대로 두고 검토할 자리로 남긴다. 개발 자료에서 엇갈린 일곱 곳 가운데 겹친 구간 쪽이 더 맞은 곳이 없었다 (모델이 조각 안에서 성부를 바꿔 잡은 자리였다).
  파형이 닮았다는 것만으로 유니즌이나 같은 성부라고 단정하지 않는다
- 섞는 자리는 겹친 구간에서 두 조각의 차이가 가장 작은 곳이다. 두 조각이 한 슬롯에 다른 성부를 넣었으면 섞는 동안 서로 지울 수 있어서, 되도록 쉬거나 같은 소리인 자리를 고른다
- F0와 유성 확률은 한 홉에서 갈아 끼운다. 두 조각의 값을 평균하지 않는다
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from amp.engine.harmony import vespa as V

VERSION = "1"
OFFICIAL, OVERLAP = "official", "overlap"  # 잇는 방식
SPAN = V.SEGMENT_HOPS * V.HOP
PAD = 8192  # 조각 끝에서 섞는 데 쓰지 않는 표본. 채보기의 긴 STFT(16384)의 절반
MIN_LAST = 5 * V.RATE // V.HOP * V.HOP  # 마지막 조각이 이보다 짧지 않게 앞에서부터 읽는다
CLOSE_CENTS = 60.0
ACTIVE_DB = -35.0  # 겹친 구간에서 혼합음보다 이만큼 넘게 작은 슬롯은 근거로 쓰지 않는다
MIN_VOICED_S = 0.05
MIN_SCORE, MIN_MARGIN = 0.5, 0.15  # 겹친 구간의 근거가 이보다 낮으면 약하다고 본다
W_WAVE, W_F0 = 0.6, 0.4
CLEAR = 0.5  # 둘을 맞바꾼 대응보다 음색 유사도의 합이 이만큼 높으면 음색만으로 갈린 것으로 본다


@dataclass(frozen=True)
class Setting:
    overlap: int = 86 * V.HOP  # 겹쳐 읽는 표본 수, 홉의 배수 (0.5초)
    mix: int = 1024  # 섞는 폭, 44.1kHz 표본
    evidence: bool = True  # 겹친 구간으로 슬롯 대응을 확인한다 (S2). 아니면 음색만 (S1)
    seek: bool = True  # 겹친 구간에서 두 조각이 가장 비슷한 자리를 찾아 섞는다 (S3). 아니면 가운데

    def record(self) -> dict:
        return {"id": OVERLAP, "version": VERSION, "overlap": self.overlap, "mix": self.mix, "evidence": self.evidence, "seek": self.seek}


def setting_of(d: dict) -> Setting:
    """기록에서 되살린다. 모르는 방식이나 버전이면 ValueError."""
    s = Setting(int(d["overlap"]), int(d["mix"]), bool(d["evidence"]), bool(d["seek"]))
    if s.record() != d:
        raise ValueError(f"모르는 연결 방식입니다: {d.get('id')} {d.get('version')}")
    return s


def windows(n: int, overlap: int) -> list[tuple[int, int]]:
    """44.1kHz n표본을 읽는 조각 [(시작, 끝)]. 시작은 홉의 배수, 길이는 모두 SPAN 이하라 모델 안에서 다시 나뉘지 않는다."""
    if overlap % V.HOP or not 0 < overlap < SPAN // 2:
        raise ValueError("겹치는 길이는 홉의 배수이고 조각의 절반보다 짧아야 합니다.")
    out, s = [], 0
    while s + SPAN < n:
        out.append((s, s + SPAN))
        s += SPAN - overlap
    if out:  # 꼬리가 짧으면 시작을 당긴다. 겹치는 길이가 늘 뿐 새 경계는 생기지 않는다
        s = min(s, max(0, -(-(n - MIN_LAST) // V.HOP) * V.HOP))
    return out + [(s, n)]


@dataclass(frozen=True, eq=False)
class Piece:
    """조각 하나의 모델 출력. 표본 번호는 곡이 아니라 읽은 소리의 처음을 0으로 한다."""

    start: int
    y: np.ndarray  # (5, L)
    f0: np.ndarray  # (5, T) Hz, 0 = 무성
    voicing: np.ndarray  # (5, T)
    timbre: np.ndarray  # (5, D) 길이 1

    @property
    def end(self) -> int:
        return self.start + self.y.shape[1]

    def permuted(self, p) -> "Piece":
        return Piece(self.start, self.y[p], self.f0[p], self.voicing[p], self.timbre[p])


@dataclass(frozen=True, eq=False)
class Link:
    perm: np.ndarray  # 앞 슬롯 i에 이을 새 조각의 슬롯
    by: tuple[str, ...]  # 슬롯마다 근거: overlap(겹친 구간) / timbre(음색)
    unsure: tuple[int, ...]  # 겹친 구간에서 소리 나는데 근거가 약하거나 음색과 엇갈린 앞 슬롯
    score: np.ndarray  # (5, 5) 겹친 구간의 점수
    wave: np.ndarray  # (5, 5) 파형 상관
    pitch: np.ndarray  # (5, 5) F0가 맞는 비율
    cosine: np.ndarray  # (5, 5) 음색
    margin: tuple[float, ...]  # 슬롯마다 다음으로 좋은 대응과의 차이


def evidence(a: Piece, b: Piece, mix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """겹친 구간에서 (점수, 파형 상관, F0 일치, 앞 슬롯이 소리 나는가, 뒤 슬롯이 소리 나는가). mix: 읽은 소리 전체의 혼합음."""
    lo, hi = b.start + PAD, a.end - PAD
    if hi - lo < V.HOP * 8:  # 겹침이 짧으면 끝까지 쓴다
        lo, hi = b.start, a.end
    A, B = a.y[:, lo - a.start: hi - a.start].astype(np.float64), b.y[:, lo - b.start: hi - b.start].astype(np.float64)
    ea, eb = (A**2).sum(1), (B**2).sum(1)
    wave = np.clip(A @ B.T / np.sqrt(np.outer(ea, eb) + 1e-30), 0, 1)
    h0, h1 = lo // V.HOP, hi // V.HOP
    fa, fb = a.f0[:, h0 - a.start // V.HOP: h1 - a.start // V.HOP], b.f0[:, h0 - b.start // V.HOP: h1 - b.start // V.HOP]
    va, vb = fa > 0, fb > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        near = np.abs(1200 * np.log2(fa[:, None] / fb[None])) <= CLOSE_CENTS
    both, any_ = va[:, None] & vb[None], va[:, None] | vb[None]
    pitch = (near & both).sum(-1) / np.maximum(any_.sum(-1), 1)
    floor = float((mix[lo:hi].astype(np.float64) ** 2).sum()) * 10 ** (ACTIVE_DB / 10) + 1e-12 * (hi - lo)
    need = MIN_VOICED_S * V.RATE / V.HOP
    on_a, on_b = (ea > floor) & (va.sum(1) >= need), (eb > floor) & (vb.sum(1) >= need)
    return W_WAVE * wave + W_F0 * pitch, wave, pitch, on_a, on_b


def _assign(q: np.ndarray, rows: list[int], cols: list[int]) -> dict[int, int]:
    """합이 가장 큰 일대일 대응 {행: 열}."""
    from scipy.optimize import linear_sum_assignment

    i, j = linear_sum_assignment(-q[np.ix_(rows, cols)])
    return {rows[a]: cols[b] for a, b in zip(i, j)}


def _margin(q: np.ndarray, got: dict[int, int], r: int, rows: list[int], cols: list[int]) -> float:
    """행 r의 대응을 다른 것으로 바꿀 때 줄어드는 합의 최솟값."""
    c, used = got[r], set(got.values())
    d = [q[r, c] + q[r2, c2] - q[r, c2] - q[r2, c] for r2, c2 in got.items() if r2 != r]
    d += [q[r, c] - q[r, c2] for c2 in cols if c2 not in used] + [q[r, c] - q[r2, c] for r2 in rows if r2 not in got]
    return float(min(d, default=1.0))


def link(a: Piece, b: Piece, before: np.ndarray, mix: np.ndarray, check: bool = True) -> Link:
    """새 조각 b의 슬롯을 앞 슬롯에 잇는다. before: 지금까지 이은 슬롯의 음색 (5, D). 바탕은 음색 대응이고, 겹친 구간은 그것을 확인하는 데 쓴다."""
    n = len(a.y)
    every = list(range(n))
    cos = before @ b.timbre.T
    S, wave, pitch, on_a, on_b = evidence(a, b, mix)
    timbre = _assign(cos, every, every)
    margin = [float("nan")] * n
    if not check:
        return Link(np.array([timbre[i] for i in every]), ("timbre",) * n, (), S, wave, pitch, cos, tuple(margin))
    rows, cols = [i for i in every if on_a[i]], [j for j in every if on_b[j]]
    seen: dict[int, int] = {}  # 겹친 구간에서 근거가 뚜렷한 대응
    unsure: set[int] = set()
    if rows and cols:
        got = _assign(S, rows, cols)
        for r in got:
            margin[r] = _margin(S, got, r, rows, cols)
            if S[r, got[r]] >= MIN_SCORE and margin[r] >= MIN_MARGIN:
                seen[r] = got[r]
            else:
                unsure.add(r)  # 두 조각에서 모두 소리 나는데 어느 슬롯인지 겹친 구간으로는 가르지 못한다
        unsure |= set(rows) - set(got)
    clear = {r: timbre[r] for r in every if _margin(cos, timbre, r, every, every) >= CLEAR}
    fixed = dict(clear)
    for r, c in seen.items():
        if r in clear or c in clear.values():
            if clear.get(r) != c:
                unsure.add(r)  # 음색과 엇갈린다. 음색 쪽을 그대로 둔다
        else:
            fixed[r] = c
    left_r, left_c = [r for r in every if r not in fixed], [c for c in every if c not in fixed.values()]
    perm = {**fixed, **(_assign(cos, left_r, left_c) if left_r else {})}
    return Link(np.array([perm[r] for r in every]), tuple("overlap" if r in fixed and r not in clear else "timbre" for r in every), tuple(sorted(unsure)), S, wave, pitch, cos, tuple(margin))


def fade(n: int) -> np.ndarray:
    """새 조각의 가중치. 앞 조각의 가중치는 1에서 뺀 값이라 두 값을 더하면 언제나 1이다."""
    return np.sin(np.pi / 2 * (np.arange(n) + 0.5) / n).astype(np.float64) ** 2


def place(a: Piece, b: Piece, width: int, seek: bool = True) -> int:
    """섞기 시작할 표본 (홉 격자). b는 슬롯을 앞 조각에 맞춘 뒤의 것이다.
    seek이면 두 조각의 차이(다섯 슬롯의 제곱합)가 가장 작은 자리, 같으면 가운데에 가까운 자리다. 차이가 작은 자리는 둘이 같은 소리를 냈거나 쉬는 자리라, 섞어도 서로 지우지 않는다.
    조각 끝 PAD는 읽을 앞뒤가 모자라 덜 정확하므로 고르지 않는다. 겹침이 짧아 고를 자리가 없으면 가운데다."""
    mid = (b.start + a.end - width) // 2 // V.HOP * V.HOP
    lo, hi = -(-(b.start + PAD) // V.HOP) * V.HOP, a.end - PAD - width
    if not seek or hi <= lo:
        return mid
    d = a.y[:, lo - a.start: hi + width - a.start].astype(np.float64) - b.y[:, lo - b.start: hi + width - b.start]
    e = np.concatenate([[0.0], np.cumsum((d * d).sum(0))])
    s = np.arange(lo, hi + 1, V.HOP)
    return int(s[np.lexsort((np.abs(s - mid), e[s - lo + width] - e[s - lo]))[0]])


@dataclass
class Stitcher:
    """조각을 차례로 받아 하나로 잇는다. mix: 모델에 넣은 44.1kHz 소리 전체."""

    mix: np.ndarray
    setting: Setting
    joins: list[dict] = field(default_factory=list)
    perms: list[np.ndarray] = field(default_factory=list)
    raw: list[dict] = field(default_factory=list)  # 이음매마다 섞기 전 두 조각의 겹친 구간
    _last: Piece | None = None
    _timbre: np.ndarray | None = None
    _y: list[np.ndarray] = field(default_factory=list)
    _f: list[np.ndarray] = field(default_factory=list)
    _v: list[np.ndarray] = field(default_factory=list)
    _done: int = 0  # 여기까지 확정했다

    def add(self, p: Piece) -> None:
        if self._last is None:
            self.perms.append(np.arange(len(p.y)))
            self._last, self._timbre = p, p.timbre
            return
        a = self._last
        k = link(a, p, self._timbre, self.mix, self.setting.evidence)
        q = p.permuted(k.perm)
        w = min(self.setting.mix, (a.end - q.start) // V.HOP * V.HOP)
        s = max(place(a, q, w, self.setting.seek), self._done)
        g = fade(w)
        A, B = a.y[:, s - a.start: s - a.start + w], q.y[:, s - q.start: s - q.start + w]
        self._y += [a.y[:, self._done - a.start: s - a.start], (A * (1 - g) + B * g).astype(np.float32)]
        h, h0 = (s + w // 2) // V.HOP, sum(x.shape[1] for x in self._f)  # 가운데 홉에서 F0를 갈아 끼운다
        self._f.append(a.f0[:, h0 - a.start // V.HOP: h - a.start // V.HOP])
        self._v.append(a.voicing[:, h0 - a.start // V.HOP: h - a.start // V.HOP])
        self.raw.append({"start": q.start, "end": a.end, "before": a.y[:, q.start - a.start:].copy(), "after": q.y[:, : a.end - q.start].copy()})
        self.joins.append({"sample": h * V.HOP, "from": s, "to": s + w, "overlap": [q.start, a.end], "perm": [int(x) for x in k.perm], "by": list(k.by), "unsure": list(k.unsure),
                           "cosine": np.round(k.cosine, 4).tolist(), "score": np.round(k.score, 4).tolist(), "wave": np.round(k.wave, 4).tolist(), "pitch": np.round(k.pitch, 4).tolist(),
                           "margin": [None if m != m else round(m, 4) for m in k.margin], "short": False})
        self.perms.append(k.perm)
        t = self._timbre + q.timbre
        self._timbre = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
        self._last, self._done = q, s + w

    def finish(self) -> dict:
        a = self._last
        h0 = sum(x.shape[1] for x in self._f)
        self._y.append(a.y[:, self._done - a.start:])
        self._f.append(a.f0[:, h0 - a.start // V.HOP:])
        self._v.append(a.voicing[:, h0 - a.start // V.HOP:])
        return {"y": np.concatenate(self._y, 1), "f0": np.concatenate(self._f, 1), "voicing": np.concatenate(self._v, 1), "timbre": self._timbre, "perms": np.stack(self.perms)}
