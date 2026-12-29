"""CTC 강제 정렬 (numpy). 가사 글자열을 프레임별 로그 확률 위에 가장 그럴듯한 경로로 놓는다.

- 모델 출력이 있는 글자(로마자)는 직접 검출한 위치다(``start_source='model'``).
- 읽기를 모르는 단위(한자·숫자)는 와일드카드 '*'로 두며, 그 위치는 앞뒤 글자 사이에서 정해진 추정값이다.
- CTC는 글자가 '튀는' 짧은 프레임만 주므로 음절 끝은 직접 검출되지 않는다. 다음 음절 시작과
  보컬이 끊기는 지점으로 정하고 ``end_source='inferred'`` 로 표시한다.
- 사용자가 정한 음절(고정점)은 움직이지 않는다. 고정점 사이 구간만 따로 정렬한다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

NEG = -1e30
INACTIVE_PENALTY = 6.0  # 보컬이 없는 프레임에 글자를 놓을 때 깎는 로그 확률
MAX_CELLS = 120_000_000  # 역추적 표 크기 상한 (프레임 × 상태). 넘으면 거칠게 먼저 맞춘 뒤 줄 단위로 나눈다
MAX_TAIL_S = 3.0  # 음절 끝을 보컬 끊김까지 늘일 때의 상한


@dataclass(frozen=True)
class Unit:
    """정렬할 음절 하나."""

    syllable_id: str
    tokens: tuple[int, ...]  # 레이블 번호. 비어 있으면 와일드카드 하나로 정렬
    line: int = 0


@dataclass(frozen=True)
class UnitResult:
    syllable_id: str
    start: float
    end: float
    confidence: float
    start_source: str  # model / estimated
    end_source: str  # inferred
    detected_end: float  # 마지막 글자가 검출된 프레임 끝 (참고값)


class AlignmentFailed(Exception):
    pass


def viterbi(logp: np.ndarray, tokens: np.ndarray, blank: int = 0) -> np.ndarray:
    """프레임별 상태 경로. 상태 2k+1 = k번째 토큰, 짝수 = blank."""
    T = logp.shape[0]
    L = len(tokens)
    if L == 0:
        raise AlignmentFailed("정렬할 글자가 없습니다.")
    S = 2 * L + 1
    ext = np.full(S, blank, dtype=np.int64)
    ext[1::2] = tokens
    need = L + int(np.sum(tokens[1:] == tokens[:-1]))
    if T < need:
        raise AlignmentFailed(f"구간이 너무 짧습니다 (프레임 {T}개 < 필요 {need}개).")
    skip = np.zeros(S, dtype=bool)
    skip[2:] = (ext[2:] != blank) & (ext[2:] != ext[:-2])
    alpha = np.full(S, NEG)
    alpha[0] = logp[0, ext[0]]
    alpha[1] = logp[0, ext[1]]
    bp = np.zeros((T, S), dtype=np.int8)
    idx = np.arange(S)
    emit = logp[:, ext]  # (T, S)
    for t in range(1, T):
        a1 = np.empty(S)
        a1[0] = NEG
        a1[1:] = alpha[:-1]
        a2 = np.full(S, NEG)
        a2[2:] = alpha[:-2]
        a2[~skip] = NEG
        stack = np.stack((alpha, a1, a2))
        choice = stack.argmax(axis=0)
        alpha = stack[choice, idx] + emit[t]
        bp[t] = choice
    s = S - 1 if alpha[S - 1] >= alpha[S - 2] else S - 2
    if alpha[s] <= NEG / 2:
        raise AlignmentFailed("가능한 정렬 경로가 없습니다.")
    path = np.empty(T, dtype=np.int64)
    for t in range(T - 1, -1, -1):
        path[t] = s
        s -= int(bp[t, s])
    return path


def token_spans(path: np.ndarray, n_tokens: int) -> list[tuple[int, int]]:
    """토큰 k가 차지한 프레임 [시작, 끝) 목록."""
    spans = [(-1, -1)] * n_tokens
    T = len(path)
    t = 0
    while t < T:
        s = int(path[t])
        u = t
        while u < T and path[u] == s:
            u += 1
        if s % 2 == 1:
            k = s // 2
            a, b = spans[k]
            spans[k] = (t, u) if a < 0 else (a, u)
        t = u
    return spans


def apply_activity(logp: np.ndarray, active: np.ndarray | None, blank: int, star: int) -> np.ndarray:
    """보컬이 없는 프레임에서는 글자 확률을 깎는다 (blank와 '*'는 그대로)."""
    if active is None:
        return logp
    out = logp.copy()
    mask = ~np.asarray(active, dtype=bool)[: len(out)]
    cols = [c for c in range(out.shape[1]) if c not in (blank, star)]
    out[np.ix_(np.flatnonzero(mask), cols)] -= INACTIVE_PENALTY
    return out


ALIKE = ("gkc", "dt", "bp", "rl", "shj")  # 노래에서 자주 뭉개지는 자음


def alike(logp: np.ndarray, columns: list[list[int]]) -> np.ndarray:
    """닮은 자음의 확률을 합친 표 (실험, v0.8.8). 한 묶음의 글자는 어느 것이든 같은 값을 받는다. 기본값에서는 쓰지 않는다."""
    out = logp.copy()
    for cols in columns:
        out[:, cols] = np.logaddexp.reduce(logp[:, cols], axis=1)[:, None]
    return out


def _align_window(logp: np.ndarray, units: list[Unit], f0: int, f1: int, star: int, blank: int,
                  dt: float, active: np.ndarray | None, next_start: float | None,
                  allow_coarse: bool = True) -> list[UnitResult]:
    """프레임 [f0, f1) 안에서 units를 정렬한다. 양 끝에 '*'를 둬 구간의 남는 소리를 흡수한다."""
    seq: list[int] = [star]
    owner: list[int] = [-1]
    for ui, u in enumerate(units):
        toks = u.tokens or (star,)
        for tok in toks:
            seq.append(tok)
            owner.append(ui)
    seq.append(star)
    owner.append(-1)
    window = logp[f0:f1]
    tokens = np.asarray(seq, dtype=np.int64)
    if allow_coarse and window.shape[0] * (2 * len(tokens) + 1) > MAX_CELLS and len({u.line for u in units}) > 1:
        return _align_coarse_then_lines(logp, units, f0, f1, star, blank, dt, active, next_start)
    path = viterbi(window, tokens, blank)
    spans = token_spans(path, len(tokens))
    starts: list[int] = [-1] * len(units)
    ends: list[int] = [-1] * len(units)
    scores: list[list[float]] = [[] for _ in units]
    for k, (a, b) in enumerate(spans):
        ui = owner[k]
        if ui < 0 or a < 0:
            continue
        if starts[ui] < 0:
            starts[ui] = a
        ends[ui] = b
        if seq[k] != star:
            scores[ui].extend(window[a:b, seq[k]].tolist())
    results: list[UnitResult] = []
    for ui, u in enumerate(units):
        a, b = starts[ui], ends[ui]
        if a < 0:
            continue
        conf = float(math.exp(float(np.mean(scores[ui])))) if scores[ui] else 0.0
        results.append(UnitResult(u.syllable_id, (f0 + a) * dt, (f0 + b) * dt, conf,
                                  "model" if u.tokens else "estimated", "inferred", (f0 + b) * dt))
    return _infer_ends(results, active, dt, next_start, f1 * dt)


def _align_coarse_then_lines(logp, units, f0, f1, star, blank, dt, active, next_start) -> list[UnitResult]:
    """긴 구간: 프레임을 4배 줄여 줄 위치를 먼저 잡고, 줄마다 원래 해상도로 다시 정렬한다."""
    k = 4
    n = (f1 - f0) // k
    coarse = logp[f0:f0 + n * k].reshape(n, k, -1).max(axis=1)
    coarse = coarse - np.logaddexp.reduce(coarse, axis=1, keepdims=True)
    rough = _align_window(coarse, units, 0, n, star, blank, dt * k, None, None, allow_coarse=False)
    by_id = {r.syllable_id: r for r in rough}
    lines: dict[int, list[Unit]] = {}
    for u in units:
        lines.setdefault(u.line, []).append(u)
    out: list[UnitResult] = []
    keys = sorted(lines)
    for i, ln in enumerate(keys):
        us = lines[ln]
        rs = [by_id[u.syllable_id] for u in us if u.syllable_id in by_id]
        if not rs:
            continue
        a = max(f0, f0 + int(min(r.start for r in rs) / dt) - int(1.0 / dt))
        b = min(f1, f0 + int(max(r.detected_end for r in rs) / dt) + int(1.0 / dt))
        if out:
            a = max(a, int(out[-1].detected_end / dt))
        nxt = None
        if i + 1 < len(keys):
            nr = [by_id[u.syllable_id] for u in lines[keys[i + 1]] if u.syllable_id in by_id]
            if nr:
                nxt = f0 * dt + min(r.start for r in nr)
        try:
            out.extend(_align_window(logp, us, a, max(b, a + 1), star, blank, dt, active, nxt or next_start,
                                     allow_coarse=False))
        except AlignmentFailed:
            continue
    return out


def _infer_ends(results: list[UnitResult], active: np.ndarray | None, dt: float, next_start: float | None,
                window_end: float) -> list[UnitResult]:
    """음절 끝 = min(다음 음절 시작, 보컬이 끊기는 곳). 단, 검출된 마지막 글자 끝보다 앞당기지 않는다."""
    out = []
    for i, r in enumerate(results):
        limit = results[i + 1].start if i + 1 < len(results) else (next_start if next_start is not None else window_end)
        end = limit
        if active is not None:
            f = int(r.detected_end / dt)
            g = f
            fmax = min(len(active), int((r.detected_end + MAX_TAIL_S) / dt))
            while g < fmax and active[g]:
                g += 1
            end = min(limit, max(r.detected_end, g * dt))
        else:
            end = min(limit, r.detected_end + MAX_TAIL_S)
        end = max(end, r.start + 0.02)
        out.append(UnitResult(r.syllable_id, r.start, end, r.confidence, r.start_source, r.end_source, r.detected_end))
    return out


RELEASE_STEP = 8  # 정렬에 실패하면 양옆의 '풀 수 있는' 고정점을 이만큼씩 풀고 다시 시도
MAX_RELEASE_ROUNDS = 4


def align(logp: np.ndarray, units: list[Unit], *, dt: float, star: int, blank: int = 0,
          anchors: dict[int, tuple[float, float]] | None = None, active: np.ndarray | None = None,
          soft: set[int] | None = None) -> tuple[list[UnitResult], list[str], list[int]]:
    """units 전체를 정렬한다. anchors: units 순번 → 고정할 (시작, 끝) — 이 음절은 정렬하지 않고 경계로만 쓴다.

    soft: 풀어도 되는 고정점(모델이 정한 시간). 그 사이에 새 음절이 들어갈 자리가 없어 실패하면
    양옆의 soft 고정점을 풀어 함께 다시 정렬한다(가사를 고친 뒤 '바뀐 부분만' 정렬할 때).
    사용자가 고친 음절은 soft에 넣지 않으므로 풀리지 않는다.

    (결과, 경고, 풀어서 함께 정렬한 순번). 결과에 없는 음절은 정렬하지 못한 것이다.
    """
    anchors = dict(anchors or {})
    soft = set(soft or ()) & set(anchors)
    T = logp.shape[0]
    lp = apply_activity(logp, active, blank, star)
    results: list[UnitResult] = []
    done: dict[int, UnitResult] = {}
    released: list[int] = []
    warnings: list[str] = []
    n = len(units)
    i = 0
    while i < n:
        if i in anchors:
            i += 1
            continue
        j = i
        while j < n and j not in anchors:
            j += 1
        rounds = 0
        while True:
            if i - 1 in anchors:
                prev_end = anchors[i - 1][1]
            elif i - 1 in done:
                prev_end = done[i - 1].detected_end
            else:
                prev_end = 0.0
            next_start = anchors[j][0] if j in anchors else None
            f0 = max(0, int(round(prev_end / dt)))
            f1 = min(T, int(round(next_start / dt)) if next_start is not None else T)
            seg = units[i:j]
            try:
                if f1 - f0 < 2:
                    raise AlignmentFailed("고정한 음절 사이에 공간이 없습니다.")
                out = _align_window(lp, seg, f0, f1, star, blank, dt, active, next_start)
                index = {u.syllable_id: i + k for k, u in enumerate(seg)}
                for r in out:
                    done[index[r.syllable_id]] = r
                results.extend(out)
                break
            except AlignmentFailed as e:
                grown = False
                if rounds < MAX_RELEASE_ROUNDS:
                    for _ in range(RELEASE_STEP):  # 왼쪽
                        k = i - 1
                        if k in anchors and k in soft:
                            del anchors[k]
                            released.append(k)
                            i = k
                            grown = True
                        else:
                            break
                    for _ in range(RELEASE_STEP):  # 오른쪽
                        if j in anchors and j in soft:
                            del anchors[j]
                            released.append(j)
                            j += 1
                            while j < n and j not in anchors:
                                j += 1
                            grown = True
                        else:
                            break
                rounds += 1
                if not grown:
                    warnings.append(f"음절 {len(seg)}개 구간을 정렬하지 못했습니다: {e}")
                    break
        i = j
    return results, warnings, sorted(released)


def align_windows(logp: np.ndarray, units: list[Unit], windows, *, dt: float, star: int, blank: int = 0,
                  active: np.ndarray | None = None) -> tuple[list[UnitResult], list[str]]:
    """묶음마다 정해 준 때 안에서만 정렬한다 (v0.7.6). windows: [(첫 음절, 끝 음절(미포함), 시작 초, 끝 초)].

    되풀이한 가사가 다른 절로 옮겨 가지 않게 한다. 한 묶음이 실패해도 나머지는 정렬한다. 프레임 번호로 자르므로 시각을 다시 바꾸지 않는다."""
    out: list[UnitResult] = []
    warnings: list[str] = []
    for a, b, t0, t1 in windows:
        f0 = max(0, int(np.floor(t0 / dt + 1e-9)))
        f1 = min(len(logp), int(np.ceil(t1 / dt - 1e-9)))
        got, more, _released = align(logp[f0:f1], units[a:b], dt=dt, star=star, blank=blank, active=active[f0:f1] if active is not None else None) if f1 - f0 >= 2 else ([], ["묶음의 때가 너무 짧습니다."], [])
        s = f0 * dt
        out += [UnitResult(r.syllable_id, r.start + s, r.end + s, r.confidence, r.start_source, r.end_source, r.detected_end + s) for r in got]
        warnings += more
    return out, warnings


def activity_mask(rms_db: np.ndarray, floor_db: float = 35.0, dilate_frames: int = 8) -> np.ndarray:
    """보컬 활동 프레임: 상위 5% 크기보다 floor_db 이상 작지 않은 곳 (앞뒤로 dilate_frames 넓힘)."""
    x = np.asarray(rms_db, dtype=np.float64)
    if x.size == 0:
        return np.zeros(0, dtype=bool)
    ref = np.percentile(x, 95)
    act = x > ref - floor_db
    if dilate_frames > 0 and act.any():
        k = np.ones(2 * dilate_frames + 1)
        act = np.convolve(act.astype(float), k, mode="same") > 0
    return act


# --- 정렬이 얼마나 확실한가 (v0.7.6.1) ----------------------------------------------------------

FAR_S = 1.0  # 크게 어긋났다고 보는 거리
NEAR_S = 0.15  # 고른 시작에서 이만큼 안에 있을 확률을 잰다
COOL = 0.5  # 모델의 확신을 누르는 정도. 1이면 모델 값 그대로인데, 그러면 틀린 자리에서도 확률이 1에 붙는다
SHAKE_KNEE = -6.0  # 전체를 다시 놓을 때 누르는 범위
KNEE = -5.0  # 로그 확률이 이보다 낮은 글자는 누르지 않는다. 길고 조용한 곳의 아주 작은 확률이 모여 커지지 않게 한다


def start_posterior(logp: np.ndarray, tokens: np.ndarray, blank: int = 0) -> np.ndarray:
    """(토큰, 프레임) 토큰이 그 프레임에서 시작할 확률. 가능한 모든 놓는 방법을 더한 것이다 (앞뒤 알고리즘)."""
    T, L = logp.shape[0], len(tokens)
    S = 2 * L + 1
    ext = np.full(S, blank, dtype=np.int64)
    ext[1::2] = tokens
    skip = np.zeros(S, dtype=bool)
    skip[2:] = (ext[2:] != blank) & (ext[2:] != ext[:-2])
    emit = logp[:, ext].astype(np.float64)
    enter = np.full((T, S), NEG)  # 바로 앞 프레임에는 다른 상태였다
    a = np.full(S, NEG)
    a[:2] = emit[0, :2]
    enter[0, :2] = emit[0, :2]
    for t in range(1, T):
        e = np.full(S, NEG)
        e[1:] = a[:-1]
        e[2:] = np.where(skip[2:], np.logaddexp(e[2:], a[:-2]), e[2:])
        enter[t] = e + emit[t]
        a = np.logaddexp(a, e) + emit[t]
    total = float(np.logaddexp(a[-1], a[-2]))
    if total <= NEG / 2:
        raise AlignmentFailed("가능한 정렬 경로가 없습니다.")
    out = np.zeros((L, T))
    b = np.full(S, NEG)
    b[-2:] = 0.0
    for t in range(T - 1, -1, -1):
        out[:, t] = np.exp(np.minimum(0.0, enter[t, 1::2] + b[1::2] - total))
        nxt = b + emit[t]
        c = nxt.copy()
        c[:-1] = np.logaddexp(c[:-1], nxt[1:])
        c[:-2] = np.where(skip[2:], np.logaddexp(c[:-2], nxt[2:]), c[:-2])
        b = c
    return out


def _elsewhere(q: np.ndarray, c: int, far: int, w: int) -> float:
    """c에서 far 프레임 넘게 떨어진 한 곳(너비 2w+1)에 든 확률의 최댓값."""
    s = np.concatenate([[0.0], np.cumsum(q)])
    best = lambda a, b: float((s[np.minimum(np.arange(a, b) + 2 * w + 1, b)] - s[a:b]).max()) if b > a else 0.0  # noqa: E731
    return max(best(0, c - far), best(c + far + 1, len(q)))


def cross_check(logp: np.ndarray, units: list[Unit], results: list[UnitResult], *, dt: float, star: int, blank: int = 0, active: np.ndarray | None = None,
                anchors: dict[int, tuple[float, float]] | None = None, spans: list[tuple[int, int, float, float]] | None = None) -> dict[str, dict]:
    """음절마다 그 시작을 얼마나 믿을 수 있는지의 근거. 결과의 시각은 고치지 않는다.

    - ``near``: 고른 시작 ±0.15초 안에서 시작할 확률 (모델의 확신을 눌러 잰 값이라 정답일 확률이 아니다)
    - ``rival``: 1초 넘게 떨어진 다른 한 곳(너비 0.3초)에서 시작할 확률 가운데 가장 큰 것 (v0.8.5). near만 하면 두 자리가 똑같이 그럴듯하다
    - ``line``: 앞뒤 줄을 빼고 그 줄만, 앞줄의 시작부터 뒷줄의 끝까지에서 다시 찾은 시작
    - ``cool``, ``star``: 모델의 확신을 누르거나 가사가 아닌 소리로 넘기는 것을 어렵게 한 뒤 전체를 다시 놓은 시작 (v0.8.1). 조건을 조금 바꿔 크게 옮겨 가면 믿기 어렵다
    - ``gap``: 모델이 글자를 들은 프레임에서 이 가사의 글자가 가장 그럴듯한 글자보다 얼마나 못한가 (로그 확률의 평균 차이. 0이 가장 좋다)
    anchors: 고정한 음절 (순번 → (시작, 끝)). 다시 찾을 때도 넘어가지 않는다. spans: 묶음마다 찾을 범위가 정해져 있으면 [(첫 음절, 끝 음절(미포함), 시작 초, 끝 초)]"""
    anchors = anchors or {}
    got = {r.syllable_id: r for r in results}
    out: dict[str, dict] = {r.syllable_id: {} for r in results}
    rows: list[tuple[int, int]] = []
    for i, u in enumerate(units):
        if i in anchors:
            continue
        if rows and rows[-1][1] == i and units[rows[-1][0]].line == u.line:
            rows[-1] = (rows[-1][0], i + 1)
        else:
            rows.append((i, i + 1))
    span = lambda a, b: [got[u.syllable_id] for u in units[a:b] if u.syllable_id in got]  # noqa: E731
    place = [span(a, b) for a, b in rows]
    T = len(logp)
    fixed = {k: (lo, hi) for a, b, lo, hi in spans or () for k in range(a, b)}
    plain = np.delete(logp, star, axis=1)
    best, heard = plain.max(axis=1), plain.argmax(axis=1) != blank - (star < blank)
    lp = apply_activity(logp, active, blank, star)
    cool = np.where(np.arange(logp.shape[1]) == star, lp, np.where(lp > KNEE, COOL * lp, lp - (1 - COOL) * KNEE))
    names = np.arange(logp.shape[1])
    held = {i: anchors[i] for i in anchors}
    for name, turned in (("cool", np.where(names == star, logp, np.where(logp > SHAKE_KNEE, 0.5 * logp, logp - 0.5 * SHAKE_KNEE))), ("star", np.where(names == star, logp - 1.0, logp))):
        again = align_windows(turned, units, spans, dt=dt, star=star, blank=blank, active=active)[0] if spans else align(turned, units, dt=dt, star=star, blank=blank, anchors=held, active=active)[0]
        for r in again:
            if r.syllable_id in out:
                out[r.syllable_id][name] = round(r.start, 3)
    same = lambda i, j: 0 <= j < len(rows) and [u.tokens for u in units[rows[j][0]:rows[j][1]]] == [u.tokens for u in units[rows[i][0]:rows[i][1]]]  # noqa: E731
    for k, (a, b) in enumerate(rows):
        if not place[k]:
            continue
        lo = min((r.start for r in place[k - 1]), default=0.0) if k else 0.0
        hi = max((r.detected_end for r in place[k + 1]), default=T * dt) if k + 1 < len(rows) else T * dt
        if same(k, k - 1):  # 되풀이한 줄이면 이웃 줄 쪽으로 넘어가지 않는다
            lo = place[k][0].start - 0.1
        if same(k, k + 1):
            hi = place[k][-1].detected_end + 0.1
        lo = max([lo, *(e for i, (_s, e) in anchors.items() if i < a)])
        hi = min([hi, *(b0 for i, (b0, _e) in anchors.items() if i >= b)])
        if a in fixed:
            lo, hi = max(lo, fixed[a][0]), min(hi, fixed[a][1])
        f0, f1 = max(0, int(lo / dt)), min(T, int(math.ceil(hi / dt)))
        try:
            for r in _align_window(lp, units[a:b], f0, f1, star, blank, dt, active, None, allow_coarse=False):
                if r.syllable_id in out:
                    out[r.syllable_id]["line"] = round(r.start, 3)
        except AlignmentFailed:
            pass
        loss = n = 0
        for u in units[a:b]:
            r = got.get(u.syllable_id)
            if r is not None and u.tokens:
                i, j = int(round(r.start / dt)), max(int(round(r.start / dt)) + 1, int(round(r.detected_end / dt)))
                m = np.flatnonzero(heard[i:j]) + i
                loss, n = loss + float((logp[m][:, [*u.tokens, blank]].max(axis=1) - best[m]).sum()), n + len(m)
        for r in place[k]:
            out[r.syllable_id]["gap"] = round(loss / n, 3) if n else None
        # 앞뒤 줄까지 함께 놓고 시작의 확률을 잰다. 이웃 줄과 자리를 바꿔 가질 수 있기 때문이다
        k0, k1 = k if same(k, k - 1) or k == 0 or a in fixed else k - 1, k if same(k, k + 1) or k + 1 == len(rows) or a in fixed else k + 1
        us = [u for q in range(k0, k1 + 1) for u in units[rows[q][0]:rows[q][1]] if u.tokens]
        seq, first = [star], {}
        for u in us:
            first[u.syllable_id] = len(seq)
            seq += u.tokens
        seq.append(star)
        try:
            p = start_posterior(cool[f0:f1], np.asarray(seq, np.int64), blank)
        except AlignmentFailed:
            continue
        for r in place[k]:
            if r.syllable_id in first:
                c, w = int(round(r.start / dt)) - f0, int(round(NEAR_S / dt))
                q = p[first[r.syllable_id]]
                out[r.syllable_id]["near"] = round(float(q[max(0, c - w): c + w + 1].sum()), 3)
                out[r.syllable_id]["rival"] = round(_elsewhere(q, c, int(round(FAR_S / dt)), w), 3)
    return out
