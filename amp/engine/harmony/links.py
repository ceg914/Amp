"""성부 연결 검사 (v0.7.4.5): 두 성부가 뒤바뀌었을 수 있는 자리를 찾는다. numpy만 쓴다. 음표·피치를 바꾸지 않고, 스스로 교환하지도 않는다.
분석과 따로 버전을 매긴다. 결과의 음표·피치·원시 출력은 그대로 두고 경고만 따로 달므로, 예전에 분석해 둔 결과에도 붙일 수 있다.

어느 분석 방식의 결과든 성부별 피치 곡선과 같은 구간의 섞인 소리만 받는다. 만나는 자리마다 '지금 연결'과 '교환'의 비용을 견준다.
차이(margin) = 지금 연결의 비용 − 교환의 비용. 양수면 교환이 낫다. 단위는 근거마다 다른 규칙 값이고 확률이 아니다.

찾는 자리 (cause)
- hold   한 성부가 부르던 음을 다음 프레임부터 다른 성부가 이어 부른다. 지금대로면 두 성부가 한꺼번에 뛴 것이고, 교환하면 한 성부는 제자리다
- glide  미끄러지던 방향이 만난 뒤에 꺾인다 (paths.glide_events)
- snap   한 성부가 상대 쪽으로 끌려갔다가 한순간에 제 높이로 튕겨 돌아온다. 스쳐 지나간 활강의 꼬리가 잘못 붙은 모양이다
- pass   가까운 두 음 사이로 소리가 지나갔다 (paths.flat_events)
- touch  가까이 왔다가 다시 멀어진다. merge는 같은 음으로 합쳤다가 갈라진다. rest는 함께 쉬었다가 다시 들어온다
- seam   모델이 따로 계산한 30초 조각의 이음매. 결과를 만들 때 남긴 항목(m0tet.boundary_items)을 받아 쓴다

만났다는 사실만으로는 어느 쪽인지 알 수 없다. 그래서 hold·glide·snap·pass는 그 자리의 비용으로, touch·merge·rest는 앞뒤에서 부른 버릇(비브라토 폭)의 차이로 정한다.
근거가 교환 쪽으로 뚜렷하면 '뒤바뀜 의심', 어느 쪽도 뚜렷하지 않은 가까운 만남이면 '연결 불확실', 지금 연결 쪽이면 경고하지 않는다.

쓰지 않는 것: 성부 음색. 배음 모양의 차이는 개발 자료에서 만남 앞뒤로 유지된 비율이 0.51이었고, M0TET 안의 시각별 음색 벡터는 사람이 아니라 슬롯을 따라다녔다 (AUC 0.43).
문턱은 개발용 합성 자료(devtools.harmony_link_eval의 dev)로 정했다. 실제 노래에서 확인한 값이 아니다.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace

import numpy as np

from amp.engine.harmony import paths as PA
from amp.engine.harmony import tracking as TR

VERSION = "1"
FR = 100.0
SUSPECT, UNSURE = "suspect", "unsure"
STATE_NAMES = {SUSPECT: "뒤바뀜 의심", UNSURE: "연결 불확실"}
HOLD, GLIDE, SNAP, PASS, TOUCH, MERGE, REST, SEAM = "hold", "glide", "snap", "pass", "touch", "merge", "rest", "seam"
CAUSES = {HOLD: "부르던 음을 다른 성부가 이어받음", GLIDE: "미끄러지던 방향이 꺾임", SNAP: "상대 성부 쪽으로 끌려갔다가 튕겨 돌아옴", PASS: "두 음 사이로 소리가 지나감", TOUCH: "가까이 왔다가 멀어짐",
          MERGE: "같은 음으로 합쳤다가 갈라짐", REST: "함께 쉬었다가 다시 들어옴", SEAM: "30초 조각의 이음매"}

# 이어받기
HOLD_NEAR, HOLD_FAR = 7, 1  # 경계 앞뒤 높이를 재는 프레임
HOLD_CENTS, MOVE_CENTS = 35.0, 80.0  # 이어받은 음의 높이 차 상한, 지금대로일 때 두 성부가 저마다 뛴 폭의 하한
HOLD_GAP = 240.0  # 두 성부의 간격. 이보다 넓으면(3도 이상) 나란히 옮겨 가는 화음과 구별되지 않는다
HOLD_BEFORE = (-16, -4)  # 간격은 바뀌는 순간을 피해 여기서 잰다
HOLD_LEAP = 600.0  # 교환했을 때 다른 성부가 뛰는 폭의 상한. 넓으면 나란히 옮겨 간 화음(3도 위로 3도)이 한 음을 물려받은 것처럼 보인 것이다
HOLD_GAP_ANY, EXACT_CENTS, CLEAN_CENTS = 1000.0, 12.0, 45.0  # 더 넓은 간격은 한 프레임 사이에 정확히 바뀌었고 앞뒤 선이 고를 때만
# 튕김
SNAP_CENTS, SNAP_BREAK, SNAP_BACK = 90.0, 80.0, 14  # 끌려간 폭의 하한, 끊긴 폭의 하한, 제 높이로 돌아오기까지의 프레임
SNAP_REST = 18  # 끊긴 자리의 무성 구간이 이보다 길면 새로 들어온 음으로 본다
# 만남
MEET_GAP = 800.0  # 만나기 전 두 성부의 간격. 이보다 멀리 있던 두 성부가 합쳤다고 보지 않는다
APART, APART_RUN = 250.0, 12  # 떨어져 있다고 보는 간격(센트)과 길이
SAME = 60.0
NEAR_RUN = 12  # 가까이 있던 길이의 하한
GAP_MAX = 300  # 이보다 오래 떨어져 있다 다시 만나면 새로 들어온 것으로 본다
REST_MIN = 25
# 버릇(비브라토 폭)
REACH = 250  # 만남 앞뒤로 보는 프레임
VIB_SD, VIB_FLOOR = 0.5, 6.0  # 같은 사람이 부른 음끼리 폭(로그)이 흩어지는 정도, 곡선 오차로 생기는 폭
VIB_RUN = 18
HABIT_CAP = 6.0
# 판정
HABIT_SUSPECT, HABIT_CLEAR = 1.5, 0.3  # 이 위면 교환 쪽, 음수로 이 아래면 지금 연결 쪽
HABIT_AGAINST = 0.6  # 그 자리의 모양이 교환 쪽이어도 버릇이 이만큼 반대면 알리지 않는다
PATH_WEIGHT = {GLIDE: 1.0, PASS: 0.5}  # paths가 잰 차이를 버릇과 같은 눈금으로 옮기는 값
CLOSE = 25  # 같은 성부 쌍에서 이보다 가까운 두 자리는 하나로 본다
MAX_LINKS = 200


@dataclass(frozen=True)
class Link:
    """뒤바뀌었을 수 있는 자리 하나. a·b는 성부 번호, 시각은 프레임."""

    a: int
    b: int
    at: int  # 대표 시각: 교환한다면 여기서부터
    start: int
    end: int
    cause: str
    state: str
    margin: float  # 지금 연결의 비용 − 교환의 비용
    evidence: dict = field(default_factory=dict)  # 근거마다의 차이

    @property
    def pair(self) -> frozenset:
        return frozenset((self.a, self.b))


def _level(c: np.ndarray, a: int, b: int) -> float:
    x = c[max(0, a):max(0, b)]
    x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) >= 3 else np.nan


def _side(c: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """프레임 t마다 c[t+lo:t+hi]의 중앙값. 유성 프레임이 셋보다 적으면 NaN."""
    pad = np.r_[np.full(-min(lo, 0), np.nan), c, np.full(max(hi, 0), np.nan)]
    v = np.lib.stride_tricks.sliding_window_view(pad, hi - lo)[max(lo, 0):][: len(c)]
    out = np.full(len(c), np.nan)
    ok = np.isfinite(v).sum(axis=1) >= 3
    if ok.any():
        out[:len(v)][ok] = np.nanmedian(v[ok], axis=1)
    return out


# --- 그 자리의 비용 ---------------------------------------------------------------------------


def hold_events(C: np.ndarray) -> list[tuple[int, int, int, float]]:
    """[(프레임, a, b, 차이)] 한 성부의 음을 다른 성부가 이어받은 자리. 차이는 두 연결에서 성부들이 뛴 폭(반음)의 차."""
    pre = np.array([_side(c, -HOLD_NEAR, -HOLD_FAR) for c in C])
    post = np.array([_side(c, HOLD_FAR, HOLD_NEAR) for c in C])
    wide = np.array([_side(c, *HOLD_BEFORE) for c in C])
    cap = lambda x: np.minimum(np.abs(x), 300.0)
    out = []
    for i in range(len(C)):
        for j in range(i + 1, len(C)):
            score = np.full(C.shape[1], -np.inf)
            with np.errstate(invalid="ignore"):
                gap = np.fmax(np.abs(wide[i] - wide[j]), np.abs(pre[i] - pre[j]))
                stay = cap(pre[i] - post[i]) + cap(pre[j] - post[j])
                swap = cap(pre[i] - post[j]) + cap(pre[j] - post[i])
                kept = np.fmin(np.abs(pre[j] - post[i]), np.abs(pre[i] - post[j])) <= HOLD_CENTS
                moved = (np.abs(pre[i] - post[i]) >= MOVE_CENTS) & (np.abs(pre[j] - post[j]) >= MOVE_CENTS)
                leap = np.fmax(np.abs(pre[i] - post[j]), np.abs(pre[j] - post[i])) <= HOLD_LEAP
                ok = kept & moved & leap & (gap <= HOLD_GAP_ANY) & (stay > swap)
            for t in np.flatnonzero(ok):
                if gap[t] > HOLD_GAP and not (_exact(C[i], C[j], t) or _exact(C[j], C[i], t)):
                    continue
                score[t] = (stay[t] - swap[t]) / 100.0
            while len(score) and np.isfinite(score[t := int(np.argmax(score))]):
                out.append((t, i, j, float(score[t])))
                score[max(0, t - CLOSE):t + CLOSE + 1] = -np.inf
    return out


def _exact(p: np.ndarray, q: np.ndarray, t: int) -> bool:
    """q가 부르던 높이를 바로 다음 프레임에 p가 그대로 잇는가. 음을 옮겨 간 것이면 미끄러진 자국이 남는다."""
    for k in range(max(6, t - 2), min(len(p) - 6, t + 3)):
        a, b = q[k - 6:k], p[k:k + 6]
        if abs(q[k - 1] - p[k]) <= EXACT_CENTS and abs(p[k] - p[k - 1]) >= MOVE_CENTS and abs(np.median(a) - np.median(b)) <= 2 * EXACT_CENTS and max(np.ptp(a), np.ptp(b)) <= CLEAN_CENTS:
            return True
    return False


def _tails(c: np.ndarray) -> list[tuple[int, float, float, float, int]]:
    """[(끊긴 뒤 첫 프레임, 앞 높이, 그때 높이, 자리 잡은 높이, 무성 프레임 수)] 끊긴 뒤 두 높이 바깥에서 들어와 미끄러지며 자리 잡은 곳."""
    out = []
    on = np.isfinite(c)
    prev = -1
    for t in np.flatnonzero(on):
        gap, last, prev = t - prev - 1, prev, t
        if last < 0 or gap > SNAP_REST or (gap == 0 and abs(c[t] - c[last]) < SNAP_BREAK):
            continue
        before, after = _level(c, last - 9, last + 1), _level(c, t + SNAP_BACK, t + SNAP_BACK + 8)
        if not np.isfinite(before + after):
            continue
        side = np.sign(c[t] - after)
        if min(side * (c[t] - after), side * (c[t] - before)) < SNAP_CENTS:
            continue
        x = c[t:t + SNAP_BACK]
        if np.isfinite(x).sum() < SNAP_BACK - 2:
            continue
        d = side * np.diff(x[np.isfinite(x)])
        k = np.flatnonzero(side * (x - after) < 30)
        if len(k) and k[0] >= 2 and d[: k[0]].max() < 20:  # 되돌아가지 않고 곧장
            out.append((int(t), before, float(c[t]), after, int(gap)))
    return out


def snap_events(C: np.ndarray) -> list[tuple[int, int, int, float]]:
    """[(프레임, a, b, 차이)] 상대 성부가 있던 쪽에서 들어온 꼬리와, 상대 쪽으로 나간 꼬리(시간을 뒤집어 찾는다). 차이는 끌려간 폭(반음)."""
    n = C.shape[1]
    best: dict[tuple[int, int, int], float] = {}
    for flip in (False, True):
        D = C[:, ::-1] if flip else C
        for v in range(len(D)):
            for t, before, x, after, gap in _tails(D[v]):
                near = [(abs(_level(D[u], t - gap - 20, t - gap - 3) - x), u) for u in range(len(D)) if u != v]
                near = [(g, u) for g, u in near if np.isfinite(g) and (_level(D[u], t - gap - 20, t - gap - 3) - x) * (x - after) > -50 * abs(x - after)]
                near = [(g, u) for g, u in near if abs(_level(D[u], t - gap - 20, t - gap - 3) - before) <= MEET_GAP + SNAP_CENTS]
                if near:
                    _g, u = min(near)
                    best[(n - t if flip else t, min(u, v), max(u, v))] = round(abs(x - after) / 100.0 - gap / SNAP_REST, 2)
    return [(t, a, b, m) for (t, a, b), m in sorted(best.items())]


def meetings(C: np.ndarray) -> list[tuple[int, int, int, int, str]]:
    """[(앞서 떨어져 있던 마지막 프레임, 다시 떨어진 첫 프레임, a, b, touch·merge·rest)]"""
    out = []
    for i in range(len(C)):
        for j in range(i + 1, len(C)):
            with np.errstate(invalid="ignore"):
                d = np.abs(C[i] - C[j])
                far = d > APART
            runs = [(s, e) for s, e in TR._runs(far) if e - s >= APART_RUN]
            on = np.isfinite(C[i]) & np.isfinite(C[j])
            one = np.isfinite(C[i]) ^ np.isfinite(C[j])
            for (_s0, e0), (s1, _e1) in zip(runs, runs[1:]):
                n = s1 - e0
                if not REST_MIN / 2 <= n <= GAP_MAX:
                    continue
                g = slice(e0, s1)
                same, near = int((on[g] & (d[g] <= SAME)).sum()), int((on[g] & (d[g] <= APART)).sum())
                none = int((~on[g] & ~one[g]).sum())
                left = C[i] if np.isfinite(C[i][g]).sum() >= np.isfinite(C[j][g]).sum() else C[j]
                gone = C[j] if left is C[i] else C[i]
                # 한쪽 선이 사라진 동안 남은 선이 두 성부의 사이로 왔으면 한 음으로 합친 것이다
                lone = int(one[g].sum())
                was, off, now = _level(left, e0 - 12, e0), _level(gone, e0 - 12, e0), _level(left, e0, s1)
                pulled = lone >= NEAR_RUN and np.isfinite(gone[e0 - 1]) and abs(now - was) >= MOVE_CENTS and min(was, off) - SAME <= now <= max(was, off) + SAME
                if not abs(was - off) <= MEET_GAP:
                    continue
                if same >= NEAR_RUN or (pulled and near + lone >= 0.7 * n):
                    out.append((e0, s1, i, j, MERGE))
                elif near >= NEAR_RUN:
                    out.append((e0, s1, i, j, TOUCH))
                elif none >= REST_MIN:
                    out.append((e0, s1, i, j, REST))
    return out


# --- 앞뒤의 버릇 ----------------------------------------------------------------------------


def _vibrato(c: np.ndarray, a: int, b: int) -> list[float]:
    """[a, b)에서 길게 머문 음마다의 흔들림 폭 (센트)의 로그."""
    x = c[max(0, a):max(0, b)]
    out = []
    for s, e in TR._runs(np.isfinite(x)):
        y = x[s:e]
        if len(y) < VIB_RUN + 6:
            continue
        slow = np.convolve(np.pad(y, 9, mode="edge"), np.ones(19) / 19, "valid")
        for p, q in TR._runs(np.abs(np.gradient(slow)) < 2.5):  # 음을 옮기는 동안은 뺀다
            if q - p >= VIB_RUN:
                k = np.arange(q - p)
                z = y[p:q] - np.polyval(np.polyfit(k, y[p:q], 2), k)
                out.append(float(np.log(min(80.0, np.sqrt(2) * z.std()) + VIB_FLOOR)))
    return out


def habit(C: np.ndarray, a: int, b: int, before: tuple[int, int], after: tuple[int, int]) -> float | None:
    """만남 앞뒤에서 두 성부의 비브라토 폭이 어느 쪽으로 이어지는가 (지금 연결 − 교환). 잴 음이 모자라면 None."""
    pa, pb, qa, qb = _vibrato(C[a], *before), _vibrato(C[b], *before), _vibrato(C[a], *after), _vibrato(C[b], *after)
    if not (pa and pb and qa and qb):
        return None
    far = lambda x, y: (np.mean(x) - np.mean(y)) ** 2 / (2 * VIB_SD**2 * (1 / len(x) + 1 / len(y)))
    return float(np.clip(far(pa, qa) + far(pb, qb) - far(pa, qb) - far(pb, qa), -HABIT_CAP, HABIT_CAP))


# --- 모으기 -------------------------------------------------------------------------------


def candidates(C: np.ndarray, y16: np.ndarray | None = None, is_cancelled=None) -> list[tuple[int, int, int, int, int, str, float]]:
    """살펴볼 자리: [(at, 시작, 끝, a, b, 원인, 그 자리의 차이)]. 아직 어느 쪽인지 정하지 않았다."""
    found = [(t, t - 5, t + 5, i, j, HOLD, m) for t, i, j, m in hold_events(C)]
    found += [(e.frame, e.frame - 5, e.frame + 5, e.a, e.b, GLIDE, e.margin) for e in PA.glide_events(C)]
    found += [(t, t - 5, t + 5, i, j, SNAP, m) for t, i, j, m in snap_events(C)]
    if y16 is not None and not (is_cancelled and is_cancelled()):
        found += [(e.frame, e.frame - 5, e.frame + 5, e.a, e.b, PASS, e.margin) for e in PA.flat_events(C, PA._Spectra(y16, C.shape[1])) if e.margin >= PA.REVIEW]
    if is_cancelled and is_cancelled():
        return []
    for e0, s1, i, j, kind in meetings(C):
        inside = [x for x in found if {x[3], x[4]} == {i, j} and e0 - 5 <= x[0] <= s1 + 5]
        if not inside:
            found.append((s1 if kind != TOUCH else _turn(C, i, j, e0, s1), e0, s1, i, j, kind, 0.0))
    return found


def usable(f0_hz: np.ndarray) -> bool:
    return len(f0_hz) >= 2 and f0_hz.shape[1] >= 2 * APART_RUN


def check(f0_hz: np.ndarray, y16: np.ndarray | None = None, is_cancelled=None) -> list[Link]:
    """성부별 피치 (V, T) Hz(무성 NaN)와 같은 프레임에서 시작하는 16kHz 소리 → 확인할 자리. 소리가 없으면 피치만으로 본다."""
    f0_hz = np.asarray(f0_hz, dtype=np.float64)
    if not usable(f0_hz):
        return []
    C = TR._cents(f0_hz)
    return merge(decide(C, candidates(C, y16, is_cancelled)))


def _turn(C: np.ndarray, i: int, j: int, e0: int, s1: int) -> int:
    """가까이 있는 동안 두 성부가 함께 음을 바꾼 때. 없으면 가운데."""
    step = np.zeros(s1 - e0)
    for c in (C[i], C[j]):
        with np.errstate(invalid="ignore"):
            step += np.nan_to_num(np.abs(_side(c, 1, 6) - _side(c, -5, 0)))[e0:s1]
    inner = slice(8, max(9, len(step) - 8))
    k = int(np.argmax(step[inner])) + 8 if len(step) > 17 else len(step) // 2
    return e0 + (k if step[k] >= MOVE_CENTS else len(step) // 2)


def decide(C: np.ndarray, found: list) -> list[Link]:
    T = C.shape[1]
    out: list[Link] = []
    marks: dict[frozenset, list[int]] = {}
    for x in found:
        marks.setdefault(frozenset((x[3], x[4])), []).append(x[0])
    for at, s, e, i, j, cause, here in found:
        others = marks[frozenset((i, j))]
        lo = max([t for t in others if t < at - CLOSE], default=0)
        hi = min([t for t in others if t > at + CLOSE], default=T)
        h = habit(C, i, j, (max(lo, at - REACH), min(s, at)), (max(e, at), min(hi, at + REACH)))
        state, margin = judge(cause, here, h)
        if state:
            ev = {k: round(float(v), 2) for k, v in ((cause, here if cause in (HOLD, GLIDE, SNAP, PASS) else None), ("habit", h)) if v is not None}
            out.append(Link(i, j, int(at), max(0, int(s)), min(T, int(e)), cause, state, round(float(margin), 2), ev))
    return out


def judge(cause: str, here: float, h: float | None) -> tuple[str, float]:
    """(상태, 차이). 상태가 ''이면 경고하지 않는다."""
    v = h if h is not None else 0.0
    if cause in (HOLD, SNAP):
        m = here + v
        return (SUSPECT, m) if m > 0 and v > -HABIT_AGAINST else ("", m)
    m = PATH_WEIGHT.get(cause, 0.0) * here + v
    if m >= HABIT_SUSPECT:
        return SUSPECT, m
    if cause == REST or v <= -HABIT_CLEAR or (cause == TOUCH and v <= 0):  # 스치기만 한 자리는 버릇이 교환 쪽일 때만 알린다
        return "", m
    return UNSURE, m


def merge(links: list[Link]) -> list[Link]:
    """같은 성부 쌍에서 붙은 자리는 근거가 뚜렷한 것 하나만 남긴다. 다른 쌍의 자리는 합치지 않는다."""
    kept: list[Link] = []
    for x in sorted(links, key=lambda x: (x.state != SUSPECT, -abs(x.margin), x.at, x.a, x.b)):
        if not any(k.pair == x.pair and abs(k.at - x.at) <= CLOSE for k in kept):
            kept.append(x)
    return sorted(kept[:MAX_LINKS], key=lambda x: (x.at, x.a, x.b))


# --- 결과에 붙이기 ----------------------------------------------------------------------------


def _clock(t: float) -> str:
    return f"{int(t // 60):02d}:{t % 60:05.2f}"


def _text(state: str, cause: str, at: float) -> str:
    if state == SUSPECT:
        return f"{_clock(at)}부터 두 성부가 뒤바뀌어 이어졌을 수 있습니다 ({CAUSES[cause]})"
    return f"두 성부가 {_clock(at)}에서 만납니다. 어느 쪽으로 이어지는지 확실하지 않습니다 ({CAUSES[cause]})"


def fingerprint(source: str, state: str, cause: str, levels) -> str:
    """경고의 근거. 이 값이 달라지면 다른 경고로 보고, 예전에 내린 결정을 물려주지 않는다."""
    return hashlib.sha1(repr((source, state, cause, [None if not np.isfinite(x) else int(round(float(x))) for x in levels])).encode()).hexdigest()[:10]


def items(result, links: list[Link]) -> list[dict]:
    """검토 목록에 올릴 항목. kind는 구버전도 아는 두 가지(crossing·ambiguous)만 쓰고, 자세한 내용은 link에 넣는다. 시각은 곡 기준."""
    fr, g0 = result.frame_rate, result.start_frame
    C = TR._cents(np.array([v.f0_hz for v in result.voices], dtype=np.float64)) if result.voices else np.zeros((0, 0))
    ids = [v.voice_id for v in result.voices]
    out = []
    seams = [it for it in result.items if (it.get("path") or {}).get("kind") == "chunk" and len(it["voice_ids"]) == 2 and all(x in ids for x in it["voice_ids"])]
    for it in seams:
        i, j = sorted(ids.index(x) for x in it["voice_ids"])
        at = int(round((it["start"] + it["end"]) / 2 * fr)) - g0
        if not any(x.pair == frozenset((i, j)) and abs(x.at - at) <= CLOSE for x in links):
            links = [*links, Link(i, j, at, max(0, at - 5), at + 5, SEAM, UNSURE, float(it["path"]["margin"]), {SEAM: float(it["path"]["margin"])})]
    for x in sorted(links, key=lambda x: (x.at, x.a, x.b)):
        at = round((g0 + x.at) / fr, 2)
        levels = [_level(C[v], *w) for v in (x.a, x.b) for w in ((x.start - 20, x.start), (x.end, x.end + 20))]
        out.append({"kind": "crossing" if x.state == SUSPECT else "ambiguous", "start": round(max(result.start, (g0 + x.start) / fr), 2),
                    "end": round(min(result.end, (g0 + max(x.end, x.start + 1)) / fr), 2), "voice_ids": [ids[x.a], ids[x.b]], "text": _text(x.state, x.cause, at),
                    "link": {"at": at, "state": x.state, "cause": x.cause, "margin": x.margin, "evidence": x.evidence, "source": result.settings.backend,
                             "version": VERSION, "print": fingerprint(result.settings.backend, x.state, x.cause, levels)}})
    return out


def find_items(result, y: np.ndarray | None, sr: int) -> list[dict]:
    """곡 전체의 모노 소리 y에서 이 결과의 구간을 잘라 검사한다."""
    if len(result.voices) < 2:
        return []
    y16 = None
    if y is not None:
        from amp.engine.dsp.pitch import to_pitch_sr

        a = int(round(result.start_frame * sr / result.frame_rate))
        y16 = to_pitch_sr(np.asarray(y[a: a + int((result.frames + 1) * sr / result.frame_rate)], dtype=np.float32), sr)
    return items(result, check(np.array([v.f0_hz for v in result.voices]), y16))


def attach(result, found: list[dict], failed: str = ""):
    """연결 경고를 붙인 결과. 음표·피치·원시 출력과 원래 검토 항목은 같은 것을 그대로 쓴다."""
    return replace(result, links={"version": VERSION, "items": [dict(x) for x in found], **({"failed": failed} if failed else {})})


def superseded(item: dict, found: list[dict]) -> bool:
    """연결을 검사한 결과에서 이 검사가 대신하는 원래 항목인가: v3가 정하지 못한 만남, 30초 이음매, 같은 자리의 v3 교차."""
    p = item.get("path") or {}
    if p.get("kind") == "chunk" or p.get("chosen") == "stay":
        return True
    return p.get("chosen") == "swap" and any(set(x["voice_ids"]) == set(item["voice_ids"]) and item["start"] - 0.25 <= x["link"]["at"] <= item["end"] + 0.25 for x in found)


def of(result) -> list[dict]:
    return list((result.links or {}).get("items", ())) if result is not None else []


def base_items(result) -> list[dict]:
    """연결 경고가 대신하지 않는 원래 검토 항목."""
    found = of(result)
    return [it for it in result.items if result.links is None or (result.links.get("failed") or not superseded(it, found))]


def checked(result) -> bool:
    """지금 규칙으로 연결을 검사한 결과인가."""
    return result.links is not None and result.links.get("version") == VERSION and not result.links.get("failed")
