"""성부가 만나는 자리에서 '그대로'와 '교환' 두 경로를 비교한다 (v0.7.4.3, 백엔드 harmonic_v3). numpy만 쓴다.

harmonic_v2의 추적(tracking.track)은 그대로 두고 그 결과를 받아, 두 선이 만난 뒤 어느 선이 어느 성부인지만 다시 정한다.
찾은 음높이와 프레임은 하나도 더하거나 빼지 않으므로 프레임 피치 점수는 v2와 같다.

만나는 자리는 셋이다. 두 선의 짝마다 따로 비교하고, 차이 = 그대로의 비용 − 교환의 비용 이다.

1. 평평한 두 선 (간격 80~260센트): 두 성부가 이웃한 음을 맞바꾸면 위아래 선은 끊김 없이 평평하게 남는다. 그대로라면 두 선 사이로
   지나가는 소리가 없어야 한다. 사이를 지나간 에너지가 바깥보다, 그리고 앞뒤 때보다 얼마나 큰지(dB)와, 두 경로를 배음마다 따라가며 잰
   음량의 차이(dB)를 더한다. 자음처럼 넓게 퍼진 소리는 사이와 바깥에 함께 나타나 지워진다
2. 활강: 미끄러지던 성부는 도중에 뛰거나 되꺾지 않는다. 선 끝의 높이와 기울기를 이어 봐서 어긋난 만큼(반음)을 비용으로 한다.
   평범한 도약은 LEAP_CAP 반음까지만 센다 (먼 도약이 가까운 도약보다 이상한 것은 아니다). 만남 앞뒤로 같은 쪽으로 TRAVEL_SUM 센트 넘게
   움직인 성부가 있어야 비교한다. 비브라토는 앞뒤로 오르내리므로 여기서 빠진다
3. 한 음으로 합친 뒤 갈라짐: 높이만으로는 가를 수 없다. 이웃한 쪽에 이은 v2의 연결을 지키고 확인할 곳으로만 남긴다

판정: 차이가 SWAP 이상이면 교환. REVIEW 이상 SWAP 미만이면 바꾸지 않고 확인할 곳으로 남긴다. 그 아래는 그대로 (같은 값이면 언제나 그대로).
자리마다 따로 정해도 전체 비용이 가장 작다: 비용은 자리마다 더해지고, 한 자리의 교환이 다른 자리의 비용을 바꾸지 않는다. 그래서 탐색 상한은 자리 수뿐이다(MAX_EVENTS).

음색과 음량은 쓰지 않는다. 개발용 48개에서 정답 음높이로 재도 만남 앞뒤의 차이가 유지된 비율이 음량 58%, 무게중심 48%, 기울기 56%였다 (우연이 50%).
문턱은 개발용 합성 자료로 정했다. 실제 노래에서 확인한 값이 아니다.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from amp.engine.dsp.multipitch import PITCH_SR, stft_mag
from amp.engine.harmony import tracking as TR

VERSION = "1"
FLAT = "flat"  # 평평한 두 선. 차이의 단위는 dB
GLIDE = "glide"  # 차이의 단위는 반음
MERGE = "merge"
SWAP = {FLAT: 3.5, GLIDE: 2.5, MERGE: float("inf")}
REVIEW = 1.3
MAX_EVENTS = 400  # 구간 하나에서 비교하는 자리. 넘으면 차이가 큰 것부터

NEAR, FAR = 8, 25  # 앞뒤 높이를 재는 프레임: t-25..t-8, t+8..t+25
MIN_VOICED = 8
FLAT_CENTS, GAP_MIN, GAP_MAX = 70.0, 80.0, 260.0
PASS_DB = 2.5  # 사이를 지나간 에너지가 이보다 작으면 비교하지 않는다
APART = 15  # 이보다 가까운 두 자리는 큰 쪽 하나로 본다
WINDOWS = ((1024, 60.0), (512, 90.0))  # (창 길이, 다른 배음과 떨어져야 하는 Hz)
SPANS = (6, 10, 16)  # 옮겨 가는 데 걸린 시간의 후보 (프레임)
HARMONICS, FMAX = 12, 4500.0

FIT = 7  # 기울기를 재는 프레임
REACH_BACK, REACH_FWD = 6, 16  # 선이 끊겼을 때 이어 볼 프레임
TRAVEL, TRAVEL_MIN, TRAVEL_MAX, TRAVEL_SUM = 12, 40.0, 400.0, 230.0  # 활강: 교환했을 때 한 성부가 앞 12프레임과 뒤 12프레임에 같은 쪽으로
# 움직인 센트. 각각 40~400(그보다 크면 활강이 아니라 도약이다), 합 230 이상
SWAY = 14  # 움직이기 전(뒤) 이만큼의 흔들림 폭보다 크게 움직여야 활강이다 (폭이 넓은 비브라토를 뺀다)
LEAP_CAP = 3.0  # 반음
KINK = 6.0  # 기울기가 꺾인 만큼 × 이 프레임 수를 어긋남에 더한다
MERGED = 60.0  # 두 선이 이보다 가까우면 한 음으로 본다


@dataclass(frozen=True)
class Event:
    """두 경로를 비교한 자리. a·b는 선 번호."""

    frame: int
    a: int
    b: int
    kind: str
    margin: float  # 그대로의 비용 − 교환의 비용
    end: int = -1  # 합친 구간의 끝

    @property
    def swap(self) -> bool:
        return self.margin >= SWAP[self.kind]

    @property
    def review(self) -> bool:
        return self.kind == MERGE or REVIEW <= self.margin < SWAP[self.kind]


def _windowed(c: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """(T,) 프레임 t마다 c[t+lo:t+hi]의 중앙값. 유성 프레임이 MIN_VOICED보다 적으면 NaN."""
    n, k = len(c), hi - lo
    pad = np.r_[np.full(FAR + 1, np.nan), c, np.full(FAR + 1, np.nan)]
    v = np.lib.stride_tricks.sliding_window_view(pad, k)[FAR + 1 + lo:FAR + 1 + lo + n]
    ok = np.isfinite(v).sum(axis=1) >= MIN_VOICED
    out = np.full(n, np.nan)
    if ok.any():
        out[ok] = np.nanmedian(v[ok], axis=1)
    return out


def _levels(C: np.ndarray):
    """성부마다 앞 높이와 뒤 높이 (V, T)."""
    return np.array([_windowed(c, -FAR, -NEAR) for c in C]), np.array([_windowed(c, NEAR, FAR) for c in C])


class _Spectra:
    """짧은 창의 크기(dB). 128ms 창으로는 0.1초 남짓한 활강이 보이지 않는다."""

    def __init__(self, y16: np.ndarray, frames: int) -> None:
        self.db = []
        for n, sep in WINDOWS:
            m = stft_mag(y16, n)[:, :frames]
            if m.shape[1] < frames:
                m = np.pad(m, ((0, 0), (0, frames - m.shape[1])))
            self.db.append((20 * np.log10(m + 1e-7), PITCH_SR / n, sep))


def _at(S: np.ndarray, df: float, f: np.ndarray, t: np.ndarray) -> np.ndarray:
    i = np.clip(np.round(np.nan_to_num(f) / df).astype(int), 1, S.shape[0] - 2)
    return np.maximum(np.maximum(S[i - 1, t], S[i, t]), S[i + 1, t])


def _clear(f: np.ndarray, others, sep: float) -> np.ndarray:
    """f가 다른 음들의 배음과 sep Hz 넘게 떨어져 있는가."""
    out = np.ones(len(f), bool)
    f = np.nan_to_num(f)
    for g in others:
        g = np.nan_to_num(g, nan=1e6)
        out &= ~(np.abs(np.maximum(1, np.round(f / g)) * g - f) < sep)
    return out


def _median(rows: list, least: int) -> np.ndarray:
    a = np.array(rows)
    out = np.full(a.shape[1], np.nan)
    ok = np.isfinite(a).sum(axis=0) >= least
    if ok.any():
        out[ok] = np.nanmedian(a[:, ok], axis=0)
    return out


def _passing(sp: _Spectra, lo: np.ndarray, hi: np.ndarray, others: list[np.ndarray], frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """두 선의 가운데를 지나는 에너지: (선의 음량을 뺀 값, 바깥보다 큰 정도). frames에서만 잰다."""
    S, df, _sep = sp.db[0]
    t = frames
    half = (hi - lo) / 2
    mid, out = TR._hz((hi + lo) / 2), (TR._hz(lo - half), TR._hz(hi + half))
    a, b = TR._hz(lo), TR._hz(hi)
    M, O = [], []
    for h in range(1, HARMONICS + 1):
        ok = h * mid < FMAX
        top = np.maximum(_at(S, df, h * a, t), _at(S, df, h * b, t))
        for rows, x in ((M, mid), (O, out[0]), (O, out[1])):
            rows.append(np.where(ok & _clear(h * x, [a, b, *others], 45.0), _at(S, df, h * x, t) - top, np.nan))
    m, o = _median(M, 2), _median(O, 1)
    return m, m - np.fmax(o, -60.0)


def _along(sp: _Spectra, lo: float, hi: float, others: list[np.ndarray], t: int) -> float:
    """교환 경로(서로 가로지름)와 그대로(평평함)를 배음마다 따라가며 잰 음량 차 (dB). 잴 수 없으면 NaN."""
    best = np.nan
    for S, df, sep in sp.db:
        n = S.shape[1]
        for d in SPANS:
            for c in (t - 3, t, t + 3):
                fr = np.arange(max(0, c - d // 2 - 2), min(n, c + d // 2 + 3))
                if len(fr) < 4:
                    continue
                r = np.clip((fr - c) / d + 0.5, 0, 1)
                swap = [TR._hz(lo + (hi - lo) * r), TR._hz(hi + (lo - hi) * r)]
                stay = [np.full(len(fr), TR._hz(lo)), np.full(len(fr), TR._hz(hi))]
                rest = [o[fr] for o in others]
                A, B = [], []
                for h in range(1, HARMONICS + 1):
                    top = max(_at(S, df, h * p[k:k + 1], fr[k:k + 1])[0] for p in stay for k in (0, len(fr) - 1))
                    for rows, paths, against in ((A, swap, stay), (B, stay, swap)):
                        for p in paths:
                            ok = (h * p < FMAX) & _clear(h * p, [*against, *rest], sep)
                            rows.append(np.where(ok, np.clip(_at(S, df, h * p, fr) - top, -30.0, 3.0), np.nan))
                A, B = np.array(A), np.array(B)
                if np.isfinite(A).sum() < 8 or np.isfinite(B).sum() < 8:
                    continue
                best = np.fmax(best, np.nanmedian(A) - np.nanmedian(B))
    return float(best)


def flat_events(C: np.ndarray, sp: _Spectra) -> list[Event]:
    """평평한 두 선의 짝마다, 사이를 지나간 소리가 있는 자리."""
    pre, post = _levels(C)
    out = []
    n = C.shape[1]
    for i in range(len(C)):
        for j in range(i + 1, len(C)):
            with np.errstate(invalid="ignore"):
                flat = (np.abs(pre[i] - post[i]) <= FLAT_CENTS) & (np.abs(pre[j] - post[j]) <= FLAT_CENTS)
                gap = np.abs(pre[i] - pre[j])
                use = np.flatnonzero(flat & (gap >= GAP_MIN) & (gap <= GAP_MAX))
            if len(use) < 3:
                continue
            x, y = (pre[i] + post[i]) / 2, (pre[j] + post[j]) / 2
            lo, hi = np.minimum(x, y), np.maximum(x, y)
            others = [TR._hz(C[o]) for o in range(len(C)) if o not in (i, j)]
            level, over = np.full(n, np.nan), np.full(n, np.nan)
            level[use], over[use] = _passing(sp, lo[use], hi[use], [o[use] for o in others], use)
            score = np.full(n, -np.inf)
            for t in use:
                around = np.r_[level[max(0, t - 30):max(0, t - 12)], level[t + 12:t + 30]]
                around = around[np.isfinite(around)]
                if np.isfinite(over[t]) and len(around) >= 5:
                    score[t] = min(over[t], level[t] - np.median(around))
            while (t := int(np.argmax(score))) is not None and score[t] >= PASS_DB:
                along = _along(sp, float(lo[t]), float(hi[t]), others, t)
                if np.isfinite(along):
                    out.append(Event(t, i, j, FLAT, round(float(score[t] / 4 + along / 2 + (level[t] + 3.0) / 4), 2)))
                score[max(0, t - APART):t + APART + 1] = -np.inf
    return out


def _ends(c: np.ndarray, reach: int):
    """프레임 t마다 t를 포함해 거슬러 본 선의 끝: (높이, 기울기, 그 프레임, 끝까지 TRAVEL프레임 동안 움직인 센트, 그 앞의 흔들림 폭).
    reach보다 멀면 NaN."""
    n = len(c)
    y, k, at, move, sway = np.full(n, np.nan), np.zeros(n), np.full(n, -1), np.zeros(n), np.zeros(n)
    last = -1
    x = np.arange(FIT, dtype=float) - (FIT - 1)
    for t in range(n):
        if np.isfinite(c[t]):
            last = t
            seg = c[max(0, t - FIT + 1):t + 1]
            ok = np.isfinite(seg)
            if ok.sum() >= 4:
                xs, ys = x[-len(seg):][ok], seg[ok]
                xm, ym = xs.mean(), ys.mean()
                k[t] = ((xs - xm) * (ys - ym)).sum() / ((xs - xm) ** 2).sum()
            past = c[max(0, t - TRAVEL):max(0, t - TRAVEL + 4)]
            past = past[np.isfinite(past)]
            y[t], at[t], move[t] = c[t], t, c[t] - past[0] if len(past) else 0.0
            still = c[max(0, t - TRAVEL - SWAY):max(0, t - TRAVEL)]
            still = still[np.isfinite(still)]
            sway[t] = np.ptp(still) if len(still) >= MIN_VOICED else np.inf  # 앞이 없으면 비브라토인지 알 수 없다
        elif last >= 0 and t - last <= reach:
            y[t], k[t], at[t], move[t], sway[t] = y[last], k[last], last, move[last], sway[last]
    return y, k, at, move, sway


def _join(y0, k0, t0, y1, k1, t1):
    """선 끝(y0, k0)을 선 처음(y1, k1)에 이을 때의 어긋남 (반음)."""
    half = (t1 - t0) / 2.0
    d = np.abs((y1 - k1 * half) - (y0 + k0 * half)) / 100.0
    return np.minimum(d, LEAP_CAP) + np.minimum(KINK * np.abs(k1 - k0) / 100.0, LEAP_CAP)


def glide_events(C: np.ndarray) -> list[Event]:
    """미끄러지는 선이 있는 자리에서 높이와 기울기가 어느 쪽으로 이어지는지."""
    n = C.shape[1]
    back = [_ends(c, REACH_BACK) for c in C]
    fwd = [tuple(x[::-1] for x in _ends(c[::-1], REACH_FWD)) for c in C]
    out = []
    for i in range(len(C)):
        for j in range(i + 1, len(C)):
            y0, k0, t0, m0, w0 = (np.array([back[v][x][:-1] for v in (i, j)]) for x in range(5))
            y1, k1, t1, m1, w1 = (np.array([fwd[v][x][1:] for v in (i, j)]) for x in range(5))
            k1, t1, m1 = -k1, n - 1 - t1, -m1
            with np.errstate(invalid="ignore"):
                ok = np.isfinite(y0).all(axis=0) & np.isfinite(y1).all(axis=0)
                far = np.zeros(n - 1, bool)
                for p, q, sway in ((m0[0], m1[1], w0[0] + w1[1]), (m0[1], m1[0], w0[1] + w1[0])):  # 교환했을 때 한 성부가 되는 앞·뒤 토막
                    small, large = np.minimum(np.abs(p), np.abs(q)), np.maximum(np.abs(p), np.abs(q))
                    far |= (np.sign(p) == np.sign(q)) & (small >= TRAVEL_MIN) & (large <= TRAVEL_MAX) & (small + large >= np.maximum(TRAVEL_SUM, sway))
                stay = _join(y0[0], k0[0], t0[0], y1[0], k1[0], t1[0]) + _join(y0[1], k0[1], t0[1], y1[1], k1[1], t1[1])
                swap = _join(y0[0], k0[0], t0[0], y1[1], k1[1], t1[1]) + _join(y0[1], k0[1], t0[1], y1[0], k1[0], t1[0])
            score = np.where(ok & far, np.nan_to_num(stay - swap, nan=-np.inf), -np.inf)
            while (t := int(np.argmax(score))) is not None and score[t] >= REVIEW:
                out.append(Event(t + 1, i, j, GLIDE, round(float(score[t]), 2)))
                score[max(0, t - APART):t + APART + 1] = -np.inf
    return out


def merge_events(C: np.ndarray, min_frames: int = 15) -> list[Event]:
    """두 선이 한 음으로 합쳤다가 갈라진 자리. 한쪽 선만 남은 것도 포함한다."""
    out = []
    n = C.shape[1]
    for i in range(len(C)):
        for j in range(i + 1, len(C)):
            a, b = np.isfinite(C[i]), np.isfinite(C[j])
            with np.errstate(invalid="ignore"):
                near = a & b & (np.abs(C[i] - C[j]) <= MERGED)
            for quiet, line in ((b, i), (a, j)):  # 다른 선이 사라진 동안, 그 끝과 처음이 남은 선에 붙어 있는가
                other = C[j] if line == i else C[i]
                for s, e in TR._runs(~quiet):
                    if s == 0 or e >= n or e - s > 300 or np.isfinite(C[line][s:e]).mean() < 0.8:
                        continue
                    with np.errstate(invalid="ignore"):
                        p = np.abs(np.nanmedian(C[line][s:s + 12]) - other[s - 1])
                        q = np.abs(np.nanmedian(C[line][max(s, e - 12):e]) - other[e])
                    if p <= 250 and q <= 250:
                        near[s:e] = True
            for s, e in TR._runs(np.convolve(near, np.ones(5), mode="same") > 0):
                if e - s < min_frames or s < NEAR or e > n - NEAR:
                    continue
                before, after = C[[i, j], max(0, s - FAR):s], C[[i, j], e:e + FAR]
                if (np.isfinite(before).sum(axis=1) >= MIN_VOICED).all() and (np.isfinite(after).sum(axis=1) >= MIN_VOICED).all():
                    d = np.nanmedian(before, axis=1), np.nanmedian(after, axis=1)
                    if abs(d[0][0] - d[0][1]) > MERGED and abs(d[1][0] - d[1][1]) > MERGED:
                        out.append(Event(s, i, j, MERGE, 0.0, e))
    return out


def items(events: list[Event], line: np.ndarray, id_of: dict[int, str], a: int, b: int, first: int, fr: float) -> list[dict]:
    """검토 목록에 올릴 자리. a·b: 구간의 프레임 범위, first: 첫 프레임의 곡 기준 번호. 구버전도 아는 종류(crossing·ambiguous)만 쓴다."""
    out = []
    for e in events:
        end = max(e.end, e.frame + 1)
        if not a <= e.frame < b or not (e.swap or e.review):
            continue
        ids = [id_of[int(v)] for v in np.flatnonzero(np.isin(line[:, e.frame], (e.a, e.b))) if int(v) in id_of]
        if len(ids) < 2:
            continue
        t = (first + e.frame) / fr
        at = f"{int(t // 60):02d}:{t % 60:05.2f}"
        if e.swap:
            text = f"두 성부가 {at}에서 엇갈린다고 보고 이었습니다 (교환이 {e.margin:.1f}만큼 유리)"
        else:
            text = f"두 성부가 {at}에서 만납니다. 갈라진 뒤의 연결을 확인해 주세요"
        out.append({"kind": "crossing" if e.swap else "ambiguous", "start": max(first + a, first + e.frame - 5) / fr, "end": min(first + b, first + end + 5) / fr,
                    "voice_ids": ids, "text": text, "path": {"kind": e.kind, "margin": e.margin, "chosen": "swap" if e.swap else "stay"}})
    return out


def compare(tr: TR.Tracked, y16: np.ndarray, is_cancelled=None) -> list[Event]:
    """두 경로를 비교한 자리. 시간 순서이고, 같은 짝에서 겹친 자리는 차이가 큰 것 하나만 남긴다."""
    if len(tr.f0_hz) < 2:
        return []
    C = TR._cents(tr.f0_hz)
    found = flat_events(C, _Spectra(y16, C.shape[1])) if not (is_cancelled and is_cancelled()) else []
    found += glide_events(C)
    kept: list[Event] = []
    for e in sorted(found, key=lambda e: (-e.margin, e.frame, e.a, e.b))[:MAX_EVENTS]:
        if e.margin >= REVIEW and not any({e.a, e.b} == {k.a, k.b} and abs(e.frame - k.frame) <= APART for k in kept):
            kept.append(e)
    merges = [m for m in merge_events(C) if not any({m.a, m.b} == {k.a, k.b} and k.swap and m.frame - APART <= k.frame <= m.end + APART for k in kept)]
    return sorted(kept + merges, key=lambda e: (e.frame, e.a, e.b))


def apply(tr: TR.Tracked, events: list[Event]) -> tuple[TR.Tracked, np.ndarray]:
    """교환으로 정한 자리부터 두 성부가 따라가는 선을 맞바꾼다. 프레임마다의 값은 자리만 옮긴다. (결과, 성부·프레임마다 따라간 선)"""
    V, T = tr.f0_hz.shape
    flags = tr.flags.copy()
    for e in events:
        for v in (e.a, e.b):
            if e.swap:
                flags[v][max(0, e.frame - 10):e.frame + 11] |= TR.CROSSING
            elif e.review:
                t = e.end if e.kind == MERGE else e.frame
                flags[v][max(0, t - 5):t + 30] |= TR.AMBIGUOUS
    line = np.tile(np.arange(V)[:, None], (1, T))  # line[성부, 프레임] = 따라가는 선
    for e in events:
        if e.swap:  # e.a·e.b는 선 번호다. 지금 그 선을 따라가는 성부를 찾아 맞바꾼다
            now = line[:, e.frame]
            x, y = int(np.flatnonzero(now == e.a)[0]), int(np.flatnonzero(now == e.b)[0])
            line[[x, y], e.frame:] = line[[y, x], e.frame:]
    pick = lambda A: np.take_along_axis(A, line, axis=0)  # noqa: E731
    info = {**tr.info, "paths": {"version": VERSION, "compared": len(events), "swapped": sum(e.swap for e in events), "review": sum(e.review for e in events)}}
    return replace(tr, f0_hz=pick(tr.f0_hz), confidence=pick(tr.confidence), flags=pick(flags), info=info), line
