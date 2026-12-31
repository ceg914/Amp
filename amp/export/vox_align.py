"""VOX Factory에서 받은 WAV를 프로젝트의 노래와 맞추기 (실험). Qt 비의존. 소리를 고치는 일은 vox_wav가 한다.

세 가지 시각을 다룬다.
- 악보 시각: VOX에 넣은 UFData의 시각. 첫 박을 마디선에 두면 음원 0초가 0틱이 아니다
- 소리 시각: 받은 WAV의 시각. VOX는 악보보다 조금 늦게 소리를 내고(LATE), 쉼으로 나뉜 덩어리를 엉뚱한 자리에 놓은 적이 있다
- 노래 시각: 프로젝트의 시각(음원 0초). 결과는 늘 여기에 맞춘다

VOX는 모음을 음표 시작에 두고 자음을 그 앞에 붙이는데, SONATLAS의 음절 시작은 자음부터다. 음표 시각만 맞추면 자음이 긴 음절의 모음이 이르게 나온다.
그래서 음이 바뀌는 순간과 목소리가 다시 시작하는 순간을 두 쪽에서 모두 재서 맞추고, 잴 수 없는 음절만 음표 시작으로 맞춘다.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from amp.core.errors import RenderError

H = 0.005  # 곡선 간격(초)
LATE = 0.028  # VOX 소리가 악보보다 늦는 만큼. 곡 하나에서 잰 값
EXTEND = ("", "-", "+", "+~", "ー")
PHRASE_GAP_S = 2.5  # 이보다 오래 쉬면 VOX가 따로 놓았을 수 있는 덩어리로 본다
MOVE_MAX_S = 0.12  # 둘레의 음절과 이보다 더 다르게 옮겨야 하면 잘못 잰 것으로 본다
TRUST_S = 0.06  # 피치 곡선으로 잰 값이 음절 시각과 이보다 더 다르면 음절 시각을 따른다 (shifts의 설명)
RESTART_LATE_S = 0.02  # 피치 곡선은 목소리가 시작한 뒤에 값이 생긴다. 어림한 값이다
COMFORT = 71  # VOX 목소리 하나에서 이보다 높은 긴 음이 거칠었다
LOWER_MAX = 5
MIN_MATCH = 0.4  # 받은 소리의 음높이가 악보와 이만큼은 맞아야 처리한다


@dataclass(frozen=True)
class Note:
    start: float
    end: float
    pitch: int
    lyric: str = ""
    carry: bool = False  # 앞 음절을 이어 부르는 음


@dataclass(frozen=True)
class Fit:
    offset: float  # 악보 시각 - 노래 시각 (초)
    up: int  # 노래 높이 - 악보 높이 (반음). 낮춰 넣었으면 양수
    share: float  # 시작과 높이가 함께 맞은 음표의 비율


@dataclass(frozen=True)
class Block:
    """쉼으로 나뉜 덩어리 하나: 악보 시각과, 제자리에서 얼마나 벗어난 소리를 가져왔는지."""

    start: float
    end: float
    moved: float
    share: float


def read_score(path: str | os.PathLike) -> list[Note]:
    """VOX에 넣은 UFData의 음표 (초). 음표가 있는 트랙이 하나여야 한다."""
    try:
        if os.path.getsize(path) > 50_000_000:
            raise ValueError
        with open(path, encoding="utf-8-sig") as f:
            p = json.load(f)["project"]
        tempos = sorted((float(t["tickPosition"]), float(t["bpm"])) for t in p["tempos"]) or [(0.0, 120.0)]
        tracks = [sorted((float(n["tickOn"]), float(n["tickOff"]), int(n["key"]), str(n.get("lyric") or "").strip()) for n in t["notes"]) for t in p["tracks"] if t.get("notes")]
        if min(b for _t, b in tempos) <= 0:
            raise ValueError
    except OSError:
        raise RenderError("악보 파일을 열 수 없습니다.") from None
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        raise RenderError("UFData 파일을 읽을 수 없습니다. VOX Factory에 넣은 .ufdata 파일을 고르세요.") from None
    if len(tracks) != 1:
        raise RenderError("음표가 있는 트랙이 하나인 UFData만 쓸 수 있습니다." if tracks else "이 UFData에는 음표가 없습니다.")
    at = [0.0]
    for (t0, b0), (t1, _b) in zip(tempos, tempos[1:]):
        at.append(at[-1] + (t1 - t0) / 480 * 60 / b0)

    def sec(tick: float) -> float:
        i = max(0, int(np.searchsorted([t for t, _b in tempos], tick, "right")) - 1)
        return at[i] + (tick - tempos[i][0]) / 480 * 60 / tempos[i][1]

    sung = any(x not in EXTEND for *_n, x in tracks[0])
    out: list[Note] = []
    for on, off, key, text in tracks[0]:
        a, b = sec(on), sec(off)
        if b > a:
            out.append(Note(a, b, key, text, bool(sung and out and text in EXTEND)))
    return out


def project_notes(notes: Sequence) -> list[Note]:
    """ExportNote → Note. 가사가 있으면 가사가 붙지 않은 음은 이어 부르는 음이다."""
    ns = sorted(notes, key=lambda n: (n.start, n.pitch))
    sung = any(n.lyric for n in ns)
    return [Note(n.start, n.end, n.pitch, n.lyric or "", bool(sung and i and not n.lyric)) for i, n in enumerate(ns)]


def lower_by(notes: Sequence) -> int:
    """VOX에 넣을 때 낮추면 좋을 반음 수: 높은 음이 COMFORT까지 내려오게, 많아야 LOWER_MAX. 되올릴 때 소리가 바뀌는 몫도 커지기 때문이다.

    노래 시간의 1%가 안 되는 더 높은 음은 세지 않는다: 옥타브를 잘못 잡은 음표 하나로 곡 전체를 낮추지 않게."""
    total, over = sum(n.end - n.start for n in notes), 0.0
    for n in sorted(notes, key=lambda n: -n.pitch):
        over += n.end - n.start
        if over >= 0.01 * total:
            return min(LOWER_MAX, max(0, n.pitch - COMFORT))
    return 0


def locate(score: Sequence[Note], ref: Sequence[Note], known: Sequence[float] = (0.0,)) -> Fit:
    """악보가 노래에서 얼마나 밀렸고 몇 반음 옮겨졌는지 찾는다. known: 내보내기가 쓰는 밀림 값. 가까우면 그 값을 그대로 쓴다."""
    a, k = np.array([n.start for n in score]), np.array([n.pitch for n in score])
    b, r = np.array([n.start for n in ref]), np.array([n.pitch for n in ref])
    best = (0, 0.0, 0.0, 0, np.zeros(0))
    for off in np.unique(np.round(np.r_[np.arange(-12, 12, 0.02), np.asarray(known, float)], 4)):
        t = a - off
        j = np.clip(np.searchsorted(b, t), 1, max(1, len(b) - 1)) if len(b) > 1 else np.zeros(len(t), int)
        j = np.where((j > 0) & (abs(b[j - 1] - t) <= abs(b[j] - t)), j - 1, j)
        near = abs(b[j] - t) < 0.08
        if not near.any():
            continue
        dk = (r[j] - k)[near]
        n = np.bincount(dk - dk.min())
        up = int(n.argmax() + dk.min())
        hit = near & (r[j] - k == up)
        if (int(n.max()), -abs(off)) > best[:2]:
            best = int(n.max()), -abs(float(off)), float(off), up, (a - b[j])[hit]
    count, _z, off, up, gaps = best
    if count:
        exact = float(np.median(gaps))
        close = [x for x in known if abs(x - exact) < 0.06]
        off = min(close, key=lambda x: abs(x - exact)) if close else exact
    return Fit(off, up, count / max(1, len(score)))


def pair(score: Sequence[Note], ref: Sequence[Note], fit: Fit) -> list[tuple[int, int]]:
    """악보의 음절과 노래의 음절을 차례를 지키며 하나씩 짝짓는다. 0.35초보다 멀면 짝이 아니다."""
    x, y = [i for i, n in enumerate(score) if not n.carry], [j for j, n in enumerate(ref) if not n.carry]
    ys = np.array([ref[j].start for j in y])
    skip = 0.3
    prev: dict[int, tuple[float, tuple]] = {0: (0.0, ())}  # 지금까지 쓴 노래 음절 수 → (비용, 짝 사슬)
    for i in x:
        t = score[i].start - fit.offset
        lo, hi = int(np.searchsorted(ys, t - 0.35)), int(np.searchsorted(ys, t + 0.35))
        now: dict[int, tuple[float, tuple]] = {}
        keys = sorted(prev)
        for u in keys:
            c, chain = prev[u]
            if u not in now or c + skip < now[u][0]:
                now[u] = c + skip, chain
        run, at = (np.inf, ()), 0
        for v in range(lo, hi):
            while at < len(keys) and keys[at] <= v:
                run = min(run, prev[keys[at]], key=lambda q: q[0])
                at += 1
            n = ref[y[v]]
            same = bool(n.lyric) and n.lyric == score[i].lyric
            c = run[0] + abs(n.start - t) + 0.03 * min(3, abs(n.pitch - score[i].pitch - fit.up)) - 0.05 * same
            if v + 1 not in now or c < now[v + 1][0]:
                now[v + 1] = c, (run[1], (i, y[v]))
        floor = min(c for c, _s in now.values())
        prev = {u: s for u, s in now.items() if s[0] < floor + 3}
    chain, out = min(prev.values(), key=lambda s: s[0])[1], []
    while chain:
        chain, p = chain
        out.append(p)
    return out[::-1]


# --- 소리와 악보 ---------------------------------------------------------------------------


def crossing(m: np.ndarray, at: float, low: float, high: float, reach: float = 0.16) -> float | None:
    """at 둘레에서 음높이가 low 쪽에서 high 쪽으로 가운데를 지나는 때 (초). low가 더 높아도 된다."""
    i0 = max(0, int((at - reach) / H))
    x = (m[i0:max(i0, int((at + reach) / H))] - low) / (high - low)
    ok = np.flatnonzero(np.isfinite(x))
    if len(ok) < 12:
        return None
    a, b = ok[:-1], ok[1:]
    hit = np.flatnonzero((x[a] < 0.5) & (x[b] >= 0.5) & (b - a < 26))
    if not len(hit):
        return None
    t = [(i0 + a[j] + (0.5 - x[a[j]]) / (x[b[j]] - x[a[j]]) * (b[j] - a[j])) * H for j in hit]
    return float(min(t, key=lambda q: abs(q - at)))


def restart(m: np.ndarray, at: float) -> float | None:
    """15ms 넘게 비었던 음높이가 at 둘레에서 다시 시작하는 때 (초)."""
    v = np.isfinite(m)
    r = [i * H for i in range(max(3, int((at - 0.12) / H)), min(len(m) - 6, int((at + 0.25) / H))) if v[i:i + 6].all() and not v[i - 3:i].any()]
    return min(r, key=lambda q: abs(q - at)) if r else None


def joined(a: Note, b: Note) -> bool:
    return b.start - a.end < 0.02


def _late(m: np.ndarray, notes: Sequence[Note], lag: float) -> float:
    """덩어리의 어긋남을 음이 바뀌는 순간으로 다시 잰다."""
    got = [c - b.start for a, b in zip(notes, notes[1:]) if joined(a, b) and abs(b.pitch - a.pitch) >= 2
           and (c := crossing(m, b.start + lag, a.pitch, b.pitch)) is not None]
    return float(np.median(got)) if len(got) >= 5 else lag


def place(audio: np.ndarray, sr: int, m: np.ndarray, score: Sequence[Note]) -> tuple[np.ndarray, list[Block]]:
    """덩어리마다 소리를 악보 자리(LATE만큼 늦은 곳)에 놓는다. 제자리에 있는 것부터 정하고, 없는 것만 남은 소리에서 찾는다.
    되풀이되는 가락에서 이미 쓴 소리를 베껴 오지 않는다."""
    groups: list[list[Note]] = [[score[0]]]
    for n in score[1:]:
        groups.append([n]) if n.start - groups[-1][-1].end > PHRASE_GAP_S else groups[-1].append(n)
    free, got = m.copy(), {}

    def points(g):
        t = [np.arange(n.start + 0.05, n.end - 0.03, 0.02) for n in g]
        return np.concatenate(t), np.concatenate([np.full(len(x), n.pitch) for x, n in zip(t, g)])

    def share(z, t, k, lag):
        i = np.round((t + lag) / H).astype(int)
        ok = (i >= 0) & (i < len(z))
        return float(np.sum(abs(z[i[ok]] - k[ok]) < 0.6)) / max(1, len(t))

    def use(i, lag, s):
        g = groups[i]
        got[i] = lag, s
        free[max(0, int((g[0].start + lag - 0.3) / H)):max(0, int((g[-1].end + lag + 0.3) / H))] = np.nan

    away = []
    for i, g in enumerate(groups):
        t, k = points(g)
        near = max((share(m, t, k, lag), -abs(lag - LATE), lag) for lag in np.arange(-0.1, 0.16, 0.02))
        if near[0] >= 0.5:
            use(i, _late(m, g, near[2]), near[0])
        else:
            away.append((i, t, k, near))
    for i, t, k, near in away:
        g = groups[i]
        best = max(((share(free, t, k, lag), -abs(lag), lag) for lag in np.arange(-g[0].start - 1, 3, 0.02)), default=near)
        if best[0] >= 0.5 and best[0] > near[0] + 0.2:
            use(i, _late(free, g, best[2]), best[0])
        else:
            use(i, LATE, near[0])
    out = np.zeros(int((score[-1].end + 2) * sr))
    blocks = []
    for i, g in enumerate(groups):
        lag, s = got[i]
        a, b = g[0].start - 0.6, g[-1].end + 0.9
        i0, j0 = round(a * sr), round((a + lag - LATE) * sr)
        cut = max(0, -i0, -j0)
        i0, j0 = i0 + cut, j0 + cut
        n = min(round((b - a) * sr) - cut, len(audio) - j0, len(out) - i0)
        if n > 0:
            out[i0:i0 + n] = audio[j0:j0 + n]
        blocks.append(Block(g[0].start, g[-1].end, lag - LATE, s))
    return out, blocks


def placed_pitch(m: np.ndarray, blocks: Sequence[Block], lead: float, total: float) -> np.ndarray:
    """놓은 소리의 음높이. 소리를 옮긴 만큼 옮겨 읽는다 (다시 재지 않는다). lead: 앞에 붙인 여유 (초)."""
    out = np.full(int(total / H) + 1, np.nan)
    ok = np.flatnonzero(np.isfinite(m))
    if not len(ok):
        return out
    for b in blocks:
        i = np.arange(max(0, int((b.start - 0.6 + lead) / H) + 1), min(len(out), int((b.end + 0.9 + lead) / H)))
        x = (i * H - lead + b.moved) / H
        near = np.round(x).astype(int)
        good = (near >= 0) & (near < len(m))
        v = np.interp(x, ok, m[ok])
        out[i[good]] = np.where(np.isfinite(m[near[good]]), v[good], np.nan)
    return out


# --- 시각 맞추기 ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TimeMap:
    """노래 시각 ↔ 소리 시각. 음절 앞뒤는 통째로 옮기고 모음 가운데가 늘거나 준다."""

    out: np.ndarray
    src: np.ndarray

    def to_src(self, t):
        return np.interp(t, self.out, self.src) + np.minimum(0, np.asarray(t) - self.out[0]) + np.maximum(0, np.asarray(t) - self.out[-1])

    def to_out(self, t):
        return np.interp(t, self.src, self.out) + np.minimum(0, np.asarray(t) - self.src[0]) + np.maximum(0, np.asarray(t) - self.src[-1])


@dataclass(frozen=True)
class Shift:
    at: float  # 악보의 음절 시작 (노래 시각)
    move: float  # 옮긴 시간 (초). 더하면 늦춘 것
    kind: str  # change: 음이 바뀌는 순간 / restart: 목소리가 다시 시작하는 순간 / note: 음표 시작 / near: 잘못 잰 것으로 보고 둘레를 따름
    rest: float = 0.0  # 바로 앞의 쉼 (초)


def shifts(score: Sequence[Note], ref: Sequence[Note], pairs, fit: Fit, m: np.ndarray, curve: np.ndarray) -> list[Shift]:
    """음절마다 소리를 얼마나 옮겨야 노래와 맞는지. m: 놓은 소리의 음높이(악보 시각, 노래 높이로), curve: 노래의 음높이(노래 시각).

    피치 곡선은 음절 시각에서 TRUST_S 안에 있을 때만 믿는다. 곡선이 첫머리를 놓치면 목소리가 100ms 넘게 늦게 시작한 것처럼 보이고,
    그대로 따르면 앞 모음이 자음 자리까지 늘어나 자음이 앞 음에 묻힌다. 음절은 제때인데 음높이만 늦게 바뀐 곳도 있다. 높이는 뒤에서 다시 맞춘다."""
    out: list[Shift] = []
    plains: list[float] = []
    for i, j in pairs:
        n, r = score[i], ref[j]
        base = n.start - fit.offset
        prev = score[i - 1] if i else None
        kind, move = "note", r.start - base
        plain = move
        if prev is not None and joined(prev, n) and abs(n.pitch - prev.pitch) >= 2:
            lo, hi = prev.pitch + fit.up, n.pitch + fit.up
            a, b = crossing(m, n.start + LATE, lo, hi), crossing(curve, r.start, lo, hi)
            got = b - (a - fit.offset) + LATE if a is not None and b is not None else None
            if got is not None and abs(got - plain) <= TRUST_S:
                kind, move = "change", got
        a, b = restart(m, n.start + LATE), restart(curve, r.start)
        got = b - RESTART_LATE_S - (a - fit.offset) + LATE if a is not None and b is not None else None
        if got is not None and abs(got - plain) <= TRUST_S:  # 자음 뒤에서는 음이 바뀌는 순간이 자음에 가려진다
            kind, move = "restart", got
        out.append(Shift(base, move, kind, n.start - prev.end if prev is not None else 1.0))
        plains.append(plain)
    v = np.array([s.move for s in out])
    if len(v) < 5:
        return out
    pad = np.pad(v, 4, mode="reflect")
    mid = np.array([np.median(pad[i:i + 9]) for i in range(len(v))])
    for i, (s, plain, c) in enumerate(zip(out, plains, mid)):
        if abs(s.move - c) <= MOVE_MAX_S:
            continue
        ok = abs(plain - c) <= MOVE_MAX_S
        out[i] = replace(s, move=plain if ok else float(c), kind="note" if ok else "near")
    return out


def time_map(moves: Sequence[Shift], fit: Fit, total: float) -> TimeMap:
    """음절마다 옮길 시간 → 이어진 시각 대응. 모음이 25%보다 더 줄거나 33%보다 더 늘지 않게 옮기는 양을 줄인다."""
    src, out = [], []
    last = None
    for i, s in enumerate(moves):
        before = moves[i - 1].at if i else s.at - 1
        after = moves[i + 1].at if i + 1 < len(moves) else s.at + 1
        pre = min(0.08 + 0.5 * max(0.0, s.rest), 0.2, 0.6 * (s.at - before)) if s.rest > 0.05 else min(0.08, 0.3 * (s.at - before))  # 앞에 붙는 자음까지
        post = min(0.05, 0.25 * (after - s.at))
        move = s.move
        if last is not None:
            room = (s.at - pre) - last[0]
            move = float(np.clip(move, last[1] - 0.25 * room, last[1] + 0.33 * room))
        for t in (s.at - pre, s.at + post):
            src.append(t + fit.offset + LATE)
            out.append(t + move)
        last = s.at + post, move
    if not src:
        return TimeMap(np.array([0.0, total]), np.array([fit.offset + LATE, total + fit.offset + LATE]))
    return TimeMap(np.array(out), np.array(src))


# --- 부를 음높이 ---------------------------------------------------------------------------


def smooth(x: np.ndarray, n: int) -> np.ndarray:
    w = np.hanning(n + 2)[1:-1]
    return np.convolve(np.pad(x, n, "edge"), w / w.sum(), "same")[n:-n]


def _edge(s: np.ndarray, w: int) -> np.ndarray:
    p = w // 2
    return smooth(np.r_[2 * s[0] - s[p:0:-1], s, 2 * s[-1] - s[-2:-p - 2:-1]], w)[p:-p]


def settle(e: np.ndarray, seconds: float) -> np.ndarray:
    """음 하나 안에서 노래가 음표를 벗어난 정도(반음)를 다듬는다. 느린 흐름은 ±0.2반음까지, 고른 비브라토는 ±12센트까지 남기고
    홀로 튀는 흔들림은 거의 없앤다. 피치 곡선의 튐을 그대로 따르면 목소리가 잘못 떨렸다."""
    n = len(e)
    e = np.clip(e, -0.6, 0.6)
    w = min(61, n // 2 * 2 - 3)
    med = np.array([np.median(e[max(0, j - 12):j + 13]) for j in range(n)])
    slow = _edge(_edge(med, w), min(21, w))
    fast = e - slow
    mid = fast[20:-10] if n > 90 else fast
    mid = mid - mid.mean()
    like = [float(np.dot(mid[:-q], mid[q:]) / (np.linalg.norm(mid[:-q]) * np.linalg.norm(mid[q:]) + 1e-9)) for q in range(28, min(48, len(mid) // 2))]
    f = _edge(fast, 7)
    if seconds > 0.8 and like and max(like) >= 0.5:  # 4~7Hz로 고르게 되풀이된다
        f = 0.12 * np.tanh(0.8 * f / 0.12) * np.clip((np.arange(n) * H - 0.25) / 0.35, 0, 1)
    else:
        f = 0.15 * np.clip(f, -0.15, 0.15)
    return np.clip(slow, -0.2, 0.2) + f


def target(notes: Sequence[Note], curve: np.ndarray) -> np.ndarray:
    """부를 음높이 (반음, 5ms). 음표 밖은 빈칸. 음 사이는 사람이 옮기는 시간만큼 걸려 한 방향으로 옮긴다."""
    n = len(curve)
    out = np.full(n, np.nan)
    for q in notes:
        out[int(q.start / H):int(q.end / H) + 1] = q.pitch
    for i, q in enumerate(notes):
        left = i > 0 and joined(notes[i - 1], q) and notes[i - 1].pitch != q.pitch
        right = i + 1 < len(notes) and joined(q, notes[i + 1]) and notes[i + 1].pitch != q.pitch
        a, b = int((q.start + (0.1 if left else 0.03)) / H), min(n, int((q.end - (0.07 if right else 0.01)) / H))
        if b - a < 30:
            continue
        e = curve[a:b] - q.pitch
        ok = np.isfinite(e) & (abs(e) < 1.5)
        if ok.mean() < 0.5:  # 노래의 곡선이 없거나 다른 음을 부른다 (직접 넣은 음). 음표 높이로 부른다
            continue
        e = np.interp(np.arange(b - a), np.flatnonzero(ok), e[ok])
        if abs(np.median(e)) > 0.5:
            e = e - np.median(e)
        fade = np.clip(np.minimum(np.arange(b - a), np.arange(b - a)[::-1]) / 10, 0, 1)
        out[a:b] += settle(e, q.end - q.start) * (0.5 - 0.5 * np.cos(np.pi * fade))
    for p, q in zip(notes, notes[1:]):
        step = abs(q.pitch - p.pitch)
        if not joined(p, q) or step == 0:
            continue
        high = max(p.pitch, q.pitch) >= 73
        took = min((0.1 if high else 0.075) if step < 5 else (0.13 if high else 0.11), 0.38 * min(p.end - p.start, q.end - q.start))  # 10%→90%
        half = took / 0.59 / 2
        c = crossing(curve, q.start, p.pitch, q.pitch, 0.1) if step >= 2 else None
        c = q.start if c is None else float(np.clip(c, q.start - 0.05, q.start + 0.05))
        a, b = max(0, int((c - half) / H)), min(n - 1, int((c + half) / H) + 1)
        if b - a >= 2 and np.isfinite(out[[a, b]]).all():
            out[a:b + 1] = out[a] + (out[b] - out[a]) * (0.5 - 0.5 * np.cos(np.pi * np.linspace(0, 1, b - a + 1)))
    return out
