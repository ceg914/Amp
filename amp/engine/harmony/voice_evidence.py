"""성부 파형의 근거 (v0.7.6). Qt·모델 비의존, numpy만 쓴다.

분리 파형 하나를 다른 슬롯·나누지 않은 보컬과 견줘 10ms마다 소리 크기·유성 여부·밝기·잡음 정도를 잰다. 이것으로 두 가지를 한다.
- ``judge``: 인식한 줄이 실제 가사인지 의심할 까닭을 따로따로 적는다 (무음·숨·잔향·허밍·모음 코러스·다른 성부 누설)
- ``bounds``: 음절마다 전체 발음 구간과 유성 구간을 따로 잰다

글자가 다른 성부와 같다는 것은 누설의 근거로 쓰지 않는다. 화음은 같은 가사를 함께 부르는 일이 많다. 문턱은 합성 신호(개발용)로 정했고 실제 노래에서는 확인하지 않았다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from math import gcd

import numpy as np

from amp.engine.acoustics.features import frame_features
from amp.engine.harmony import analysis as HA
from amp.lyrics import guard as GD
from amp.project import separation_store as SS

FR = 100.0
SR = 16000
VERSION = 1

SILENCE, BREATH, REVERB, HUM, VOWEL, LEAK = "silence", "breath", "reverb", "hum", "vowel", "leak"
LABELS = {SILENCE: "소리가 거의 없음", BREATH: "숨소리로 보임", REVERB: "앞소리의 잔향으로 보임", HUM: "허밍으로 보임", VOWEL: "모음 코러스로 보임", LEAK: "다른 성부의 소리가 새어 든 것으로 보임"}
HOLD, CHECK = "hold", "check"  # hold: 처음에 고르지 않는다. check: 알리기만 한다

FLOOR_DB = 45.0  # 나누지 않은 보컬의 큰 소리(상위 5%)보다 이만큼 작으면 소리가 없는 것으로 본다
LEAK_DB = 12.0  # 다른 슬롯이 이만큼 크고 이 슬롯에는 자기 음이 없으면 샌 소리로 본다
SHARE = 0.6
SAME_CENTS = 60.0
HUM_HF = 0.005  # 유성인 거의 모든 때에 2kHz 위가 이보다 적으면 입을 다문 소리로 본다 (어두운 모음 '우'가 0.013 안팎이다)
FLAT = 0.12  # 스펙트럼이 이보다 평평하면 잡음이다
DECAY_DB_S = 25.0
VOWELS = {"아", "어", "오", "우", "으", "이", "에", "애", "야", "여", "요", "유", "와", "워", "예", "あ", "い", "う", "え", "お", "ア", "イ", "ウ", "エ", "オ"}
VOWEL_WORDS = {"a", "ah", "aah", "oh", "ooh", "oo", "uh", "uhh", "eh", "hey", "ooo", "woo", "wooh", "la", "na", "라", "나", "ら", "な"}


def _to16(y: np.ndarray, sr: int) -> np.ndarray:
    if sr == SR:
        return np.asarray(y, np.float32)
    from scipy.signal import resample_poly

    g = gcd(int(sr), SR)
    return resample_poly(np.asarray(y, np.float32), SR // g, int(sr) // g).astype(np.float32)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    x = np.diff(np.concatenate([[0], np.asarray(mask, np.int8), [0]]))
    return list(zip(np.flatnonzero(x == 1).tolist(), np.flatnonzero(x == -1).tolist()))


@dataclass
class Evidence:
    """분리 파형 하나. 시각은 파일의 0초가 아니라 원곡 시각이다."""

    zero: float  # 첫 프레임의 원곡 시각
    db: np.ndarray
    mix_db: np.ndarray
    others: np.ndarray  # (다른 슬롯, 프레임) dB
    other_slots: tuple[int, ...]
    f0: np.ndarray  # 분리에 쓴 F0. 무성 NaN
    other_f0: np.ndarray
    centroid: np.ndarray
    flatness: np.ndarray
    hf: np.ndarray
    low: float  # 소리가 없다고 보는 크기
    extra: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.db)

    def idx(self, a: float, b: float) -> slice:
        i = max(0, int(math.floor((a - self.zero) * FR + 0.5)))
        return slice(min(i, self.n), min(self.n, max(i + 1, int(math.floor((b - self.zero) * FR + 0.5)))))

    def time(self, i: int) -> float:
        return self.zero + i / FR

    @property
    def sound(self) -> np.ndarray:
        return self.db > self.low

    @property
    def voiced(self) -> np.ndarray:
        return np.isfinite(self.f0)


def f0_grid(result: HA.RegionResult | None, slots: int, zero: float, n: int) -> np.ndarray:
    """(슬롯, 프레임) 분리에 쓴 F0를 근거의 프레임에 맞춘 것."""
    out = np.full((slots, n), np.nan)
    for x in (result.meta.get("slots") or ()) if result is not None else ():
        v = result.voice(x["voice_id"])
        if v is None or not 0 <= x["slot"] < slots:
            continue
        i = np.round((zero + np.arange(n) / FR) * result.frame_rate).astype(int) - result.start_frame
        ok = (i >= 0) & (i < len(v.f0_hz))
        out[x["slot"], ok] = np.asarray(v.f0_hz, float)[i[ok]]
    return out


def measure(s: SS.Separation, slot: int, result: HA.RegionResult | None = None) -> Evidence:
    """슬롯 하나의 근거. 파일이 깨진 다른 슬롯은 빼고 견준다."""
    from amp.core.errors import AmpError

    y = _to16(s.read(slot), s.sample_rate)
    zero = s.offset / s.sample_rate
    feat = frame_features(y)
    n = len(feat["rms_db"])
    fit = lambda x: np.pad(x[:n], (0, max(0, n - len(x))), constant_values=-200.0)  # noqa: E731
    level = lambda w: fit(frame_features(_to16(w, s.sample_rate))["rms_db"])  # noqa: E731
    others, names = [], []
    for k in range(len(s.slots)):
        if k != slot and s.slots[k]["sounding"]:
            try:
                others.append(level(s.read(k)))
                names.append(k)
            except AmpError:
                continue
    mix = level(s.read_mix())
    grid = f0_grid(result, len(s.slots), zero, n)
    top = float(np.percentile(mix, 95)) if n else -120.0
    return Evidence(zero, feat["rms_db"], mix, np.array(others).reshape(len(others), n), tuple(names), grid[slot], grid[names] if names else np.zeros((0, n)),
                    feat["centroid_hz"], feat["flatness"], feat["hf_ratio"], max(-70.0, top - FLOOR_DB))


# --- 줄 하나가 가사인가 ---------------------------------------------------------------------


def _only_vowels(text: str) -> bool:
    words = [GD.letters(w) for w in text.split()]
    words = [w for w in words if w]
    return bool(words) and all(w in VOWEL_WORDS or all(c in VOWELS for c in w) for w in words)


def judge(ev: Evidence, a: float, b: float, text: str = "") -> list[dict]:
    """[a, b)초를 의심할 까닭. 까닭마다 근거를 숫자로 적는다. 여러 까닭이 함께 나올 수 있다."""
    k = ev.idx(a, b)
    n = k.stop - k.start
    out: list[dict] = []

    def add(kind: str, level: str, why: str) -> None:
        out.append({"kind": kind, "level": level, "start": a, "end": b, "text": text, "why": f"{LABELS[kind]}: {why}"})

    if n <= 0:
        return out
    sound, voiced = ev.sound[k], ev.voiced[k]
    heard = int(sound.sum())
    if heard < 0.2 * n:
        add(SILENCE, HOLD, f"소리가 있는 시간이 {100 * heard / n:.0f}%뿐입니다")
        return out
    own = sound & voiced
    if len(ev.others):
        loud = np.argmax(ev.others[:, k], axis=0)
        cols = np.arange(n)
        gap = ev.others[:, k][loud, cols] - ev.db[k]
        of0 = ev.other_f0[:, k][loud, cols]
        with np.errstate(invalid="ignore", divide="ignore"):
            same = np.abs(1200 * np.log2(ev.f0[k] / of0)) < SAME_CENTS
        leak = sound & (gap >= LEAK_DB) & (~voiced | same) & np.isfinite(of0)
        share = leak.sum() / heard
        if share >= SHARE:
            slot = ev.other_slots[int(np.bincount(loud[leak]).argmax())]
            add(LEAK, HOLD, f"소리 난 시간의 {100 * share:.0f}%에서 슬롯 {slot + 1}이 {np.median(gap[leak]):.0f}dB 크고 이 성부에는 다른 음이 없습니다")
            return out
    noisy = sound & ~voiced & (ev.flatness[k] > FLAT)
    if own.sum() < 0.15 * heard:
        if noisy.sum() >= 0.5 * heard:
            add(BREATH, HOLD, f"음이 있는 시간이 {100 * own.sum() / heard:.0f}%이고 {100 * noisy.sum() / heard:.0f}%가 바람 소리입니다")
        else:
            drop = _decay(ev, k)
            if drop is not None:
                add(REVERB, HOLD, f"새로 시작하는 소리 없이 초당 {drop:.0f}dB씩 작아집니다")
    if own.sum() >= 0.5 * heard:
        dark = float(np.mean(ev.hf[k][own] < HUM_HF))  # 자음이나 밝은 모음이 하나라도 있으면 내려간다
        if dark >= 0.95 and own.sum() >= 20:
            add(HUM, HOLD if text else CHECK, f"소리 난 시간의 {100 * dark:.0f}%에서 2kHz 위의 소리가 거의 없습니다")
        elif text and _only_vowels(text):
            add(VOWEL, CHECK, "모음이나 '라·나' 같은 소리만 인식했습니다. 가사로 쓸지 정하세요")
    return out


def _decay(ev: Evidence, k: slice) -> float | None:
    """앞의 소리에서 이어져 줄곧 작아지기만 하면 그 빠르기 (dB/초)."""
    y = ev.db[k]
    m = ev.sound[k]
    if m.sum() < 8 or k.start < 5 or not ev.sound[k.start - 5: k.start].any():
        return None
    t = np.flatnonzero(m) / FR
    slope, base = np.polyfit(t, y[m], 1)
    rise = float(np.max(y[m] - (slope * t + base)))
    return -float(slope) if slope < -DECAY_DB_S and rise < 6.0 else None


def unsung(ev: Evidence, spans: list[tuple[float, float]], a: float, b: float, min_s: float = 0.4) -> list[dict]:
    """[a, b)에서 소리는 있는데 인식한 글자가 없는 자리. 허밍·모음 코러스·누설을 가려 알린다. 글자를 채우지 않는다."""
    k = ev.idx(a, b)
    free = ev.sound.copy()
    free[: k.start] = free[k.stop:] = False
    for x, y in spans:
        free[ev.idx(x, y)] = False
    out = []
    for i, j in _join(_runs(free), 15):
        if (j - i) / FR < min_s:
            continue
        x, y = ev.time(i), ev.time(j)
        got = judge(ev, x, y)
        out += got or [{"kind": "missed", "level": CHECK, "start": x, "end": y, "text": "", "why": "소리가 있는데 인식한 가사가 없습니다. 들어 보고 필요하면 직접 넣으세요"}]
    return out


def _join(runs: list[tuple[int, int]], gap: int) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for i, j in runs:
        if out and i - out[-1][1] <= gap:
            out[-1] = (out[-1][0], j)
        else:
            out.append((i, j))
    return out


# --- 음절의 시작과 끝 -------------------------------------------------------------------------

LEAD_S = 0.18  # 유성 시작 앞에서 자음을 찾는 거리
TAIL_S = 0.25  # 유성 끝 뒤에서 받침·마찰음을 찾는 거리
FADE_DB = 25.0  # 음이 이어져도 이 음절의 소리보다 이만큼 작아진 뒤로 다시 커지지 않으면 잔향이나 잦아드는 꼬리다 (v0.7.7)
NEAR_S = 0.06  # 이만큼 안의 차이는 같은 것으로 본다


@dataclass(frozen=True)
class Bound:
    """음절 하나의 소리. 세 구간을 따로 적는다: 전체 발음, 유성, (음표는 작업본에 있다)."""

    syllable_id: str
    start: float  # 전체 발음 시작 후보 (앞 자음 포함)
    end: float  # 전체 발음 끝 후보 (받침·마찰음 포함)
    voiced_start: float | None
    voiced_end: float | None
    why: tuple[str, ...] = ()
    conflict: tuple[str, ...] = ()  # 근거끼리 어긋난 것. 있으면 원래 값과 함께 보여 주고 고르지 않는다


def bounds(ev: Evidence, rows: list[tuple[str, float, float]], breaths: list[tuple[float, float]] = ()) -> list[Bound]:
    """rows: (음절 id, 시작, 끝) 시간순. 이웃 음절이 차지한 자리로 넘어가지 않는다.

    끝은 F0가 끊긴 자리가 아니다: 유성이 끝난 뒤에도 소리가 이어지고 그것이 숨이나 잔향이 아니면 받침·마찰음으로 보고 거기까지 잡는다."""
    out = []
    sound, voiced = ev.sound, ev.voiced
    for q, (sid, a, b) in enumerate(rows):
        lo = rows[q - 1][2] if q and rows[q - 1][2] <= a + 1e-6 else rows[q - 1][1] + 0.02 if q else ev.zero
        hi = rows[q + 1][1] if q + 1 < len(rows) else ev.time(ev.n)
        why, bad = [], []
        k = ev.idx(a, b)
        v = np.flatnonzero(voiced[k])
        if not len(v):
            why.append("유성 구간을 찾지 못해 소리 크기만 봤습니다")
            m = np.flatnonzero(sound[k])
            if not len(m):
                out.append(Bound(sid, a, b, None, None, (), ("이 음절 자리에 소리가 없습니다",)))
                continue
            i, j, vs, ve = k.start + int(m[0]), k.start + int(m[-1]) + 1, None, None
        else:
            i, j = k.start + int(v[0]), k.start + int(v[-1]) + 1
            i = _back(voiced, i, max(ev.idx(lo, lo + 0.01).start, i - int(LEAD_S * FR)))  # 유성이 음절 시작보다 먼저 났으면 거기서부터
            j = _forward(voiced, j, min(ev.idx(hi, hi + 0.01).start, j + int(TAIL_S * FR)))
            if FADE_DB and (cut := _fade(ev.db, i, j)) < j:
                why.append(f"소리가 {FADE_DB:.0f}dB 넘게 잦아든 끝의 {10 * (j - cut)}ms는 넣지 않았습니다")
                j = cut
            vs, ve = ev.time(i), ev.time(j)
            i2 = _consonant(ev, i, max(ev.idx(lo, lo + 0.01).start, i - int(LEAD_S * FR)), -1)
            if i2 < i:
                why.append(f"유성보다 {10 * (i - i2)}ms 앞에서 자음이 시작합니다")
            j2 = _consonant(ev, j, min(ev.idx(hi, hi + 0.01).start, j + int(TAIL_S * FR)), +1)
            if j2 > j:
                why.append(f"유성이 끝난 뒤 {10 * (j2 - j)}ms 동안 받침이나 마찰음이 이어집니다")
            i, j = i2, j2
        x, y = max(lo, ev.time(i)), min(hi, ev.time(j))
        for p, r in breaths:
            if p < y and r > (ve if ve is not None else x) and p > x:
                y = min(y, p)
                why.append(f"{p:.2f}초부터는 확정한 숨이라 그 앞에서 끝냅니다")
        gaps = [(p, r) for p, r in _runs(~sound[ev.idx(x, y)]) if r - p >= 8]
        if gaps:
            bad.append(f"음절 안에서 소리가 {len(gaps)}번 끊깁니다. 같은 음절을 다시 불렀거나 다른 음절일 수 있습니다")
        if vs is not None and abs(vs - a) > 0.25:
            bad.append(f"정렬한 시작({a:.2f}초)과 유성 시작({vs:.2f}초)이 {1000 * abs(vs - a):.0f}ms 어긋납니다")
        if y - x < 0.03:
            out.append(Bound(sid, a, b, vs, ve, (), ("찾은 길이가 30ms보다 짧습니다",)))
            continue
        out.append(Bound(sid, x, y, vs, ve, tuple(why), tuple(bad)))
    return out


def _back(m: np.ndarray, i: int, lo: int) -> int:
    while i > lo and m[i - 1]:
        i -= 1
    return i


def _forward(m: np.ndarray, j: int, hi: int) -> int:
    while j < min(hi, len(m)) and m[j]:
        j += 1
    return j


def _fade(db: np.ndarray, i: int, j: int) -> int:
    """유성 구간 [i, j)에서, 앞의 소리보다 FADE_DB 넘게 작아져 끝까지 되살아나지 않는 꼬리의 시작. 없으면 j."""
    loud = np.maximum.accumulate(db[i:j])
    keep = np.flatnonzero(db[i:j] > loud - FADE_DB)
    return i + int(keep[-1]) + 1 if len(keep) else j


def _consonant(ev: Evidence, i: int, stop: int, step: int) -> int:
    """유성 구간의 바깥으로 이어지는 무성 소리(자음)의 끝. 소리가 끊기거나, 유성이 다시 나오거나, 숨처럼 약하고 길면 멈춘다."""
    k, gap, last = i if step > 0 else i - 1, 0, i
    ref = float(np.max(ev.db[max(0, i - 15): i + 15])) if ev.n else 0.0
    while (k < stop if step > 0 else k >= stop) and 0 <= k < ev.n:
        if ev.voiced[k]:
            break
        noisy = ev.sound[k] and ev.db[k] > ref - 32.0 and (ev.hf[k] > 0.15 or ev.flatness[k] > 0.05)
        if noisy:
            last, gap = (k + 1 if step > 0 else k), 0
        else:
            gap += 1
            if gap > 4:  # 파열음 앞의 짧은 막힘은 건너뛴다
                break
        k += step
    return last


ONSET_S = 0.14  # 음표가 시작하고 이만큼은 첫 자음에서 모음으로 넘어가는 자리로 본다
DIP_DB, DIP_CUT_DB = 7.0, 5.0  # 다시 소리 낸 것으로 볼 골의 깊이. 유성이 끊긴 자리는 얕아도 된다
LATE_S = 0.12  # 음표의 끝에서 이보다 가까운 골은 다음 음절의 첫 자음이거나 소리가 잦아드는 자리다 (v0.7.7)
SIDE_DB = 15.0  # 골의 양쪽 크기가 이보다 다르면 한쪽은 노래가 아니라 숨이나 잔향이다 (v0.7.7)


def restarts(ev: Evidence, a: float, b: float) -> list[tuple[float, str]]:
    """[a, b)초(음표 하나) 안에서 같은 음을 다시 소리 낸 자리의 후보. 소리가 잠깐 꺼졌다 켜지거나 유성이 끊긴 곳. 음표는 나누지 않는다.

    골의 왼쪽은 이 음표(앞 후보가 있으면 그 뒤) 안에서만 잰다: 앞 음절이 컸다고 첫 자음을 골로 보지 않는다.
    유성이 이어진 골(ㄴ·ㅁ·ㄹ 등)은 소리가 작아지기 시작한 자리, 끊긴 골은 다시 커지는 자리가 새 음절의 시작이다."""
    first, k = ev.idx(a, b).start, ev.idx(a + ONSET_S, b - 0.06)
    if k.stop - k.start < 6:
        return []
    db, last = np.convolve(ev.db, np.ones(3) / 3, mode="same"), ev.idx(a, b - LATE_S).stop
    out = []
    i = k.start
    while i < k.stop:
        w = slice(max(0, i - 8), min(ev.n, i + 9))
        if db[i] == db[w].min():
            lo = max(first, i - 15)
            left, right = float(db[lo: i + 1].max()), float(db[i: i + 16].max())
            dip = min(left, right) - float(db[i])
            cut = not ev.voiced[max(0, i - 2): i + 3].all()
            if (dip >= DIP_DB or cut and dip >= DIP_CUT_DB) and abs(left - right) <= SIDE_DB and i <= last:
                up = i + int(np.argmax(np.diff(db[i: i + 12]))) + 1 if i + 12 < ev.n else i
                at = up
                if not cut:
                    at = i
                    while at > lo and db[at] < left - dip / 2:
                        at -= 1
                    at += 1
                out.append((ev.time(at), f"소리가 {dip:.0f}dB 꺼졌다 다시 커집니다" + (", 유성이 끊깁니다" if cut else "")))
                first = up
                i += 12
                continue
        i += 1
    return out
