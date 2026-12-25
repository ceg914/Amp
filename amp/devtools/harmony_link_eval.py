"""성부 연결 경고의 사건 단위 평가 (v0.7.4.5, 명세 2.3장). 앱 실행에는 쓰지 않는다.

기존 48개(harmony_eval)와 80개(harmony_track_eval)는 회귀·진단용이다. 여기 자료와 섞거나 평균을 합치지 않는다.

자료 (모두 합성. 사람이 부른 녹음의 정확도가 아니다)
- 한 사례에서 두 성부가 여러 번 만난다. 만날 때마다 엇갈릴지 되돌아갈지를 동전 던지기로 정하므로, 만난다는 사실만으로는 답을 알 수 없다
- 부르는 사람마다 공명 배율·비브라토·음량이 다르고(비슷한 두 사람이 나올 수도 있다), 사례의 절반 가까이는 성부마다 가사(모음)가 다르며, 셋 중 하나에는 짧은 울림을 넣는다
- 한 사람이 부른 음도 음마다 다르다: 비브라토는 음이 시작하고 0.1~0.25초 뒤에 자라고 폭이 음마다 크게 다르며, 음정 오차·음량·미끄러지는 시간도 음마다 다르다.
  (첫 판은 기존 80개처럼 사람마다 비브라토 폭이 늘 같았다. 그 폭만 재면 누가 누구인지 거의 다 맞는 자료라, 경고를 만들기 전 dev에서 알아채고 고쳤다. final은 그 뒤에 처음 만든다)
- 'dev'는 문턱을 정할 때 본다. 'final'은 씨앗·으뜸음·박자가 다르며 코드와 설정을 커밋한 뒤 한 번 돌린다. 결과를 보고 고치면 final은 dev로 돌리고 씨앗을 새로 만든다

채점 규칙 (dev를 처음 돌리기 전에 고정)
- 따라간 성부: 정답 성부의 높이에서 50센트 안에 추정 성부가 하나뿐일 때 그 성부
- 상태: 정답 성부 한 쌍(a, b)이 서로 60센트 넘게 떨어져 있고 서로 다른 추정 성부 (p, q)가 따라간 프레임. 같은 상태가 모두 0.1초를 넘어야 센다
- 정답 사건(쌍 뒤바뀜): 같은 두 추정 성부가 (p, q) → (q, p)로 뒤집힌 자리. 사이에 다른 성부가 잠깐 끼어도 마지막으로 두 성부가 함께 따라가던 때와 견준다.
  사건 시각 = 뒤집힌 상태가 시작한 프레임. 처음부터 끝까지 번호만 다르게 붙은 것은 사건이 아니다
- 다른 이동: 한쪽만 바뀌거나 셋째 성부로 넘어간 자리. 두 성부를 맞바꿔서는 고칠 수 없으므로 정답 사건에 넣지 않고 따로 센다
- 경고: 결과의 연결 경고(result.links의 항목) 하나. 대표 시각 = link['at'] (합쳤다 갈라진 자리는 갈라진 때)
- 대응: 같은 추정 성부 쌍이고 두 시각이 0.25초 이내일 때 일대일. 가까운 것부터 짝짓는다. 한 경고로 두 사건을 맞히지 못하고, 한 사건에 붙은 두 번째 경고는 오경고다
- 정상 구간: 정답 사건과 다른 이동의 [바뀌기 전 마지막 프레임 − 0.25초, 바뀐 프레임 + 0.25초]를 모두 뺀 시간. 분당 오경고 = 정상 구간에 대표 시각이 있는 오경고 / 정상 구간의 분
- 덮는 비율: 경고의 [시작, 끝]을 합친 시간 / 전체 시간
- 판정 대상은 목록에 나오는 연결 경고 전부('뒤바뀜 의심' + '연결 불확실')다. '뒤바뀜 의심'만 잰 값도 함께 적는다
- 목표: 정밀도 0.80 이상, 재현율 0.70 이상, 정상 구간 오경고 분당 1건 이하. 분석 방식마다 따로 판정한다. 사건이 없으면 산출 불가
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from amp.devtools import harmony_eval as H
from amp.devtools import harmony_track_eval as TE
from amp.devtools.synth import SR, VOWELS, envelope, formant_voice
from amp.engine.harmony import links as LK

FR = 100
TOL, SPLIT_CENTS, STABLE, MATCH_S = 50.0, 60.0, 10, 0.25
GOAL = {"precision": 0.80, "recall": 0.70, "false_per_min": 1.0}
SEED = {"dev": 745_100, "final": 7_450_900}
VARIANTS = {"dev": 4, "final": 8}
KINDS = ("이웃음 만남", "합류", "활강", "도약", "엇박", "세 성부", "네 성부", "잔여 반주", "30초 경계", "재진입",  # 두 성부가 만나는 자료
         "병행 3도", "병행 옥타브", "독창", "무음")  # 오경고를 보는 대조군
CONTROLS = KINDS[-4:]


@dataclass
class Case(H.Case):
    kind: str = ""
    plan: list = field(default_factory=list)  # 만들 때 정한 만남: [(초, 방식, 엇갈렸는가)]


def _count(kind: str, split: str) -> int:
    return 1 if kind == "무음" else max(2, VARIANTS[split] // 2) if kind in ("30초 경계", *CONTROLS) else VARIANTS[split]


def names(split: str, kinds=None) -> list[tuple[str, int]]:
    return [(k, v) for k in KINDS if not kinds or k in kinds for v in range(_count(k, split))]


def _lines(rng, n: int, how, first: int, gap: tuple[int, int], after: int = 0):
    """위아래로 떨어져 걷다가 여러 번 만나는 두 선 (음계 번호). [(만난 음 번호, 방식, 엇갈렸는가)]와 함께 준다."""
    hi, lo = [], []
    top = 0  # 지금 위에 있는 사람
    pos = (int(rng.integers(10, 13)), int(rng.integers(3, 6)))
    met = []
    until = first
    while len(hi) < n:
        if len(hi) < until:  # 떨어져 걷기
            pair = pos
            pos = (int(np.clip(pos[0] + rng.choice([-1, 1]), 10, 12)), int(np.clip(pos[1] + rng.choice([-1, 1]), 3, 5)))
            seq = [pair]
            flip = False
        else:
            way = how[int(rng.integers(0, len(how)))]
            flip = bool(rng.integers(0, 2))
            c = 7
            if way == "step":  # 이웃한 두 음. 엇갈리면 두 음을 맞바꾸고, 되돌아가면 한 번 더 부른다. 음높이만 보면 같다
                seq = [(9, 6), (c + 1, c)]
                tail = [(c + 1, c), (9, 6)]
            elif way == "merge":
                seq = [(9, 6)] + [(c + int(k % 2), c + int(k % 2)) for k in range(int(rng.integers(1, 3)))]
                tail = [(9, 6)]
            elif way == "glide":
                seq = [(10, 5)]
                tail = [(10, 5)] if flip else [(c + 1, c), (10, 5)]
            else:  # leap: 가까이 가지 않고 자리를 바꾸거나 제자리에서 다시 부른다
                seq = [(10, 5)]
                tail = [(11, 4)]
            k = len(hi) + len(seq)
            met.append((k, way, flip))
            for a, b in seq:
                hi.append(a if top == 0 else b)
                lo.append(b if top == 0 else a)
            if flip:
                top = 1 - top
            seq = tail
            until = k + len(tail) + int(rng.integers(*gap)) + after
            pos = (int(rng.integers(10, 12)), int(rng.integers(4, 6)))
        for a, b in seq:
            hi.append(a if top == 0 else b)
            lo.append(b if top == 0 else a)
    return hi[:n], lo[:n], [m for m in met if m[0] < n - 1]


@dataclass
class Singer:
    size: float  # 공명 주파수 배율
    vib: float  # 비브라토 폭의 가운데 값, 센트
    rate: float
    glide: float  # 이음의 가운데 길이, 초
    drift: float  # 음정 오차, 센트


def _sing(mel, vowels, dur: float, rng, who: Singer, db: float):
    """(소리, 프레임 f0, 정답 음표)."""
    m = []
    for i, (a, b, p) in enumerate(mel):  # 음을 바꾸는 때가 사람마다 조금씩 다르다
        m.append((a if i == 0 or m[-1][1] < a - 1e-9 else m[-1][1], round(b + float(np.clip(rng.normal(0, 0.014), -0.035, 0.035)), 3), p))
    t = np.arange(int(dur * SR)) / SR
    midi, amp = np.full(len(t), np.nan), np.zeros(len(t))
    tune = [p + float(rng.normal(0, who.drift)) / 100 for _a, _b, p in m]
    for (a, b, _p), q in zip(m, tune):
        k = (t >= a) & (t < b)
        x = t[k] - a
        grown = np.clip((x - float(rng.uniform(0.1, 0.25))) / 0.15, 0, 1)
        depth = who.vib * float(np.exp(rng.normal(0, 0.45)))
        wave = np.sin(2 * np.pi * who.rate * float(rng.uniform(0.93, 1.07)) * x + float(rng.uniform(0, 2 * np.pi)))
        midi[k] = q + depth / 100 * grown * wave + float(rng.normal(0, 6)) / 100 * x / max(b - a, 0.1)
        amp[k] = 10 ** (float(rng.normal(0, 1.5)) / 20)
    for (_a0, b0, _p0), (a1, b1, _p1) in zip(m, m[1:]):
        if a1 - b0 < 1e-6:
            g = min(who.glide * float(np.exp(rng.normal(0, 0.4))), 0.8 * (b1 - a1), 0.35)
            k = np.flatnonzero((t >= b0 - g / 2) & (t < b0 + g / 2))
            if len(k) > 2:
                r = 0.5 - 0.5 * np.cos(np.pi * np.linspace(0, 1, len(k)))
                midi[k] = midi[k[0]] * (1 - r) + midi[k[-1]] * r
                amp[k] = (amp[k[0]] * (1 - r) + amp[k[-1]] * r) * (1 - float(rng.uniform(0, 0.4)) * np.sin(np.pi * np.linspace(0, 1, len(k))))
    f0 = np.where(np.isfinite(midi), 440 * 2 ** ((np.nan_to_num(midi) - 69) / 12), 0.0)
    seed = int(rng.integers(0, 1 << 30))
    x = np.zeros(len(t))
    for v in sorted(set(vowels)):
        w = np.zeros(len(t))
        for i, (a, b, _p) in enumerate(m):
            if vowels[i] == v:
                lo = -1.0 if i == 0 else (m[i - 1][1] + a) / 2
                hi = dur + 1 if i == len(m) - 1 else (b + m[i + 1][0]) / 2
                w += np.clip((t - lo) / 0.03 + 0.5, 0, 1) * np.clip((hi - t) / 0.03 + 0.5, 0, 1)
        y = formant_voice(f0, SR, seed=seed, vowel=tuple(F * who.size for F in VOWELS[v]))
        x += np.clip(w, 0, 1) * y / (np.sqrt(np.mean(y[f0 > 0] ** 2)) + 1e-12)
    groups = [[m[0]]]  # 붙은 음은 한 숨으로 부른다
    for q in m[1:]:
        if q[0] - groups[-1][-1][1] > 1e-6:
            groups.append([q])
        else:
            groups[-1].append(q)
    env = envelope([(g[0][0], g[-1][1], 0) for g in groups], dur, SR, 0.03, 0.05)
    idx = np.clip((np.arange(1 + int(dur * FR)) * SR / FR).astype(int), 0, len(f0) - 1)
    f = np.where((f0[idx] > 0) & (env[idx] > 0.05), f0[idx], np.nan)
    notes = []
    for a, b, p in m:  # 틈 없이 이어진 같은 높이는 한 음표다
        if notes and notes[-1][2] == p and a - notes[-1][1] < 1e-6:
            notes[-1] = (notes[-1][0], b, p)
        else:
            notes.append((a, b, p))
    return 0.1 * x * amp * env * 10 ** (db / 20), f, notes


def _echo(y: np.ndarray, rng) -> np.ndarray:
    from scipy.signal import fftconvolve

    rt = float(rng.uniform(0.3, 0.7))
    t = np.arange(int(rt * SR)) / SR
    ir = rng.standard_normal(len(t)) * 10 ** (-3 * t / rt)
    ir[: int(0.012 * SR)] = 0
    wet = fftconvolve(y, ir)[: len(y)]
    return y + wet * np.sqrt(np.mean(y**2) / (np.mean(wet**2) + 1e-20)) * 10 ** (float(rng.uniform(-20, -13)) / 20)


def make(kind: str, split: str, variant: int) -> Case:
    rng = np.random.default_rng([SEED[split], KINDS.index(kind), variant])
    dur = 34.0 if kind == "30초 경계" else 12.0
    root = int(rng.integers(53, 58) if split == "dev" else rng.integers(54, 61))
    lo_s, hi_s = (0.34, 0.72) if split == "dev" else (0.32, 0.8)
    rhythm = lambda: H._rhythm(rng, 0.3, dur - 0.3, lo_s, hi_s)
    spans = rhythm()
    n = len(spans)
    vowels = lambda k: [int(x) for x in rng.integers(0, len(VOWELS), k)]
    words = vowels(n)
    own_words = bool(rng.random() < 0.45)  # 성부마다 다른 가사
    glide = (0.04, 0.12)
    parts: list[tuple[list, list, float]] = []
    noise, plan, max_voices = None, [], 4
    level = lambda: float(rng.uniform(-4, 0))

    def add(degs, sp=None, db=None, vow=None):
        sp = spans if sp is None else sp
        parts.append(([(a, b, H._deg(root, d)) for (a, b), d in zip(sp, degs) if d is not None],
                      [v for v, d in zip(vow or (vowels(len(sp)) if own_words else words), degs) if d is not None], level() if db is None else db))

    def pair(how, first: int = 2, gap=(2, 4)):
        a, b, met = _lines(rng, n, how, first, gap)
        plan.extend((round(spans[k][0], 3), way, flip) for k, way, flip in met)
        return a, b

    if kind in ("이웃음 만남", "합류", "도약", "잔여 반주"):
        a, b = pair({"이웃음 만남": ["step"], "합류": ["merge"], "도약": ["leap"], "잔여 반주": ["step", "merge"]}[kind])
        add(a), add(b)
        if kind == "잔여 반주":
            noise = H._residue(dur, rng, float(rng.uniform(-24, -17)))
    elif kind == "활강":
        a, b = pair(["glide"])
        glide = (0.18, 0.28)
        add(a), add(b)
    elif kind == "30초 경계":
        first = max(2, int(np.argmin([abs(s - 30.0) for s, _e in spans])) - 2)
        a, b = pair(["step", "merge"], first, (2, 4))
        add(a), add(b)
    elif kind == "세 성부":
        a, b = pair(["step", "merge", "leap"])
        add(a), add(b), add([d - 6 for d in TE._walk(rng, n, 3, 6)])
    elif kind == "네 성부":
        a, b = pair(["step", "merge"], 2, (4, 7))
        add([d - 3 for d in a]), add([d - 3 for d in b]), add(TE._walk(rng, n, 11, 13)), add([d - 8 for d in TE._walk(rng, n, 2, 5)])
        max_voices = 5
    elif kind == "엇박":  # 저마다 다른 박자로 같은 음역을 돌아다닌다. 만남을 따로 정하지 않는다
        for lo, hi in ((4, 11), (3, 10)):
            sp = rhythm()
            add(TE._walk(rng, len(sp), lo, hi), sp, vow=vowels(len(sp)))
    elif kind == "재진입":  # 두 성부가 함께 쉬었다가 들어온다. 절반은 자리를 바꿔 들어온다
        a, b, met = _lines(rng, n, ["leap"], 3, (2, 4))
        for k, _w, flip in met:
            a[k] = b[k] = None
            plan.append((round(spans[k][0], 3), "rest", flip))
        add(a), add(b)
    elif kind == "병행 3도":
        d = TE._walk(rng, n, 4, 10)
        add(d), add([x + 2 for x in d])
    elif kind == "병행 옥타브":
        d = TE._walk(rng, n, 2, 7)
        add(d, db=0.0), add([x + 7 for x in d], db=float(rng.uniform(-6, 0)))
    elif kind == "독창":
        add(TE._walk(rng, n, 1, 10), db=0.0)
    elif kind == "무음":
        noise = 0.002 * rng.standard_normal(int(dur * SR))
    y = np.zeros(int(dur * SR))
    refs, notes = [], []
    for m, v, db in parts:
        who = Singer(float(rng.uniform(0.88, 1.14)), float(rng.uniform(4, 45)), float(rng.uniform(4.6, 6.6)), float(rng.uniform(*glide)), float(rng.uniform(5, 18)))
        x, f, nn = _sing(m, v, dur, rng, who, db)
        y += x
        refs.append(f)
        notes.append(nn)
    if noise is not None:
        y = y + noise
    if parts and rng.random() < 1 / 3:
        y = _echo(y, rng)
    if parts:
        y = 0.5 * y / (np.abs(y).max() + 1e-12)
    return Case(f"{kind} {variant + 1}", split, y.astype(np.float32), refs, notes, (), max_voices, kind=kind, plan=plan)


def cases(split: str = "dev", kinds=None) -> list[Case]:
    return [make(k, split, v) for k, v in names(split, kinds)]


def digest(c: Case) -> dict:
    """자료가 겹치는지 볼 값: 소리와 선율의 해시."""
    tune = [[(round(a, 3), round(b, 3), p) for a, b, p in nn] for nn in c.notes]
    return {"name": f"{c.split}/{c.name}", "audio": hashlib.sha256(c.y.tobytes()).hexdigest(), "notes": hashlib.sha256(repr(tune).encode()).hexdigest() if tune else ""}


def lines(c: Case) -> set:
    """성부마다의 선율 (음높이 차이와 0.1초 단위 길이). 조옮김한 같은 선율도 같게 본다. 5음보다 짧으면 우연히 같을 수 있어 뺀다."""
    return {tuple((q[2] - p[2], round(p[1] - p[0], 1)) for p, q in zip(nn, nn[1:])) for nn in c.notes if len(nn) >= 5}


def overlaps(groups: dict[str, list[Case]]) -> list[dict]:
    """자료 묶음끼리 겹치는 것: 같은 소리, 같은 음표, 같은 선율."""
    d = {k: [(digest(c), lines(c)) for c in v] for k, v in groups.items()}
    out = []
    names_ = list(d)
    for i, a in enumerate(names_):
        for b in names_[i + 1:]:
            hit = {k: len({x[k] for x, _l in d[a]} & {x[k] for x, _l in d[b]} - {""}) for k in ("audio", "notes")}
            out.append({"a": a, "b": b, "cases": [len(d[a]), len(d[b])], **hit, "lines": len({z for _x, l in d[a] for z in l} & {z for _x, l in d[b] for z in l})})
    return out


# --- 정답 사건 ---------------------------------------------------------------------------


def _owners(refs, est, T: int):
    refs, est = [H._pad(r, T) for r in refs], [H._pad(v, T) for v in est]
    own = np.full((len(refs), T), -1)
    for i, r in enumerate(refs):
        m = np.zeros((len(est), T), bool)
        for j, v in enumerate(est):
            with np.errstate(invalid="ignore"):
                m[j] = np.abs(H._cents(v, r)) <= TOL
        one = m.sum(axis=0) == 1
        own[i, one] = m[:, one].argmax(axis=0)
    return refs, own


def events(refs, est, T: int | None = None) -> tuple[list[dict], list[dict]]:
    """(쌍 뒤바뀜, 다른 이동). 항목: {refs, est, before, at} — before: 바뀌기 전 마지막 프레임, at: 바뀐 상태가 시작한 프레임."""
    T = max((len(x) for x in (*refs, *est)), default=0) if T is None else T
    refs, own = _owners(refs, est, T)
    swaps, moves = [], []
    for a in range(len(refs)):
        for b in range(a + 1, len(refs)):
            with np.errstate(invalid="ignore"):
                ok = (np.abs(H._cents(refs[a], refs[b])) > SPLIT_CENTS) & (own[a] >= 0) & (own[b] >= 0) & (own[a] != own[b])
            groups: list[list] = []  # [상태, 첫 프레임, 마지막 프레임, 프레임 수]
            for t in np.flatnonzero(ok):
                s = (int(own[a][t]), int(own[b][t]))
                if groups and groups[-1][0] == s:
                    groups[-1][2], groups[-1][3] = int(t), groups[-1][3] + 1
                else:
                    groups.append([s, int(t), int(t), 1])
            last: dict[tuple, tuple] = {}  # 추정 성부 두 개 → (마지막 상태, 마지막 프레임)
            prev = None
            for s, t0, t1, count in groups:
                if count < STABLE:
                    continue
                key = tuple(sorted(s))
                if key in last and last[key][0] != s:
                    swaps.append({"refs": (a, b), "est": key, "before": last[key][1], "at": t0})
                elif prev is not None and prev[0] != s:
                    moves.append({"refs": (a, b), "est": key, "before": prev[1], "at": t0})
                last[key] = (s, t1)
                prev = (s, t1)
    return sorted(swaps, key=lambda e: e["at"]), sorted(moves, key=lambda e: e["at"])


# --- 채점 ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Warn:
    at: float  # 대표 시각 (초)
    start: float
    end: float
    pair: tuple[int, int]  # 추정 성부 번호, 작은 것부터
    sure: bool = True  # True '뒤바뀜 의심', False '연결 불확실'


def warnings_of(result) -> list[Warn]:
    """결과의 연결 경고(result.links). 성부 id를 번호로 바꾼다. 연결을 검사하지 않은 결과면 원래 항목 가운데 성부 쌍이 있는 것을 쓴다 (0.7.4.4까지의 경고)."""
    index = {v.voice_id: i for i, v in enumerate(result.voices)}
    out = []
    for it in LK.of(result) if result.links is not None else result.items:
        if it["kind"] not in ("crossing", "ambiguous"):
            continue
        k = it.get("link") or {"at": (it["start"] + it["end"]) / 2, "state": "suspect" if it["kind"] == "crossing" else "unsure"}
        if all(x in index for x in it["voice_ids"]) and len(it["voice_ids"]) == 2:
            out.append(Warn(float(k["at"]), float(it["start"]), float(it["end"]), tuple(sorted(index[x] for x in it["voice_ids"])), k["state"] == "suspect"))
    return out


def pair_up(truth: list[dict], warns: list[Warn]) -> list[tuple[int, int]]:
    """(사건 번호, 경고 번호) 일대일. 같은 성부 쌍이고 0.25초 이내인 것을 가까운 것부터."""
    near = sorted((abs(e["at"] / FR - w.at), i, j) for i, e in enumerate(truth) for j, w in enumerate(warns)
                  if e["est"] == w.pair and abs(e["at"] / FR - w.at) <= MATCH_S + 1e-9)
    left, right, out = set(), set(), []
    for _d, i, j in near:
        if i not in left and j not in right:
            left.add(i)
            right.add(j)
            out.append((i, j))
    return sorted(out)


def score(refs, est, warns: list[Warn], T: int) -> dict:
    """한 사례의 건수. sure_*는 '뒤바뀜 의심'만 센 값."""
    truth, moves = events(refs, est, T)
    busy = np.zeros(T, bool)
    for e in (*truth, *moves):
        busy[max(0, e["before"] - int(MATCH_S * FR)):e["at"] + int(MATCH_S * FR) + 1] = True
    covered = np.zeros(T, bool)
    for w in warns:
        covered[max(0, int(round(w.start * FR))):max(int(round(w.start * FR)) + 1, int(round(w.end * FR)))] = True
    out = {"truth": len(truth), "moves": len(moves), "normal_s": float((~busy).sum()) / FR, "dur_s": T / FR, "covered_s": float(covered.sum()) / FR}
    for tag, ws in (("", warns), ("sure_", [w for w in warns if w.sure])):
        got = pair_up(truth, ws)
        hit = {j for _i, j in got}
        wrong = [w for j, w in enumerate(ws) if j not in hit]
        calm = [w for w in wrong if not busy[min(T - 1, max(0, int(round(w.at * FR))))]]
        out |= {f"{tag}tp": len(got), f"{tag}fp": len(wrong), f"{tag}fn": len(truth) - len(got), f"{tag}calm_fp": len(calm),
                f"{tag}move_fp": sum(any(m["est"] == w.pair and abs(m["at"] / FR - w.at) <= MATCH_S for m in moves) for w in wrong)}
        if not tag:
            left = {i for i, _j in got}
            out["missed"] = [{"at": round(e["at"] / FR, 2), "after": round((e["at"] - e["before"]) / FR, 2), "est": list(e["est"])} for i, e in enumerate(truth) if i not in left]
            out["wrong"] = [{"at": round(w.at, 2), "pair": list(w.pair), "sure": w.sure} for w in wrong]
    return out


def aggregate(rows: list[dict]) -> dict:
    s = lambda k: sum(r[k] for r in rows)
    ratio = lambda a, b: round(a / b, 3) if b else None
    out = {"cases": len(rows), "truth": s("truth"), "moves": s("moves"), "normal_min": round(s("normal_s") / 60, 2), "covered": ratio(s("covered_s"), s("dur_s"))}
    for t in ("", "sure_"):
        tp, fp, fn = s(t + "tp"), s(t + "fp"), s(t + "fn")
        out |= {t + "tp": tp, t + "fp": fp, t + "fn": fn, t + "move_fp": s(t + "move_fp"), t + "precision": ratio(tp, tp + fp), t + "recall": ratio(tp, tp + fn),
                t + "f1": ratio(2 * tp, 2 * tp + fp + fn) if tp + fn else None, t + "false_per_min": ratio(60 * s(t + "calm_fp"), s("normal_s"))}
    return out


def verdict(a: dict) -> str:
    """목표에 닿았는가. 사건이 없으면 '산출 불가'."""
    if not a["truth"]:
        return "산출 불가 (정답 사건 없음)"
    ok = {"정밀도": (a["precision"] or 0) >= GOAL["precision"], "재현율": (a["recall"] or 0) >= GOAL["recall"],
          "분당 오경고": a["false_per_min"] is not None and a["false_per_min"] <= GOAL["false_per_min"]}
    return "달성" if all(ok.values()) else "미달성 (" + ", ".join(k for k, v in ok.items() if not v) + ")"


# --- 단계별 누락 (명세 2.1장) -----------------------------------------------------------------

STAGES = ("정답 사건", "후보 생성", "문턱값", "중복 병합", "성부 ID·시각 변환", "저장·재열기", "검토 목록·피아노 롤", "평가기 일대일 대응")


def stages(result, refs, y: np.ndarray, T: int) -> dict:
    """정답 사건마다 같은 성부 쌍의 경고가 어느 단계까지 0.25초 안에 남아 있었는가. 앞 단계에서 빠진 사건은 뒤 단계에서도 빠진 것이다."""
    from amp.engine.dsp.pitch import to_pitch_sr
    from amp.engine.harmony import review as HREV
    from amp.engine.harmony import state as ST
    from amp.engine.harmony import tracking as TR
    from amp.project import harmony_io as HIO

    est = [v.f0_hz for v in result.voices]
    truth, _moves = events(refs, est, T)
    out = dict.fromkeys(STAGES, 0) | {"정답 사건": len(truth)}
    if not truth:
        return out
    near = lambda marks: {i for i, e in enumerate(truth) if any(p == e["est"] and abs(e["at"] / FR - t) <= MATCH_S + 1e-9 for t, p in marks)}
    C = TR._cents(np.array(est, dtype=np.float64))
    found = LK.candidates(C, to_pitch_sr(np.asarray(y, dtype=np.float32), SR))
    ruled = LK.decide(C, found)
    checked = LK.attach(result, LK.find_items(result, y, SR))
    state = ST.HarmonyState().with_region(ST.region_from_result("region_001", checked))
    files = dict(HIO.to_members(state))
    again = HIO.from_reader(files.__getitem__, [], ["region_001"])
    region = again.regions[0]
    order = {v.voice_id: i for i, v in enumerate(region.voices)}
    rows = HREV.link_rows(region)
    listed = {it.key for it, _s in HREV.items(again)}
    pair = lambda x: tuple(sorted((order[x.a], order[x.b])))
    got = [near([(x[0] / FR, tuple(sorted((x[3], x[4])))) for x in found]), near([(x.at / FR, tuple(sorted((x.a, x.b)))) for x in ruled]),
           near([(x.at / FR, tuple(sorted((x.a, x.b)))) for x in LK.merge(ruled)]), near([(w.at, w.pair) for w in warnings_of(checked)]),
           near([(x.at, pair(x)) for x in rows]), near([(x.at, pair(x)) for x in rows if x.key in listed]), {i for i, _j in pair_up(truth, warnings_of(checked))}]
    left = set(range(len(truth)))
    for name, hit in zip(STAGES[1:], got, strict=True):
        left &= hit
        out[name] = len(left)
    return out


# --- 실행 ------------------------------------------------------------------------------


def run_case(columns: list[str], kind: str, split: str, variant: int, known: bool = False, staged: bool = False) -> list[dict]:
    """한 사례를 앱과 같은 함수로 분석하고 채점한다. columns는 harmony_combine의 열 (A~F 또는 그 이름). 열마다 한 줄."""
    c = make(kind, split, variant)
    return [_run(x, c, known, staged) for x in columns]


def _run(column: str, c: Case, known: bool, staged: bool) -> dict:
    from amp.devtools import harmony_combine as X
    from amp.devtools import harmony_track_eval as TE

    T = max((len(r) for r in c.refs), default=int(round(len(c.y) / SR * FR)))
    before = X.analyze(column, c.y, SR, c.max_voices, max(1, len(c.refs)) if known else None)
    result = LK.attach(before, LK.find_items(before, c.y, SR))
    row = {"case": c.name, "kind": c.kind, "column": X.COLUMNS.get(column, column), "voices": len(before.voices), "refs": len(c.refs)}
    row |= score(c.refs, [v.f0_hz for v in before.voices], warnings_of(result), T)
    row["old"] = {k: v for k, v in score(c.refs, [v.f0_hz for v in before.voices], warnings_of(before), T).items() if k in ("tp", "fp", "fn")}
    row["pitch"] = TE.octave_and_pitch(before, c)
    if staged:
        row["stages"] = stages(before, c.refs, c.y, T)
    return row


def table(rows: list[dict]) -> str:
    """종류마다 한 줄, 끝에 모두 합친 줄."""
    f = lambda x: "산출 불가" if x is None else f"{x:.3f}" if isinstance(x, float) else str(x)
    lines = ["| 종류 | 사례 | 정답 사건 | 다른 이동 | TP | FP | FN | 정밀도 | 재현율 | F1 | 정상 구간(분) | 분당 오경고 | 덮는 비율 |", "|" + "---|" * 13]
    for k in [*[k for k in KINDS if any(r["kind"] == k for r in rows)], None]:
        a = aggregate([r for r in rows if k is None or r["kind"] == k])
        lines.append("| " + " | ".join([k or "**모두**", *(f(a[x]) for x in ("cases", "truth", "moves", "tp", "fp", "fn", "precision", "recall", "f1", "normal_min", "false_per_min", "covered"))]) + " |")
    a = aggregate(rows)
    lines += ["", f"'뒤바뀜 의심'만: TP {a['sure_tp']} FP {a['sure_fp']} FN {a['sure_fn']}, 정밀도 {f(a['sure_precision'])}, 재현율 {f(a['sure_recall'])}, F1 {f(a['sure_f1'])}, "
              f"분당 오경고 {f(a['sure_false_per_min'])}", f"0.7.4.4의 경고로 잰 값: TP {sum(r['old']['tp'] for r in rows)} FP {sum(r['old']['fp'] for r in rows)} FN {sum(r['old']['fn'] for r in rows)}",
              f"목표 판정: {verdict(a)}"]
    if rows and "stages" in rows[0]:
        lines += ["", "| 단계 | 남은 사건 | 이 단계에서 빠짐 |", "|---|---|---|"]
        n = [sum(r["stages"][s] for r in rows) for s in STAGES]
        lines += [f"| {s} | {v} | {'' if i == 0 else n[i - 1] - v} |" for i, (s, v) in enumerate(zip(STAGES, n, strict=True))]
    return "\n".join(lines)


def main(argv=None) -> int:
    import argparse
    import json
    import os
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    from pathlib import Path

    from amp.devtools import harmony_combine as X

    p = argparse.ArgumentParser(description="성부 연결 경고의 사건 단위 합성 평가")
    p.add_argument("split", choices=tuple(SEED))
    p.add_argument("--column", action="append", default=[], help="harmony_combine의 열: A~F 또는 harmonic_v2·harmonic_v3·m0tet·m0tet+octave·m0tet+paths·m0tet+paths+octave")
    p.add_argument("--kind", action="append", choices=KINDS)
    p.add_argument("--known-count", action="store_true", help="정답 성부 수를 알려 준다")
    p.add_argument("--stages", action="store_true", help="정답 사건이 어느 단계에서 빠졌는지도 센다")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--out", help="사례별 결과(JSON)를 쓸 파일")
    ns = p.parse_args(argv)
    if ns.jobs > 1:
        os.environ["OMP_NUM_THREADS"] = "1"
    columns = [X.COLUMNS.get(c, c) for c in ns.column or ["harmonic_v2"]]
    with ProcessPoolExecutor(ns.jobs, mp_context=get_context("spawn")) as ex:
        kept = [r for f in [ex.submit(run_case, columns, k, ns.split, v, ns.known_count, ns.stages) for k, v in names(ns.split, ns.kind)] for r in f.result()]
    for col in columns:
        print(f"\n### {X.LETTER[col]} {col} · {ns.split} · 성부 수 {'알려 줌' if ns.known_count else '자동'}\n\n{table([r for r in kept if r['column'] == col])}", flush=True)
    if len(columns) > 1:
        print("\n### 열끼리 비교\n\n" + X.compare([{**r["pitch"], "case": r["case"], "column": r["column"], "truth": r["truth"]} for r in kept]), flush=True)
    if ns.out:
        Path(ns.out).write_text(json.dumps({"split": ns.split, "seed": SEED[ns.split], "known_count": ns.known_count, "goal": GOAL, **X.provenance(columns), "cases": kept}, ensure_ascii=False, indent=1),
                                encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
