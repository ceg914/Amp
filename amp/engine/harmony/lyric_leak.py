"""성부 사이의 누설 판정 (v0.8.0). Qt·모델 비의존, numpy만 쓴다.

분리한 성부의 인식 결과에 다른 성부가 부른 말이 새어 들었는지 줄마다 판정한다. 글자가 같다는 것만으로는 누설로 보지 않는다: 화음과 동음은 같은 가사를
함께 부른다. 같은 때에 같은 말이 있고, 그 말을 이 성부가 불렀다는 소리의 근거가 없을 때만 누설로 의심한다.
- 함께 부른 가사: 같은 때에 같은 말이고, 이 성부에 자기 음과 크기가 있다
- 누설 의심: 같은 때에 같은 말인데, 이 성부의 소리가 훨씬 작고 자기 음이 없거나 상대의 음을 그대로 따라간다
- 이 성부의 가사: 누설 의심의 반대쪽. 이 성부가 부르고 상대가 그 소리를 받은 것으로 보인다
- 다른 가사: 같은 때에 상대가 부른 말과 다르다. 같은 말이 다른 때에 있으면 되풀이로 적는다
- 판단 보류: 근거가 갈리거나, 견줄 성부의 소리나 인식 결과가 없다

두 성부에 가사를 넣어 두었으면 그것이 가장 뚜렷한 근거다 (v0.8.2). 이 성부에 넣어 둔 가사와는 맞지 않고 상대에게 넣어 둔 가사와 맞으면, 이 성부에 자기 음이 있어도 누설로 의심한다.
넣어 둔 가사가 없으면 소리로만 판정한다. 한 사람의 목소리가 두 성부에 똑같이 들어온 때에는 글자도 소리도 양쪽이 같아 누구의 것인지 정할 수 없다. 그런 줄은 보류로 남긴다.

여기서는 판정과 근거만 만든다. 글자를 옮기거나 지우지 않는다. 문턱은 개발 자료에서 정했다 (docs/eval_v080/leaks.md, docs/eval_v085/leaks.md).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

import numpy as np

from amp.engine.harmony import voice_evidence as VE
from amp.lyrics import draft as DR
from amp.lyrics import guard as GD

VERSION = 2
LEAK, OWN, TOGETHER, OTHER, HOLD = "leak", "own", "together", "other", "hold"
LABELS = {LEAK: "누설 의심", OWN: "이 성부의 가사", TOGETHER: "함께 부른 가사", OTHER: "다른 가사", HOLD: "판단 보류"}

NEAR_S = 0.6  # 같은 말로 볼 두 시각의 차이. 화음이라도 성부마다 조금 앞뒤로 부르고, 인식한 시각도 흔들린다
SAME = 0.6  # 이 줄의 글자 가운데 상대가 같은 때에 부른 글자의 비율이 이만큼이면 같은 말로 본다
PART_S = 5.0  # 넣어 둔 가사가 다루는 때를 이만큼 넘어선 줄은 그 가사로 판정하지 않는다
FAR = 0.35  # 이보다 적으면 다른 말로 본다. 그 사이는 갈린 것이다
MIN_CHARS = 3  # 이보다 짧은 줄은 우연히 같을 수 있다
QUIET_DB = 6.0  # 상대보다 이만큼 작아야 샌 소리로 의심한다
FAINT_DB = 12.0
COPY = 0.75  # 두 파형의 짧은 조각이 이만큼 닮으면 한쪽이 다른 쪽에서 온 것으로 본다. 두 사람이 같은 음을 불러도 이보다 낮다
PARTIALS = (0.0, 1.0, -1.0, 1.585, -1.585, 2.0, -2.0)  # 옥타브로 잰 배음 관계. 한 목소리의 배음을 두 슬롯이 나눠 가지면 음이 이렇게 갈린다
KNOWN = 0.5  # 넣어 둔 가사와 이만큼 맞고
AHEAD = 0.3  # 자기 가사와 맞는 비율보다 이만큼 높으면 그 가사의 것으로 본다. 개발 자료의 정상 줄에서는 0.29가 가장 컸다
ENOUGH = 5  # 넣어 둔 가사와 견줄 글자 수의 아래쪽 한계
ONE_VOICE = 0.15  # 서로 다른 음이 함께 있는 때가 이보다 적으면 한 목소리가 두 성부에 들어왔거나 동음이다
FOLLOW = 0.8  # 두 음이 거의 늘 같은 높이다. 유니즌도 그렇기 때문에 이것만으로는 의심하지 않는다


@dataclass(frozen=True)
class Heard:
    """한 성부가 한 구간에서 부른 말. 글자마다 [시작, 끝]과 읽기."""

    voice_id: str
    name: str
    chars: tuple[tuple[str, float, float], ...]
    lines: tuple[tuple[str, float, float, str], ...]  # (줄 id, 시작, 끝, 글)
    digest: str
    source: str  # "draft" 또는 "work" (직접 넣은 가사)


@dataclass(frozen=True)
class Pair:
    """줄 하나와 상대 성부 하나를 견준 근거."""

    other: str  # 상대 성부 id
    other_name: str
    same: float  # 같은 때에 같은 말인 글자의 비율
    elsewhere: float  # 다른 때에 같은 말인 글자의 비율
    gap_db: float | None  # 이 성부 − 상대 (소리 난 때의 중앙값). 음수면 이 성부가 작다
    own: float | None  # 이 성부에 음이 있는 시간의 비율
    follow: float | None  # 두 성부에 모두 음이 있는 때 가운데 음이 같은 비율 (±60센트)
    copy: float | None  # 두 파형의 짧은 조각 상관의 중앙값 (0~1). 1이면 한쪽이 다른 쪽의 복사다
    apart: float | None = None  # 어느 한쪽이라도 음이 있는 때 가운데, 두 성부에 서로 다른 음이 함께 있는 비율. 옥타브·5도로만 갈린 것은 한 목소리로 본다 (v0.8.2)
    known: float | None = None  # 상대 성부의 작업본에 넣어 둔 가사와 이어서 맞는 글자의 비율. 넣어 둔 가사가 없으면 None (v0.8.2)


@dataclass(frozen=True)
class Verdict:
    line: str
    voice_id: str
    start: float
    end: float
    text: str
    kind: str
    why: str
    other: str = ""
    pairs: tuple[Pair, ...] = field(default=())
    mine: float | None = None  # 이 성부의 작업본에 넣어 둔 가사와 이어서 맞는 글자의 비율

    @property
    def label(self) -> str:
        return LABELS[self.kind]

    def to_dict(self) -> dict:
        return asdict(self)


# --- 부른 말 ---------------------------------------------------------------------------------


def heard(voice_id: str, name: str, state, items=(), source: str = "draft") -> Heard:
    """가사 상태 → 글자와 시각. 음절 시각이 없으면 그 단어의 [시작, 끝]을 그대로 둔다 (나누어 지어내지 않는다)."""
    word = {i: it for it in items for i in it.get("ids", ())}
    chars, lines = [], []
    for ln in state.text.lines:
        got = []
        for s in ln.syllables:
            t, it = state.alignment.timing(s.id), word.get(s.id)
            a, b = (t.start, t.end) if t.aligned else (it["start"], it["end"]) if it and it.get("start") is not None else (None, None)
            p = state.pronunciation.get(s.id)
            key = GD.letters((p.text if p is not None else "") or s.text)
            if a is not None and key:
                got += [(c, float(a), float(b)) for c in key]
        if got:
            chars += got
            lines.append((ln.id, min(x[1] for x in got), max(x[2] for x in got), ln.text))
    chars.sort(key=lambda x: x[1])
    mark = hashlib.sha256(json.dumps([chars, lines], ensure_ascii=False).encode()).hexdigest()[:16]
    return Heard(voice_id, name, tuple(chars), tuple(lines), mark, source)


def of_draft(d: DR.Draft) -> Heard:
    return heard(d.voice_id, d.voice_name, d.lyrics, d.items)


def overlap(xs, ys, near: float = NEAR_S) -> float:
    """xs의 글자 가운데, 순서를 지키며 near 안의 같은 때에 ys에도 있는 글자의 비율."""
    if not xs:
        return 0.0
    row = [0] * (len(ys) + 1)
    for c, a, b in xs:
        prev = 0
        for j, (d, p, q) in enumerate(ys, 1):
            keep = row[j]
            row[j] = prev + 1 if c == d and p <= b + near and a <= q + near else max(row[j], row[j - 1])
            prev = keep
    return row[-1] / len(xs)


def entered(state, a: float | None = None, b: float | None = None) -> str:
    """작업본에 넣어 둔 가사의 읽기. [a, b]를 주면, 시각이 있는 가사가 그때를 아예 다루지 않을 때 빈 글을 준다 (가사를 일부만 넣은 성부)."""
    at = [t for i in state.text.index if (t := state.alignment.timing(i)).aligned]
    if a is not None and at and (b < min(t.start for t in at) - PART_S or a > max(t.end for t in at) + PART_S):
        return ""
    pron = state.pronunciation
    return "".join(GD.letters((p.text if (p := pron.get(s.id)) is not None else "") or s.text) for s in state.text.syllables)


def within(chars: str, text: str) -> float:
    """text의 이어진 한 토막(글자 수의 1.5배)에 순서대로 들어 있는 글자의 비율. 때는 보지 않는다: 넣어 둔 가사의 시각은 아직 없거나 틀릴 수 있다."""
    if not chars or not text:
        return 0.0
    size = max(1, round(1.5 * len(chars)))
    starts = {*range(0, max(1, len(text) - size + 1), max(1, len(chars) // 4)), max(0, len(text) - size)}
    xs = [(c, 0.0, 0.0) for c in chars]
    return max(overlap(xs, [(c, 0.0, 0.0) for c in text[i:i + size]]) for i in starts)


# --- 소리의 근거 -----------------------------------------------------------------------------


def sound(ev: VE.Evidence, ou: VE.Evidence, y: np.ndarray, z: np.ndarray, sr: int, a: float, b: float) -> dict:
    """[a, b)에서 이 성부(ev, y)와 상대(ou, z)의 소리를 견준다. y와 z는 같은 0초(ev.zero)에서 시작한다."""
    k = ev.idx(a, b)
    on = ev.sound[k] | ou.sound[k]
    if not on.any():
        return {"gap_db": None, "own": None, "follow": None, "copy": None, "apart": None}
    mine, his = np.isfinite(ev.f0[k]), np.isfinite(ou.f0[k])
    both = mine & his
    with np.errstate(invalid="ignore", divide="ignore"):
        steps = np.log2(ev.f0[k] / ou.f0[k])
        same = np.abs(1200 * steps) < VE.SAME_CENTS
        split = np.abs(steps[:, None] - np.array(PARTIALS)).min(axis=1) * 1200 >= VE.SAME_CENTS
    any_ = mine | his
    gap = np.maximum(ev.db[k], ev.low) - np.maximum(ou.db[k], ev.low)
    return {"gap_db": round(float(np.median(gap[on])), 1), "own": round(float((mine & on).sum() / on.sum()), 3), "follow": round(float(same[both].mean()), 3) if both.sum() >= 5 else None, "copy": _copy(y, z, sr, a - ev.zero, b - ev.zero),
            "apart": round(float((both & split).sum() / any_.sum()), 3) if any_.sum() >= 5 else None}


def _copy(y: np.ndarray, z: np.ndarray, sr: int, a: float, b: float) -> float | None:
    """40ms 조각마다 두 파형의 상관을 ±5ms 안에서 찾은 것의 중앙값."""
    n, lag = round(0.04 * sr), round(0.005 * sr)
    out = []
    i, end = max(lag, round(a * sr)), min(len(y), len(z)) - lag
    while i + n <= min(end, round(b * sr)):
        p, q = y[i:i + n], z[i - lag:i + n + lag]
        e = float(np.dot(p, p))
        if e > 1e-7 * n:
            c = np.correlate(q, p, "valid")
            w = np.sqrt(np.maximum(np.convolve(q * q, np.ones(n), "valid"), 1e-12) * e)
            out.append(float(np.max(np.abs(c) / w)))
        i += n * 2
    return round(float(np.median(out)), 3) if len(out) >= 3 else None


# --- 판정 ------------------------------------------------------------------------------------


def by_words(chars: int, pairs, mine: float | None) -> tuple[str, str, str] | None:
    """두 성부에 넣어 둔 가사만으로 누설이 뚜렷한가. 아니면 None."""
    told = max((x for x in pairs if x.known is not None), key=lambda x: x.known, default=None)
    if told is None or mine is None or chars < ENOUGH or told.known < KNOWN or told.known - mine < AHEAD:
        return None
    tell = _tell(told)
    return LEAK, f"'{told.other_name}'에 넣어 둔 가사와 {100 * told.known:.0f}% 맞고, 이 성부에 넣어 둔 가사와는 {100 * mine:.0f}%만 맞습니다" + (f". {tell}" if tell else ""), told.other


def decide(chars: int, pairs: tuple[Pair, ...], missing: tuple[str, ...] = (), mine: float | None = None) -> tuple[str, str, str]:
    """(판정, 까닭, 상대 성부 id). missing: 견줄 수 없었던 성부와 그 까닭. mine: 이 성부에 넣어 둔 가사와 맞는 비율."""
    lack = ("견주지 못한 성부: " + ", ".join(missing) + ". ") if missing else ""
    if (got := by_words(chars, pairs, mine)) is not None:
        return got
    if not pairs:
        return HOLD, lack or "견줄 다른 성부가 없습니다", ""
    p = max(pairs, key=lambda x: (x.same, -(x.gap_db or 0.0)))
    shares = f"글자의 {100 * p.same:.0f}%를 '{p.other_name}'도 같은 때에 불렀습니다"
    known = p.gap_db is not None and p.own is not None
    tell = _tell(p)
    if p.same >= SAME:
        if chars < MIN_CHARS:
            return HOLD, f"{shares}. {chars}글자뿐이라 우연히 같을 수 있습니다", p.other
        if not known:
            return HOLD, f"{shares}. 소리의 근거를 재지 못했습니다", p.other
        borrowed = p.copy is not None and p.copy >= COPY or p.own < 0.3
        if p.gap_db <= -QUIET_DB and borrowed:
            return LEAK, f"{shares}. {tell}", p.other
        if p.gap_db >= QUIET_DB and p.own >= 0.5 and borrowed:
            return OWN, f"{shares}. '{p.other_name}' 쪽이 이 소리를 받은 것으로 보입니다: {tell}", p.other
        if p.apart is not None and p.apart < ONE_VOICE and not borrowed and (mine is None or mine < KNOWN):
            return HOLD, f"{shares}. 두 성부에 서로 다른 음이 함께 있는 때가 {100 * p.apart:.0f}%뿐입니다. 같은 음을 함께 불렀거나 한 사람의 목소리가 두 성부에 들어온 것인데, 소리만으로는 가를 수 없습니다: {tell}", p.other
        if p.gap_db > -FAINT_DB and p.own >= 0.5 and not borrowed:
            return TOGETHER, f"{shares}. {tell}", p.other
        return HOLD, f"{shares}. 근거가 갈립니다: {tell}", p.other
    echo = next((x for x in sorted(pairs, key=lambda x: -x.elsewhere) if x.elsewhere >= SAME and chars >= MIN_CHARS), None)
    loud = next((x for x in pairs if x.gap_db is not None and x.gap_db <= -QUIET_DB and x.copy is not None and x.copy >= COPY), None)
    if loud is not None:  # 소리는 상대의 것인데 글자가 다르다: 샌 소리를 잘못 들었을 수 있다
        return HOLD, f"글자는 다르지만 소리는 '{loud.other_name}'에서 온 것으로 보입니다: {_tell(loud)}", loud.other
    if p.same < FAR and not missing:
        why = "같은 때에 다른 성부가 부른 말과 다릅니다"
        if echo is not None:
            why += f". '{echo.other_name}'이(가) 다른 때에 같은 말을 부릅니다 (되풀이나 돌림노래)"
        return OTHER, why, echo.other if echo is not None else ""
    return HOLD, lack + (f"{shares}. 같은 말인지 분명하지 않습니다" if p.same >= FAR else "견준 성부와는 말이 다릅니다"), p.other if p.same >= FAR else ""


def _tell(p: Pair) -> str:
    out = []
    if p.gap_db is not None:
        out.append(f"'{p.other_name}'보다 {abs(p.gap_db):.0f}dB {'작습니다' if p.gap_db < 0 else '큽니다'}")
    if p.own is not None:
        out.append(f"이 성부에 음이 있는 시간 {100 * p.own:.0f}%")
    if p.follow is not None:
        out.append(f"두 음의 높이가 같은 시간 {100 * p.follow:.0f}%")
    if p.copy is not None:
        out.append(f"두 파형이 닮은 정도 {p.copy:.2f}")
    if p.apart is not None:
        out.append(f"서로 다른 음이 함께 있는 시간 {100 * p.apart:.0f}%")
    return ", ".join(out)


@dataclass(frozen=True)
class Track:
    """판정에 넣을 성부 하나. key는 어떤 소리인지(분리 결과·파형·슬롯), wave는 그 소리를 읽는 함수다."""

    heard: Heard | None
    voice_id: str
    name: str
    key: str = ""
    axis: str = ""  # 같은 분리 결과인가. 다르면 시간축과 슬롯을 맞춰 견줄 수 없다
    load: Callable | None = None  # () → (Evidence, 파형, 표본율)
    why: str = ""  # 견줄 수 없는 까닭
    work: object = None  # 이 성부의 작업본 가사 (LyricsState). 넣어 둔 가사를 근거로 쓴다


def basis(tracks: list[Track]) -> str:
    """무엇을 근거로 판정했는가 (v0.8.8). 가사를 넣어 두었는지와, 이 규칙을 실제 화음으로 확인했는지는 다른 일이라 따로 적는다."""
    none = [t.name for t in tracks if not getattr(getattr(t.work, "text", None), "syllables", ())]
    first = (f"근거: 받아쓴 말과 소리만 견줬습니다. 가사를 넣지 않은 성부: {', '.join(none)}. 가사를 넣으면 더 많이 찾습니다." if none else "근거: 모든 성부에 넣어 둔 가사와도 견줬습니다.")
    return first + "\n이 판정은 혼자 부른 녹음을 섞은 자료로만 재 봤습니다. 실제로 함께 부른 녹음에서는 확인하지 못했습니다."


class Review:
    """성부들을 서로 견준다. 두 성부의 짝마다 결과를 간직하므로, 한 성부의 인식 결과가 바뀌면 그 성부가 든 짝만 다시 계산한다."""

    def __init__(self, kept: dict | None = None) -> None:
        self.kept: dict[str, dict] = dict(kept or {})
        self.done = 0  # 새로 계산한 짝의 수 (시험과 화면의 안내에 쓴다)
        self._sound: dict[str, tuple] = {}

    @staticmethod
    def key(a: Track, b: Track) -> str:
        return hashlib.sha256(f"{VERSION}|{a.heard.digest}|{b.heard.digest}|{a.key}|{b.key}".encode()).hexdigest()[:24]

    def _load(self, t: Track) -> tuple:
        if t.key not in self._sound:
            self._sound[t.key] = t.load()
        return self._sound[t.key]

    def pair(self, a: Track, b: Track) -> dict[str, dict]:
        """a의 줄마다 b와 견준 근거."""
        k = self.key(a, b)
        if k in self.kept:
            return self.kept[k]
        self.done += 1
        (ev, y, sr), (ou, z, _sr) = self._load(a), self._load(b)
        out = {}
        for lid, s, e, _t in a.heard.lines:
            cs = [c for c in a.heard.chars if s <= c[1] < e or c[1] == s]
            out[lid] = {"same": round(overlap(cs, b.heard.chars), 3), "elsewhere": round(overlap(cs, b.heard.chars, 1e9), 3), **sound(ev, ou, y, z, sr, s, e)}
        self.kept[k] = out
        return out

    def run(self, tracks: list[Track], only: str = "", check=lambda: None, progress=lambda f, m: None) -> dict[str, tuple[Verdict, ...]]:
        """only: 이 성부의 줄만. check: 취소를 확인하는 함수."""
        out = {}
        mine = [t for t in tracks if t.heard is not None and (not only or t.voice_id == only)]
        for i, a in enumerate(mine):
            got, missing, apart = [], [], []
            for b in tracks:
                if b.voice_id == a.voice_id:
                    continue
                check()
                if b.heard is None or b.load is None or a.load is None or a.axis != b.axis:
                    missing.append(f"{b.name}({b.why or a.why or '다른 분리 결과에서 만든 초안입니다'})")
                    apart.append(b)  # 소리로는 견줄 수 없지만 넣어 둔 가사와는 견줄 수 있다
                    continue
                got.append((b, self.pair(a, b)))
            rows = []
            for lid, s, e, text in a.heard.lines:
                said = "".join(c[0] for c in a.heard.chars if s <= c[1] < e or c[1] == s)
                own = self._words(a, said, (s, e))
                pairs = tuple(Pair(b.voice_id, b.name, **p[lid], known=self._words(b, said) if own is not None else None) for b, p in got)
                more = tuple(Pair(b.voice_id, b.name, 0.0, 0.0, None, None, None, None, known=self._words(b, said)) for b in apart) if own is not None else ()
                kind, why, other = by_words(len(said), pairs + more, own) or decide(len(said), pairs, tuple(missing), own)
                rows.append(Verdict(lid, a.voice_id, s, e, text, kind, why, other, pairs, own))
            out[a.voice_id] = tuple(rows)
            progress((i + 1) / len(mine), f"성부 견주기 {i + 1}/{len(mine)}")
        return out

    @staticmethod
    def _words(t: Track, said: str, at: tuple = ()) -> float | None:
        """넣어 둔 가사와 맞는 비율. at은 이 성부의 가사를 볼 때만 준다: 그 때의 가사를 아직 넣지 않았으면 '맞지 않는다'고 할 수 없다. 소리와 달리 바로 셀 수 있어 간직하지 않는다: 가사를 고쳐도 소리의 근거는 그대로 쓴다."""
        if t.work is None or t.heard is not None and t.heard.source == "work":  # 그 가사 자신을 판정하는 것이다
            return None
        text = entered(t.work, *at)
        return round(within(said, text), 3) if text else None

    def keep(self, tracks: list[Track]) -> dict:
        """지금 성부들의 짝만 남긴 것. 프로젝트에 적는다 (가사는 들어 있지 않다)."""
        ok = {self.key(a, b) for a in tracks for b in tracks if a is not b and a.heard is not None and b.heard is not None}
        return {k: v for k, v in self.kept.items() if k in ok}


def tracks_of(region, drafts, sources, inputs: dict | None = None, first: str = "") -> list[Track]:
    """성부마다 가장 새 인식 초안을 쓴다 (first로 준 초안은 앞세운다). 초안이 없으면 작업본의 가사를 쓴다: 음절에 시각이 있고 쓸 파형(inputs)이 있을 때만.

    drafts: 새것부터. sources: 분리 결과들 (경계 보정본은 id가 따로 있다). inputs: 성부 id → VoiceInput. 여기서는 아무것도 고치지 않는다."""
    by, out = {s.sid: s for s in sources}, []
    drafts = sorted(drafts, key=lambda d: d.draft_id != first)
    for v in region.voices:
        d = next((x for x in drafts if x.kind == DR.ASR and x.voice_id == v.voice_id and not x.common), None)
        inp = (inputs or {}).get(v.voice_id)
        if d is not None:
            h, rec = of_draft(d), d.input
        elif inp is not None and not inp.problem and any(v.lyrics.alignment.timing(i).aligned for i in v.lyrics.text.index):
            h, rec = heard(v.voice_id, v.name, v.lyrics, source="work"), inp.record()
        else:
            out.append(Track(None, v.voice_id, v.name, why="인식 결과가 없습니다", work=v.lyrics))
            continue
        s, wave, slot = by.get(rec.get("sid")), str(rec.get("wave", "S0")), int(rec.get("slot", -1))
        if s is None or not 0 <= slot < len(s.slots):
            out.append(Track(h, v.voice_id, v.name, why="초안을 만든 분리 결과가 없습니다", work=v.lyrics))
            continue
        out.append(Track(h, v.voice_id, v.name, f"{s.sid}|{wave}|{slot}|{rec.get('sha256', '')}", f"{s.sid}|{wave}", lambda s=s, k=slot: _open(s, k), work=v.lyrics))
    return out


def _open(s, slot: int) -> tuple:
    from amp.core.errors import AmpError

    try:
        result = s.result()
    except (OSError, ValueError, KeyError, AmpError):
        result = None
    return VE.measure(s, slot, result), VE._to16(s.read(slot), s.sample_rate), VE.SR
