"""음소와 그 시각 (v0.8.0). 원문 → 읽기 → 음절 → 음소 → 시간 → 음표 id. Qt 비의존 순수 함수.

- 음소 기호는 발음(IPA)을 나눈 것이다. 가사 글자에서 정한 발음이며 실제로 그렇게 불렀는지는 듣지 않았다
- 음절 하나에 음소가 여럿이고, 그 사이 경계마다 시각을 따로 둔다. 바깥쪽 두 경계는 음절의 시작·끝이라 음절끼리 겹치거나 뒤집히지 않는다
- 시각은 소리에서 잰 것(``VOICING``: v0.8.0은 무성 자음 뒤에 성대가 울리기 시작한 자리 하나, v0.8.4부터는 phone_edges가 재는 유형)과 사용자가 정한 것(``USER``)만 적는다.
  음절을 똑같이 나누거나 정렬 모델의 글자 토큰 시각을 음소 시각으로 적지 않는다. 재지 못한 경계는 비워 두고 까닭을 적는다
- 자동 경계는 사용자가 누를 때만 만들고, 사용자가 정했거나 확정·잠근 음절은 다시 재지 않는다
- 저장: LyricGuard.phones (region.json의 가사 안 + voice_lyrics/phones.json 사본)
"""

from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass, replace
from typing import Iterable, Mapping

from amp.core.errors import EditError
from amp.lyrics.model import LyricsState, PhoneEdge, SylPhones

VERSION = "phones-1"
VOICING, USER = "voicing", "user"
BY = {VOICING: "소리에서 잼", USER: "직접 정함", "": "모름", "syllable": "음절의 경계"}
MIN_S = 0.01  # 음소 하나의 최소 길이

_PAIR = ("tɕ", "dʑ", "ts", "dz", "tʃ", "dʒ", "aʊ", "aɪ", "eɪ", "oʊ", "ɔɪ")
_VOWELS = set("aɐeɛəɚɝæiɪɨoɔɑuʊɯʌø") | {"aʊ", "aɪ", "eɪ", "oʊ", "ɔɪ"}
_VOICELESS = {"k", "t", "p", "tɕ", "ts", "tʃ", "s", "ɕ", "ʃ", "h", "ç", "x", "f", "θ", "ɸ", "ʔ"}
VOWEL, VOICED, VOICELESS, LONG = "vowel", "voiced", "voiceless", "long"
LABELS = {VOWEL: "모음", VOICED: "유성 자음", VOICELESS: "무성 자음", LONG: "늘임"}

NO_PRON = "발음이 없어 음소로 나누지 못했습니다"
NO_IPA = "발음 기호가 없어 음소로 나누지 못했습니다"
WITH_PREV = "앞 음절과 함께 발음합니다"
ONE = "음소가 하나라 나눌 경계가 없습니다"
NO_TIME = "음절에 시각이 없습니다"
VOICED_ONSET = "유성 자음과 모음 사이의 시각을 아직 모릅니다"
INSIDE = "모음 뒤에서 소리가 바뀌는 시각을 아직 모릅니다"
UNFOUND = "무성 자음이 끝난 자리를 소리에서 찾지 못했습니다"
UNTRIED = "아직 재지 않았습니다"
MOVED = "음절의 시각이 바뀌어 음소 경계가 음절 밖에 있습니다"
CHANGED = "발음이 바뀌어 음소가 달라졌습니다"


# --- 발음 → 음소 -------------------------------------------------------------------------


def _mark(c: str) -> bool:
    """앞 글자에 붙는 기호인가 (된소리, 불파, 무성화, 거센소리, 구개음화, 원순, 긴소리)."""
    return unicodedata.combining(c) != 0 or c in "ʰʲʷː"


def split(ipa: str) -> tuple[str, ...]:
    """IPA → 음소. 강세 기호와 음절 점은 버린다. 늘임표 하나만 있는 박(ー)은 앞 모음이 이어지는 것으로 그대로 둔다."""
    out: list[str] = []
    i = 0
    while i < len(ipa):
        c = ipa[i]
        if c in "ˈˌ. ‿":
            i += 1
        elif _mark(c):
            if out:
                out[-1] += c
            elif c == "ː":
                out.append(c)
            i += 1
        else:
            n = 2 if ipa[i:i + 2] in _PAIR else 1
            out.append(ipa[i:i + n])
            i += n
    return tuple(out)


def base(symbol: str) -> str:
    return "".join(c for c in symbol if not _mark(c))


def kind(symbol: str) -> str:
    if symbol == "ː":
        return LONG
    b = base(symbol)
    return VOWEL if b in _VOWELS else VOICELESS if b in _VOICELESS else VOICED


def symbols_of(state: LyricsState, sid: str) -> tuple[tuple[str, ...], str]:
    """(음소들, 없으면 까닭)."""
    e = state.pronunciation.get(sid)
    if e is None:
        return (), NO_PRON
    if e.user_edited and not e.text and not e.ipa:
        return (), WITH_PREV
    if not e.ipa:
        return (), NO_IPA
    got = split(e.ipa)
    return (got, "") if got else ((), NO_IPA)


def others(state: LyricsState, sid: str) -> list[tuple[tuple[str, ...], str]]:
    """다르게 읽을 때의 음소와 그 까닭. 지금과 같은 것은 뺀다. 고르기는 발음 후보에서 한다."""
    from amp.lyrics.pronunciation import candidates

    now, out = symbols_of(state, sid)[0], []
    for c in candidates.of(state, sid):
        got = split(dict(zip(c.ids, c.ipas, strict=True)).get(sid, ""))
        if got and got != now and got not in [x for x, _w in out]:
            out.append((got, c.why))
    return out


def origin_of(state: LyricsState, sid: str) -> str:
    """이 발음을 어디서 얻었는가: 사전·규칙의 이름과 버전."""
    e = state.pronunciation.get(sid)
    if e is None:
        return ""
    if e.user_edited:
        return "직접 정한 발음"
    name = " ".join(x for x in (e.model, e.version) if x)
    dic = [r for r in e.rules if "사전" in r]
    return " · ".join(dict.fromkeys(x for x in (*dic, name) if x))


# --- 지금 상태 ----------------------------------------------------------------------------


def of(state: LyricsState, sid: str) -> SylPhones | None:
    return state.guard.phones.get(sid)


def problem(state: LyricsState, sid: str) -> str:
    """저장해 둔 음소 기록이 지금 가사와 맞지 않는 까닭. 맞으면 ""."""
    p = of(state, sid)
    if p is None:
        return ""
    if p.symbols != symbols_of(state, sid)[0]:
        return CHANGED
    t = state.alignment.timing(sid)
    if not t.aligned:
        return NO_TIME
    return MOVED if any(e.time is not None and not t.start < e.time < t.end for e in p.edges) else ""


def held(p: SylPhones | None) -> bool:
    """자동으로 다시 재면 안 되는 기록."""
    return p is not None and (p.locked or p.confirmed or any(e.by == USER for e in p.edges))


def why_blank(symbols: tuple[str, ...], k: int, measured: bool) -> str:
    """k번째 경계(음소 k와 k+1 사이)의 시각을 모르는 까닭. 잰 기록이 없을 때 쓰는 말이다 (blank_of)."""
    on = onset(symbols)
    if on is None or k != on:
        return VOICED_ONSET if k == 0 and kind(symbols[0]) == VOICED else INSIDE
    return UNFOUND if measured else UNTRIED


def blank_of(symbols: tuple[str, ...], k: int, p: SylPhones | None) -> str:
    """k번째 경계가 빈 까닭. 재면서 적어 둔 것이 있으면 그것이다."""
    return (p.edges[k].why if p is not None and k < len(p.edges) and p.edges[k].time is None else "") or why_blank(symbols, k, p is not None)


def onset(symbols: tuple[str, ...]) -> int | None:
    """성대가 울리기 시작하는 경계의 번호: 첫 무성 자음 묶음이 끝나는 자리. 무성 자음으로 시작하지 않으면 None."""
    n = 0
    while n < len(symbols) and kind(symbols[n]) == VOICELESS:
        n += 1
    return n - 1 if 0 < n < len(symbols) else None


@dataclass(frozen=True)
class Part:
    """시각을 아는 가장 작은 묶음. 음소가 둘 이상이면 그 사이를 재지 못한 것이다."""

    syllable_id: str
    first: int
    symbols: tuple[str, ...]
    start: float
    end: float
    start_by: str  # syllable / voicing / user
    end_by: str

    @property
    def single(self) -> bool:
        return len(self.symbols) == 1

    @property
    def label(self) -> str:
        return " ".join(self.symbols)


def parts(state: LyricsState, sid: str) -> list[Part]:
    """음절 하나를 시각을 아는 묶음으로. 시각이 없거나 음소가 없으면 빈 목록. 맞지 않는 기록은 쓰지 않고 음절 하나로 보인다."""
    symbols, _why = symbols_of(state, sid)
    t = state.alignment.timing(sid)
    if not symbols or not t.aligned:
        return []
    p = of(state, sid)
    edges = p.edges if p is not None and not problem(state, sid) else ()
    out, first, a, by = [], 0, t.start, "syllable"
    for k, e in enumerate(edges):
        if e.time is not None:
            out.append(Part(sid, first, symbols[first:k + 1], a, e.time, by, e.by))
            first, a, by = k + 1, e.time, e.by
    out.append(Part(sid, first, symbols[first:], a, t.end, by, "syllable"))
    return out


# --- 고치기 -------------------------------------------------------------------------------


def _with(state: LyricsState, new: Mapping[str, SylPhones | None], action: str, detail: str) -> LyricsState:
    phones = dict(state.guard.phones)
    for sid, p in new.items():
        if sid in state.guard.locks and phones.get(sid) != p and phones.get(sid) is not None:
            raise EditError(f"잠근 음절입니다: '{state.text.syllable(sid).text}'. 음절의 잠금을 풀고 다시 하세요.")
        if p is None:
            phones.pop(sid, None)
        else:
            phones[sid] = p
    if phones == dict(state.guard.phones):
        return state
    return replace(state, guard=replace(state.guard, phones=phones)).with_history(action, detail)


def fresh(state: LyricsState, sid: str) -> SylPhones:
    """지금 발음의 빈 기록. 이미 맞는 기록이 있으면 그것."""
    symbols, why = symbols_of(state, sid)
    if not symbols:
        raise EditError(why + ".")
    p = of(state, sid)
    if p is not None and p.symbols == symbols:
        return p
    return SylPhones(symbols, tuple(PhoneEdge() for _ in symbols[1:]), origin=origin_of(state, sid))


def set_edge(state: LyricsState, sid: str, k: int, time: float | None) -> LyricsState:
    """음소 k와 k+1 사이의 시각을 사용자가 정한다. None이면 지운다. 이웃 경계를 넘거나 음절 밖이면 거절한다."""
    p, t = fresh(state, sid), state.alignment.timing(sid)
    name = state.text.syllable(sid).text
    if p.locked:
        raise EditError(f"'{name}'의 음소 경계를 잠갔습니다. 잠금을 풀고 다시 하세요.")
    if not t.aligned:
        raise EditError(NO_TIME + ". 음절의 시각을 먼저 정하세요.")
    if not 0 <= k < len(p.edges):
        raise EditError("그런 음소 경계가 없습니다.")
    if time is not None:
        lo, hi = room(state, sid, k)
        if not math.isfinite(time) or not lo - 1e-9 <= time <= hi + 1e-9:
            raise EditError(f"'{name}'의 음소 경계는 {lo:.3f}초와 {hi:.3f}초 사이여야 합니다." if lo <= hi else f"'{name}'에 음소 경계를 넣을 자리가 없습니다.")
        time = round(min(max(time, lo), hi), 6)
    edges = list(p.edges)
    edges[k] = PhoneEdge(time, USER) if time is not None else PhoneEdge()
    return _with(state, {sid: replace(p, edges=tuple(edges), confirmed=False)}, "음소 경계 수정" if time is not None else "음소 경계 지우기", name)


def room(state: LyricsState, sid: str, k: int) -> tuple[float, float]:
    """k번째 경계를 놓을 수 있는 범위. 사이에 시각을 모르는 음소가 있으면 그 수만큼 자리를 남긴다."""
    p, t = fresh(state, sid), state.alignment.timing(sid)
    lo, n = t.start, 0
    for i in range(k, -1, -1):
        n += 1
        if i > 0 and p.edges[i - 1].time is not None and p.edges[i - 1].time > t.start:
            lo = p.edges[i - 1].time
            break
    lo += n * MIN_S
    hi, n = t.end, 0
    for i in range(k + 1, len(p.symbols)):
        n += 1
        if i < len(p.edges) and p.edges[i].time is not None and p.edges[i].time < t.end:
            hi = p.edges[i].time
            break
    return lo, hi - n * MIN_S


def lock(state: LyricsState, ids: Iterable[str], on: bool = True) -> LyricsState:
    new = {}
    for sid in ids:
        if symbols_of(state, sid)[0]:
            p = fresh(state, sid)
            if p.locked != on:
                new[sid] = replace(p, locked=on)
    return _with(state, new, "음소 경계 잠금" if on else "음소 경계 잠금 풀기", f"{len(new)}음절")


def confirm(state: LyricsState, ids: Iterable[str]) -> LyricsState:
    """듣고 맞다고 정한 표시. 시각은 바꾸지 않는다. 시각이 하나도 없거나 지금 가사와 맞지 않는 기록은 확정하지 않는다."""
    new = {}
    for sid in ids:
        p = of(state, sid)
        if p is not None and not p.confirmed and not problem(state, sid) and any(e.time is not None for e in p.edges):
            new[sid] = replace(p, confirmed=True)
    return _with(state, new, "음소 경계 확정", f"{len(new)}음절")


def restore(state: LyricsState, ids: Iterable[str]) -> LyricsState:
    """직접 고친 경계를 마지막에 잰 값으로 되돌린다. 잰 적이 없으면 비운다. 잠근 것은 그대로 둔다."""
    new = {}
    for sid in ids:
        p = of(state, sid)
        if p is None or p.locked:
            continue
        same = p.symbols == symbols_of(state, sid)[0] and len(p.auto) == len(p.edges)
        new[sid] = replace(p, edges=p.auto, confirmed=False) if same else None
    return _with(state, new, "음소 경계 되돌리기", f"{len(new)}음절")


def put_measured(state: LyricsState, found: Mapping[str, Mapping[int, tuple] | tuple[float, float, str] | None]) -> tuple[LyricsState, dict]:
    """잰 것을 넣는다. found: 음절 → {경계 번호: (시각 또는 None, 점수, 까닭)}. (시각, 점수, 까닭) 하나만 주면 첫 무성 자음이 끝나는 자리다(v0.8.0). None은 찾지 못한 것이다.
    사용자가 정했거나 확정·잠근 음절은 건너뛴다. 음절 밖이거나 이웃과 겹치는 시각은 넣지 않는다.

    (새 상태, {"put": 시각을 넣은 음절, "blank": 하나도 재지 못한 음절, "kept": 건너뛴 음절})"""
    new, n = {}, {"put": 0, "blank": 0, "kept": 0}
    for sid, got in found.items():
        if sid not in state.text.index or not symbols_of(state, sid)[0]:
            continue
        if held(of(state, sid)) or sid in state.guard.locks and of(state, sid) is not None:
            n["kept"] += 1
            continue
        symbols, t = symbols_of(state, sid)[0], state.alignment.timing(sid)
        edges, k = [PhoneEdge() for _ in symbols[1:]], onset(symbols)
        many = got if isinstance(got, Mapping) else {k: got} if got is not None and k is not None else {}
        last, at = 0, t.start
        for q, (time, score, why) in sorted(many.items()):
            score = None if score is None else round(float(score), 3)
            if not 0 <= q < len(edges):
                continue
            if time is None:
                edges[q] = PhoneEdge(None, "", score, why)
            elif t.aligned and at + (q + 1 - last) * MIN_S <= time <= t.end - (len(symbols) - q - 1) * MIN_S:
                edges[q] = PhoneEdge(round(time, 6), VOICING, score, why)
                last, at = q + 1, time
        n["put" if last else "blank"] += 1
        new[sid] = SylPhones(symbols, tuple(edges), tuple(edges), origin_of(state, sid))
    return _with(state, new, "음소 시각 재기", f"{n['put']}음절"), n


# --- 표 (음소 → 음표) -----------------------------------------------------------------------


@dataclass(frozen=True)
class Row:
    """원문 → 읽기 → 음절 → 음소 묶음 → 시간 → 음표 id 한 줄."""

    line: int  # 0부터
    char: int  # 그 줄에서 몇 번째 글자부터인가
    word: str
    syllable_id: str
    syllable: str
    reading: str
    ipa: str
    language: str
    origin: str  # 사전·규칙과 버전
    symbols: tuple[str, ...]
    index: int  # 음절 안에서 몇 번째 음소부터인가
    start: float | None
    end: float | None
    start_by: str
    end_by: str
    score: float | None  # 시작 경계를 잰 근거 값 (정확할 확률이 아니다)
    basis: str
    confirmed: bool
    locked: bool
    note_ids: tuple[str, ...]
    why: str  # 더 나누지 못한 까닭


def rows(state: LyricsState, notes: Iterable = ()) -> list[Row]:
    """notes를 주면 묶음마다 실제로 겹치는 연결 음표만 적는다. 주지 않으면 음절에 이어진 음표를 모두 적는다."""
    span = {n.id: (n.start, n.end) for n in notes}
    out = []
    for li, ln in enumerate(state.text.lines):
        at = 0
        for w in ln.words:
            pos = ln.text.find(w.text, at)
            at = pos if pos >= 0 else at
            c = at
            for s in w.syllables:
                where, c = c, c + len(s.text)
                e = state.pronunciation.get(s.id)
                symbols, none = symbols_of(state, s.id)
                p = of(state, s.id)
                bad = problem(state, s.id)
                links = [k.note_id for k in state.alignment.links.get(s.id, ())]
                common = (li, where, w.text, s.id, s.text, e.text if e else "", e.ipa if e else "", (e.language if e else "") or state.guard.langs.get(w.id, "") or state.text.language, origin_of(state, s.id))
                flags = (bool(p and p.confirmed), bool(p and p.locked))
                got = parts(state, s.id)
                if not got:
                    out.append(Row(*common, symbols, 0, None, None, "", "", None, "", *flags, tuple(links), none or NO_TIME))
                    continue
                for x in got:
                    e0 = p.edges[x.first - 1] if x.first and p is not None else None
                    here = tuple(i for i in links if i not in span or span[i][0] < x.end and span[i][1] > x.start)
                    why = bad or "" if x.single else bad or " / ".join(dict.fromkeys(blank_of(symbols, k, p) for k in range(x.first, x.first + len(x.symbols) - 1)))
                    out.append(Row(*common, x.symbols, x.first, x.start, x.end, x.start_by, x.end_by, e0.score if e0 else None, e0.why if e0 else "", *flags, here, why))
            at += len(w.text)
    return out


def summary(state: LyricsState) -> dict[str, int]:
    """경계가 몇 개이고 몇 개의 시각을 아는가. 재지 못한 것도 분모에 남긴다."""
    out = {"syllables": 0, "no_phones": 0, "edges": 0, "measured": 0, "user": 0, "blank": 0, "stale": 0}
    for s in state.text.syllables:
        symbols, _why = symbols_of(state, s.id)
        out["syllables"] += 1
        if not symbols:
            out["no_phones"] += 1
            continue
        out["edges"] += len(symbols) - 1
        p, bad = of(state, s.id), problem(state, s.id)
        out["stale"] += bool(bad)
        by = [e.by for e in p.edges if e.time is not None] if p is not None and not bad else []
        out["measured"] += by.count(VOICING)
        out["user"] += by.count(USER)
        out["blank"] += len(symbols) - 1 - len(by)
    return out


# --- 저장 --------------------------------------------------------------------------------


def _edge(e: PhoneEdge) -> dict:
    return {"time": e.time, **({"by": e.by} if e.by else {}), **({"score": e.score} if e.score is not None else {}), **({"why": e.why} if e.why else {})}


def to_dict(phones: Mapping[str, SylPhones], known) -> dict:
    """음절 순서대로. 지금 없는 음절의 것은 적지 않는다."""
    return {sid: {"symbols": list(p.symbols), "edges": [_edge(e) for e in p.edges], **({"auto": [_edge(e) for e in p.auto]} if p.auto else {}),
                  "origin": p.origin, **({"locked": True} if p.locked else {}), **({"confirmed": True} if p.confirmed else {})}
            for sid in known if (p := phones.get(sid)) is not None}


def _number(x) -> float | None:
    if x is None:
        return None
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise ValueError("숫자가 아닌 시각")
    return float(x)


def _edges(rows, n: int) -> tuple[PhoneEdge, ...]:
    out = tuple(PhoneEdge(_number(x.get("time")), str(x.get("by") or ""), _number(x.get("score")), str(x.get("why") or "")) for x in rows)
    times = [e.time for e in out if e.time is not None]
    if len(out) != n or times != sorted(times) or len(set(times)) != len(times):
        raise ValueError("경계의 수나 차례가 맞지 않음")
    if any((e.time is None) != (e.by not in (VOICING, USER)) for e in out):
        raise ValueError("출처를 모르는 시각")
    return out


def from_dict(d, warnings: list[str]) -> dict[str, SylPhones]:
    """겹치거나 뒤집힌 경계는 읽지 않고 알린다. 나머지는 그대로 연다."""
    out, bad = {}, 0
    for sid, x in d.items() if isinstance(d, dict) else ():
        try:
            symbols = tuple(str(s) for s in x["symbols"])
            if not symbols:
                raise ValueError("음소가 없음")
            auto = _edges(x["auto"], len(symbols) - 1) if x.get("auto") else ()
            out[str(sid)] = SylPhones(symbols, _edges(x["edges"], len(symbols) - 1), auto, str(x.get("origin") or ""), bool(x.get("locked")), bool(x.get("confirmed")))
        except (KeyError, TypeError, ValueError, AttributeError):
            bad += 1
    if bad:
        warnings.append(f"음소 시각 기록 {bad}개를 읽지 못해 뺐습니다. 음절의 시각은 그대로입니다.")
    return out
