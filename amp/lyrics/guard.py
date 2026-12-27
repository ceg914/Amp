"""성부 가사에서 사용자가 정한 것을 지킨다 (v0.7.6). Qt 비의존 순수 함수.

- 상태(자동·수동·수정·확정·잠금)는 새로 저장하지 않고 이미 있는 기록(줄의 출처, 시각 출처, 연결 확정, 발음 출처)과 잠금에서 읽는다
- 지운 가사는 시각과 글자로 적는다. 다시 인식한 줄이 그 자리에 있으면 검토로 돌린다
- 잠근 음절은 글자·시간·발음·연결이 모두 그대로여야 한다. 한 군데(``broken``)에서 확인한다
"""

from __future__ import annotations

import re
from dataclasses import replace
from datetime import datetime, timezone
from typing import Iterable

from amp.core.errors import EditError
from amp.lyrics import ops
from amp.lyrics import text as tx
from amp.lyrics.model import LyricGuard, LyricsState, Removed

AUTO, EDITED, MANUAL, CONFIRMED, LOCKED = "auto", "edited", "manual", "confirmed", "locked"
LABELS = {AUTO: "자동", EDITED: "고침", MANUAL: "직접 입력", CONFIRMED: "확정", LOCKED: "잠금"}
MARKS = {AUTO: "○", EDITED: "◇", MANUAL: "◆", CONFIRMED: "●", LOCKED: "■"}  # 색 말고도 가릴 수 있게
OVERLAP = 0.3  # 지운 자리와 이만큼(짧은 쪽 기준) 겹치면 같은 자리로 본다
HAND = ("manual", "paste", "file", "repeat", "legacy")  # 사람이 넣은 줄의 출처


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def with_guard(state: LyricsState, **changes) -> LyricsState:
    return replace(state, guard=replace(state.guard, **changes))


def tidy(state: LyricsState) -> LyricsState:
    """없어진 음절·단어를 가리키는 잠금과 언어, 음소 시각을 뺀다."""
    g = state.guard
    if not g.locks and not g.langs and not g.phones:
        return state
    words = {w.id for ln in state.text.lines for w in ln.words}
    locks, langs = g.locks & state.text.index.keys(), {k: v for k, v in g.langs.items() if k in words}
    phones = {k: v for k, v in g.phones.items() if k in state.text.index}
    return state if locks == g.locks and langs == g.langs and phones == g.phones else with_guard(state, locks=frozenset(locks), langs=langs, phones=phones)


# --- 상태 -----------------------------------------------------------------------------


def touched(state: LyricsState, sid: str) -> list[str]:
    """이 음절에서 사용자가 정한 것. 비어 있으면 자동 결과 그대로다."""
    out = []
    t, p = state.alignment.timing(sid), state.pronunciation.get(sid)
    if sid in state.guard.locks:
        out.append("잠금")
    if state.text.line_of(sid).origin in HAND:
        out.append("직접 입력한 글")
    if t.user_edited:
        out.append("직접 정한 시각")
    if any(k.confirmed for k in state.alignment.links.get(sid, ())):
        out.append("확정한 연결")
    if any(k.source == "user" and not k.confirmed for k in state.alignment.links.get(sid, ())):
        out.append("직접 이은 음표")
    if p is not None and p.user_edited:
        out.append("직접 정한 발음")
    if sid in state.alignment.melisma:
        out.append("직접 정한 멜리스마")
    q = state.guard.phones.get(sid)
    if q is not None and (q.locked or q.confirmed or any(e.by == "user" for e in q.edges)):
        out.append("직접 정한 음소 경계")
    return out


def state_of(state: LyricsState, sid: str) -> str:
    if sid in state.guard.locks:
        return LOCKED
    links = state.alignment.links.get(sid, ())
    if any(k.confirmed for k in links):
        return CONFIRMED
    hand = touched(state, sid)
    if hand == ["직접 입력한 글"]:
        return MANUAL
    return EDITED if hand else AUTO


# --- 잠금 -----------------------------------------------------------------------------


def lock(state: LyricsState, ids: Iterable[str], on: bool = True) -> LyricsState:
    ids = {i for i in ids if i in state.text.index}
    locks = state.guard.locks | ids if on else state.guard.locks - ids
    if locks == state.guard.locks:
        return state
    return with_guard(state, locks=frozenset(locks)).with_history("음절 잠금" if on else "음절 잠금 풀기", f"{len(ids)}음절")


def _held(state: LyricsState, sid: str) -> tuple:
    p = state.pronunciation.get(sid)
    return (state.text.syllable(sid).text, state.alignment.timing(sid), frozenset(state.alignment.links.get(sid, ())), state.alignment.melisma.get(sid),
            (p.text, p.ipa, p.user_edited) if p is not None else None)


def broken(old: LyricsState, new: LyricsState) -> list[str]:
    """old에서 잠근 음절 가운데 new에서 없어졌거나 바뀐 것. new에서 잠금을 푼 음절은 보지 않는다."""
    out = []
    for sid in old.guard.locks:
        if sid not in old.text.index:
            continue
        if sid not in new.text.index:
            out.append(sid)
        elif sid in new.guard.locks:
            a, b, p = _held(old, sid), _held(new, sid), old.guard.phones.get(sid)
            if p is not None and p != new.guard.phones.get(sid):
                out.append(sid)
                continue
            if a[:-1] != b[:-1] or a[-1] != b[-1] and not (a[-1] is None and not b[-1][2]):  # 없던 자동 발음이 생기는 것은 바뀐 것이 아니다
                out.append(sid)
    return out


def check(old: LyricsState, new: LyricsState) -> None:
    bad = broken(old, new)
    if bad:
        names = ", ".join(f"'{old.text.syllable(s).text}'" for s in sorted(bad, key=old.text.order.get)[:5])
        raise EditError(f"잠근 음절이 바뀝니다: {names}{' 등 ' + str(len(bad)) + '개' if len(bad) > 5 else ''}. 잠금을 풀고 다시 하세요.")


# --- 지운 가사 ---------------------------------------------------------------------------


def letters(s: str) -> str:
    return re.sub(r"[\s\W_]+", "", tx.normalize_text(s).lower())


def _span(state: LyricsState, ids: Iterable[str]) -> tuple[float | None, float | None]:
    ts = [t for t in map(state.alignment.timing, ids) if t.aligned]
    return (min(t.start for t in ts), max(t.end for t in ts)) if ts else (None, None)


def shared(a: float, b: float, c: float, d: float) -> float:
    """겹친 길이 ÷ 짧은 쪽 길이."""
    return max(0.0, min(b, d) - max(a, c)) / max(1e-9, min(b - a, d - c))


def deleted(old: LyricsState, new: LyricsState, draft: str = "") -> tuple[Removed, ...]:
    """old에서 new로 바꾸면서 통째로 없어진 단어. 이웃한 것은 하나로 묶는다. 그 자리에 다른 음절이 들어왔으면 고친 것으로 보고 적지 않는다."""
    out, run = [], []
    have = [(t.start, t.end) for t in map(new.alignment.timing, new.text.index) if t.aligned]

    def close() -> None:
        if run:
            a, b = _span(old, [s.id for w in run for s in w.syllables])
            if a is None or not any(shared(a, b, c, d) >= OVERLAP for c, d in have):
                out.append(Removed(" ".join(w.text for w in run), a, b, draft, now()))
            run.clear()

    for ln in old.text.lines:
        for w in ln.words:
            if w.syllables and not any(s.id in new.text.index for s in w.syllables):
                run.append(w)
            elif w.syllables:
                close()
        close()
    return tuple(out)


def in_removed(guard: LyricGuard, text: str, a: float, b: float) -> Removed | None:
    """이 줄이 지운 자리에 있는가. 시각이 없는 기록은 글자가 같을 때만 그렇다고 본다."""
    for r in guard.removed:
        if r.start is None or r.end is None:
            if letters(r.text) and letters(r.text) == letters(text):
                return r
        elif shared(a, b, r.start, r.end) >= OVERLAP:
            return r
    return None


def remember(state: LyricsState, items: Iterable[Removed]) -> LyricsState:
    items = tuple(items)
    return with_guard(state, removed=(state.guard.removed + items)[-500:]) if items else state


# --- 글자 넣기 ---------------------------------------------------------------------------


def set_text(state: LyricsState, raw: str, origin: str = "manual") -> LyricsState:
    """사용자가 입력한 글자를 반영한다. 원문을 그대로 두고, 통째로 지운 말은 '지운 가사'로 적는다."""
    new = ops.apply_text(state, raw, origin=origin)
    check(state, new)
    new = tidy(remember(new, deleted(state, new)))
    same = raw == new.text.text
    return with_guard(new, raw="" if same else raw)
