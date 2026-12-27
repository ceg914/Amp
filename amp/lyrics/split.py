"""음표를 음절마다 나누는 공통 계산 (v0.7.4.2). 내보내기 정리와 피아노 롤 편집이 함께 쓴다. Qt 비의존."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from itertools import pairwise

from amp.core.editing import MIN_NOTE_DURATION
from amp.core.ids import new_id
from amp.core.model import Note
from amp.lyrics.model import LyricsState, NoteLink

MIN_PIECE_S = 0.04  # 음절 시각으로 나눌 때 조각의 최소 길이. 이보다 짧아지면 그 시각을 쓰지 않는다


def cuts(a: float, b: float, starts: list[float | None], least: float | None = None) -> list[float] | None:
    """음절 시작 시각(둘째 음절부터)이 음표 안에 차례로 있고 조각이 너무 짧지 않으면 그 시각들. 아니면 None.

    least를 비우면 짧은 음표에서는 최소 길이를 같은 길이 조각의 절반까지 낮춘다 (내보내기 방식)."""
    k = len(starts) + 1
    if least is None:
        least = min(MIN_PIECE_S, 0.5 * (b - a) / k)
    edges = [a, *starts, b]
    if any(t is None for t in starts) or any(y - x < least for x, y in pairwise(edges)):
        return None
    return list(starts)


def head_cuts(a: float, b: float, starts: list[float | None], lead: bool, least: float | None = None) -> list[float] | None:
    """음표 [a, b]에서 시작하는 음절들의 시각 → 자를 자리. lead: 앞 음절이 이어지는 조각을 맨 앞에 남긴다.
    첫 음절이 둘째보다 늦으면 시각을 믿을 수 없다."""
    if not lead and len(starts) > 1 and None not in starts[:2] and starts[0] >= starts[1]:
        return None
    return cuts(a, b, starts if lead else starts[1:], least)


def equal_cuts(a: float, b: float, k: int) -> list[float]:
    """k조각으로 같은 길이."""
    return [a + (b - a) * j / k for j in range(1, k)]


# --- 피아노 롤에서 음절마다 나누기 ----------------------------------------------------------

NO_SYLLABLE, NO_TIME, TOO_SHORT, SAME_START = "no_syllable", "no_time", "too_short", "same_start"
REASONS = {NO_SYLLABLE: "나눌 음절 없음", NO_TIME: "음절 시각이 없거나 음표 밖", TOO_SHORT: "조각이 너무 짧음", SAME_START: "앞 음절과 같은 때 시작"}


@dataclass(frozen=True)
class SplitPlan:
    """나눌 음표와 새 조각, 연결을 옮긴 가사. 만들기만 하고 아무것도 바꾸지 않는다."""

    removed: tuple[Note, ...] = ()
    added: tuple[Note, ...] = ()
    lyrics: LyricsState | None = None
    equal: int = 0  # 음절 시각을 쓰지 못해 같은 길이로 나눈 음표 수
    skipped: tuple[tuple[str, str], ...] = ()  # (음표 id, 이유)

    def count(self, reason: str) -> int:
        return sum(1 for _i, r in self.skipped if r == reason)


def plan(notes: Iterable[Note], targets: Iterable[str], lyrics: LyricsState, equal: bool = False) -> SplitPlan:
    """targets 음표를 연결된 음절의 시작 시각에서 나눈다.

    - 음높이와 처음·끝은 그대로다. 조각은 ``MIN_NOTE_DURATION`` 보다 짧아지지 않는다
    - 음절마다 자기 조각에 연결한다. 확정·출처·점수는 그대로 옮긴다 (시간으로 다시 추측하지 않는다)
    - 앞 음표에서 이어진 음절(멜리스마)은 새 음절이 시작하기 전 조각에 남는다. 다른 음표에 걸린 연결은 건드리지 않는다
    - 시각을 쓸 수 없는 음표는 그대로 둔다. equal=True면 같은 길이로 나눈다 (사용자가 고를 때만)
    """
    by_id = {n.id: n for n in notes}
    al = lyrics.alignment
    order = [s.id for s in lyrics.text.syllables]
    first = {sid: min(ns, key=lambda n: (n.start, n.id)).id for sid in order if (ns := [by_id[i] for i in al.linked_notes(sid) if i in by_id])}
    here: dict[str, list[str]] = {}
    for sid in order:
        for nid in al.linked_notes(sid):
            here.setdefault(nid, []).append(sid)
    removed, added, skipped, eq = [], [], [], 0
    home: dict[tuple[str, str], str] = {}  # (음절, 원래 음표) → 조각
    for nid in dict.fromkeys(targets):
        n = by_id.get(nid)
        if n is None:
            continue
        sids = here.get(nid, [])
        heads, cont = [s for s in sids if first[s] == nid], [s for s in sids if first[s] != nid]
        if not heads or len(heads) + bool(cont) < 2:
            skipped.append((nid, NO_SYLLABLE))
            continue
        starts = [al.timing(s).start for s in heads]
        lead = bool(cont)
        if lead and starts[0] is not None and starts[0] - n.start < MIN_NOTE_DURATION:  # 새 음절이 음표와 함께 시작: 앞 조각을 만들 자리가 없다
            lead = False
            if len(heads) < 2:
                skipped.append((nid, SAME_START))
                continue
        k = len(heads) + lead
        at = head_cuts(n.start, n.end, starts, lead, MIN_NOTE_DURATION)
        if at is None:
            if n.end - n.start < k * MIN_NOTE_DURATION - 1e-9:
                skipped.append((nid, TOO_SHORT))
                continue
            if not equal:
                skipped.append((nid, NO_TIME))
                continue
            at = equal_cuts(n.start, n.end, k)
            eq += 1
        pieces = [n.with_(id=new_id(), start=a, end=b) for a, b in pairwise([n.start, *at, n.end])]
        removed.append(n)
        added += pieces
        for sid, p in zip(heads, pieces[1:] if lead else pieces, strict=True):
            home[sid, nid] = p.id
        for sid in cont:
            home[sid, nid] = pieces[0].id
    if not removed:
        return SplitPlan(lyrics=lyrics, skipped=tuple(skipped))
    move = lambda sid, nid: home.get((sid, nid), nid)  # noqa: E731
    links = {sid: tuple(replace(lk, note_id=move(sid, lk.note_id)) for lk in al.links[sid]) for sid in {s for s, _n in home}}
    gone = {n.id for n in removed}
    mel = {sid: replace(d, note_ids=tuple(move(sid, i) for i in d.note_ids if (sid, i) in home or i not in gone))
           for sid, d in al.melisma.items() if gone & set(d.note_ids)}
    new = replace(lyrics, alignment=al.with_links(links).with_melisma(mel)).with_history("음절마다 음표 나누기", f"음표 {len(removed)}개 → {len(added)}개")
    return SplitPlan(tuple(removed), tuple(added), new, eq, tuple(skipped))


def at_syllables(notes: Iterable[Note], sids: Iterable[str], lyrics: LyricsState) -> SplitPlan:
    """고른 음절이 앞 음절의 음표 중간에서 시작하면 그 자리에서 음표를 나누고 뒤 조각에 잇는다 (v0.7.6 '재발음 위치에서 나누기').

    사용자가 고른 음절에만 쓴다. 음절 시각은 바꾸지 않는다. 시작 자리에 음표가 없거나 그 음표에 앞 음절이 없으면 나누지 않는다."""
    notes, skipped, targets = list(notes), [], []
    order, chosen = lyrics.text.order, sorted({s for s in sids if s in lyrics.text.order}, key=lyrics.text.order.get)
    for sid in chosen:
        t = lyrics.alignment.timing(sid).start
        n = next((x for x in notes if t is not None and x.start + 1e-9 < t < x.end), None)
        on = [i for i in order if n is not None and i != sid and n.id in lyrics.alignment.linked_notes(i) and order[i] < order[sid]]
        if n is None or not on:
            skipped.append((sid, NO_TIME if n is None else NO_SYLLABLE))
            continue
        links = lyrics.alignment.links.get(sid, ())
        if n.id not in {lk.note_id for lk in links}:
            lyrics = replace(lyrics, alignment=lyrics.alignment.with_links({sid: (NoteLink(n.id, None, "user", True), *links)}))
        targets.append(n.id)
    p = plan(notes, targets, lyrics) if targets else SplitPlan(lyrics=lyrics)
    return replace(p, skipped=(*p.skipped, *skipped))
