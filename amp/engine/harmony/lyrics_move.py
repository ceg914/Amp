"""성부 사이로 가사 옮기기·복사 (v0.7.4). Qt 비의존.

- 옮기기: 어절(LyricWord) 단위. 한 어절에 연결된 음표가 모두 옮겨질 때만 가사도 함께 옮긴다. 일부 음표만 옮기면 어절은 그대로 남고
  옮긴 음표와의 연결만 끊는다 (글자를 잘라 두 성부에 나눠 갖지 않게)
- 복사: 메인 가사를 성부로 가져올 때만 쓴다. 음절 id를 새로 만들고 메인 음표와의 연결은 버린다. 자동으로 실행하지 않는다
"""

from __future__ import annotations

from dataclasses import replace
from typing import Iterable

from amp.core.ids import new_id
from amp.lyrics import guard as GD
from amp.lyrics.model import Alignment, LyricGuard, LyricLine, LyricsState, SyllableTiming


def _line_start(state: LyricsState, ln: LyricLine) -> float | None:
    t = [state.alignment.timing(s.id).start for s in ln.syllables]
    t = [x for x in t if x is not None]
    return min(t) if t else None


def _with_lines(state: LyricsState, lines: Iterable[LyricLine]) -> LyricsState:
    lines = tuple(ln for ln in lines if ln.words)
    text = replace(state.text, lines=lines)
    ids = {s.id for ln in lines for s in ln.syllables}
    return GD.tidy(replace(state, text=text, alignment=state.alignment.restricted_to(ids),
                           pronunciation={k: v for k, v in state.pronunciation.items() if k in ids}))


def _drop_links(state: LyricsState, note_ids: set[str]) -> LyricsState:
    upd = {sid: [lk for lk in links if lk.note_id not in note_ids] for sid, links in state.alignment.links.items()
           if any(lk.note_id in note_ids for lk in links)}
    return replace(state, alignment=state.alignment.with_links(upd)) if upd else state


def take(state: LyricsState, note_ids: Iterable[str]) -> tuple[LyricsState, LyricsState, int]:
    """(남는 가사, 옮길 가사, 일부 음표만 옮겨져 남은 어절 수)."""
    ids = set(note_ids)
    links = state.alignment.links
    if state.is_empty or not ids or not links:
        return state, LyricsState(), 0
    keep_lines, moved_lines, partial = [], [], 0
    for ln in state.text.lines:
        keep, moved = [], []
        for w in ln.words:
            linked = {lk.note_id for s in w.syllables for lk in links.get(s.id, ())}
            if linked and linked <= ids:
                moved.append(w)
            else:
                partial += bool(linked & ids)
                keep.append(w)
        if moved:
            moved_lines.append(LyricLine(new_id(), " ".join(w.text for w in moved), tuple(moved), ln.origin, ln.review))
            if keep:
                keep_lines.append(replace(ln, text=" ".join(w.text for w in keep), words=tuple(keep)))
        else:
            keep_lines.append(ln)
    if not moved_lines:
        return _drop_links(state, ids), LyricsState(), partial
    rest = _drop_links(_with_lines(state, keep_lines), ids).with_history("다른 성부로 가사 이동", f"{len(moved_lines)}줄")
    return rest, _with_lines(LyricsState(replace(state.text), state.alignment, None, (), state.pronunciation,
                                          guard=LyricGuard(locks=state.guard.locks, langs=state.guard.langs)), moved_lines), partial


def put(state: LyricsState, moved: LyricsState) -> LyricsState:
    """moved의 줄을 시간 순서에 맞는 자리에 끼워 넣는다. 있던 줄의 순서는 바꾸지 않는다."""
    if moved.text.is_empty:
        return state
    if state.text.is_empty:
        lines = list(moved.text.lines)
    else:
        lines = list(state.text.lines)
        starts = [_line_start(state, ln) for ln in lines]
        for ln in moved.text.lines:
            t = _line_start(moved, ln)
            pos = len(lines)
            if t is not None:
                pos = next((i for i, s in enumerate(starts) if s is not None and s > t), len(lines))
            lines.insert(pos, ln)
            starts.insert(pos, t)
    a, b = state.alignment, moved.alignment
    al = replace(a, timings={**a.timings, **b.timings}, links={**a.links, **b.links}, melisma={**a.melisma, **b.melisma})
    keys = {(e.key, e.scope) for e in state.pron_dictionary}
    extra = tuple(e for e in moved.pron_dictionary if (e.key, e.scope) not in keys)
    lang = state.text.language or moved.text.language
    return replace(state, text=replace(state.text, language=lang, lines=tuple(lines)), alignment=al,
                   pronunciation={**state.pronunciation, **moved.pronunciation},
                   pron_dictionary=state.pron_dictionary + extra,
                   guard=replace(state.guard, locks=state.guard.locks | moved.guard.locks, langs={**state.guard.langs, **moved.guard.langs})).with_history("다른 성부에서 가사 받음", f"{len(moved.text.lines)}줄")


def copy_range(main: LyricsState, start: float, end: float) -> LyricsState:
    """메인 가사에서 [start, end]에 절반 이상 걸치는 어절만 새 id로 복사한다. 시간은 가져오되(출처 그대로) 음표 연결은 버린다.
    시간이 없는 어절은 어디에서 부르는지 모르므로 넣지 않는다."""
    lines, timings, prons = [], {}, {}
    for ln in main.text.lines:
        words = []
        for w in ln.words:
            ts = [main.alignment.timing(s.id) for s in w.syllables]
            ts = [t for t in ts if t.aligned]
            if not ts:
                continue
            a, b = min(t.start for t in ts), max(t.end for t in ts)
            if min(b, end) - max(a, start) < 0.5 * (b - a):
                continue
            syls = []
            for s in w.syllables:
                sid = new_id()
                syls.append(replace(s, id=sid))
                t = main.alignment.timing(s.id)
                if t.aligned:
                    timings[sid] = SyllableTiming(t.start, t.end, t.confidence, t.start_source, t.end_source, False, t.stale)
                p = main.pronunciation.get(s.id)
                if p is not None:
                    prons[sid] = replace(p, syllable_id=sid)
            words.append(replace(w, id=new_id(), syllables=tuple(syls)))
        if words:
            lines.append(LyricLine(new_id(), " ".join(w.text for w in words), tuple(words), "manual"))
    text = replace(main.text, lines=tuple(lines))
    out = LyricsState(text, Alignment(timings=timings), None, (), prons, main.pron_dictionary)
    return out.with_history("메인 가사에서 복사", f"{start:.2f}~{end:.2f}초") if lines else LyricsState()
