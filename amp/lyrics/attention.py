"""성부 가사에서 사용자가 확인할 음절과 그 까닭 (v0.7.6). 점수를 매기지 않고 무엇이 비었는지만 적는다. Qt 비의존."""

from __future__ import annotations

from amp.core.model import Note
from amp.lyrics import linking
from amp.lyrics.model import LyricsState
from amp.lyrics.pronunciation import candidates

NO_TIME, STALE_TIME, NO_NOTE, FAR, CROWDED = "시각 없음", "글자가 바뀌어 시각을 다시 봐야 함", "이은 음표 없음", "음표가 음절 시각에서 떨어져 있음", "한 음표에 음절이 여럿"
NO_PRON, UNSURE, SEVERAL, STALE_PRON = "읽는 소리를 모름", "발음이 확실하지 않음", "사전에 발음이 여럿", "직접 정한 발음을 다시 봐야 함"
TIMES, LINKS, PRONS = (NO_TIME, STALE_TIME), (NO_NOTE, FAR, CROWDED), (NO_PRON, UNSURE, SEVERAL, STALE_PRON)


def of(state: LyricsState, notes: list[Note]) -> dict[str, list[str]]:
    """음절 id → 확인할 까닭. 잠근 음절은 이미 정한 것이라 뺀다."""
    by_id = {n.id: n for n in notes}
    here: dict[str, int] = {}
    for sid in state.text.index:
        for nid in state.alignment.linked_notes(sid):
            here[nid] = here.get(nid, 0) + 1
    out = {}
    for s in state.text.syllables:
        if s.id in state.guard.locks:
            continue
        t, links, e, why = state.alignment.timing(s.id), state.alignment.links.get(s.id, ()), state.pronunciation.get(s.id), []
        if not t.aligned:
            why.append(NO_TIME)
        elif t.stale:
            why.append(STALE_TIME)
        ns = [by_id[k.note_id] for k in links if k.note_id in by_id]
        if notes and not ns:
            why.append(NO_NOTE)
        elif ns and not all(k.confirmed for k in links):
            if t.aligned and all(max(n.start - t.end, t.start - n.end) > linking.FAR_S for n in ns):
                why.append(FAR)
            if any(here[n.id] > 1 for n in ns):
                why.append(CROWDED)
        if e is None or e.status == "unavailable" and not e.user_edited:
            why.append(NO_PRON)
        elif e.stale:
            why.append(STALE_PRON)
        elif e.status == "uncertain" and not e.user_edited:
            why.append(UNSURE)
        elif candidates.several(state, s.id):
            why.append(SEVERAL)
        if why:
            out[s.id] = why
    return out
