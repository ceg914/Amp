"""음절 편집 동작 (가사 레인·음절 표의 메뉴). 보컬 문서와 v0.7.4 화음 성부 문서가 같은 코드를 쓴다."""

from __future__ import annotations

from PySide6.QtWidgets import QInputDialog

from amp.core.errors import EditError
from amp.lyrics import linking, ops, pronunciation, vocal

LINK_KINDS = {"link_replace", "link_add", "link_sequential", "toggle_approach", "confirm", "unlink", "times_from_notes", "split", "merge", "clear_times"}
VOCAL_KINDS = {"pron_confirm", "pron_reset", "pron_regen", "mel_set", "mel_not", "mel_clear", "mel_add", "mel_remove", "mel_reviewed"}


def push(doc, fn, label: str, error) -> bool:
    try:
        return doc.push_lyrics(fn(doc.lyrics), label)
    except EditError as e:
        error(str(e))
        return False


def link_action(doc, notes_sel: list, kind: str, ids: list, parent, error) -> bool:
    """음표 연결·음절 나누기·합치기·시간. notes_sel은 피아노 롤에서 고른 음표. 다루지 않는 종류면 False."""
    if kind not in LINK_KINDS:
        return False
    st = doc.lyrics
    do = lambda fn, label: push(doc, fn, label, error)  # noqa: E731
    if kind in ("link_replace", "link_add"):
        if len(ids) != 1 or not notes_sel:
            error("음절 하나와 피아노 롤의 음표(여러 개 가능)를 함께 고르세요.")
            return True
        mode = "replace" if kind == "link_replace" else "add"
        do(lambda s: linking.set_links(s, ids[0], [n.id for n in notes_sel], mode=mode), "음표 연결 편집")
    elif kind == "link_sequential":
        if not notes_sel:
            error("피아노 롤에서 이을 음표를 고르세요.")
            return True

        def seq(s):
            new = linking.link_sequential(s, ids, notes_sel, set_times=False)
            untimed = [i for i in ids if not s.alignment.timing(i).aligned and new.alignment.links.get(i)]
            if untimed:
                new = linking.times_from_links(new, untimed, {n.id: n for n in notes_sel})
            return new

        do(seq, "음표와 순서대로 연결")
    elif kind == "toggle_approach":
        links = st.alignment.links.get(ids[0], ())
        marked = [lk.note_id for lk in links if lk.role == "approach"]
        if marked:
            do(lambda s: linking.set_approach(s, ids[0], marked[0], False), "접근음 표시 해제")
        else:
            notes = sorted((doc.score.get(lk.note_id) for lk in links if lk.note_id in doc.score), key=lambda n: n.start)
            if len(notes) < 2:
                error("음표가 두 개 이상 연결된 음절에서만 접근음을 지정할 수 있습니다.")
                return True
            do(lambda s: linking.set_approach(s, ids[0], notes[0].id, True), "접근음 표시")
    elif kind == "confirm":
        do(lambda s: linking.confirm_links(s, ids), "연결 확정")
    elif kind == "unlink":
        do(lambda s: linking.clear_links(s, ids), "음표 연결 지우기")
    elif kind == "times_from_notes":
        notes = {n.id: n for n in doc.score.notes()}
        do(lambda s: linking.times_from_links(s, ids, notes), "음표 시간 가져오기")
    elif kind == "split":
        syl = st.text.syllable(ids[0])
        pos, ok = QInputDialog.getInt(parent, "음절 나누기", f"'{syl.text}'에서 앞 음절의 글자 수:", max(1, len(syl.text) // 2),
                                      1, max(1, len(syl.text) - 1))
        if ok:
            do(lambda s: ops.split_syllable(s, ids[0], pos)[0], "음절 나누기")
    elif kind == "merge":
        do(lambda s: ops.merge_syllables(s, ids)[0], "음절 합치기")
    elif kind == "clear_times":
        do(lambda s: ops.clear_times(s, ids), "음절 시간 지우기")
    return True


def vocal_action(doc, groups: dict, chosen: list[str], kind: str, ids: list, error, status) -> bool:
    """발음 확정·되돌리기와 멜리스마 지정. chosen은 피아노 롤에서 고른 음표 id. 다루지 않는 종류면 False."""
    if kind not in VOCAL_KINDS:
        return False
    st = doc.lyrics
    notes_by_id = {n.id: n for n in doc.score.notes()}
    sid = ids[0]
    if kind == "pron_confirm":
        doc.push_lyrics(pronunciation.confirm(st, ids), "발음 확정")
    elif kind == "pron_reset":
        doc.push_lyrics(pronunciation.reset(st, ids), "기본 발음으로 되돌림")
    elif kind == "pron_regen":
        new, n, kept = pronunciation.regenerate(st, ids)
        doc.push_lyrics(new, "발음 다시 생성")
        status.showMessage(f"자동 발음 {n}개를 다시 만들었습니다"
                           + (f". 직접 고친 발음 {kept}개는 그대로 두었습니다('기본 발음으로'로 되돌릴 수 있음)." if kept else "."), 8000)
    elif kind == "mel_set":
        if len(chosen) < 2:
            g = groups.get(sid)
            chosen = list(g.note_ids) if g is not None else []
        if len(chosen) < 2:
            error("멜리스마로 정하려면 음표가 2개 이상 필요합니다. 피아노 롤에서 음표를 고르세요.")
            return True
        doc.push_lyrics(vocal.set_melisma(st, sid, chosen, notes_by_id), "멜리스마 지정")
    elif kind == "mel_not":
        doc.push_lyrics(vocal.set_not_melisma(st, sid), "멜리스마 해제")
    elif kind == "mel_clear":
        doc.push_lyrics(vocal.clear_decision(st, ids), "멜리스마 자동 판정으로")
    elif kind in ("mel_add", "mel_remove"):
        if not chosen:
            error("피아노 롤에서 더하거나 뺄 음표를 고르세요.")
            return True
        fn = vocal.add_notes if kind == "mel_add" else vocal.remove_notes
        doc.push_lyrics(fn(st, sid, chosen, notes_by_id, groups.get(sid)), "멜리스마 음표 추가" if kind == "mel_add" else "멜리스마 음표 빼기")
    elif kind == "mel_reviewed":
        doc.push_lyrics(vocal.mark_reviewed(st, ids), "멜리스마 판정 확인")
    return True
