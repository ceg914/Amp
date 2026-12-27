"""v0.7.6 성부 가사 화면: 원문·잠금·지운 가사, 명령 한 번과 실행 취소, 저장하고 다시 열기."""

import pytest

from amp.lyrics import guard as GD
from amp.lyrics import linking, ops, raw
from amp.project import harmony_io as HIO
from tests.ui.test_harmony_ui import win  # noqa: F401

RAW = "  가 나  Ｄa \n\n라 마  "


@pytest.fixture
def words(win):  # noqa: F811
    h = win.harmony
    h.set_active(True)
    h.select_voice(h.current().voices[0].voice_id)
    h.show_page(h.lyrics_page)
    assert h.apply_lyrics(RAW)
    return win


def sids(h, *texts):
    return [next(s.id for s in h.doc.lyrics.text.syllables if s.text == t) for t in texts]


def test_editor_keeps_what_was_typed(qtbot, words):
    h, p = words.harmony, words.harmony.lyrics_page
    assert p.text.toPlainText() == RAW and raw.original(h.doc.lyrics) == RAW
    assert [s.text for s in h.doc.lyrics.text.syllables] == ["가", "나", "Da", "라", "마"]
    before = h.doc.lyrics
    p.apply.click()  # 고치지 않고 '적용'을 눌러도 바뀌지 않는다
    assert h.doc.lyrics is before
    h.apply_lyrics("  가 나  Ｄa ")
    assert [r.text for r in h.doc.lyrics.guard.removed] == ["라 마"]
    words.undo_group.undo()
    assert h.doc.lyrics is before
    qtbot.waitUntil(lambda: p.text.toPlainText() == RAW, timeout=3000)
    words.undo_group.redo()
    qtbot.waitUntil(lambda: p.text.toPlainText() == "  가 나  Ｄa ", timeout=3000)


def test_crlf_original_is_not_rewritten_by_the_editor(qtbot, words):
    h = words.harmony
    h.doc.push_lyrics(GD.set_text(h.doc.lyrics, "가\r\n나\xa0다"), "파일에서")
    qtbot.waitUntil(lambda: h.lyrics_page.text.toPlainText() == "가\n나 다", timeout=3000)
    h.lyrics_page.apply.click()
    assert raw.original(h.doc.lyrics) == "가\r\n나\xa0다"


def test_locked_syllable_stops_every_way_of_changing_it(words):
    h = words.harmony
    ns = h.doc.score.notes()
    ids = [s.id for s in h.doc.lyrics.text.syllables]
    h.doc.push_lyrics(linking.link_sequential(h.doc.lyrics, ids[:3], ns[:3]), "잇기")
    h.doc.push_lyrics(ops.set_times(h.doc.lyrics, {ids[0]: (1.0, 1.4)}), "시각")
    h.doc.push_lyrics(GD.lock(h.doc.lyrics, ids[:1]), "잠금")
    before, region, said, count = h.doc.lyrics, h.current(), [], h.space().stack.count()
    h.error = said.append
    assert not h.apply_lyrics("나 다")
    h._guard(lambda: h.doc.delete_notes([ns[0].id]))
    from dataclasses import replace
    assert not h.push(replace(region, voices=region.voices[1:]), "성부 지우기")
    assert h.doc.lyrics is before and h.current() is region and h.space().stack.count() == count
    assert len(said) == 3 and all("잠근 음절이 바뀝니다: '가'" in s for s in said)
    h.doc.delete_notes([ns[1].id])  # 다른 음표는 지울 수 있다
    assert len(h.doc.score.notes()) == len(ns) - 1


def test_lock_alone_is_one_command_and_survives_reopen(words, make_window):
    h = words.harmony
    n = h.space().stack.count()
    assert h.doc.push_lyrics(GD.lock(h.doc.lyrics, sids(h, "나")), "음절 잠금")
    assert h.space().stack.count() == n + 1 and words.doc.is_dirty
    want = h.doc.lyrics.guard
    assert words.save()
    st = HIO.load(words.session.folder.paths.harmony, []).regions[0].voices[0].lyrics
    assert st.guard == want
    words.undo_group.undo()
    assert not h.doc.lyrics.guard.locks
