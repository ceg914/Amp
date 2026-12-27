"""v0.7.6 '성부 가사' 쪽: 연결·나누기 명령(T69), 발음 후보·언어·사전(T70~T73), 성부 간 복사(T75), 확인할 음절, 위 파형."""

import pytest
from PySide6.QtWidgets import QDialog, QInputDialog, QMessageBox

from amp.app.pron_dictionary_dialog import COMMON, PronDictionaryDialog
from amp.app.widgets import voice_text_dialogs as VD
from amp.lyrics import guard as GD
from amp.lyrics import linking, ops, raw
from amp.lyrics.model import PronDictEntry
from amp.lyrics.pronunciation import common
from tests.ui.test_harmony_ui import win  # noqa: F401
from tests.ui.test_separation_ui import settle
from tests.ui.test_voice_lyrics_page import sung


@pytest.fixture
def page(win, tmp_path):  # noqa: F811
    common.use(tmp_path / "conf" / common.FILE)
    h = win.harmony
    h.set_active(True)
    win.right_tabs.setCurrentWidget(h.tabs)
    h.select_voice(h.current().voices[0].voice_id)
    h.show_page(h.lyrics_page)
    yield h
    common.use(None)


def ids(h, texts):
    return [next(s.id for s in h.doc.lyrics.text.syllables if s.text == t) for t in texts]


def press(h, key, texts="", notes=()):
    h.view.roll.select_ids(list(notes))
    h.lyrics_page.select(ids(h, texts))
    h.lyrics_page.buttons[key].click()


def answer(monkeypatch, yes: bool, seen: list):
    B = QMessageBox.StandardButton
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: (seen.append(a[2]), B.Yes if yes else B.No)[1])


def test_t69_link_unlink_melisma_and_fix(qtbot, page, monkeypatch):
    h, seen = page, []
    h.apply_lyrics("가 나")
    ns = sorted(h.doc.score.notes(), key=lambda n: n.start)
    links = lambda t: h.doc.lyrics.alignment.linked_notes(ids(h, t)[0])  # noqa: E731
    press(h, "link_sequential", "가나", [ns[0].id, ns[1].id])
    assert (links("가"), links("나")) == ((ns[0].id,), (ns[1].id,))
    press(h, "link_sequential", "나", [ns[1].id, ns[2].id])  # 음절 하나와 음표 둘
    assert links("나") == (ns[1].id, ns[2].id) and h.doc.lyrics.text.text == "가 나"
    press(h, "mel_set", "나", [ns[1].id, ns[2].id])
    d = h.doc.lyrics.alignment.melisma[ids(h, "나")[0]]
    assert d.kind == "melisma" and d.note_ids == (ns[1].id, ns[2].id)
    press(h, "pron_confirm", "가")
    assert h.doc.lyrics.pronunciation[ids(h, "가")[0]].user_edited
    press(h, "unlink", "가")
    assert not links("가") and h.doc.lyrics.alignment.timing(ids(h, "가")[0]).aligned  # 시각은 그대로
    press(h, "lock", "나")
    before = h.doc.lyrics
    answer(monkeypatch, True, seen)
    press(h, "unlink", "나")
    assert h.doc.lyrics is before
    qtbot.waitUntil(lambda: h.lyrics_page.buttons["lock"].text() == "잠금 풀기", timeout=3000)


def test_far_note_asks_first(page, monkeypatch):
    h, seen = page, []
    h.apply_lyrics("가 나")
    ns = sorted(h.doc.score.notes(), key=lambda n: n.start)
    a, b = ids(h, "가나")
    h.doc.push_lyrics(ops.set_times(h.doc.lyrics, {a: (ns[0].start, ns[0].end), b: (ns[1].start, ns[1].end)}), "시각")
    before = h.doc.lyrics
    answer(monkeypatch, False, seen)
    press(h, "link_sequential", "가", [ns[-1].id])
    assert h.doc.lyrics is before and len(seen) == 1 and "초 떨어진 음표입니다" in seen[0]
    answer(monkeypatch, True, seen)
    press(h, "link_sequential", "가", [ns[-1].id])
    assert h.doc.lyrics.alignment.linked_notes(a) == (ns[-1].id,)
    press(h, "link_sequential", "나", [ns[1].id])  # '가'가 뒤 음표에 이어져 있어 순서가 어긋난다
    assert "앞 음절의 음표보다 먼저" in seen[-1]


def test_t69_split_where_the_syllable_starts(page):
    h, said = page, []
    h.error = said.append
    h.apply_lyrics("가 나")
    n = sorted(h.doc.score.notes(), key=lambda n: n.start)[0]
    a, b = ids(h, "가나")
    mid = (n.start + n.end) / 2
    h.doc.push_lyrics(ops.set_times(h.doc.lyrics, {a: (n.start, mid), b: (mid, n.end)}), "시각")
    press(h, "split_at", "나")
    assert "앞 음절이 이어져 있지 않음 1개" in said[-1] and n.id in h.doc.score
    press(h, "link_sequential", "가", [n.id])
    count, total = h.space().stack.count(), len(h.doc.score.notes())
    press(h, "split_at", "나")
    x, y = (h.doc.score.get(h.doc.lyrics.alignment.linked_notes(s)[0]) for s in (a, b))
    assert (x.start, x.end, y.start, y.end) == pytest.approx((n.start, mid, mid, n.end)) and x.pitch == y.pitch == n.pitch
    assert h.space().stack.count() == count + 1 and len(h.doc.score.notes()) == total + 1
    h.w.undo_group.undo()
    assert n.id in h.doc.score and h.doc.lyrics.alignment.linked_notes(b) == ()


def test_t70_candidate_menu_and_detail(page):
    h, p = page, page.lyrics_page
    h.apply_lyrics("  담요  덮고")
    p.select(ids(h, "담"))
    assert "원문 '담'" in p.detail.text() and "발음 [다]" in p.detail.text()
    p.pron_menu.aboutToShow.emit()
    act = next(a for a in p.pron_menu.actions() if a.text().startswith("[담·뇨]"))
    n = h.space().stack.count()
    act.trigger()
    e = [h.doc.lyrics.pronunciation[i] for i in ids(h, "담요")]
    assert [x.text for x in e] == ["담", "뇨"] and all(x.user_edited for x in e) and h.space().stack.count() == n + 1
    assert raw.original(h.doc.lyrics) == "  담요  덮고"
    p.select(ids(h, "담"))
    p.pron_menu.aboutToShow.emit()
    assert any(a.text().startswith("✓ [담·뇨]") for a in p.pron_menu.actions())


def test_only_check_hides_finished_syllables(page):
    h, p = page, page.lyrics_page
    h.apply_lyrics("가 3")
    ns = sorted(h.doc.score.notes(), key=lambda n: n.start)
    press(h, "link_sequential", "가", [ns[0].id])
    h._refresh_lyrics()
    p.only_check.setChecked(True)
    assert [p.syllables.isRowHidden(r) for r in range(2)] == [True, False]
    assert p.only_check.text() == "확인할 음절만 (1)" and p.syllables.item(1, 5).text().endswith("!") and "읽는 소리를 모름" in p.syllables.item(1, 5).toolTip()


def test_t73_dictionary_previews_and_leaves_other_voices(qtbot, page, monkeypatch):
    h, w = page, page.w
    v = h.current().voices
    h.apply_lyrics("소나 바다")
    h.select_voice(v[1].voice_id)
    h.apply_lyrics("소나")
    other = h.doc
    h.select_voice(v[0].voice_id)
    said = lambda d: "".join(d.lyrics.pronunciation[s.id].text for s in d.lyrics.text.syllables)  # noqa: E731
    dlg = PronDictionaryDialog((), w, "", common=(), preview=w.vocal.preview_text)
    dlg.show_book(COMMON)
    dlg.add_entry("소나", "보나")
    assert "지금 성부: 자동 발음 1개가 바뀝니다 (소나: 소→보)" in dlg.effect.text() and said(h.doc) == "소나바다"
    assert dlg.copy_rows([0]) == 1 and [e.key for e in dlg.entries()] == ["소나"]
    dlg.show_book("project")
    dlg.remove_rows([0])
    assert w.vocal.apply_dictionary(dlg.entries(), dlg.common_entries())
    assert said(h.doc) == "보나바다" and [e.source for e in common.entries()] == ["직접 입력"]
    assert said(other) == "소나"  # 다른 성부는 사용자가 다시 계산할 때만
    h.select_voice(v[1].voice_id)
    assert not h.lyrics_page.dict_note.isHidden()
    shown = []
    monkeypatch.setattr(VD.PronPlanDialog, "exec", lambda self: (shown.append([self.table.item(0, c).text() for c in range(5)]), QDialog.DialogCode.Rejected)[1])
    assert not h.voice_text.recalculate() and shown == [["소", "소나", "소", "보", "사용자 공통 사전"]] and said(other) == "소나"
    monkeypatch.setattr(VD.PronPlanDialog, "exec", lambda self: QDialog.DialogCode.Accepted)
    assert h.voice_text.recalculate() and said(other) == "보나"
    qtbot.waitUntil(h.lyrics_page.dict_note.isHidden, timeout=3000)
    w.undo_group.undo()
    assert said(other) == "소나"


def test_t73_stale_preview_is_not_applied(page, monkeypatch):
    h, said = page, []
    h.apply_lyrics("소나")
    common.save([PronDictEntry("소나", "보나")])
    h.error = said.append

    def edit_then_ok(self):
        h.doc.push_lyrics(GD.set_text(h.doc.lyrics, "소나 바다"), "그사이 고침")
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(VD.PronPlanDialog, "exec", edit_then_ok)
    assert not h.voice_text.recalculate() and "바꾼 것은 없습니다" in said[0]
    assert h.doc.lyrics.pronunciation[ids(h, "소")[0]].text == "소" and h.doc.lyrics.text.text == "소나 바다"


def test_t73_dialog_can_go_back_to_the_previous_reading(qtbot, win):  # noqa: F811
    dlg = PronDictionaryDialog((PronDictEntry("소나", "보나", "bo.na"),), win)
    qtbot.addWidget(dlg)
    dlg.add_entry("소나", "도나")
    assert dlg.table.item(0, 5).text() == "보나" and dlg.restore_rows([0]) == 1
    e, = dlg.entries()
    assert (e.text, e.before, e.ipa) == ("보나", "도나", "")


def copying(monkeypatch, **want):
    seen = []

    def run(self):
        seen.append((self.text_only.isChecked(), self.with_times.isEnabled(), self.then.isChecked()))
        self.with_times.setChecked(want.get("times", False))
        self.pron.setChecked(want.get("pron", False))
        self.append.setChecked(want.get("append", False))
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(VD.CopyVoiceDialog, "exec", run)
    return seen


def test_t75_copy_makes_an_independent_copy(page, monkeypatch):
    h = page
    v = h.current().voices
    h.apply_lyrics("  사랑\r\n Ｌove 3")
    a = h.doc
    n = sorted(a.score.notes(), key=lambda n: n.start)
    press(h, "link_sequential", "사랑", [n[0].id, n[1].id])
    monkeypatch.setattr(QInputDialog, "getText", lambda *_a, **_k: ("싸", True))
    press(h, "pron", "사")
    a.push_lyrics(GD.lock(a.lyrics, ids(h, "랑")), "잠금")
    src = a.lyrics
    h.select_voice(v[1].voice_id)
    b = h.doc
    seen, count = copying(monkeypatch), h.space().stack.count()
    h.lyrics_page.copy_voice.click()
    assert seen == [(True, True, True)] and h.space().stack.count() == count + 1  # 처음 값은 원문만
    assert raw.original(b.lyrics) == raw.original(src) and b.lyrics.text.lines[0].text == src.text.lines[0].text
    everything = lambda st: {x.id for ln in st.text.lines for x in (ln, *ln.words, *ln.syllables)}  # noqa: E731
    assert not everything(src) & everything(b.lyrics)
    assert not b.lyrics.guard.locks and not b.lyrics.alignment.links and not any(b.lyrics.alignment.timing(s.id).aligned for s in b.lyrics.text.syllables)
    assert b.lyrics.pronunciation[b.lyrics.text.syllables[0].id].text == "사"  # 직접 정한 발음은 고를 때만
    assert h.tabs.currentWidget() is h.voice_lyrics.page and h.voice_lyrics.page.job.currentText() == "기존 가사 시간 맞추기"
    h.w.undo_group.undo()
    assert b.lyrics.is_empty and a.lyrics is src
    h.w.undo_group.redo()
    h.apply_lyrics("다른 말")
    assert a.lyrics is src  # 복사본을 고쳐도 원본 성부는 그대로


def test_t75_time_matching_after_a_copy_is_for_the_copied_voice(page, monkeypatch):
    """전에 다른 성부를 골라 뒀어도, 복사하고 넘어가면 받은 성부만 골라져 있다."""
    h, c = page, page.voice_lyrics
    a, b = (v.voice_id for v in h.current().voices[:2])
    h.apply_lyrics("사랑")
    c._picked = {a}
    c.refresh()
    c.page.voices.selectRow(0)
    h.select_voice(b)
    copying(monkeypatch)
    assert h.voice_text.copy_from_voice()
    assert c.chosen() == [b] and c.voice_id() == b and c.page.job.currentText() == "기존 가사 시간 맞추기"


def test_t75_copy_with_times_and_append(page, monkeypatch):
    h = page
    v = h.current().voices
    h.apply_lyrics("사랑")
    n = sorted(h.doc.score.notes(), key=lambda n: n.start)
    press(h, "link_sequential", "사랑", [n[0].id, n[1].id])
    src = h.doc.lyrics
    h.select_voice(v[1].voice_id)
    h.apply_lyrics(" 바다")
    kept = ids(h, "바다")
    copying(monkeypatch, times=True, append=True)
    assert h.voice_text.copy_from_voice()
    st = h.doc.lyrics
    assert [st.text.syllable(i).text for i in kept] == ["바", "다"] and " 바다" in raw.original(st) and "사랑" in raw.original(st)
    t = [st.alignment.timing(i) for i in ids(h, "사랑")]
    assert [(x.start, x.end) for x in t] == [(src.alignment.timing(s.id).start, src.alignment.timing(s.id).end) for s in src.text.syllables] and not any(x.user_edited for x in t)
    assert not st.alignment.links  # 다른 성부의 음표를 가리키지 않는다


def test_t75_locked_target_is_not_replaced(page, monkeypatch):
    h, said = page, []
    v = h.current().voices
    h.apply_lyrics("사랑")
    h.select_voice(v[1].voice_id)
    h.apply_lyrics("바다")
    h.doc.push_lyrics(GD.lock(h.doc.lyrics, ids(h, "바")), "잠금")
    before = h.doc.lyrics
    h.error = said.append
    copying(monkeypatch)
    assert not h.voice_text.copy_from_voice() and h.doc.lyrics is before and "잠근 음절이 바뀝니다" in said[0]


def test_wave_follows_the_voice(qtbot, page):
    h, wave = page, page.w.waveform
    h.voice_text.sync_wave()
    assert wave._voice is None  # 분리 파형이 없으면 트랙 파형 그대로
    s = sung(h.w)
    h.sep.reload()
    settle(qtbot, h.w)
    h.voice_text.sync_wave()
    peaks, start, _color, label = wave._voice
    assert start == s.offset / s.sample_rate and peaks.frames == s.frames and h.current().voices[0].name in label and "S0" in label
    h.select_voice(h.current().voices[1].voice_id)
    assert wave._voice[0] is not peaks and h.current().voices[1].name in wave._voice[3]
    assert h.w.wave_label.text() == "성부 (분리)"
    wave.grab()
    h.show_page(h.voices_page)
    assert wave._voice is None
    h.show_page(h.lyrics_page)
    assert wave._voice is not None
    h.lyrics_page.show_wave.setChecked(False)
    assert wave._voice is None
    h.lyrics_page.show_wave.setChecked(True)
    h.set_active(False)
    assert wave._voice is None and h.w.wave_label.text() != "성부 (분리)"


def test_bundled_font_has_every_ipa_letter_the_app_writes(qtbot):
    from PySide6.QtGui import QRawFont

    from amp.app import theme
    from amp.lyrics import pronunciation as P
    from amp.lyrics.model import LyricsState

    st = P.sync(GD.set_text(LyricsState(), "까끼꼬 따띠 빠삐 싸씨 짜찌 가나다라마바사아자차카타파하 의 위 왜 워 웨 예 야 여 요 유 으 어 강 밤 달 각 굳 입 힘 흐 후 히 휘\nきゃ しゃ ちゃ つ ふ りゃ がっこう じ ず ひ や わ コーヒー さんか さんぽ しんあい"))
    used = set("".join(e.ipa for e in st.pronunciation.values())) | set("θðʃʒɹɚɝæɑɔʌɪʊˈˌŋdʒtʃ")
    font = QRawFont(str(theme.FONT_DIR / "Pretendard-Regular.otf"), 14.0)
    assert [c for c in sorted(used) if c != "." and not font.supportsCharacter(ord(c))] == []
    assert len(theme.mono_font().families()) == 2  # JetBrains Mono에는 없는 글자가 있어 Pretendard를 뒤에 둔다


def test_far_is_silent_when_everything_is_in_place(page):
    h = page
    h.apply_lyrics("가 나")
    ns = sorted(h.doc.score.notes(), key=lambda n: n.start)
    a, b = ids(h, "가나")
    st = ops.set_times(h.doc.lyrics, {a: (ns[0].start, ns[0].end), b: (ns[1].start, ns[1].end)})
    by = {n.id: n for n in ns}
    assert linking.far(st, [(a, [ns[0]]), (b, [ns[1]])], by) == []
    assert "고른 구간" in linking.far(st, [(b, [ns[1]])], by, (0.0, ns[1].start))[0]
