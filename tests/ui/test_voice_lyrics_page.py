"""v0.7.6 '가사 인식' 쪽: 성부마다 자기 소리로 도는지(T61), 듣고 확인하기, 여러 성부와 취소(T78), 초안 비교와 넣기(T64·T67·T75), 늦게 온 결과(T78), 모델 없이 쓰기(T62).

인식·정렬 모델은 가짜다. 다만 가짜는 넘겨받은 파형의 높이를 재어 답하므로, 다른 성부의 소리를 넘기면 답도 다르다. 실제 모델 확인은 tests/test_voice_lyrics_real.py에 따로 있다."""

import json
import threading
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtWidgets import QMessageBox

from amp.app.widgets import voice_lyrics_page as VP
from amp.engine.harmony import lyric_plan as LP
from amp.engine.worker_client import WorkerError
from amp.lyrics import draft as DR
from amp.lyrics import engine as LE
from amp.lyrics import raw
from amp.project import voice_lyrics as VS
from tests.test_lyrics import FakeRunner
from tests.test_voice_lyrics import tone
from tests.ui.test_harmony_ui import snapshot, win  # noqa: F401
from tests.ui.test_separation_ui import ROWS, add, settle

HIGH, LOW = "높은 소리", "낮은 노래"


class Ears:
    """작업 프로세스 대신. 파형의 높이를 재어 높은 성부면 HIGH, 낮은 성부면 LOW라고 답한다."""

    def __init__(self):
        self.calls, self.heard, self.gate, self.fail = [], [], None, set()

    def __call__(self, command, args, progress=None, token=None, numba=None):
        self.calls.append(command)
        if command == "asr":
            y, sr = sf.read(args["input"], dtype="float32")
            k = np.abs(np.fft.rfft(y))
            what = HIGH if np.argmax(k) * sr / len(y) > 460 else LOW
            self.heard.append(what)
            if self.gate is not None and len(self.heard) == self.gate[0]:
                self.gate[1].set()
                assert self.gate[2].wait(10)
                token.raise_if_cancelled()
            if what in self.fail:
                raise WorkerError("oom_ram", "메모리가 부족합니다")
            assert args["allow_download"] is False
            a, b = what.split()
            words = [{"text": " " + a, "start": 0.7, "end": 1.6, "probability": 0.9}, {"text": " " + b, "start": 1.7, "end": 2.5, "probability": 0.9}]  # 앞 여유가 없는 입력: 0초 = 0.8초
            seg = {"start": 0.7, "end": 2.5, "text": what, "avg_logprob": -0.2, "no_speech_prob": 0.1, "compression_ratio": 1.0, "activity": 0.9, "words": words}
            Path(args["out_dir"], "asr.json").write_text(json.dumps({"model": "turbo", "language": "ko", "device": "cpu", "segments": [seg]}), encoding="utf-8")
            return {}
        return FakeRunner(["nop", "eun", "so", "ri"], [0.7, 1.2, 1.7, 2.1], 3.2)(command, args, progress, token, numba)


@pytest.fixture
def ears(monkeypatch):
    e = Ears()
    monkeypatch.setattr(LE, "run_worker", e)
    return e


def sung(w, start=0.8, end=4.0):
    """배음이 있는 소리. 순음에 가까우면 허밍으로 보고 처음에 고르지 않는다."""
    sr = w.session.audio.sample_rate
    y = np.zeros((5, round(end * sr) - round(start * sr)), np.float32)
    for slot, spans in ROWS:
        for a, b, f in spans:
            x = tone(f, b - a, sr)
            i = round((a - start) * sr)
            y[slot, i:i + len(x)] = x[:y.shape[1] - i]
    return add(w, start, end, waves=y, doubts=[])


@pytest.fixture
def vl(qtbot, win, monkeypatch, ears):  # noqa: F811
    monkeypatch.setattr(win.session, "lyrics_install_status", lambda: {"whisper": True, "torch": True, "whisper_models": ["large-v3-turbo"], "mms": True, "models_dir": ""})
    sung(win)
    h = win.harmony
    h.sep.reload()
    h.set_active(True)
    h.show_page(h.voice_lyrics.page)
    settle(qtbot, win)
    return h.voice_lyrics


def sure(c):
    """들어 보고 확인한 것으로."""
    for i in range(len(c.inputs)):
        c.page.voices.selectRow(i)
        c.hear()
        c.confirm()
        c.hear()


def go(qtbot, c, *rows):
    if rows:
        c._picked = {c.ctl.current().voices[i].voice_id for i in rows}
        c.refresh()
    c.run()
    settle(qtbot, c.w)


def texts(c):
    return {d.voice_name: d.lyrics.text.text for d in c.items}


def test_shows_what_will_be_used_and_asks_to_listen_first(qtbot, vl):
    c, p, h = vl, vl.page, vl.ctl
    assert [p.voices.item(r, 0).text() for r in range(p.voices.rowCount())] == [v.name for v in h.current().voices]
    assert "슬롯 3 · S0" in p.voices.item(0, 1).text() and "슬롯 1 · S0" in p.voices.item(1, 1).text()  # 높은 성부 = 슬롯 3
    d = p.detail.text()
    assert all(x in d for x in (h.current().name, "슬롯 3", "S0", "0.80~4.00초", "자동", "가사 인식"))
    assert p.voices.item(0, 2).text() == VP.CHECK and p.doubt.isVisible() and "자동으로 이었고" in p.doubt.text()
    assert not p.confirm.isEnabled()  # 듣기 전에는 확인할 수 없다
    c.run()
    assert c.handle is None and "듣고 확인" in p.status.text() and not c.items
    c.hear()
    assert h.sep.listen.mode == "voices" and h.sep.listen.state(2)["solo"] and not h.sep.listen.state(0)["solo"] and p.confirm.isEnabled()
    c.confirm()
    assert p.voices.item(0, 2).text() == VP.READY and p.voices.item(1, 2).text() == VP.CHECK and not p.doubt.isVisible()
    c.hear()
    assert h.sep.listen.mode == "off"
    h.sep.set_mapping(2, h.current().voices[1].voice_id)  # 대응을 바꾸면 확인도 처음부터다. 직접 정한 대응은 다시 묻지 않는다
    c.refresh()
    assert p.voices.item(0, 2).text() == VP.NONE and "이어진 분리 슬롯이 없습니다" in p.detail.text()


def test_t61_t78_each_voice_gets_its_own_sound_and_draft(qtbot, vl, ears):
    c, h = vl, vl.ctl
    sure(c)
    before, count = snapshot(c.w), h.space().stack.count()
    region = h.current()
    go(qtbot, c, 0, 1)
    assert ears.heard == [HIGH, LOW]
    assert texts(c) == {region.voices[0].name: HIGH, region.voices[1].name: LOW}
    assert "초안 2개를 보관했습니다" in c.page.status.text()
    assert h.current() is region and h.space().stack.count() == count and snapshot(c.w) == before  # 만들기만 했다
    assert c.draft.voice_id == h.voice_id and len(VS.listing(c.w.session.folder.paths.harmony)) == 2
    go(qtbot, c, 0)
    assert ears.heard == [HIGH, LOW]  # 같은 소리는 다시 인식하지 않는다


def test_t78_one_failure_and_cancel_keep_the_finished_draft(qtbot, vl, ears):
    c = vl
    sure(c)
    ears.fail = {HIGH}
    go(qtbot, c, 0, 1)
    assert list(texts(c).values()) == [LOW] and "실패" in c.page.status.text() and "메모리" in c.page.status.text()
    VS.remove(c.w.session.folder.paths.harmony, c.items[0].draft_id)
    ears.fail, ears.heard = set(), []
    ears.gate = (1, threading.Event(), threading.Event())  # 두 번째 성부는 캐시에 있으니 첫 성부에서 멈춘다
    c._picked = {v.voice_id for v in c.ctl.current().voices}
    c.refresh()
    c.run()
    qtbot.waitUntil(ears.gate[1].is_set, timeout=10_000)
    c.page.cancel.click()
    ears.gate[2].set()
    settle(qtbot, c.w)
    qtbot.waitUntil(lambda: "취소했습니다" in c.page.status.text(), timeout=5000)
    assert c.items == [] and not list((c.w.session.folder.paths.harmony / VS.DRAFTS).glob("*"))
    ears.gate = None
    go(qtbot, c, 0, 1)  # 다시 하면 된다
    assert sorted(texts(c).values()) == sorted([HIGH, LOW])


def test_t75_default_is_keep_and_apply_is_one_undo(qtbot, vl, ears):
    c, p, h = vl, vl.page, vl.ctl
    sure(c)
    go(qtbot, c, 0)
    assert p.plan.rowCount() == 1 and p.plan.item(0, 0).text() == "+ 새 가사" and VP.checked(p.plan) == [c.plan.rows[0].key]
    assert "음절 0→4" in p.counts.text() and "줄 0→1" in p.counts.text() and p.keep.property("primary")
    region, other = h.current(), h.current().voices[1]
    p.keep.click()
    assert c.draft is None and h.current() is region and len(c.items) == 1
    c.open_draft(c.items[0].draft_id)
    p.apply.click()
    v = h.current().voices[0]
    assert v.lyrics.text.text == HIGH and h.current().voices[1].lyrics is other.lyrics and h.current().voices[1].notes == other.notes and [r.kind for r in c.plan.rows] == [LP.SAME]
    assert not p.apply.isEnabled()
    linked = sum(bool(x) for x in v.lyrics.alignment.links.values())
    assert linked and [v.lyrics.alignment.timing(s.id).start for s in v.lyrics.text.syllables] == pytest.approx([1.5, 2.0, 2.5, 2.9], abs=0.03)  # 입력의 0초 = 0.8초
    c.w.undo_group.undo()
    assert h.current().voices[0].lyrics.text.is_empty and h.current().voices[0].notes == region.voices[0].notes
    c.refresh()
    assert not p.stale.isVisible() or "바뀌었습니다" in p.stale.text()
    c.w.undo_group.redo()
    assert h.current().voices[0].lyrics.text.text == HIGH


def test_t67_typed_words_are_only_a_conflict_and_need_a_yes(qtbot, vl, monkeypatch):
    c, p, h = vl, vl.page, vl.ctl
    sure(c)
    go(qtbot, c, 0)
    p.apply.click()
    h.apply_lyrics("깊은 바다")  # 같은 자리를 직접 고쳤다
    from amp.lyrics import ops
    ids = [s.id for s in h.doc.lyrics.text.syllables]
    h.doc.push_lyrics(ops.set_times(h.doc.lyrics, dict(zip(ids, [(1.5, 2.0), (2.0, 2.5), (2.5, 2.9), (2.9, 3.3)]))), "시각")
    c.refresh()
    assert "바뀌었습니다" in p.stale.text() and not p.apply.isEnabled()  # 오래된 표로는 넣을 수 없다
    c.open_draft(c.draft.draft_id)
    assert [r.kind for r in c.plan.rows] == [LP.CONFLICT] and not c.on and "그대로입니다" in p.counts.text()
    p.plan.item(0, 0).setCheckState(p.voices.item(0, 0).checkState().Checked)
    assert c.on and p.apply.isEnabled()
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: asked.append(a[2]) or QMessageBox.StandardButton.No)
    p.apply.click()
    assert asked and "깊은 바다" in asked[0] and h.doc.lyrics.text.text == "깊은 바다"
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    p.apply.click()
    assert h.doc.lyrics.text.text == HIGH
    c.w.undo_group.undo()
    assert h.doc.lyrics.text.text == "깊은 바다"


def test_t64_aligning_keeps_the_words_and_never_calls_whisper(qtbot, vl, ears):
    c, p, h = vl, vl.page, vl.ctl
    sure(c)
    h.apply_lyrics("높은  소리")
    before = h.doc.lyrics
    p.job.setCurrentIndex(p.job.findData(DR.ALIGN))
    assert not p.language.isVisible() and p.target.isVisible()
    go(qtbot, c, 0)
    assert ears.calls and "asr" not in ears.calls
    assert h.doc.lyrics is before and c.draft.kind == DR.ALIGN and [r.kind for r in c.plan.rows] == [LP.TIME] * 4
    p.apply.click()
    now = h.doc.lyrics
    assert [s.id for s in now.text.syllables] == [s.id for s in before.text.syllables] and raw.original(now) == "높은  소리"
    assert all(now.alignment.timing(s.id).aligned for s in now.text.syllables)


def test_t78_result_is_dropped_when_the_project_or_voice_is_gone(qtbot, vl, ears, make_window, song):
    c, h = vl, vl.ctl
    sure(c)
    harmony = c.w.session.folder.paths.harmony
    ears.gate = (1, threading.Event(), threading.Event())
    c.run()
    qtbot.waitUntil(ears.gate[1].is_set, timeout=10_000)
    vid = h.current().voices[0].voice_id
    from dataclasses import replace
    h.push(replace(h.current(), voices=h.current().voices[1:]), "성부 지우기")
    ears.gate[2].set()
    settle(qtbot, c.w)
    qtbot.waitUntil(lambda: "지웠습니다" in c.page.status.text(), timeout=5000)
    assert VS.listing(harmony) == [] and h.current().index(vid) < 0
    c.w.undo_group.undo()
    ears.heard, ears.gate = [], (1, threading.Event(), threading.Event())
    c._picked = {h.current().voices[1].voice_id}
    c.refresh()
    c.run()
    qtbot.waitUntil(ears.gate[1].is_set, timeout=10_000)
    for f in harmony.glob("separations/*/slot_*.wav"):  # 도는 동안 파형이 다른 것으로 바뀌었다
        f.write_bytes(f.read_bytes()[:-4])
    ears.gate[2].set()
    settle(qtbot, c.w)
    qtbot.waitUntil(lambda: "저장할 때와 다릅니다" in c.page.status.text(), timeout=5000)
    assert VS.listing(harmony) == []


def test_common_draft_is_separate_and_needs_a_yes(qtbot, vl, ears, monkeypatch):
    c, p, h = vl, vl.page, vl.ctl
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: asked.append(a[2]) or QMessageBox.StandardButton.No)
    p.common.click()
    settle(qtbot, c.w)
    assert asked and not ears.calls and not c.items
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    p.common.click()
    settle(qtbot, c.w)
    d = c.items[0]
    assert d.common and d.voice_id == "" and "공통 초안" in p.info.text() and p.into_row.isVisible()
    p.into.setCurrentIndex(1)
    p.into.activated.emit(1)
    assert c.plan.voice_id == h.current().voices[1].voice_id


def test_t62_without_models_or_sound_typing_still_works(qtbot, win, monkeypatch, ears):  # noqa: F811
    h = win.harmony
    monkeypatch.setattr(win.session, "lyrics_install_status", lambda: {"whisper": False, "torch": False, "whisper_models": [], "mms": False, "models_dir": ""})
    h.set_active(True)
    h.show_page(h.voice_lyrics.page)
    c, p = h.voice_lyrics, h.voice_lyrics.page
    assert "패키지가 없습니다" in p.model_state.text() and p.voices.item(0, 2).text() == VP.NONE and "직접 입력" in p.detail.text() and not p.common.isEnabled()
    c.run()
    assert "실행하지 않았습니다" in p.status.text() and not ears.calls
    add(win, doubts=[])
    h.sep.reload()
    c.refresh()
    sure(c)
    c.run()
    assert "패키지가 없습니다" in p.status.text() and not ears.calls
    monkeypatch.setattr(win.session, "lyrics_install_status", lambda: {"whisper": True, "torch": True, "whisper_models": [], "mms": False, "models_dir": ""})
    seen = []
    monkeypatch.setattr(c, "_allow", lambda need: seen.append(need))
    c.run()
    assert seen and "MIT" in seen[0][0] and "CC BY-NC" in seen[0][1] and not ears.calls and "모델이 없어" in p.status.text()
    assert h.apply_lyrics("직접 쓴 가사") and h.doc.lyrics.text.text == "직접 쓴 가사"
    p.job.setCurrentIndex(p.job.findData(DR.BOUNDS))  # 경계 검토는 모델 없이 된다
    from amp.lyrics import linking
    h.doc.push_lyrics(linking.times_from_links(linking.link_sequential(h.doc.lyrics, [s.id for s in h.doc.lyrics.text.syllables][:3], h.doc.score.notes()), [s.id for s in h.doc.lyrics.text.syllables][:3], {n.id: n for n in h.doc.score.notes()}), "잇기")
    st = h.doc.lyrics
    h.doc.push_lyrics(replace(st, alignment=st.alignment.with_timings({i: replace(t, start=t.start + 0.05, end=t.end - 0.12) for i, t in st.alignment.timings.items() if t.aligned})), "짧게")
    c.run()
    settle(qtbot, win)
    assert c.items and c.items[0].kind == DR.BOUNDS
    both = {r.key: r for r in c.plan.rows if r.kind == LP.TIME}  # 시작과 끝 가운데 한쪽만 넣을 수도 있다
    assert both and not p.part.isHidden()
    p.part.setCurrentIndex(p.part.findData(LP.END))
    p.part.activated.emit(p.part.currentIndex())
    ends = {r.key: r for r in c.plan.rows if r.kind == LP.TIME}
    assert ends and all(r.new == (r.old[0], both[k].new[1]) for k, r in ends.items()) and not c.on


def test_drafts_and_choices_come_back_after_reopen(qtbot, vl, make_window):
    c, h = vl, vl.ctl
    sure(c)
    go(qtbot, c, 0)
    c.page.apply.click()
    w, root = c.w, str(c.w.session.folder.root)
    assert w.save()
    want = h.current().voices[0].lyrics
    settle(qtbot, w)
    w.close()
    w2 = make_window()
    assert w2.session.open_folder(root)
    settle(qtbot, w2)
    c2 = w2.harmony.voice_lyrics
    w2.harmony.show_page(c2.page)
    assert w2.harmony.current().voices[0].lyrics.text.text == HIGH and w2.harmony.current().voices[0].lyrics.guard.applied == want.guard.applied
    assert [d.draft_id for d in c2.items] == [d.draft_id for d in c.items]
    c2.open_draft(c2.items[0].draft_id)
    assert [r.kind for r in c2.plan.rows] == [LP.SAME]


def test_t75_two_drafts_side_by_side_change_nothing(qtbot, vl, monkeypatch):
    """성부 사이·초안 사이 비교. 같은 때의 글자를 나란히 놓기만 한다."""
    from amp.app.widgets.voice_text_dialogs import CompareDraftsDialog

    c, seen = vl, []
    sure(c)
    c.refresh()
    assert not c.page.compare.isEnabled()  # 견줄 초안이 없다
    go(qtbot, c, 0, 1)
    before, region = snapshot(c.w), c.ctl.current()

    def look(d):
        d._show()
        seen.append(([d.table.item(r, k).text() for r in range(d.table.rowCount()) for k in (1, 2, 3)], d.result.text(), d.other.count()))
        assert not d.grab().isNull()
        return 0
    monkeypatch.setattr(CompareDraftsDialog, "exec", look)
    assert c.page.compare.isEnabled()
    c.page.compare.click()
    (cells, result, n), = seen
    assert n == 1 and HIGH in cells and LOW in cells and "≠ 다름" in cells and "판단하지 않습니다" in result
    assert snapshot(c.w) == before and c.ctl.current() is region


def test_t112_where_to_listen_again_is_the_users_choice(qtbot, vl, ears):
    """빠진 데 다시 듣기 (v0.8.1): 고른 값이 작업까지 가고, 고르지 않으면 앱의 기본을 따른다."""
    from amp.lyrics import budget as BG

    c, p = vl, vl.page
    sure(c)
    assert bool(p.second.currentData()) == BG.DEFAULT.thin and c.options(DR.ASR).budget.thin == BG.DEFAULT.thin
    assert c.w.settings.value("voice_lyrics/second") is None  # 고르지 않은 값은 적어 두지 않는다
    p.second.setCurrentIndex(p.second.findData(int(not BG.DEFAULT.thin)))
    p.second.activated.emit(p.second.currentIndex())
    assert c.options(DR.ASR).budget.thin is not BG.DEFAULT.thin and int(c.w.settings.value("voice_lyrics/second")) == int(not BG.DEFAULT.thin)
