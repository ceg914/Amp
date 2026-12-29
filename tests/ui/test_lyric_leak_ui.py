"""v0.8.0 성부 사이 누설 화면 (T105·T106). 인식은 가짜고 소리의 근거는 진짜 파형에서 잰다."""

import numpy as np
import pytest

from amp.engine.harmony import lyric_leak as LL
from amp.lyrics import engine as LE
from amp.project import voice_lyrics as VS
from tests.ui.test_harmony_ui import snapshot, win  # noqa: F401
from tests.ui.test_separation_ui import ROWS, add, settle
from tests.ui.test_voice_lyrics_page import HIGH, Ears, go, sure
from tests.test_voice_lyrics import tone


def scene(qtbot, win, monkeypatch, leak: bool):  # noqa: F811
    """leak면 둘째 성부의 슬롯에는 첫 성부의 소리만 작게 들어 있다."""
    ears = Ears()
    monkeypatch.setattr(LE, "run_worker", ears)
    monkeypatch.setattr(win.session, "lyrics_install_status", lambda: {"whisper": True, "torch": True, "whisper_models": ["large-v3-turbo"], "mms": True, "models_dir": ""})
    sr = win.session.audio.sample_rate
    y = np.zeros((5, round(4.0 * sr) - round(0.8 * sr)), np.float32)
    for slot, spans in ROWS:
        for a, b, f in spans:
            x = tone(f, b - a, sr)
            i = round((a - 0.8) * sr)
            y[slot, i:i + len(x)] = x[:y.shape[1] - i]
    if leak:
        y[0] = 0.15 * y[2]
    add(win, 0.8, 4.0, waves=y, doubts=[])
    h = win.harmony
    h.sep.reload()
    h.set_active(True)
    h.show_page(h.voice_lyrics.page)
    settle(qtbot, win)
    c = h.voice_lyrics
    sure(c)
    return c, ears


def find(qtbot, c, vid):
    c.open_draft(next(d.draft_id for d in c.items if d.voice_id == vid))
    c.find_leaks()
    settle(qtbot, c.w)


def test_a_leaked_line_is_shown_with_evidence_and_left_out(qtbot, win, monkeypatch):  # noqa: F811
    c, ears = scene(qtbot, win, monkeypatch, True)
    p, region = c.page, c.ctl.current()
    go(qtbot, c, 0, 1)
    assert ears.heard == [HIGH, HIGH]
    a, b = (v.voice_id for v in region.voices[:2])
    before = snapshot(win)
    c.open_draft(next(d.draft_id for d in c.items if d.voice_id == b))
    line = c.plan.rows[0].key
    c.on, c.touched = {line}, set()  # 고른 상태에서 시작한다
    c.find_leaks()
    settle(qtbot, win)
    v = c.leaks[line]
    assert v.kind == LL.LEAK and v.other == a and line not in c.on and "넣기에서 뺐습니다" in p.leak_state.text()
    assert p.leaks.item(0, 0).text() == "누설 의심" and p.leaks.item(0, 2).text() == region.voices[0].name
    p.leaks.selectRow(0)
    assert "dB 작습니다" in p.leak_why.text() and "틀릴 수 있습니다" in p.leak_why.text()
    c.hear_leak(False)
    assert c.ctl.sep.listen.state(0)["solo"] and not c.ctl.sep.listen.state(2)["solo"]
    c.hear_leak(True)  # 같은 자리를 상대의 파형으로
    assert c.ctl.sep.listen.state(2)["solo"] and not c.ctl.sep.listen.state(0)["solo"] and win.player.loop_region is not None
    c.toggle_leak()
    assert line in c.on and p.leak_pick.text() == "넣기에서 빼기"
    c.find_leaks()
    settle(qtbot, win)
    assert line in c.on  # 사용자가 다시 고른 줄은 판정이 빼지 않는다
    assert c.ctl.current() is region and snapshot(win) == before and c.draft.lyrics.text.text == HIGH  # 글자를 옮기거나 지우지 않았다
    find(qtbot, c, a)
    assert [x.kind for x in c.leaks.values()] == [LL.OWN]


def test_t116_a_leaked_line_moves_only_when_the_user_asks(qtbot, win, monkeypatch):  # noqa: F811
    c, _ears = scene(qtbot, win, monkeypatch, True)
    go(qtbot, c, 0, 1)
    region = c.ctl.current()
    a, b = (v.voice_id for v in region.voices[:2])
    find(qtbot, c, b)
    assert c.ctl.current() is region  # 판정만으로는 아무것도 옮기지 않는다
    line, old = next(iter(c.leaks)), region.voice(a).lyrics
    c.page.leaks.selectRow(0)
    assert c.page.leak_give.isEnabled()
    c.on = {line}
    c.page.leak_give.click()
    now = c.ctl.current()
    assert now.voice(a).lyrics.text.lines[-1].text == HIGH and len(now.voice(a).lyrics.text.lines) == len(old.text.lines) + 1
    assert (now.voice(b).lyrics, now.voice(b).notes) == (region.voice(b).lyrics, region.voice(b).notes)
    assert line not in c.on
    assert c.draft.lyrics.text.text == HIGH
    c.ctl.space().stack.undo()
    assert c.ctl.current().voice(a).lyrics == old


def test_two_voices_singing_their_own_words_and_a_missing_one(qtbot, win, monkeypatch):  # noqa: F811
    c, _ears = scene(qtbot, win, monkeypatch, False)
    ids = [v.voice_id for v in c.ctl.current().voices]
    go(qtbot, c, 0)
    find(qtbot, c, ids[0])
    assert [v.kind for v in c.leaks.values()] == [LL.HOLD] and "인식 결과가 없습니다" in c.page.leak_why.text() + next(iter(c.leaks.values())).why
    go(qtbot, c, *range(1, len(ids)))
    find(qtbot, c, ids[0])
    assert all(v.kind == LL.OTHER for v in c.leaks.values()) and c.leaks
    root = win.session.folder.paths.harmony
    kept = VS.read_leaks(root, c.ctl.current().region_id)
    assert kept and HIGH not in str(kept)
    n = LL.Review(kept)
    n.run(c._tracks(), ids[0])
    assert n.done == 0  # 다시 연 프로젝트는 적어 둔 근거를 쓴다


def test_a_late_answer_is_dropped(qtbot, win, monkeypatch):  # noqa: F811
    c, _ears = scene(qtbot, win, monkeypatch, True)
    go(qtbot, c, 0, 1)
    ids = [v.voice_id for v in c.ctl.current().voices]
    c.open_draft(next(d.draft_id for d in c.items if d.voice_id == ids[1]))
    c.find_leaks()
    c.items = [d for d in c.items if d.voice_id != ids[0]]  # 도는 사이에 상대의 초안이 없어졌다
    settle(qtbot, win)
    assert not c.leaks and "결과를 버렸습니다" in c.page.leak_state.text()
    c.reload(c.draft.draft_id)
    c.find_leaks()
    other = next(d.draft_id for d in c.items if d.voice_id == ids[0])
    c.open_draft(other)  # 다른 초안을 열었다
    settle(qtbot, win)
    assert not c.leaks and c.page.leak_state.text() == ""


@pytest.mark.parametrize("bad", ["{", '{"schema": "sonatlas.harmony_lyric_leaks", "schema_version": 99, "pairs": {}}'])
def test_unreadable_evidence_is_measured_again(tmp_path, bad):
    (tmp_path / "voice_lyrics/leaks").mkdir(parents=True)
    (tmp_path / "voice_lyrics/leaks/region_001.json").write_text(bad, encoding="utf-8")
    assert VS.read_leaks(tmp_path, "region_001") == {}
    VS.write_leaks(tmp_path, "region_001", {"k": {"line": {"same": 1.0}}})
    assert VS.read_leaks(tmp_path, "region_001") == {"k": {"line": {"same": 1.0}}}
