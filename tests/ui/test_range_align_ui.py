"""의심 구간을 넘기며 듣고, 그 구간만 다시 맞추고, 고른 음절만 넣고, 되돌린다 (v0.8.1, T109). 정렬 모델은 가짜고 정렬 계산은 실제다."""

from dataclasses import replace

import pytest

from amp.app.widgets.harmony_panel import row_data
from amp.engine.harmony import align_risk as AR
from amp.engine.harmony import range_align as RA
from amp.engine.harmony import voice_evidence as VE
from amp.lyrics import draft as DR
from amp.lyrics import guard as GD
from amp.lyrics import pronunciation
from amp.project import voice_lyrics as VS
from tests.ui.test_harmony_ui import win  # noqa: F401
from tests.ui.test_voice_lyrics_page import ears, go, sure, vl  # noqa: F401


@pytest.fixture
def risky(qtbot, vl):  # noqa: F811
    """가사가 있는 성부의 시간 맞추기 초안. 뒤 두 음절이 틀린 자리에 놓였고 의심 구간으로 표시됐다."""
    c, h = vl, vl.ctl
    r = h.current()
    v = r.voices[0]
    h.push(r.with_voice(replace(v, lyrics=pronunciation.sync(GD.set_text(v.lyrics, "높은 소리")))), "가사")
    sure(c)
    c.page.job.setCurrentIndex(c.page.job.findData(DR.ALIGN))
    go(qtbot, c, 0)
    d = c.items[0]
    ids = [s.id for s in d.lyrics.text.syllables]
    good = [it["new"] for it in d.items]
    bad = {2: [good[1][0] + 0.05, good[1][0] + 0.1], 3: [good[1][0] + 0.12, good[1][0] + 0.2]}
    al = d.lyrics.alignment
    al = al.with_timings({ids[k]: replace(al.timing(ids[k]), start=a, end=b) for k, (a, b) in bad.items()})
    why = {"kind": AR.RISK, "level": VE.HOLD, "start": bad[2][0], "end": bad[3][1], "text": "소리", "ids": ids[2:], "why": "확인 필요: 시각이 크게 어긋났을 수 있습니다\n· 시험"}
    w = replace(d, draft_id="draft_wrong", items=tuple({**it, "new": bad.get(k, it["new"])} for k, it in enumerate(d.items)), lyrics=replace(d.lyrics, alignment=al), reasons=(why,))
    VS.put(c.w.session.folder.paths.harmony, w)
    c.reload(w.draft_id)
    return c, ids, good


def test_t109_step_listen_refit_compare_apply_and_undo(qtbot, risky, ears):  # noqa: F811
    c, ids, good = risky
    p, h = c.page, c.ctl
    assert p.risk_box.isVisible() and "1곳" in p.risk_state.text() and p.risk_next.isEnabled() and not p.risk_prev.isEnabled() and not p.refit.isEnabled()
    before = h.current()
    p.risk_next.click()
    a, b = c.w.player.loop_region
    r = c.suspects()[0]
    assert a <= r["start"] and b >= r["end"] and "1/1" in p.risk_state.text() and "소리" in p.risk_state.text() and "시험" in p.risk_why.text()
    assert row_data(p.plan) == ids[2] and p.refit.isEnabled() and [p.pin_of.itemText(i) for i in range(p.pin_of.count())] == ["소", "리"]
    n, old = len(ears.calls), c.draft.draft_id
    p.refit.click()
    go_on(qtbot, c)
    assert "asr" not in ears.calls[n:] and c.draft.info["mode"] == RA.MODE and c.draft.info["from"] == old and h.current() is before  # 작업본은 그대로다
    now = {it["id"]: it for it in c.draft.items}
    assert now[ids[2]]["new"][0] == pytest.approx(good[2][0], abs=0.05) and now[ids[0]]["origin"] == "auto"
    lane = h.space().rows[c.draft.voice_id].lane
    assert len(lane.guides) == 2 and lane.guides[0][0] == pytest.approx(tuple(now[ids[2]]["before"])) and lane.guides[0][1] == pytest.approx(tuple(now[ids[2]]["new"]))
    p.only_changed.click()
    assert c.on == set(ids[2:])
    count = h.space().stack.count()
    assert c.apply() and h.space().stack.count() == count + 1
    al = h.current().voices[0].lyrics.alignment
    assert al.timing(ids[2]).aligned and not al.timing(ids[0]).aligned
    h.space().stack.undo()
    assert not h.current().voices[0].lyrics.alignment.timing(ids[2]).aligned
    c.reload(c.items[0].draft_id)
    p.go_back.click()
    assert c.draft.draft_id == old and lane.guides == []


def test_t118_a_missed_place_is_fixed_by_picking_syllables(qtbot, risky, ears):  # noqa: F811
    """의심 표시가 없는 초안에서도 표에서 음절을 골라 그 구간만 다시 맞춘다. 놓친 자리가 더 많다."""
    from PySide6.QtCore import QItemSelectionModel as M

    c, ids, good = risky
    p, h = c.page, c.ctl
    w = replace(c.draft, draft_id="draft_missed", reasons=())
    VS.put(c.w.session.folder.paths.harmony, w)
    c.reload(w.draft_id)
    assert not c.suspects() and p.risk_box.isVisible() and not p.refit.isEnabled() and "표시가 없는 자리" in p.risk_why.text()
    keys = [x.key for x in c.rows()]
    p.plan.selectRow(keys.index(ids[2]))  # 하나만 고르면 그 줄 전체다
    assert c.focus() == ids and p.refit.isEnabled() and "직접 고른 구간 4음절" in p.risk_state.text()
    p.plan.selectionModel().select(p.plan.model().index(keys.index(ids[3]), 0), M.SelectionFlag.Select | M.SelectionFlag.Rows)
    assert c.focus() == ids[2:] and [p.pin_of.itemText(i) for i in range(p.pin_of.count())] == ["소", "리"]
    before, n = h.current(), len(ears.calls)
    p.refit.click()
    go_on(qtbot, c)
    now = {it["id"]: it for it in c.draft.items}
    assert "asr" not in ears.calls[n:] and c.draft.info["from"] == "draft_missed" and h.current() is before
    assert now[ids[2]]["new"][0] == pytest.approx(good[2][0], abs=0.05) and now[ids[0]]["origin"] == now[ids[1]]["origin"] == "auto"


def go_on(qtbot, c):
    from tests.ui.test_separation_ui import settle

    settle(qtbot, c.w)


def test_t126_cancelling_a_refit_changes_nothing(qtbot, risky, monkeypatch):  # noqa: F811
    """구간만 다시 맞추다가 취소하면 초안도 작업본도 그대로고, 늦게 끝난 결과는 들어오지 않는다. 다시 하면 된다."""
    import threading

    from amp.lyrics import engine as LE

    c, ids, good = risky
    p, h = c.page, c.ctl
    start, go_, real = threading.Event(), threading.Event(), LE.run_worker

    def slow(command, args, progress=None, token=None, numba=None):
        start.set()
        assert go_.wait(10)
        token.raise_if_cancelled()
        return real(command, args, progress, token, numba)

    monkeypatch.setattr(LE, "run_worker", slow)
    p.risk_next.click()
    c.w.player.pause()
    c.w.player.seek(good[2][0] + 0.02)
    p.pin_here.click()
    c.on = {ids[1]}
    pins, at = dict(c.pins), c.risk_at
    before, old, files = h.current(), c.draft, sorted(x.name for x in (c.w.session.folder.paths.harmony / VS.DRAFTS).glob("*"))
    p.refit.click()
    qtbot.waitUntil(start.is_set, timeout=10_000)
    p.cancel.click()
    go_.set()
    go_on(qtbot, c)
    qtbot.waitUntil(lambda: c.handle is None, timeout=5000)
    assert h.current() is before and c.draft.draft_id == old.draft_id and c.draft.items == old.items
    assert pins and c.pins == pins and c.risk_at == at and c.on == {ids[1]} and p.refit.isEnabled()  # 고른 것과 정한 시작이 남아 있다
    assert sorted(x.name for x in (c.w.session.folder.paths.harmony / VS.DRAFTS).glob("*")) == files
    monkeypatch.setattr(LE, "run_worker", real)
    p.refit.click()
    go_on(qtbot, c)
    assert c.draft.info["from"] == old.draft_id


def test_t118_start_at_the_playhead(qtbot, risky, ears):  # noqa: F811
    c, ids, good = risky
    p, h = c.page, c.ctl
    p.risk_next.click()
    c.w.player.pause()
    c.w.player.seek(good[2][0] + 0.02)
    p.pin_of.setCurrentIndex(0)
    p.pin_here.click()
    at = c.pins[ids[2]]
    assert "직접 정한 시작" in p.risk_why.text() and c.draft.draft_id == "draft_wrong"
    n = len(ears.calls)
    p.refit.click()
    go_on(qtbot, c)
    assert ears.calls[n:] == ["ctc_align"]  # 보관한 모델 출력을 쓴다
    assert c.draft.info["pins"] == {ids[2]: at} and {it["id"]: it for it in c.draft.items}[ids[2]]["new"][0] == at and not c.pins
    c.on = {ids[2], ids[3]}
    assert c.apply() and h.current().voices[0].lyrics.alignment.timing(ids[2]).user_edited


def test_asr_draft_only_listens(qtbot, vl):  # noqa: F811
    c = vl
    sure(c)
    go(qtbot, c, 0)
    d = c.draft
    ids = [s.id for s in d.lyrics.text.syllables][:1]
    bad = replace(d, draft_id="draft_asr", reasons=({"kind": AR.RISK, "level": VE.HOLD, "start": 1.0, "end": 1.4, "text": "높", "ids": ids, "why": "확인 필요"},))
    VS.put(c.w.session.folder.paths.harmony, bad)
    c.reload("draft_asr")
    assert c.page.risk_box.isVisible() and not c.page.refit.isVisible()
    c.page.risk_next.click()
    assert "듣기만" in c.page.risk_why.text()
