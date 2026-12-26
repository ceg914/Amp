"""v0.7.5.1 '음원 분리' 쪽: 30초 경계 방식 고르기, 두 결과 번갈아 듣기, 숨긴 슬롯 되살리기, 두 모델이 다른 자리 (T45, T46). 모델은 돌리지 않는다."""

import json
from dataclasses import replace

import numpy as np

from amp.app.widgets import separation_page as SPG
from amp.engine.harmony import joins as J
from amp.engine.harmony import separate as SP
from amp.engine.harmony import suspects as SU
from amp.project import separation_store as SS
from tests import separation_fixture as FX
from tests.ui.test_harmony_ui import hz, win  # noqa: F401
from tests.ui.test_separation_ui import Handle, add, heard, pick, ready, sep, settle, tones  # noqa: F401


def rewrite(s, **meta):
    """시험 결과의 기록을 바꿔 다시 읽는다."""
    p = s.folder / SS.META
    p.write_text(json.dumps({**json.loads(p.read_text(encoding="utf-8")), **meta}, ensure_ascii=False), encoding="utf-8")
    return SS.load(s.folder)


def test_official_is_the_default_and_the_hint_follows_the_length(qtbot, sep, monkeypatch):  # noqa: F811
    w, p = sep, sep.harmony.sep.page
    calls = []
    monkeypatch.setattr(w.session, "run_separation", lambda *a, **k: calls.append((a, k)))
    ready(monkeypatch, w)
    assert p.join.currentData() == J.OFFICIAL and [p.join.itemData(i) for i in range(p.join.count())] == [J.OFFICIAL, J.OVERLAP]
    p.set_span(0.0, 4.0)
    assert "30초 이하" in p.join_hint.text()
    p.run.click()
    assert calls[-1][1] == {}  # v0.7.5와 같은 호출
    p.join.setCurrentIndex(1)
    p.run.click()
    assert calls[-1][1] == {"method": J.OVERLAP}
    p.end.setMaximum(100.0)
    p.set_span(0.0, 65.0)
    assert "실험 방식" in p.join_hint.text() and "공식 구현의 출력과 다릅니다" in p.join_hint.text()
    p.join.setCurrentIndex(0)
    assert "딱 소리" in p.join_hint.text()


def test_a_joined_result_says_how_it_was_joined_and_can_be_redone(qtbot, sep, monkeypatch):  # noqa: F811
    w, c = sep, sep.harmony.sep
    old = c.sep
    assert not c.page.rejoin.isVisibleTo(c.page)  # 이은 자리가 없다
    rewrite(old, joins=[{"sample": 100, "perm": [0, 1, 2, 3, 4], "cosine": [], "short": False}])
    before = {f.name: f.read_bytes() for f in old.folder.iterdir()}
    c.reload(old.sid)
    assert "30초 경계 1곳을 공식 방식" in c.page.info.text() and c.page.rejoin.isVisibleTo(c.page)
    ready(monkeypatch, w)
    calls, h = [], Handle()

    def start(*a, **k):
        calls.append((a, k))
        return h

    monkeypatch.setattr(w.session, "run_separation", start)
    c.page.rejoin.click()
    assert calls[0][0][:2] == (round(old.start, 2), round(old.end, 2)) and calls[0][1] == {"method": J.OVERLAP}
    new = add(w)
    new = rewrite(new, key={**new.meta["key"], "join": J.Setting().record()}, joins=[{"sample": 100, "perm": [0, 1, 2, 3, 4], "short": False}])
    h.finished.emit(new)
    assert c.sep.sid == new.sid and c.listen.other.sid == old.sid and SP.method_of(c.sep) == J.OVERLAP  # 예전 결과가 B로 들어간다
    assert "겹쳐 이었습니다" in c.page.info.text() and "겹쳐 잇기" in c.page.results.currentText() and not c.page.rejoin.isVisibleTo(c.page)
    assert {f.name: f.read_bytes() for f in old.folder.iterdir() if f.name in before} == before
    settle(qtbot, w)


def test_two_results_are_heard_at_the_same_position(qtbot, sep):  # noqa: F811
    """B는 슬롯 순서도 크기도 다르다. 위치를 옮기지 않고 A와 B를 바꿔 듣고, 솔로는 같은 성부를 따라간다."""
    w, c, p = sep, sep.harmony.sep, sep.harmony.sep.page
    a, sr = c.sep, w.session.audio.sample_rate
    rows = [(1, [(1.0, 1.8, hz(72)), (1.9, 2.7, hz(74)), (2.8, 3.6, hz(76))]), (4, [(1.0, 1.8, hz(64)), (1.9, 2.7, hz(65)), (2.8, 3.6, hz(67))])]
    b = add(w, waves=tones(sr, a.frames, a.offset, rows, 0.1), rows=rows, sounding=(1, 4))
    c.reload(a.sid)
    assert p.other.isEnabled() and not p.swap.isEnabled() and p.other.findData(b.sid) > 0 and p.other.findData(a.sid) < 0
    w.seek(2.0)
    pick(p, SPG.VOICES)
    p.other.setCurrentIndex(p.other.findData(b.sid))
    p.other.activated.emit(p.other.currentIndex())
    qtbot.waitUntil(lambda: len(c.listen.track_names()) == 5, timeout=10_000)
    names = c.listen.track_names()
    assert c.listen.pair == {0: 4, 2: 1}
    k = int(2.0 * sr) - a.offset
    x = {s.sid: [s.read(i)[k:k + 4000] for i in range(5)] for s in (a, b)}
    assert np.allclose(heard(w), x[a.sid][0] + x[a.sid][2], atol=1e-3)
    p.swap.setChecked(True)
    assert c.listen.track_names() == names and abs(w.current_time() - 2.0) < 0.02 and p.listen_status.text().startswith("B:")
    assert np.allclose(heard(w), x[b.sid][1] + x[b.sid][4], atol=1e-3)
    p.rows[0].solo.setChecked(True)  # A의 슬롯 1은 B에서 슬롯 5다
    assert np.allclose(heard(w), x[b.sid][4], atol=1e-3)
    p.rows[0].gain.setValue(-6)
    assert np.allclose(heard(w), x[b.sid][4] * 10 ** (-6 / 20), atol=1e-3)
    p.swap.setChecked(False)
    assert np.allclose(heard(w), x[a.sid][0] * 10 ** (-6 / 20), atol=1e-3)
    pick(p, SPG.INPUT)  # 분리에 쓴 보컬도 같은 자리에서
    assert np.allclose(heard(w), a.read_mix()[k:k + 4000], atol=1e-3) and abs(w.current_time() - 2.0) < 0.02
    assert np.array_equal(b.read(4), SS.load(b.folder).read(4))  # 듣는 크기는 파일에 닿지 않는다
    c.select(b.sid)
    assert c.listen.other is None and not p.swap.isEnabled()  # 다른 결과를 고르면 처음부터 다시 고른다
    settle(qtbot, w)


def test_removing_the_other_result_ends_the_comparison(qtbot, sep):  # noqa: F811
    w, c, p = sep, sep.harmony.sep, sep.harmony.sep.page
    a, b = c.sep, add(w)
    c.reload(a.sid)
    c.set_other(b.sid)
    pick(p, SPG.SUM)
    p.swap.setChecked(True)
    SS.remove(b)
    c.reload(a.sid)
    assert c.listen.other is None and not p.swap.isChecked() and not p.swap.isEnabled() and p.other.currentData() == ""
    settle(qtbot, w)
    qtbot.waitUntil(lambda: len(c.listen.track_names()) == 3, timeout=10_000)


def test_hidden_slots_come_back_with_the_reason(qtbot, sep):  # noqa: F811
    w, c, p = sep, sep.harmony.sep, sep.harmony.sep.page
    s = add(w, sounding=(0,))
    meta = json.loads((s.folder / SS.META).read_text(encoding="utf-8"))
    meta["slots"][2]["reason"] = "소리 낸 시간이 짧음"
    rewrite(s, slots=meta["slots"])
    c.reload(s.sid)
    assert list(p.rows) == [0] and "3번 (소리 낸 시간이 짧음)" in p.quiet.text() and p.show_quiet.isVisibleTo(p)
    p.show_quiet.setChecked(True)
    assert list(p.rows) == [0, 2] and "숨긴 이유: 소리 낸 시간이 짧음" in p.rows[2].suspect.text() and not p.rows[0].suspect.text()
    pick(p, SPG.VOICES)
    qtbot.waitUntil(lambda: len(c.listen.track_names()) == 3, timeout=10_000)
    p.rows[2].solo.setChecked(True)
    k = int(2.0 * s.sample_rate) - s.offset
    assert np.allclose(heard(w), s.read(2)[k:k + 4000], atol=1e-3) and any(i.slot == 2 for i in c.export_items())
    p.show_quiet.setChecked(False)
    assert list(p.rows) == [0] and (s.folder / "slot_3.wav").stat().st_size == s.slots[2]["bytes"]
    settle(qtbot, w)


def test_suspicious_slot_is_only_marked(qtbot, sep, monkeypatch):  # noqa: F811
    c, p = sep.harmony.sep, sep.harmony.sep.page
    monkeypatch.setattr(SU, "find", lambda slots, r, d: {2: ["소리 낸 시간의 90%가 슬롯 1의 한 옥타브 위이고 15dB 작습니다"]})
    notes = [v.notes for v in sep.harmony.current().voices]
    c.refresh_rows()
    assert "진짜 성부인지 들어 보세요" in p.rows[2].suspect.text() and p.rows[0].suspect.text() == "" and list(p.rows) == [0, 2]
    assert [v.notes for v in sep.harmony.current().voices] == notes and 2 in c.mapping()


def test_places_where_the_two_models_differ_are_optional_and_neutral(qtbot, sep):  # noqa: F811
    w, c, p = sep, sep.harmony.sep, sep.harmony.sep.page
    base = p.doubts.rowCount()
    assert not p.linear.isEnabled() and "자동으로 실행하지 않습니다" in p.linear.toolTip()  # linear 결과가 없어도 나머지는 그대로다
    r = w.harmony.current()
    other = FX.f0_result([(0, [(1.0, 1.8, hz(64)), (1.9, 2.7, hz(65)), (2.8, 3.6, hz(67))])], r.start, r.end)  # 위 성부를 못 봤다
    other = replace(other, meta={**other.meta, "model": {"id": "m0tet", "name": "M0TET"}})
    r2 = replace(r, results=(*r.results, other))
    c.ctl.current = lambda: r2
    c._show_doubts()
    assert p.linear.isEnabled() and "곳)" in p.linear.text() and p.doubts.rowCount() == base
    p.linear.setChecked(True)
    kinds = [p.doubts.item(i, 1).text() for i in range(p.doubts.rowCount())]
    assert kinds.count(SPG.KINDS["model"]) == p.doubts.rowCount() - base > 0
    p.doubts.selectRow(kinds.index(SPG.KINDS["model"]))
    assert p.loop_doubt.isEnabled() and [v.notes for v in r2.voices] == [v.notes for v in r.voices]
    p.linear.setChecked(False)
    assert p.doubts.rowCount() == base
