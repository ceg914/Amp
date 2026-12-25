"""v0.7.4.5 인수 시험 T18·T19의 화면 부분: 성부 연결 경고를 실제 창에서 찾아가고, 정하고, 교환하고, 되돌리고, 다시 연다. 합성 노래를 실제로 분석한다."""

import json

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtWidgets import QApplication, QDialogButtonBox

from amp.app import harmony_controller as HC
from amp.app.harmony_dialogs import LinkSwapDialog
from amp.devtools import harmony_link_eval as L
from amp.engine.harmony import edits as E
from amp.engine.harmony import links as LK
from amp.engine.harmony import review as HREV
from amp.engine.harmony import state as ST
from tests.ui.test_main_window import create
from tests.ui.test_v0743_acceptance import content, idle


@pytest.fixture(scope="module")
def tune(tmp_path_factory):
    c = L.make("이웃음 만남", "dev", 2)
    p = tmp_path_factory.mktemp("노래") / "만남.wav"
    y = 0.7 * c.y / np.abs(c.y).max()
    sf.write(p, np.stack([y, y], 1), L.SR)
    return str(p)


@pytest.fixture
def opened(qtbot, make_window, tune):
    w = make_window()
    create(qtbot, w, tune)
    idle(qtbot, w)
    w.harmony.act_open.trigger()
    page = w.harmony.analyze_page
    page.start.setValue(0.0)
    page.end.setValue(float(w.session.audio.duration))
    page.count.setCurrentIndex(page.count.findData(2))
    page.run_new.click()
    qtbot.waitUntil(lambda: w.harmony.current() is not None, timeout=60_000)
    idle(qtbot, w)
    assert w.harmony.links()
    return w


def in_dialog(act):
    """곧 뜰 교환 창에서 act(창)를 부른다."""
    def go():
        d = QApplication.activeModalWidget()
        QTimer.singleShot(50, go) if not isinstance(d, LinkSwapDialog) else act(d)
    QTimer.singleShot(0, go)


def press(d, which="Ok"):
    d.box.button(getattr(QDialogButtonBox.StandardButton, which)).click()


def reopen(qtbot, w, make_window, meanwhile=None):
    """저장하고 창을 닫은 뒤 새 창에서 연다. meanwhile(폴더): 닫혀 있는 동안 할 일."""
    root = w.session.folder.root
    assert w.save()
    w.close()
    if meanwhile:
        meanwhile(root)
    w2 = make_window("다시")
    assert w2.open_project(str(root)) is not False
    qtbot.waitUntil(lambda: w2.session.audio is not None and not w2.session.busy and w2.harmony.current() is not None, timeout=30_000)
    return w2


def test_t18_visit_loop_swap_undo_redo(qtbot, opened):
    w, h = opened, opened.harmony
    box = w.review.panel.link_box
    assert box.isHidden() and h.link_row.isVisible() and h.act_next_link.isEnabled()
    h.act_next_link.trigger()  # 검토 목록에서 그 줄이 골라지고 상자가 열린다
    row = h.link(h.link_key)
    assert box.isVisible() and w.review.panel.current_key() == row.key and row.item["text"] in box.head.text()
    assert row.at == min(x.at for x in h.links()) and box.compare.data is not None
    h.act_next_link.trigger()
    assert h.link(h.link_key).at > row.at
    h.act_prev_link.trigger()
    assert h.link_key == row.key

    h.act_loop_link.trigger()
    a, b = w.player.loop_region
    assert a < row.at - 0.5 and b > row.at + 0.5 and w.player.loop_enabled
    w.player.pause()

    before, count = h.current(), h.space().stack.count()
    was = content(before)
    in_dialog(lambda d: press(d, "Cancel"))
    qtbot.mouseClick(box.buttons["swap"], Qt.MouseButton.LeftButton)
    assert h.current() is before and h.space().stack.count() == count  # 취소하면 아무것도 바뀌지 않는다

    seen = {}

    def accept(d):
        d.split.click()
        seen.update(plan=d.plan, rows=d.notes.rowCount(), text=d.preview.text())
        press(d)
    in_dialog(accept)
    qtbot.mouseClick(box.buttons["swap"], Qt.MouseButton.LeftButton)
    plan, now = seen["plan"], h.current()
    known = {n.id for v in before.voices for n in v.notes}
    assert plan.split and seen["rows"] == sum(i in known for i, _v in plan.moved) + len(plan.split) + len(plan.stays)  # 바뀌거나 남는 음표가 모두 표에 있다
    assert h.space().stack.count() == count + 1 and h.link(row.key).decision == HREV.SWAPPED
    lo, hi = plan.changed
    t = (before.start_frame + np.arange(before.frames)) / before.frame_rate
    keep = (t < lo - 1e-6) | (t > hi + 1e-6)
    np.testing.assert_array_equal(before.matrix()[:, keep], now.matrix()[:, keep])
    assert now.results is before.results or [x.result_id for x in now.results] == [x.result_id for x in before.results]
    for i, vid in plan.moved:
        assert any(n.id == i for n in now.voice(vid).notes)

    w.act_undo.trigger()
    assert content(h.current()) == was and h.link(row.key).decision == ""  # 교환과 결정이 한 번에 되돌아간다
    w.act_redo.trigger()
    assert content(h.current()) == content(now)


def test_t18_result_of_a_stale_preview_is_refused(qtbot, opened):
    w, h = opened, opened.harmony
    h.step_link(1)
    row = h.link(h.link_key)
    plan = E.plan_swap(h.current(), row.a, row.b, row.at, HREV.next_event(h.current(), row), split=True)
    n = h.doc.score.notes()[0]
    h.view.roll.select_ids([n.id])
    qtbot.keyClick(h.view, Qt.Key.Key_Up)
    edited = content(h.current())
    assert not h.apply_swap(plan, row.key) and content(h.current()) == edited and "바뀌어 교환하지 않았습니다" in w.statusBar().currentMessage()


def test_t18_locked_voice_cannot_be_exchanged(qtbot, opened):
    h = opened.harmony
    h.step_link(1)
    row = h.link(h.link_key)
    h.set_voice_fields(row.a, {"locked": True})
    h.refresh_details()
    assert not opened.review.panel.link_box.buttons["swap"].isEnabled()
    before = h.current()
    in_dialog(lambda d: (d.box.button(QDialogButtonBox.StandardButton.Ok).isEnabled() and pytest.fail("잠긴 성부인데 교환할 수 있음"), press(d, "Cancel")))
    h.decide_link(row.key, "swap")
    assert h.current() is before


def test_t19_decisions_survive_save_reopen_and_reanalysis(qtbot, opened, make_window):
    w, h = opened, opened.harmony
    keys = [x.key for x in h.links()]
    assert len(keys) >= 3
    h.show_link(keys[0])
    box = w.review.panel.link_box
    qtbot.mouseClick(box.buttons["keep"], Qt.MouseButton.LeftButton)
    qtbot.mouseClick(box.buttons["next"], Qt.MouseButton.LeftButton)
    held = h.link_key
    qtbot.mouseClick(box.buttons["hold"], Qt.MouseButton.LeftButton)
    want = {keys[0]: "keep", held: "hold"}
    got = lambda: {x.key: x.decision for x in h.links() if x.decision}
    assert got() == want
    before = content(h.current())
    h = reopen(qtbot, w, make_window).harmony
    assert got() == want and [x.key for x in h.links()] == keys and [v[2] for v in content(h.current())[0]] == [v[2] for v in before[0]]
    listed = [it.key for it, _s in HREV.items(h.state) if HREV.is_link(it.key)]
    assert sorted(listed) == sorted(keys)

    # 같은 조건으로 다시 분석해 캐시에서 받은 결과: 목록이 두 배가 되거나 결정이 사라지지 않는다
    res = h.current().result()
    h._set_region(h.current().with_result(LK.attach(res, LK.of(res))))
    h.refresh_details()
    assert got() == want and len(h.links()) == len(keys)


def test_t19_opening_alone_does_not_touch_files(qtbot, opened, make_window):
    w, h = opened, opened.harmony
    h.decide_link(h.links()[0].key, HREV.KEEP)
    was = {}

    def files(root):
        return {p.relative_to(root).as_posix(): (p.stat().st_mtime_ns, p.read_bytes()) for p in root.rglob("*") if p.is_file() and "lock" not in p.name and "owner" not in p.name}
    w2 = reopen(qtbot, w, make_window, lambda root: was.update(files(root)))
    root = w2.session.folder.root
    w2.harmony.set_active(True)
    w2.harmony.step_link(1)
    qtbot.wait(400)
    assert not w2.doc.is_dirty and files(root) == was
    w2.close()  # 닫을 때는 재생 위치·화면 상태만 project.json에 적는다 (전부터 있던 동작). 음표·결과·결정 파일은 그대로다
    now, ui = files(root), ("project.json", "project.json.bak")
    assert {k: v for k, v in now.items() if k not in ui} == {k: v for k, v in was.items() if k not in ui}
    a, b = (json.loads(x["project.json"][1]) for x in (was, now))
    assert {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)} <= {"ui", "playback", "modified", "updated", "saved_at", "modified_at", "updated_at"}


def test_region_from_before_can_be_checked_without_reanalysis(qtbot, opened, make_window):
    """0.7.4.4까지 분석해 둔 구간: 경고 없이 열리고, '성부 연결 검사'를 누르면 음표는 그대로인 채 경고만 생긴다."""
    keys = [x.key for x in opened.harmony.links()]

    def as_before(root):
        path = next(root.rglob("region.json"))
        d = json.loads(path.read_text(encoding="utf-8"))
        assert d.pop("links")
        path.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    w = reopen(qtbot, opened, make_window, as_before)
    h, page = w.harmony, w.harmony.analyze_page
    h.open_panel()
    assert not h.links() and page.check_links.isEnabled() and "검사하지 않" in page.link_info.text()
    was, stack = content(h.current()), h.space().stack.count()
    page.check_links.click()
    qtbot.waitUntil(lambda: bool(h.links()), timeout=60_000)
    idle(qtbot, w)
    assert content(h.current()) == was and h.space().stack.count() == stack and [x.key for x in h.links()] == keys and not page.check_links.isEnabled()


def test_lane_click_opens_the_box_and_main_item_closes_it(qtbot, opened):
    w, h = opened, opened.harmony
    h.set_active(True)
    lane = h.link_lane
    row = h.links()[-1]
    w.reveal_time(row.at)
    qtbot.wait(50)
    x = int(lane.timeline.time_to_x(row.at)) + 3
    assert lane.row_at(x) is not None
    qtbot.mouseClick(lane, Qt.MouseButton.LeftButton, pos=QPoint(x, 10))
    assert h.link_key == row.key and w.review.panel.link_box.isVisible()
    other = next(i for i, (it, _s) in enumerate(w.review.panel._rows) if not HREV.is_link(it.key))
    w.review.panel.select_row(other)
    assert w.review.panel.link_box.isHidden() and not w.review.panel.detail.isHidden()


def test_warning_stays_in_view_when_zoomed_in(qtbot, opened):
    """앞뒤 범위가 화면보다 넓게 확대해 두어도 경고한 시각은 화면 안에 들어온다."""
    w, h = opened, opened.harmony
    h.set_active(True)
    for _ in range(12):
        w.act_zoom_in.trigger()
    view = w.timeline_view()
    for row in [*h.links(), *reversed(h.links())]:
        h.show_link(row.key)
        lo, hi = view.visible_time_range()
        a, b = h.link_span(row)
        assert hi - lo < b - a and lo <= row.at <= hi


def test_decision_is_undoable_and_filtered_list_still_opens_the_box(qtbot, opened):
    w, h = opened, opened.harmony
    panel = w.review.panel
    panel.unreviewed.setChecked(True)
    key = h.links()[0].key
    h.decide_link(key, HREV.KEEP)
    h.refresh_details()
    assert key not in [it.key for it, _s in panel._rows]
    h.show_link(key)
    assert panel.link_box.isVisible() and panel.current_row() == -1 and "유지" in panel.link_box.head.text()
    w.act_undo.trigger()
    assert h.link(key).decision == "" and h.current().marks.get(key) is None
    assert set(HREV.DECISIONS.values()) <= set(ST.MARKS)  # 구버전이 모르는 표시를 쓰지 않는다
    assert HC.HarmonyController.link_span(h.link(key))[0] >= 0.0
