"""v0.8.0 음소 화면 (T101·T102·T103): 확대하면 보이는 음소 줄, 재기, 경계 옮기기·잠금·되돌리기, 반복 듣기, 늦은 결과, 저장하고 다시 열기. v0.8.4: 발음을 고친 음절만 다시 재기 (T123), 여러 경계의 편집 (T124).

소리는 여기서 만든 파형이고 성부 분리는 그 파형을 그대로 넣은 것이다."""

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent

from amp.app.widgets.phone_lane import ZOOM
from amp.lyrics import ops
from amp.lyrics import phones as PH
from amp.project import harmony_io as HIO
from tests.test_voice_lyrics import tone
from tests.ui.test_harmony_ui import win  # noqa: F401
from tests.ui.test_separation_ui import ROWS, add, settle

ONSET = 1.10  # 첫 음절의 모음이 시작하는 자리 (초)


@pytest.fixture
def sung(qtbot, win):  # noqa: F811
    """첫 성부의 슬롯: 1.00~1.10초 무성 잡음, 1.10~1.60초 모음. 가사 '가나'."""
    sr = win.session.audio.sample_rate
    n = round(4.0 * sr) - round(0.8 * sr)
    y = np.zeros((5, n), np.float32)
    rng = np.random.default_rng(1)
    for slot, spans in ROWS:
        f = spans[0][2]
        i, j = round((1.0 - 0.8) * sr), round((ONSET - 0.8) * sr)
        y[slot, i:j] = 0.03 * rng.standard_normal(j - i)
        x = tone(f, 0.5, sr)
        y[slot, j:j + len(x)] = x
        x = tone(f, 0.6, sr)
        k = round((1.7 - 0.8) * sr)
        y[slot, k:k + len(x)] = x
    add(win, 0.8, 4.0, waves=y, doubts=[])
    h = win.harmony
    h.sep.reload()
    h.set_active(True)
    h.select_voice(h.current().voices[0].voice_id)
    h.show_page(h.lyrics_page)
    assert h.apply_lyrics("가나")
    ids = [s.id for s in h.doc.lyrics.text.syllables]
    h.doc.push_lyrics(ops.set_times(h.doc.lyrics, {ids[0]: (1.0, 1.6), ids[1]: (1.7, 2.3)}), "시각")
    settle(qtbot, win)
    return win


def ids(h):
    return [s.id for s in h.doc.lyrics.text.syllables]


def zoom(win, px):  # noqa: F811
    v = win.harmony.view
    v.zoom_time(px / win.timeline.px_per_sec, 1.2) if hasattr(v, "zoom_time") else win.timeline.zoomRequested.emit(px / win.timeline.px_per_sec, 1.2)


def mouse(lane, kind, x, button=Qt.MouseButton.LeftButton):
    p = QPointF(x, lane.height() / 2)
    e = QMouseEvent(kind, p, lane.mapToGlobal(QPoint(int(x), 5)).toPointF(), button if kind != QEvent.Type.MouseMove else Qt.MouseButton.NoButton,
                    button if kind != QEvent.Type.MouseButtonRelease else Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
    {QEvent.Type.MouseButtonPress: lane.mousePressEvent, QEvent.Type.MouseMove: lane.mouseMoveEvent, QEvent.Type.MouseButtonRelease: lane.mouseReleaseEvent,
     QEvent.Type.MouseButtonDblClick: lane.mouseDoubleClickEvent}[kind](e)


def test_measuring_fills_only_what_the_sound_shows(qtbot, sung):
    h, p = sung.harmony, sung.harmony.lyrics_page
    a, b = ids(h)
    before = h.doc.lyrics
    p.phone_buttons["phone_measure"].click()
    settle(qtbot, sung)
    s = h.doc.lyrics
    e = PH.of(s, a).edges[0]
    assert e.by == PH.VOICING and abs(e.time - ONSET) <= 0.015
    assert all(x.time is None for x in PH.of(s, b).edges)  # '나'의 ㄴ은 유성이라 재지 않는다
    assert s.text is before.text and s.alignment == before.alignment and s.pronunciation == before.pronunciation
    qtbot.waitUntil(lambda: "소리에서 잼 1" in p.phone_state.text() and "모름 1" in p.phone_state.text(), timeout=2000)
    n = h.space().stack.count()
    p.phone_buttons["phone_measure"].click()  # 다시 재도 같으면 기록이 늘지 않는다
    settle(qtbot, sung)
    assert h.space().stack.count() == n
    sung.undo_group.undo()
    assert h.doc.lyrics is before


def test_lane_appears_only_when_zoomed_in(qtbot, sung):
    h = sung.harmony
    lane = h.row.phones
    zoom(sung, ZOOM / 3)
    assert lane.isHidden()
    zoom(sung, ZOOM * 2)
    assert sung.timeline.px_per_sec >= ZOOM and not lane.isHidden()
    lane.grab()  # 그리는 길도 지나간다
    assert [r.symbols for r in lane.rows()] == [PH.symbols_of(h.doc.lyrics, i)[0] for i in ids(h)]  # 재기 전에는 음절마다 하나
    assert PH.VOICED_ONSET in lane.tip(lane.rows()[1]) and "실제로 부른 소리를 들은 것이 아닙니다" in lane.tip(lane.rows()[0])
    h.lyrics_page.show_phones.setChecked(False)
    assert lane.isHidden() and h.row.lane.isVisibleTo(h.row)
    h.lyrics_page.show_phones.setChecked(True)
    assert not lane.isHidden()


def test_drag_lock_restore_loop(qtbot, sung, monkeypatch):
    h, p = sung.harmony, sung.harmony.lyrics_page
    a, b = ids(h)
    p.phone_buttons["phone_measure"].click()
    settle(qtbot, sung)
    zoom(sung, 500)
    lane, T = h.row.phones, sung.timeline
    lane.resize(1200, lane.height())
    was = PH.of(h.doc.lyrics, a).edges[0].time
    x = T.time_to_x(was)
    mouse(lane, QEvent.Type.MouseButtonPress, x)
    mouse(lane, QEvent.Type.MouseMove, x + 40)
    mouse(lane, QEvent.Type.MouseButtonRelease, x + 40)
    e = PH.of(h.doc.lyrics, a).edges[0]
    assert e.by == PH.USER and e.time == pytest.approx(was + 40 / 500, abs=0.003)
    x = T.time_to_x(e.time)  # 음절 밖으로는 나가지 않는다
    mouse(lane, QEvent.Type.MouseButtonPress, x)
    mouse(lane, QEvent.Type.MouseMove, x + 5000)
    mouse(lane, QEvent.Type.MouseButtonRelease, x + 5000)
    assert PH.of(h.doc.lyrics, a).edges[0].time == pytest.approx(1.59)
    p.select([a])
    p.phone_buttons["phone_restore"].click()
    assert PH.of(h.doc.lyrics, a).edges[0].time == was
    p.phone_buttons["phone_lock"].click()
    assert PH.of(h.doc.lyrics, a).locked
    held = h.doc.lyrics
    x = T.time_to_x(was)
    mouse(lane, QEvent.Type.MouseButtonPress, x)
    mouse(lane, QEvent.Type.MouseMove, x + 40)
    mouse(lane, QEvent.Type.MouseButtonRelease, x + 40)
    p.phone_buttons["phone_restore"].click()
    assert h.doc.lyrics is held
    loops = []
    monkeypatch.setattr(sung.listening, "loop_range", lambda s, t: loops.append((s, t)))
    mouse(lane, QEvent.Type.MouseButtonDblClick, T.time_to_x(was + 0.1))
    assert loops == [(was, 1.6)]


def test_boundary_the_app_cannot_measure_is_put_by_hand(qtbot, sung):
    h = sung.harmony
    b = ids(h)[1]
    zoom(sung, 500)
    lane = h.row.phones
    act = next(x for x in lane.menu(b, None, 1.78).actions() if "경계 넣기" in x.text())
    assert act.isEnabled()
    act.trigger()
    e = PH.of(h.doc.lyrics, b).edges[0]
    assert (e.time, e.by) == (1.78, PH.USER)
    h.lyrics_page.select([b])
    h.lyrics_page.phone_buttons["phone_confirm"].click()
    assert PH.of(h.doc.lyrics, b).confirmed
    next(x for x in lane.menu(b, (b, 0), 1.78).actions() if "경계 지우기" in x.text()).trigger()
    assert PH.of(h.doc.lyrics, b).edges[0].time is None


def test_result_that_arrives_after_an_edit_is_dropped(qtbot, sung):
    h = sung.harmony
    said = []
    h.message = said.append
    assert h.phones.measure([])
    h.doc.push_lyrics(ops.set_times(h.doc.lyrics, {ids(h)[0]: (1.05, 1.6)}), "그사이 고침")
    now = h.doc.lyrics
    settle(qtbot, sung)
    assert h.doc.lyrics is now and not now.guard.phones and any("결과를 버렸습니다" in x for x in said)


def test_saved_reopened_and_brought_back_after_an_older_version(qtbot, sung, tmp_path):
    h = sung.harmony
    a, b = ids(h)
    h.phones.measure([])
    settle(qtbot, sung)
    h.doc.push_lyrics(PH.set_edge(h.doc.lyrics, b, 0, 1.8), "넣기")
    kept = dict(h.doc.lyrics.guard.phones)
    root, st = tmp_path / "harmony", h.state
    vid, rid = h.voice_id, h.current().region_id
    HIO.save(root, st)
    got = HIO.load(root, [])
    assert got.region(rid).voice(vid).lyrics.guard.phones == kept
    # 0.7.6이 저장한 것처럼: 음소와 그 표시만 사라진다 (사본은 모르고 둔다)
    import json

    f = root / rid / "region.json"
    d = json.loads(f.read_text(encoding="utf-8"))
    d.pop("voice_phones")
    for v in d["voices"]:
        v.get("lyrics", {}).get("guard", {}).pop("phones", None)
    f.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    w = []
    back = HIO.load(root, w)
    assert back.region(rid).voice(vid).lyrics.guard.phones == kept and any("음소 시각을 2음절에서 되찾았습니다" in x for x in w)
    for v in d["voices"]:  # 그사이 글자가 바뀐 음절의 것은 되찾지 않는다
        for ln in v.get("lyrics", {}).get("lines", ()):
            for wd in ln["words"]:
                for s in wd["syllables"]:
                    if s["id"] == a:
                        s["text"] = "다"
    f.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    w = []
    assert list(HIO.load(root, w).region(rid).voice(vid).lyrics.guard.phones) == [b] and any("되찾지 못했습니다" in x for x in w)


def test_pronunciation_change_keeps_the_record_but_marks_it(qtbot, sung):
    h = sung.harmony
    a = ids(h)[0]
    h.phones.measure([])
    settle(qtbot, sung)
    h.set_pronunciation(a, "까")
    lane = h.row.phones
    row = next(r for r in lane.rows() if r.syllable_id == a)
    assert row.symbols == PH.symbols_of(h.doc.lyrics, a)[0] and PH.CHANGED in lane.tip(row)
    qtbot.waitUntil(lambda: "다시 볼 음절 1" in h.lyrics_page.phone_state.text(), timeout=2000)


def test_t123_changed_reading_is_measured_again_without_any_model(qtbot, sung, monkeypatch):
    """발음을 고친 뒤 그 음절만 다시 잰다. 분리·받아쓰기·정렬 작업은 부르지 않고, 다른 음절의 기록과 원문·시각은 그대로다."""
    h, p = sung.harmony, sung.harmony.lyrics_page
    a, b = ids(h)
    h.phones.measure([])
    settle(qtbot, sung)
    h.doc.push_lyrics(PH.set_edge(h.doc.lyrics, b, 0, 1.8), "넣기")
    kept = h.doc.lyrics

    def never(*_a, **_k):
        raise AssertionError("모델 작업을 불렀습니다")

    import amp.app.session as SS
    import amp.lyrics.engine as LE

    monkeypatch.setattr(SS, "run_worker", never)
    monkeypatch.setattr(LE, "run_worker", never)
    monkeypatch.setattr(LE.LyricsEngine, "__init__", never)
    h.set_pronunciation(a, "사")
    s = h.doc.lyrics
    assert PH.problem(s, a) == PH.CHANGED and PH.of(s, b) == PH.of(kept, b)
    p.select([a])
    p.phone_buttons["phone_measure"].click()
    settle(qtbot, sung)
    s = h.doc.lyrics
    assert PH.problem(s, a) == "" and PH.of(s, a).symbols[0].startswith("s") and abs(PH.of(s, a).edges[0].time - ONSET) <= 0.02
    assert PH.of(s, b) == PH.of(kept, b) and s.text is kept.text and s.alignment == kept.alignment


def test_t124_two_edges_of_one_syllable_are_shown_moved_and_undone(qtbot, sung):
    """음소가 셋인 음절: 두 경계가 묶음 셋으로 보이고, 하나를 옮기면 되돌리기 한 번으로 돌아온다. 표에는 음소마다 겹치는 음표가 남는다."""
    h = sung.harmony
    a, _b = ids(h)
    h.set_pronunciation(a, "간")
    s, n = PH.put_measured(h.doc.lyrics, {a: {0: (ONSET, 0.9, "근거 1"), 1: (1.45, 0.8, "근거 2")}})
    assert n["put"] == 1
    h.doc.push_lyrics(s, "재기")
    zoom(sung, 500)
    lane, T = h.row.phones, sung.timeline
    lane.resize(1200, lane.height())
    mine = [r for r in lane.rows() if r.syllable_id == a]
    assert [(len(r.symbols), r.start, r.end) for r in mine] == [(1, 1.0, ONSET), (1, ONSET, 1.45), (1, 1.45, 1.6)]
    assert "근거 2 (값 0.80" in lane.tip(mine[2])
    x = T.time_to_x(1.45)
    mouse(lane, QEvent.Type.MouseButtonPress, x)
    mouse(lane, QEvent.Type.MouseMove, x - 50)
    mouse(lane, QEvent.Type.MouseButtonRelease, x - 50)
    e = PH.of(h.doc.lyrics, a).edges
    assert (e[0].time, e[0].by) == (ONSET, PH.VOICING) and e[1].by == PH.USER and e[1].time == pytest.approx(1.35, abs=0.004)
    assert [len(r.symbols) for r in PH.rows(h.doc.lyrics, h.current().voices[0].notes) if r.syllable_id == a] == [1, 1, 1]
    sung.undo_group.undo()
    assert PH.of(h.doc.lyrics, a) == PH.of(s, a)
