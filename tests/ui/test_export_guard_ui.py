"""내보내기 창에서 겹친 음표를 저장할 때 멈추고 묻는다 (v0.7.4.3). 실제 창의 버튼을 눌러 확인한다."""

from dataclasses import replace
from pathlib import Path

import pytest
from PySide6.QtWidgets import QMessageBox

from amp.app.widgets import export_guard as GW
from amp.app.widgets import lyric_warning as LW
from amp.core.model import Note
from amp.export import guard as G
from amp.export.common import TickMap, tempo_points
from amp.export.guard import Block
from amp.export.harmony_export import read_midi
from amp.export.synth_prep import GUIDED, SynthPrep
from tests.ui.test_export_preview_ui import choose, fmt, opened, ready
from tests.ui.test_harmony_ui import result
from tests.ui.test_main_window import create
from tests.ui.test_protect_ui import _lyrics


@pytest.fixture
def win(qtbot, make_window, song):
    w = make_window()
    create(qtbot, w, song)
    qtbot.waitUntil(lambda: not w.session.busy, timeout=20_000)
    w.doc._push([], [Note("p1", 1.0, 1.6, 60), Note("p2", 1.4, 2.0, 60), Note("p3", 3.0, 3.4, 64)], "준비")  # 직접 넣은 두 음표가 겹친다
    w.doc.push_lyrics(_lyrics(None, [("가", 1.0, ["p1"]), ("나", 1.4, ["p2"]), ("다", 3.0, ["p3"])]), "가사")
    w.show()
    return w


def answers(monkeypatch, *choices):
    seen, left = [], list(choices)
    monkeypatch.setattr(GW, "ask", lambda blocks, *_a: (seen.append(list(blocks)) or left.pop(0), blocks[0]))
    return seen


def notes_in(path, d):
    pts, _b, unit = tempo_points(d.ctl.w.doc.project)
    return [(round(a, 2), round(b, 2), k, ly) for a, b, k, ly in read_midi(Path(path).read_bytes(), TickMap(pts, unit))[0].notes]


@pytest.mark.parametrize("prep", ["off", "legacy", "strict"])
def test_overlapping_edited_notes_stop_the_save(qtbot, win, monkeypatch, tmp_path, prep):
    w = win
    d = opened(qtbot, w)
    if prep == "strict":
        choose(d, "natural")
    fmt(d, "midi")
    d.prep.setChecked(prep != "off")
    d.prep_bars.setChecked(False)
    ready(qtbot, d)
    assert "확인할 충돌" in d.state.text() and any(r[0] == "conflict" and r[6][:1] == ["p1"] for r in d.review._rows)
    path = tmp_path / "곡.mid"
    path.write_bytes(b"old")
    d.path.setText(str(path))
    level = d.settings().synth.edit_level
    before = [(n.id, n.start, n.end) for n in w.doc.score.notes()]
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)  # 덮어쓰기 확인
    seen = answers(monkeypatch, GW.CANCEL, GW.JUMP, GW.ACCEPT)
    d.save.click()
    assert len(seen) == 1 and "저장하지 않았습니다" in d.state.text() and path.read_bytes() == b"old"
    d.save.click()
    assert path.read_bytes() == b"old" and "p1" in w.view.roll.selected_ids()  # 그 음표로 옮겨 준다
    b = seen[0][0]
    assert b.fixable and [round(x, 2) for x in b.cut] == [1.0, 1.6, 1.4]
    d.save.click()
    qtbot.waitUntil(lambda: d.saved is not None, timeout=20_000)
    assert notes_in(path, d)[:2] == [(1.0, 1.4, 60, "가"), (1.4, 2.0, 60, "나")]
    assert [(n.id, n.start, n.end) for n in w.doc.score.notes()] == before and d.settings().synth.edit_level == level  # 음표도 Strict도 그대로
    d.saved = None
    ready(qtbot, d)
    seen = answers(monkeypatch, GW.CANCEL)
    d.save.click()
    assert len(seen) == 1 and d.saved is None  # 동의는 한 번뿐이다


def test_agreement_is_dropped_when_the_notes_change(qtbot, win, monkeypatch, tmp_path):
    w = win
    d = opened(qtbot, w)
    fmt(d, "ufdata")
    ready(qtbot, d)
    out = tmp_path / "a.ufdata"
    d.path.setText(str(out))
    d._consent = G.consent(d.files)
    old = d.files
    w.doc.move_notes(["p2"], -0.1, 0)
    qtbot.waitUntil(lambda: d.files is not None and d.files is not old, timeout=20_000)
    assert d._consent is None
    seen = answers(monkeypatch, GW.CANCEL)
    d.save.click()
    assert [round(b.cut[2], 2) for b in seen[0]] == [1.3] and not out.exists()


def test_quick_export_without_a_window_is_blocked_too(qtbot, win, monkeypatch, tmp_path):
    from amp.export.common import ExportOptions

    errors = []
    monkeypatch.setattr(win, "_show_error", lambda *a: errors.append(a))
    win.exporter.export("midi", str(tmp_path / "x.mid"), ExportOptions())
    qtbot.waitUntil(lambda: bool(errors), timeout=20_000)
    assert "저장하지 않았습니다" in errors[0][1] and not (tmp_path / "x.mid").exists()


def test_harmony_window_stops_the_whole_set_and_names_the_files(qtbot, win, monkeypatch):
    w, h = win, win.harmony
    h.add_region(result())
    v = h.current().voices[0]
    n = v.notes[0]
    h.select_voice(v.voice_id)
    h.doc._push([], [Note("mine", n.start + 0.1, n.end + 0.05, n.pitch)], "겹침")
    h.export_dialog()
    d = h.export_dlg
    ready(qtbot, d)
    scope = []
    monkeypatch.setattr(GW, "ask", lambda blocks, _o, s, *_a: (scope.append((list(blocks), s)) or GW.CANCEL, blocks[0]))
    root = w.session.folder.paths.exports / "harmony"
    d.save_all.click()
    blocks, text = scope[0]
    assert d.saved is None and not root.exists() and "multitrack.mid" in text and all(b.voice == v.name for b in blocks)
    monkeypatch.setattr(GW, "ask", lambda blocks, *_a: (GW.ACCEPT, blocks[0]))
    if all(b.fixable for b in blocks):
        d.save_all.click()
        qtbot.waitUntil(lambda: d.saved is not None, timeout=20_000)
        assert (Path(d.saved) / "multitrack.mid").read_bytes() == next(f for f in d.files if f.path == "multitrack.mid").data
        assert h.doc.score.get("mine").start == pytest.approx(n.start + 0.1)


@pytest.mark.parametrize("prep", ["off", "strict"])
def test_harmony_consent_saves_exactly_what_was_shown(qtbot, win, monkeypatch, prep):
    """동의한 뒤 저장한 MIDI를 미리보기와 다른 길로 다시 읽는다: 앞 음은 보여 준 때에 끝나고, 뒤 음과 두 가사는 그대로다."""
    w, h = win, win.harmony
    h.add_region(result())
    v = h.current().voices[0]
    a = v.notes[0]
    h.select_voice(v.voice_id)
    a = h.doc.score.get(a.id)
    h.doc._push([a], [a.with_(end=a.end + 0.02), Note("mine", a.start + 0.2, a.end + 0.05, a.pitch)], "겹침")  # 둘 다 고친 음표
    h.doc.push_lyrics(_lyrics(None, [("가", a.start, [a.id]), ("나", a.start + 0.2, ["mine"])]), "가사")
    h.export_dialog()
    d = h.export_dlg
    if prep == "strict":
        d.prep.setChecked(True)
        d.prep.set_options(replace(SynthPrep(method=GUIDED, align_bars=False), min_note_s=0.0))
    else:
        d.prep.setChecked(False)
    ready(qtbot, d)
    shown = []
    monkeypatch.setattr(GW, "ask", lambda blocks, *_a: (shown.append(list(blocks)) or GW.ACCEPT, blocks[0]))
    monkeypatch.setattr(LW, "ask", lambda issues, *_a: (LW.CANCEL, None))
    d.save_all.click()
    qtbot.waitUntil(lambda: d.saved is not None, timeout=20_000)
    cut = next(b.cut for b in shown[0] if b.cut)
    assert cut[2] == pytest.approx(a.start + 0.2, abs=0.002)
    files = sorted(Path(d.saved).rglob("*.mid"))
    assert len(files) >= 2  # 한 파일 묶음과 성부별 파일
    tm = TickMap(tempo_points(w.doc.project)[0], tempo_points(w.doc.project)[2])
    off = d._prepared.axis.offset
    mine = [f for f in files if f.name == "multitrack.mid" or v.name in f.name]
    assert len(mine) == 2
    for f in mine:
        raw = G.midi_notes(f.read_bytes())
        assert not any(r.restart or r.off is None for r in raw)
        got = [(tm.seconds(r.on) + off, tm.seconds(r.off) + off, r.lyric) for r in raw if r.pitch == a.pitch and r.on < tm.tick(a.end - off)][:2]
        assert got[0] == (pytest.approx(a.start, abs=0.002), pytest.approx(cut[2], abs=0.002), "가")
        assert got[1] == (pytest.approx(a.start + 0.2, abs=0.002), pytest.approx(a.end + 0.05, abs=0.002), "나")


def test_dialog_offers_the_cut_only_when_every_place_can_be_cut(qtbot):
    cut = Block("shortened", 1.0, 1.6, ("a", "b"), "고친 음표", "", (1.0, 1.6, 1.4))
    d = GW.GuardDialog([cut], 10.0)
    qtbot.addWidget(d)
    assert d.accept_cut.isEnabled() and "11.600 → 11.400" in d.table.item(0, 4).text() and d.fix.isDefault()
    d.accept_cut.click()
    assert d.choice == GW.ACCEPT
    d = GW.GuardDialog([cut, Block("dropped", 2.0, 2.5, ("c",), "고친 음표")])
    qtbot.addWidget(d)
    assert not d.accept_cut.isEnabled()
    d.go.click()
    assert d.choice == GW.JUMP and d.current() is cut
