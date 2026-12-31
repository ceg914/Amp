"""내보내기 미리보기·프리셋·프로젝트 설정·가사 경고 화면 (v0.7.4.2)."""

import json
from dataclasses import replace
from itertools import pairwise
from pathlib import Path

import pytest
import yaml
from PySide6.QtWidgets import QFileDialog, QInputDialog, QMessageBox

from amp.app.widgets import export_preview as EP
from amp.app.widgets import lyric_warning as LW
from amp.core import protect as PT
from amp.core.model import Note
from amp.export import presets as P
from amp.export.files import Track
from tests.ui.test_harmony_ui import result
from tests.ui.test_main_window import create
from tests.ui.test_protect_ui import _lyrics


@pytest.fixture
def win(qtbot, make_window, song):
    w = make_window()
    create(qtbot, w, song)
    qtbot.waitUntil(lambda: not w.session.busy, timeout=20_000)
    w.doc._push([], [Note("p1", 1.0, 1.5, 60), Note("p2", 1.6, 2.0, 62), Note("p3", 3.0, 3.4, 64)], "준비")
    w.doc.push_lyrics(_lyrics(None, [("가", 1.0, ["p1"]), ("나", 1.6, ["p2"]), ("다", 3.0, ["p3"])]), "가사")
    w.show()
    return w


def opened(qtbot, w):
    w.exporter.dialog()
    d = w.exporter.dlg
    ready(qtbot, d)
    return d


def ready(qtbot, d):
    qtbot.waitUntil(lambda: d.files is not None, timeout=20_000)
    return d.files


def choose(d, pid):
    d.presets.apply(next(p for p in d.presets._all if p.id == pid))


def fmt(d, k):
    d.format.setCurrentIndex(d.format.findData(k))


def test_saves_exactly_what_was_previewed_and_nothing_else(qtbot, win):
    w = win
    d = opened(qtbot, w)
    root = w.session.folder.root
    assert w.save()
    analysis = {p: p.read_bytes() for p in root.rglob("*.json")}
    for k in ("ufdata", "ustx", "midi", "musicxml", "json", "csv", "lrc"):
        fmt(d, k)
        assert d.files is None and not d.save.isEnabled()  # 설정과 맞지 않는 파일은 저장하지 못한다
        files = ready(qtbot, d)
        d.saved = None
        d.save.click()
        qtbot.waitUntil(lambda: d.saved is not None, timeout=20_000)
        assert Path(d.saved).read_bytes() == files[0].data
        if k == "csv":
            assert Path(d.saved).with_name("notes-syllables.csv").read_bytes() == files[1].data
        assert (d.review.stack.currentWidget() is d.review.text) == (k == "lrc")  # 음표가 없는 형식은 글자를 보여 준다
    assert {p: p.read_bytes() for p in analysis} == analysis and not w.doc.is_dirty  # 설정을 저장해도 분석·편집 파일은 그대로
    assert json.loads((root / "export_settings.json").read_text(encoding="utf-8"))["single"]["fmt"] == "lrc"


def test_edits_while_the_window_is_open_rebuild_the_preview(qtbot, win):
    w = win
    d = opened(qtbot, w)
    before = d.files[0].data
    w.doc.move_notes(["p3"], 0.0, 2)
    d.export_now()  # 바뀐 것을 알아채기 전에 눌러도 옛 파일을 저장하지 않는다
    assert d.files is None and d.saved is None
    assert ready(qtbot, d)[0].data != before and d.files[0].tracks[0].notes[-1][2] == 66
    w.protect.add(1.5, 1.6)
    qtbot.waitUntil(lambda: d.files is None, timeout=5_000)
    ready(qtbot, d)
    assert "확정 1곳" in d.prep.protect_info.text() and d.files[0].diffs[0].spans
    w.player.set_loop_region((0.5, 2.5))
    qtbot.waitUntil(lambda: d.range.findText("반복 구간 (0.50~2.50초)") > 0, timeout=5_000)
    d.range.setCurrentIndex(d.range.findText("반복 구간 (0.50~2.50초)"))
    assert len(ready(qtbot, d)[0].tracks[0].notes) == 2


def test_presets_change_the_file_and_show_what_changed(qtbot, win):
    w = win
    w.protect.add(1.5, 1.6)
    d = opened(qtbot, w)
    assert d.presets.current == P.LEGACY_PRESET and "0.7.4.1" in d.presets.origin.text()
    fmt(d, "midi")
    legacy = ready(qtbot, d)[0]
    assert "보호 구간을 보지 않습니다" in d.prep.protect_info.text() and any(c.kind == "conflict_invaded" for c in legacy.diffs[0].items)
    assert any("침범" in d.review.table.item(r, 2).text() for r in range(d.review.table.rowCount()))
    choose(d, P.NATURAL)
    f = ready(qtbot, d)[0]
    assert f.fmt == "midi" and not f.diffs[0].invaded and f.diffs[0].preserved == {PT.BREATH: 1}
    d.prep.minimum.setValue(80)
    assert "바꾼 설정" in d.presets.about.text()
    choose(d, P.VOX)
    assert d.format.currentData() == "ufdata" and d.prep.guided and d.prep.split.isChecked() and ready(qtbot, d)[0].fmt == "ufdata"
    choose(d, P.OPENUTAU)
    assert d.format.currentData() == "ustx" and d.prep.isVisibleTo(d) and d.values()[2].synth.link == "same"
    choose(d, P.LEGACY_PRESET)
    assert d.values()[2].synth is None and d.format.currentData() == "ustx"  # USTX는 0.7.4.1처럼 정리하지 않는다
    fmt(d, "midi")
    assert ready(qtbot, d)[0].data == legacy.data


def test_compare_modes_and_jump_to_the_piano_roll(qtbot, win):
    w = win
    d = opened(qtbot, w)
    fmt(d, "midi")
    ready(qtbot, d)
    r = d.review
    for k, b in r.modes.items():
        b.click()
        assert r.preview.mode == k and b.isChecked() and not r.preview.grab().isNull()
    assert [n[1] for n in r.preview.originals[0].notes][0] == 1.5 and abs(r.preview.tracks[0].notes[0][1] - 1.6) < 0.002  # 빈틈을 메운 것이 보인다
    assert "메운 빈틈 1곳" in r.report.text() and "음표 3개 → 3개" in r.report.text()
    i = next(i for i in range(r.table.rowCount()) if r.table.item(i, 1).text() == "길이가 바뀜")
    r.table.selectRow(i)
    assert r.preview.mark is not None and r.go.isEnabled()
    r.go.click()
    assert w.view.roll.selected_ids() == ["p1"] and d.isVisible()
    r.filter.setCurrentIndex(r.filter.findData("conflict"))
    assert r.table.rowCount() == 0


def test_settings_come_back_with_the_project(qtbot, win, make_window):
    w = win
    d = opened(qtbot, w)
    choose(d, P.CLEAN)
    fmt(d, "midi")
    d.transpose.setValue(-2)
    d.presets.save_project()
    want = d.settings()
    assert w.save()
    root = w.session.folder.root
    d.pitch.setCurrentIndex(1)  # 저장하지 않은 값은 그 창에만 있다
    d.reject()
    assert w.exporter.dlg is None
    w.close()
    w2 = make_window("w2")
    w2.open_project(str(root))
    qtbot.waitUntil(lambda: w2.session.audio is not None, timeout=20_000)
    d2 = opened(qtbot, w2)
    assert d2.settings() == want and "프로젝트에 저장된" in d2.presets.origin.text() and d2.presets.current == P.CLEAN


def test_user_default_applies_only_without_project_settings(qtbot, win):
    w = win
    d = opened(qtbot, w)
    choose(d, P.NATURAL)
    d.presets.save_default()
    d.reject()
    assert not w.session.folder.paths.export_settings_json.exists()
    d = opened(qtbot, w)
    assert d.presets.current == P.NATURAL and "내 기본 설정" in d.presets.origin.text()
    choose(d, P.OPENUTAU)
    d.presets.save_project()
    d.reject()
    d = opened(qtbot, w)
    assert d.presets.current == P.OPENUTAU
    w.exporter.store.clear_default(P.SINGLE)


def test_custom_preset_life_cycle(qtbot, win, monkeypatch, tmp_path):
    w = win
    d = opened(qtbot, w)
    bar = d.presets
    fmt(d, "midi")
    d.prep_gap.setValue(120)
    names = iter(["내 것", "사본", "새 이름"])
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: (next(names), True))
    bar.create()
    mine = bar.preset()
    assert mine.name == "내 것" and mine.values["synth"].legato_gap_s == 0.12 and bar.combo.currentData() == mine.id
    d.prep_gap.setValue(200)
    bar.overwrite()
    assert bar.preset().values["synth"].legato_gap_s == 0.2 and bar.preset().id == mine.id
    bar.duplicate()
    assert bar.preset().name == "사본" and len(w.exporter.store.custom()) == 2
    bar.rename()
    assert bar.preset().name == "새 이름"
    path = tmp_path / "내 프리셋.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(path), ""))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(path), ""))
    bar.export_file()
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    bar.delete()
    assert [p.name for p in w.exporter.store.custom()] == ["내 것"] and bar.preset() is None
    d.prep_gap.setValue(0)
    bar.import_file()
    assert bar.preset().name == "새 이름" and d.prep_gap.value() == 200
    bar.manage.menu().aboutToShow.emit()
    assert len(bar.manage.menu().actions()) == 8


def test_missing_lyrics_are_asked_about_before_saving(qtbot, win, monkeypatch):
    w = win
    w.doc.push_lyrics(_lyrics(None, [("가", 1.0, ["p1"]), ("나", 1.6, []), ("다", 3.0, ["p3"])]), "연결 하나 빠짐")
    d = opened(qtbot, w)
    seen = []

    def answer(c):
        monkeypatch.setattr(LW, "ask", lambda issues, can_drop, *_a: (seen.append((c, [i.text for i in issues if i.lost], can_drop)) or c, issues[0]))

    answer(LW.CANCEL)
    d.save.click()
    assert seen == [(LW.CANCEL, ["나"], True)] and d.saved is None and "저장하지 않았습니다" in d.state.text()
    answer(LW.JUMP)
    d.save.click()
    assert d.saved is None and w.view.roll.selected_ids() == ["p2"]  # 가사가 있어야 할 자리의 음표
    answer(LW.PARTIAL)
    d.save.click()
    qtbot.waitUntil(lambda: d.saved is not None, timeout=20_000)
    sung = lambda: [n["lyric"] for n in yaml.safe_load(Path(d.saved).read_text(encoding="utf-8"))["voice_parts"][0]["notes"]]  # noqa: E731
    assert sung() == ["가", "a", "다"]  # a: OpenUtau 새 음표의 기본 가사
    Path(d.saved).unlink()
    d.saved = None
    answer(LW.NO_LYRICS)
    d.save.click()
    qtbot.waitUntil(lambda: d.saved is not None, timeout=20_000)
    assert sung() == ["a", "a", "a"] and "가사 없이" in d.state.text()
    assert d.lyrics.isChecked() and w.exporter.store.project().single.lyrics  # 이번만 뺐다
    fmt(d, "lrc")
    ready(qtbot, d)
    assert not any(i.lost for i in d.issues)  # LRC는 음표 연결이 없어도 시각만 있으면 된다


def test_lyric_warning_buttons(qtbot):
    from amp.export.lyric_check import UNLINKED, Issue

    dlg = LW.LyricWarning([Issue(UNLINKED, "가", "s1"), Issue(UNLINKED, "나", "s2", 1.0, 1.5)], can_drop=False)
    qtbot.addWidget(dlg)
    dlg.show()
    assert not dlg.drop.isVisible() and dlg.current().text == "나" and dlg.go.isEnabled()
    dlg.table.selectRow(0)
    assert not dlg.go.isEnabled()  # 시각을 모르는 가사로는 옮길 수 없다
    dlg.partial.click()
    assert dlg.choice == LW.PARTIAL
    dlg.reject()


def test_harmony_window_shares_presets_checks_and_settings(qtbot, win, monkeypatch):
    w, h = win, win.harmony
    h.add_region(result())
    v1, v2 = (v.voice_id for v in h.current().voices)
    h.select_voice(v1)
    n = h.doc.score.notes()
    h.doc.push_lyrics(_lyrics(None, [("가", n[0].start, [n[0].id]), ("나", n[1].start, [])]), "가사")
    h.export_dialog()
    d = h.export_dlg
    ready(qtbot, d)
    assert not d.prep.isChecked() and d.presets.current == P.LEGACY_PRESET
    choose(d, P.VOX)
    files = ready(qtbot, d)
    assert [f.fmt for f in files[:-1]] == ["ufdata", "ufdata"] and all("/" in f.path for f in files[:-1])
    assert "빠지는 가사 1개" in d.state.text()
    asked = []
    monkeypatch.setattr(LW, "ask", lambda issues, *_a: (asked.append([(i.text, i.voice) for i in issues if i.lost]) or LW.PARTIAL, None))
    d.voices.item(1).setCheckState(d.voices.item(1).checkState().Unchecked)
    ready(qtbot, d)
    d.save_all.click()
    qtbot.waitUntil(lambda: d.saved is not None, timeout=20_000)
    assert asked == [[("나", h.current().voice(v1).name)]]
    old = d.files
    h.doc.move_notes([n[0].id], 0.0, 1)
    qtbot.waitUntil(lambda: d.files is not old, timeout=5_000)
    ready(qtbot, d)
    assert d.voices.item(1).checkState() == d.voices.item(1).checkState().Unchecked  # 고른 성부는 그대로
    d._jump(n[1].start, n[1].end, [n[1].id], h.current().voice(v1).name)
    assert h.active and w.roll_view().roll.selected_ids() == [n[1].id]
    d.reject()
    h.export_dialog()
    d = h.export_dlg
    assert d.presets.current == P.VOX and d.chosen_voices() == (v1,)
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    h.delete_region()
    qtbot.waitUntil(lambda: h.export_dlg is None, timeout=5_000)  # 구간이 없어지면 창도 닫힌다


def test_dialogs_close_with_the_project(qtbot, win):
    w = win
    opened(qtbot, w)
    w.exporter.dialog_folder = object()  # 창을 연 프로젝트가 아니게 됨
    qtbot.waitUntil(lambda: w.exporter.dlg is None, timeout=5_000)


def test_preview_zoom_and_fit(qtbot):
    v = EP.ComparePreview()
    qtbot.addWidget(v)
    v.resize(600, 200)
    v.set_tracks([Track("a", ((0.0, 1.0, 60, "가"), (50.0, 60.0, 64, "")))], ["#ffffff"], 60.0)
    assert v.view == (0.0, 60.0)
    v.focus_on(50.0, 51.0)
    assert v.view[1] - v.view[0] == 4.0 and v.view[0] <= 50.0 <= v.view[1] and v.mark == (50.0, 51.0)
    v.grab()
    v.set_tracks([], [], 1.0)
    v.grab()


def _acoustics(segs, status="completed"):
    from amp.core import result_meta as RM
    from amp.engine.acoustics.run import AcousticResult

    m = RM.make_meta("vibrato", 2, "h", status=status)
    return AcousticResult(segs, {}, [], [], [], {}, [], [], [], [], meta={"vibrato": m})


def test_vibrato_choice_in_the_single_dialog(qtbot, win, monkeypatch):
    from amp.engine.acoustics.vibrato import VibratoSegment

    w = win
    d = opened(qtbot, w)
    assert d.vibrato.value() == "none" and "분석 결과가 없습니다" in d.vibrato.about.text()  # 기본은 넣지 않음
    plain = d.files[0].data
    seg = lambda a, b, st="completed": VibratoSegment(a, b, 6.0, 40.0, 80.0, 45.0, 60.0, 0.9, 0.0, 0.0, None, (b - a) * 6, status=st, measured_from="waveform")  # noqa: E731
    monkeypatch.setattr(w.precision.acoustics, "res", _acoustics([seg(1.05, 1.5), seg(3.0, 3.4, "uncertain")]))
    qtbot.waitUntil(lambda: d.files is None, timeout=5_000)  # 분석이 끝나면 창도 안다
    ready(qtbot, d)
    assert d.files[0].data == plain and "분석한 비브라토 1곳 (불확실 1곳은 넣지 않음)" in d.vibrato.about.text()
    d.vibrato.set_value("params")
    notes = yaml.safe_load(ready(qtbot, d)[0].data)["voice_parts"][0]["notes"]
    assert [round(n["vibrato"]["depth"]) for n in notes if n["vibrato"]["length"]] == [40] and notes[0]["vibrato"]["period"] == pytest.approx(166.67, abs=0.01)
    d.review.filter.setCurrentIndex(d.review.filter.findData("expression"))
    assert d.review.table.rowCount() == 1 and "6.0Hz" in d.review.table.item(0, 2).text()
    d.review.modes[EP.OVERLAY].click()
    assert not d.review.preview.grab().isNull()
    for k, want in (("midi", "사인"), ("ufdata", "피치 곡선을 켜야"), ("csv", "표를 따로")):
        fmt(d, k)
        files = ready(qtbot, d)
        assert want in d.vibrato.about.text()
    assert files[-1].path == "-vibrato" and len(files[-1].data.decode("utf-8-sig").splitlines()) == 3
    fmt(d, "musicxml")
    assert not d.vibrato.combo.isEnabled() and d.values()[2].vibrato == "none"
    monkeypatch.setattr(w.precision.acoustics, "res", _acoustics([seg(1.05, 1.5)], "stale"))
    fmt(d, "ustx")
    assert not any(n["vibrato"]["length"] for n in yaml.safe_load(ready(qtbot, d)[0].data)["voice_parts"][0]["notes"])  # 오래된 분석은 쓰지 않는다
    assert d.settings().vibrato == "params"


def test_vibrato_choice_in_the_harmony_dialog(qtbot, win):
    h = win.harmony
    h.add_region(result())
    h.export_dialog()
    d = h.export_dlg
    ready(qtbot, d)
    assert d.options().vibrato == "none"
    d.vibrato.set_value("params")
    ready(qtbot, d)
    assert d.options().vibrato == "params" and "섞인 보컬의 분석값은 쓰지 않습니다" in d.vibrato.about.text() and d.settings().vibrato == "params"
    d.set_settings(P.program_default(P.HARMONY))
    assert d.vibrato.value() == "none"


def test_advanced_settings_fold_but_stay_in_force(qtbot, win):
    w = win
    d = opened(qtbot, w)
    choose(d, P.NATURAL)
    box = d.prep
    assert not box.link.isVisibleTo(box) and not box.fit.isVisibleTo(box) and box.gap.isVisibleTo(box)
    box.fit.setChecked(True)
    assert "기본값과 다른 것 1개" in box.more.text() and box.options().fit_syllables  # 접혀 있어도 쓰이고, 접힌 채 알린다
    box.more.click()
    assert box.link.isVisibleTo(box) and box.fit.isVisibleTo(box)
    choose(d, P.LEGACY_PRESET)
    assert not box.link.isVisibleTo(box) and box.bars.isVisibleTo(box)
    fmt(d, "ustx")
    assert not d.midi_encoding.isVisibleTo(d) and not d.lrc_words.isVisibleTo(d)
    fmt(d, "midi")
    assert d.midi_encoding.isVisibleTo(d) and d.extend_lyric.isVisibleTo(d)


def test_by_syllable_is_off_until_chosen_and_is_saved_with_the_settings(qtbot, win):
    d = opened(qtbot, win)
    box = d.prep
    assert not box.by_syllable.isVisibleTo(box.syllable_box)  # 기존 방식에는 없다
    for p in P.builtins(P.SINGLE):
        assert not p.apply(P.program_default(P.SINGLE)).synth.by_syllable
    choose(d, P.VOX)
    assert box.by_syllable.isVisibleTo(box.syllable_box) and not box.by_syllable.isChecked()
    ready(qtbot, d)
    box.by_syllable.setChecked(True)
    assert d.files is None and ready(qtbot, d)[0].tracks and "바꾼 설정" in d.presets.about.text()
    s = d.settings()
    assert s.synth.by_syllable and P.values_from_dict(P.to_dict(s))["synth"].by_syllable
    box.split.setChecked(False)
    assert not box.by_syllable.isEnabled()
    choose(d, P.VOX)
    assert not box.by_syllable.isChecked()


def test_join_choice_is_off_until_chosen_and_is_saved_with_the_settings(qtbot, win):
    d = opened(qtbot, win)
    box = d.prep
    assert not box.join_row.isVisibleTo(box.syllable_box)  # 기존 방식에는 없다
    for kind in (P.SINGLE, P.HARMONY):
        assert all(p.apply(P.program_default(kind)).synth.join == "off" for p in P.builtins(kind))
    choose(d, P.VOX)
    ready(qtbot, d)
    assert box.join_row.isVisibleTo(box.syllable_box) and box.join.currentData() == "off"
    box.join.setCurrentIndex(box.join.findData("one"))
    assert d.files is None and ready(qtbot, d)[0].tracks and "바꾼 설정" in d.presets.about.text()
    s = d.settings()
    assert s.synth.join == "one" and P.values_from_dict(P.to_dict(s))["synth"].join == "one"
    assert P.synth_from_dict({"join": "모름"}).join == "off"
    d.set_settings(s)
    assert box.join.currentData() == "one"
    choose(d, P.VOX)
    assert box.join.currentData() == "off"


def test_many_short_gaps_are_reported_with_the_preset_that_joins_them(qtbot, win):
    w = win
    w.doc._push(list(w.doc.score.notes()), [Note(f"g{i}", 1.0 + 0.5 * i, 1.4 + 0.5 * i, 60 + i % 3) for i in range(8)], "빈틈")
    d = opened(qtbot, w)
    fmt(d, "midi")
    choose(d, P.NATURAL)
    ready(qtbot, d)
    assert d.gaps.isVisibleTo(d) and "음표 8개 사이에 0.3초 이하 빈틈이 7곳" in d.gaps.label.text()
    fmt(d, "ustx")
    ready(qtbot, d)
    assert not d.gaps.isVisibleTo(d)  # MIDI와 UFData에서만 알린다
    fmt(d, "midi")
    ready(qtbot, d)
    d.gaps.button.click()
    f = ready(qtbot, d)[0]
    assert d.presets.current == P.VOX and f.fmt == "ufdata"
    # 넣은 음표라 끝을 늘이지 않았다. 그 까닭을 알리고, 누르면 잇는다
    assert d.gaps.isVisibleTo(d) and "직접 고친 음표" in d.gaps.label.text() and not d.gaps.button.isVisibleTo(d.gaps)
    d.gaps.stretch.click()
    ns = ready(qtbot, d)[0].tracks[0].notes
    assert len(ns) == 8 and all(abs(b[0] - a[1]) < 0.003 for a, b in pairwise(ns)) and not d.gaps.isVisibleTo(d)


def test_gaps_kept_for_breath_candidates_are_not_blamed_on_edited_notes(qtbot, win):
    """VOX Factory 프리셋에서 자동 호흡 후보도 지키면 그 빈틈은 일부러 남긴 것이다."""
    d = opened(qtbot, win)
    choose(d, P.VOX)
    f = ready(qtbot, d)[0]
    ns = tuple((0.5 * i, 0.5 * i + 0.4, 60, "") for i in range(10))
    cand = tuple(replace(PT.new_span(0.5 * i + 0.4, 0.5 * i + 0.5), status=PT.CANDIDATE) for i in range(9))
    f = replace(f, tracks=(Track("메인", ns),), diffs=(replace(f.diffs[0], spans=cand),))
    d.gaps.show_files([f])
    assert not d.gaps.isVisibleTo(d)
    d.gaps.show_files([replace(f, diffs=(replace(f.diffs[0], spans=()),))])
    assert d.gaps.isVisibleTo(d) and "직접 고친 음표" in d.gaps.label.text()
    choose(d, P.NATURAL)  # 다른 프리셋에서는 후보 때문에 남은 빈틈도 끊기는 자리라 알린다
    d.gaps.show_files([replace(f, fmt="midi")])
    assert d.gaps.isVisibleTo(d) and "9곳" in d.gaps.label.text()


def test_harmony_window_reports_short_gaps_too(qtbot, win):
    h = win.harmony
    h.add_region(result())
    h.export_dialog()
    d = h.export_dlg
    ready(qtbot, d)
    gap = lambda n: tuple((0.5 * i, 0.5 * i + 0.4, 60, "") for i in range(n))
    f = next(f for f in d.files if f.fmt == "midi")
    d.gaps.show_files([replace(f, tracks=(Track("성부", gap(10)),), diffs=())])
    assert d.gaps.isVisibleTo(d) and "9곳" in d.gaps.label.text()
    d.gaps.button.click()
    assert d.presets.current == P.VOX and d.formats["ufdata"].isChecked() and d.prep.isChecked()
    ready(qtbot, d)
    assert not d.gaps.isVisibleTo(d)


def test_analysis_lane_has_its_own_label(qtbot, win):
    """상태 표시줄 문구와 같은 이름을 써서 레인 이름표가 보이지 않던 문제 (v0.7.0부터)."""
    w = win
    assert w.analysis_lane_label is not w.analysis_label and w.analysis_lane_label.text() == "분석"
    a = next(iter(w.lane_actions.values()))
    was = a.isChecked()
    a.setChecked(True)
    w._apply_analysis_lanes()
    assert w.analysis_lane_label.isVisibleTo(w)
    a.setChecked(was)
    w._apply_analysis_lanes()


@pytest.mark.parametrize("fail", [False, True])
def test_closing_the_window_while_saving(qtbot, win, monkeypatch, tmp_path, fail):
    """[내보내기]를 누르고 바로 창을 닫아도 파일과 설정이 남고, 실패하면 본 창이 알린다 (단일·화음)."""
    import threading

    from amp.app import export_controller as EC
    from amp.app import harmony_export_dialog as HD
    from amp.core.errors import StorageError

    w, go, errors = win, threading.Event(), []
    monkeypatch.setattr(w, "_show_error", lambda *a: errors.append(a))

    def slow(real):
        def run(*a, **k):
            assert go.wait(10)
            if fail:
                raise StorageError("디스크가 꽉 찼습니다.")
            return real(*a, **k)
        return run

    monkeypatch.setattr(EC, "write_single", slow(EC.write_single))
    monkeypatch.setattr(HD.X, "write_package", slow(HD.X.write_package))
    saved = w.session.folder.paths.export_settings_json
    d = opened(qtbot, w)
    choose(d, "vox_factory")
    ready(qtbot, d)
    d.path.setText(str(tmp_path / "a.ufdata"))
    d.save.click()
    d.close()
    assert w.exporter.dlg is None
    h = w.harmony
    h.add_region(result())
    h.export_dialog()
    d = h.export_dlg
    ready(qtbot, d)
    choose(d, "natural")
    ready(qtbot, d)
    d.export_all(str(tmp_path / "harmony"))
    d.close()
    qtbot.wait(50)  # 창이 실제로 지워진 뒤에
    go.set()
    if fail:
        qtbot.waitUntil(lambda: len(errors) == 2, timeout=10_000)
        assert all("디스크가 꽉 찼습니다." in e[1] for e in errors) and not saved.exists()
        return
    qtbot.waitUntil(lambda: saved.exists() and P.load_project(saved).harmony is not None, timeout=10_000)
    p = P.load_project(saved)
    assert p.single.preset == "vox_factory" and p.harmony.preset == "natural" and not errors
    assert (tmp_path / "a.ufdata").exists() and any((tmp_path / "harmony").rglob("manifest.json"))


def flower(notes):
    """'꽃이' [꼬치]: 원문과 발음이 다른 말을 음표 둘에 이은 가사."""
    from amp.lyrics import linking, ops
    from amp.lyrics.model import LyricsState

    st = LyricsState(text=ops.make_text("꽃이"))
    a, b = st.text.syllables
    st = ops.set_times(st, {a.id: (notes[0].start, notes[0].end), b.id: (notes[1].start, notes[1].end)})
    return linking.set_links(linking.set_links(st, a.id, [notes[0].id]), b.id, [notes[1].id])


def sung_notes(data):
    return [n["lyric"] for n in yaml.safe_load(data)["voice_parts"][0]["notes"]]


def test_sing_as_in_the_single_dialog(qtbot, win, make_window):
    w = win
    w.doc.push_lyrics(flower(w.doc.score.notes()), "가사")
    before = w.doc.lyrics
    d = opened(qtbot, w)
    assert d.sing_as.currentData() == "text" and sung_notes(d.files[0].data)[:2] == ["꽃", "이"]  # 기본은 원문
    d.sing_as.setCurrentIndex(d.sing_as.findData("reading"))
    assert sung_notes(ready(qtbot, d)[0].data)[:2] == ["꼬", "치"] and w.doc.lyrics is before
    for k, on in (("midi", True), ("ufdata", True), ("musicxml", True), ("json", False), ("csv", False), ("lrc", False)):
        fmt(d, k)
        ready(qtbot, d)
        assert d.lyric_form.isRowVisible(d.sing_as) is on, k  # 쓰지 않는 형식에서는 보이지 않는다
    assert d.settings().sing_as == "reading"
    d.set_settings(P.program_default(P.SINGLE))
    assert d.sing_as.currentData() == "text"


def test_t127_score_time_is_offered_only_for_musicxml(qtbot, win):
    d = opened(qtbot, win)
    assert d.score_time.currentData() == "bars" and not d.time_form.isRowVisible(d.score_time)
    fmt(d, "musicxml")
    assert b"<divisions>4</divisions>" in ready(qtbot, d)[0].data and d.time_form.isRowVisible(d.score_time)
    d.score_time.setCurrentIndex(d.score_time.findData("clock"))
    assert b"<divisions>16</divisions>" in ready(qtbot, d)[0].data and d.settings().score_time == "clock"
    d.set_settings(P.program_default(P.SINGLE))
    assert d.score_time.currentData() == "bars"  # 기본은 마디에 맞춘 악보
    d.close()
    h = win.harmony
    h.add_region(result())
    h.export_dialog()
    d = h.export_dlg
    ready(qtbot, d)
    assert not d.time_form.isRowVisible(d.score_time)
    d.formats["musicxml"].setChecked(True)
    assert d.time_form.isRowVisible(d.score_time)
    d.score_time.setCurrentIndex(d.score_time.findData("clock"))
    files = ready(qtbot, d)
    qtbot.waitUntil(lambda: d.files is not None and any(f.fmt == "musicxml" for f in d.files), timeout=20_000)
    files = [f for f in d.files if f.fmt == "musicxml"]
    assert files and all(b"<divisions>16</divisions>" in f.data for f in files) and d.settings().score_time == "clock"


def test_sing_as_lrc_and_syllable_table_in_the_harmony_dialog(qtbot, win):
    h = win.harmony
    h.add_region(result())
    h.select_voice(h.current().voices[0].voice_id)
    h.doc.push_lyrics(flower(h.doc.score.notes()), "가사")
    before = h.doc.lyrics
    h.export_dialog()
    d = h.export_dlg
    files = ready(qtbot, d)
    assert not d.formats["lrc"].isChecked() and not d.tables["syllables"].isChecked() and not any(f.path.endswith(".lrc") for f in files)
    for k, c in d.formats.items():
        c.setChecked(k in ("ustx", "lrc", "csv"))
    d.tables["syllables"].setChecked(True)
    d.lrc_words.setChecked(True)
    d.sing_as.setCurrentIndex(d.sing_as.findData("reading"))
    ready(qtbot, d)
    qtbot.waitUntil(lambda: d.files is not None and any(f.path.endswith(".lrc") for f in d.files), timeout=20_000)
    lrc = next(f for f in d.files if f.path.endswith(".lrc")).data.decode("utf-8")
    assert "꽃" in lrc and "<" in lrc and "꼬" not in lrc  # LRC는 읽는 가사라 원문 그대로다
    rows = next(f for f in d.files if "음절" in f.path or "syllables" in f.path).data.decode("utf-8-sig")
    assert "꽃" in rows and "꼬" in rows
    assert any(b"\xea\xbc\xac" in f.data for f in d.files if f.fmt == "ustx") and h.doc.lyrics is before
    d.formats["ustx"].setChecked(False)
    assert not d.sing_as.isEnabled()
    kept = d.settings()
    assert (kept.sing_as, kept.lrc_words) == ("reading", True) and "syllables" in kept.csv_tables
    d.set_settings(P.program_default(P.HARMONY))
    assert d.sing_as.currentData() == "text" and not d.lrc_words.isChecked() and not d.tables["syllables"].isChecked()
