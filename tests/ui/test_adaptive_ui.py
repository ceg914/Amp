"""v0.7.2 화면: 보컬 정밀 → 목적별(피치 소스 선택·부분 재분석·출처)과 검토(교차 검증·채택·음절 후보), 음향 분석의 새 칸.
외부 피치 모델은 저장된 결과를 흉내 내 넣는다 (토치 없이). 음표·가사는 사용자가 적용할 때만 바뀐다."""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from amp.compare import suggestions as S
from amp.core import result_meta as RM
from amp.devtools.synth import SR, breath_noise, sung
from amp.engine import pitch_policy as PP
from amp.engine import pitch_runs as PR
from tests.ui.test_main_window import create


@pytest.fixture
def phrase_song(tmp_path):
    mel = [(0.5, 1.4, 64), (1.5, 2.6, 67), (3.4, 4.4, 69), (4.5, 5.6, 67)]
    y = sung(mel, 6.5, vibrato_cents=45) + breath_noise(6.5, [(2.85, 3.3)], level_db=-32)
    y = y + np.random.default_rng(0).standard_normal(len(y)).astype(np.float32) * 1e-4
    p = tmp_path / "프레이즈.wav"
    sf.write(p, np.stack([y, y], 1), SR)
    return str(p)


@pytest.fixture
def ready(qtbot, window, phrase_song):
    """보컬 분석과 음향 분석까지 끝난 창. FCPE 결과(4.0~4.3초 무성)를 저장해 둔다."""
    w = window
    create(qtbot, w, phrase_song)
    qtbot.waitUntil(lambda: not w.session.busy, timeout=20_000)
    w.run_sample_analysis()
    qtbot.waitUntil(lambda: w.doc.project.analysis is not None and not w.session.busy, timeout=20_000)
    from dataclasses import replace

    from amp.core.model import Note

    mel = [(0.5, 1.4, 64), (1.5, 2.6, 67), (3.4, 4.4, 69), (4.5, 5.6, 67)]  # 시험용 분석의 음표 대신 소리에 맞는 음표
    w.doc.set_analysis(replace(w.doc.project.analysis, notes=tuple(Note(f"m{i}", a, b, m) for i, (a, b, m) in enumerate(mel))))
    prec = w.precision
    w.show_side_panel(prec.panel)
    qtbot.waitUntil(lambda: prec.page.model_state["pyin"].text() != "확인 중…", timeout=20_000)
    prec.panel.acoustics.run.click()
    qtbot.waitUntil(lambda: prec.acoustics.res is not None and not w.session.busy, timeout=120_000)
    inp = w.session._pitch_input_job()()
    from amp.app.session import run_worker

    paths = w.session.folder.paths
    req = PR.PitchRunRequest(inp, str(paths.analysis), ("pyin",), cache_root=str(paths.cache))
    f0 = np.array(PR.run_models(req, run_worker).runs[0].f0_hz)  # 음향 분석이 남긴 캐시에서
    f0[400:430] = np.nan
    st = PR.settings_for("fcpe", req.fmin, req.fmax, None)
    meta = RM.make_meta(PR.SCHEMA, PR.SCHEMA_VERSION, inp.source_sha256, input_kind=inp.kind, input_id=inp.input_id,
                        input_hash=inp.input_hash, model_id="fcpe", model_version="시험", analysis_settings=st)
    PR.PitchRunStore(w.session.folder.paths.analysis).save(PR.PitchRun(
        PR.run_key("fcpe", inp, st, None), meta, 0, f0.astype(np.float32), np.isfinite(f0).astype(np.float32), np.isfinite(f0),
        {"confidence_kind": "fcpe_activation", "device": "cpu"}))
    prec.usable = {"pyin", "fcpe"}
    prec.refresh()
    return w


def notes_of(w):
    return [(n.id, n.start, n.end, n.pitch) for n in w.doc.score.notes()]


def test_purpose_page_changes_only_the_chosen_analysis(qtbot, ready):
    w, prec = ready, ready.precision
    page, check = prec.panel.purpose, prec.check
    before, notes = prec.acoustics.res, notes_of(w)
    assert not page.combos["notes"].isEnabled() and not page.combos["voices"].isEnabled()
    assert page.mode.currentData() == "basic" and not page.rerun.isEnabled()
    cb = page.combos["onsets"]
    cb.setCurrentIndex(cb.findData("fcpe"))
    assert page.mode.currentData() == "manual" and "재분석 필요" in page.states["onsets"].text() and page.rerun.isEnabled()
    assert prec.acoustics.res is before  # 고르기만 해서는 계산하지 않는다
    page.rerun.click()
    qtbot.waitUntil(lambda: prec.acoustics.res is not before and not w.session.busy, timeout=60_000)
    qtbot.waitUntil(lambda: "FCPE" in page.states["onsets"].text() and not page.rerun.isEnabled(), timeout=10_000)
    res = prec.acoustics.res
    assert res.pitch_source("boundaries")["model_id"] == "fcpe" and res.pitch_source("vibrato")["model_id"] == "pyin"
    assert res.meta["breath"].created_at == before.meta["breath"].created_at
    text = page.provenance.toPlainText()
    assert "결과 id" in text and "분석 입력" in text and "FCPE" in text
    assert notes_of(w) == notes
    # 음정 비교·멜리스마 보조는 저장한 결과를 바로 쓴다
    cb = page.combos["intonation"]
    cb.setCurrentIndex(cb.findData("fcpe"))
    c = check.purpose_curve("intonation")
    assert c is not None and not np.isfinite(c.f0_hz[405:425]).any() and check.purpose_curve("melisma") is None
    saved = PP.load(w.session.folder.paths.analysis)
    assert saved.model_for("intonation") == "fcpe" and saved.mode == "manual"
    page.mode.setCurrentIndex(page.mode.findData("basic"))
    assert check.policy.model_for("onsets") == "pyin" and check.needs_rerun() == ["onsets"]


def test_cross_check_review_adopt_and_composite(qtbot, ready):
    w, prec = ready, ready.precision
    page, check, notes = prec.panel.check, prec.check, notes_of(ready)
    page.buttons["run"].click()
    qtbot.waitUntil(lambda: check.result is not None and not w.session.busy, timeout=120_000)
    rows = [page.regions.topLevelItem(i) for i in range(page.regions.topLevelItemCount())]
    assert rows and any("한 모델만 유성" in r.text(2) for r in rows)
    i = next(i for i, r in enumerate(rows) if "한 모델만 유성" in r.text(2))
    page.regions.setCurrentItem(page.regions.topLevelItem(i))
    g = check.current()
    assert abs(g.start - 4.0) < 0.05 and "모델:" in page.detail.text() and page.model.count() == 2
    assert any(k.startswith("check:") for k in w.view.roll.overlay_curves.layer_keys())
    assert any(it.category == "pitch" for it in w.review.extra_items)  # 기존 오류 검토에도 있다
    page.buttons["checked"].click()
    assert page.regions.currentItem().text(6) == "확인 완료"
    w.doc.undo_stack.undo()
    assert page.regions.topLevelItem(i).text(6) == "검토 필요"

    page.model.setCurrentIndex(page.model.findText("FCPE"))
    page.buttons["adopt"].click()
    assert len(check.policy.regions) == 1 and check.policy.regions[0].origin == "user" and "FCPE" in page.adopted.text()
    assert prec.acoustics.res.pitch_source("vibrato")["model_id"] == "pyin"  # 채택만으로는 분석이 바뀌지 않는다
    mode = prec.panel.purpose.mode
    mode.setCurrentIndex(mode.findData("adaptive"))
    before = prec.acoustics.res
    prec.panel.purpose.rerun.click()
    qtbot.waitUntil(lambda: prec.acoustics.res is not before and not w.session.busy, timeout=60_000)
    assert prec.acoustics.res.pitch_source("vibrato")["model_id"] == PP.COMPOSITE
    qtbot.waitUntil(lambda: check.needs_rerun() == [], timeout=10_000)
    page.regions.setCurrentItem(page.regions.topLevelItem(i))
    page.buttons["unadopt"].click()
    assert check.policy.regions == () and "vibrato" in check.needs_rerun()  # 조합이 달라졌으니 다시 분석해야 한다
    assert notes_of(w) == notes
    # 음향 분석 탭의 모델별 비브라토
    t = prec.panel.acoustics.vib_models
    assert {t.topLevelItem(k).text(1) for k in range(t.topLevelItemCount())} >= {"pYIN", "FCPE"}


def test_acoustic_page_shows_method_and_other_sounds(qtbot, ready):
    w, prec = ready, ready.precision
    p, ac = prec.panel.acoustics, prec.acoustics
    assert p.vibrato.topLevelItem(0).text(7) == "파형" and "센트" in p.vibrato.topLevelItem(0).toolTip(3)
    assert "확률이 아닙니다" in p.breaths.topLevelItem(0).toolTip(5) and p.breaths.topLevelItem(0).toolTip(6)
    p.breaths.topLevelItem(0).setSelected(True)
    p.b_confirm.click()
    vib_time = ac.res.meta["vibrato"].created_at
    p.breath_version.setCurrentIndex(p.breath_version.findData("1"))
    before = ac.res
    p.breath_only.click()
    qtbot.waitUntil(lambda: ac.res is not before and not w.session.busy, timeout=60_000)
    assert ac.res.breath_version == "1" and ac.res.meta["vibrato"].created_at == vib_time
    assert [b.status for b in ac.res.breaths if b.start < 3.3 and b.end > 2.85] == ["confirmed"]  # 확정은 방식을 바꿔도 남는다
    assert "이전 방식" in p.summary.toPlainText()
    p.breath_filter.setCurrentIndex(p.breath_filter.findData("others"))
    assert not p.b_confirm.isEnabled()
    p.phrases.setCurrentItem(p.phrases.topLevelItem(1))
    p.play_phrase.click()
    a, b = w.player.loop_region
    assert a < 3.5 and b > 5.4 and w.player.loop_enabled


def test_without_external_models_page_explains(qtbot, window, phrase_song):
    w = window
    create(qtbot, w, phrase_song)
    qtbot.waitUntil(lambda: not w.session.busy, timeout=20_000)
    w.show_side_panel(w.precision.panel)
    qtbot.waitUntil(lambda: w.precision.page.model_state["pyin"].text() != "확인 중…", timeout=20_000)
    w.precision.usable = {"pyin"}
    w.precision.refresh()
    page = w.precision.panel.check
    assert not page.buttons["run"].isEnabled() and "install_pitch" in page.stats.text()
    pp = w.precision.panel.purpose
    pp.mode.setCurrentIndex(pp.mode.findData("vibrato"))
    assert "외부 피치 모델이 없어" in pp.reason.text() and pp.combos["vibrato"].currentData() == "pyin"
    assert "설치 안 됨" in pp.combos["vibrato"].itemText(pp.combos["vibrato"].findData("fcpe"))


def test_syllable_candidates_apply_and_undo(qtbot, ready):
    from amp.lyrics import linking, ops

    w, prec = ready, ready.precision
    st = ops.apply_text(w.doc.lyrics, "가 나 다 라")
    ids = [s.id for s in st.text.syllables]
    st = ops.set_times(st, {ids[0]: (0.5, 1.4), ids[1]: (1.5, 3.2), ids[2]: (3.4, 4.4), ids[3]: (4.5, 5.6)}, source="model")
    w.doc.push_lyrics(linking.auto_link(st, w.doc.score.notes()), "가사")
    prec.refresh()
    assert prec.panel.check.buttons["syllables"].isEnabled()
    lyr = w.doc.lyrics
    assert prec.check.find_syllables() == 1
    assert w.doc.lyrics is lyr  # 찾기만으로는 바뀌지 않는다
    s = next(x for x in w.doc.project.suggestions.items if x.suggestion_type == "syllable")
    assert s.proposed_changes["syllable_id"] == ids[1] and "나" in s.summary() and any("숨" in e for e in s.evidence)
    notes = notes_of(w)
    # 바꾸기 전·뒤를 가사·파형·스펙트로그램 줄에 겹쳐 본다 (편집하지 않음)
    p = w.suggest.panel
    p.type_filter.setCurrentIndex(p.type_filter.findData("syllable"))
    p.table.selectRow(0)
    want = [((1.5, 3.2), (s.proposed_changes["start"], s.proposed_changes["end"]))]
    assert w.waveform.guides == w.spectrogram.guides == w.lyric_lane.guides == want
    p.buttons["compare"].click()
    assert not w.waveform.isHidden() and not w.spectrogram.isHidden()
    a, b = w.view.visible_time_range()
    assert a <= 1.5 and b >= 3.2 and b - a < 6.0 and w.doc.lyrics is lyr
    w.waveform.grab(), w.spectrogram.grab(), w.lyric_lane.grab()  # 그리기 오류가 없는지
    p.buttons["listen"].click()
    assert w.player.loop_enabled and w.player.loop_region == pytest.approx((1.2, 3.5), abs=0.02)
    w.player.stop()
    p.preview.setChecked(False)
    assert w.waveform.guides == []
    applied, skipped = w.doc.apply_suggestions([s.suggestion_id])
    assert applied == 1 and not skipped and notes_of(w) == notes
    t = w.doc.lyrics.alignment.timing(ids[1])
    assert abs(t.end - 2.6) < 0.06 and t.start == pytest.approx(1.5, abs=0.02)
    w.doc.undo_stack.undo()
    assert w.doc.lyrics.alignment.timing(ids[1]).end == pytest.approx(3.2)
    assert next(x for x in w.doc.project.suggestions.items if x.suggestion_id == s.suggestion_id).status == S.PENDING
    # 적용한 뒤 저장하고 파일에서 다시 읽는다
    w.doc.undo_stack.redo()
    kept = w.doc.lyrics.alignment.timing(ids[1])
    assert w.save()
    from amp.project import workspace as W

    again, _report = W.open_folder(w.session.folder.root)[0].load_project()
    t = again.lyrics.alignment.timing(ids[1])
    assert (t.start, t.end) == pytest.approx((kept.start, kept.end), abs=1e-4)
    item = next(x for x in again.suggestions.items if x.suggestion_id == s.suggestion_id)
    assert item.status == S.ACCEPTED and item.suggestion_type == "syllable" and item.evidence == s.evidence


def test_truth_editor_dialog(qtbot, ready, monkeypatch):
    from amp.app.validation_dialog import TruthEditor, ValidationDialog
    from amp.engine import validation as V

    monkeypatch.setattr(V, "MIN_S", 5.0)
    dlg = ValidationDialog(ready)
    qtbot.addWidget(dlg)
    dlg.start.setValue(0.0)
    dlg.end.setValue(6.4)
    for k in ("pitch", "vibrato", "breaths", "boundaries"):
        dlg.items[k].setChecked(True)
    vs = dlg.save_current()
    assert vs is not None
    ed = TruthEditor(vs, dlg)
    qtbot.addWidget(ed)
    assert set(ed.tables) == {"vibrato", "breaths", "boundaries"}
    ed.tables["breaths"].item(0, 1).setText("가")
    ed.accept()
    assert "숫자가 아닙니다" in ed.error.text() and ed.result_set.edited == []
    ed.tables["breaths"].item(0, 1).setText("3.31")
    ed.tables["vibrato"].item(0, 3).setText("50")
    ed.apply_pitch()
    ed.accept()
    assert ed.result_set.edited == ["breaths", "pitch", "vibrato"]
    assert ed.result_set.items["breaths"][0]["end"] == 3.31 and ed.result_set.items["vibrato"][0]["extent_pp_cents"] == 100.0
