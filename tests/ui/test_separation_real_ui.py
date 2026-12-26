"""실제 가중치로 앱의 버튼을 눌러 도는 시험 (v0.7.5): 분리 → 듣기 → 다시 채보 → WAV → 저장·모델 없이 다시 열기 → 취소 뒤 다시 실행.

SONATLAS_VESPA_TRANSCRIBER_DIR·SONATLAS_VESPA_HEAD_DIR에 두 폴더를 지정해야 돈다. 없으면 건너뛴 것으로 남는다. 입력은 합성음이라 음질이나 정확도를 말해 주지 않는다."""

import os

import numpy as np
import pytest
import soundfile as sf

from amp.app.widgets import separation_page as SPG
from amp.devtools.voice_sep_cases import SR as CASE_SR
from amp.devtools.voice_sep_cases import make as make_case
from amp.export import separated_export as SX
from amp.project import separation_store as SS
from tests.ui.test_main_window import create
from tests.ui.test_separation_ui import heard, pick, settle

T, H = os.environ.get("SONATLAS_VESPA_TRANSCRIBER_DIR", ""), os.environ.get("SONATLAS_VESPA_HEAD_DIR", "")
pytestmark = pytest.mark.skipif(not (T and H), reason="SONATLAS_VESPA_TRANSCRIBER_DIR과 SONATLAS_VESPA_HEAD_DIR에 두 폴더를 지정하면 실제 가중치로 돌린다")


def test_separate_listen_retranscribe_export_reopen_and_cancel(qtbot, make_window, tmp_path):
    case = make_case("두 성부", "dev", 0)
    y = np.asarray(case.y, np.float32)
    assert len(y) > 7 * CASE_SR
    song = tmp_path / "duet.wav"
    sf.write(song, np.stack([y, y], 1), CASE_SR, subtype="FLOAT")
    w = make_window()
    create(qtbot, w, str(song))
    settle(qtbot, w)
    c = w.harmony.sep
    p = c.page
    w.session.set_vespa_dir("transcriber", T)
    w.session.set_vespa_dir("head", H)
    w.harmony._refresh_models()
    assert p.run.isEnabled(), p.model_state.text()
    p.set_span(1.0, 6.5)
    p.device.setCurrentIndex(p.device.findData("cpu"))
    p.run.click()
    qtbot.waitUntil(lambda: c.sep is not None or "못했습니다" in p.status.text(), timeout=180_000)
    settle(qtbot, w)
    s = c.sep
    assert s is not None, p.status.text()
    assert (s.offset, s.frames, s.sample_rate, s.meta["device"]) == (CASE_SR, int(5.5 * CASE_SR), CASE_SR, "cpu") and len(p.rows) >= 1
    assert np.allclose(s.read_mix(), y[s.offset:s.offset + s.frames], atol=1e-6) and w.doc.project.harmony is None  # 화음 구간이 없어도 되고, 음표를 만들지 않는다

    w.seek(3.0)
    pick(p, SPG.SUM)
    qtbot.waitUntil(lambda: len(c.listen.track_names()) >= 2, timeout=20_000)
    k = 3 * CASE_SR - s.offset
    total = sum(s.read(i) for i in range(5))
    assert np.allclose(heard(w, 3.0), total[k:k + 4000], atol=1e-3)
    pick(p, SPG.INPUT)
    assert np.allclose(heard(w, 3.0), s.read_mix()[k:k + 4000], atol=1e-3) and abs(w.current_time() - 3.0) < 0.02

    p.revoice.click()
    qtbot.waitUntil(lambda: c.take(c.slot) is not None or "못했습니다" in p.revoice_status.text(), timeout=90_000)
    assert c.take(c.slot) is not None and w.doc.project.harmony is None

    def export(ctl, folder, basis):
        ctl.export()
        d = ctl.export_dlg
        d.folder.setText(str(folder))
        d.basis.setCurrentIndex(d.basis.findData(basis))
        d.save.click()
        qtbot.waitUntil(lambda: d.last is not None or "못했습니다" in d.state.text(), timeout=30_000)
        doc = d.last
        d.reject()
        return doc

    one = export(c, tmp_path / "sel", SX.SELECTION)
    for f in one["files"]:
        got, sr = sf.read(tmp_path / "sel" / f["file"], dtype="float32")
        assert sr == CASE_SR and np.array_equal(got, s.read(f["slot"] - 1))

    assert w.save()
    settle(qtbot, w)
    root = w.session.folder.root
    w.close()
    w2 = make_window("w2")
    for part in ("transcriber", "head"):
        w2.session.set_vespa_dir(part, "")
    assert w2.open_project(str(root))
    qtbot.waitUntil(lambda: w2.session.audio is not None and w2.harmony.sep.sep is not None, timeout=20_000)
    c2 = w2.harmony.sep
    w2.harmony._refresh_models()
    assert not c2.page.run.isEnabled() and c2.sep.sid == s.sid
    full = export(c2, tmp_path / "song", SX.SONG)
    for f in full["files"]:
        got = sf.read(tmp_path / "song" / f["file"], dtype="float32")[0]
        assert len(got) == len(y) and np.array_equal(got[s.offset:s.offset + s.frames], s.read(f["slot"] - 1)) and not got[:s.offset].any() and not got[s.offset + s.frames:].any()

    w2.session.set_vespa_dir("transcriber", T)
    w2.session.set_vespa_dir("head", H)
    w2.harmony._refresh_models()
    c2.page.set_span(0.5, 6.0)
    c2.page.run.click()
    h = c2.handle
    qtbot.waitUntil(lambda: "%" in c2.page.status.text(), timeout=60_000)
    c2.page.cancel.click()
    qtbot.waitUntil(lambda: c2.handle is not h, timeout=60_000)
    settle(qtbot, w2)
    assert "취소했습니다" in c2.page.status.text() and [x.sid for x in SS.listing(w2.session.folder.paths.harmony)] == [s.sid]
    assert [d.name for d in SS.root_of(w2.session.folder.paths.harmony).iterdir()] == [s.sid]  # 만들던 폴더가 남지 않는다
    c2.page.run.click()
    qtbot.waitUntil(lambda: len(c2.items) == 2, timeout=180_000)
    assert c2.sep.sid != s.sid and c2.sep.frames == int(5.5 * CASE_SR)


def test_a_long_span_joined_both_ways_is_heard_exported_and_reopened(qtbot, make_window, tmp_path):
    """v0.7.5.1 T41: 30초를 넘는 구간을 앱에서 분리하면 언제나 공식 방식이다. 평가 도구의 겹쳐 이은 결과를 더해 같은 자리에서 번갈아 듣기 → WAV → 모델 없이 다시 열기."""
    from amp.devtools import voice_sep_score as SC
    from amp.engine.harmony import joins as J
    from amp.engine.harmony import separate as SP
    from amp.engine.worker_client import run_worker

    case = make_case("30초 경계", "dev", 0)
    y = np.asarray(case.y, np.float32)[: 34 * CASE_SR]
    song = tmp_path / "long.wav"
    sf.write(song, np.stack([y, y], 1), CASE_SR, subtype="FLOAT")
    w = make_window()
    create(qtbot, w, str(song))
    settle(qtbot, w)
    c = w.harmony.sep
    p = c.page
    w.session.set_vespa_dir("transcriber", T)
    w.session.set_vespa_dir("head", H)
    w.harmony._refresh_models()
    p.set_span(0.0, 34.0)
    p.device.setCurrentIndex(p.device.findData("cpu"))
    p.run.click()
    qtbot.waitUntil(lambda: c.sep is not None or "못했습니다" in p.status.text(), timeout=180_000)
    settle(qtbot, w)
    a = c.sep
    before = {f.name: f.read_bytes() for f in a.folder.iterdir()}
    assert SP.method_of(a) == J.OFFICIAL and "join" not in a.meta["key"] and [round(j["sample"] / CASE_SR) for j in a.meta["joins"]] == [30]

    b = SP.run_separation(w.session._pitch_input_job()(), 0.0, 34.0, w.session.folder.paths.harmony, run_worker, T, H, "cpu", method=J.OVERLAP)
    c.reload(b.sid)
    settle(qtbot, w)
    c.set_other(a.sid)
    assert c.sep.sid == b.sid and SP.method_of(b) == J.OVERLAP and b.frames == a.frames == len(y) and c.listen.other.sid == a.sid
    assert {f.name: f.read_bytes() for f in a.folder.iterdir()} == before  # 예전 결과는 그대로다
    j = b.meta["joins"][0]
    for k in range(5):
        assert np.array_equal(b.read(k)[: j["overlap"][0]], a.read(k)[: j["overlap"][0]])  # 첫 조각은 두 방식이 같은 계산이다
        for at in (j["from"], j["sample"], j["to"], J.SPAN):
            assert SC.click(b.read(k), at, CASE_SR) < SC.CLICK_RATIO or SC.click(y, at, CASE_SR) >= SC.CLICK_RATIO or SC.db(float(np.abs(np.diff(b.read(k)[at - 2: at + 2])).max()) ** 2) < SC.CLICK_DB

    w.seek(30.5)
    pick(p, SPG.SUM)
    qtbot.waitUntil(lambda: len(c.listen.track_names()) >= 2, timeout=30_000)
    k = int(30.5 * CASE_SR)
    for on, s in ((False, b), (True, a), (False, b)):
        p.swap.setChecked(on)
        assert np.allclose(heard(w, 30.5), sum(s.read(i) for i in range(5))[k:k + 4000], atol=1e-3) and abs(w.current_time() - 30.5) < 0.02

    assert w.save()
    settle(qtbot, w)
    root = w.session.folder.root
    w.close()
    w2 = make_window("w2")
    for part in ("transcriber", "head"):
        w2.session.set_vespa_dir(part, "")
    assert w2.open_project(str(root))
    qtbot.waitUntil(lambda: w2.session.audio is not None and w2.harmony.sep.sep is not None, timeout=20_000)
    c2 = w2.harmony.sep
    assert {x.sid for x in c2.items} == {a.sid, b.sid}
    c2.select(b.sid)
    c2.export()
    d = c2.export_dlg
    d.folder.setText(str(tmp_path / "out"))
    d.basis.setCurrentIndex(d.basis.findData(SX.SELECTION))
    d.save.click()
    qtbot.waitUntil(lambda: d.last is not None or "못했습니다" in d.state.text(), timeout=60_000)
    files = d.last["files"]
    d.reject()
    assert files and all(np.array_equal(sf.read(tmp_path / "out" / f["file"], dtype="float32")[0], b.read(f["slot"] - 1)) for f in files)
    settle(qtbot, w2)
