"""보컬 리버브 제거 창 (실험): 실제 작업 프로세스로 만들고, 취소하고, 번갈아 듣는다. 모델은 무작위 가중치의 작은 것이다 (소리 품질 시험이 아니다)."""

import os

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QMessageBox

from amp.app import dereverb_dialog as DD
from amp.engine import model_registry as R
from tests.test_dereverb import ckpt
from tests.ui.test_main_window import create


def names(w):
    return {n for n in w.player.tracks if n.startswith("dereverb:")}


def opened(qtbot, w, song, tmp_path):
    """분리 결과를 가져온 프로젝트에서 창을 연다."""
    create(qtbot, w, song)
    y, sr = sf.read(song, dtype="float32", always_2d=True)
    v = tmp_path / "v.wav"
    sf.write(v, y * 0.5, sr)
    w.session.import_stems(str(v))
    qtbot.waitUntil(lambda: w.session.track_audio("vocals") is not None and not w.session.busy, timeout=30_000)
    w.exporter.act_dry.trigger()
    return w.exporter.dry


def test_make_listen_and_reopen(qtbot, window, song, tmp_path, monkeypatch):
    w = window
    d = opened(qtbot, w, song, tmp_path)
    assert isinstance(d, DD.DereverbDialog) and w.exporter.act_dry in w.menu_export.actions() and "실험" in w.exporter.act_dry.text()
    assert not d.run_button.isEnabled() and not d.after.isEnabled()  # 모델을 고르기 전
    model = ckpt(tmp_path / "dereverb_small.ckpt")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (model, ""))
    d.pick.click()
    assert d.run_button.isEnabled()
    out = tmp_path / "마른 보컬"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(out), ""))
    stem = w.session.track_path("vocals")
    stem_bytes, revision, manifest = stem.read_bytes(), w.doc.revision, w.session.manifest
    w.player.set_track_state("vocals", solo=True)
    d.run_button.click()
    assert w.session.busy and d.close_button.text() == "취소" and not d.run_button.isEnabled()
    qtbot.waitUntil(lambda: d._handle is None, timeout=120_000)
    saved = tmp_path / "마른 보컬.wav"
    assert f"저장했습니다: {saved}" in d.state.text() and w.errors == [], d.state.text()
    info, vocal = sf.info(str(saved)), w.session.track_audio("vocals")
    assert (info.frames, info.samplerate, info.subtype) == (vocal.frames, vocal.sample_rate, "PCM_24")
    assert stem.read_bytes() == stem_bytes and w.doc.revision == revision and w.session.manifest is manifest  # 프로젝트는 그대로
    assert not [n for n in os.listdir(tmp_path) if n.startswith(".sonatlas-")]
    assert w.session.dereverb_file() == model and w.session.model_status("dereverb").state == R.AVAILABLE

    d.after.click()
    qtbot.waitUntil(lambda: names(w) == {DD.BEFORE, DD.AFTER}, timeout=20_000)
    st = w.player.track_state
    assert (st(DD.BEFORE)["gain"], st(DD.AFTER)["gain"]) == (0.0, 1.0) and st("vocals")["solo"]  # 사용자의 솔로는 그대로
    d.before.click()
    assert (st(DD.BEFORE)["gain"], st(DD.AFTER)["gain"]) == (1.0, 0.0)
    d.off.click()
    assert names(w) == set() and not st(DD.AFTER)["only"]

    d.after.click()
    d.close_button.click()
    qtbot.waitUntil(lambda: w.exporter.dry is None, timeout=5000)
    assert names(w) == set()
    w.exporter.act_dry.trigger()  # 다시 열면 만든 파일을 바로 들을 수 있다
    d = w.exporter.dry
    assert d.saved == str(saved) and d.model.text() == model and d.before.isEnabled()
    d.shut()


def test_cancel_asks_first_and_keeps_the_old_file(qtbot, window, song, tmp_path, monkeypatch):
    w = window
    d = opened(qtbot, w, song, tmp_path)
    d.model.setText(ckpt(tmp_path / "dereverb_small.ckpt"))
    out = tmp_path / "dry.wav"
    out.write_bytes(b"old")
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(out), ""))
    d.run_button.click()
    h = d._handle
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.No)
    d.close_button.click()
    assert d._handle is h and not h.token.cancelled and d.isVisible()
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    with qtbot.waitSignal(h.ended, timeout=60_000):
        d.close_button.click()
    qtbot.waitUntil(lambda: w.exporter.dry is None and not w.session.busy, timeout=10_000)
    assert out.read_bytes() == b"old" and w.exporter.dry_files == {} and w.errors == []
    assert not [n for n in os.listdir(tmp_path) if n.startswith(".sonatlas-")]


def test_a_locked_file_does_not_throw_the_result_away(qtbot, window, song, tmp_path, monkeypatch):
    """Windows에서 있던 파일을 다른 프로그램이 열어 두면 바꿔 쓸 수 없다. 오래 걸린 결과는 다른 이름으로 남긴다."""
    w = window
    d = opened(qtbot, w, song, tmp_path)
    d.model.setText(ckpt(tmp_path / "dereverb_small.ckpt"))
    out, second = tmp_path / "dry.wav", tmp_path / "dry (2).wav"
    out.write_bytes(b"old")
    second.write_bytes(b"mine")
    real = os.replace

    def replace(a, b, **k):
        if str(b) == str(out):
            raise PermissionError(13, "다른 프로세스가 파일을 사용 중")
        return real(a, b, **k)

    monkeypatch.setattr(os, "replace", replace)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(out), ""))
    d.run_button.click()
    qtbot.waitUntil(lambda: d._handle is None, timeout=120_000)
    third = tmp_path / "dry (3).wav"
    assert str(third) in d.state.text() and "다른 이름으로" in d.state.text() and d.saved == str(third)
    assert out.read_bytes() == b"old" and second.read_bytes() == b"mine" and sf.info(str(third)).frames == w.session.track_audio("vocals").frames
    assert not [n for n in os.listdir(tmp_path) if n.startswith(".sonatlas-")] and w.errors == []


def test_wrong_model_and_protected_places_are_explained(qtbot, window, song, tmp_path, monkeypatch):
    w = window
    d = opened(qtbot, w, song, tmp_path)
    d.model.setText(str(tmp_path / "없음.ckpt"))
    d.run_button.click()
    assert "찾을 수 없습니다" in d.state.text() and d._handle is None
    stem = w.session.track_path("vocals")
    before = stem.read_bytes()
    broken = tmp_path / "끊긴 파일.ckpt"
    broken.write_bytes(b"x")
    for model, out, text in ((str(broken), tmp_path / "a.wav", "리버브 제거 모델 파일(.ckpt)을 다시 고르세요"),
                             (ckpt(tmp_path / "MelBandRoformer.ckpt"), tmp_path / "a.wav", "리버브 제거 모델인지"),
                             (ckpt(tmp_path / "dereverb_small.ckpt"), stem, "분리 결과가 있는 자리")):
        d.model.setText(model)
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, _o=str(out), **k: (_o, ""))
        d.run_button.click()
        qtbot.waitUntil(lambda: d._handle is None, timeout=60_000)
        assert text in d.state.text(), d.state.text()
        assert "보컬 분리" not in d.state.text()  # 고칠 자리는 이 창이다. 분석 설정으로 보내지 않는다
    assert stem.read_bytes() == before and not (tmp_path / "a.wav").exists()
    assert w.errors == [] and w.session.dereverb_file() == ""  # 안 되는 모델은 기억하지 않는다


def test_closing_the_project_stops_and_closes_the_window(qtbot, window, song, tmp_path, monkeypatch):
    w = window
    d = opened(qtbot, w, song, tmp_path)
    d.model.setText(ckpt(tmp_path / "dereverb_small.ckpt"))
    out = tmp_path / "dry.wav"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(out), ""))
    d.run_button.click()
    h = d._handle
    with qtbot.waitSignal(h.ended, timeout=60_000):
        w.session.close()
    qtbot.waitUntil(lambda: w.exporter.dry is None, timeout=5000)
    assert not out.exists() and names(w) == set() and w.exporter.dry_files == {}


def test_without_a_vocal_the_window_says_what_to_do(qtbot, window, song):
    create(qtbot, window, song)
    window.exporter.act_dry.trigger()
    d = window.exporter.dry
    d.model.setText(song)
    assert "보컬 분석을 먼저" in d.source.text() and not d.run_button.isEnabled()
    d.shut()


def test_silenced_places_are_listed():
    assert DD.silenced_text([]) == ""
    t = DD.silenced_text([(102.24, 104.13)])
    assert "1군데" in t and "1:42.2~1:44.1" in t
    assert DD.silenced_text([(float(i), i + 0.5) for i in range(6)]).count("~") == 4


def test_only_tracks_win_over_solo_and_mute():
    from amp.audio.pcm import PcmMixer

    x = np.ones((1000, 2), np.float32)
    m = PcmMixer({"a": x, "b": x}, 44100, 44100, 2)
    m.set_state("a", solo=True)
    assert m.add_track("c", x, {"gain": 0.5, "only": True}) and m.audible() == [("c", 0.5)]
    m.set_states({"c": {"only": False}})
    assert m.audible() == [("a", 1.0)]


def test_window_grows_with_the_message(qtbot, window, song, tmp_path):
    """저장 안내가 여러 줄이 되어도 모델 파일 줄이 눌리지 않는다."""
    d = opened(qtbot, window, song, tmp_path)
    d.state.setText("저장했습니다: 파일\n" + DD.silenced_text([(1.0 * i, 1.0 * i + 0.5) for i in range(9)]) + "\n셋째 줄\n넷째 줄")
    qtbot.waitUntil(lambda: d.model.height() >= d.model.sizeHint().height() and d.state.height() >= d.state.heightForWidth(d.state.width()), timeout=5000)
    d.shut()
