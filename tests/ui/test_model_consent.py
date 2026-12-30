"""v0.8.6: 모델을 받기 전에 묻는다. 제한 모델 없이도 입력·편집·저장·내보내기가 된다 (T132의 일부)."""

from __future__ import annotations

import pytest
from PySide6.QtWidgets import QMessageBox

from amp.app import model_consent as MC

REAL_ASK = MC.ask  # window 픽스처가 바꾸기 전의 것


@pytest.fixture
def asked(monkeypatch):
    seen, answer = [], [False]
    monkeypatch.setattr(MC, "ask", lambda parent, needs, otherwise="": seen.append([n.key for n in needs]) or answer[0])
    return seen, answer


def _status(monkeypatch, w, **k):
    st = {"whisper": True, "torch": True, "whisper_models": [], "mms": False, "models_dir": ""} | k
    monkeypatch.setattr(w.session, "lyrics_install_status", lambda: st)


def test_lyrics_ask_before_download(window, monkeypatch, asked):
    """F6과 F7: 거절하면 작업이 시작되지 않는다. 허락하면 그 작업만 받아도 된다."""
    seen, answer = asked
    w = window
    _status(monkeypatch, w)
    ran = []
    monkeypatch.setattr(w.session, "lyrics_request", lambda *_a: object())
    monkeypatch.setattr(w.session, "run_recognition", lambda s, a, stage="": ran.append(("asr", s["allow_download"])))
    monkeypatch.setattr(w.session, "run_alignment", lambda s, a, mode="all", ids=None, stage="": ran.append(("align", s["allow_download"])))
    from amp.lyrics import guard

    w.doc.push_lyrics(guard.set_text(w.doc.lyrics, "하나 둘 셋"), "가사")
    w.lyrics.recognize()
    w.lyrics.align("all")
    assert seen == [["whisper", "mms"], ["mms"]] and ran == []
    answer[0] = True
    w.lyrics.recognize()
    w.lyrics.align("all")
    assert ran == [("asr", True), ("align", True)]
    _status(monkeypatch, w, whisper_models=["large-v3-turbo"], mms=True)
    seen.clear()
    w.lyrics.recognize()
    w.lyrics.align("all")
    assert seen == [] and ran[2:] == [("asr", False), ("align", False)]


def test_question_shows_size_terms_and_defaults_to_no(window, monkeypatch):
    got = {}

    def fake(box):
        got.update(text=box.text() + box.informativeText(), default=box.defaultButton().text(), escape=box.escapeButton().text(), buttons=[b.text() for b in box.buttons()])
        return 0

    monkeypatch.setattr(QMessageBox, "exec", fake)
    assert REAL_ASK(window, [MC.whisper_need("auto"), MC.MMS]) is False
    assert "1.2GB" in got["text"] and "비상업적 이용만" in got["text"] and "1.6GB" in got["text"] and "밖으로 보내지 않습니다" in got["text"]
    assert got["default"] == got["escape"] == "받지 않음" and set(got["buttons"]) == {"받고 실행", "받지 않음"}


def test_separation_asks_and_request_carries_answer(window, song, monkeypatch, asked):
    pytest.importorskip("torch")
    seen, answer = asked
    w = window
    w.session.create_from_audio(str(song))
    wait(w, lambda: w.session.audio is not None)
    monkeypatch.setattr("amp.engine.model_registry.demucs_ready", lambda model, *a, **k: False)
    ran = []
    monkeypatch.setattr(w.session, "run_analysis", lambda s, force_separation=False: ran.append(w.session._request(s, force_separation).allow_download))
    w.run_analysis()
    assert seen == [["htdemucs"]] and ran == []
    answer[0] = True
    w.run_analysis()
    assert ran == [True]
    monkeypatch.setattr("amp.engine.model_registry.demucs_ready", lambda model, *a, **k: True)
    w.session.downloads.clear()
    w.run_analysis()
    assert len(seen) == 2 and ran == [True, False]


@pytest.mark.parametrize(("answer", "ran", "sep"), [("none", 1, "none"), ("", 0, "htdemucs"), ("import", 0, "htdemucs")])
def test_missing_program_offers_other_ways(window, song, monkeypatch, asked, answer, ran, sep):
    """PyTorch·Demucs가 없으면 분석을 시작하기 전에 할 수 있는 일을 고르게 한다. 고른 것만 바꾼다."""
    w, got, opened = window, [], []
    w.session.create_from_audio(str(song))
    wait(w, lambda: w.session.audio is not None)
    monkeypatch.setattr("amp.app.main_window.separation_installed", lambda: False)
    monkeypatch.setattr(MC, "without_separation", lambda _w: answer)
    monkeypatch.setattr(w, "import_stems_dialog", lambda: opened.append(1))
    monkeypatch.setattr(w.session, "run_analysis", lambda s, force_separation=False: got.append(s.separation))
    w.run_analysis()
    assert len(got) == ran and w.inspector.analysis.settings().separation == sep and len(opened) == (answer == "import") and asked[0] == []


def test_worker_refusal_becomes_question(window, monkeypatch, asked):
    """악기·베이스: 작업이 '모델 없음'으로 멈추면 오류 창 대신 묻는다."""
    from amp.engine.worker_client import WorkerError

    seen, answer = asked
    w, errors, again = window, [], []
    w.session.error.connect(lambda *a: errors.append(a))
    answer[0] = True

    def job(_p, _t):
        raise WorkerError("model_missing", "보컬 분리 모델이 없습니다")

    h = w.session._submit("악기 소리 분리", job)
    MC.ask_when_missing(w, h, "htdemucs_6s", lambda: again.append(1))
    wait(w, lambda: bool(again))
    assert seen == [["htdemucs_6s"]] and errors == [] and "htdemucs_6s" in w.session.downloads


def wait(w, cond, limit=20.0):
    import time

    from PySide6.QtWidgets import QApplication

    end = time.monotonic() + limit
    while not cond():
        assert time.monotonic() < end, "기다리던 일이 일어나지 않음"
        QApplication.processEvents()
        time.sleep(0.005)


def test_worker_never_downloads_without_permission(monkeypatch, tmp_path):
    """받지 말라고 하면 가중치가 없을 때 네트워크를 쓰지 않고 멈춘다."""
    pytest.importorskip("demucs")
    torch = pytest.importorskip("torch")
    import numpy as np

    from amp.engine.dsp import separation as sep

    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "torch"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hf" / "hub"))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setattr(torch.hub, "download_url_to_file", lambda *a, **k: pytest.fail("내려받기를 시도함"))
    torch.hub.set_dir(str(tmp_path / "torch" / "hub"))
    try:
        with pytest.raises(sep.SeparationError) as e:
            sep._run_demucs("htdemucs", np.zeros((2, 4410), np.float32), "cpu", lambda f, m: None, allow_download=False)
    finally:
        torch.hub._hub_dir = None  # 처음 상태로
        monkeypatch.undo()
    assert e.value.code == "model_missing" and "내려받지 않았습니다" in str(e.value)


def test_registry_finds_hugging_face_copy(tmp_path, monkeypatch):
    from amp.engine import model_registry as R

    monkeypatch.setattr(R, "demucs_weight_files", lambda m, *_a: ["955717e8-8726e21a.th"])
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    ctx = R.RegistryContext(torch_hub_dir=str(tmp_path / "torch"))
    assert not R.demucs_ready("htdemucs", ctx)
    snap = tmp_path / "hub" / "models--adefossez--HTDemucs" / "snapshots" / "abc"
    snap.mkdir(parents=True)
    (snap / "htdemucs.yaml").write_text("models: ['955717e8']")
    assert not R.demucs_ready("htdemucs", ctx)
    (snap / "955717e8.safetensors").write_bytes(b"x")
    assert R.demucs_ready("htdemucs", ctx)


def test_nothing_allowed_at_start(window):
    assert window.session.downloads == set()
