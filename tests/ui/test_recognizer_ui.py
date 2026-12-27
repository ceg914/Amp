"""v0.8.0 인식 모델 바꾸기 (T98). 인식은 가짜다. 고른 모델이 요청에 그대로 실리고, 안 되면 다른 모델로 넘어가지 않는지 본다."""

import sys

from amp.app import recognizer_dialog as RD
from amp.lyrics import recognizers as RC
from tests.test_recognizers import qwen  # noqa: F401
from tests.ui.test_harmony_ui import win  # noqa: F401
from tests.ui.test_voice_lyrics_page import ears, go, sure, vl  # noqa: F401


def test_dialog_shows_the_terms_and_keeps_the_folder_of_each_model(qtbot, vl, win, qwen, monkeypatch):  # noqa: F811
    d = RD.RecognizerDialog(win.settings, win)
    qtbot.addWidget(d)
    ok = d.buttons.button(d.buttons.StandardButton.Ok)
    assert d.model.currentData() == RC.WHISPER and ok.isEnabled() and d.path.isHidden()
    d.model.setCurrentIndex(d.model.findData(RC.QWEN3))
    assert not ok.isEnabled() and "폴더를 정하지 않음" in d.state.text() and "단어 시각 없음" in d.table.text() and "Apache-2.0" in d.table.text() and not d.python.isHidden()
    d.path.setText(str(qwen))
    assert "python" in d.state.text() and not ok.isEnabled()
    d.python.setText(sys.executable)
    assert ok.isEnabled()
    monkeypatch.setattr(RC, "missing_modules", lambda *_a: ["transformers"])
    d.run_check()
    qtbot.waitUntil(lambda: "transformers" in d.state.text(), timeout=5000)
    assert not ok.isEnabled()
    monkeypatch.setattr(RC, "missing_modules", lambda *_a: [])
    d.run_check()
    qtbot.waitUntil(ok.isEnabled, timeout=5000)
    d.accept()
    assert RD.load(win.settings) == RC.Choice(RC.QWEN3, str(qwen), sys.executable)
    d.model.setCurrentIndex(d.model.findData(RC.WHISPER))
    d.accept()
    assert RD.load(win.settings).key == RC.WHISPER and RD.load(win.settings, RC.QWEN3).path == str(qwen)  # 바꿨다 돌아와도 폴더가 남는다


def test_a_model_that_cannot_run_is_not_replaced(qtbot, vl, win, ears, qwen):  # noqa: F811
    c, p = vl, vl.page
    RD.save(win.settings, RC.Choice(RC.QWEN3, str(qwen / "없음"), sys.executable))
    sure(c)
    assert "파일이 없음" in p.recognizer.text()
    go(qtbot, c, 0)
    assert not ears.calls and "대신 실행하지 않았습니다" in p.status.text() and not c.items


def test_the_draft_says_which_model_made_it(qtbot, vl, win, ears, qwen, monkeypatch):  # noqa: F811
    c, p = vl, vl.page
    monkeypatch.setattr(RC, "missing_modules", lambda *_a: [])
    RD.save(win.settings, RC.Choice(RC.QWEN3, str(qwen), sys.executable))
    sure(c)
    seen = []
    real = ears.__class__.__call__

    def listen(command, args, progress=None, token=None, numba=None, python=None):
        seen.append((command, python, args.get("recognizer")))
        out = real(ears, command, args, progress, token, numba)
        if command == "asr":  # 단어 시각이 없는 모델의 답으로 바꾼다
            import json
            from pathlib import Path

            f = Path(args["out_dir"], "asr.json")
            r = json.loads(f.read_text(encoding="utf-8"))
            r["model"] = RC.QWEN3
            r["segments"][0] |= {"words": [], "avg_logprob": None, "no_speech_prob": None, "compression_ratio": None}
            f.write_text(json.dumps(r), encoding="utf-8")
        return out

    from amp.lyrics import engine as LE

    monkeypatch.setattr(LE, "run_worker", listen)
    go(qtbot, c, 0)
    assert seen[0] == ("asr", sys.executable, {"key": RC.QWEN3, "path": str(qwen)}) and all(py is None for cmd, py, _r in seen if cmd != "asr")
    d = c.draft
    assert d is not None and d.info["recognizer"] == RC.QWEN3 and "qwen3-asr-0.6b" in p.info.text()
    assert str(qwen) not in win.session.folder.root.joinpath("project.json").read_text(encoding="utf-8")  # 모델의 자리는 프로젝트에 적지 않는다
