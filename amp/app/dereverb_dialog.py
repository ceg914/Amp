"""보컬 리버브 제거 창 (실험). 분리한 보컬에서 울림을 지운 WAV를 따로 만들고, 지우기 전과 번갈아 듣는다.

프로젝트의 보컬·분석 결과·음표는 바꾸지 않는다. 모델 파일은 사용자가 받아서 고른다. 이 프로그램은 내려받지 않는다.
계산은 amp.engine.dsp.dereverb가 작업 프로세스에서 한다.
"""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import QEvent, Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QButtonGroup, QCheckBox, QDialog, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QProgressBar, QPushButton, QVBoxLayout, QWidget

from amp.app.widgets.harmony_panel import button, hint
from amp.audio.data import AudioData

MODEL_PAGE = "https://huggingface.co/anvuew/dereverb_mel_band_roformer"
BEFORE, AFTER = "dereverb:before", "dereverb:after"  # 견줘 들을 때만 재생기에 올리는 트랙
KINDS = "PyTorch 체크포인트 (*.ckpt *.pth *.pt *.safetensors);;모든 파일 (*)"


def clock(sec: float) -> str:
    return f"{int(sec // 60)}:{sec % 60:04.1f}"


def silenced_text(spans, limit: int = 4) -> str:
    """뒤에 남은 소리를 지운 자리. 들어 볼 수 있게 시각을 적는다."""
    if not spans:
        return ""
    shown = ", ".join(f"{clock(a)}~{clock(b)}" for a, b in spans[:limit])
    return f"뒤에 남은 소리를 지운 곳 {len(spans)}군데: {shown}{' 등' if len(spans) > limit else ''}. 목소리가 함께 사라지지 않았는지 들어 보세요."


def _line(first: QWidget | None, *rest: QWidget) -> QWidget:
    box = QWidget()
    r = QHBoxLayout(box)
    r.setContentsMargins(0, 0, 0, 0)
    if first is None:
        r.addStretch(1)
    else:
        r.addWidget(first, 1 if rest else 0)
    for x in rest:
        r.addWidget(x)
    if first is not None and not rest:
        r.addStretch(1)
    return box


class DereverbDialog(QDialog):
    def __init__(self, ctl, folder: str, last: str = "", parent=None) -> None:
        super().__init__(parent)
        self.ctl, self.w, self.folder = ctl, ctl.w, folder
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle("보컬 리버브 제거 (실험)")
        self.setMinimumWidth(600)
        self._handle = self._reading = None
        self._after: AudioData | None = None
        self.saved = last if last and os.path.isfile(last) else ""
        lay = QVBoxLayout(self)
        lay.addWidget(hint("분리한 보컬에서 울림과 뒤에 깔린 코러스를 줄인 WAV를 따로 만듭니다. 프로젝트의 보컬과 음표는 그대로입니다. "
                           "한 곡으로만 확인했습니다. 메인과 같은 음으로 겹쳐 부른 코러스는 남고, 좌우로 퍼진 소리는 거의 가운데로 모입니다."))
        box = QGroupBox("만들기")
        v, f = QVBoxLayout(box), QFormLayout()
        v.addLayout(f)
        self.source = QLabel("")
        self.source.setWordWrap(True)
        f.addRow("보컬", self.source)
        self.model = QLineEdit(self.w.session.dereverb_file())
        self.model.setPlaceholderText("받아 둔 .ckpt 파일")
        self.pick = QPushButton("고르기…")
        f.addRow("모델 파일", _line(self.model, self.pick))
        v.addWidget(hint("모델은 직접 받아서 고릅니다. anvuew/dereverb_mel_band_roformer의 sdr_19.1729 파일(.ckpt, 913MB)로 확인했습니다. "
                         "함께 있는 .yaml도 같은 폴더에 두세요. 모델의 이용 조건은 GPL-3.0입니다."))
        self.tidy = QCheckBox("뒤에 남은 소리도 지우기")
        self.tidy.setChecked(True)
        self.tidy.setToolTip("모델이 목소리가 아니라고 보고 크게 줄였지만 다 지우지 못한 소리가 0.3초 넘게 이어지면 마저 지웁니다. 지운 자리는 끝난 뒤 알려 줍니다.")
        v.addWidget(self.tidy)
        self.page, self.run_button = button("모델 받는 곳 열기", MODEL_PAGE), button("지워서 저장…", primary=True)
        v.addWidget(_line(None, self.page, self.run_button))
        lay.addWidget(box)
        listen = QGroupBox("견줘 듣기")
        r = QHBoxLayout(listen)
        self.modes = QButtonGroup(self)
        self.off, self.before, self.after = (QPushButton(t) for t in ("원래 재생", "지우기 전 보컬", "지운 보컬"))
        for b in (self.off, self.before, self.after):
            b.setCheckable(True)
            self.modes.addButton(b)
            r.addWidget(b)
        r.addStretch(1)
        self.off.setChecked(True)
        listen.setToolTip("재생 위치는 그대로 두고 들리는 소리만 바꿉니다. 트랙의 솔로·음소거는 바꾸지 않습니다.")
        lay.addWidget(listen)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.hide()
        lay.addWidget(self.bar)
        self.state = QLabel("" if not self.saved else f"지난번에 저장한 파일: {self.saved}")
        self.state.setWordWrap(True)
        self.state.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(self.state)
        lay.addStretch(1)
        self.open_folder, self.close_button = button("폴더 열기"), QPushButton("닫기")
        lay.addWidget(_line(None, self.open_folder, self.close_button))
        for b in self.findChildren(QPushButton):
            b.setAutoDefault(False)
        self.pick.clicked.connect(self._pick)
        self.page.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(MODEL_PAGE)))
        self.model.textChanged.connect(self._sync)
        self.run_button.clicked.connect(self._run)
        self.modes.buttonClicked.connect(lambda _b: self._listen())
        self.open_folder.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.dirname(self.saved) or self.folder)))
        self.close_button.clicked.connect(self.reject)
        s = self.w.session
        s.tracksChanged.connect(self._tracks_changed)
        s.busyChanged.connect(self._sync)
        s.closed.connect(self.shut)
        self._sync()

    def event(self, e) -> bool:
        """안내 글이 두 줄이 되면 창도 그만큼 늘린다. 그냥 두면 위쪽 입력 줄이 눌려 글자가 잘린다."""
        done = super().event(e)
        if e.type() == QEvent.Type.LayoutRequest and self.layout() is not None:
            need = self.layout().totalHeightForWidth(self.width())
            if need > self.height():
                self.resize(self.width(), need)
        return done

    def _sync(self, *_a) -> None:
        s, idle = self.w.session, self._handle is None
        vocal = s.track_audio("vocals")
        self.source.setText("아직 없습니다. 보컬 분석을 먼저 하거나, 분석 > 외부 분리 결과 가져오기로 보컬을 넣으세요." if vocal is None else
                            f"이 프로젝트의 분리한 보컬 ({clock(vocal.duration)})")
        self.run_button.setEnabled(idle and vocal is not None and bool(self.model.text().strip()) and not s.busy)
        self.run_button.setToolTip("다른 분석이 끝난 뒤에 할 수 있습니다." if idle and s.busy else "")
        for x in (self.model, self.pick, self.tidy):
            x.setEnabled(idle)
        for b in (self.off, self.before, self.after):
            b.setEnabled(vocal is not None and bool(self.saved) and self._reading is None)
        self.open_folder.setEnabled(bool(self.saved))
        self.close_button.setText("닫기" if idle else "취소")
        self.bar.setVisible(not idle)

    def _pick(self) -> None:
        start = self.model.text() if os.path.isfile(self.model.text()) else ""
        path, _ = QFileDialog.getOpenFileName(self, "리버브 제거 모델 파일", start, KINDS)
        if path:
            self.model.setText(path)

    def _save_as(self) -> str:
        path, _ = QFileDialog.getSaveFileName(self, "리버브를 지운 보컬", os.path.join(self.folder, f"{self.w.session.folder.name}_vocals_dry.wav"), "WAV 24-bit (*.wav)")
        if not path or path.lower().endswith(".wav"):
            return path
        path += ".wav"  # 저장 창은 확장자를 뺀 이름으로만 물었다
        if os.path.exists(path):
            ans = QMessageBox.question(self, "덮어쓰기", f"{os.path.basename(path)}이(가) 이미 있습니다. 덮어쓸까요?")
            if ans != QMessageBox.StandardButton.Yes:
                return ""
        return path

    # --- 만들기 -------------------------------------------------------------------------------

    def _run(self) -> None:
        model, s = self.model.text().strip(), self.w.session
        if not os.path.isfile(model):
            self.state.setText(f"모델 파일을 찾을 수 없습니다: {model}")
            return
        out = self._save_as()
        if not out:
            self.state.setText("저장하지 않았습니다.")
            return
        h = s.run_dereverb(model, out, self.w.inspector.analysis.settings().device, self.tidy.isChecked())
        if h is None:
            self.state.setText("다른 분석이 끝난 뒤에 다시 누르세요.")
            return
        self._handle = h
        self.bar.setValue(0)
        self.state.setText("모델을 읽는 중…")
        self._sync()

        def over(text: str) -> bool:
            if self._handle is not h:
                return False
            self._handle = None
            self.state.setText(text)
            self._sync()
            return True

        def moved(f: float, text: str) -> None:
            if self._handle is h:
                self.bar.setValue(int(1000 * f))
                self.state.setText(text + "…" if text else "")

        def finished(info: dict) -> None:
            self._stop_listening()
            self._after = self._reading = None
            self.saved = self.ctl.dry_files[str(s.folder.root)] = info["path"]
            s.set_dereverb_file(model)
            moved_to = "있던 파일을 바꿀 수 없어 다른 이름으로 저장했습니다 (다른 프로그램이 열어 둔 것 같습니다)" if info.get("moved") else "저장했습니다"
            over("\n".join(x for x in (f"{moved_to}: {self.saved}", silenced_text(info.get("silenced")), str(info.get("note") or "")) if x))

        h.progress.connect(moved)
        h.finished.connect(lambda info: self._handle is h and finished(info))
        h.failed.connect(lambda msg, _d: over(f"만들지 못했습니다: {msg}"))
        h.cancelled.connect(lambda: over("취소했습니다. 저장하지 않았습니다."))

    # --- 견줘 듣기 ------------------------------------------------------------------------------

    def _listen(self) -> None:
        p = self.w.player
        if self.off.isChecked():
            self._stop_listening()
            return
        vocal = self.w.session.track_audio("vocals")
        if self._after is None:
            self._read()
            return
        if (self._after.frames, self._after.sample_rate) != (vocal.frames, vocal.sample_rate):
            self.off.setChecked(True)
            self.state.setText("저장한 파일의 길이가 지금 보컬과 달라 견줘 들을 수 없습니다. 다시 만드세요.")
            return
        on = self.after.isChecked()
        p.set_track_states({BEFORE: {"gain": 0.0 if on else 1.0, "only": True}, AFTER: {"gain": 1.0 if on else 0.0, "only": True}})
        for name, audio in ((BEFORE, vocal), (AFTER, self._after)):
            if name not in p.tracks:
                p.set_track(name, audio)

    def _read(self) -> None:
        path = self.saved

        def job(_p, _t):
            import numpy as np
            import soundfile as sf

            y, sr = sf.read(path, dtype="float32", always_2d=True)
            return AudioData(np.ascontiguousarray(y), sr)

        def done(audio) -> None:
            if self._reading is h:
                self._reading, self._after = None, audio
                self._sync()
                self._listen()

        def failed(msg: str) -> None:
            if self._reading is h:
                self._reading = None
                self.off.setChecked(True)
                self.state.setText(f"저장한 파일을 읽지 못했습니다: {msg}")
                self._sync()

        h = self._reading = self.w.runner.submit("지운 보컬 읽기", job)
        self._sync()
        h.finished.connect(done)
        h.failed.connect(lambda msg, _d: failed(msg))

    def _stop_listening(self) -> None:
        p = self.w.player
        self.off.setChecked(True)
        p.set_track_states({n: {"gain": 0.0, "only": False} for n in (BEFORE, AFTER)})
        for n in (BEFORE, AFTER):
            if n in p.tracks:
                p.set_track(n, None)

    def _tracks_changed(self) -> None:
        """보컬을 다시 분리했거나 보컬 없는 구간이 바뀌었다."""
        self._stop_listening()
        self._sync()

    # --- 닫기 ----------------------------------------------------------------------------------

    def reject(self) -> None:
        if self._handle is not None:
            ans = QMessageBox.question(self, "리버브 제거", "지우는 중입니다. 그만둘까요?")
            if ans != QMessageBox.StandardButton.Yes:
                return
        self.shut()

    def shut(self) -> None:
        """묻지 않고 닫는다. 프로젝트를 닫거나 프로그램을 끝낼 때도 쓴다."""
        h, self._handle, self._reading = self._handle, None, None
        if h is not None:
            h.cancel()
        self._stop_listening()
        super().reject()
