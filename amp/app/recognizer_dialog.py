"""가사 인식 모델을 고르고, 폴더를 정하고, 조건을 읽는 창 (v0.8.0). 이 창은 아무것도 내려받지 않는다.

폴더와 Python의 자리는 이 PC의 설정에만 둔다. 프로젝트에는 모델 이름과 판만 적는다."""

from __future__ import annotations

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal
from PySide6.QtWidgets import QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QVBoxLayout

from amp.app.widgets.harmony_panel import button, hint
from amp.lyrics import recognizers as RC

KEY, PATH, PYTHON = "voice_lyrics/recognizer", "voice_lyrics/recognizer_path/", "voice_lyrics/recognizer_python/"


def load(settings, key: str | None = None) -> RC.Choice:
    """저장해 둔 선택. 모르는 이름이면 기본 Whisper로 본다."""
    k = key or str(settings.value(KEY, RC.WHISPER))
    k = k if k in RC.SPECS else RC.WHISPER
    return RC.Choice(k, str(settings.value(PATH + k, "") or ""), str(settings.value(PYTHON + k, "") or ""))


def save(settings, c: RC.Choice) -> None:
    settings.setValue(KEY, c.key)
    if c.key != RC.WHISPER:
        settings.setValue(PATH + c.key, c.path)
        if c.spec.own_env:
            settings.setValue(PYTHON + c.key, c.python)


def quick(c: RC.Choice) -> RC.Status:
    """화면에서 바로 볼 상태. 다른 Python을 실행해 보지는 않는다 (그 확인은 '확인' 단추와 실행할 때 한다)."""
    return RC.check(c, lambda *_a: [])


class _Told(QObject):
    done = Signal(object, object)


class _Check(QRunnable):
    def __init__(self, choice: RC.Choice, told: _Told) -> None:
        super().__init__()
        self.choice, self.told = choice, told

    def run(self) -> None:
        self.told.done.emit(self.choice, RC.check(self.choice))


class RecognizerDialog(QDialog):
    def __init__(self, settings, parent=None) -> None:
        super().__init__(parent)
        self.settings = settings
        self.setWindowTitle("가사 인식 모델")
        self.resize(620, 480)
        lay = QVBoxLayout(self)
        lay.addWidget(hint("기본은 Whisper입니다. 다른 모델은 직접 받아 둔 폴더를 골라야 쓸 수 있고, 이 프로그램은 내려받지 않습니다. 모델을 바꿔도 이미 만든 초안과 작업본은 그대로입니다."))
        f = QFormLayout()
        self.model = QComboBox()
        for s in RC.SPECS.values():
            self.model.addItem(s.name, s.key)
        f.addRow("모델", self.model)
        self.path, self.python = QLineEdit(), QLineEdit()
        self.pick_path, self.pick_file, self.pick_python = button("폴더…"), button(".pt 파일…"), button("찾기…")
        self.path_row, self.python_row = QLabel("모델 자리"), QLabel("실행할 Python")
        for label, edit, buttons in ((self.path_row, self.path, (self.pick_path, self.pick_file)), (self.python_row, self.python, (self.pick_python,))):
            r = QHBoxLayout()
            r.addWidget(edit, 1)
            for b in buttons:
                r.addWidget(b)
            f.addRow(label, r)
        lay.addLayout(f)
        r = QHBoxLayout()
        self.check = button("확인", "파일과 실행 환경을 살펴봅니다. 모델을 불러오지는 않습니다")
        self.state = hint("")
        r.addWidget(self.check)
        r.addWidget(self.state, 1)
        lay.addLayout(r)
        box = QGroupBox("할 수 있는 일과 이용 조건")
        self.table = QLabel()
        self.table.setTextFormat(Qt.TextFormat.PlainText)
        self.table.setWordWrap(True)
        self.table.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        QVBoxLayout(box).addWidget(self.table)
        lay.addWidget(box)
        lay.addStretch(1)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText("이 모델 쓰기")
        self.buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("닫기")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        lay.addWidget(self.buttons)
        self.told = _Told()
        self.told.done.connect(self._on_checked)
        self.model.currentIndexChanged.connect(lambda _i: self._show(load(self.settings, self.model.currentData())))
        for e in (self.path, self.python):
            e.textChanged.connect(lambda _t: self._quick())
        self.pick_path.clicked.connect(lambda: self._set(self.path, QFileDialog.getExistingDirectory(self, "모델 폴더", self.path.text())))
        self.pick_file.clicked.connect(lambda: self._set(self.path, QFileDialog.getOpenFileName(self, "Whisper 모델 파일", self.path.text(), "Whisper 모델 (*.pt)")[0]))
        self.pick_python.clicked.connect(lambda: self._set(self.python, QFileDialog.getOpenFileName(self, "이 모델을 실행할 Python", self.python.text())[0]))
        self.check.clicked.connect(self.run_check)
        now = load(settings)
        self.model.setCurrentIndex(self.model.findData(now.key))
        self._show(now)

    @staticmethod
    def _set(edit: QLineEdit, text: str) -> None:
        if text:
            edit.setText(text)

    def choice(self) -> RC.Choice:
        k = self.model.currentData()
        s = RC.SPECS[k]
        return RC.Choice(k, "" if k == RC.WHISPER else self.path.text().strip(), self.python.text().strip() if s.own_env else "")

    def _show(self, c: RC.Choice) -> None:
        s = c.spec
        for w in (self.path_row, self.path, self.pick_path, self.check):
            w.setVisible(c.key != RC.WHISPER)
        self.pick_file.setVisible(c.key == RC.WHISPER_LOCAL)
        for w in (self.python_row, self.python, self.pick_python):
            w.setVisible(s.own_env)
        self.path.setText(c.path)
        self.python.setText(c.python)
        self.table.setText("\n".join(f"{a}: {b}" for a, b in s.rows()))
        self._quick()

    def _quick(self) -> None:
        st = quick(self.choice())
        self.state.setText(st.text + (". '확인'을 누르면 실행 환경까지 봅니다" if st.ok and self.choice().spec.own_env else ""))
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(st.ok)

    def run_check(self) -> None:
        self.state.setText("확인하는 중…")
        self.check.setEnabled(False)
        QThreadPool.globalInstance().start(_Check(self.choice(), self.told))

    def _on_checked(self, c: RC.Choice, st: RC.Status) -> None:
        self.check.setEnabled(True)
        if c == self.choice():  # 그사이 다른 폴더를 골랐으면 늦게 온 답은 버린다
            self.state.setText(st.text)
            self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(st.ok)

    def accept(self) -> None:
        save(self.settings, self.choice())
        super().accept()
