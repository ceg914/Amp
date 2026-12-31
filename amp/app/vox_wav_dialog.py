"""VOX Factory 창 (실험): ① 넣을 악보를 만들고 ② 받은 WAV를 노래에 맞춰 다듬는다. 계산은 amp.export.vox_wav가 작업 스레드에서 한다.

VOX Factory에 접속하지 않는다. 파일을 넣고 받는 일은 사용자가 한다. 프로젝트와 받은 WAV는 바꾸지 않는다.
"""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QCheckBox, QDialog, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QProgressBar, QPushButton, QSpinBox, QVBoxLayout, QWidget

from amp.app.widgets import lyric_warning as LW
from amp.app.widgets.harmony_panel import button, hint
from amp.core.pitch import note_name
from amp.export import guard as G
from amp.export import single as S
from amp.export import vox_align as A
from amp.export import vox_wav as W
from amp.export.files import write_single

SCORE_NAME = "vox_score"


class VoxWavDialog(QDialog):
    def __init__(self, ctl, folder: str, parent=None) -> None:
        super().__init__(parent)
        self.ctl, self.w, self.folder = ctl, ctl.w, folder
        self.home = self.w.session.folder
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle("VOX Factory 악보·WAV 다듬기 (실험)")
        self.setMinimumWidth(600)
        self._handle = None
        self.report: W.Report | None = None
        lay = QVBoxLayout(self)
        lay.addWidget(hint("VOX Factory에 넣을 악보를 만들고, 거기서 받은 노래 WAV를 이 프로젝트의 박자와 음높이에 맞춥니다. "
                           "한 곡을 들으며 맞춘 기능이라 다른 곡에서도 나아진다고 확인하지 못했습니다. 받은 WAV와 견줘 듣고 쓰세요."))
        one = QGroupBox("1. 넣을 악보")
        f = QFormLayout(one)
        self.lower = QSpinBox()
        self.lower.setRange(0, 12)
        self.lower.setPrefix("-")
        self.lower.setSuffix("반음")
        self.lower.setSpecialValueText("낮추지 않음")
        self.lower.setValue(A.lower_by(self.w.doc.score.notes()))
        f.addRow("낮춰 넣기", self.lower)
        self.lower_hint = hint("")
        f.addRow("", self.lower_hint)
        self.make = button("악보 저장…", "UFData. 발음대로 적고 한 음절 안의 짧은 조각을 합칩니다. 박자는 노래 그대로이고 피치 곡선은 넣지 않습니다.")
        f.addRow("", self._row(self.make))
        lay.addWidget(one)
        two = QGroupBox("2. VOX Factory에서 받은 WAV")
        f = QFormLayout(two)
        self.wav, self.score = QLineEdit(), QLineEdit(self._last_score())
        self.pick_wav, self.pick_score = QPushButton("고르기…"), QPushButton("고르기…")
        f.addRow("받은 WAV", self._row(self.wav, self.pick_wav))
        f.addRow("넣은 악보", self._row(self.score, self.pick_score))
        self.follow = QCheckBox("박자를 노래에 맞추기")
        self.follow.setChecked(True)
        self.follow.setToolTip("음절마다 소리를 옮겨, 음이 바뀌고 목소리가 시작하는 순간을 프로젝트의 노래와 맞춥니다. 끄면 악보의 박자를 그대로 둡니다.")
        f.addRow("", self.follow)
        self.run_button = button("다듬어 저장…", primary=True)
        f.addRow("", self._row(self.run_button))
        lay.addWidget(two)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.hide()
        lay.addWidget(self.bar)
        self.state = QLabel("")
        self.state.setWordWrap(True)
        self.state.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(self.state)
        lay.addStretch(1)
        self.open_folder, self.close_button = button("폴더 열기"), QPushButton("닫기")
        self.open_folder.setEnabled(False)
        r = self._row(None, self.open_folder, self.close_button)
        lay.addWidget(r)
        for b in self.findChildren(QPushButton):
            b.setAutoDefault(False)
        self.lower.valueChanged.connect(self._show_lower)
        self.make.clicked.connect(self._make)
        self.pick_wav.clicked.connect(lambda: self._pick(self.wav, "VOX Factory에서 받은 WAV", "오디오 (*.wav *.flac *.mp3 *.ogg)"))
        self.pick_score.clicked.connect(lambda: self._pick(self.score, "VOX Factory에 넣은 악보", "UFData (*.ufdata)"))
        self.wav.textChanged.connect(self._sync)
        self.score.textChanged.connect(self._sync)
        self.run_button.clicked.connect(self._run)
        self.open_folder.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(self.shown_folder)))
        self.close_button.clicked.connect(self.reject)
        self.shown_folder = folder
        self._show_lower()
        self._sync()

    @staticmethod
    def _row(first: QWidget | None, *rest: QWidget) -> QWidget:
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

    def _last_score(self) -> str:
        """이 창에서 마지막으로 저장한 악보. 창을 닫고 VOX에 다녀와도 다시 고르지 않게."""
        try:
            found = sorted(Path(self.folder).glob(SCORE_NAME + "*.ufdata"), key=lambda p: p.stat().st_mtime)
        except OSError:
            return ""
        return str(found[-1]) if found else ""

    def _show_lower(self) -> None:
        ps = [n.pitch for n in self.w.doc.score.notes()]
        n = self.lower.value()
        now = f"이 악보의 가장 높은 음: {note_name(max(ps) - n)}({max(ps) - n})" if ps else "프로젝트에 음표가 없습니다."
        self.lower_hint.setText(now + (f", 원래 {note_name(max(ps))}({max(ps)}). 2단계에서 {n}반음 되올립니다." if ps and n else "."))
        self.lower.setToolTip(f"VOX 목소리 하나에서 {note_name(A.COMFORT)}({A.COMFORT})보다 높은 긴 음이 거칠게 들렸습니다. 낮춰 넣고 되올리면 덜 거칩니다. 목소리에 맞게 바꾸세요.")

    def _pick(self, line: QLineEdit, title: str, kinds: str) -> None:
        start = line.text() if os.path.isfile(line.text()) else self.folder
        path, _ = QFileDialog.getOpenFileName(self, title, start, kinds)
        if path:
            line.setText(path)

    def _save_as(self, title: str, name: str, kinds: str) -> str:
        """저장할 자리. 고르지 않으면 빈 글자."""
        path, _ = QFileDialog.getSaveFileName(self, title, os.path.join(self.folder, name), kinds)
        ext = os.path.splitext(name)[1]
        if not path or path.lower().endswith(ext):
            return path
        path += ext  # 저장 창은 확장자를 뺀 이름으로만 물었다
        if os.path.exists(path):
            ans = QMessageBox.question(self, "덮어쓰기", f"{os.path.basename(path)}이(가) 이미 있습니다. 덮어쓸까요?")
            if ans != QMessageBox.StandardButton.Yes:
                self.state.setText("저장하지 않았습니다.")
                return ""
        return path

    def _sync(self, *_a) -> None:
        idle = self._handle is None
        self.make.setEnabled(idle and any(True for _ in self.w.doc.score.notes()))
        self.run_button.setEnabled(idle and bool(self.wav.text().strip()) and bool(self.score.text().strip()))
        for x in (self.lower, self.wav, self.score, self.pick_wav, self.pick_score, self.follow):
            x.setEnabled(idle)
        self.close_button.setText("닫기" if idle else "취소")
        self.bar.setVisible(not idle)

    def _start(self, name: str, job, done, failed: str) -> None:
        self.bar.setValue(0)
        self.state.setText(name + "…")
        h = self._handle = self.w.runner.submit(name, job)
        self._sync()

        def stopped(text: str) -> None:
            self._handle = None
            self.state.setText(text)
            self._sync()

        def finished(got) -> None:
            if self._handle is h:
                self._handle = None
                self._sync()
                done(got)

        def moved(f: float, text: str) -> None:
            if self._handle is h:
                self.bar.setValue(int(1000 * f))
                self.state.setText(text + "…" if text else name + "…")

        h.progress.connect(moved)
        h.finished.connect(finished)
        h.failed.connect(lambda msg, _d: self._handle is h and stopped(f"{failed}: {msg}"))
        h.cancelled.connect(lambda: self._handle is h and stopped("취소했습니다. 저장하지 않았습니다."))

    def _moved_on(self) -> bool:
        """창을 띄운 채 다른 프로젝트를 열었는가. 그 노래로 다듬으면 안 된다."""
        if self.w.session.folder is self.home:
            return False
        self.state.setText("다른 프로젝트를 열었습니다. 이 창을 닫고 다시 여세요.")
        return True

    # --- 1. 악보 ------------------------------------------------------------------------------

    def _make(self) -> None:
        if self._moved_on():
            return
        n = self.lower.value()
        path = self._save_as("VOX Factory에 넣을 악보", f"{SCORE_NAME}{f'_-{n}' if n else ''}.ufdata", "UFData (*.ufdata)")
        if not path:
            return
        project, name, _d, _g = self.ctl.inputs()
        opts = W.score_options(n)

        def job(_p, _t):
            files = S.build("ufdata", project, opts, name)
            return files, S.lyric_issues("ufdata", project, opts, files)

        self._start("악보 만드는 중", job, lambda got: self._write_score(path, *got), "악보를 만들지 못했습니다")

    def _write_score(self, path: str, files, issues) -> None:
        if G.pending(files, None):
            self.state.setText("음표를 잃는 자리가 있어 저장하지 않았습니다. 내보내기 > 보컬 채보·가사 내보내기에서 어디인지 볼 수 있습니다.")
            return
        if any(i.lost for i in issues):
            choice, issue = LW.ask(issues, False, 0.0, self)
            if choice == LW.JUMP and issue is not None:
                self.ctl.jump(issue.start, list(issue.note_ids))
            if choice in (LW.CANCEL, LW.JUMP):
                self.state.setText("저장하지 않았습니다. 가사 연결을 고친 뒤 다시 저장하세요.")
                return

        def done(rep) -> None:
            self.score.setText(path)
            self._saved(path)
            self.state.setText(f"저장했습니다: {path}\n음표 {rep.notes}개. VOX Factory에서 이 파일을 불러와 노래를 만들고, 받은 WAV를 2번에서 고르세요."
                               + "".join("\n주의: " + x for x in rep.warnings if "조옮김" not in x))

        self._start("악보 저장하는 중", lambda _p, _t: write_single(files, path), done, "저장하지 못했습니다")

    # --- 2. WAV ------------------------------------------------------------------------------

    def _run(self) -> None:
        if self._moved_on():
            return
        wav, score, follow = self.wav.text().strip(), self.score.text().strip(), self.follow.isChecked()
        for p, what in ((wav, "받은 WAV"), (score, "넣은 악보")):
            if not os.path.isfile(p):
                self.state.setText(f"{what} 파일을 찾을 수 없습니다: {p}")
                return
        out = self._save_as("다듬은 WAV", Path(wav).stem + "_다듬음.wav", "WAV (*.wav)")
        if not out:
            return
        project, _name, _d, _g = self.ctl.inputs()

        def done(rep: W.Report) -> None:
            self.report = rep
            self._saved(out)
            self.state.setText(f"저장했습니다: {out}\n" + "\n".join("· " + x for x in rep.lines()))

        self._start("받은 WAV 다듬는 중", lambda p, t: W.run(project, wav, score, out, follow, p, t.raise_if_cancelled), done, "다듬지 못했습니다")

    def _saved(self, path: str) -> None:
        self.shown_folder = os.path.dirname(path) or self.folder
        self.open_folder.setEnabled(True)

    def reject(self) -> None:
        h, self._handle = self._handle, None
        if h is not None:
            h.cancel()
        super().reject()
