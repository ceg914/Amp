"""분리한 성부 WAV 내보내기 창 (v0.7.5). 합성 가이드 WAV는 '화음 성부 내보내기'에 있고, 여기서는 모델이 추정한 파형만 다룬다.

저장하기 전에 파일 이름과 슬롯·성부의 대응, 크기, 같은 이름의 파일, 정수 PCM에서 넘치는지를 먼저 보여 준다. 쓰기는 작업 스레드에서 한다.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem,
                               QPushButton, QVBoxLayout)

from amp.app.widgets.harmony_panel import button, fmt_time, hint, set_warning, warn_label
from amp.export import separated_export as X


class SeparatedExportDialog(QDialog):
    def __init__(self, ctl, slots: list[int] | None = None, parent=None) -> None:
        super().__init__(parent)
        self.ctl, self.s = ctl, ctl.sep
        self.w = ctl.w
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle("분리한 성부 WAV 내보내기")
        self.setMinimumWidth(560)
        self._handle = None
        self.last = None  # 저장한 목록
        lay = QVBoxLayout(self)
        lay.addWidget(hint(X.NOTICE + ". 음표로 만든 합성 가이드 WAV와는 다른 파일입니다."))
        self.waveform = QLabel("내보낼 파형: " + X.WAVEFORMS[getattr(self.s, "fix", None) is not None])
        lay.addWidget(self.waveform)
        self.list = QListWidget()
        self.list.setMinimumHeight(130)
        lay.addWidget(self.list)
        r = QHBoxLayout()
        self.all, self.sounding = button("모두 고르기"), button("소리가 있는 슬롯만")
        r.addWidget(self.all)
        r.addWidget(self.sounding)
        r.addStretch(1)
        lay.addLayout(r)
        self.basis, self.fmt = QComboBox(), QComboBox()
        for c, items in ((self.basis, X.BASES), (self.fmt, X.FORMATS)):
            for k, label in items.items():
                c.addItem(label, k)
        self.folder = QLineEdit(str(self._default_folder()))
        self.pick = QPushButton("고르기…")
        fr = QHBoxLayout()
        fr.addWidget(self.folder, 1)
        fr.addWidget(self.pick)
        f = QFormLayout()
        f.addRow("길이", self.basis)
        f.addRow("형식", self.fmt)
        f.addRow("저장할 폴더", fr)
        lay.addLayout(f)
        self.info = QLabel("")
        self.info.setWordWrap(True)
        lay.addWidget(self.info)
        self.swapped = warn_label()
        lay.addWidget(self.swapped)
        self.problem = warn_label()
        lay.addWidget(self.problem)
        self.cut = QCheckBox("")
        lay.addWidget(self.cut)
        self.overwrite = QCheckBox("같은 이름의 파일을 바꿉니다")
        lay.addWidget(self.overwrite)
        self.state = hint("")
        self.state.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(self.state)
        r = QHBoxLayout()
        self.save, self.open_folder, self.close_button = button("저장", primary=True), button("폴더 열기"), QPushButton("닫기")
        self.open_folder.setEnabled(False)
        r.addStretch(1)
        for b in (self.open_folder, self.save, self.close_button):
            b.setAutoDefault(False)
            r.addWidget(b)
        lay.addLayout(r)
        self._fill({x["slot"] for x in self.s.slots if x["sounding"]} if slots is None else set(slots))
        self.list.itemChanged.connect(self._sync)
        self.basis.currentIndexChanged.connect(self._sync)
        self.fmt.currentIndexChanged.connect(self._sync)
        self.folder.textChanged.connect(self._sync)
        self.cut.toggled.connect(self._sync)
        self.overwrite.toggled.connect(self._sync)
        self.all.clicked.connect(lambda: self._check(lambda i: True))
        self.sounding.clicked.connect(lambda: self._check(lambda i: i.sounding))
        self.pick.clicked.connect(self._pick)
        self.save.clicked.connect(self.run)
        self.open_folder.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(self.folder.text())))
        self.close_button.clicked.connect(self.reject)
        self._sync()

    def _default_folder(self) -> Path:
        s, root = self.s, self.w.session.folder.paths.exports / "separated"
        t = lambda x: f"{int(x // 60):02d}m{x % 60:05.2f}s".replace(".", "_")  # noqa: E731
        return root / f"{t(s.start)}-{t(s.end)}"

    # --- 고르기 ------------------------------------------------------------------------------

    def _fill(self, on: set[int]) -> None:
        self.items = self.ctl.export_items()
        self.list.blockSignals(True)
        self.list.clear()
        for i in self.items:
            it = QListWidgetItem(i.label + ("" if i.sounding else " · 소리 거의 없음"))
            it.setData(Qt.ItemDataRole.UserRole, i.slot)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Checked if i.slot in on else Qt.CheckState.Unchecked)
            self.list.addItem(it)
        self.list.blockSignals(False)

    def reload(self) -> None:
        """슬롯과 성부의 대응이나 성부 이름이 바뀌었다. 파일 이름을 다시 만든다. 고른 슬롯은 그대로다."""
        if self.ctl.sep is self.s and self._handle is None and self.items != self.ctl.export_items():
            self._fill({i.slot for i in self.chosen()})
            self._sync()

    def _check(self, want) -> None:
        for n, i in enumerate(self.items):
            self.list.item(n).setCheckState(Qt.CheckState.Checked if want(i) else Qt.CheckState.Unchecked)

    def chosen(self) -> list[X.Item]:
        return [i for n, i in enumerate(self.items) if self.list.item(n).checkState() == Qt.CheckState.Checked]

    def _pick(self) -> None:
        start = self.folder.text() if os.path.isdir(self.folder.text()) else str(self.w.session.folder.paths.exports)
        d = QFileDialog.getExistingDirectory(self, "분리한 성부를 저장할 폴더", start)
        if d:
            self.folder.setText(d)

    # --- 미리 확인 -----------------------------------------------------------------------------

    def _sync(self, *_a) -> None:
        s, fmt, basis, chosen = self.s, self.fmt.currentData(), self.basis.currentData(), self.chosen()
        audio = self.w.session.audio
        total, start = X.length(s, basis, audio.duration if audio is not None else 0.0)
        size = X.size_bytes(len(chosen), total, fmt)
        self.info.setText(f"파일 {len(chosen)}개 · 파일마다 {total}샘플({total / s.sample_rate:.3f}초), {s.sample_rate}Hz 모노 · 모두 약 {size / 1e6:.1f}MB\n"
                          + (f"구간 {fmt_time(s.start)}~{fmt_time(s.end)}은 파일의 {start / s.sample_rate:.3f}초부터이고 그 밖은 무음입니다." if basis == X.SONG else "파일의 처음이 고른 구간의 처음입니다. 앞뒤 무음을 잘라 내지 않습니다."))
        self.need = X.pcm_cut_db([s.slots[i.slot]["peak"] for i in chosen], fmt)
        self.cut.setVisible(self.need > 0)
        self.cut.setText(f"소리가 넘치지 않게 고른 파일을 모두 {self.need:.1f}dB 줄입니다 (성부 사이의 크기 비율은 그대로)")
        folder = self.folder.text().strip()
        hit = X.conflicts(folder, chosen) if folder else []
        self.overwrite.setVisible(bool(hit))
        moved = [n for n, i in ((self.ctl.page.rows[i.slot].swapped.text(), i) for i in chosen if i.slot in self.ctl.page.rows) if n]
        set_warning(self.swapped, "음표를 교환한 성부가 있습니다. 여기서 저장하는 WAV는 교환하지 않은 분리 파형입니다." if moved else "")
        why = []
        if not chosen:
            why.append("내보낼 슬롯을 고르세요.")
        if not folder:
            why.append("저장할 폴더를 정하세요.")
        if hit and not self.overwrite.isChecked():
            why.append(f"같은 이름의 파일이 있습니다: {', '.join(hit)}")
        if self.need > 0 and not self.cut.isChecked():
            why.append(f"{X.FORMATS[fmt]}에서는 소리가 넘칩니다. 아래에서 {self.need:.1f}dB 줄이는 데 동의하거나 32비트 부동소수점을 고르세요.")
        free = self._free(folder)
        if free is not None and free < size * 1.05:
            why.append(f"디스크 공간이 모자랍니다. {free / 1e6:.0f}MB가 남아 있습니다.")
        set_warning(self.problem, "\n".join(why))
        self.save.setEnabled(not why and self._handle is None)

    @staticmethod
    def _free(folder: str) -> int | None:
        p = Path(folder) if folder else None
        while p is not None and not p.exists():
            p = p.parent if p.parent != p else None
        try:
            return shutil.disk_usage(p).free if p is not None else None
        except OSError:
            return None

    # --- 저장 --------------------------------------------------------------------------------

    def run(self) -> None:
        s, chosen, folder = self.s, self.chosen(), self.folder.text().strip()
        args = dict(fmt=self.fmt.currentData(), basis=self.basis.currentData(), song_duration=self.w.session.audio.duration, cut_db=self.need if self.cut.isChecked() else 0.0,
                    overwrite=self.overwrite.isChecked(), title=self.w.session.folder.name)
        self.state.setText("저장하는 중…")
        self.close_button.setText("취소")
        h = self._handle = self.w.runner.submit("분리한 성부 내보내기", lambda p, t: X.export(s, chosen, folder, progress=p, is_cancelled=lambda: t.cancelled, **args))
        h.progress.connect(lambda f, m: self._handle is h and self.state.setText(m))
        h.finished.connect(lambda doc: self._handle is h and self._done(doc))
        h.failed.connect(lambda msg, _d: self._handle is h and self._stopped(f"저장하지 못했습니다: {msg}\n있던 파일은 그대로이고, 쓰던 파일은 지웠습니다."))
        h.cancelled.connect(lambda: self._handle is h and self._stopped("저장을 취소했습니다. 쓰던 파일은 지웠습니다."))
        self._sync()

    def _stopped(self, text: str) -> None:
        self._handle = None
        self.close_button.setText("닫기")
        self.state.setText(text)
        self._sync()

    def _done(self, doc: dict) -> None:
        self.last = doc
        level = lambda x: f"{x:.1f}dBFS" if x is not None else "무음"  # noqa: E731
        rows = [f"{f['file']}: 슬롯 {f['slot']}, {f['sample_rate']}Hz, {f['frames']}샘플, 평균 {level(f['rms_db'])}" for f in doc["files"]]
        self.overwrite.setChecked(False)
        self._stopped(f"파일 {len(rows)}개를 저장하고 다시 읽어 샘플레이트·길이·무음 자리·파형을 확인했습니다."
                      + (f" 모두 {doc['common_cut_db']:.1f}dB 줄였습니다." if doc["common_cut_db"] else "") + "\n" + "\n".join(rows))
        self.open_folder.setEnabled(True)
        set_warning(self.problem, "")  # 방금 저장한 파일을 충돌로 보여 주지 않는다. 다시 저장하려면 무엇이든 바꾸면 된다
        self.overwrite.hide()

    def reject(self) -> None:
        h, self._handle = self._handle, None
        if h is not None:
            h.cancel()
        super().reject()
