"""화음 성부 내보내기 대화상자 (v0.7.4): 성부·형식·시간축을 고르고, 저장할 파일을 미리 만들어 다시 읽은 내용을 보여 준 뒤 그대로 저장한다.

설정을 바꾸면 잠시 뒤 작업 스레드에서 파일을 새로 만든다. 저장하는 것은 미리보기에 보인 바로 그 바이트다. 프로젝트는 바꾸지 않는다.
"""

from __future__ import annotations

import os

from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QLabel,
                               QListWidget, QListWidgetItem, QPushButton, QRadioButton, QScrollArea, QSpinBox, QVBoxLayout, QWidget)

from amp.app import theme
from amp.app.theme import tokens as T
from amp.app.export_controller import EXTEND_CHOICES
from amp.app.widgets.harmony_panel import button, fill, hint, row_data, swatch, table
from amp.app.widgets.synth_prep_box import PREP_FORMATS, SynthPrepBox
from amp.audio import voice_guide as VG
from amp.export import harmony_export as X
from amp.export import ustx as U

DEFAULT_FORMATS = ("midi", "json")
OPENUTAU_NOTE = ("OpenUtau에 넣을 때: USTX를 쓰세요. MIDI로 넣는다면 '이어 부르는 음표'를 '-'로 고르세요(빈칸이면 새 음절 'a'로 읽음). "
                 "MusicXML은 마디 중간에서 바뀌는 템포를 마디 처음으로 옮기거나 빠뜨립니다.")
VOX_NOTE = ("VOX Factory에 넣을 때: MIDI 가사는 읽지 않으니 UFData를 쓰고, 정리를 켜고, 피치 곡선은 '음표와 가사만'으로 두세요. "
            "단일 트랙 UFData만 VOX Factory에서 열어 봤습니다. 여러 성부가 든 파일은 확인하지 않았으니 '성부마다 따로' 만든 파일을 쓰세요.")


class NotePreview(QWidget):
    """만든 파일을 다시 읽어 얻은 음표를 그린다. 가로축은 파일 안의 시각."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(170)
        self.tracks: list = []
        self.colors: list[str] = []
        self.length = 1.0

    def set_tracks(self, tracks, colors, length: float) -> None:
        self.tracks, self.colors = list(tracks), list(colors)
        self.length = max([length, 0.1, *(n[1] for t in self.tracks for n in t.notes)])
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(T.BG_PRIMARY))
        p.setFont(theme.mono_font(8))
        notes = [n for t in self.tracks for n in t.notes]
        w, h = self.width() - 12, self.height() - 22
        p.setPen(QColor(T.TEXT_2))
        if not notes:
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "이 파일에는 그릴 음표가 없습니다")
            return
        lo, hi = min(n[2] for n in notes) - 1, max(n[2] for n in notes) + 2
        step = next((s for s in (0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300) if w * s / self.length >= 60), 600)
        t = 0.0
        while t <= self.length:
            x = 6 + int(w * t / self.length)
            p.setPen(QColor(T.BORDER))
            p.drawLine(x, 0, x, h)
            p.setPen(QColor(T.TEXT_2))
            p.drawText(x + 2, h + 16, f"{t:g}s")
            t += step
        for i, tr in enumerate(self.tracks):
            c = QColor(self.colors[i % len(self.colors)] if self.colors else T.ACCENT)
            line = QColor(c)
            c.setAlpha(150)
            for a, b, pitch, *_ in tr.notes:
                r = QRectF(6 + w * a / self.length, h * (hi - pitch - 1) / (hi - lo), max(1.5, w * (b - a) / self.length), max(2.0, h / (hi - lo) - 1))
                p.fillRect(r, c)
                p.setPen(line)
                p.drawRect(r)


class HarmonyExportDialog(QDialog):
    def __init__(self, ctl, parent=None) -> None:
        super().__init__(parent)
        self.ctl, self.w = ctl, ctl.w
        self.region = ctl.current()
        self.tempo = self.w.doc.score.tempo
        self.files: list[X.OutFile] | None = None  # 지금 설정으로 만든 파일. 설정을 바꾸면 None
        self.saved = None
        self._prepared = None
        self._handle = None
        self._seq = 0
        self.setWindowTitle(f"화음 성부 내보내기 — {self.region.name}")
        self.resize(980, 680)
        self._build()
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(350)
        self._timer.timeout.connect(self.rebuild)
        self._changed()

    # --- 구성 ----------------------------------------------------------------------------

    def _build(self) -> None:
        r = self.region
        left = QWidget()
        lay = QVBoxLayout(left)
        lay.setContentsMargins(0, 0, 8, 0)
        box = QGroupBox("성부")
        v = QVBoxLayout(box)
        self.voices = QListWidget()
        self.voices.setMaximumHeight(120)
        for x in r.voices:
            it = QListWidgetItem(swatch(r.color(x.voice_id)), f"{x.name} · 음표 {len(r.used_notes(x))}개")
            it.setData(Qt.ItemDataRole.UserRole, x.voice_id)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Checked)
            self.voices.addItem(it)
        v.addWidget(self.voices)
        self.only_active = button("편집 중인 성부만")
        self.only_active.clicked.connect(self._only_active)
        v.addWidget(self.only_active)
        lay.addWidget(box)

        box = QGroupBox("형식")
        g = QGridLayout(box)
        self.formats = {}
        for i, (k, label) in enumerate(X.LABELS.items()):
            c = self.formats[k] = QCheckBox(label)
            c.setChecked(k in DEFAULT_FORMATS)
            c.toggled.connect(self._changed)
            g.addWidget(c, i // 2, i % 2)
        self.combined = QCheckBox("여러 성부를 한 파일에 (다중 트랙·악보·WAV 믹스)")
        self.individual = QCheckBox("성부마다 따로")
        for c in (self.combined, self.individual):
            c.setChecked(True)
            c.toggled.connect(self._changed)
        g.addWidget(self.combined, 4, 0, 1, 2)
        g.addWidget(self.individual, 5, 0, 1, 2)
        lay.addWidget(box)

        box = QGroupBox("내용")
        f = QFormLayout(box)
        self.version = QComboBox()
        self.version.addItem("편집 반영 (지금 작업본)", X.EDITED)
        for res in r.results:
            self.version.addItem("자동 " + self.ctl._result_label(r, res), res.result_id)
        self.timeline = {}
        tl = QVBoxLayout()
        for k, label in X.TIMELINE_LABELS.items():
            b = self.timeline[k] = QRadioButton(label)
            b.toggled.connect(self._changed)
            tl.addWidget(b)
        self.timeline[X.ORIGINAL].setChecked(True)
        self.span_on = QCheckBox("일부만")
        self.start, self.end = QDoubleSpinBox(), QDoubleSpinBox()
        loop = self.w.player.loop_region
        a, b = (max(r.start, loop[0]), min(r.end, loop[1])) if loop is not None and loop[1] > r.start and loop[0] < r.end else (r.start, r.end)
        for s, val in ((self.start, a), (self.end, b)):
            s.setRange(r.start, r.end)
            s.setDecimals(2)
            s.setSuffix(" s")
            s.setFont(theme.mono_font())
            s.setValue(val)
            s.setEnabled(False)
            s.valueChanged.connect(self._changed)
        self.span_on.toggled.connect(lambda on: (self.start.setEnabled(on), self.end.setEnabled(on), self._changed()))
        span = QHBoxLayout()
        for x in (self.span_on, self.start, QLabel("~"), self.end):
            span.addWidget(x)
        self.lyrics = QCheckBox("성부별 가사 넣기")
        self.lyrics.setChecked(True)
        self.pitch = QComboBox()
        for k, label in U.PITCH_MODES.items():
            self.pitch.addItem(label, k)
        self.transpose = QSpinBox()
        self.transpose.setRange(-24, 24)
        self.transpose.setSuffix(" 반음")
        f.addRow("버전", self.version)
        f.addRow("시간축", tl)
        f.addRow("구간", span)
        f.addRow("", self.lyrics)
        f.addRow("피치 곡선", self.pitch)
        f.addRow("조옮김", self.transpose)
        lay.addWidget(box)

        self.more = QGroupBox("형식별 설정")
        f = QFormLayout(self.more)
        self.encoding = QComboBox()
        self.encoding.addItem("UTF-8", "utf-8")
        self.encoding.addItem("CP949 (한국어 Windows 프로그램)", "cp949")
        self.extend = QComboBox()
        for k, label in EXTEND_CHOICES:
            self.extend.addItem(label, k)
        self.tables = {}
        tg = QGridLayout()
        for i, (k, label) in enumerate(X.CSV_TABLES.items()):
            c = self.tables[k] = QCheckBox(label)
            c.setChecked(True)
            c.toggled.connect(self._changed)
            tg.addWidget(c, i // 3, i % 3)
        self.timbre, self.guide_mode = QComboBox(), QComboBox()
        for c, items in ((self.timbre, VG.TIMBRES), (self.guide_mode, VG.MODES)):
            for k, label in items.items():
                c.addItem(label, k)
        self.guide_mode.setCurrentIndex(self.guide_mode.findData("pitch"))
        f.addRow("MIDI 가사 인코딩", self.encoding)
        f.addRow("이어 부르는 음표", self.extend)
        f.addRow("CSV 표", tg)
        f.addRow("가이드 음색", self.timbre)
        f.addRow("가이드 높이", self.guide_mode)
        lay.addWidget(self.more)
        self.prep = SynthPrepBox("보컬 합성용 정리 (MIDI·UFData, 성부마다 따로)", on=False)
        self.prep.changed.connect(self._changed)
        lay.addWidget(self.prep)
        lay.addWidget(hint(VOX_NOTE))
        lay.addWidget(hint(OPENUTAU_NOTE))
        lay.addWidget(hint(f"WAV는 {VG.NOTICE}입니다. 원래 가수의 성부를 분리한 소리가 아닙니다."))
        lay.addStretch(1)
        self.voices.itemChanged.connect(self._changed)
        for c in (self.version, self.pitch, self.encoding, self.extend, self.timbre, self.guide_mode):
            c.currentIndexChanged.connect(self._changed)
        self.lyrics.toggled.connect(self._changed)
        self.transpose.valueChanged.connect(self._changed)
        sc = QScrollArea()
        sc.setWidget(left)
        sc.setWidgetResizable(True)
        sc.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        sc.setMinimumWidth(430)

        right = QVBoxLayout()
        right.addWidget(QLabel("저장할 파일 (만든 파일을 다시 읽어 보여 줍니다)"))
        self.table = table(("파일", "형식", "음표", "크기"), stretch=0)
        self.table.itemSelectionChanged.connect(self._show_file)
        right.addWidget(self.table, 2)
        self.preview = NotePreview()
        right.addWidget(self.preview, 2)
        self.report = hint("")
        self.report.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.report.setAlignment(Qt.AlignmentFlag.AlignTop)
        rs = QScrollArea()
        rs.setWidget(self.report)
        rs.setWidgetResizable(True)
        right.addWidget(rs, 1)
        self.compat = hint(X.COMPAT_NOTE)
        right.addWidget(self.compat)
        cols = QHBoxLayout()
        cols.addWidget(sc)
        cols.addLayout(right, 1)
        root = QVBoxLayout(self)
        root.addLayout(cols, 1)
        bar = QHBoxLayout()
        self.state = hint("")
        self.save_one = button("고른 파일만 저장…")
        self.save_all = button("모두 내보내기", primary=True)
        self.save_all.setToolTip("프로젝트의 exports/harmony 아래 새 폴더에 저장합니다. 전에 내보낸 폴더는 덮어쓰지 않습니다")
        self.other = button("다른 폴더에…")
        close = QPushButton("닫기")
        for b in (self.save_one, self.save_all, self.other, close):
            b.setAutoDefault(False)
        bar.addWidget(self.state, 1)
        for b in (self.save_one, self.other, self.save_all, close):
            bar.addWidget(b)
        root.addLayout(bar)
        self.save_all.clicked.connect(lambda: self.export_all())
        self.other.clicked.connect(self._export_elsewhere)
        self.save_one.clicked.connect(self._save_one)
        close.clicked.connect(self.reject)

    def _only_active(self) -> None:
        for i in range(self.voices.count()):
            it = self.voices.item(i)
            it.setCheckState(Qt.CheckState.Checked if it.data(Qt.ItemDataRole.UserRole) == self.ctl.voice_id else Qt.CheckState.Unchecked)

    # --- 설정 → 파일 ------------------------------------------------------------------------

    def chosen_voices(self) -> tuple[str, ...]:
        out = [self.voices.item(i) for i in range(self.voices.count())]
        return tuple(it.data(Qt.ItemDataRole.UserRole) for it in out if it.checkState() == Qt.CheckState.Checked)

    def options(self) -> X.HarmonyExportOptions:
        prep = self.prep.options() if self.prep.isEnabled() and self.prep.isChecked() else None
        ext = self.extend.currentData()
        audio = self.w.session.audio
        return X.HarmonyExportOptions(
            voices=self.chosen_voices() if self.version.currentData() == X.EDITED else (),
            version=self.version.currentData(), timeline=next(k for k, b in self.timeline.items() if b.isChecked()),
            span=(self.start.value(), self.end.value()) if self.span_on.isChecked() else None, lyrics=self.lyrics.isChecked(), pitch=self.pitch.currentData(),
            transpose=self.transpose.value(), midi_lyric_encoding=self.encoding.currentData(), extend_lyric=ext, midi_extend_lyric=ext, synth=prep,
            csv_tables=tuple(k for k, c in self.tables.items() if c.isChecked()), guide_mode=self.guide_mode.currentData(), timbre=self.timbre.currentData(),
            sample_rate=audio.sample_rate if audio is not None else 44100)

    def _changed(self, *_a) -> None:
        if not hasattr(self, "_timer"):
            return
        self.files = None
        edited = self.version.currentData() == X.EDITED
        self.voices.setEnabled(edited)  # 자동 결과의 성부는 작업본 성부와 다를 수 있어 전부 내보낸다
        self.only_active.setEnabled(edited)
        self.prep.setEnabled(any(self.formats[k].isChecked() for k in PREP_FORMATS))
        self._sync_buttons()
        self.state.setText("설정이 바뀌어 파일을 다시 만드는 중…")
        self._timer.start()

    def _sync_buttons(self) -> None:
        for b in (self.save_all, self.other):
            b.setEnabled(bool(self.files))
        self.save_one.setEnabled(bool(self.files) and row_data(self.table) is not None)

    def _problem(self) -> str:
        if self.version.currentData() == X.EDITED and not self.chosen_voices():
            return "성부를 하나 이상 고르세요."
        if not any(c.isChecked() for c in self.formats.values()):
            return "형식을 하나 이상 고르세요."
        if not self.combined.isChecked() and not self.individual.isChecked():
            return "'한 파일에'와 '따로' 중 하나는 켜야 합니다."
        if self.span_on.isChecked() and self.end.value() - self.start.value() < 0.05:
            return "구간의 끝이 시작보다 뒤여야 합니다."
        return ""

    def rebuild(self) -> None:
        self._seq += 1
        seq = self._seq
        if self._handle is not None:
            self._handle.cancel()
            self._handle = None
        problem = self._problem()
        if problem:
            fill(self.table, [])
            self.preview.set_tracks([], [], 1.0)
            self.report.setText("")
            self.state.setText(problem)
            return
        region, tempo, opts = self.region, self.tempo, self.options()
        formats = [k for k, c in self.formats.items() if c.isChecked()]
        combined, individual = self.combined.isChecked(), self.individual.isChecked()
        duration = self.ctl._duration()
        title = self.w.session.folder.name

        def job(progress, token):
            p = X.prepare(region, tempo, opts, duration, title)
            return p, X.build_package(p, formats, combined, individual, progress, lambda: token.cancelled)

        h = self._handle = self.w.runner.submit("화음 내보내기 준비", job)
        h.finished.connect(lambda out: seq == self._seq and self._ready(*out))
        h.failed.connect(lambda msg, _d: seq == self._seq and self.state.setText(f"만들지 못했습니다: {msg}"))

    def _ready(self, prepared: X.Prepared, files: list[X.OutFile]) -> None:
        self._handle = None
        self._prepared, self.files = prepared, files
        fill(self.table, [(f.path, X.LABELS[f.fmt] if f.path != "manifest.json" else "목록", f.report.notes or "—", f"{len(f.data) / 1024:.1f} KB") for f in files],
             list(range(len(files))))
        self.table.selectRow(0)
        skipped = f" · 음표가 없어 뺀 성부: {', '.join(prepared.skipped)}" if prepared.skipped else ""
        self.state.setText(f"파일 {len(files)}개 준비됨{skipped}")
        self._show_file()
        self._sync_buttons()

    def _show_file(self) -> None:
        i = row_data(self.table)
        if self.files is None or i is None or i >= len(self.files):
            return
        f, p = self.files[i], self._prepared
        color = {v.voice.voice_id: p.region.color(v.voice.voice_id) for v in p.voices}
        shown = [color[v] for v in f.voices if v in color] or list(color.values())
        self.preview.set_tracks(f.tracks, shown, p.axis.length)
        self.report.setText(f.report.summary())
        self._sync_buttons()

    # --- 저장 -----------------------------------------------------------------------------

    def export_all(self, parent: str | None = None) -> None:
        if not self.files:
            return
        files = self.files
        parent = parent or str(self.w.session.folder.paths.exports / "harmony")
        name = self.region.region_id
        self.save_all.setEnabled(False)
        h = self.w.runner.submit("화음 내보내기", lambda progress, token: X.write_package(files, parent, name, lambda: token.cancelled))

        def done(folder) -> None:
            self.saved = folder
            self._sync_buttons()
            self.state.setText(f"저장했습니다: {folder}")
            self.w.statusBar().showMessage(f"화음 성부 내보냄: {folder}", 8000)

        def failed(msg, _d) -> None:
            self._sync_buttons()
            self.state.setText(f"저장하지 못했습니다: {msg}")

        h.finished.connect(done)
        h.failed.connect(failed)

    def _export_elsewhere(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "내보낼 폴더", str(self.w.session.folder.paths.exports))
        if d:
            self.export_all(d)

    def _save_one(self) -> None:
        i = row_data(self.table)
        if self.files is None or i is None:
            return
        f = self.files[i]
        base = self.w.session.folder.paths.exports
        base.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(self, "파일 저장", os.path.join(str(base), os.path.basename(f.path)), f"{X.LABELS[f.fmt]} (*{X.EXT[f.fmt]})")
        if not path:
            return
        if not path.lower().endswith(X.EXT[f.fmt]):
            path += X.EXT[f.fmt]
        try:
            X.write_file(f, path)
        except Exception as e:  # noqa: BLE001 - 저장 실패(권한·공간)를 창에 보여 준다
            self.state.setText(f"저장하지 못했습니다: {e}")
        else:
            self.state.setText(f"저장했습니다: {path}")

    def done(self, code: int) -> None:
        self._seq += 1
        self._timer.stop()
        if self._handle is not None:
            self._handle.cancel()
        super().done(code)
