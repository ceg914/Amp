"""화음 성부 내보내기 대화상자 (v0.7.4): 성부·형식·시간축을 고르고, 저장할 파일을 미리 만들어 다시 읽은 내용을 보여 준 뒤 그대로 저장한다.

설정을 바꾸면 잠시 뒤 작업 스레드에서 파일을 새로 만든다. 저장하는 것은 미리보기에 보인 바로 그 바이트다. 프로젝트는 바꾸지 않는다.
v0.7.4.2: 창을 띄운 채 성부를 고칠 수 있다. 구간이 바뀌면 만들어 둔 파일을 버리고 다시 만든다.
"""

from __future__ import annotations

import os

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QLabel,
                               QListWidget, QListWidgetItem, QPushButton, QRadioButton, QScrollArea, QSpinBox, QVBoxLayout, QWidget)

from amp.app import theme
from amp.app.export_controller import EXTEND_CHOICES
from amp.app.widgets import export_guard as GW
from amp.app.widgets import lyric_warning as LW
from amp.app.widgets.score_time import LossNote, ScoreTime
from amp.app.widgets.sing_as import SingAs
from amp.app.widgets.export_preview import ExportReview
from amp.app.widgets.gap_note import GapNote
from amp.app.widgets.harmony_panel import button, fill, hint, row_data, swatch, table
from amp.app.widgets.preset_bar import PresetBar
from amp.app.widgets.rows import pick_row
from amp.app.widgets.synth_prep_box import SynthPrepBox
from amp.app.widgets.vibrato_choice import VibratoChoice
from amp.audio import voice_guide as VG
from amp.core import protect as PT
from amp.export import guard as G
from amp.export import harmony_export as X
from amp.export import lyric_check as LC
from amp.export import sung
from amp.export import presets as P
from amp.export import ustx as U

DEFAULT_FORMATS = ("midi", "json")
OPENUTAU_NOTE = ("OpenUtau에 넣을 때: USTX를 쓰세요. MIDI로 넣는다면 '이어 부르는 음표'를 '-'로 고르세요(빈칸이면 새 음절 'a'로 읽음). "
                 "MusicXML은 마디 중간에서 바뀌는 템포를 마디 처음으로 옮기거나 빠뜨립니다.")
VOX_NOTE = ("VOX Factory에 넣을 때: MIDI 가사는 읽지 않으니 UFData를 쓰고, 정리를 켜고, 피치 곡선은 '음표와 가사만'으로 두세요. "
            "단일 트랙 UFData만 VOX Factory에서 열어 봤습니다. 여러 성부가 든 파일은 확인하지 않았으니 '성부마다 따로' 만든 파일을 쓰세요.")


class HarmonyExportDialog(QDialog):
    def __init__(self, ctl, parent=None) -> None:
        super().__init__(parent)
        self.ctl, self.w = ctl, ctl.w
        self.region = ctl.current()
        self.tempo = self.w.doc.score.tempo
        self.files: list[X.OutFile] | None = None  # 지금 설정으로 만든 파일. 설정을 바꾸면 None
        self.saved = None
        self.issues: dict[str, list[LC.Issue]] = {}  # 형식 → 빠지거나 확인할 가사
        self._prepared = None
        self._handle = None
        self._seq = 0
        self._putting = False
        self._after = None  # 가사 없이 다시 만든 뒤 할 저장
        self._consent: G.Consent | None = None  # 지금 만든 바이트에서 앞 음 줄이기에 동의한 것
        self._lyrics_off_once = False
        self._open = True
        self._base = P.program_default(P.HARMONY)
        self.store = self.w.exporter.store
        self.folder = self.w.session.folder
        self.setWindowTitle(f"화음 성부 내보내기 — {self.region.name}")
        self.resize(1160, 780)
        self._build()
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(350)
        self._timer.timeout.connect(self.rebuild)
        s, source = self.store.load(P.HARMONY)
        self.set_settings(s)
        self.presets.set_current(s.preset, source)
        skip = self.store.project().excluded.get(self.region.region_id, ())
        for i in range(self.voices.count()):
            if self.voices.item(i).data(Qt.ItemDataRole.UserRole) in skip:
                self.voices.item(i).setCheckState(Qt.CheckState.Unchecked)
        self._watch = QTimer(self)
        self._watch.setInterval(400)
        self._watch.timeout.connect(self._check_region)
        self._watch.start()
        self._changed()

    # --- 구성 ----------------------------------------------------------------------------

    def _build(self) -> None:
        r = self.region
        left = QWidget()
        lay = QVBoxLayout(left)
        lay.setContentsMargins(0, 0, 8, 0)
        self.voices = QListWidget()
        self.voices.setMaximumHeight(120)
        self._fill_voices(set())
        self.only_active = button("편집 중인 성부만")
        self.only_active.clicked.connect(self._only_active)

        self.prep = SynthPrepBox("4 · 음표 정리 (전처리, 성부마다 따로)", on=False)
        self.prep.changed.connect(self._changed)
        box = QGroupBox("1 · 파일 형식")
        g = QGridLayout(box)
        self.formats = {}
        for i, (k, label) in enumerate((X.LABELS | X.LYRIC_LABELS).items()):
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
        box = QGroupBox("2 · 프리셋")
        f = QFormLayout(box)
        self.presets = PresetBar(self.store, P.HARMONY, self.settings, self.set_settings)
        self.presets.message.connect(lambda t: self.state.setText(t))
        f.addRow(self.presets)
        self.gaps = GapNote(self.presets, self.prep)
        f.addRow(self.gaps)
        f.addRow("정리 방식", self.prep.method)
        lay.addWidget(box)
        box = QGroupBox("3 · 성부와 시간축")
        f = QFormLayout(box)
        f.addRow(self.voices)
        f.addRow(self.only_active)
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
        f.addRow("조옮김", self.transpose)
        self.time_form, self.score_time = f, ScoreTime()
        self.score_time.currentIndexChanged.connect(self._changed)
        f.addRow("MusicXML 박자", self.score_time)
        self.loss = LossNote(self.score_time)
        f.addRow(self.loss)
        lay.addWidget(box)
        lay.addWidget(self.prep)
        lay.addWidget(self.prep.protect_box)
        self.encoding = QComboBox()
        self.encoding.addItem("UTF-8", "utf-8")
        self.encoding.addItem("CP949 (한국어 Windows 프로그램)", "cp949")
        self.extend = QComboBox()
        for k, label in EXTEND_CHOICES:
            self.extend.addItem(label, k)
        self.tables = {}
        tg = QGridLayout()
        for i, (k, label) in enumerate((X.CSV_TABLES | X.CSV_EXTRA).items()):
            c = self.tables[k] = QCheckBox(label)
            c.setChecked(k in X.CSV_TABLES)
            c.toggled.connect(self._changed)
            tg.addWidget(c, i // 3, i % 3)
        self.timbre, self.guide_mode = QComboBox(), QComboBox()
        for c, items in ((self.timbre, VG.TIMBRES), (self.guide_mode, VG.MODES)):
            for k, label in items.items():
                c.addItem(label, k)
        self.guide_mode.setCurrentIndex(self.guide_mode.findData("pitch"))
        box = QGroupBox("6 · 가사와 음절")
        f = QFormLayout(box)
        f.addRow(self.lyrics)
        self.sing_as = SingAs()
        self.sing_as.currentIndexChanged.connect(self._changed)
        f.addRow("음표에 적는 가사", self.sing_as)
        f.addRow(self.prep.syllable_box)
        f.addRow("MIDI 가사 인코딩", self.encoding)
        f.addRow("이어 부르는 음표", self.extend)
        self.lrc_words = QCheckBox("LRC에 음절 시각도 적기")
        self.lrc_words.toggled.connect(self._changed)
        f.addRow(self.lrc_words)
        self.lyric_form = f
        lay.addWidget(box)
        box = QGroupBox("7 · 피치 표현")
        f = self.expression_form = QFormLayout(box)
        f.addRow("피치 곡선", self.pitch)
        self.vibrato = VibratoChoice()
        self.vibrato.changed.connect(self._changed)
        f.addRow("비브라토", self.vibrato)
        lay.addWidget(box)
        self.more = QGroupBox("형식별 설정 (CSV·WAV)")
        f = QFormLayout(self.more)
        f.addRow("CSV 표", tg)
        f.addRow("가이드 음색", self.timbre)
        f.addRow("가이드 높이", self.guide_mode)
        lay.addWidget(self.more)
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
        sc.setMinimumWidth(470)

        right = QVBoxLayout()
        right.addWidget(QLabel("8 · 미리보기 (저장할 파일을 다시 읽은 내용)"))
        self.table = table(("파일", "형식", "음표", "크기"), stretch=0)
        self.table.itemSelectionChanged.connect(self._show_file)
        right.addWidget(self.table, 1)
        self.review = ExportReview()
        self.review.jump.connect(self._jump)
        self.preview, self.report = self.review.preview, self.review.report
        right.addWidget(self.review, 4)
        self.compat = hint(X.COMPAT_NOTE)
        right.addWidget(self.compat)
        cols = QHBoxLayout()
        cols.addWidget(sc, 2)
        cols.addLayout(right, 3)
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
        bar.addWidget(QLabel("10 · 내보내기"))
        bar.addWidget(self.state, 1)
        for b in (self.save_one, self.other, self.save_all, close):
            bar.addWidget(b)
        root.addLayout(bar)
        self.save_all.clicked.connect(lambda: self._ask_lyrics(self.export_all))
        self.other.clicked.connect(self._export_elsewhere)
        self.save_one.clicked.connect(self._save_one)
        close.clicked.connect(self.reject)

    def _fill_voices(self, off: set[str]) -> None:
        self.voices.blockSignals(True)
        self.voices.clear()
        r = self.region
        for x in r.voices:
            it = QListWidgetItem(swatch(r.color(x.voice_id)), f"{x.name} · 음표 {len(r.used_notes(x))}개")
            it.setData(Qt.ItemDataRole.UserRole, x.voice_id)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Unchecked if x.voice_id in off else Qt.CheckState.Checked)
            self.voices.addItem(it)
        self.voices.blockSignals(False)
        spans = r.protect.spans
        n = lambda status, kind=None: sum(1 for s in spans if s.status == status and kind in (None, s.kind))  # noqa: E731
        if hasattr(self, "prep"):
            self.prep.set_counts(n(PT.CONFIRMED), n(PT.CANDIDATE, PT.BREATH), n(PT.CANDIDATE, PT.PHRASE))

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
            vibrato=self.vibrato.value(), transpose=self.transpose.value(), midi_lyric_encoding=self.encoding.currentData(), extend_lyric=ext, midi_extend_lyric=ext, synth=prep,
            csv_tables=tuple(k for k, c in self.tables.items() if c.isChecked()), guide_mode=self.guide_mode.currentData(), timbre=self.timbre.currentData(),
            sample_rate=audio.sample_rate if audio is not None else 44100, sing_as=self.sing_as.currentData(), lrc_words=self.lrc_words.isChecked(),
            score_time=self.score_time.currentData())

    def settings(self) -> P.Settings:
        ext = self.extend.currentData()
        return P.replace(self._base, preset=self.presets.current, formats=tuple(k for k, c in self.formats.items() if c.isChecked()),
                         combined=self.combined.isChecked(), individual=self.individual.isChecked(), prep=self.prep.isChecked(), synth=self.prep.options(),
                         lyrics=self.lyrics.isChecked(), pitch=self.pitch.currentData(), vibrato=self.vibrato.value(), transpose=self.transpose.value(), encoding=self.encoding.currentData(),
                         extend_ufdata=ext, extend_midi=ext, timeline=next(k for k, b in self.timeline.items() if b.isChecked()),
                         csv_tables=tuple(k for k, c in self.tables.items() if c.isChecked()), guide_mode=self.guide_mode.currentData(),
                         timbre=self.timbre.currentData(), sing_as=self.sing_as.currentData(), lrc_words=self.lrc_words.isChecked(), score_time=self.score_time.currentData())

    def set_settings(self, s: P.Settings) -> None:
        self._base, self._putting = s, True
        try:
            for k, c in self.formats.items():
                c.setChecked(k in s.formats)
            for k, c in self.tables.items():
                c.setChecked(k in s.csv_tables)
            self.combined.setChecked(s.combined)
            self.individual.setChecked(s.individual)
            # 이 창에는 표기가 하나뿐이다: UFData를 쓰지 않으면 MIDI 값을 따른다
            for c, v in ((self.pitch, s.pitch), (self.encoding, s.encoding), (self.guide_mode, s.guide_mode), (self.timbre, s.timbre), (self.sing_as, s.sing_as), (self.score_time, s.score_time),
                         (self.extend, s.extend_ufdata if "ufdata" in s.formats or s.extend_midi == "" else s.extend_midi)):
                if (i := c.findData(v)) >= 0:
                    c.setCurrentIndex(i)
            self.timeline[s.timeline].setChecked(True)
            self.prep.setChecked(s.prep)
            self.prep.set_options(s.synth)
            self.lyrics.setChecked(s.lyrics)
            self.lrc_words.setChecked(s.lrc_words)
            self.transpose.setValue(s.transpose)
            self.vibrato.set_value(s.vibrato)
        finally:
            self._putting = False
        self._changed()

    def _check_region(self) -> None:
        """성부·음표·가사·보호 구간이 바뀌었으면 다시 만든다. 구간이나 프로젝트가 없어지면 창을 닫는다."""
        r = self.ctl.region(self.region.region_id) if self.w.session.folder is self.folder and self.ctl.state is not None else None
        if r is None:
            self.reject()
            return
        tempo = self.w.doc.score.tempo
        if r is self.region and tempo is self.tempo:
            return
        off = {self.voices.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.voices.count())
               if self.voices.item(i).checkState() != Qt.CheckState.Checked}
        self.region, self.tempo = r, tempo
        self._fill_voices(off)
        self._changed()

    def _changed(self, *_a) -> None:
        if not hasattr(self, "_timer") or self._putting:
            return
        self.files, self._after, self._consent = None, None, None
        self._lyrics_off_once &= not self.lyrics.isChecked()
        edited = self.version.currentData() == X.EDITED
        self.voices.setEnabled(edited)  # 자동 결과의 성부는 작업본 성부와 다를 수 있어 전부 내보낸다
        self.only_active.setEnabled(edited)
        self.prep.setEnabled(any(self.formats[k].isChecked() for k in self.prep.formats()))
        self.sing_as.setEnabled(self.lyrics.isChecked() and any(self.formats[k].isChecked() for k in sung.FORMATS))
        self.lyric_form.setRowVisible(self.lrc_words, self.formats["lrc"].isChecked())
        self.time_form.setRowVisible(self.score_time, self.formats["musicxml"].isChecked())
        self.more.setVisible(any(self.formats[k].isChecked() for k in ("csv", "wav")))
        self.vibrato.show_for([k for k, c in self.formats.items() if c.isChecked()], self.pitch.currentData() != "none",
                              "성부마다 자기 피치 궤적에서 잽니다. 섞인 보컬의 분석값은 쓰지 않습니다.")
        self.presets.show_state()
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
            self.review.clear()
            self.state.setText(problem)
            return
        region, tempo, opts = self.region, self.tempo, self.options()
        formats = [k for k, c in self.formats.items() if c.isChecked()]
        combined, individual = self.combined.isChecked(), self.individual.isChecked()
        duration = self.ctl._duration()
        title = self.w.session.folder.name

        def job(progress, token):
            p = X.prepare(region, tempo, opts, duration, title)
            files = X.build_package(p, formats, combined, individual, progress, lambda: token.cancelled)
            return p, files, {k: LC.for_voices(p, k) for k in formats}

        h = self._handle = self.w.runner.submit("화음 내보내기 준비", job)
        h.finished.connect(lambda out: seq == self._seq and self._ready(*out))
        h.failed.connect(lambda msg, _d: seq == self._seq and self.state.setText(f"만들지 못했습니다: {msg}"))

    def _issues(self, f: X.OutFile | None = None) -> list[LC.Issue]:
        """파일 하나(없으면 저장할 파일 모두)에서 빠지거나 확인할 가사. 같은 음절은 한 번만 센다."""
        files = [f] if f is not None else list(self.files or ())
        names = {v.voice.voice_id: v.voice.name for v in self._prepared.voices}
        out = {}
        for x in files:
            mine = {names[v] for v in x.voices if v in names} or set(names.values())
            for i in [*(j for j in self.issues.get(x.fmt, ()) if j.voice in mine), *LC.for_files([x])]:
                out.setdefault((i.kind, i.voice, i.syllable_id or i.note_ids, i.text), i)
        return sorted(out.values(), key=lambda i: (not i.lost, i.start is None, i.start or 0.0))

    def _ready(self, prepared: X.Prepared, files: list[X.OutFile], issues: dict) -> None:
        self._handle = None
        self._prepared, self.files, self.issues = prepared, files, issues
        fill(self.table, [(f.path, (X.LABELS | X.LYRIC_LABELS)[f.fmt] if f.path != "manifest.json" else "목록", f.report.notes or "—", f"{len(f.data) / 1024:.1f} KB") for f in files],
             list(range(len(files))))
        pick_row(self.table, 0)
        skipped = f" · 음표가 없어 뺀 성부: {', '.join(prepared.skipped)}" if prepared.skipped else ""
        if self.formats["lrc"].isChecked():
            made = {x for f in files if f.fmt == "lrc" for x in f.voices}
            no = [v.voice.name for v in prepared.voices if v.voice.voice_id not in made and not v.voice.lyrics.text.is_empty]
            skipped += f" · 가사에 시각이 없어 LRC를 만들지 않은 성부: {', '.join(no)}" if no and self.lyrics.isChecked() else ""
        lost = sum(1 for i in self._issues() if i.lost)
        left = len(G.pending(files))
        self.loss.show_loss(max((f.loss for f in files if f.loss), key=lambda x: (len(x[0].rests), x[0].pulled_s), default=()))  # 가장 많이 잃는 파일
        self.gaps.show_files(files)
        self.state.setText(f"파일 {len(files)}개 준비됨{skipped}" + (f" · 빠지는 가사 {lost}개" if lost else "") + (f" · 저장 전에 확인할 충돌 {left}곳" if left else "") + self.loss.brief())
        self._show_file()
        self._sync_buttons()
        if self._after is not None:
            run, self._after = self._after, None
            run()

    def _show_file(self) -> None:
        i = row_data(self.table)
        if self.files is None or i is None or i >= len(self.files):
            return
        f, p = self.files[i], self._prepared
        color = {v.voice.voice_id: p.region.color(v.voice.voice_id) for v in p.voices}
        shown = [color[v] for v in f.voices if v in color] or list(color.values())
        self.review.show_file(f, shown, p.axis.length, self._issues(f) if f.path != "manifest.json" else (), p.axis.offset,
                              p.options.synth is not None and p.options.synth.grid_beats > 0)
        self._sync_buttons()

    def _jump(self, a: float, _b: float, ids: list, voice: str) -> None:
        """파일 시각 → 곡 시각으로 옮겨 화음 피아노 롤의 그 자리를 보여 준다."""
        if self._prepared is None:
            return
        h = self.ctl
        if h.current() is None or h.current().region_id != self.region.region_id:
            return
        v = next((x for x in self.region.voices if x.name == voice or any(n.id in ids for n in x.notes)), None)
        h.set_active(True)
        if v is not None and v.voice_id != h.voice_id:
            h.select_voice(v.voice_id)
        self.w.reveal_time(a + self._prepared.axis.offset)
        known = [i for i in ids if h.doc is not None and i in h.doc.score]
        if known:
            self.w.roll_view().roll.select_ids(known)

    # --- 저장 -----------------------------------------------------------------------------

    def _settled(self, files: list[X.OutFile]) -> bool:
        """저장할 파일에서 음표를 잃는 자리가 모두 풀렸는가. 남았으면 묻는다."""
        left = G.pending(files, self._consent)
        if not left:
            return True
        bad = [f.path for f in files if G.pending([f], self._consent)]
        scope = f"막힌 파일 {len(bad)}개: {', '.join(bad[:4])}{' …' if len(bad) > 4 else ''}. 문제없는 파일 {len(files) - len(bad)}개는 '고른 파일만 저장'으로 따로 저장할 수 있습니다." if len(files) > 1 else ""
        choice, b = GW.ask(left, self._prepared.axis.offset, scope, self)
        if choice == GW.JUMP and b is not None:
            self._jump(b.start, b.end, list(b.note_ids), b.voice)
        if choice != GW.ACCEPT or not all(x.fixable for x in left):
            self.state.setText("저장하지 않았습니다. 음표를 고치면 미리보기를 다시 만듭니다.")
            return False
        self._consent = G.consent(files, G.agreed_cuts(left))
        return self._consent is not None

    def _ask_lyrics(self, run, f: X.OutFile | None = None) -> None:
        """음표를 잃는 자리와 빠지는 가사가 있으면 먼저 묻는다. run: 저장."""
        if not self.files:
            return
        if self.ctl.region(self.region.region_id) is not self.region:
            self._check_region()
            return
        if not self._settled([f] if f is not None else self.files):
            return
        issues = self._issues(f)
        if any(i.lost for i in issues):
            choice, issue = LW.ask(issues, True, self._prepared.axis.offset, self)
            if choice == LW.JUMP and issue is not None:
                self._jump(issue.start, issue.end, list(issue.note_ids), issue.voice)
            if choice in (LW.CANCEL, LW.JUMP):
                self.state.setText("저장하지 않았습니다. 가사 연결을 고치면 미리보기를 다시 만듭니다.")
                return
            if choice == LW.NO_LYRICS:
                row = self.table.currentRow()
                self.lyrics.setChecked(False)
                self._lyrics_off_once = True
                self._after = lambda: (pick_row(self.table, row), self._ask_lyrics(run, f if f is None else self.files[row]))
                return
        run()

    def _settings_to_keep(self):
        """지금 설정을 읽어 두고, 저장에 성공하면 부를 함수를 돌려준다. 그 사이 창이 닫혀도 이 프로젝트에 남긴다."""
        s, folder = self.settings(), self.w.session.folder
        once = self._lyrics_off_once
        off = tuple(self.voices.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.voices.count())
                    if self.voices.item(i).checkState() != Qt.CheckState.Checked)
        region = self.region.region_id

        def keep() -> str:
            if self.w.session.folder is not folder:
                return ""
            problem = self.store.save_project(P.HARMONY, P.replace(s, lyrics=True) if once else s, (region, off))
            if once and self._open:
                self.lyrics.setChecked(True)
            return ("\n" + problem) if problem else ""

        return keep

    def export_all(self, parent: str | None = None) -> None:
        if not self.files:
            return
        files, given = self.files, self._consent
        parent = parent or str(self.w.session.folder.paths.exports / "harmony")
        name = self.region.region_id
        self.save_all.setEnabled(False)
        keep = self._settings_to_keep()
        h = self.w.runner.submit("화음 내보내기", lambda progress, token: X.write_package(files, parent, name, lambda: token.cancelled, given=given))

        def done(folder) -> None:
            self.saved = folder
            more = keep()
            self.w.statusBar().showMessage(f"화음 성부 내보냄: {folder}", 8000)
            if not self._open:
                return
            self._consent = None  # 동의는 방금 저장한 한 번에만 쓴다
            self._sync_buttons()
            self.state.setText(f"저장했습니다: {folder}{more}")

        def failed(msg, _d) -> None:
            if not self._open:
                self.w._show_error("화음 내보내기 실패", msg)
                return
            self._sync_buttons()
            self.state.setText(f"저장하지 못했습니다: {msg}")

        h.finished.connect(done)
        h.failed.connect(failed)

    def _export_elsewhere(self) -> None:
        self._ask_lyrics(self._pick_folder)

    def _pick_folder(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "내보낼 폴더", str(self.w.session.folder.paths.exports))
        if d:
            self.export_all(d)

    def _save_one(self) -> None:
        i = row_data(self.table)
        if self.files is not None and i is not None:
            self._ask_lyrics(self._write_one, self.files[i])

    def _write_one(self) -> None:
        i = row_data(self.table)
        if self.files is None or i is None:
            return
        f = self.files[i]
        base = self.w.session.folder.paths.exports
        base.mkdir(parents=True, exist_ok=True)
        ext = X.EXT.get(f.fmt, f".{f.fmt}")
        path, _ = QFileDialog.getSaveFileName(self, "파일 저장", os.path.join(str(base), os.path.basename(f.path)), f"{(X.LABELS | X.LYRIC_LABELS)[f.fmt]} (*{ext})")
        if not path:
            return
        if not path.lower().endswith(ext):
            path += ext
        try:
            X.write_file(f, path, self._consent)
        except Exception as e:  # noqa: BLE001 - 저장 실패(권한·공간)를 창에 보여 준다
            self.state.setText(f"저장하지 못했습니다: {e}")
        else:
            self._consent = None
            more = self._settings_to_keep()()
            self.state.setText(f"저장했습니다: {path}{more}")

    def done(self, code: int) -> None:
        self._open = False
        self._seq += 1
        self._timer.stop()
        self._watch.stop()
        if self._handle is not None:
            self._handle.cancel()
        super().done(code)
