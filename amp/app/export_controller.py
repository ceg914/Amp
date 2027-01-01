"""채보·가사 내보내기 대화상자와 컨트롤러 (STEP 5): USTX, UFData, MIDI, MusicXML, JSON, CSV, LRC.

기존 오디오 내보내기(WAV/MP3)는 그대로 둔다. 사용자가 고친 음표·가사가 기본으로 들어가고(사용자 수정 포함),
자동 분석 원본이나 참조 악보를 고를 수도 있다.

v0.7.4.2: 저장할 파일을 먼저 만들어 보여 주고, 본 바이트를 그대로 저장한다. 창을 띄운 채 피아노 롤을 고칠 수 있으며,
설정이나 프로젝트가 바뀌면 만들어 둔 파일을 버리고 다시 만든다.
"""

from __future__ import annotations

import os

from PySide6.QtCore import QObject, Qt, QTimer
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from amp.app.export_settings import ExportSettingsStore
from amp.app.dereverb_dialog import DereverbDialog
from amp.app.vox_wav_dialog import VoxWavDialog
from amp.app.widgets import export_guard as GW
from amp.app.widgets import lyric_warning as LW
from amp.app.widgets.export_preview import ExportReview
from amp.app.widgets.fold import renumber
from amp.app.widgets.gap_note import GapNote
from amp.app.widgets.harmony_panel import button, hint
from amp.app.widgets.preset_bar import PresetBar
from amp.app.widgets.score_time import LossNote, ScoreTime
from amp.app.widgets.sing_as import SingAs
from amp.app.widgets.synth_prep_box import SynthPrepBox
from amp.app.widgets.vibrato_choice import VibratoChoice
from amp.core import protect as PT
from amp.export import guard as G
from amp.export import presets as P
from amp.export import single as S
from amp.export import sung
from amp.export import ustx as U
from amp.export import vibrato as VB
from amp.export.common import ExportOptions, note_range, range_text
from amp.export.files import sibling, write_single
from amp.export.synth_prep import SynthPrep

FORMATS = {
    "ustx": ("OpenUtau 프로젝트 (.ustx)", ".ustx", "OpenUtau USTX (*.ustx)"),
    "ufdata": ("UtaFormatix 데이터 (.ufdata) — 보컬 합성 프로그램용", ".ufdata", "UtaFormatix data (*.ufdata)"),
    "midi": ("MIDI (.mid)", ".mid", "MIDI (*.mid)"),
    "musicxml": ("MusicXML (.musicxml)", ".musicxml", "MusicXML (*.musicxml)"),
    "json": ("분석 정보 JSON (.json)", ".json", "JSON (*.json)"),
    "csv": ("음표·음절 표 CSV (.csv)", ".csv", "CSV (*.csv)"),
    "lrc": ("시간 동기화 가사 LRC (.lrc)", ".lrc", "LRC (*.lrc)"),
}
DEFAULT_NAMES = {"ustx": "transcription", "ufdata": "transcription", "midi": "transcription", "musicxml": "transcription", "json": "analysis",
                 "csv": "notes", "lrc": "lyrics"}
NOTES_ABOUT = {
    "ustx": "OpenUtau 0.6 형식(최신 OpenUtau가 열 때 올림). 가수·phonemizer는 OpenUtau에서 고르세요. 같은 음절의 다음 음표는 '+~'(이어 부르기).",
    "ufdata": "음표·시각·템포·박자·가사(JSON, UTF-8). 보컬 합성 프로그램 사이 변환 형식(UtaFormatix). MIDI 가사가 깨지거나 "
              "빠지는 프로그램에 쓰세요. VOX Factory에 가사까지 넣으려면 이 형식을 쓰세요(피치 곡선은 '음표와 가사만': "
              "VOX는 UFData 피치를 따르지 않고, 피치를 넣은 파일은 생성이 실패한 적이 있습니다). "
              "이어 부르는 음표의 가사 표기는 받는 프로그램에 맞게 고르세요.",
    "midi": "음표·시각·템포·박자·가사(메타 이벤트, 인코딩 선택). 피치를 넣으면 피치 벤드(±12반음). "
            "VOX Factory 등 보컬 합성 프로그램에 넣을 때는 '보컬 합성용 정리'를 켜 두세요. "
            "VOX Factory는 MIDI 가사를 읽지 않아 모든 음표가 'la'가 됩니다. 가사까지 넣으려면 UFData를 쓰세요. "
            "OpenUtau에 넣을 때는 이어 부르는 음표 가사를 '-'로 고르세요. 빈칸이면 새 음절('a')로 읽습니다.",
    "musicxml": "16분음표 격자로 맞춘 악보(마디·붙임줄·쉼표·가사·멜리스마 이음줄). 실제 시각·피치 곡선은 담지 못하고 0.1초 안팎의 짧은 쉼은 사라질 수 있습니다. "
                "OpenUtau는 마디 중간에서 바뀌는 템포를 마디 처음으로 옮기거나 빠뜨리니 USTX를 쓰거나, 아래 'MusicXML 박자'를 '실제 시각 우선'으로 바꾸세요.",
    "json": "음표(상태·신뢰도)·가사·발음·분석 정보 전부. 피치를 넣으면 프레임별 피치 곡선 포함.",
    "csv": "음표별 표와 음절별 표(-syllables.csv) 두 파일. Excel에서 한글이 보이도록 UTF-8 BOM.",
    "lrc": "가사 줄 시작 시각. '음절 시각'을 켜면 <mm:ss.xx> 확장 표기.",
}


SYNTH_FORMATS = ("ustx", "ufdata", "midi", "musicxml")  # 조옮김을 쓰는 형식
VIBRATO_FORMATS = ("ustx", "midi", "ufdata", "json", "csv")
EXTEND_CHOICES = (("-", "'-' (Synthesizer V·ACE Studio 등)"), ("+", "'+'"), ("", "빈칸"))
EXTEND_DEFAULT = {"ufdata": "-", "midi": ""}  # MIDI 빈칸 = 가사 이벤트를 넣지 않음 (이전 동작)
SOURCES = {"user": "사용자 수정 포함 (지금 악보)", "auto": "자동 분석 원본", "reference": "참조 악보 (정렬 위치)"}


def section(title: str) -> tuple[QGroupBox, QFormLayout]:
    box = QGroupBox(title)
    return box, QFormLayout(box)


class DataExportDialog(QDialog):
    def __init__(self, export_dir: str, has_reference: bool, region, selection, parent=None,
                 notes_for_range=None, has_harmony: bool = False, ctl=None) -> None:
        """notes_for_range: 음표 출처(user / auto / reference) → [(음높이, 길이)] 또는 그냥 목록(지금 악보).
        ctl: ExportController. 있으면 미리보기·프리셋을 붙이고 창에서 바로 저장한다."""
        super().__init__(parent)
        self.setWindowTitle("보컬 채보·가사 내보내기 (메인 보컬 한 성부)")
        self.setMinimumWidth(560)
        self.export_dir, self.ctl = export_dir, ctl
        self.files = None  # 지금 설정과 프로젝트로 만든 파일. 하나라도 바뀌면 None
        self.issues: list = []
        self.saved: str | None = None
        self._key = self._handle = None
        self._seq = 0
        self._then_save = self._lyrics_off_once = False
        self._trim = False  # 이번 파일만 앞 음 줄이기. 파일을 다시 만들게 되면 꺼진다
        self._shown: frozenset | None = None  # 사용자가 보고 동의한 목록
        self._consent: G.Consent | None = None  # 지금 만든 바이트에 대한 동의
        self._open = True
        self._timer = None
        self._putting = False
        self._build(has_reference, region, selection, notes_for_range, has_harmony)
        self.format.currentIndexChanged.connect(self._on_format)
        self.transpose.valueChanged.connect(self._show_range)
        self.source.currentIndexChanged.connect(self._show_range)
        self.prep.changed.connect(self._show_prep)
        self._on_format()
        if ctl is not None:
            self._start()

    # --- 구성 ----------------------------------------------------------------------------

    def _build(self, has_reference: bool, region, selection, notes_for_range, has_harmony: bool) -> None:
        self.format = QComboBox()
        for k, (label, _e, _f) in FORMATS.items():
            self.format.addItem(label, k)
        self.source = QComboBox()
        for k, label in SOURCES.items():
            if k != "reference" or has_reference:
                self.source.addItem(label, k)
        self.range = QComboBox()
        self.range.addItem("전체 곡", None)
        self._range_items: list[str] = [""]
        for kind, span in (("loop", region), ("selection", selection)):
            if span is not None:
                self.range.addItem(self._range_label(kind, span), tuple(span))
                self._range_items.append(kind)
        self.lyrics = QCheckBox("가사 포함")
        self.lyrics.setChecked(True)
        self.pitch = QComboBox()
        for k, v in U.PITCH_MODES.items():
            self.pitch.addItem(v, k)
        self.lrc_words = QCheckBox("LRC 음절 시각")
        self.transpose = QSpinBox()
        self.transpose.setRange(-24, 24)
        self.transpose.setSuffix(" 반음")
        self.transpose.setToolTip("보컬 합성 가수의 음역에 맞춰 음표·피치를 함께 옮깁니다. 프로젝트 음표는 바뀌지 않습니다.")
        self.range_info = QLabel("")
        self.range_info.setWordWrap(True)
        self.range_info.setProperty("role", "secondary")
        src_notes = notes_for_range if isinstance(notes_for_range, dict) else {"user": notes_for_range or []}
        self._ranges = {k: note_range(v) for k, v in src_notes.items()}
        self.midi_encoding = QComboBox()
        self.midi_encoding.addItem("UTF-8", "utf-8")
        self.midi_encoding.addItem("CP949 (EUC-KR, 한국어 Windows 프로그램)", "cp949")
        self.extend_lyric = QComboBox()
        for k, v in EXTEND_CHOICES:
            self.extend_lyric.addItem(v, k)
        self.extend_lyric.setToolTip("같은 음절을 이어 부르는(멜리스마) 음표의 가사. MIDI에서 '빈칸'이면 가사 이벤트를 넣지 않습니다.")
        self._extend_choice = dict(EXTEND_DEFAULT)  # 형식별로 고른 값을 기억
        self._last_format = None
        self.extend_lyric.activated.connect(self._remember_extend)
        self.prep = SynthPrepBox("4 · 음표 정리 (전처리)", on=True)
        self.prep_gap, self.prep_min, self.prep_grid = self.prep.gap, self.prep.minimum, self.prep.grid
        self.prep_bars, self.prep_split, self.prep_keep = self.prep.bars, self.prep.split, self.prep.keep
        self.path = QLineEdit()
        browse = QPushButton("찾아보기…")
        browse.setAutoDefault(False)
        browse.clicked.connect(self._browse)
        row = QHBoxLayout()
        row.addWidget(self.path, 1)
        row.addWidget(browse)
        self.about = hint("")
        self.harmony_note = hint("화음 성부는 이 파일에 들어가지 않습니다. 내보내기 > 화음 성부 내보내기에서 따로 저장하세요.")
        self.harmony_note.setVisible(has_harmony)

        left = QWidget()
        lay = self._sections = QVBoxLayout(left)
        self.preview_head = self.save_head = None
        lay.setContentsMargins(0, 0, 8, 0)
        box, form = section("1 · 파일 형식")
        form.addRow("형식", self.format)
        form.addRow("저장 위치", row)
        form.addRow(self.about)
        lay.addWidget(box)
        box, form = section("2 · 프리셋")
        self.presets = self.gaps = None
        if self.ctl is not None:
            self.presets = PresetBar(self.ctl.store, P.SINGLE, self.settings, self.set_settings)
            form.addRow(self.presets)
            self.gaps = GapNote(self.presets, self.prep)
            form.addRow(self.gaps)
        form.addRow("정리 방식", self.prep.method)
        lay.addWidget(box)
        box, form = section("3 · 성부와 시간축")
        form.addRow("성부", QLabel("메인 보컬"))
        form.addRow("음표", self.source)
        form.addRow("구간", self.range)
        form.addRow("조옮김", self.transpose)
        self.time_form, self.score_time = form, ScoreTime()
        form.addRow("MusicXML 박자", self.score_time)
        self.loss = LossNote(self.score_time)
        form.addRow(self.loss)
        form.addRow("곡 음역", self.range_info)
        form.addRow(hint("시각은 원곡 시각 그대로입니다. 일부 구간만 내보내도 원곡에서의 위치를 지킵니다."))
        form.addRow(self.harmony_note)
        lay.addWidget(box)
        lay.addWidget(self.prep)
        lay.addWidget(self.prep.protect_box)
        box, form = section("6 · 가사와 음절")
        self.lyric_form = form
        form.addRow(self.lyrics)
        self.sing_as = SingAs()
        form.addRow("음표에 적는 가사", self.sing_as)
        form.addRow(self.prep.syllable_box)
        form.addRow("MIDI 가사 인코딩", self.midi_encoding)
        form.addRow("이어 부르는 음표 가사", self.extend_lyric)
        form.addRow(self.lrc_words)
        lay.addWidget(box)
        box, form = section("7 · 피치 표현")
        self.expression_form = form
        form.addRow("피치 곡선", self.pitch)
        self.vibrato = VibratoChoice()
        self.vibrato.changed.connect(self._changed)
        form.addRow("비브라토", self.vibrato)
        lay.addWidget(box)
        lay.addStretch(1)
        sc = QScrollArea()
        sc.setWidget(left)
        sc.setWidgetResizable(True)
        sc.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        sc.setMinimumWidth(470)
        cols = QHBoxLayout()
        cols.addWidget(sc, 2)
        self.review = None
        if self.ctl is not None:
            self.review = ExportReview()
            self.review.jump.connect(lambda a, b, ids, _v: self.ctl.jump(a, ids))
            right = QVBoxLayout()
            self.preview_head = QLabel("8 · 미리보기 (저장할 파일을 다시 읽은 내용)")
            right.addWidget(self.preview_head)
            right.addWidget(self.review, 1)
            cols.addLayout(right, 3)
        root = QVBoxLayout(self)
        root.addLayout(cols, 1)
        bar = QHBoxLayout()
        self.state = hint("")
        self.save = button("내보내기", primary=True)
        close = button("닫기" if self.ctl is not None else "취소")
        self.save.clicked.connect(self.export_now if self.ctl is not None else self.accept)
        close.clicked.connect(self.reject)
        if self.ctl is not None:
            self.save_head = QLabel("10 · 내보내기")
            bar.addWidget(self.save_head)
        bar.addWidget(self.state, 1)
        for b in (self.save, close):
            b.setAutoDefault(False)
            bar.addWidget(b)
        root.addLayout(bar)
        self.resize(1120 if self.ctl is not None else 600, 760)
        renumber(self._numbered())

    def _start(self) -> None:
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(350)
        self._timer.timeout.connect(self.rebuild)
        self._watch = QTimer(self)  # 창을 띄운 채 피아노 롤을 고칠 수 있다: 바뀌었는지 본다
        self._watch.setInterval(400)
        self._watch.timeout.connect(self._check_project)
        self._watch.start()
        for c in (self.format, self.source, self.range, self.pitch, self.midi_encoding, self.extend_lyric, self.sing_as, self.score_time):
            c.currentIndexChanged.connect(self._changed)
        for c in (self.lyrics, self.lrc_words):
            c.toggled.connect(self._changed)
        self.transpose.valueChanged.connect(self._changed)
        self.prep.changed.connect(self._changed)
        self.presets.message.connect(self.state.setText)
        s, source = self.ctl.store.load(P.SINGLE)
        self.set_settings(s)
        self.presets.set_current(s.preset, source)
        self._counts()
        self._changed()

    # --- 설정 ------------------------------------------------------------------------------

    @staticmethod
    def _range_label(kind: str, span) -> str:
        return f"{'반복 구간' if kind == 'loop' else '선택 음표 구간'} ({span[0]:.2f}~{span[1]:.2f}초)"

    def _show_range(self, *_a) -> None:
        t = self.transpose.value() if self.transpose.isEnabled() else 0
        r = self._ranges.get(self.source.currentData(), self._ranges.get("user"))
        text = range_text(r)
        if t and r is not None:
            text += f"\n조옮김 뒤: {range_text(r, t)}"
        self.range_info.setText(text)

    def _show_prep(self, *_a) -> None:
        on = self.format.currentData() in self.prep.formats()
        for w in (self.prep, self.prep.protect_box, self.prep.syllable_box):
            w.setVisible(on)
        renumber(self._numbered())

    def _numbered(self) -> list:
        lay = self._sections
        heads = [w for i in range(lay.count()) if isinstance(w := lay.itemAt(i).widget(), QGroupBox)]
        return heads + ([self.preview_head, self.review.changes_head, self.save_head] if self.save_head is not None else [])

    def _on_format(self, *_a) -> None:
        k = self.format.currentData()
        self.pitch.setEnabled(k in ("ustx", "ufdata", "midi", "json"))
        self.transpose.setEnabled(k in SYNTH_FORMATS)
        self.midi_encoding.setEnabled(k == "midi")
        self.extend_lyric.setEnabled(k in EXTEND_DEFAULT)
        for c, on in ((self.midi_encoding, k == "midi"), (self.extend_lyric, k in EXTEND_DEFAULT), (self.lrc_words, k == "lrc"), (self.sing_as, k in sung.FORMATS)):
            self.lyric_form.setRowVisible(c, on)  # 이 형식에서 쓰지 않는 설정은 보이지 않는다
        self.time_form.setRowVisible(self.score_time, k == "musicxml")
        self.loss.show_loss(())
        if k in EXTEND_DEFAULT and k != self._last_format:
            self.extend_lyric.setCurrentIndex(max(0, self.extend_lyric.findData(self._extend_choice[k])))
        self._last_format = k
        self._show_prep()
        self._show_range()
        self.lrc_words.setEnabled(k == "lrc")
        self.lyrics.setEnabled(k not in ("lrc",))
        self.about.setText(NOTES_ABOUT[k])
        cur = self.path.text()
        ext = FORMATS[k][1]
        if not cur or os.path.dirname(cur) == self.export_dir:
            self.path.setText(os.path.join(self.export_dir, DEFAULT_NAMES[k] + ext))

    def _show_vibrato(self) -> None:
        k = self.format.currentData()
        self.vibrato.combo.setEnabled(k in VIBRATO_FORMATS)
        v = self.ctl.vibratos()
        good = sum(1 for x in v if x.usable)
        found = f"분석한 비브라토 {good}곳" + (f" (불확실 {len(v) - good}곳은 넣지 않음)" if good < len(v) else "") if v else \
            "비브라토 분석 결과가 없습니다. 오른쪽 '정밀 분석'에서 음향 분석을 실행하면 넣을 수 있습니다."
        self.vibrato.show_for((k,), self.pitch.isEnabled() and self.pitch.currentData() != "none", found)

    def _remember_extend(self, *_a) -> None:
        k = self.format.currentData()
        if k in self._extend_choice:
            self._extend_choice[k] = self.extend_lyric.currentData()

    def synth_prep(self) -> SynthPrep | None:
        if self.format.currentData() not in self.prep.formats() or not self.prep.isChecked():
            return None
        return self.prep.options()

    def _browse(self) -> None:
        k = self.format.currentData()
        path, _ = QFileDialog.getSaveFileName(self, "저장 위치", self.path.text(), FORMATS[k][2])
        if path:
            if not path.lower().endswith(FORMATS[k][1]):
                path += FORMATS[k][1]
            self.path.setText(path)

    def values(self) -> tuple[str, str, ExportOptions]:
        k = self.format.currentData()
        pitch = self.pitch.currentData() if self.pitch.isEnabled() else "none"
        return k, self.path.text().strip(), ExportOptions(
            source=self.source.currentData(), range=self.range.currentData(), lyrics=self.lyrics.isChecked(), pitch=pitch,
            lrc_words=self.lrc_words.isChecked(), transpose=self.transpose.value() if k in SYNTH_FORMATS else 0,
            midi_lyric_encoding=self.midi_encoding.currentData(),
            vibrato=self.vibrato.value() if k in VIBRATO_FORMATS else "none", vibratos=self.ctl.vibratos() if self.ctl is not None else (),
            extend_lyric=self._extend_choice["ufdata"] if k != "ufdata" else self.extend_lyric.currentData(),
            midi_extend_lyric=self._extend_choice["midi"] if k != "midi" else self.extend_lyric.currentData(),
            synth=self.synth_prep(), sing_as=self.sing_as.currentData(), trim_overlaps=self._trim, score_time=self.score_time.currentData())

    def settings(self) -> P.Settings:
        """창의 지금 값. 저장 위치와 구간은 넣지 않는다 (그때그때 다르다)."""
        k = self.format.currentData()
        ext = {**self._extend_choice, **({k: self.extend_lyric.currentData()} if k in EXTEND_DEFAULT else {})}
        return P.replace(self._base, preset=self.presets.current if self.presets is not None else P.LEGACY_PRESET, fmt=k, prep=self.prep.isChecked(),
                         synth=self.prep.options(), lyrics=self.lyrics.isChecked(), pitch=self.pitch.currentData(), vibrato=self.vibrato.value(), transpose=self.transpose.value(),
                         encoding=self.midi_encoding.currentData(), extend_ufdata=ext["ufdata"], extend_midi=ext["midi"], lrc_words=self.lrc_words.isChecked(),
                         source=self.source.currentData(), sing_as=self.sing_as.currentData(), score_time=self.score_time.currentData())

    _base = P.program_default(P.SINGLE)  # 이 창이 쓰지 않는 항목(화음 성부 형식 등)은 불러온 값 그대로 둔다

    def set_settings(self, s: P.Settings) -> None:
        self._base, self._putting = s, True
        try:
            self._extend_choice = {"ufdata": s.extend_ufdata, "midi": s.extend_midi}
            self._last_format = None
            for c, v in ((self.format, s.fmt), (self.pitch, s.pitch), (self.midi_encoding, s.encoding), (self.source, s.source), (self.sing_as, s.sing_as), (self.score_time, s.score_time)):
                if (i := c.findData(v)) >= 0:
                    c.setCurrentIndex(i)
            self.prep.setChecked(s.prep)
            self.prep.set_options(s.synth)
            self.lyrics.setChecked(s.lyrics)
            self.lrc_words.setChecked(s.lrc_words)
            self.transpose.setValue(s.transpose)
            self.vibrato.set_value(s.vibrato)
            self._on_format()
        finally:
            self._putting = False
        self._changed()

    # --- 설정 → 파일 → 미리보기 ----------------------------------------------------------------

    def _changed(self, *_a) -> None:
        if self._timer is None or self._putting:
            return
        self.files, self._then_save = None, False
        self._trim, self._shown, self._consent = False, None, None
        self._lyrics_off_once &= not self.lyrics.isChecked()
        self.save.setEnabled(False)
        self._show_vibrato()
        self.presets.show_state()
        self.state.setText("파일을 다시 만드는 중…")
        self._timer.start()

    def _counts(self) -> None:
        spans = self.ctl.w.protect.main_spans()
        n = lambda status, kind=None: sum(1 for s in spans if s.status == status and kind in (None, s.kind))  # noqa: E731
        self.prep.set_counts(n(PT.CONFIRMED), n(PT.CANDIDATE, PT.BREATH), n(PT.CANDIDATE, PT.PHRASE))

    def _check_project(self) -> None:
        """음표·가사·보호 구간이 바뀌었으면 만들어 둔 파일을 버린다. 다른 프로젝트로 바뀌면 창을 닫는다."""
        if self.ctl.w.session.folder is not self.ctl.dialog_folder:
            self.reject()
            return
        self._refresh_ranges()
        if self._key is not None and self._key != self.ctl.key():
            self._key = None
            self._ranges = {k: note_range(v) for k, v in self.ctl.range_notes().items()}
            self._show_range()
            self._counts()
            self._changed()

    def _refresh_ranges(self) -> None:
        """반복 구간·선택이 바뀌면 목록을 고친다. 지금 고른 항목은 그대로 둔다 (미리보기에서 음표를 고르면 선택이 바뀌므로)."""
        for kind, span in (("loop", self.ctl.w.player.loop_region), ("selection", self.ctl.selection_span())):
            i = self._range_items.index(kind) if kind in self._range_items else -1
            if i >= 0 and (i == self.range.currentIndex() or self.range.itemData(i) == (tuple(span) if span else None)):
                continue
            if span is None:
                if i >= 0:
                    self.range.removeItem(i)
                    self._range_items.pop(i)
            elif i >= 0:
                self.range.setItemText(i, self._range_label(kind, span))
                self.range.setItemData(i, tuple(span))
            else:
                self.range.addItem(self._range_label(kind, span), tuple(span))
                self._range_items.append(kind)

    def rebuild(self) -> None:
        self._seq += 1
        seq = self._seq
        if self._handle is not None:
            self._handle.cancel()
        kind, _path, opts = self.values()
        self._key = self.ctl.key()
        self._quantized = opts.synth is not None and opts.synth.grid_beats > 0
        project, name, durations, groups = self.ctl.inputs()

        def job(_progress, _token):
            files = S.build(kind, project, opts, name, durations, groups)
            return files, S.lyric_issues(kind, project, opts, files), project.score.tempo

        h = self._handle = self.ctl.w.runner.submit("내보내기 미리보기", job)
        h.finished.connect(lambda out: seq == self._seq and self._ready(*out))
        h.failed.connect(lambda msg, _d: seq == self._seq and self._failed(msg))

    def _failed(self, msg: str) -> None:
        self._handle, self._then_save = None, False
        self.review.clear()
        self.state.setText(f"만들지 못했습니다: {msg}")

    def _ready(self, files, issues, _tempo) -> None:
        self._handle = None
        if self._key != self.ctl.key():
            self._changed()
            return
        self.files, self.issues = files, issues
        self.review.show_file(files[0], ["#AD96F5"], 0.0, issues, quantized=self._quantized)
        lost = sum(1 for i in issues if i.lost)
        if self._shown is not None:
            self._consent, self._shown = G.consent(files, self._shown), None
        left = G.pending(files, self._consent)
        self.loss.show_loss(files[0].loss)
        self.gaps.show_files(files)
        self.state.setText(f"준비됨 · {sum(len(f.data) for f in files) / 1024:.1f} KB" + (f" · 빠지는 가사 {lost}개" if lost else "")
                           + (f" · 저장 전에 확인할 충돌 {len(left)}곳" if left else "") + self.loss.brief())
        self.save.setEnabled(True)
        if self._then_save:
            self._then_save = False
            self.export_now()

    # --- 저장 -----------------------------------------------------------------------------

    def export_now(self) -> None:
        if self.files is None or self._key != self.ctl.key():
            self._changed()
            return
        if not self.values()[1]:
            self.state.setText("저장 위치를 정하세요.")
            return
        if not self._settled():
            return
        if any(i.lost for i in self.issues):
            choice, issue = LW.ask(self.issues, self.format.currentData() != "lrc", 0.0, self)
            if choice == LW.JUMP and issue is not None:
                self.ctl.jump(issue.start, list(issue.note_ids))
            if choice in (LW.CANCEL, LW.JUMP):
                self.state.setText("저장하지 않았습니다. 가사 연결을 고치면 미리보기를 다시 만듭니다.")
                return
            if choice == LW.NO_LYRICS:  # 가사를 뺀 파일을 새로 만들어 보여 준 뒤 그것을 저장한다
                self.lyrics.setChecked(False)
                self._then_save = self._lyrics_off_once = True
                return
        self._write()

    def _settled(self) -> bool:
        """음표를 잃는 자리가 모두 풀렸는가. 남았으면 묻는다."""
        left = G.pending(self.files, self._consent)
        if not left:
            return True
        choice, b = GW.ask(left, 0.0, "", self)
        if choice == GW.JUMP and b is not None:
            self.ctl.jump(b.start, list(b.note_ids))
        if choice != GW.ACCEPT or not all(x.fixable for x in left):
            self.state.setText("저장하지 않았습니다. 음표를 고치면 미리보기를 다시 만듭니다.")
            return False
        if self.format.currentData() == "midi" and not self._trim:  # 줄인 파일을 만들어 보여 준 뒤 그것을 저장한다
            self._trim, self._shown, self._then_save = True, G.agreed_cuts(left), True
            self.files = None
            self.save.setEnabled(False)
            self.state.setText("동의한 만큼 줄인 파일을 만드는 중…")
            self.rebuild()
            return False
        self._consent = G.consent(self.files, G.agreed_cuts(left))
        return self._consent is not None

    def _write(self) -> None:
        kind, path, _opts = self.values()
        files, given = self.files, self._consent
        without = not self.lyrics.isChecked()
        have = [p for f in files if os.path.exists(p := sibling(path, f.path))]
        if have:
            ans = QMessageBox.question(self, "덮어쓰기", f"{', '.join(os.path.basename(p) for p in have)}이(가) 이미 있습니다. 덮어쓸까요?")
            if ans != QMessageBox.StandardButton.Yes:
                self.state.setText("저장하지 않았습니다.")
                return
        self.save.setEnabled(False)
        # 저장이 끝나기 전에 창이나 프로젝트를 닫을 수 있으므로 필요한 것은 지금 읽어 둔다
        w, folder, s = self.ctl.w, self.ctl.w.session.folder, self.settings()
        once = self._lyrics_off_once  # 이번 파일에만 가사를 뺐다: 설정에는 남기지 않고 되돌린다
        h = w.runner.submit("채보·가사 내보내기", lambda _p, _t: write_single(files, path, given))

        def done(rep) -> None:
            self.saved = path
            self.ctl.last_report = rep
            w.statusBar().showMessage(f"{rep.format} 내보냄: {os.path.basename(path)}", 8000)
            problem = self.ctl.store.save_project(P.SINGLE, P.replace(s, lyrics=True) if once else s) if w.session.folder is folder else ""
            if not self._open:
                return
            self.state.setText(f"저장했습니다: {path}" + (" (가사 없이)" if without and kind != "lrc" else "") + (f"\n{problem}" if problem else ""))
            self.save.setEnabled(self.files is not None)
            trimmed, self._consent = self._trim, None  # 동의는 방금 저장한 한 번에만 쓴다
            if once or trimmed:
                text = self.state.text()
                if once:
                    self.lyrics.setChecked(True)
                else:
                    self._changed()
                self.state.setText(text)

        def failed(msg, _d) -> None:
            if not self._open:
                w._show_error("내보내기 실패", msg)
                return
            self.state.setText(f"저장하지 못했습니다: {msg}")
            self.save.setEnabled(self.files is not None)

        h.finished.connect(done)
        h.failed.connect(failed)

    def done(self, code: int) -> None:
        self._open = False
        self._seq += 1
        if self._timer is not None:
            self._timer.stop()
            self._watch.stop()
        if self._handle is not None:
            self._handle.cancel()
        super().done(code)


class ExportController(QObject):
    def __init__(self, window) -> None:
        super().__init__(window)
        self.w = window
        self.act = QAction("보컬 채보·가사 내보내기 (메인 보컬 한 성부)…", window)
        self.act.setToolTip("USTX·UFData·MIDI·MusicXML·JSON·CSV·LRC. 화음 성부는 들어가지 않습니다")
        self.act.triggered.connect(self.dialog)
        self.act_vox = QAction("VOX Factory 악보·WAV 다듬기 (실험)…", window)
        self.act_vox.setToolTip("VOX Factory에 넣을 악보를 만들고, 받은 노래 WAV를 이 프로젝트의 박자와 음높이에 맞춥니다")
        self.act_vox.triggered.connect(self.vox_dialog)
        self.vox: VoxWavDialog | None = None
        self.act_dry = QAction("보컬 리버브 제거 (실험)…", window)
        self.act_dry.setToolTip("분리한 보컬에서 울림을 지운 WAV를 따로 저장합니다. 모델 파일은 직접 받아서 고릅니다")
        self.act_dry.triggered.connect(self.dry_dialog)
        self.dry: DereverbDialog | None = None
        self.dry_files: dict[str, str] = {}  # 프로젝트 폴더 → 이번 실행에서 마지막으로 만든 파일
        self.last_report = None
        self.store = ExportSettingsStore(window)
        self.dlg: DataExportDialog | None = None
        self.dialog_folder = None

    def selection_span(self):
        ids = self.w.view.roll.selected_ids()
        notes = [self.w.doc.score.get(i) for i in ids if i in self.w.doc.score]
        return (min(n.start for n in notes), max(n.end for n in notes) + 1e-6) if notes else None

    def range_notes(self) -> dict:
        """음표 출처별 (음높이, 길이): 내보내기 창의 곡 음역이 실제로 내보낼 음표를 기준으로 하게."""
        p = self.w.doc.project
        out = {"user": [(n.pitch, n.end - n.start) for n in self.w.doc.score.notes()]}
        if p.analysis is not None:
            out["auto"] = [(n.pitch, n.end - n.start) for n in p.analysis.notes]
        if p.reference is not None:
            out["reference"] = [(n.pitch, b - a) for n, a, b in p.reference.aligned_notes()]
        return out

    def key(self) -> tuple:
        """내보내기 결과를 정하는 프로젝트 상태. 하나라도 달라지면 미리보기를 다시 만든다."""
        res = self.w.precision.acoustics.res
        m = res.meta.get("vibrato") if res is not None else None
        return id(self.w.doc.project), self.w.doc.revision, id(res), m.status if m is not None else ""

    def vibratos(self) -> tuple:
        """음향 분석이 잰 메인 보컬의 비브라토."""
        return VB.from_acoustics(self.w.precision.acoustics.res)

    def inputs(self) -> tuple:
        """작업 스레드에 넘길 사본: (프로젝트, 이름, 음절 길이, 멜리스마)."""
        w = self.w
        return (S.snapshot(w.doc.project, w.protect.main_spans()), w.session.folder.name if w.session.folder else "SONATLAS",
                dict(getattr(w.vocal, "durations", {}) or {}), dict(getattr(w.vocal, "groups", {}) or {}))

    def jump(self, t: float, ids: list[str]) -> None:
        """메인 보컬 피아노 롤의 그 자리로. 음표 id를 알면 고른다."""
        w = self.w
        if w.harmony.active:
            w.harmony.set_active(False)
        w.reveal_time(t)
        known = [i for i in ids if i in w.doc.score]
        if known:
            w.view.roll.select_ids(known)

    def dialog(self) -> None:
        w = self.w
        folder = w.session.folder
        if folder is None:
            w.statusBar().showMessage("프로젝트를 먼저 여세요.", 4000)
            return
        if self.dlg is not None:
            self.dlg.raise_()
            self.dlg.activateWindow()
            return
        folder.paths.exports.mkdir(parents=True, exist_ok=True)
        self.dialog_folder = folder
        dlg = self.dlg = DataExportDialog(str(folder.paths.exports), w.doc.project.reference is not None,
                                          w.player.loop_region, self.selection_span(), w,
                                          notes_for_range=self.range_notes(),
                                          has_harmony=w.doc.project.harmony is not None and bool(w.doc.project.harmony.regions), ctl=self)
        dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dlg.finished.connect(lambda _c: setattr(self, "dlg", None))
        dlg.show()

    def vox_dialog(self) -> None:
        w = self.w
        folder = w.session.folder
        if folder is None:
            w.statusBar().showMessage("프로젝트를 먼저 여세요.", 4000)
            return
        if self.vox is not None:
            self.vox.raise_()
            self.vox.activateWindow()
            return
        folder.paths.exports.mkdir(parents=True, exist_ok=True)
        dlg = self.vox = VoxWavDialog(self, str(folder.paths.exports), w)
        dlg.finished.connect(lambda _c: setattr(self, "vox", None))
        dlg.show()

    def dry_dialog(self) -> None:
        w = self.w
        folder = w.session.folder
        if folder is None:
            w.statusBar().showMessage("프로젝트를 먼저 여세요.", 4000)
            return
        if self.dry is not None:
            self.dry.raise_()
            self.dry.activateWindow()
            return
        folder.paths.exports.mkdir(parents=True, exist_ok=True)
        dlg = self.dry = DereverbDialog(self, str(folder.paths.exports), self.dry_files.get(str(folder.root), ""), w)
        dlg.finished.connect(lambda _c: setattr(self, "dry", None))
        dlg.show()

    def close_dialog(self) -> None:
        for d in (self.dlg, self.vox):
            if d is not None:
                d.reject()
        if self.dry is not None:
            self.dry.shut()

    def export(self, kind: str, path: str, opts: ExportOptions):
        """창 없이 바로 만들어 저장한다."""
        w = self.w
        project, name, durations, groups = self.inputs()
        handle = w.runner.submit("채보·가사 내보내기", lambda _p, _t: write_single(S.build(kind, project, opts, name, durations, groups), path))

        def done(rep) -> None:
            self.last_report = rep
            w.statusBar().showMessage(f"{rep.format} 내보냄: {os.path.basename(path)}", 8000)
            QMessageBox.information(w, "내보내기 완료", rep.summary())

        handle.finished.connect(done)
        handle.failed.connect(lambda msg, _d: w._show_error("내보내기 실패", msg))
        return handle
