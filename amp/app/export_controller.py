"""채보·가사 내보내기 대화상자와 컨트롤러 (STEP 5): USTX, MIDI, MusicXML, JSON, CSV, LRC.

기존 오디오 내보내기(WAV/MP3)는 그대로 둔다. 사용자가 고친 음표·가사가 기본으로 들어가고(사용자 수정 포함),
자동 분석 원본이나 참조 악보를 고를 수도 있다. 내보낸 뒤 형식상 담지 못한 정보를 알려 준다.
"""

from __future__ import annotations

import os

from PySide6.QtCore import QObject
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from amp.export import formats as F
from amp.export import ufdata as UF
from amp.export import ustx as U
from amp.export.common import ExportOptions, note_range, range_text
from amp.export.synth_prep import GRID_CHOICES, SynthPrep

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
            "VOX Factory는 MIDI 가사를 읽지 않아 모든 음표가 'la'가 됩니다. 가사까지 넣으려면 UFData를 쓰세요.",
    "musicxml": "16분음표 격자로 맞춘 악보(마디·붙임줄·쉼표·가사·멜리스마 이음줄). 실제 시각·피치 곡선은 담지 못합니다.",
    "json": "음표(상태·신뢰도)·가사·발음·분석 정보 전부. 피치를 넣으면 프레임별 피치 곡선 포함.",
    "csv": "음표별 표와 음절별 표(-syllables.csv) 두 파일. Excel에서 한글이 보이도록 UTF-8 BOM.",
    "lrc": "가사 줄 시작 시각. '음절 시각'을 켜면 <mm:ss.xx> 확장 표기.",
}


SYNTH_FORMATS = ("ustx", "ufdata", "midi", "musicxml")  # 조옮김을 쓰는 형식
EXTEND_CHOICES = (("-", "'-' (Synthesizer V·ACE Studio 등)"), ("+", "'+'"), ("", "빈칸"))
EXTEND_DEFAULT = {"ufdata": "-", "midi": ""}  # MIDI 빈칸 = 가사 이벤트를 넣지 않음 (이전 동작)
PREP_FORMATS = ("midi", "ufdata")  # 보컬 합성용 정리를 쓰는 형식


class DataExportDialog(QDialog):
    def __init__(self, export_dir: str, has_reference: bool, region, selection, parent=None,
                 notes_for_range=None) -> None:
        """notes_for_range: 음표 출처(user / auto / reference) → [(음높이, 길이)] 또는 그냥 목록(지금 악보)."""
        super().__init__(parent)
        self.setWindowTitle("채보·가사 내보내기")
        self.setMinimumWidth(560)
        self.export_dir = export_dir
        lay = QVBoxLayout(self)
        form = QFormLayout()
        self.format = QComboBox()
        for k, (label, _e, _f) in FORMATS.items():
            self.format.addItem(label, k)
        self.source = QComboBox()
        self.source.addItem("사용자 수정 포함 (지금 악보)", "user")
        self.source.addItem("자동 분석 원본", "auto")
        if has_reference:
            self.source.addItem("참조 악보 (정렬 위치)", "reference")
        self.range = QComboBox()
        self.range.addItem("전체 곡", None)
        if region is not None:
            self.range.addItem(f"반복 구간 ({region[0]:.2f}~{region[1]:.2f}초)", tuple(region))
        if selection is not None:
            self.range.addItem(f"선택 음표 구간 ({selection[0]:.2f}~{selection[1]:.2f}초)", tuple(selection))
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
        self.prep = QGroupBox("보컬 합성용 정리 (VOX Factory 등)")
        self.prep.setCheckable(True)
        self.prep.setChecked(True)
        self.prep.setToolTip("내보내는 복사본만 정리합니다. 프로젝트 음표는 바뀌지 않습니다.")
        pf = QFormLayout(self.prep)
        self.prep_gap = QSpinBox()
        self.prep_gap.setRange(0, 1000)
        self.prep_gap.setSingleStep(50)
        self.prep_gap.setValue(int(SynthPrep.legato_gap_s * 1000))
        self.prep_gap.setSuffix(" ms 이하")
        self.prep_gap.setToolTip("음표 사이 빈틈이 이 길이 이하면 앞 음표 끝을 다음 음표 시작까지 늘여 붙입니다. 0 = 메우지 않음.")
        self.prep_min = QSpinBox()
        self.prep_min.setRange(0, 300)
        self.prep_min.setSingleStep(10)
        self.prep_min.setValue(int(SynthPrep.min_note_s * 1000))
        self.prep_min.setSuffix(" ms 미만")
        self.prep_min.setToolTip("가사가 없는 이 길이 미만 음표(피치 흔들림 조각)를 이어진 이웃 음표에 합칩니다. "
                                 "가사가 있는 음표는 합치지 않습니다. 0 = 합치지 않음.")
        self.prep_grid = QComboBox()
        for v, label in GRID_CHOICES:
            self.prep_grid.addItem(label, v)
        self.prep_grid.setToolTip("음표 시작·끝을 박 격자에 맞춥니다. 프로젝트 템포·첫 박이 곡과 맞지 않으면 음표가 밀립니다.")
        self.prep_bars = QCheckBox("곡의 첫 박을 마디선에 맞추기")
        self.prep_bars.setChecked(True)
        self.prep_bars.setToolTip("끄면 음원 0초가 0틱(마디 1 시작)입니다. 켜면 음표가 박 격자에 맞게 보이고, "
                                  "음원 0초 위치는 내보낸 뒤 알려 드립니다.")
        pf.addRow("빈틈 메우기", self.prep_gap)
        pf.addRow("짧은 조각 합치기", self.prep_min)
        pf.addRow("박 격자 맞춤", self.prep_grid)
        self.prep_split = QCheckBox("음절마다 음표 나누기 (한 음표에 한 음절)")
        self.prep_split.setChecked(True)
        self.prep_split.setToolTip("음절이 둘 이상 붙은 음표('다에')를 음절 시각에서 나눕니다(시각이 없으면 같은 길이로). "
                                   "VOX Factory는 남는 음절을 다음 음표에 넣어 그 음표의 가사를 지웁니다.")
        pf.addRow("", self.prep_bars)
        pf.addRow("", self.prep_split)
        self.path = QLineEdit()
        browse = QPushButton("찾아보기…")
        browse.clicked.connect(self._browse)
        row = QHBoxLayout()
        row.addWidget(self.path, 1)
        row.addWidget(browse)
        form.addRow("형식", self.format)
        form.addRow("음표", self.source)
        form.addRow("구간", self.range)
        form.addRow("", self.lyrics)
        form.addRow("피치 곡선", self.pitch)
        form.addRow("조옮김", self.transpose)
        form.addRow("곡 음역", self.range_info)
        form.addRow("MIDI 가사 인코딩", self.midi_encoding)
        form.addRow("이어 부르는 음표 가사", self.extend_lyric)
        form.addRow("", self.lrc_words)
        form.addRow("저장 위치", row)
        lay.addLayout(form)
        lay.addWidget(self.prep)
        self.about = QLabel("")
        self.about.setWordWrap(True)
        self.about.setProperty("role", "secondary")
        lay.addWidget(self.about)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setText("내보내기")
        bb.button(QDialogButtonBox.StandardButton.Cancel).setText("취소")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.format.currentIndexChanged.connect(self._on_format)
        self.transpose.valueChanged.connect(self._show_range)
        self.source.currentIndexChanged.connect(self._show_range)
        self._on_format()

    def _show_range(self, *_a) -> None:
        t = self.transpose.value() if self.transpose.isEnabled() else 0
        r = self._ranges.get(self.source.currentData(), self._ranges.get("user"))
        text = range_text(r)
        if t and r is not None:
            text += f"\n조옮김 뒤: {range_text(r, t)}"
        self.range_info.setText(text)

    def _on_format(self, *_a) -> None:
        k = self.format.currentData()
        self.pitch.setEnabled(k in ("ustx", "ufdata", "midi", "json"))
        self.transpose.setEnabled(k in SYNTH_FORMATS)
        self.midi_encoding.setEnabled(k == "midi")
        self.extend_lyric.setEnabled(k in EXTEND_DEFAULT)
        if k in EXTEND_DEFAULT and k != self._last_format:
            self.extend_lyric.setCurrentIndex(max(0, self.extend_lyric.findData(self._extend_choice[k])))
        self._last_format = k
        self.prep.setVisible(k in PREP_FORMATS)
        self._show_range()
        self.lrc_words.setEnabled(k == "lrc")
        self.lyrics.setEnabled(k not in ("lrc",))
        self.about.setText(NOTES_ABOUT[k])
        cur = self.path.text()
        ext = FORMATS[k][1]
        if not cur or os.path.dirname(cur) == self.export_dir:
            self.path.setText(os.path.join(self.export_dir, DEFAULT_NAMES[k] + ext))

    def _remember_extend(self, *_a) -> None:
        k = self.format.currentData()
        if k in self._extend_choice:
            self._extend_choice[k] = self.extend_lyric.currentData()

    def synth_prep(self) -> SynthPrep | None:
        if self.format.currentData() not in PREP_FORMATS or not self.prep.isChecked():
            return None
        return SynthPrep(min_note_s=self.prep_min.value() / 1000.0, legato_gap_s=self.prep_gap.value() / 1000.0,
                         grid_beats=float(self.prep_grid.currentData()), align_bars=self.prep_bars.isChecked(),
                         split_syllables=self.prep_split.isChecked())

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
            extend_lyric=self._extend_choice["ufdata"] if k != "ufdata" else self.extend_lyric.currentData(),
            midi_extend_lyric=self._extend_choice["midi"] if k != "midi" else self.extend_lyric.currentData(),
            synth=self.synth_prep())


class ExportController(QObject):
    def __init__(self, window) -> None:
        super().__init__(window)
        self.w = window
        self.act = QAction("채보·가사 내보내기 (USTX·MIDI·MusicXML·JSON·CSV·LRC)…", window)
        self.act.triggered.connect(self.dialog)
        self.last_report = None

    def selection_span(self):
        ids = self.w.view.roll.selected_ids()
        notes = [self.w.doc.score.get(i) for i in ids if i in self.w.doc.score]
        return (min(n.start for n in notes), max(n.end for n in notes) + 1e-6) if notes else None

    def _range_notes(self) -> dict:
        """음표 출처별 (음높이, 길이): 내보내기 창의 곡 음역이 실제로 내보낼 음표를 기준으로 하게."""
        p = self.w.doc.project
        out = {"user": [(n.pitch, n.end - n.start) for n in self.w.doc.score.notes()]}
        if p.analysis is not None:
            out["auto"] = [(n.pitch, n.end - n.start) for n in p.analysis.notes]
        if p.reference is not None:
            out["reference"] = [(n.pitch, b - a) for n, a, b in p.reference.aligned_notes()]
        return out

    def dialog(self) -> None:
        w = self.w
        folder = w.session.folder
        if folder is None:
            w.statusBar().showMessage("프로젝트를 먼저 여세요.", 4000)
            return
        folder.paths.exports.mkdir(parents=True, exist_ok=True)
        dlg = DataExportDialog(str(folder.paths.exports), w.doc.project.reference is not None,
                               w.player.loop_region, self.selection_span(), w,
                               notes_for_range=self._range_notes())
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        kind, path, opts = dlg.values()
        if not path:
            return
        if os.path.exists(path):
            ans = QMessageBox.question(w, "덮어쓰기", f"{os.path.basename(path)}이(가) 이미 있습니다. 덮어쓸까요?")
            if ans != QMessageBox.StandardButton.Yes:
                return
        self.export(kind, path, opts)

    def export(self, kind: str, path: str, opts: ExportOptions):
        w = self.w
        project = w.doc.project
        name = w.session.folder.name if w.session.folder else "SONATLAS"
        durations = dict(getattr(w.vocal, "durations", {}) or {})
        groups = dict(getattr(w.vocal, "groups", {}) or {})

        def job(progress, token):
            if kind == "ustx":
                return U.export(project, path, opts, name)
            if kind == "ufdata":
                return UF.export(project, path, opts, name)
            if kind == "midi":
                return F.export_midi(project, path, opts)
            if kind == "musicxml":
                return F.export_musicxml(project, path, opts, title=name)
            if kind == "json":
                extra = {"melisma": [r for g in groups.values() if (r := g.melisma_record()) is not None]}
                return F.export_json(project, path, opts, extra)
            if kind == "csv":
                return F.export_csv(project, path, opts, durations, groups)
            return F.export_lrc(project, path, opts, title=name)

        handle = w.runner.submit("채보·가사 내보내기", job)

        def done(rep) -> None:
            self.last_report = rep
            w.statusBar().showMessage(f"{rep.format} 내보냄: {os.path.basename(path)}", 8000)
            QMessageBox.information(w, "내보내기 완료", rep.summary())

        handle.finished.connect(done)
        handle.failed.connect(lambda msg, _d: w._show_error("내보내기 실패", msg))
        return handle
