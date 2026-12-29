"""우측 속성·분석 설정 패널 (명세 6.5).

- 선택 음표: 음 이름·MIDI·주파수(음표 기준 / 실제 곡선 중앙값)·시작·끝·길이·박 위치·신뢰도·상태·비브라토
- 분석 설정: 민감도 프리셋, 최소 음표 길이, 음높이 변화 기준, 음역, 보컬 분리, 처리 장치, 캐시 사용
- 실행 버튼: 보컬 분석 실행, 음표만 다시 검출, 보컬 분리 다시 실행 / 캐시 크기·비우기 / GPU 확인
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from amp.app import theme
from amp.app.widgets.fold import Fold
from amp.core.model import Note, Project
from amp.core.pitch import midi_to_hz, note_name
from amp.engine.settings import (
    DEVICE_LABELS,
    DEVICES,
    SENSITIVITIES,
    SENSITIVITY_LABELS,
    SEPARATION_LABELS,
    SEPARATIONS,
    AnalysisSettings,
)

STATUS_TEXT = {"original": "자동 분석 (원본 그대로)", "modified": "자동 분석 후 수정", "user": "사용자 추가"}


def _mono_label() -> QLabel:
    lab = QLabel("—")
    lab.setFont(theme.mono_font())
    lab.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return lab


CHANGE_WARN_SEMITONES = 3.0  # 이보다 큰 '음높이 변화 기준'은 경고 (음계 한 칸·두 칸 변화가 나뉘지 않는다)

class NoteInfo(QGroupBox):
    FIELDS = (("name", "음계"), ("midi", "MIDI"), ("freq", "주파수"), ("measured", "실제 피치"), ("start", "시작"),
              ("end", "종료"), ("length", "길이"), ("beat", "박 위치"), ("conf", "신뢰도"), ("status", "구분"),
              ("vibrato", "비브라토"))

    def __init__(self, parent=None) -> None:
        super().__init__("선택 음표", parent)
        form = QFormLayout(self)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        self.values: dict[str, QLabel] = {}
        for key, label in self.FIELDS:
            v = _mono_label() if key not in ("status",) else QLabel("—")
            self.values[key] = v
            form.addRow(label, v)
        self.show_notes([], None)

    def show_notes(self, notes: list[Note], project: Project | None) -> None:
        v = self.values
        if not notes:
            for lab in v.values():
                lab.setText("—")
            v["status"].setText("음표를 선택하세요")
            return
        if len(notes) > 1:
            for lab in v.values():
                lab.setText("—")
            start = min(n.start for n in notes)
            end = max(n.end for n in notes)
            v["start"].setText(f"{start:.3f} s")
            v["end"].setText(f"{end:.3f} s")
            v["length"].setText(f"{(end - start) * 1000:.0f} ms")
            v["status"].setText(f"음표 {len(notes)}개 선택")
            return
        n = notes[0]
        v["name"].setText(note_name(n.pitch) + ("  (장식음)" if n.ornament else ""))
        v["midi"].setText(str(n.pitch))
        v["freq"].setText(f"{float(midi_to_hz(n.pitch)):.2f} Hz")
        v["measured"].setText(self._measured(n, project))
        v["start"].setText(f"{n.start:.3f} s")
        v["end"].setText(f"{n.end:.3f} s")
        v["length"].setText(f"{n.duration * 1000:.0f} ms")
        if project is not None:
            bar, beat = project.score.tempo.bar_beat(n.start)
            v["beat"].setText(f"{bar}마디 {beat:.2f}박")
            v["status"].setText(STATUS_TEXT.get(project.note_status(n), ""))
        v["conf"].setText(f"{n.confidence:.2f}" if n.confidence is not None else "—")
        v["vibrato"].setText(f"{n.vibrato.rate_hz:.1f} Hz ±{n.vibrato.extent_cents:.0f}c" if n.vibrato else "없음")

    @staticmethod
    def _measured(n: Note, project: Project | None) -> str:
        curve = project.analysis.pitch_curve if project and project.analysis else None
        if curve is None:
            return "곡선 없음"
        i0, i1 = curve.frame_range(n.start, n.end)
        f = curve.f0_hz[i0:i1]
        f = f[np.isfinite(f)]
        if f.size == 0:
            return "무성"
        hz = float(np.median(f))
        cents = 1200 * np.log2(hz / float(midi_to_hz(n.pitch)))
        return f"{hz:.2f} Hz ({cents:+.0f}c)"


def _file_name(path: str) -> str:
    """경로의 파일 이름 (\\, / 모두 구분자로 본다)."""
    return path.replace("\\", "/").rsplit("/", 1)[-1] if path else ""


class AnalysisPanel(QGroupBox):
    runRequested = Signal()
    redetectRequested = Signal()
    reseparateRequested = Signal()
    clearCacheRequested = Signal()
    probeRequested = Signal()
    noVocalEditRequested = Signal()
    pitchRegionsEditRequested = Signal()  # v0.6.1: 피치 다시 찾기 구간
    modelFilesRequested = Signal()
    settingsChanged = Signal(object)  # AnalysisSettings

    def __init__(self, parent=None) -> None:
        super().__init__("분석 설정", parent)
        self._updating = False
        self._no_vocal: tuple = ()  # 보컬 없는 구간 (프로젝트별). 패널에는 개수만 보이고 편집은 대화상자에서
        self.sensitivity = QComboBox()
        for s in SENSITIVITIES:
            self.sensitivity.addItem(SENSITIVITY_LABELS[s], s)
        self.min_note = QSpinBox()
        self.min_note.setRange(20, 2000)
        self.min_note.setSuffix(" ms")
        self.change = QDoubleSpinBox()
        self.change.setRange(0.3, 12.0)
        self.change.setSingleStep(0.1)
        self.change.setDecimals(1)
        self.change.setSuffix(" 반음")
        self.change.setToolTip("음높이가 이만큼 이상 바뀌어 잠시 유지되면 새 음표로 나눕니다. 보통 1반음(정밀 0.8).\n"
                               "값을 키우면 음이 바뀌어도 나뉘지 않아 여러 음이 한 음표로 합쳐집니다.\n"
                               "음표가 너무 잘게 나뉘면 이 값 대신 민감도나 최소 음표 길이를 바꾸세요.")
        self.change_warn = QLabel("")
        self.change_warn.setWordWrap(True)
        self.change_warn.setProperty("role", "warning")
        self.change_warn.setVisible(False)
        self.low = self._note_combo()
        self.high = self._note_combo()
        self.separation = QComboBox()
        for s in SEPARATIONS:
            self.separation.addItem(SEPARATION_LABELS[s], s)
        self.separation.setToolTip("다른 프로그램의 분리 결과를 가져왔으면(분석 > 외부 분리 결과 가져오기) 이 설정과 관계없이 "
                                   "그 결과를 씁니다. '분리 다시 실행'을 누르면 여기서 고른 방식으로 다시 분리합니다.")
        self.model_file_info = QLabel("")
        self.model_file_info.setWordWrap(True)
        self.model_file_btn = QPushButton("모델 파일…")
        self.model_file_btn.setToolTip("Mel-Band RoFormer 체크포인트(.ckpt)와, 있으면 함께 받은 설정(.yaml)을 고릅니다. "
                                       "SONATLAS는 모델을 내려받거나 포함하지 않습니다.")
        self._model_files: dict = {}
        self.device = QComboBox()
        for d in DEVICES:
            self.device.addItem(DEVICE_LABELS[d], d)
        self.use_cache = QCheckBox("이전 분석 캐시 재사용")
        self.merge_approach = QCheckBox("음 시작의 끌어올림을 한 음으로 합치기")
        self.merge_approach.setToolTip(
            "목표 음보다 1~2반음 아래에서 미끄러져 올라가며 시작한 짧은 구간을 따로 음표로 만들지 않고 목표 음에 합칩니다.\n"
            "재발음이 있거나 한 높이에 0.12초 넘게 머문 음은 합치지 않습니다. 피치 곡선은 바뀌지 않습니다.\n"
            "끄면 STEP 3까지와 같은 음표가 나옵니다. 바꾼 뒤 '음표만 다시 검출'로 비교할 수 있습니다.")
        self.device_info = QLabel("GPU 상태를 확인하지 않았습니다.")
        self.device_info.setProperty("role", "secondary")
        self.device_info.setWordWrap(True)
        self.probe = QPushButton("GPU 확인")
        self.cache_info = QLabel("캐시 —")
        self.cache_info.setProperty("role", "secondary")
        self.clear_cache = QPushButton("캐시 비우기")
        self.no_vocal_info = QLabel("없음")
        self.no_vocal_info.setProperty("role", "secondary")
        self.no_vocal_edit = QPushButton("편집…")
        self.no_vocal_edit.setToolTip("보컬이 없는 구간(전주·간주 등)을 지정하면 그 구간에서는 음표를 만들지 않습니다.")
        self.pitch_regions_info = QLabel("없음")
        self.pitch_regions_info.setProperty("role", "secondary")
        self.pitch_regions_edit = QPushButton("편집…")
        self.pitch_regions_edit.setToolTip("여러 목소리·악기가 겹쳐 음표가 빠지는 구간을 목소리 음역(남성·여성)을 정해 다시 찾습니다.")
        self._pitch_regions: tuple = ()
        self.mute_no_vocal = QCheckBox("보컬 트랙에서도 비우기 (재생·내보내기)")
        self.mute_no_vocal.setChecked(True)
        self.mute_no_vocal.setToolTip("보컬 없는 구간에서 보컬 트랙을 무음으로 만들고, 뺀 소리는 반주 트랙에 더합니다"
                                      "(보컬 + 반주 = 원래 합). 경계는 0.02초 페이드. 분리 결과 파일(stems/)은 바꾸지 않습니다.")
        self.run = QPushButton("보컬 분석 실행")
        self.run.setProperty("primary", True)
        self.redetect = QPushButton("음표만 다시 검출")
        self.reseparate = QPushButton("분리 다시 실행")
        self.redetect.setToolTip("보컬 분리·피치 추출 결과를 그대로 쓰고 음표 검출만 다시 합니다.")
        self.reseparate.setToolTip("기존 분리 결과를 쓰지 않고 '보컬 분리'에서 고른 방식으로 다시 분리합니다.")

        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        form.addRow("음표 분리 민감도", self.sensitivity)
        form.addRow("", self.change_warn)
        rng = QHBoxLayout()
        rng.addWidget(self.low)
        rng.addWidget(QLabel("~"))
        rng.addWidget(self.high)
        form.addRow("보컬 분리", self.separation)
        mf = QHBoxLayout()
        mf.addWidget(self.model_file_info, 1)
        mf.addWidget(self.model_file_btn)
        self._model_row = QWidget()
        self._model_row.setLayout(mf)
        mf.setContentsMargins(0, 0, 0, 0)
        form.addRow("", self._model_row)
        # v0.9.0: 자주 바꾸지 않는 것은 접어 둔다. 값과 이름은 그대로이고, 접혀 있어도 처음 값과 다른 수를 제목에 적는다
        self.advanced = Fold("고급 설정", "음표 길이, 음역, 처리 장치, 보컬 없는 구간, 캐시")
        more = QFormLayout()
        more.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        more.addRow("최소 음표 길이", self.min_note)
        more.addRow("음높이 변화 기준", self.change)
        more.addRow("분석 음역", rng)
        more.addRow("처리 장치", self.device)
        nv = QHBoxLayout()
        nv.addWidget(self.no_vocal_info, 1)
        nv.addWidget(self.no_vocal_edit)
        more.addRow("보컬 없는 구간", nv)
        more.addRow("", self.mute_no_vocal)
        pr = QHBoxLayout()
        pr.addWidget(self.pitch_regions_info, 1)
        pr.addWidget(self.pitch_regions_edit)
        more.addRow("피치 다시 찾기", pr)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        extra = self.advanced.body
        extra.addLayout(more)
        extra.addWidget(self.merge_approach)
        extra.addWidget(self.use_cache)
        dev = QHBoxLayout()
        dev.addWidget(self.device_info, 1)
        dev.addWidget(self.probe)
        extra.addLayout(dev)
        cache = QHBoxLayout()
        cache.addWidget(self.cache_info, 1)
        cache.addWidget(self.clear_cache)
        extra.addLayout(cache)
        lay.addWidget(self.advanced)
        lay.addWidget(self.run)
        row = QHBoxLayout()
        row.addWidget(self.redetect)
        row.addWidget(self.reseparate)
        lay.addLayout(row)

        self.sensitivity.currentIndexChanged.connect(self._on_preset)
        for w in (self.min_note, self.change):
            w.valueChanged.connect(self._emit)
        for w in (self.low, self.high, self.separation, self.device):
            w.currentIndexChanged.connect(self._emit)
        self.use_cache.toggled.connect(self._emit)
        self.merge_approach.toggled.connect(self._emit)
        self.mute_no_vocal.toggled.connect(self._emit)
        self.run.clicked.connect(self.runRequested)
        self.redetect.clicked.connect(self.redetectRequested)
        self.reseparate.clicked.connect(self.reseparateRequested)
        self.clear_cache.clicked.connect(self.clearCacheRequested)
        self.probe.clicked.connect(self.probeRequested)
        self.no_vocal_edit.clicked.connect(self.noVocalEditRequested)
        self.pitch_regions_edit.clicked.connect(self.pitchRegionsEditRequested)
        self.model_file_btn.clicked.connect(self.modelFilesRequested)
        self.separation.currentIndexChanged.connect(self._update_model_row)
        for combo in (self.sensitivity, self.low, self.high, self.separation, self.device):
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(6)
        self.set_settings(AnalysisSettings())
        self.set_model_files({})

    @staticmethod
    def _note_combo() -> QComboBox:
        c = QComboBox()
        for m in range(24, 97):
            c.addItem(f"{note_name(m)} ({m})", m)
        return c

    def _on_preset(self) -> None:
        if self._updating:
            return
        s = AnalysisSettings.for_sensitivity(self.sensitivity.currentData(), self.settings())
        self.set_settings(s)
        self.settingsChanged.emit(s)

    def _update_change_warning(self) -> None:
        v = self.change.value()
        big = v > CHANGE_WARN_SEMITONES
        self.change_warn.setText(f"{v:.1f}반음이면 그보다 작은 음 변화는 재발음이 없는 한 한 음표로 합쳐집니다. "
                                 "보통 1반음(정밀 0.8)을 씁니다." if big else "")
        self.change_warn.setVisible(big)

    def _emit(self, *_args) -> None:
        self._update_change_warning()
        self._mark_advanced()
        if not self._updating:
            try:
                self.settingsChanged.emit(self.settings())
            except Exception:  # noqa: BLE001 - 잘못된 음역 조합은 저장하지 않는다
                pass

    def settings(self) -> AnalysisSettings:
        low, high = self.low.currentData(), self.high.currentData()
        if low >= high:
            high = low + 1
        return AnalysisSettings(
            sensitivity=self.sensitivity.currentData(), min_note_ms=float(self.min_note.value()),
            pitch_change_semitones=float(self.change.value()), pitch_low=int(low), pitch_high=int(high),
            device=self.device.currentData(), use_cache=self.use_cache.isChecked(),
            separation=self.separation.currentData(), no_vocal_ranges=self._no_vocal,
            merge_approach=self.merge_approach.isChecked(), mute_no_vocal=self.mute_no_vocal.isChecked(),
            pitch_regions=self._pitch_regions,
        )

    def set_settings(self, s: AnalysisSettings) -> None:
        self._updating = True
        try:
            self.sensitivity.setCurrentIndex(max(0, self.sensitivity.findData(s.sensitivity)))
            self.min_note.setValue(int(s.min_note_ms))
            self.change.setValue(s.pitch_change_semitones)
            self._update_change_warning()
            self.low.setCurrentIndex(max(0, self.low.findData(s.pitch_low)))
            self.high.setCurrentIndex(max(0, self.high.findData(s.pitch_high)))
            self.separation.setCurrentIndex(max(0, self.separation.findData(s.separation)))
            self.device.setCurrentIndex(max(0, self.device.findData(s.device)))
            self.use_cache.setChecked(s.use_cache)
            self.merge_approach.setChecked(s.merge_approach)
            self.mute_no_vocal.setChecked(s.mute_no_vocal)
            self._set_no_vocal(s.no_vocal_ranges)
            self._set_pitch_regions(s.pitch_regions)
        finally:
            self._updating = False
        self._mark_advanced()

    def _mark_advanced(self) -> None:
        """접힌 곳에 처음 값과 다른 설정이 있으면 제목에 적는다. 모르는 사이에 결과가 달라지지 않게 한다."""
        try:
            now = self.settings()
        except Exception:  # noqa: BLE001 - 고치는 중의 잘못된 조합
            return
        base = AnalysisSettings.for_sensitivity(now.sensitivity)
        keys = ("min_note_ms", "pitch_change_semitones", "pitch_low", "pitch_high", "device", "use_cache", "no_vocal_ranges", "merge_approach", "mute_no_vocal", "pitch_regions")
        n = sum(getattr(now, k) != getattr(base, k) for k in keys)
        self.advanced.set_mark(f"처음 값과 다른 것 {n}개" if n else "")

    def set_model_files(self, files: dict, status: str = "") -> None:
        """RoFormer 모델 파일 표시. status: 확인 결과 문구(없으면 파일 이름만)."""
        self._model_files = dict(files or {})
        ckpt = self._model_files.get("checkpoint", "")
        if ckpt:
            name = _file_name(ckpt)
            cfg = _file_name(self._model_files.get("config", "")) or "설정: 기본값"
            self.model_file_info.setText(f"{name} · {cfg}" + (f"\n{status}" if status else ""))
            self.model_file_info.setProperty("role", "warning" if status.startswith("⚠") else "secondary")
        else:
            self.model_file_info.setText("모델 파일을 고르지 않았습니다")
            self.model_file_info.setProperty("role", "warning")
        self.model_file_info.setToolTip(ckpt)
        self.model_file_info.style().unpolish(self.model_file_info)
        self.model_file_info.style().polish(self.model_file_info)
        self._update_model_row()

    def _update_model_row(self, *_args) -> None:
        self._model_row.setVisible(self.separation.currentData() == "mel_roformer")

    def _set_no_vocal(self, ranges) -> None:
        self._no_vocal = tuple(ranges)
        total = sum(b - a for a, b in self._no_vocal)
        self.no_vocal_info.setText(f"{len(self._no_vocal)}개 · 합계 {total:.1f}초" if self._no_vocal else "없음")

    def _set_pitch_regions(self, regions) -> None:
        self._pitch_regions = tuple(tuple(r) for r in regions)
        total = sum(r[1] - r[0] for r in self._pitch_regions)
        self.pitch_regions_info.setText(f"{len(self._pitch_regions)}개 · 합계 {total:.1f}초" if self._pitch_regions else "없음")

    def set_pitch_regions(self, regions) -> None:
        """v0.6.1: 피치 다시 찾기 구간을 바꾸고 settingsChanged를 보낸다."""
        self._set_pitch_regions(regions)
        self._emit()

    def set_lite(self, on: bool, separation_installed: bool = True) -> None:
        """가벼운 모드: RoFormer·GPU 확인을 숨기고 처리 장치는 CPU로. 분리가 설치되지 않았으면 그렇게 표시한다."""
        i = self.separation.findData("mel_roformer")
        if on and i >= 0:
            self.separation.removeItem(i)
        j = self.separation.findData("htdemucs")
        if on and j >= 0 and not separation_installed:
            self.separation.setItemText(j, "Demucs htdemucs (설치 안 됨: 이미 분리한 결과만 사용)")
        self.probe.setVisible(not on)
        self.reseparate.setVisible(not on or separation_installed)
        if on:
            k = self.device.findData("cpu")
            if k >= 0:
                self.device.setCurrentIndex(k)
        self._update_model_row()

    def set_no_vocal_ranges(self, ranges) -> None:
        """구간을 바꾸고 settingsChanged를 보낸다."""
        self._set_no_vocal(ranges)
        self._emit()

    def set_cache_size(self, nbytes: int | None) -> None:
        self.cache_info.setText("캐시 —" if nbytes is None else f"캐시 {nbytes / 1e6:.1f} MB")


class Inspector(QScrollArea):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setMinimumWidth(370)
        inner = QWidget()
        inner.setObjectName("panel")
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(10, 10, 10, 10)
        self.note_info = NoteInfo()
        self.analysis = AnalysisPanel()
        lay.addWidget(self.note_info)
        lay.addWidget(self.analysis)
        lay.addStretch(1)
        self.setWidget(inner)
