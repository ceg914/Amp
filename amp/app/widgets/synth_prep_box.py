"""음표 정리 설정 묶음 (v0.7.4.1, 보호·근거 설정은 v0.7.4.2). 메인 보컬 창과 화음 성부 창이 같은 설정·설명·기본값을 쓰게 한다.

창의 구역에 맞춰 위젯을 셋으로 나눈다: 이 상자(음표 전처리), ``protect_box``(호흡·쉼표 보호), ``syllable_box``(음절 처리).
``method`` 는 프리셋 구역에 둔다.
"""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QCheckBox, QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QSpinBox, QToolButton, QVBoxLayout, QWidget

from amp.export import synth_prep as SP
from amp.export.synth_prep import GRID_CHOICES, SynthPrep

PREP_FORMATS = ("midi", "ufdata")  # 기존 방식이 정리하는 형식
GUIDED_FORMATS = ("midi", "ufdata", "ustx", "musicxml")  # 새 방식이 정리하는 형식


def _combo(items) -> QComboBox:
    c = QComboBox()
    for v, label in items:
        c.addItem(label, v)
    return c


def _ms(hi: int, step: int, value: float, suffix: str, tip: str) -> QSpinBox:
    s = QSpinBox()
    s.setRange(0, hi)
    s.setSingleStep(step)
    s.setValue(round(value * 1000))
    s.setSuffix(suffix)
    s.setToolTip(tip)
    return s


class SynthPrepBox(QGroupBox):
    changed = Signal()

    def __init__(self, title: str, on: bool, parent=None) -> None:
        super().__init__(title, parent)
        self.setCheckable(True)
        self.setChecked(on)
        self.setToolTip("내보내는 복사본만 정리합니다. 프로젝트 음표는 바뀌지 않습니다.")
        d = SynthPrep()
        self.method = _combo(SP.METHOD_LABELS.items())
        self.method.setToolTip("기존 방식은 빈틈의 길이만 보고 잇습니다. 새 방식은 음절·발성·호흡을 보고 잇고, 고친 음표와 보호 구간을 지킵니다.")
        f = self.form = QFormLayout(self)
        self.gap = _ms(1000, 50, d.legato_gap_s, " ms 이하", "음표 사이 빈틈이 이 길이 이하면 앞 음표 끝을 다음 음표 시작까지 늘여 붙입니다. 0 = 메우지 않음.")
        self.other = _ms(1000, 10, d.other_gap_s, " ms 이하", "다른 음절 사이의 빈틈은 이 길이 이하이고 소리가 이어질 때만 메웁니다. 0 = 메우지 않음.")
        self.link = _combo(SP.LINK_LABELS.items())
        self.link.setToolTip("빈틈을 이을지 정하는 근거. 소리가 이어지는지는 이 성부의 피치 곡선으로 봅니다.")
        self.minimum = _ms(300, 10, d.min_note_s, " ms 미만", "가사가 없는 이 길이 미만 음표(피치 흔들림 조각)를 이어진 이웃 음표에 합칩니다. "
                           "가사가 있는 음표는 합치지 않습니다. 0 = 합치지 않음.")
        self.grid = _combo(GRID_CHOICES)
        self.grid.setToolTip("음표 시작·끝을 박 격자에 맞춥니다. 프로젝트 템포·첫 박이 곡과 맞지 않으면 음표가 밀립니다.")
        self.bars = QCheckBox("곡의 첫 박을 마디선에 맞추기")
        self.bars.setToolTip("끄면 음원 0초가 0틱(마디 1 시작)입니다. 켜면 음표가 박 격자에 맞게 보이고, "
                             "음원 0초 위치는 내보낸 뒤 알려 드립니다.")
        self.keep = QCheckBox("직접 고친 음표는 합치지 않기")
        self.keep.setToolTip("피아노 롤에서 넣거나 고친 음표는 짧아도 이웃에 합치지 않고 시작과 높이를 그대로 둡니다. "
                             "빈틈을 메우느라 끝이 늘어날 수는 있습니다. 자동 분석 결과가 없는 프로젝트에서는 쓰지 않습니다.")
        self.level = _combo(SP.LEVEL_LABELS.items())
        self.level.setToolTip("피아노 롤에서 넣거나 고친 음표를 어디까지 지킬지 정합니다. 지키느라 하지 못한 정리는 변경 내역에 남습니다.")
        self.flex = _ms(500, 10, d.flex_extend_s, " ms까지", "Flexible에서 고친 음표의 끝을 늘일 수 있는 길이.")
        self.fit = QCheckBox("음표 시작을 음절 시작에 맞추기 (실험)")
        self.fit.setToolTip("정렬된 음절이 음표보다 20~120ms 먼저 시작하면 음표 시작을 그만큼 앞당깁니다. 자음과 모음의 경계를 찾은 것이 아니며, "
                            "실제 곡으로 효과를 확인하지 않은 규칙입니다.")
        f.addRow("빈틈 메우기", self.gap)
        f.addRow("다른 음절 사이", self.other)
        f.addRow("짧은 조각 합치기", self.minimum)
        f.addRow("박 격자 맞춤", self.grid)
        f.addRow("고친 음표 보호", self.level)
        f.addRow("늘일 수 있는 끝", self.flex)
        f.addRow("", self.keep)
        self.more = QToolButton()
        self.more.setCheckable(True)
        self.more.setAutoRaise(True)
        f.addRow(self.more)
        f.addRow("잇는 기준", self.link)
        for c in (self.bars, self.fit):
            f.addRow("", c)

        self.protect_box = QGroupBox("5 · 호흡과 쉼표 보호")
        v = QVBoxLayout(self.protect_box)
        self.confirmed = QCheckBox("확정한 호흡·쉼표·보호 구간 지키기")
        self.confirmed.setToolTip("이 자리에는 음표를 늘이거나 합치거나 격자에 맞춰 넣지 않습니다. 원래 겹쳐 있던 음표는 자르지 않고 알려 드립니다.")
        self.breath = QCheckBox("자동으로 찾은 호흡 후보도 지키기")
        self.phrase = QCheckBox("프레이즈 경계 후보도 지키기")
        self.protect_info = QLabel("")
        self.protect_info.setWordWrap(True)
        self.protect_info.setProperty("role", "secondary")
        for w in (self.confirmed, self.breath, self.phrase, self.protect_info):
            v.addWidget(w)

        self.syllable_box = QWidget()
        v = QVBoxLayout(self.syllable_box)
        v.setContentsMargins(0, 0, 0, 0)
        self.split = QCheckBox("음절마다 음표 나누기 (한 음표에 한 음절)")
        self.split.setToolTip("음절이 둘 이상 붙은 음표('다에')를 음절 시각에서 나눕니다(시각이 없으면 같은 길이로). "
                              "VOX Factory는 남는 음절을 다음 음표에 넣어 그 음표의 가사를 지웁니다.")
        self.split_edited = QCheckBox("고친 음표도 나누기")
        self.split_edited.setToolTip("켜지 않으면 직접 고친 음표는 음절이 여럿이어도 나누지 않고 확인할 것으로 알려 드립니다.")
        self.by_syllable = QCheckBox("정렬된 음절에 맞춰 음표 다시 잡기 (실험)")
        self.by_syllable.setToolTip("음높이가 바뀐 자리에서 잘린 조각을 음절 안에서 모으고, 음절이 바뀌는 자리에서 나눕니다. '가사 시간 맞추기'를 한 음절에만 씁니다. "
                                    "검출한 음표가 없는 음절에는 음을 만들지 않고, 고친 음표와 확정한 호흡·쉼표는 그대로 둡니다. 음절 시각이 틀리면 음표도 따라 틀립니다.")
        v.addWidget(self.split)
        v.addWidget(self.split_edited)
        v.addWidget(self.by_syllable)
        self.join_row = QWidget()
        h = QHBoxLayout(self.join_row)
        h.setContentsMargins(0, 0, 0, 0)
        self.join = _combo(SP.JOIN_LABELS.items())
        self.join.setToolTip("음을 끌어올리거나 떨며 부르면 한 음절이 짧은 음표 여러 개로 쪼개집니다. 그 조각을 같은 음절의 긴 음에 합치고 가사도 그 음에 적습니다.\n"
                             "짧은 조각만: 150ms보다 짧거나, 음절 길이의 1/3이 안 되는 200ms 미만의 음. 음절마다 하나: 이어 부르는 음도 모두 합칩니다.\n"
                             "한 옥타브 이상 뛰는 음, 고친 음표, 멜리스마로 확정한 음절은 그대로 둡니다.")
        h.addWidget(QLabel("한 음절 안의 조각"))
        h.addWidget(self.join, 1)
        v.addWidget(self.join_row)
        self.set_options(d)
        for sig in (self.toggled, self.gap.valueChanged, self.other.valueChanged, self.minimum.valueChanged, self.flex.valueChanged,
                    *(c.currentIndexChanged for c in (self.method, self.link, self.grid, self.level, self.join)),
                    *(c.toggled for c in (self.bars, self.split, self.keep, self.fit, self.confirmed, self.breath, self.phrase, self.split_edited, self.by_syllable))):
            sig.connect(self._on_change)
        self.more.toggled.connect(lambda _on: self._sync())
        self._sync()

    @property
    def guided(self) -> bool:
        return self.method.currentData() == SP.GUIDED

    def formats(self) -> tuple[str, ...]:
        """지금 방식이 정리하는 형식."""
        return GUIDED_FORMATS if self.guided else PREP_FORMATS

    def set_counts(self, confirmed: int, breaths: int, phrases: int) -> None:
        self._counts = (confirmed, breaths, phrases)
        self._sync()

    def _on_change(self, *_a) -> None:
        self._sync()
        self.changed.emit()

    def _sync(self) -> None:
        g, on = self.guided, self.isChecked() and self.isEnabled()
        for w in (self.other, self.level):
            self.form.setRowVisible(w, g)
        more = self.more.isChecked()  # 고급 설정: 접혀 있어도 값은 쓰인다. 기본값과 다르면 단추에 알린다
        self.form.setRowVisible(self.bars, more)
        for w in (self.link, self.fit):
            self.form.setRowVisible(w, g and more)
        d = SynthPrep()
        n = (self.bars.isChecked() != d.align_bars) + (g and self.link.currentData() != d.link) + (g and self.fit.isChecked() != d.fit_syllables)
        self.more.setText(("▾" if more else "▸") + " 고급 설정" + (f" · 기본값과 다른 것 {n}개" if n else ""))
        self.form.setRowVisible(self.keep, not g)
        self.form.setRowVisible(self.flex, g and self.level.currentData() == SP.FLEXIBLE)
        self.form.labelForField(self.gap).setText("같은 음절 사이" if g else "빈틈 메우기")
        self.syllable_box.setEnabled(on)
        self.split_edited.setVisible(g)
        self.by_syllable.setVisible(g)
        self.join_row.setVisible(g)
        for c in (self.split_edited, self.by_syllable):
            c.setEnabled(self.split.isChecked())
        for c in (self.confirmed, self.breath, self.phrase):
            c.setEnabled(g and on)
        c, b, p = getattr(self, "_counts", (0, 0, 0))
        text = f"확정 {c}곳 · 자동 호흡 후보 {b}곳 · 프레이즈 경계 후보 {p}곳"
        if not g:
            text += "\n기존 방식은 보호 구간을 보지 않습니다. 지키려면 '정리 방식'을 바꾸거나 다른 프리셋을 고르세요." if c or b else "\n기존 방식은 보호 구간을 보지 않습니다."
        self.protect_info.setText(text)

    def changeEvent(self, e) -> None:  # noqa: N802
        super().changeEvent(e)
        if e.type() == e.Type.EnabledChange and hasattr(self, "protect_info"):
            self._sync()

    def options(self) -> SynthPrep:
        """켜짐 여부와 상관없이 지금 값."""
        d = SynthPrep(min_note_s=self.minimum.value() / 1000.0, legato_gap_s=self.gap.value() / 1000.0, grid_beats=float(self.grid.currentData()),
                      align_bars=self.bars.isChecked(), split_syllables=self.split.isChecked(), keep_edited=self.keep.isChecked())
        if not self.guided:
            return d  # 새 방식의 항목은 쓰지 않으므로 기본값으로 둔다
        return SP.replace(d, method=SP.GUIDED, edit_level=self.level.currentData(), link=self.link.currentData(), other_gap_s=self.other.value() / 1000.0,
                          flex_extend_s=self.flex.value() / 1000.0, protect_confirmed=self.confirmed.isChecked(), protect_breath=self.breath.isChecked(),
                          protect_phrase=self.phrase.isChecked(), split_edited=self.split_edited.isChecked(), fit_syllables=self.fit.isChecked(),
                          by_syllable=self.by_syllable.isChecked(), join=self.join.currentData())

    def set_options(self, s: SynthPrep) -> None:
        for box, v in ((self.method, s.method), (self.grid, s.grid_beats), (self.level, s.edit_level), (self.link, s.link), (self.join, s.join)):
            box.setCurrentIndex(max(0, box.findData(v)))
        for spin, v in ((self.gap, s.legato_gap_s), (self.other, s.other_gap_s), (self.minimum, s.min_note_s), (self.flex, s.flex_extend_s)):
            spin.setValue(round(v * 1000))
        for c, v in ((self.bars, s.align_bars), (self.split, s.split_syllables), (self.keep, s.keep_edited), (self.fit, s.fit_syllables),
                     (self.confirmed, s.protect_confirmed), (self.breath, s.protect_breath), (self.phrase, s.protect_phrase),
                     (self.split_edited, s.split_edited), (self.by_syllable, s.by_syllable)):
            c.setChecked(v)
