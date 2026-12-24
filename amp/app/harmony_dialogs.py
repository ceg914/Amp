"""화음 화면의 대화상자 (v0.7.4): 재분석 반영, 성부 합치기, 구간에서 서로 바꾸기. 바뀌는 내용을 먼저 보여 주고 확인을 받는다."""

from __future__ import annotations

from PySide6.QtWidgets import QButtonGroup, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QLabel, QRadioButton, QVBoxLayout

from amp.app import theme
from amp.app.widgets.harmony_panel import hint
from amp.core.errors import EditError
from amp.engine.harmony import edits as E
from amp.engine.harmony import state as ST


def _buttons(dlg: QDialog, ok: str) -> QDialogButtonBox:
    bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    bb.button(QDialogButtonBox.StandardButton.Ok).setText(ok)
    bb.button(QDialogButtonBox.StandardButton.Cancel).setText("취소")
    bb.accepted.connect(dlg.accept)
    bb.rejected.connect(dlg.reject)
    return bb


class ApplyDialog(QDialog):
    """다시 분석한 결과를 어떻게 반영할지. 고른 방식으로 바뀌는 음표 수를 미리 계산해 보여 준다."""

    def __init__(self, region: ST.HarmonyRegion, result, parent=None, default: str = E.PROTECT) -> None:
        super().__init__(parent)
        self.setWindowTitle("분석 결과 반영")
        self.setMinimumWidth(480)
        self.region, self.result = region, result
        lay = QVBoxLayout(self)
        n = sum(len(v.notes) for v in result.voices)
        lay.addWidget(QLabel(f"새 결과: {result.start:.2f}~{result.end:.2f}초, 성부 {len(result.voices)}개, 음표 {n}개"))
        self.group = QButtonGroup(self)
        self.radios = {}
        self.plans = {}
        for mode, label in E.MODE_LABELS.items():
            r = self.radios[mode] = QRadioButton(label)
            self.group.addButton(r)
            lay.addWidget(r)
            r.toggled.connect(lambda on, m=mode: on and self._preview(m))
        self.counts = QLabel("")
        self.counts.setFont(theme.mono_font())
        self.counts.setToolTip("유지: 그대로 두는 음표 · 추가: 빈 자리에 넣는 새 음표 · 교체: 지우는 자동 음표 자리에 넣는 새 음표 · "
                               "제외: 직접 지운 자리, 잠근 성부, 작업본에 없는 성부라 넣지 않는 새 음표 · 충돌: 지킨 음표와 겹쳐 넣지 않는 새 음표 · 지움: 대신할 새 음표 없이 없어지는 음표")
        lay.addWidget(self.counts)
        self.preview = hint("")
        lay.addWidget(self.preview)
        self.consent = QCheckBox("")
        self.consent.hide()
        self.consent.toggled.connect(lambda _on: self._sync_ok())
        lay.addWidget(self.consent)
        lay.addWidget(hint("작업본을 바꾸는 방식은 모두 실행 취소할 수 있습니다. 구간 밖의 음표는 어느 방식에서도 바뀌지 않습니다."))
        self.box = _buttons(self, "반영")
        lay.addWidget(self.box)
        self.radios[default].setChecked(True)

    def _preview(self, mode: str) -> None:
        if mode not in self.plans:
            self.plans[mode] = E.apply_result(self.region, self.result, mode)
        plan = self.plans[mode]
        self.preview.setText(plan.text())
        self.counts.setText("" if mode == E.SEPARATE else " · ".join(f"{k} {n}" for k, n in plan.counts().items()))
        self.counts.setVisible(mode != E.SEPARATE)
        self.consent.setChecked(False)
        self.consent.setText(" ".join(x for x in (
            f"직접 고치거나 확정한 음표 {plan.removed_edited}개를 지웁니다." if plan.removed_edited else "",
            f"직접 지운 자리에 음표 {plan.restored}개를 다시 넣습니다." if plan.restored else "", "확인했습니다.") if x))
        self.consent.setVisible(plan.needs_consent)
        self._sync_ok()

    def _sync_ok(self) -> None:
        self.box.button(QDialogButtonBox.StandardButton.Ok).setEnabled(not self.plans[self.mode].needs_consent or self.consent.isChecked())

    @property
    def mode(self) -> str:
        return next(m for m, r in self.radios.items() if r.isChecked())

    def plan(self) -> E.ApplyPlan:
        return self.plans[self.mode]


class MergeDialog(QDialog):
    def __init__(self, region: ST.HarmonyRegion, target: str, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("성부 합치기")
        self.setMinimumWidth(440)
        self.region = region
        lay = QVBoxLayout(self)
        f = QFormLayout()
        self.target, self.other = QComboBox(), QComboBox()
        for v in region.voices:
            self.target.addItem(v.name, v.voice_id)
            self.other.addItem(v.name, v.voice_id)
        f.addRow("남길 성부", self.target)
        f.addRow("합쳐질 성부", self.other)
        lay.addLayout(f)
        self.preview = hint("")
        lay.addWidget(self.preview)
        self.bb = _buttons(self, "합치기")
        lay.addWidget(self.bb)
        self.target.setCurrentIndex(max(0, self.target.findData(target)))
        self.other.setCurrentIndex(next((i for i in range(self.other.count()) if self.other.itemData(i) != self.target.currentData()), 0))
        self.target.currentIndexChanged.connect(self._preview)
        self.other.currentIndexChanged.connect(self._preview)
        self._preview()

    def _preview(self, *_a) -> None:
        try:
            text, ok = E.merge_preview(self.region, self.target.currentData(), self.other.currentData()).text(), True
        except EditError as e:
            text, ok = str(e), False
        self.preview.setText(text)
        self.bb.button(QDialogButtonBox.StandardButton.Ok).setEnabled(ok)

    def values(self) -> tuple[str, str]:
        return self.target.currentData(), self.other.currentData()


class SwapDialog(QDialog):
    def __init__(self, region: ST.HarmonyRegion, a: str, span: tuple[float, float], parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("구간에서 두 성부 바꾸기")
        self.region = region
        lay = QVBoxLayout(self)
        f = QFormLayout()
        self.a, self.b = QComboBox(), QComboBox()
        for v in region.voices:
            self.a.addItem(v.name, v.voice_id)
            self.b.addItem(v.name, v.voice_id)
        self.start, self.end = QDoubleSpinBox(), QDoubleSpinBox()
        for s, v in ((self.start, span[0]), (self.end, span[1])):
            s.setRange(region.start, region.end)
            s.setDecimals(2)
            s.setSingleStep(0.05)
            s.setSuffix(" s")
            s.setFont(theme.mono_font())
            s.setValue(v)
        f.addRow("성부", self.a)
        f.addRow("성부", self.b)
        f.addRow("시작", self.start)
        f.addRow("끝", self.end)
        lay.addLayout(f)
        self.preview = hint("")
        lay.addWidget(self.preview)
        lay.addWidget(_buttons(self, "바꾸기"))
        self.a.setCurrentIndex(max(0, self.a.findData(a)))
        self.b.setCurrentIndex(next((i for i in range(self.b.count()) if self.b.itemData(i) != self.a.currentData()), 0))
        for w in (self.a, self.b):
            w.currentIndexChanged.connect(self._preview)
        for w in (self.start, self.end):
            w.valueChanged.connect(self._preview)
        self._preview()

    def _preview(self, *_a) -> None:
        t0, t1 = self.start.value(), self.end.value()
        parts = []
        for c in (self.a, self.b):
            v = self.region.voice(c.currentData())
            parts.append(f"{v.name}의 음표 {len(E.notes_in_span(v.notes, t0, t1))}개")
        self.preview.setText(" ↔ ".join(parts) + "를 바꿉니다. 길이의 절반 넘게 구간에 들어온 음표만 바꾸고, 음표를 자르지 않습니다.")

    def values(self) -> tuple[str, str, float, float]:
        return self.a.currentData(), self.b.currentData(), self.start.value(), self.end.value()
