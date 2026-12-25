"""화음 화면의 대화상자 (v0.7.4): 재분석 반영, 성부 합치기, 구간에서 서로 바꾸기. 바뀌는 내용을 먼저 보여 주고 확인을 받는다."""

from __future__ import annotations

from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel, QRadioButton,
                               QTableWidgetItem, QVBoxLayout)

from amp.app import theme
from amp.app.widgets.harmony_panel import hint, set_warning, table, warn_label
from amp.app.widgets.link_box import LinkCompare
from amp.core.errors import EditError
from amp.core.pitch import note_name
from amp.engine.harmony import edits as E
from amp.engine.harmony import review as HREV
from amp.engine.harmony import revoice as RV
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


class VoiceApplyDialog(QDialog):
    """분리한 파형을 다시 채보한 결과를 성부 하나에 반영할지 (v0.7.5). 처음에는 '따로 보관'이 골라져 있다. 작업본은 바꾸지 않고 plan()만 돌려준다."""

    def __init__(self, region: ST.HarmonyRegion, vid: str, result, parent=None, default: str = E.SEPARATE) -> None:
        super().__init__(parent)
        self.setWindowTitle("다시 채보한 결과 반영")
        self.setMinimumWidth(480)
        self.region, self.vid, self.result = region, vid, result
        lay = QVBoxLayout(self)
        name = region.voices[region.index(vid)].name
        lay.addWidget(QLabel(f"{result.meta['input']['label']}\n→ 작업본 '{name}' 성부, {result.start:.2f}~{result.end:.2f}초, 음표 {len(result.voices[0].notes)}개"))
        self.radios, self.plans = {}, {}
        self.group = QButtonGroup(self)
        for mode, label in RV.MODE_LABELS.items():
            r = self.radios[mode] = QRadioButton(label)
            self.group.addButton(r)
            lay.addWidget(r)
            r.toggled.connect(lambda on, m=mode: on and self._preview(m))
        self.counts = QLabel("")
        self.counts.setFont(theme.mono_font())
        self.counts.setToolTip("유지: 그대로 두는 음표 · 추가: 빈 자리에 넣는 새 음표 · 교체: 자동 음표 대신 넣는 새 음표 · 제외: 직접 지운 자리나 확정한 호흡·쉼표 자리라 넣지 않는 새 음표 · "
                               "충돌: 지킨 음표와 겹쳐 넣지 않는 새 음표 · 지움: 대신할 새 음표 없이 없어지는 자동 음표")
        lay.addWidget(self.counts)
        self.preview = hint("")
        lay.addWidget(self.preview)
        lay.addWidget(hint("다른 성부와 이 구간 밖의 음표, 잠근 성부, 직접 고치거나 확정한 음표, 직접 지운 자리, 확정한 가사·발음·음절 연결과 호흡·쉼표, 구간 경계에 걸친 음표는 바꾸지 않습니다. "
                           "분리한 WAV와 원본도 그대로입니다. 반영은 실행 취소 한 번으로 되돌릴 수 있습니다."))
        self.box = _buttons(self, "확인")
        lay.addWidget(self.box)
        self.radios[default].setChecked(True)

    def _preview(self, mode: str) -> None:
        if mode not in self.plans:
            self.plans[mode] = RV.plan(self.region, self.vid, self.result, mode)
        plan = self.plans[mode]
        self.preview.setText(plan.text())
        self.counts.setText("" if mode == E.SEPARATE or plan.blocked else " · ".join(f"{k} {n}" for k, n in plan.counts().items()))
        self.counts.setVisible(bool(self.counts.text()))
        self.box.button(QDialogButtonBox.StandardButton.Ok).setEnabled(not plan.blocked)

    @property
    def mode(self) -> str:
        return next(m for m, r in self.radios.items() if r.isChecked())

    def plan(self) -> RV.VoicePlan:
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


class LinkSwapDialog(QDialog):
    """연결 경고에서 두 성부 바꾸기 (v0.7.4.5). 옮길 음표와 남는 음표, 그 이유를 먼저 보여 준다. 결과는 plan이고, 작업본은 바꾸지 않는다."""

    PAD = 1.5

    def __init__(self, region: ST.HarmonyRegion, row: HREV.LinkRow, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("이 자리부터 두 성부 바꾸기")
        self.setMinimumWidth(620)
        self.region, self.row = region, row
        self.names = (region.voice(row.a).name, region.voice(row.b).name)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(f"{row.item['text']}\n{self.names[0]} ↔ {self.names[1]}"))
        r = QHBoxLayout()
        self.start, self.end = QDoubleSpinBox(), QDoubleSpinBox()
        for s, v, label in ((self.start, row.at, "시작"), (self.end, HREV.next_event(region, row), "끝")):
            s.setRange(region.start, region.end)
            s.setDecimals(2)
            s.setSingleStep(0.05)
            s.setSuffix(" s")
            s.setFont(theme.mono_font())
            s.setValue(v)
            r.addWidget(QLabel(label))
            r.addWidget(s)
        r.addStretch(1)
        lay.addLayout(r)
        lay.addWidget(hint("처음 값은 이 자리부터 같은 두 성부의 다음 경고(없으면 구간 끝)까지입니다."))
        self.compare = LinkCompare()
        lay.addWidget(self.compare)
        self.split = QCheckBox("경계에 걸친 음표를 나눠 구간 안쪽만 옮기기")
        self.touched = QCheckBox("직접 고쳤거나 표시했거나 가사를 확정한 음표도 옮기기")
        for c in (self.split, self.touched):
            lay.addWidget(c)
        self.preview = QLabel("")
        self.preview.setWordWrap(True)
        lay.addWidget(self.preview)
        self.warning = warn_label()
        lay.addWidget(self.warning)
        self.notes = table(("시작", "끝", "음", "지금 성부", "처리"))
        self.notes.setMinimumHeight(150)
        lay.addWidget(self.notes, 1)
        lay.addWidget(hint("구간 밖의 음표와 다른 성부, 보관한 자동 결과는 바뀌지 않습니다. 실행 취소 한 번으로 되돌립니다."))
        self.box = _buttons(self, "교환")
        lay.addWidget(self.box)
        for w in (self.start, self.end):
            w.valueChanged.connect(self._preview)
        for w in (self.split, self.touched):
            w.toggled.connect(self._preview)
        self._preview()

    def _preview(self, *_a) -> None:
        r, a, b = self.region, self.row.a, self.row.b
        plan = self.plan = E.plan_swap(r, a, b, self.start.value(), self.end.value(), split=self.split.isChecked(), touched=self.touched.isChecked())
        self.preview.setText(plan.text())
        left = {why for _i, _v, why in plan.stays}
        set_warning(self.warning, "" if plan.blocked or not left & {E.STRADDLE, E.CLASH} else
                    "남는 음표가 있는 자리에서는 두 성부가 새로 엇갈릴 수 있습니다. 아래 표를 보고 범위나 위의 선택을 바꾸세요.")
        t0, t1 = max(r.start, plan.t0 - self.PAD), min(r.end, plan.t1 + self.PAD)
        times, now = HREV.pair_midi(r, a, b, t0, t1)
        self.compare.set_data(times, now, HREV.pair_midi(plan.region, a, b, t0, t1)[1], (plan.t0, plan.t1), self.names, (r.color(a), r.color(b)), ("지금", "교환한 뒤"))
        goes, stays = dict(plan.moved), {i: why for i, _v, why in plan.stays}
        rows = []
        for v in (r.voice(a), r.voice(b)):
            for n in v.notes:
                what = ("나눠서 안쪽만 옮김" if n.id in plan.split else f"→ {r.voice(goes[n.id]).name}" if n.id in goes
                        else f"그대로 둠: {E.STAY_REASONS[stays[n.id]]}" if n.id in stays else "")
                if what:
                    rows.append((n, v.name, what))
        rows.sort(key=lambda x: (x[0].start, x[0].pitch))
        self.notes.setRowCount(len(rows))
        for i, (n, name, what) in enumerate(rows):
            for c, text in enumerate((f"{n.start:.2f}", f"{n.end:.2f}", note_name(n.pitch), name, what)):
                self.notes.setItem(i, c, QTableWidgetItem(text))
        self.box.button(QDialogButtonBox.StandardButton.Ok).setEnabled(not plan.blocked)
