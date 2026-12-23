"""v0.7.0 '보컬 정밀 → 음향 분석' (Feature C·D·E·F·G 화면).

- 분석: 지금 분석 소스의 pYIN 피치(보컬 분석 캐시) + 음향 지표 → 비브라토·호흡·프레이즈·음높이 변화 사건·발성 경계
- 목록을 누르면 그 구간을 반복 구간으로 정하고 이동한다 (반복 재생으로 확인)
- 호흡 후보: 확정·제외 (다시 분석해도 남음). 프레이즈는 그 결과로 다시 나눈다
- 발성 경계: 음표에 자동으로 적용하지 않는다. [교정 제안으로 보내기]를 눌러야 '교정 제안' 탭에 대기 제안으로 들어간다
- 다중 보컬 결과가 있으면 성부 사이 음정·주선율/화음 후보(추정)를 보여 준다

v0.7.2: 비브라토는 무엇으로 쟀는지(원본 파형·모델 곡선)와 모델별 비교를 함께 보여 준다. 호흡은 분석 방식(v1·v2)을 고르고,
숨이 아닌 소리(무성 자음·잡음 후보·모름)도 따로 볼 수 있다. 점수는 규칙 점수이며 확률이 아니다.
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Qt
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from amp.engine.acoustics import breath as B
from amp.engine.acoustics import onsets as O
from amp.engine.acoustics import phonation as P


def _secondary(text: str) -> QLabel:
    lab = QLabel(text)
    lab.setWordWrap(True)
    lab.setProperty("role", "secondary")
    return lab


def _fixed(text: str, tip: str = "") -> QPushButton:
    b = QPushButton(text)
    b.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
    if tip:
        b.setToolTip(tip)
    return b


def _num(v, nd: int = 0) -> str:
    """값이 없거나 NaN(직접 더한 숨 등)이면 빈칸."""
    return "" if v is None or v != v else f"{v:.{nd}f}"


MEASURED = {"waveform": "파형", "curve": "모델 곡선"}


def _tree(headers) -> QTreeWidget:
    t = QTreeWidget()
    t.setHeaderLabels(headers)
    t.setRootIsDecorated(False)
    t.setAlternatingRowColors(True)
    return t


class AcousticPage(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.addWidget(_secondary("비브라토·호흡·프레이즈·음높이 변화·발성 경계를 피치 곡선과 음향 지표로 분석합니다. "
                                 "음표·가사·피치 곡선은 바꾸지 않습니다. 분리한 보컬은 음색·배음이 바뀌었을 수 있어, "
                                 "이 지표만으로 흉성·두성 등 발성 유형을 정하지 않습니다."))
        row = QHBoxLayout()
        self.run = QPushButton("분석")
        self.run.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        row.addWidget(self.run)
        row.addStretch(1)
        lay.addLayout(row)
        self.summary = QPlainTextEdit()
        self.summary.setReadOnly(True)
        self.summary.setMaximumHeight(120)
        lay.addWidget(self.summary)
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        vw = QWidget()
        vl = QVBoxLayout(vw)
        vl.setContentsMargins(0, 0, 0, 0)
        self.vibrato = _tree(["시작", "끝", "속도 Hz", "폭(한쪽)", "봉우리 간", "주기", "상태", "측정", "고름"])
        vl.addWidget(self.vibrato, 2)
        self.vib_note = _secondary("")
        vl.addWidget(self.vib_note)
        self.vib_models = _tree(["시작", "피치 모델", "속도 Hz", "폭(한쪽)", "모델 곡선 폭", "상태"])
        vl.addWidget(self.vib_models, 1)
        self.tabs.addTab(vw, "비브라토")
        bw = QWidget()
        bl = QVBoxLayout(bw)
        bl.setContentsMargins(0, 0, 0, 0)
        vrow = QHBoxLayout()
        self.breath_version = QComboBox()
        from amp.engine.acoustics.run import BREATH_VERSIONS

        for k, label in BREATH_VERSIONS.items():
            self.breath_version.addItem(label, k)
        self.breath_version.setToolTip("합성 소리로만 평가했습니다. 분리한 보컬에서는 분리 과정에서 숨소리가 지워지기도 해 놓치거나 잘못 찾을 수 있습니다.\n들어 보고 확정하세요. 확정하기 전에는 후보일 뿐입니다.")
        self.breath_only = _fixed("호흡만 다시", "비브라토·발성 경계는 그대로 두고 호흡과 프레이즈만 다시 분석합니다")
        vrow.addWidget(self.breath_version, 1)
        vrow.addWidget(self.breath_only)
        bl.addLayout(vrow)
        self.breath_filter = QComboBox()
        for k, label in (("breath", "호흡 후보와 확정한 호흡"), ("others", "숨이 아닌 소리 (무성 자음·잡음 후보·모름)")):
            self.breath_filter.addItem(label, k)
        bl.addWidget(self.breath_filter)
        bl.addWidget(_secondary("실험 기능: 분리한 보컬에서는 숨소리가 분리 과정에서 지워져 못 찾는 숨이 많을 수 있습니다. 들어 보고 확정하세요."))
        self.breaths = _tree(["호흡", "시작", "끝", "음량 dB", "바닥보다 dB", "규칙 점수", "상태"])
        self.breaths.setSelectionMode(QTreeWidget.SelectionMode.ExtendedSelection)
        bl.addWidget(self.breaths, 1)
        brow = QHBoxLayout()
        self.b_confirm = QPushButton("확정")
        self.b_reject = QPushButton("제외")
        self.b_reset = QPushButton("자동으로")
        self.play_phrase = _fixed("프레이즈 재생", "고른 프레이즈를 반복 재생합니다")
        for b in (self.b_confirm, self.b_reject, self.b_reset, self.play_phrase):
            b.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            brow.addWidget(b)
        brow.addStretch(1)
        bl.addLayout(brow)
        self.phrases = _tree(["프레이즈", "시작", "끝", "길이", "앞 쉼", "음절", "초당 음절", "호흡"])
        bl.addWidget(self.phrases, 1)
        self.tabs.addTab(bw, "호흡·프레이즈")
        ew = QWidget()
        el = QVBoxLayout(ew)
        el.setContentsMargins(0, 0, 0, 0)
        self.kind = QComboBox()
        self.kind.addItem("모든 종류", "")
        for k, label in P.KINDS.items():
            self.kind.addItem(label, k)
        el.addWidget(self.kind)
        self.events = _tree(["종류", "시작", "끝", "이동(센트)", "안정화(초)", "근거"])
        el.addWidget(self.events, 1)
        self.tabs.addTab(ew, "음높이 변화")
        gw = QWidget()
        gl = QVBoxLayout(gw)
        gl.setContentsMargins(0, 0, 0, 0)
        self.bounds = _tree(["음표", *[O.FIELD_LABELS[f] for f in O.FIELDS]])
        gl.addWidget(self.bounds, 1)
        grow = QHBoxLayout()
        self.start_field = QComboBox()
        for f in ("voiced_onset", "stable_pitch_onset", "acoustic_onset"):
            self.start_field.addItem(f"시작 기준: {O.FIELD_LABELS[f]}", f)
        self.to_suggest = QPushButton("교정 제안으로 보내기")
        self.to_suggest.setToolTip("음표를 바로 바꾸지 않습니다. '교정 제안' 탭에 대기 제안으로 넣습니다.")
        grow.addWidget(self.start_field)
        grow.addWidget(self.to_suggest)
        grow.addStretch(1)
        gl.addLayout(grow)
        self.tabs.addTab(gw, "발성 경계")
        self.harmony = QPlainTextEdit()
        self.harmony.setReadOnly(True)
        self.tabs.addTab(self.harmony, "화음 관계")
        lay.addWidget(self.tabs, 1)


class AcousticsController(QObject):
    def __init__(self, window, page: AcousticPage) -> None:
        super().__init__(window)
        self.w = window
        self.page = p = page
        self.res = None
        p.run.clicked.connect(lambda _c=False: self.run())
        p.breath_only.clicked.connect(lambda _c=False: self.run(only=("breath",)))
        p.play_phrase.clicked.connect(self._play_phrase)
        i = p.breath_version.findData(str(window.settings.value("acoustics/breath_version", "2") or "2"))
        p.breath_version.setCurrentIndex(max(0, i))
        p.breath_version.currentIndexChanged.connect(
            lambda _i: window.settings.setValue("acoustics/breath_version", p.breath_version.currentData()))
        p.breath_filter.currentIndexChanged.connect(lambda _i: self._fill_breaths())
        p.phrases.itemSelectionChanged.connect(self.update_actions)
        p.kind.currentIndexChanged.connect(lambda _i: self._fill_events())
        for tree in (p.vibrato, p.vib_models, p.breaths, p.phrases, p.events):
            tree.itemClicked.connect(self._go)
        p.b_confirm.clicked.connect(lambda: self._breath_status("confirmed"))
        p.b_reject.clicked.connect(lambda: self._breath_status("rejected"))
        p.b_reset.clicked.connect(lambda: self._breath_status(None))
        p.to_suggest.clicked.connect(self.send_suggestions)
        window.session.busyChanged.connect(lambda _b: self.update_actions())

    def reset(self) -> None:
        self.res = None
        self.refresh()

    def refresh(self) -> None:
        from amp.engine.acoustics import run as AR

        folder = self.w.session.folder
        loaded = False
        if folder is not None and self.res is None:
            self.res = AR.load(folder.paths.analysis)
            loaded = self.res is not None
        self._fill()
        self.update_actions()
        vocal = getattr(self.w, "vocal", None)
        if loaded and vocal is not None and self.vibrato_spans():
            vocal.refresh()

    def update_actions(self) -> None:
        s = self.w.session
        self.page.run.setEnabled(s.folder is not None and s.audio is not None and not s.busy)
        has = self.res is not None
        self.page.breath_only.setEnabled(self.page.run.isEnabled() and has)
        self.page.play_phrase.setEnabled(has and self.page.phrases.currentItem() is not None)
        on_breaths = self.page.breath_filter.currentData() == "breath"
        for b in (self.page.b_confirm, self.page.b_reject, self.page.b_reset):
            b.setEnabled(has and on_breaths and not s.busy)
        self.page.to_suggest.setEnabled(has and bool(self.res and self.res.boundaries) and not s.busy)

    def snapshot(self):
        from amp.engine.acoustics.run import Snapshot

        w = self.w
        notes = list(w.doc.score.notes())
        starts = list(w.session.syllable_starts()) or None
        mel = []
        for sid, g in (getattr(w.vocal, "groups", {}) or {}).items():
            if getattr(g, "is_melisma", False) and g.start is not None and g.end is not None:
                mel.append((float(g.start), float(g.end), sid))
        vs = w.precision.voices.vs
        from amp.engine.acoustics import harmony as H

        both = [(o.start, o.end) for o in H.overlaps(vs)] if vs is not None and len(vs.voices) > 1 else []
        return Snapshot(notes, starts, mel, both)

    def run(self, only: tuple | None = None) -> None:
        """only: 다시 할 분석만 (acoustics.run의 이름). 소리가 바뀌었으면 엔진이 전부 다시 한다."""
        check = getattr(self.w.precision, "check", None)
        handle = self.w.session.run_acoustics(self.snapshot(), check.policy if check is not None else None,
                                              self.page.breath_version.currentData(), only, self.w.inspector.analysis.settings().device)
        if handle is None:
            return
        self.page.summary.setPlainText("분석 중…")
        handle.finished.connect(self._on_done)
        handle.failed.connect(lambda msg, _tb: self.page.summary.setPlainText(f"분석하지 못했습니다: {msg}"))
        handle.cancelled.connect(self._fill)
        handle.ended.connect(self.w.precision.refresh)  # 목적별 모델로 새 피치 결과가 생겼을 수 있다
        self.update_actions()

    def _on_done(self, res) -> None:
        self.res = res
        self._fill()
        self.update_actions()
        vocal = getattr(self.w, "vocal", None)
        if vocal is not None:
            vocal.refresh()  # 측정한 비브라토 구간을 멜리스마 판정에 넘긴다

    def vibrato_spans(self) -> list[tuple[float, float]]:
        """멜리스마 판정에 넘길 비브라토 구간. 소스가 바뀐(stale) 결과나 '불확실' 구간은 쓰지 않는다."""
        from amp.core import result_meta as RM

        r = self.res
        if r is None:
            return []
        m = r.meta.get("vibrato")
        if m is not None and m.status == RM.STALE:
            return []
        return [(s.start, s.end) for s in r.vibrato if s.status == "completed"]

    # --- 표시 -----------------------------------------------------------------------

    def _fill(self) -> None:
        if hasattr(self.w, "sync_analysis_lane"):
            self.w.sync_analysis_lane()  # v0.7.0 분석 레인도 같은 결과로
        p = self.page
        for t in (p.vibrato, p.breaths, p.phrases, p.events, p.bounds):
            t.clear()
        self.fill_model_compare()
        p.vib_note.setText("")
        r = self.res
        if r is None:
            p.summary.setPlainText("아직 분석하지 않았습니다.")
            p.harmony.setPlainText("")
            return
        from amp.core.result_meta import STATUS_LABELS

        vs, bs = r.vibrato_summary, r.breath_summary
        lines = [f"비브라토 {vs.get('completed', 0)}구간 (불확실 포함 {vs.get('segments', 0)})"
                 + (f" · 평균 {vs['rate_hz']}Hz, 한쪽 {vs['extent_cents']}센트 (봉우리 간 {vs['extent_pp_cents']})"
                    if vs.get("rate_hz") else ""),
                 f"호흡 후보 {bs.get('breath_candidates', 0)} · 확정 {bs.get('breath_confirmed', 0)} · 프레이즈 {bs.get('phrases', 0)}"
                 + (f" · 초당 음절(중앙) {bs['syllables_per_s_median']}" if bs.get("syllables_per_s_median") else ""),
                 f"음높이 변화 사건 {sum(1 for e in r.events if e.kind != 'voicing')} · 발성 경계 {len(r.boundaries)}음"]
        stale = [k for k, m in r.meta.items() if m.status != "completed"]
        if stale:
            lines.append("상태: " + ", ".join(f"{k} {STATUS_LABELS.get(r.meta[k].status, r.meta[k].status)}" for k in stale))
        lines += [m.status_reason for m in r.meta.values() if m.status_reason]
        from amp.engine.acoustics import vibrato as VB

        vm = r.meta.get("vibrato")
        old_vib = vm is not None and vm.analysis_version != VB.ANALYSIS_VERSION
        if old_vib or r.breath_version != "2":
            what = "·".join(n for n, old in (("비브라토", old_vib), ("호흡", r.breath_version != "2")) if old)
            lines.append(f"{what}: 이전 방식(v1) 결과입니다. 그대로 볼 수 있고, 다시 분석해도 이전 결과 파일은 analysis/history에 남습니다.")
        p.summary.setPlainText("\n".join(lines))
        if r.vibrato:
            n_wave = sum(1 for s in r.vibrato if s.measured_from == "waveform")
            p.vib_note.setText(f"파형에서 다시 잰 구간 {n_wave}/{len(r.vibrato)}. 모델 곡선으로만 잰 폭은 빠른 비브라토에서 실제보다 작게 나올 수 있습니다.")
        for s in r.vibrato:
            it = QTreeWidgetItem([f"{s.start:.2f}", f"{s.end:.2f}", f"{s.rate_hz:.2f}", f"{s.extent_cents:.0f}",
                                  f"{s.extent_pp_cents:.0f}", f"{s.cycles:.1f}", "완료" if s.status == "completed" else "불확실",
                                  MEASURED.get(s.measured_from, s.measured_from), f"{100 * s.regularity:.0f}%"])
            it.setData(0, Qt.ItemDataRole.UserRole, (s.start, s.end))
            it.setToolTip(6, s.reason)
            tip = [f"속도 변화 {s.rate_slope_hz_per_s:+.2f}Hz/초, 폭 변화 {s.extent_slope_cents_per_s:+.0f}센트/초"]
            if s.curve_extent_cents is not None:
                tip.append(f"같은 구간을 모델 곡선으로 재면 {s.curve_rate_hz:.2f}Hz, 한쪽 {s.curve_extent_cents:.0f}센트")
            if s.spread_cents is not None:
                tip.append(f"배음 사이 흩어짐 {s.spread_cents:.1f}센트 (작을수록 측정이 고름)")
            for col in (2, 3, 4, 7):
                it.setToolTip(col, "\n".join(tip))
            p.vibrato.addTopLevelItem(it)
        self._fill_breaths()
        for ph in r.phrases:
            it = QTreeWidgetItem([ph.phrase_id, f"{ph.start:.2f}", f"{ph.end:.2f}", f"{ph.duration:.2f}",
                                  "" if ph.gap_before_s is None else f"{ph.gap_before_s:.2f}",
                                  "" if ph.syllables is None else str(ph.syllables),
                                  "" if ph.syllables_per_s is None else f"{ph.syllables_per_s:.2f}", ",".join(ph.breath_ids)])
            it.setData(0, Qt.ItemDataRole.UserRole, (ph.start, ph.end))
            p.phrases.addTopLevelItem(it)
        self._fill_events()
        f = lambda v: "미측정" if v is None else f"{v:.3f}"  # noqa: E731
        for nb in r.boundaries:
            p.bounds.addTopLevelItem(QTreeWidgetItem([f"{nb.note_start:.2f}s", *[f(getattr(nb, k)) for k in O.FIELDS]]))
        self._fill_harmony()
        from amp.app.pitch_check_controller import fit_columns

        for t in (p.vibrato, p.phrases, p.bounds):
            fit_columns(t)

    def _fill_breaths(self) -> None:
        from amp.engine.acoustics import breath2 as B2

        p, r = self.page, self.res
        p.breaths.clear()
        if r is None:
            return
        if p.breath_filter.currentData() == "others":
            for i, e in enumerate(r.sounds, 1):
                it = QTreeWidgetItem([f"s{i}", f"{e['start']:.2f}", f"{e['end']:.2f}", _num(e.get("level_db")), _num(e.get("snr_db")),
                                      "", B2.KIND_LABELS.get(e["kind"], e["kind"])])
                it.setData(0, Qt.ItemDataRole.UserRole, (e["start"], e["end"]))
                it.setToolTip(6, "\n".join(e.get("reasons") or []))
                p.breaths.addTopLevelItem(it)
        else:
            labels = {"candidate": "후보", "confirmed": "사용자 확정", "rejected": "사용자 제외"}
            for b in r.breaths:
                it = QTreeWidgetItem([b.breath_id, f"{b.start:.2f}", f"{b.end:.2f}", _num(b.level_db), _num(b.snr_db),
                                      _num(b.score, 2), labels.get(b.status, b.status)])
                it.setData(0, Qt.ItemDataRole.UserRole, (b.start, b.end))
                it.setData(1, Qt.ItemDataRole.UserRole, b.breath_id)
                it.setToolTip(5, "규칙을 얼마나 넉넉히 만족하는지이며 확률이 아닙니다.")
                it.setToolTip(6, "\n".join(b.reasons))
                p.breaths.addTopLevelItem(it)
        from amp.app.pitch_check_controller import fit_columns

        fit_columns(p.breaths)
        self.update_actions()

    def fill_model_compare(self) -> None:
        """'교차 검증'에서 모델마다 같은 분석기로 잰 비브라토. 지금 보는 구간마다 나란히."""
        t = self.page.vib_models
        t.clear()
        check = getattr(getattr(self.w, "precision", None), "check", None)
        res = check.result if check is not None else None
        if self.res is None or res is None or not res.vibrato:
            t.addTopLevelItem(QTreeWidgetItem(["", "교차 검증을 하면 모델별로 나옵니다"]))
            return
        from amp.engine import pitch_runs as PR

        runs = {r.run_id: r.model_id for r in self.w.precision.runs}
        for s in self.res.vibrato:
            for rid in res.run_ids:
                mid = runs.get(rid)
                if mid is None:
                    continue
                m = max((x for x in res.vibrato.get(rid, ()) if min(x.end, s.end) > max(x.start, s.start)),
                        key=lambda x: min(x.end, s.end) - max(x.start, s.start), default=None)  # noqa: B023
                label = PR.MODEL_LABELS.get(mid, mid)
                if m is None:
                    it = QTreeWidgetItem([f"{s.start:.2f}", label, "", "", "", "찾지 못함"])
                else:
                    it = QTreeWidgetItem([f"{s.start:.2f}", label, f"{m.rate_hz:.2f}", f"{m.extent_cents:.0f}", _num(m.curve_extent_cents),
                                          "완료" if m.status == "completed" else "불확실"])
                it.setData(0, Qt.ItemDataRole.UserRole, (s.start, s.end))
                t.addTopLevelItem(it)
        from amp.app.pitch_check_controller import fit_columns

        fit_columns(t)

    def _fill_events(self) -> None:
        p = self.page
        p.events.clear()
        if self.res is None:
            return
        want = p.kind.currentData()
        for e in self.res.events:
            if (want and e.kind != want) or (not want and e.kind == "voicing"):
                continue
            it = QTreeWidgetItem([P.KINDS.get(e.kind, e.kind), f"{e.start:.2f}", f"{e.end:.2f}",
                                  "" if e.delta_cents is None else f"{e.delta_cents:+.0f}",
                                  "" if e.settle_s is None else f"{e.settle_s:.2f}", e.evidence])
            it.setData(0, Qt.ItemDataRole.UserRole, (e.start, max(e.end, e.start + 0.2)))
            p.events.addTopLevelItem(it)

    def _fill_harmony(self) -> None:
        from amp.engine.acoustics import harmony as H

        vs = self.w.precision.voices.vs
        if vs is None or len(vs.voices) < 2:
            self.page.harmony.setPlainText("다중 보컬 분석 결과가 있으면 성부 사이 음정과 주선율·화음 후보(추정)를 보여 줍니다.")
            return
        ov = H.overlaps(vs)
        roles = H.estimate_roles(vs, list(self.w.session.syllable_starts()) or None)
        names = {v.voice_track_id: v.display_name for v in vs.voices}
        from amp.engine.voices import ROLES

        lines = ["동시 발성 구간의 음정 (초):"] + [f"  {k}: {v}" for k, v in H.interval_summary(ov).items()]
        lines.append("역할 추정 (근거 점수, 확정 아님 — 가장 큰 소리를 주선율로 가정하지 않음):")
        for r in roles:
            lines.append(f"  {names.get(r.voice_track_id, r.voice_track_id)}: {ROLES.get(r.role, r.role)}"
                         f"{' (사용자 지정)' if r.user_set else ''} · 점수 {r.score:.2f} · " + "; ".join(r.evidence))
        self.page.harmony.setPlainText("\n".join(lines))

    # --- 동작 -----------------------------------------------------------------------

    def _go(self, item: QTreeWidgetItem, _col: int = 0) -> None:
        span = item.data(0, Qt.ItemDataRole.UserRole)
        if not span:
            return
        a, b = span
        lc = self.w.listening
        lc.set_region(float(a), float(b), pad=True)
        self.w.seek(max(0.0, float(a) - lc.padding))

    def _play_phrase(self) -> None:
        it = self.page.phrases.currentItem()
        span = it.data(0, Qt.ItemDataRole.UserRole) if it is not None else None
        if span:
            self.w.listening.set_region(float(span[0]), float(span[1]), enable=True, play=True)

    def _breath_status(self, status) -> None:
        from amp.engine.acoustics import run as AR

        folder = self.w.session.folder
        items = self.page.breaths.selectedItems()
        if folder is None or self.res is None or not items:
            return
        ov = dict(self.res.overrides or {})
        st = dict(ov.get("breath_status") or {})
        for it in items:
            bid = it.data(1, Qt.ItemDataRole.UserRole)
            if not bid:
                continue
            if status is None:
                st.pop(bid, None)
            else:
                st[bid] = status
        ov["breath_status"] = st
        res = AR.save_overrides(folder.paths.analysis, ov)
        if res is not None:
            res.meta = self.res.meta
            self.res = res
            self._fill()

    def send_suggestions(self) -> None:
        from datetime import datetime, timezone

        from amp.compare import suggestions as S

        w = self.w
        if self.res is None:
            return
        new = O.suggestions(w.doc.project, self.res.boundaries, self.page.start_field.currentData())
        old = w.doc.project.suggestions or S.SuggestionState()
        have = {s.suggestion_id for s in old.items}
        add = [s for s in new if s.suggestion_id not in have]
        if not add:
            w.statusBar().showMessage("새로 보낼 경계 제안이 없습니다 (차이가 작거나 이미 보냈거나 직접 고친 음표).", 6000)
            return
        state = S.SuggestionState(tuple(sorted(old.items + tuple(add), key=lambda s: (s.start_time, s.suggestion_type))),
                                  datetime.now(timezone.utc).isoformat(timespec="seconds"))
        w.doc.set_suggestions(state, "발성 경계 제안 추가")
        w.statusBar().showMessage(f"교정 제안 {len(add)}개를 더했습니다. 음표는 바꾸지 않았습니다.", 6000)
        w.show_side_panel(w.suggest.panel)
