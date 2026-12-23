"""v0.7.2 '보컬 정밀 → 목적별 / 교차 검증' (Feature A·D·E·F 화면).

목적별: 분석 목적마다 어느 피치 결과를 쓸지 고른다. 고르기만 해서는 계산하지 않고, [바뀐 분석만 다시]가 그 분석과 딸린 분석만
다시 한다 (분리·가사 인식은 다시 하지 않음). 결과마다 출처(모델·결과 id·입력 해시·설정)를 보여 준다.
교차 검증: 저장된 피치 결과끼리 견줘 다른 구간을 보여 준다. 구간마다 들어 보고 모델을 채택하면 합성 곡선(실험)에만 쓰인다.
추천은 근거와 함께 보여 줄 뿐 자동으로 쓰지 않는다. 음절 시간 후보는 '교정 제안' 탭에 대기 상태로 넣는다.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from amp.app.theme import tokens
from amp.engine import pitch_policy as PP
from amp.engine import pitch_runs as PR

# 목적 → 다시 할 분석 (acoustics.run의 only). 음정 비교·멜리스마는 화면에서 바로 다시 계산한다
RERUN = {"vibrato": "vibrato", "onsets": "onsets", "pitch_change": "pitch_change"}
KIND_OF = {"vibrato": "vibrato", "onsets": "boundaries", "pitch_change": "phonation"}


def _secondary(text: str) -> QLabel:
    lab = QLabel(text)
    lab.setWordWrap(True)
    lab.setProperty("role", "secondary")
    return lab


def _title(text: str) -> QLabel:
    lab = QLabel(text)
    lab.setObjectName("panelTitle")
    return lab


def _fixed(text: str, tip: str = "") -> QPushButton:
    b = QPushButton(text)
    b.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
    if tip:
        b.setToolTip(tip)
    return b


def fit_columns(tree: QTreeWidget) -> None:
    """열 너비를 내용에 맞춘다 (처음 100줄로 재서 긴 목록에서도 느려지지 않게)."""
    tree.header().setResizeContentsPrecision(100)
    for c in range(tree.columnCount()):
        tree.resizeColumnToContents(c)


class PurposePage(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.addWidget(_secondary("분석 목적마다 어느 피치 결과를 쓸지 정합니다. 기본은 모두 pYIN입니다. 모델을 바꿔도 분리·가사 인식은 다시 하지 않고, "
                                 "음표와 직접 고친 내용도 그대로 둡니다."))
        row = QHBoxLayout()
        row.addWidget(QLabel("방식"))
        self.mode = QComboBox()
        for k, v in PP.MODES.items():
            self.mode.addItem(v, k)
        row.addWidget(self.mode, 1)
        lay.addLayout(row)
        self.reason = _secondary("")
        lay.addWidget(self.reason)
        grid = QGridLayout()
        grid.setColumnStretch(2, 1)
        self.combos: dict[str, QComboBox] = {}
        self.states: dict[str, QLabel] = {}
        for r, (key, label) in enumerate(PP.PURPOSES.items()):
            grid.addWidget(QLabel(label), r, 0)
            cb = QComboBox()
            if key in PP.FIXED:
                cb.addItem("pYIN (고정)" if key == "notes" else "다중 피치 (고정)", PP.FIXED[key])
                cb.setEnabled(False)
                cb.setToolTip(PP.FIXED_REASON[key])
            else:
                for m in PP.MODELS:
                    cb.addItem(PR.MODEL_LABELS[m], m)
            st = _secondary("")
            grid.addWidget(cb, r, 1)
            grid.addWidget(st, r, 2)
            self.combos[key], self.states[key] = cb, st
        lay.addLayout(grid)
        brow = QHBoxLayout()
        self.rerun = _fixed("바뀐 분석만 다시", "고른 모델과 지금 결과의 모델이 다른 분석만 다시 합니다")
        brow.addWidget(self.rerun)
        brow.addStretch(1)
        lay.addLayout(brow)
        lay.addWidget(_title("결과의 출처"))
        self.provenance = QPlainTextEdit()
        self.provenance.setReadOnly(True)
        lay.addWidget(self.provenance, 1)


class CheckPage(QWidget):
    actionRequested = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.addWidget(_secondary("같은 소리를 분석한 피치 모델끼리 다른 구간입니다. 어느 쪽이 틀렸다는 뜻이 아니며, 여러 모델이 같다고 맞는 것도 아닙니다. "
                                 "들어 보고 정하세요."))
        self.buttons: dict[str, QPushButton] = {}
        row = QHBoxLayout()
        for k, t, tip in (("run", "교차 검증", "저장된 피치 결과끼리 견줍니다 (피치 모델은 다시 실행하지 않음)"),
                          ("review", "검토 탭에서 보기", "같은 항목이 '검토' 탭 목록에도 있습니다")):
            row.addWidget(self._button(k, t, tip))
        row.addStretch(1)
        lay.addLayout(row)
        self.stats = _secondary("")
        lay.addWidget(self.stats)
        self.regions = QTreeWidget()
        self.regions.setHeaderLabels(["시작", "끝", "종류", "차이 중앙/95%", "유성 불일치", "추천(실험)", "검토"])
        self.regions.header().moveSection(6, 2)  # 검토 상태는 가로로 밀지 않아도 보이게 앞에 둔다
        self.regions.setRootIsDecorated(False)
        self.regions.setAlternatingRowColors(True)
        lay.addWidget(self.regions, 2)
        nav = QGridLayout()
        for i, (k, t, tip) in enumerate((("prev", "◀ 이전", ""), ("next", "다음 ▶", ""), ("loop", "반복 듣기", "앞뒤 0.3초를 붙여 반복 재생"),
                                         ("reanalyse", "이 구간 다시 분석", "피치 모델들을 이 구간만 다시 실행해 따로 저장합니다"),
                                         ("checked", "확인 완료", ""), ("ignored", "무시", ""), ("open", "검토 필요로", ""))):
            nav.addWidget(self._button(k, t, tip), i // 4, i % 4)
        lay.addLayout(nav)
        self.detail = QLabel("")
        self.detail.setWordWrap(True)
        self.detail.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(self.detail)
        arow = QHBoxLayout()
        self.model = QComboBox()
        arow.addWidget(self.model, 1)
        for k, t, tip in (("adopt", "이 모델로 채택", "이 구간에서 쓸 모델을 정합니다. 합성 곡선에만 쓰이고 원래 결과는 그대로입니다"),
                          ("adopt_rec", "추천 채택", "추천 이유를 확인한 뒤 채택합니다"), ("unadopt", "채택 취소", "")):
            arow.addWidget(self._button(k, t, tip))
        lay.addLayout(arow)
        self.adopted = _secondary("")
        lay.addWidget(self.adopted)
        lay.addWidget(_title("음절 시간 교정 후보"))
        lay.addWidget(_secondary("발성 경계·숨·연결 음표와 견줘 시간이 크게 어긋난 음절을 찾습니다. 무성 자음이 먼저 나올 수 있어 유성 시작에 맞추지 않습니다. "
                                 "직접 고친 음절은 건너뜁니다."))
        srow = QHBoxLayout()
        srow.addWidget(self._button("syllables", "후보 찾기", "'교정 제안' 탭에 대기 상태로 넣습니다. 가사는 바꾸지 않습니다"))
        srow.addWidget(self._button("suggestions", "교정 제안에서 보기", ""))
        srow.addStretch(1)
        lay.addLayout(srow)
        self.syl_status = _secondary("")
        lay.addWidget(self.syl_status)

    def _button(self, key: str, text: str, tip: str = "") -> QPushButton:
        b = _fixed(text, tip)
        b.clicked.connect(lambda _c=False, k=key: self.actionRequested.emit(k))
        self.buttons[key] = b
        return b


class PitchCheckController(QObject):
    def __init__(self, window, precision, purpose: PurposePage, check: CheckPage) -> None:
        super().__init__(window)
        self.w, self.prec, self.purpose, self.page = window, precision, purpose, check
        self.policy = PP.PitchPolicy()
        self.result = None
        self._curves: dict[str, object] = {}
        self._folder = None
        self._filling = False
        purpose.mode.currentIndexChanged.connect(self._on_mode)
        for key, cb in purpose.combos.items():
            cb.currentIndexChanged.connect(lambda _i, k=key: self._on_source(k))
        purpose.rerun.clicked.connect(self.rerun)
        check.actionRequested.connect(self.on_action)
        check.regions.itemSelectionChanged.connect(self._on_region)
        window.session.busyChanged.connect(lambda _b: self.update_actions())
        window.doc.reviewChanged.connect(self._fill_regions)

    # --- 읽기·표시 --------------------------------------------------------------------

    def reset(self) -> None:
        self.result, self._folder = None, None
        self._curves.clear()
        self.policy = PP.PitchPolicy()
        self.w.review.set_extra_items([], "pitch")

    def refresh(self) -> None:
        from amp.compare import pitch_check as K

        folder = self.w.session.folder
        if folder is not None and self._folder != folder.paths.analysis:
            self._folder = folder.paths.analysis
            self.policy = PP.load(self._folder)
            self.result = K.load(self._folder)
            self._push_review()
        self._fill_policy()
        self._fill_regions()
        self.update_actions()

    def available(self) -> set[str]:
        return set(self.prec.usable) | {PP.COMPOSITE}

    def _fill_policy(self) -> None:
        p, pol = self.purpose, self.policy
        self._filling = True
        try:
            p.mode.setCurrentIndex(p.mode.findData(pol.mode))
            have = {r.model_id for r in self.prec.runs}
            for key, cb in p.combos.items():
                if key in PP.FIXED:
                    continue
                for i in range(cb.count()):
                    mid = cb.itemData(i)
                    ok = mid in self.available() or mid in have
                    cb.model().item(i).setEnabled(ok)
                    cb.setItemText(i, PR.MODEL_LABELS[mid] + ("" if ok else " — 설치 안 됨"))
                cb.setCurrentIndex(cb.findData(pol.model_for(key)))
        finally:
            self._filling = False
        text = PP.PRESET_REASONS.get(pol.mode, "")
        if pol.mode == "adaptive":
            text = f"구간마다 채택한 모델을 pYIN 위에 이은 합성 곡선을 씁니다 (채택 {len(pol.regions)}곳). 추천은 자동으로 쓰지 않습니다."
        if pol.mode != "basic" and not (set(self.prec.usable) - {"pyin"}):
            from amp.core.install_hints import script

            text += f" 지금은 외부 피치 모델이 없어 pYIN만 쓸 수 있습니다 ({script('pitch')}로 설치)."
        p.reason.setText(text)
        res = self.prec.acoustics.res
        need = self.needs_rerun()
        for key, lab in p.states.items():
            if key in PP.FIXED:
                lab.setText(PP.FIXED_REASON[key])
            elif key in KIND_OF:
                src = res.pitch_source(KIND_OF[key]) if res is not None else {}
                if res is None:
                    lab.setText("미측정")
                elif key in need:
                    lab.setText(f"재분석 필요 (지금 결과: {PR.MODEL_LABELS.get(src.get('model_id', 'pyin'), 'pYIN')})")
                else:
                    why = f" · {src['fallback_reason']}" if src.get("fallback_reason") else ""
                    lab.setText(f"분석 완료 · {PR.MODEL_LABELS.get(src.get('model_id', 'pyin'), 'pYIN')}{why}")
            else:
                mid = pol.model_for(key)
                lab.setText("보컬 분석의 pYIN 곡선" if mid == "pyin" else
                            "저장한 결과 사용" if self.purpose_curve(key) is not None else "아직 결과 없음 → pYIN으로 표시")
        p.provenance.setPlainText(self.provenance_text())

    def provenance_text(self) -> str:
        from amp.core.result_meta import STATUS_LABELS

        res = self.prec.acoustics.res
        if res is None or not res.meta:
            return "아직 음향 분석을 하지 않았습니다."
        names = {"vibrato": "비브라토", "breath": "호흡·프레이즈", "phonation": "피치 이동·발성", "boundaries": "발성 경계"}
        out = []
        for k, m in res.meta.items():
            s = res.pitch_source(k)
            rng = "곡 전체" if m.analysis_range is None else f"{m.analysis_range[0]:.2f}–{m.analysis_range[1]:.2f}s"
            out += [f"[{names.get(k, k)}] {STATUS_LABELS.get(m.status, m.status)}" + (f" — {m.status_reason}" if m.status_reason else ""),
                    f"  피치 모델 {PR.MODEL_LABELS.get(s.get('model_id', ''), s.get('model_id') or 'pYIN')} {s.get('model_version', '')} · 결과 id {s.get('pitch_run_id', '기록 없음')}",
                    f"  원본 {m.source_audio_hash[:12]} · 분석 입력 {m.input_kind} {m.input_hash[:12]} · 구간 {rng} · 프레임 {s.get('frame_interval_ms', 10)}ms",
                    f"  신뢰도 {PR.CONFIDENCE_LABELS.get(s.get('confidence_kind', ''), '쓰지 않음')} · 설정 {m.settings_hash} · 분석 버전 {m.analysis_version} · {m.created_at}"]
        return "\n".join(out)

    def needs_rerun(self) -> list[str]:
        """지금 고른 모델과 결과의 모델이 다른 목적."""
        from amp.core.result_meta import settings_hash

        res = self.prec.acoustics.res
        if res is None:
            return []
        out = []
        for key, kind in KIND_OF.items():
            s = res.pitch_source(kind)
            want = self.policy.model_for(key)
            same = (s.get("requested_model") or s.get("model_id") or "pyin") == want
            if want == PP.COMPOSITE and same:
                same = s.get("regions_hash") == settings_hash({"r": [r.to_dict() for r in self.policy.regions]})
            if not same:
                out.append(key)
        return out

    def purpose_curve(self, purpose: str):
        """음정 비교·멜리스마 보조에 쓸 PitchCurve. pYIN이거나 저장한 결과가 없으면 None (부르는 쪽이 보컬 분석 곡선을 쓴다)."""
        from amp.core import result_meta as RM
        from amp.core.model import PitchCurve

        mid = self.policy.model_for(purpose)
        folder = self.w.session.folder
        if mid in ("pyin", PP.MULTIPITCH) or folder is None:
            return None
        run = next((r for r in reversed(self.prec.runs) if r.model_id == mid and r.meta.analysis_range is None
                    and r.meta.status in (RM.COMPLETED, RM.UNCERTAIN)), None)
        if run is None:
            return None
        if run.run_id not in self._curves:
            f, v, _c = run.window(0, run.end_frame)
            # 모델마다 신뢰도의 뜻이 달라 pYIN 문턱에 넣지 않는다: 그 모델이 유성이라고 한 프레임을 1로
            self._curves = {run.run_id: PitchCurve(0.0, run.frame_rate, np.where(v, f, np.nan), v.astype(np.float32))}
        return self._curves[run.run_id]

    def _review_rows(self):
        from amp.compare import pitch_check as K
        from amp.compare import review as R

        regs = self.result.regions if self.result is not None else []
        items = K.review_items(regs)
        st = self.w.doc.project.review
        rows = []
        for g, it in zip(regs, items):
            rows.append((g, it, st.status_of(it) if st is not None else "open"))
        return rows, R

    def _push_review(self) -> None:
        from amp.compare import pitch_check as K

        self.w.review.set_extra_items(K.review_items(self.result.regions) if self.result is not None else [], "pitch")

    def _fill_regions(self) -> None:
        p = self.page
        keep = self.current()
        rows, R = self._review_rows()
        t = p.regions
        t.blockSignals(True)
        t.clear()
        items = []
        for g, _it, st in rows:
            rec = g.recommendation or {}
            diff = "" if g.median_cents is None else f"{g.median_cents:.0f} / {g.p95_cents:.0f}"
            it = QTreeWidgetItem([f"{g.start:.2f}", f"{g.end:.2f}", g.label, diff, f"{100 * g.voicing_mismatch:.0f}%",
                                  rec.get("label") or "없음", R.STATUSES.get(st, st)])
            it.setToolTip(2, g.reason())
            it.setToolTip(5, "\n".join(rec.get("reasons") or []))
            items.append(it)
        t.addTopLevelItems(items)
        fit_columns(t)
        if keep is not None:
            for i, (g, _i, _s) in enumerate(rows):
                if g.region_id == keep.region_id:
                    t.setCurrentItem(t.topLevelItem(i))
                    break
        t.blockSignals(False)
        r = self.result
        if r is None:
            ext = set(self.prec.usable) - {"pyin"}
            if ext:
                p.stats.setText("아직 견주지 않았습니다. '피치 모델'에서 두 모델 이상으로 곡 전체를 분석한 뒤 누르세요.")
            else:
                from amp.core.install_hints import script

                p.stats.setText(f"외부 피치 모델(CREPE·FCPE)이 없어 견줄 수 없습니다. {script('pitch')}로 설치하면 쓸 수 있습니다.")
        else:
            from amp.compare import pitch_check as K
            from amp.core import result_meta as RM

            s = r.stats()
            kinds = ", ".join(f"{K.KINDS[k]} {v}" for k, v in s["by_kind"].items()) or "없음"
            old = " · 오래됨: 이전 소리의 결과" if r.meta is not None and r.meta.status == RM.STALE else ""
            p.stats.setText(f"다른 구간 {s['regions']}곳, 합계 {s['seconds']:.1f}초 ({kinds}){old}")
        regs = self.policy.regions
        p.adopted.setText("채택한 구간: " + (", ".join(f"{x.start:.2f}–{x.end:.2f}s {PR.MODEL_LABELS.get(x.model_id, x.model_id)}"
                                                    + (" (추천)" if x.origin == "recommend" else "") for x in regs) if regs else "없음"))
        self._on_region()

    def current(self):
        t = self.page.regions
        i = t.indexOfTopLevelItem(t.currentItem()) if t.currentItem() is not None else -1
        regs = self.result.regions if self.result is not None else []
        return regs[i] if 0 <= i < len(regs) else None

    def _on_region(self) -> None:
        p, g = self.page, self.current()
        prev = p.model.currentData()
        p.model.clear()
        if g is None:
            p.detail.setText("")
            self.prec.set_layers("pitch_check", {})
            self.update_actions()
            return
        for rid, lab in zip(g.run_ids, g.labels):
            p.model.addItem(lab, rid)
        p.model.setCurrentIndex(max(0, p.model.findData(prev)))
        rec = g.recommendation or {}
        lines = [f"<b>{g.start:.2f}–{g.end:.2f}s {g.label}</b>", g.reason()]
        if rec.get("label"):
            lines.append(f"추천(실험): {rec['label']} — " + "; ".join(rec["reasons"]))
        elif rec.get("reasons"):
            lines.append("추천 없음: " + "; ".join(rec["reasons"]))
        p.detail.setText("<br>".join(lines))
        from amp.app.vocal_precision_controller import _color

        a, b = max(0, int((g.start - 0.5) * 100)), int((g.end + 0.5) * 100)
        layers = {}
        for r in self.prec.runs:
            if r.run_id in g.run_ids:
                f, v, _c = r.window(a, b)
                with np.errstate(divide="ignore", invalid="ignore"):
                    layers["check:" + r.run_id] = (a, r.frame_rate, np.where(v, 69.0 + 12.0 * np.log2(f / 440.0), np.nan), _color(r.model_id))
        self.prec.set_layers("pitch_check", layers)
        self.w.reveal_time(g.start)
        self.update_actions()

    def update_actions(self) -> None:
        s = self.w.session
        ready = s.folder is not None and s.audio is not None and not s.busy
        b, g = self.page.buttons, self.current()
        b["run"].setEnabled(ready and bool(set(self.prec.usable) - {"pyin"} or len({r.model_id for r in self.prec.runs}) > 1))
        for k in ("loop", "checked", "ignored", "open", "adopt"):
            b[k].setEnabled(g is not None)
        b["reanalyse"].setEnabled(g is not None and ready)
        b["adopt_rec"].setEnabled(bool(g is not None and (g.recommendation or {}).get("run_id")))
        b["unadopt"].setEnabled(g is not None and any(min(r.end, g.end) > max(r.start, g.start) for r in self.policy.regions))
        res = self.prec.acoustics.res
        b["syllables"].setEnabled(res is not None and self.w.doc.lyrics is not None and not s.busy)
        self.purpose.rerun.setEnabled(ready and bool(self.needs_rerun()))

    # --- 정책 --------------------------------------------------------------------------

    def _set_policy(self, policy: PP.PitchPolicy) -> None:
        self.policy = policy
        if self.w.session.folder is not None:
            PP.save(self.w.session.folder.paths.analysis, policy)
        self._fill_policy()
        self.update_actions()

    def _on_mode(self, _i: int) -> None:
        if self._filling:
            return
        from dataclasses import replace

        mode = self.purpose.mode.currentData()
        self._set_policy(replace(self.policy, mode="manual") if mode == "manual" else self.policy.with_preset(mode, self.available()))
        self._recalc_views()

    def _on_source(self, purpose: str) -> None:
        if self._filling or purpose in PP.FIXED:
            return
        self._set_policy(self.policy.with_source(purpose, self.purpose.combos[purpose].currentData()))
        if purpose in ("intonation", "melisma"):
            self._recalc_views()

    def _recalc_views(self) -> None:
        """작업 프로세스가 필요 없는 분석(멜리스마 보조·음정 비교)은 바로 다시 계산한다."""
        w = self.w
        if getattr(w, "vocal", None) is not None:
            w.vocal.refresh()
        cmp_ = getattr(w, "compare", None)
        if cmp_ is not None and hasattr(cmp_, "recompute_intonation"):
            cmp_.recompute_intonation()

    def rerun(self) -> None:
        need = self.needs_rerun()
        if need:
            self.prec.acoustics.run(only=tuple(RERUN[k] for k in need))

    # --- 검토 --------------------------------------------------------------------------

    def run(self) -> None:
        handle = self.w.session.run_pitch_check(self.w.doc.score.notes())
        if handle is None:
            return
        self.page.stats.setText("견주는 중…")
        handle.finished.connect(self._on_done)
        handle.failed.connect(lambda msg, _tb: self.page.stats.setText(f"견주지 못했습니다: {msg}"))
        handle.ended.connect(self.prec.refresh)
        self.update_actions()

    def _on_done(self, res) -> None:
        self.result = res
        self._push_review()
        self._fill_regions()
        self.prec.acoustics.fill_model_compare()

    def go(self, step: int) -> None:
        t = self.page.regions
        n = t.topLevelItemCount()
        if n:
            i = t.indexOfTopLevelItem(t.currentItem()) if t.currentItem() is not None else (-1 if step > 0 else 0)
            t.setCurrentItem(t.topLevelItem((i + step) % n))

    def on_action(self, key: str) -> None:
        w, g = self.w, self.current()
        if key == "run":
            self.run()
        elif key in ("prev", "next"):
            self.go(-1 if key == "prev" else 1)
        elif key == "review":
            w.show_side_panel(w.review.panel)
            i = w.review.panel.category.findData("pitch")
            w.review.panel.category.setCurrentIndex(max(0, i))
        elif key == "syllables":
            self.find_syllables()
        elif key == "suggestions":
            w.show_side_panel(w.suggest.panel)
            w.suggest.panel.type_filter.setCurrentIndex(max(0, w.suggest.panel.type_filter.findData("syllable")))
        elif g is None:
            return
        elif key == "loop":
            w.listening.set_region(max(0.0, g.start - 0.3), g.end + 0.3, enable=True, play=True)
        elif key == "reanalyse":
            self.reanalyse(g)
        elif key in ("checked", "ignored", "open"):
            rows, R = self._review_rows()
            it = next(i for x, i, _s in rows if x is g)
            w.doc.set_review_state(R.mark(w.doc.project.review, [it], key), f"검토: {R.STATUSES[key]}")
        elif key == "adopt":
            rid = self.page.model.currentData()
            self.adopt(g, rid, "user", ())
        elif key == "adopt_rec":
            rec = g.recommendation or {}
            if rec.get("run_id"):
                self.adopt(g, rec["run_id"], "recommend", tuple(rec.get("reasons") or ()))
        elif key == "unadopt":
            pol = self.policy
            for i in reversed(range(len(pol.regions))):
                r = pol.regions[i]
                if min(r.end, g.end) > max(r.start, g.start):
                    pol = pol.without_region(i)
            self._set_policy(pol)
            self._fill_regions()

    def adopt(self, g, run_id: str, origin: str, reasons: tuple) -> None:
        run = self.prec.run_by_id(run_id)
        if run is None:
            self.page.detail.setText("이 결과 파일을 찾을 수 없습니다. 교차 검증을 다시 하세요.")
            return
        self._set_policy(self.policy.with_region(PP.RegionChoice(g.start, g.end, run.model_id, run_id, origin, reasons)))
        self._fill_regions()
        self.w.statusBar().showMessage(f"{g.start:.2f}–{g.end:.2f}s를 {run.label}(으)로 정했습니다. '목적별'에서 합성 곡선을 고르면 쓰입니다.", 6000)

    def reanalyse(self, g) -> None:
        models = tuple(m for m in PR.MODEL_IDS if m in self.prec.usable and any(r.model_id == m and r.run_id in g.run_ids for r in self.prec.runs))
        if not models:
            return
        handle = self.w.session.run_pitch_models(models, (max(0.0, g.start - 0.2), g.end + 0.2), False, self.w.inspector.analysis.settings().device)
        if handle is None:
            return
        handle.finished.connect(lambda out: self.page.detail.setText(
            f"{g.start:.2f}–{g.end:.2f}s를 다시 분석했습니다: " + ", ".join(r.label for r in out.runs) + ". '피치 모델' 목록에 따로 저장했습니다."))
        handle.failed.connect(lambda msg, _tb: self.page.detail.setText(f"다시 분석하지 못했습니다: {msg}"))
        handle.ended.connect(self.prec.refresh)

    # --- 음절 ----------------------------------------------------------------------------

    def find_syllables(self) -> int:
        from datetime import datetime, timezone

        from amp.compare import suggestions as S
        from amp.lyrics import timing_check as T

        w, res = self.w, self.prec.acoustics.res
        if res is None or w.doc.lyrics is None:
            self.page.syl_status.setText("음향 분석과 정렬된 가사가 있어야 찾을 수 있습니다.")
            return 0
        vocal = [(s, e) for c, s, e in res.frame_classes if c == "voiced"]
        breaths = [b for b in res.breaths if b.status != "rejected"]
        found, notices = T.find(w.doc.project, res.boundaries, vocal, breaths, self.result.regions if self.result is not None else ())
        old = w.doc.project.suggestions or S.SuggestionState()
        new = S.merge_syllables(old, found, datetime.now(timezone.utc).isoformat(timespec="seconds"))
        w.doc.set_suggestions(new, "음절 시간 교정 후보 찾기")
        w.review.set_extra_items(T.review_items(notices), "syllable")
        n = sum(1 for s in new.items if s.suggestion_type == "syllable" and s.status == S.PENDING)
        self.page.syl_status.setText(f"후보 {n}개를 '교정 제안'에 넣었습니다. 가사는 바꾸지 않았습니다."
                                     + (f" 자동으로 고치지 않고 알리기만 하는 것 {len(notices)}개는 '검토' 탭에 있습니다." if notices else ""))
        return n
