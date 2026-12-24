"""보호 구간 편집 (v0.7.4.2): 레인·피아노 롤 메뉴 → 문서. 메인 보컬과 화음 성부를 함께 다룬다.

- 메인 보컬: project.protect (사용자 결정) + 음향 분석이 찾은 후보. 후보는 결정하기 전까지 저장하지 않는다
- 화음: 그 구간의 HarmonyRegion.protect. 혼합 보컬에서 찾은 숨은 저절로 들어오지 않고, 가져오기를 골라야 그 성부나 모든 성부에 넣는다
- 모두 실행 취소할 수 있다 (메인은 메인 기록, 화음은 구간 기록)
"""

from __future__ import annotations

from dataclasses import replace

from PySide6.QtCore import QObject, QPoint, Qt
from PySide6.QtWidgets import QLabel, QMenu

from amp.app.widgets.keyboard import KEYBOARD_WIDTH
from amp.app.widgets.protect_lane import ProtectLane
from amp.core import protect as PT
from amp.core.errors import EditError

ADD = ((PT.BREATH, "호흡"), (PT.REST, "쉼표"), (PT.PHRASE, "프레이즈 경계"), (PT.CUSTOM, "보호 구간"))


class ProtectController(QObject):
    def __init__(self, window) -> None:
        super().__init__(window)
        w = self.w = window
        self.lane = ProtectLane(w.timeline)
        self.label = QLabel("보호")
        self.label.setFixedWidth(KEYBOARD_WIDTH)
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label.setProperty("role", "secondary")
        w.center_grid.addWidget(self.label, 7, 0)
        w.center_grid.addWidget(self.lane, 7, 1)
        self.act_lane = w._action("보호 구간 레인 (호흡·쉼표)", self._show_lane, checkable=True)
        self.act_lane.setToolTip("내보낼 때 음표를 늘이거나 합치지 않을 자리를 보여 주고 고칩니다")
        self._show_lane(False, save=False)
        self.lane.addRequested.connect(lambda a, b, k: self.add(a, b, k))
        self.lane.timesChanged.connect(self.set_times)
        self.lane.loopRequested.connect(lambda a, b: w.listening.loop_range(a, b))
        self.lane.actionRequested.connect(lambda k, ids: self.confirm(ids) if k == "confirm" else self.delete(ids))
        self.lane.menuRequested.connect(self._lane_menu)
        w.doc.protectChanged.connect(self.refresh)
        w.doc.projectReset.connect(self.refresh)
        if str(w.settings.value("view/protect_lane", "")) == "1":
            self.act_lane.setChecked(True)

    # --- 상태 ---------------------------------------------------------------------

    @property
    def _harmony(self) -> bool:
        return self.w.harmony.active and self.w.harmony.current() is not None

    def _voice(self) -> str:
        return self.w.harmony.voice_id if self._harmony else ""

    def state(self) -> PT.ProtectState:
        return self.w.harmony.current().protect if self._harmony else (self.w.doc.project.protect or PT.ProtectState())

    def auto(self) -> tuple[PT.Span, ...]:
        """메인 보컬의 자동 후보 (음향 분석 결과). 화음 성부에는 없다."""
        return PT.candidates(self.w.precision.acoustics.res) if getattr(self.w, "precision", None) is not None else ()

    def main_spans(self) -> tuple[PT.Span, ...]:
        """메인 보컬: 사용자가 정한 것 + 결정하지 않은 후보. 내보내기도 이것을 쓴다."""
        return PT.effective(self.w.doc.project.protect, self.auto())

    def spans(self) -> tuple[PT.Span, ...]:
        """지금 편집하는 화면의 구간 (화음이면 고른 성부에 걸린 것)."""
        if self._harmony:
            return tuple(s for s in self.state().spans if s.applies_to(self._voice()))
        return self.main_spans()

    def get(self, span_id: str) -> PT.Span | None:
        return next((s for s in self.spans() if s.span_id == span_id), None)

    # --- 편집 ---------------------------------------------------------------------

    def _commit(self, new: PT.ProtectState, text: str) -> bool:
        if new == self.state():
            return False
        if self._harmony:
            self.w.harmony.push(replace(self.w.harmony.current(), protect=new), text)
        else:
            self.w.doc.set_protect(new, text)
        return True

    def _guard(self, fn):
        try:
            return fn()
        except EditError as e:
            self.w._show_status_error(str(e))
            return None

    def add(self, a: float, b: float, kind: str = PT.BREATH) -> str | None:
        def run():
            if self._harmony:
                r = self.w.harmony.current()
                a2, b2 = max(a, r.start), min(b, r.end)
                if b2 <= a2:
                    raise EditError("화음 구간 밖에는 보호 구간을 넣을 수 없습니다.")
                s = PT.new_span(a2, b2, kind, (self._voice(),))
            else:
                s = PT.new_span(a, b, kind)
            self._commit(self.state().put(s), f"{PT.KIND_LABELS[kind]} 보호 추가")
            self.lane.select([s.span_id])
            if not self.act_lane.isChecked():
                self.act_lane.setChecked(True)
            return s.span_id

        return self._guard(run)

    def _change(self, ids, text: str, fn) -> None:
        def run():
            new, keep = self.state(), []
            for s in [s for i in ids if (s := self.get(i)) is not None]:
                out = fn(s)
                if out is None:
                    new = new.drop([s.span_id])
                else:
                    new = new.put(out)
                    keep.append(out.span_id)
            if self._commit(new, text):
                self.lane.select(keep)

        self._guard(run)

    def confirm(self, ids) -> None:
        self._change(ids, "보호 구간 확정", lambda s: s if s.status == PT.CONFIRMED else PT.decide(s, PT.CONFIRMED))

    def exclude(self, ids) -> None:
        self._change(ids, "보호 구간 제외", lambda s: PT.decide(s, PT.EXCLUDED))

    def delete(self, ids) -> None:
        """직접 만든 것은 지운다. 자동 후보에서 온 것은 지우면 후보로 되살아나므로 '제외'로 남긴다."""
        self._change(ids, "보호 구간 삭제", lambda s: None if s.origin is None else PT.decide(s, PT.EXCLUDED))

    def reset(self, ids) -> None:
        """자동 후보에 대한 결정을 지운다 (다시 후보가 된다)."""
        self._change(ids, "보호 구간 결정 지우기", lambda s: None if s.origin is not None else s)

    def set_kind(self, ids, kind: str) -> None:
        self._change(ids, f"보호 유형: {PT.KIND_LABELS[kind]}", lambda s: PT.decide(s, s.status, kind=kind))

    def set_times(self, span_id: str, a: float, b: float) -> None:
        self._change([span_id], "보호 구간 시각", lambda s: PT.decide(s, s.status, start=round(a, 4), end=round(b, 4)))

    def apply_voices(self, ids, everyone: bool) -> None:
        """화음: 모든 성부에 / 지금 성부에만."""
        v = () if everyone else (self._voice(),)
        self._change(ids, "모든 성부에 적용" if everyone else "이 성부에만 적용", lambda s: replace(s, voice_ids=v))

    def import_main(self, everyone: bool, with_candidates: bool) -> int:
        """메인 보컬의 호흡·쉼표를 이 화음 구간으로 베낀다. 여러 사람이 섞인 소리에서 찾은 것이므로 사용자가 골라야 한다."""
        r = self.w.harmony.current()
        new, n, me = self.state(), 0, self._voice()
        for s in PT.split_apply(self.main_spans(), True, with_candidates, with_candidates):
            a, b = max(s.start, r.start), min(s.end, r.end)
            if b - a < PT.MIN_SPAN_S or any(x.kind == s.kind and x.applies_to(me) and PT.same_place((x.start, x.end), (a, b)) >= PT.MATCH for x in new.spans):
                continue
            new = new.put(replace(PT.new_span(a, b, s.kind, () if everyone else (me,)), source=f"main:{s.source}", user_edited=False, version=s.version))
            n += 1
        if n:
            self._commit(new, f"메인 보컬의 보호 구간 {n}개 가져오기")
        self.w.statusBar().showMessage(f"보호 구간 {n}개를 {'모든 성부' if everyone else '이 성부'}에 넣었습니다." if n else "가져올 보호 구간이 없습니다 (이미 있는 자리는 건너뜁니다).", 5000)
        return n

    # --- 화면 ---------------------------------------------------------------------

    def _show_lane(self, on: bool, save: bool = True) -> None:
        self.lane.setVisible(on)
        self.label.setVisible(on)
        if save:
            self.w.settings.setValue("view/protect_lane", "1" if on else "")
            self.refresh()

    def refresh(self) -> None:
        if getattr(self.w, "protect", None) is not self:
            return  # 창을 만드는 중
        spans = self.spans()
        self.lane.set_spans(spans)
        shown = self.act_lane.isChecked()
        bands = lambda ss: [s for s in ss if s.status == PT.CONFIRMED or (shown and s.status == PT.CANDIDATE)]  # noqa: E731
        self.w.view.roll.set_protect_spans(bands(self.main_spans() if self._harmony else spans))
        self.w.harmony.set_protect_bands(bands)

    def reveal(self, span_id: str) -> None:
        s = self.get(span_id)
        if s is not None:
            self.act_lane.setChecked(True)
            self.lane.select([span_id])
            self.w.reveal_time(s.start)

    def fill_menu(self, menu: QMenu, span: tuple[float, float] | None, t: float) -> None:
        """피아노 롤 오른쪽 클릭 메뉴에 붙인다. span: 고른 음표 사이의 빈틈이나 반복 구간."""
        sub = menu.addMenu("보호 구간")
        gap = self._gap_at(t)
        for a_b, where in ((gap, "이 빈틈"), (span, "고른 구간")):
            if a_b is None or a_b[1] - a_b[0] < PT.MIN_SPAN_S:
                continue
            for k, name in ADD:
                sub.addAction(f"{where}: {name} ({a_b[0]:.2f}~{a_b[1]:.2f}초)", lambda k=k, x=a_b: self.add(x[0], x[1], k))
            sub.addSeparator()
        hit = [s for s in self.spans() if s.start <= t <= s.end and s.status != PT.EXCLUDED]
        if hit:
            self._span_actions(sub, [s.span_id for s in hit])
            sub.addSeparator()
        if self._harmony:
            self._import_actions(sub)
        sub.addAction(self.act_lane)

    def _gap_at(self, t: float) -> tuple[float, float] | None:
        """t를 품은 음표 사이 빈틈."""
        ns = sorted(self.w.roll_doc().score.notes(), key=lambda n: n.start)
        if any(n.start <= t < n.end for n in ns):
            return None
        before, after = max((n.end for n in ns if n.end <= t), default=None), min((n.start for n in ns if n.start > t), default=None)
        return None if before is None or after is None or after - before > 5.0 else (before, after)

    def _span_actions(self, m: QMenu, ids: list[str]) -> None:
        ss = [s for i in ids if (s := self.get(i)) is not None]
        a = m.addAction("확정", lambda: self.confirm(ids))
        a.setEnabled(any(s.status != PT.CONFIRMED for s in ss))
        a = m.addAction("제외", lambda: self.exclude(ids))
        a.setEnabled(any(s.status != PT.EXCLUDED for s in ss))
        if any(s.origin is not None and not s.span_id.startswith("auto:") for s in ss):
            m.addAction("결정 지우기 (다시 후보로)", lambda: self.reset(ids))
        k = m.addMenu("유형")
        for key, name in ADD:
            x = k.addAction(name, lambda key=key: self.set_kind(ids, key))
            x.setCheckable(True)
            x.setChecked(all(s.kind == key for s in ss))
        if self._harmony:
            m.addAction("모든 성부에 적용", lambda: self.apply_voices(ids, True)).setEnabled(any(s.voice_ids for s in ss))
            m.addAction("이 성부에만 적용", lambda: self.apply_voices(ids, False)).setEnabled(any(s.voice_ids != (self._voice(),) for s in ss))
        m.addAction("반복 듣기", lambda: self.w.listening.loop_range(min(s.start for s in ss), max(s.end for s in ss)))
        m.addAction("삭제", lambda: self.delete(ids))

    def _import_actions(self, m: QMenu) -> None:
        sub = m.addMenu("메인 보컬의 호흡·쉼표 가져오기")
        sub.addAction("확정한 것을 이 성부에", lambda: self.import_main(False, False))
        sub.addAction("확정한 것을 모든 성부에", lambda: self.import_main(True, False))
        sub.addAction("후보까지 이 성부에", lambda: self.import_main(False, True))
        sub.addAction("후보까지 모든 성부에", lambda: self.import_main(True, True))

    def _lane_menu(self, ids: list, t: float, pos: QPoint) -> None:
        menu = self.build_lane_menu(ids, t)
        menu.exec(pos)

    def build_lane_menu(self, ids: list, t: float) -> QMenu:
        m = QMenu(self.lane)
        if ids:
            self._span_actions(m, ids)
        else:
            gap = self._gap_at(t)
            for k, name in ADD:
                a = m.addAction(f"이 빈틈 보호: {name}", lambda k=k: self.add(gap[0], gap[1], k))
                a.setEnabled(gap is not None)
            if self._harmony:
                self._import_actions(m)
        return m
