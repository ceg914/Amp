"""'가사 인식' 쪽의 동작 (v0.7.6): 성부마다 쓸 소리를 보여 주고, 초안을 만들고, 고른 줄만 작업본에 넣는다.

- 어떤 소리를 쓸지는 여기서 고른 분리 결과와 구간의 슬롯 대응만으로 정한다. '음원 분리' 쪽에서 지금 듣는 것과는 상관없다
- 초안은 끝나는 대로 프로젝트에 보관된다. 작업본은 사용자가 '고른 줄을 작업본에 넣기'를 누를 때만, 실행 취소 한 번으로 바뀐다
- 모델이 없으면 받지 않고 물어본다. 다른 소리로 대신하지 않는다
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime

from PySide6.QtCore import QObject, Qt
from PySide6.QtWidgets import QMessageBox

from amp.app import recognizer_dialog as RD
from amp.app.widgets import separation_page as SPG
from amp.app.widgets import voice_lyrics_page as VP
from amp.app.widgets.harmony_panel import row_data, set_warning
from amp.core.errors import AmpError, EditError
from amp.engine.harmony import align_risk as AR
from amp.engine.harmony import lyric_leak as LL
from amp.engine.harmony import lyric_plan as LP
from amp.engine.harmony import range_align as RA
from amp.engine.harmony import voice_input as VI
from amp.engine.harmony import voice_jobs as VJ
from amp.engine.harmony import voice_lyrics as VLY
from amp.lyrics import budget as BG
from amp.lyrics import draft as DR
from amp.lyrics import recognizers as RC
from amp.project import separation_fix as SF
from amp.project import voice_lyrics as VS

WHISPER_TEXT = "Whisper turbo (약 1.6GB, MIT)"
MMS_TEXT = "MMS 강제 정렬 (약 1.2GB, CC BY-NC 4.0 비상업적 이용)"


class VoiceLyricsController(QObject):
    def __init__(self, ctl) -> None:
        super().__init__(ctl)
        self.ctl, self.w = ctl, ctl.w
        self.page = VP.VoiceLyricsPage()
        self.handle = None
        self.inputs: dict[str, VI.VoiceInput] = {}
        self.items: list[DR.Draft] = []
        self.draft: DR.Draft | None = None
        self.plan: LP.Plan | None = None
        self.on: set[str] = set()  # 넣기로 고른 줄
        self.touched: set[str] = set()  # 이 초안에서 직접 고르거나 뺀 줄. 자동 판정이 건드리지 않는다
        self.leaks: dict[str, LL.Verdict] = {}  # 줄 id → 누설 판정 (지금 초안)
        self.risk_at = -1  # 보고 있는 의심 구간의 순번
        self.pins: dict[str, float] = {}  # 직접 정한 시작점 (음절 id → 원곡 초). 다시 맞추기 전까지 여기에만 있다
        self._lane = None  # 전후 표시를 그려 둔 가사 줄
        self.confirmed: set[str] = set()  # 듣고 확인한 대응
        self.heard: set[str] = set()
        self._sid = ""  # 직접 고른 분리 결과
        self._picked: set[str] | None = None  # 직접 고른 성부. None이면 편집하는 성부를 따른다
        self._folder = self._region = None
        self._hearing: tuple | None = None
        self._busy = False
        self._filling = False
        for c, key in ((self.page.minutes, "voice_lyrics/minutes"), (self.page.retries, "voice_lyrics/retries"), (self.page.second, "voice_lyrics/second")):
            try:
                at = c.findData(int(self.w.settings.value(key, c.currentData())))
            except (TypeError, ValueError):
                at = -1
            if at >= 0:
                c.setCurrentIndex(at)
            c.activated.connect(lambda _i, c=c, key=key: self.w.settings.setValue(key, c.currentData()))
        self._connect()

    def _connect(self) -> None:
        p = self.page
        p.choiceChanged.connect(self._on_choice)
        p.source.activated.connect(lambda _i: self._choose_source(p.source.currentData() or ""))
        p.planChanged.connect(self._on_checks)
        p.hear.clicked.connect(self.hear)
        p.confirm.clicked.connect(self.confirm)
        p.fix_map.clicked.connect(self.open_slots)
        p.models.clicked.connect(self.open_models)
        p.choose_model.clicked.connect(self.choose_model)
        p.run.clicked.connect(lambda: self.run())
        p.common.clicked.connect(self.run_common)
        p.cancel.clicked.connect(lambda: self.handle is not None and self.handle.cancel())
        p.drafts.activated.connect(lambda _i: self.open_draft(p.drafts.currentData() or ""))
        p.into.activated.connect(lambda _i: self._make_plan())
        p.part.activated.connect(lambda _i: self._make_plan())
        p.remove.clicked.connect(self.remove)
        p.compare.clicked.connect(self.compare)
        p.only_review.toggled.connect(lambda _on: self._show_rows())
        p.link.toggled.connect(lambda _on: self._show_counts())
        p.plan.itemSelectionChanged.connect(self._show_why)
        p.plan.cellDoubleClicked.connect(lambda _r, _c: self.loop_row())
        p.loop.clicked.connect(self.loop_row)
        p.spots.cellDoubleClicked.connect(lambda _r, _c: self.loop_spot())
        p.risk_prev.clicked.connect(lambda: self.step_risk(-1))
        p.risk_next.clicked.connect(lambda: self.step_risk(1))
        p.pin_here.clicked.connect(self.pin_here)
        p.pin_clear.clicked.connect(self.clear_pins)
        p.refit.clicked.connect(self.refit)
        p.only_changed.clicked.connect(self.pick_changed)
        p.go_back.clicked.connect(lambda: self.draft is not None and self.open_draft(str(self.draft.info.get("from") or "")))
        p.leak_run.clicked.connect(self.find_leaks)
        p.leaks.itemSelectionChanged.connect(self._show_leak)
        p.leaks.cellDoubleClicked.connect(lambda _r, _c: self.hear_leak(False))
        p.leak_mine.clicked.connect(lambda: self.hear_leak(False))
        p.leak_other.clicked.connect(lambda: self.hear_leak(True))
        p.leak_pick.clicked.connect(self.toggle_leak)
        p.leak_give.clicked.connect(self.give_leak)
        p.keep.clicked.connect(lambda: self.open_draft(""))
        p.apply.clicked.connect(lambda: self.apply())

    # --- 상태 -------------------------------------------------------------------------------

    def project_closed(self) -> None:
        self.handle = self._hearing = None
        self.confirmed, self.heard, self._sid, self._picked = set(), set(), "", None
        self.page.status.setText("")
        self.reload()

    def reload(self, keep: str = "") -> None:
        """보관한 초안을 폴더에서 다시 읽는다."""
        self._folder = self.w.session.folder
        r = self.ctl.current()
        self._region = r.region_id if r is not None else None
        warnings: list[str] = []
        self.items = VS.listing(self._folder.paths.harmony, r.region_id, warnings) if self._folder is not None and r is not None else []
        for x in warnings:
            self.ctl.message(x)
        self.draft = next((d for d in self.items if d.draft_id == keep), None)
        self._fill_drafts()
        self._make_plan()
        self.refresh()

    def sources(self) -> list:
        """이 구간과 시간이 겹치는 분리 결과. 원본이 먼저다."""
        r = self.ctl.current()
        near = [s for s in self.ctl.sep.items if r is not None and min(r.end, s.end) - max(r.start, s.start) > 0.03]
        now = self.ctl.sep.sep
        return sorted(near, key=lambda s: (isinstance(s, SF.Fixed), now is None or s.folder != now.folder))

    def source(self):
        """쓸 분리 결과. 경계 보정본은 직접 골랐을 때만."""
        xs = self.sources()
        return next((s for s in xs if s.sid == self._sid), next((s for s in xs if not isinstance(s, SF.Fixed)), None))

    def _choose_source(self, sid: str) -> None:
        self._sid = sid
        self.refresh()

    def span(self) -> tuple[float | None, float | None]:
        loop = self.w.player.loop_region
        return loop if self.page.span.currentData() == VP.LOOP and loop is not None else (None, None)

    def input_of(self, vid: str) -> VI.VoiceInput:
        r, s, (a, b) = self.ctl.current(), self.source(), self.span()
        if s is None:
            return VI.resolve(r, vid, None, None, start=a, end=b)
        res = self.ctl.sep.f0(s)
        f0 = {x["slot"]: res.voice(x["voice_id"]) for x in res.meta.get("slots") or () if x["voice_id"]} if res is not None else None
        return VI.resolve(r, vid, s, self.ctl.sep.map_of(s, r), start=a, end=b, wave=VI.L1 if isinstance(s, SF.Fixed) else VI.S0, f0=f0,
                          first_frame=res.start_frame if res is not None else 0, confirmed=self.confirmed)

    def voice_id(self) -> str:
        """표에서 고른 성부. 없으면 편집하는 성부."""
        return row_data(self.page.voices) or self.ctl.voice_id

    def chosen(self) -> list[str]:
        r = self.ctl.current()
        if r is None:
            return []
        return [v.voice_id for v in r.voices if v.voice_id in (self._picked if self._picked is not None else {self.ctl.voice_id})]

    def open_for(self, vid: str, kind: str) -> None:
        """이 쪽을 열고 그 성부만 고른다. 전에 고른 성부가 남아 있으면 엉뚱한 성부에서 돌게 된다."""
        self.ctl.show_page(self.page)
        self.refresh()
        self._picked = {vid}
        ids = [v.voice_id for v in self.ctl.current().voices]
        self.page.voices.selectRow(ids.index(vid))
        self.page.job.setCurrentIndex(self.page.job.findData(kind))
        self.refresh()

    # --- 보이기 -------------------------------------------------------------------------------

    def refresh(self) -> None:
        r = self.ctl.current()
        if self.w.session.folder is not self._folder or (r.region_id if r is not None else None) != self._region:
            self._picked = None
            self.reload()
            return
        p, self._filling = self.page, True
        try:
            src, xs = self.source(), self.sources()
            p.source.clear()
            for s in xs:
                p.source.addItem(f"{VI.WAVES[VI.L1 if isinstance(s, SF.Fixed) else VI.S0]} · {self.ctl.sep._label(s)}", s.sid)
            if not xs:
                p.source.addItem("이 구간의 분리 결과가 없습니다", "")
            p.source.setCurrentIndex(max(0, p.source.findData(src.sid if src is not None else "")))
            keep, on = self.voice_id(), self.chosen()
            self.inputs = {v.voice_id: self.input_of(v.voice_id) for v in (r.voices if r is not None else ())}
            rows = [(v.name, self.inputs[v.voice_id].label, VP.NONE if self.inputs[v.voice_id].problem else VP.CHECK if self.inputs[v.voice_id].hold else VP.READY) for v in (r.voices if r is not None else ())]
            ids = [v.voice_id for v in (r.voices if r is not None else ())]
            p.show_voices(rows, ids, [i in on for i in ids])
            p.voices.selectRow(ids.index(keep) if keep in ids else 0)
        finally:
            self._filling = False
        self._show_input()
        self.refresh_models()
        self.check_plan()

    def _on_choice(self) -> None:
        if self._filling:
            return
        on = set(VP.checked(self.page.voices))
        if on != set(self.chosen()):
            self._picked = on
        if self.page.sender() is self.page.voices:
            self._show_input()
            self._sync()
        else:
            self.refresh()

    def _show_input(self) -> None:
        p, inp = self.page, self.inputs.get(self.voice_id())
        kind = p.job.currentData()
        p.job_hint.setText(VP.JOB_HINTS[kind])
        p.form.setRowVisible(p.target, kind == DR.ALIGN)
        for row in (p.language, p.model_row, p.minutes, p.retries, p.second):
            p.form.setRowVisible(row, kind == DR.ASR)
        if inp is None:
            p.detail.setText("화음 구간을 먼저 만드세요.")
            set_warning(p.doubt, "")
        else:
            lines = [inp.problem] if inp.problem else [inp.summary() + (f" · {VP.LANGUAGES[p.language.currentData()]}" if kind == DR.ASR else "") + f" · {VP.JOBS[kind]}", *inp.notes]
            if p.span.currentData() == VP.LOOP and self.w.player.loop_region is None:
                lines.append("반복 구간이 없어 화음 구간 전체를 씁니다.")
            p.detail.setText("\n".join(lines))
            set_warning(p.doubt, "이 소리가 이 성부의 것인지 먼저 들어 보세요.\n" + "\n".join("· " + d for d in inp.doubts) if inp.hold else "")
        self._sync()

    def status_of(self) -> tuple[bool, bool, str]:
        """(인식할 수 있음, 정렬할 수 있음, 글). 패키지와 파일이 있는지만 본다."""
        s = self.w.session.lyrics_install_status()
        asr = s["whisper"] and s["torch"] and any(m in ("large-v3-turbo", "large-v3") for m in s["whisper_models"])
        mms = s["torch"] and s["mms"]
        lines = ["가사 인식: " + ("실행할 수 있음" if asr else "패키지가 없습니다 (openai-whisper, torch)" if not (s["whisper"] and s["torch"]) else "모델 없음. 실행할 때 받을지 물어봅니다"),
                 "시간 정렬: " + ("실행할 수 있음" if mms else "패키지가 없습니다 (torch)" if not s["torch"] else "모델 없음. 실행할 때 받을지 물어봅니다")]
        return asr, mms, "\n".join(lines)

    def refresh_models(self) -> None:
        self.page.model_state.setText(self.status_of()[2])

    def open_models(self) -> None:
        self.w.show_model_manager("mms_fa" if self.page.job.currentData() == DR.ALIGN else "whisper")
        self.refresh_models()

    def update_actions(self, busy: bool) -> None:
        self._busy = busy
        self._sync()

    def _sync(self) -> None:
        p, inp = self.page, self.inputs.get(self.voice_id())
        c = RD.load(self.w.settings)
        p.recognizer.setText(c.spec.name + ("" if c.key == RC.WHISPER else f" · {RD.quick(c).text}"))
        ok = self.w.session.folder is not None and not self._busy
        usable = inp is not None and not inp.problem
        p.run.setEnabled(ok and bool(self.chosen()))
        p.common.setEnabled(ok and self.source() is not None)
        p.cancel.setEnabled(self.handle is not None)
        p.hear.setEnabled(usable)
        p.hear.setText("듣기 끄기" if usable and self._hearing == (inp.sid, inp.slot) else "이 소리 듣기")
        p.confirm.setEnabled(usable and inp.hold and inp.stamp in self.heard)
        p.confirm.setText("✓ 확인함" if usable and inp.doubts and not inp.hold else "이 성부가 맞음")
        p.fix_map.setEnabled(self.source() is not None)
        fresh = self.plan is not None and not p.stale.text()
        p.apply.setEnabled(fresh and bool(self.on))
        p.keep.setEnabled(self.draft is not None)
        p.remove.setEnabled(self.draft is not None and not self._busy)
        p.compare.setEnabled(self.draft is not None and self.draft.kind != DR.BOUNDS and any(self._comparable(d) for d in self.items))
        p.loop.setEnabled(row_data(p.plan) is not None)
        p.leak_run.setEnabled(ok and self.handle is None)
        d, spots = self.draft, self.suspects()
        fix = d is not None and d.kind == DR.ALIGN and not p.stale.text()
        p.risk_prev.setEnabled(self.risk_at > 0)
        p.risk_next.setEnabled(self.risk_at + 1 < len(spots))
        p.pin_here.setEnabled(fix and bool(p.pin_of.currentData()))
        p.pin_clear.setEnabled(bool(self.pins))
        p.refit.setEnabled(fix and ok and self.handle is None and (bool(self.focus()) or bool(self.pins)))
        changed = d is not None and bool(d.info.get("changed"))
        p.only_changed.setEnabled(changed and self.plan is not None)
        p.go_back.setEnabled(d is not None and any(x.draft_id == d.info.get("from") for x in self.items))

    # --- 듣고 확인하기 ---------------------------------------------------------------------------

    def hear(self) -> None:
        inp, sep = self.inputs.get(self.voice_id()), self.ctl.sep
        if inp is None or inp.problem:
            return
        if self._hearing == (inp.sid, inp.slot):
            self._hearing = None
            sep.page.listen.setCurrentIndex(sep.page.listen.findData(SPG.OFF))
            sep.listen.set_mix(inp.slot, {"solo": False})
            self.w.player.pause()
        else:
            self._solo(inp.sid, inp.slot, len(inp.separation.slots))
            self.heard.add(inp.stamp)
            self.w.listening.set_region(inp.start, inp.end, enable=True, play=True)
        self._sync()

    def _solo(self, sid: str, slot: int, n: int) -> None:
        """분리 파형 하나만 들리게 한다."""
        sep = self.ctl.sep
        sep.select(sid)
        for i in range(n):
            sep.listen.set_mix(i, {"solo": i == slot, "mute": False})
        sep.page.listen.setCurrentIndex(sep.page.listen.findData(SPG.VOICES))
        sep.refresh_rows()
        self._hearing = (sid, slot)

    def _hear_draft(self) -> bool:
        """초안을 만든 파형만 들리게 한다. 그 분리 결과가 없으면 지금 듣던 소리 그대로다."""
        d = self.draft
        s = next((x for x in self.sources() if x.sid == d.input.get("sid")), None) if d is not None else None
        slot = d.input.get("slot") if d is not None else None
        if s is None or not isinstance(slot, int) or not 0 <= slot < len(s.slots):
            return False
        if self._hearing != (s.sid, slot):
            self._solo(s.sid, slot, len(s.slots))
        return True

    def confirm(self) -> None:
        inp = self.inputs.get(self.voice_id())
        if inp is not None and inp.stamp in self.heard:
            self.confirmed.add(inp.stamp)
            self.refresh()

    def open_slots(self) -> None:
        s = self.source()
        if s is not None:
            self.ctl.sep.select(s.sid)
            self.ctl.show_page(self.ctl.sep.page)

    def recognizer(self) -> RC.Choice | None:
        """고른 인식 모델. 기본 Whisper면 None (예전과 같은 길로 간다)."""
        c = RD.load(self.w.settings)
        return None if c.key == RC.WHISPER else c

    def choose_model(self) -> None:
        if RD.RecognizerDialog(self.w.settings, self.w).exec():
            self._sync()

    # --- 돌리기 -------------------------------------------------------------------------------

    def _allow(self, need: list[str]) -> bool | None:
        """없는 모델을 받아도 되는지 묻는다. None이면 그만둔다."""
        box = QMessageBox(QMessageBox.Icon.Question, "모델 받기", "이 작업에 필요한 모델이 이 컴퓨터에 없습니다.", parent=self.w)
        box.setInformativeText("\n".join(need) + "\n\n받아서 이어 할까요? 한 번만 받으면 됩니다. 노래와 가사는 밖으로 보내지 않습니다.")
        yes = box.addButton("받고 실행", QMessageBox.ButtonRole.AcceptRole)
        no = box.addButton("받지 않음", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(no)
        box.exec()
        return True if box.clickedButton() is yes else None

    def options(self, kind: str) -> VLY.Options | None:
        """작업 설정. 모델이 없고 받지 않기로 했으면 None."""
        ses, p = self.w.session, self.page
        asr, mms, text = self.status_of()
        st = ses.lyrics_install_status()
        allow, then = False, True
        other = self.recognizer() if kind == DR.ASR else None
        if other is not None:
            got = RD.quick(other)
            if not got.ok:
                self._say(f"{other.spec.name}: {got.text}.\n'모델 바꾸기'에서 고치거나 기본 Whisper로 바꾸세요. 다른 모델로 대신 실행하지 않았습니다.")
                return None
            asr = asr or other.spec.own_env or other.key == RC.WHISPER_LOCAL  # 기본 Whisper의 가중치는 없어도 된다
            st = {**st, "whisper": st["whisper"] or other.spec.own_env}
        if kind != DR.BOUNDS and (not st["torch"] or kind == DR.ASR and not st["whisper"]):
            self._say(text + "\n직접 입력과 음표 잇기는 지금도 됩니다.")
            return None
        if kind == DR.ASR and not asr or kind == DR.ALIGN and not mms:
            need = ([WHISPER_TEXT] if kind == DR.ASR else []) + ([MMS_TEXT] if not mms else [])
            if self._allow(need) is None:
                self._say("모델이 없어 실행하지 않았습니다. 직접 입력과 음표 잇기는 지금도 됩니다.")
                return None
            allow = True
        elif kind == DR.ASR and not mms:
            then = False  # 인식만 한다. 음절 시각이 없는 초안이 된다
        cfg = self.w.lyrics_panel.settings()
        from amp.app.session import app_data_dir

        return VLY.Options(app_data_dir("models", "whisper"), app_data_dir("models", "mms"), str(ses.folder.paths.cache), p.language.currentData(), str(cfg.get("model", "auto")),
                           self.w.inspector.analysis.settings().device, allow, True, app_data_dir("numba"), then, BG.with_total(p.minutes.currentData(), p.retries.currentData(), p.second.currentData()), other)

    def _say(self, text: str) -> None:
        self.page.status.setText(text)

    def run(self) -> None:
        r, kind = self.ctl.current(), self.page.job.currentData()
        if r is None or self.w.session.folder is None:
            self.ctl.error("프로젝트와 화음 구간을 먼저 여세요.")
            return
        skipped, ready = [], []
        for vid in self.chosen():
            inp = self.input_of(vid)
            v = r.voice(vid)
            if inp.problem:
                skipped.append(f"{v.name}: {inp.problem}")
            elif inp.hold:
                skipped.append(f"{v.name}: 이 소리가 맞는지 듣고 확인한 뒤에 할 수 있습니다")
            elif kind != DR.ASR and v.lyrics.text.is_empty:
                skipped.append(f"{v.name}: 가사가 없습니다. 먼저 입력하거나 인식하세요")
            else:
                ready.append(inp)
        if not ready:
            self._say("실행하지 않았습니다.\n" + "\n".join(skipped or ["작업할 성부를 고르세요."]))
            return
        mode, ids = (self.page.target.currentData(), None) if kind == DR.ALIGN else ("all", None)
        if mode == "selected":
            ids = tuple(self.ctl.lyrics_page.selected())
            ready = [i for i in ready if i.voice_id == self.ctl.voice_id]
            if not ids or not ready:
                self._say("'성부 가사' 쪽에서 음절을 고르고, 그 성부만 작업하도록 고르세요.")
                return
        opt = self.options(kind)
        if opt is not None:
            self._start([VJ.Job(kind, i, r, opt, mode, ids) for i in ready], skipped)

    def run_common(self) -> None:
        """나누지 않은 보컬을 인식한다. 사용자가 따로 눌렀을 때만."""
        r, s, (a, b) = self.ctl.current(), self.source(), self.span()
        if r is None:
            return
        inp = VI.common(r, s, start=a, end=b)
        if inp.problem:
            self._say(inp.problem)
            return
        ans = QMessageBox.question(self.w, "나누지 않은 보컬로 인식", "성부를 나누지 않은 보컬을 인식합니다. 여러 성부가 겹친 말이 섞이고, 어느 성부가 부른 말인지는 알 수 없습니다.\n\n"
                                   "결과는 '공통 초안'으로 따로 보관하며, 성부별 가사 인식으로 세지 않습니다. 계속할까요?",
                                   QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
        opt = self.options(DR.ASR) if ans == QMessageBox.StandardButton.Yes else None
        if opt is not None:
            self._start([VJ.Job(DR.ASR, inp, r, opt)], [])

    def _start(self, jobs: list[VJ.Job], skipped: list[str]) -> None:
        w, project, rid = self.w, self.w.doc.project, self.ctl.current().region_id
        if w.session.busy:
            self.ctl.error("다른 분석이 끝난 뒤에 실행하세요.")
            return

        def wanted(job: VJ.Job) -> str:  # 작업 스레드에서 부른다. 구간은 불변 객체라 읽기만 한다
            st = project.harmony
            now = st.region(rid) if w.doc.project is project and st is not None else None
            if now is None:
                return "그사이 프로젝트를 바꾸거나 구간을 지웠습니다"
            vid = job.inp.voice_id
            if not vid:  # 나누지 않은 보컬은 어느 성부의 것도 아니다
                return ""
            if now.index(vid) < 0:
                return "그사이 이 성부를 지웠습니다"
            if VI.traded(job.region, now, vid):
                return "그사이 다른 성부와 음표를 바꿨습니다. 이 소리가 맞는지 듣고 다시 하세요"
            return "" if self.ctl.sep.linked(job.inp.separation, rid, job.inp.slot, vid) else "그사이 이 성부에 이은 소리를 바꿨습니다"

        out: list[VJ.Outcome] = []
        h = w.session.run_voice_lyrics(jobs, out, wanted)
        if h is None:
            return
        self.handle, folder = h, w.session.folder
        self._say("준비 중…")
        h.progress.connect(lambda f, m: self.handle is h and self._say(f"{m} ({f * 100:.0f}%)"))
        h.failed.connect(lambda msg, _d: w.session.folder is folder and self._say(f"끝내지 못했습니다: {msg}\n작업본은 그대로입니다."))
        h.finished.connect(lambda _r: self._on_done(out, folder, skipped))
        h.cancelled.connect(lambda: self._on_done(out, folder, skipped, "취소했습니다. "))
        h.ended.connect(lambda: self._ended(h))
        self._sync()

    def _ended(self, h) -> None:
        if self.handle is h:
            self.handle = None
        self._sync()

    def _on_done(self, out: list, folder, skipped: list[str], head: str = "") -> None:
        if self.w.session.folder is not folder:  # 그사이 다른 프로젝트를 열었다. 끝난 초안은 원래 프로젝트에 있다
            return
        done = [o.draft for o in out if o.draft is not None]
        show = next((d for d in done if d.voice_id == self.ctl.voice_id), done[0] if done else None)
        self._say(head + VJ.summary(out) + ("\n건너뜀 · " + "\n건너뜀 · ".join(skipped) if skipped else ""))
        old, held, leak = self.draft, (self.on, self.touched, self.leaks, self.risk_at, self.pins), self.page.leak_state.text()
        self.reload(show.draft_id if show is not None else old.draft_id if old is not None else "")
        if show is None and old is not None and self.draft is not None and self.draft.items == old.items:
            self.on, self.touched, self.leaks, self.risk_at, self.pins = held  # 취소했거나 실패했다. 고른 줄, 보던 의심 구간, 직접 정한 시작을 그대로 둔다
            self._show_rows()
            self._show_risk()
            if self.leaks:
                self._show_leaks(leak)

    # --- 초안 견주고 넣기 --------------------------------------------------------------------------

    def _title(self, d: DR.Draft) -> str:
        try:
            at = datetime.fromisoformat(d.created).astimezone().strftime("%m-%d %H:%M")
        except ValueError:
            at = "?"
        return f"{d.label} · {at}"

    def _fill_drafts(self) -> None:
        c = self.page.drafts
        c.clear()
        c.addItem("초안을 고르지 않음" if self.items else "보관한 초안이 없습니다", "")
        for d in self.items:
            c.addItem(self._title(d), d.draft_id)
        c.setCurrentIndex(max(0, c.findData(self.draft.draft_id if self.draft is not None else "")))

    def open_draft(self, draft_id: str) -> None:
        self.draft = next((d for d in self.items if d.draft_id == draft_id), None)
        c = self.page.drafts
        c.setCurrentIndex(max(0, c.findData(draft_id)))
        if self.draft is not None and self.draft.common:
            self._fill_into()
        self._make_plan()

    def _fill_into(self) -> None:
        r, c = self.ctl.current(), self.page.into
        keep = c.currentData() or self.ctl.voice_id
        c.clear()
        for v in r.voices:
            c.addItem(v.name, v.voice_id)
        c.setCurrentIndex(max(0, c.findData(keep)))

    def _make_plan(self) -> None:
        """지금 작업본과 견준 표를 새로 만든다."""
        p, d, r = self.page, self.draft, self.ctl.current()
        self.plan, self.on, self.touched, self.leaks, self.risk_at, self.pins = None, set(), set(), {}, -1, {}
        p.into_row.setVisible(d is not None and d.common)
        p.part.setVisible(d is not None and d.kind == DR.BOUNDS)
        if d is not None and d.common and not p.into.count():
            self._fill_into()
        text = ""
        if d is not None and r is not None:
            try:
                self.plan = LP.make(d, r, p.into.currentData() if d.common else "", p.part.currentData())
                self.on = set(self.plan.defaults)
            except EditError as e:
                text = str(e)
        set_warning(p.stale, text)
        self._show_info()
        self._show_risk()
        self._show_leaks("")
        self._show_rows()

    def _show_info(self) -> None:
        p, d = self.page, self.draft
        p.show_spots(LP.spots(d) if d is not None else [])
        if d is None:
            p.info.setText("만든 초안을 고르면 지금 작업본과 견준 표가 나옵니다." if self.items else "")
            return
        i = d.info
        model = " + ".join(x for x in (i.get("recognizer"), i.get("aligner")) if x) or "모델 없이 파형으로"
        lines = [f"{d.input.get('label', '?')} · {d.start:.2f}~{d.end:.2f}초 · {model}" + (f" · {str(i['device']).upper()}" if i.get("device") else "") + (f" · {i['elapsed_s']:.1f}초" if i.get("elapsed_s") else "")
                 + (f" · 감지한 언어 {i['language']}" if i.get("language") else "")]
        if d.common:
            lines.append("공통 초안: 어느 성부가 부른 말인지 확인하지 않았습니다.")
        now = self.inputs.get(d.voice_id)
        if now is not None and now.sha256 and d.input.get("sid") == now.sid and d.input.get("sha256") != now.sha256:
            lines.append("이 초안을 만든 소리가 지금 보관한 파형과 다릅니다.")
        lines += list(d.warnings)
        p.info.setText("\n".join(lines))

    def rows(self) -> list[LP.Row]:
        if self.plan is None:
            return []
        return list(self.plan.review if self.page.only_review.isChecked() else self.plan.rows)

    def _show_rows(self) -> None:
        self.page.show_plan(self.rows(), self.on)
        self._show_why()
        self._show_counts()

    def _on_checks(self) -> None:
        shown = {r.key for r in self.rows()}
        now = (self.on - shown) | set(VP.checked(self.page.plan))
        self.touched |= now ^ self.on
        self.on = now
        self._show_counts()

    def _show_why(self) -> None:
        key = row_data(self.page.plan)
        r = self.plan.row(key) if self.plan is not None and key else None
        text = ""
        if r is not None:
            text = f"{LP.MARKS[r.kind]} {LP.LABELS[r.kind]}: '{r.text}'" + (f" ← '{r.before}'" if r.before else "")
            if r.new is not None:
                text += (f"\n{r.old[0]:.2f}~{r.old[1]:.2f}초 →" if r.old is not None else "\n") + f" {r.new[0]:.2f}~{r.new[1]:.2f}초"
            leak = self.leaks.get(r.key)
            text += f"\n· {leak.label}: {leak.why}" if leak is not None and leak.kind == LL.LEAK else ""
            text += "".join(f"\n· {x}" for x in r.why) + ("" if self.draft.kind == DR.BOUNDS else "\n" + VP.score_text(r, self.draft.kind == DR.ASR))
        self.page.why.setText(text)
        if self.draft is not None and self.draft.kind == DR.ALIGN:
            self._show_risk()
        else:
            self._sync()

    # --- 크게 어긋났을 구간 (v0.8.1) ------------------------------------------------------------------

    def suspects(self) -> list[dict]:
        """이 초안에서 크게 어긋났을 구간. 여기 없는 음절도 틀릴 수 있다."""
        d = self.draft
        return [] if d is None or d.kind == DR.BOUNDS else sorted((r for r in d.reasons if r["kind"] == AR.RISK and r.get("ids")), key=lambda r: r["start"])

    def selected(self) -> list[str]:
        """표에서 고른 음절."""
        t = self.page.plan
        return [t.item(i.row(), 0).data(Qt.ItemDataRole.UserRole) for i in t.selectionModel().selectedRows()] if t.selectionModel() is not None else []

    def focus(self) -> list[str]:
        """다시 맞출 음절. 보고 있는 의심 구간이고, 표에서 그 밖의 음절을 골랐으면 고른 음절이다. 하나만 골랐으면 그 줄 전체. 놓친 자리가 더 많아서 의심 구간이 아니어도 고칠 수 있어야 한다."""
        d, rows = self.draft, self.suspects()
        if d is None or d.kind != DR.ALIGN:
            return []
        risk = list(rows[self.risk_at]["ids"]) if 0 <= self.risk_at < len(rows) else []
        picked = [i for i in self.selected() if i in d.lyrics.text.index]
        if not picked or set(picked) <= set(risk):
            return risk
        if len(picked) == 1:
            line = next((x for x in d.lyrics.text.lines if any(s.id == picked[0] for w in x.words for s in w.syllables)), None)
            here = {it["id"] for it in d.items}
            picked = [s.id for w in line.words for s in w.syllables if s.id in here] if line is not None else picked
        order = {s.id: k for k, s in enumerate(d.lyrics.text.syllables)}
        return sorted(picked, key=order.__getitem__)

    def step_risk(self, by: int) -> None:
        rows = self.suspects()
        if not rows:
            return
        self.risk_at = min(len(rows) - 1, max(0, self.risk_at + by))
        r = rows[self.risk_at]
        self._show_risk()
        keys = [x.key for x in self.rows()]
        at = next((i for i in r["ids"] if i in keys), None)
        if at is not None:
            self.page.plan.selectRow(keys.index(at))
        else:  # 표에 없는 자리다. 앞에 골라 둔 줄이 다시 맞출 구간으로 남지 않게 한다
            self.page.plan.clearSelection()
            self._show_risk()
        self._go(max(0.0, r["start"] - 0.4), r["end"] + 0.4)

    def _show_risk(self) -> None:
        p, d, rows = self.page, self.draft, self.suspects()
        fixed = d is not None and bool(d.info.get("changed"))
        p.risk_box.setVisible(d is not None and d.kind != DR.BOUNDS and not d.common and (bool(rows) or fixed or d.kind == DR.ALIGN))
        r = rows[self.risk_at] if 0 <= self.risk_at < len(rows) else None
        ids = self.focus()
        mine = bool(ids) and (r is None or set(ids) != set(r["ids"]))  # 사용자가 표에서 직접 고른 구간
        head = f"크게 어긋났을 구간 {len(rows)}곳" if rows else "크게 어긋났다고 볼 구간이 없습니다"
        if mine:
            its = [it["new"] for it in d.items if it["id"] in set(ids) and it["new"][0] is not None]
            head = f"직접 고른 구간 {len(ids)}음절" + (f" · {min(x[0] for x in its):.2f}~{max(x[1] for x in its):.2f}초" if its else "") + f" · '{''.join(d.lyrics.text.syllable(i).text for i in ids)[:16]}'"
        elif r is not None:
            head = f"{self.risk_at + 1}/{len(rows)} · {r['start']:.2f}~{r['end']:.2f}초 · '{r['text'][:16]}'"
        elif fixed and d.info.get("range"):
            head = f"{d.info['range'][0]:.2f}~{d.info['range'][1]:.2f}초를 다시 맞춘 초안 · 남은 의심 구간 {len(rows)}곳"
        p.risk_state.setText(head)
        why = "이 구간만 다시 맞춥니다. 틀린 음절의 시작을 직접 정하면 더 잘 맞습니다." if mine else r["why"] if r is not None else "'다음'을 누르면 그 자리로 가서 반복합니다. 자동 판단이라 맞는 자리가 들어 있을 수 있고, 여기 없는 자리도 틀릴 수 있습니다." if rows else ""
        if not mine and d is not None and d.kind == DR.ALIGN:
            why += "\n표시가 없는 자리도 위의 표에서 음절을 고르면 같은 방법으로 고칩니다. 하나를 고르면 그 줄 전체, Shift를 누르고 고르면 이어진 음절입니다."
        if d is not None and d.kind == DR.ASR and rows:
            why += "\n받아쓴 초안에서는 듣기만 합니다. 작업본에 넣은 뒤 '기존 가사 시간 맞추기'에서 구간을 고칠 수 있습니다."
        if self.pins:
            text = d.lyrics.text
            why += "\n직접 정한 시작: " + ", ".join(f"'{text.syllable(i).text}' {t:.2f}초" for i, t in sorted(self.pins.items(), key=lambda x: x[1]) if i in text.index)
        p.risk_why.setText(why)
        keep = p.pin_of.currentData()
        p.pin_of.clear()
        if d is not None and d.kind == DR.ALIGN:
            ids = ids or [i for i in d.info.get("changed") or () if i in d.lyrics.text.index]
            for i in ids:
                if i in d.lyrics.text.index:
                    p.pin_of.addItem(d.lyrics.text.syllable(i).text, i)
            p.pin_of.setCurrentIndex(max(0, p.pin_of.findData(keep)))
        for w in (p.pin_of, p.pin_here, p.pin_clear, p.refit, p.only_changed, p.go_back):
            w.setVisible(d is not None and d.kind == DR.ALIGN)
        self._mark()
        self._sync()

    def _mark(self) -> None:
        """다시 맞춘 음절의 전후를 가사 줄에 겹쳐 보인다. 초안을 닫으면 지운다."""
        d, s = self.draft, self.ctl.space()
        lane = s.rows[d.voice_id].lane if d is not None and s is not None and d.voice_id in s.rows else None
        if self._lane is not None and self._lane is not lane:
            try:
                self._lane.set_guides([])
            except RuntimeError:  # 성부 줄을 다시 만들어 위젯이 사라졌다
                pass
        self._lane = lane
        if lane is not None:
            lane.set_guides([(tuple(it["before"]), tuple(it["new"])) for it in d.items if it.get("origin", "auto") != "auto" and (it.get("before") or [None])[0] is not None] if d.kind == DR.ALIGN else [])

    def pin_here(self) -> None:
        """지금 재생 위치를 고른 음절의 시작으로 적어 둔다. 다시 맞추기 전까지 아무것도 바뀌지 않는다."""
        sid = self.page.pin_of.currentData()
        if sid and self.draft is not None:
            self.pins[sid] = round(self.w.player.position(), 3)
            self._show_risk()

    def clear_pins(self) -> None:
        self.pins = {}
        self._show_risk()

    def refit(self) -> None:
        """보고 있는 구간만 다시 맞춘 초안을 만든다. 앞의 초안과 작업본은 그대로다."""
        d, r, rows = self.draft, self.ctl.current(), self.suspects()
        if d is None or r is None or d.kind != DR.ALIGN or r.index(d.voice_id) < 0:
            return
        inp = self._input_like(d)
        if inp is None:
            self._say("이 초안을 만든 분리 파형이 지금은 없거나 달라졌습니다. '기존 가사 시간 맞추기'를 다시 하세요.")
            return
        v = r.voice(d.voice_id)
        ids, spot = self.focus(), set(rows[self.risk_at]["ids"]) if 0 <= self.risk_at < len(rows) else set()
        held = {i for i, t in v.lyrics.alignment.timings.items() if t.user_edited or i in v.lyrics.guard.locks}
        if ids:
            order = sorted((AR.Syl(it["id"], it["text"], 0, *it["new"]) for it in d.items), key=lambda s: s.start)
            ids = RA.widen(order, d.reasons, ids, held) if set(ids) == spot else [i for i in ids if i not in held]  # 직접 고른 구간은 넓히지 않는다
        pins = {i: t for i, t in self.pins.items() if not ids or i in ids}  # 다른 구간에 정해 둔 시작은 이 구간을 넓히지 않는다
        opt = self.options(DR.ALIGN)
        if opt is not None:
            self._start([VJ.Job(DR.ALIGN, inp, r, opt, RA.MODE, tuple(ids), tuple(pins.items()), d)], [])

    def _input_like(self, d: DR.Draft) -> VI.VoiceInput | None:
        """초안을 만들 때와 같은 소리와 범위. 파형이 바뀌었으면 None."""
        r, s = self.ctl.current(), next((x for x in self.sources() if x.sid == d.input.get("sid")), None)
        if s is None:
            return None
        res = self.ctl.sep.f0(s)
        f0 = {x["slot"]: res.voice(x["voice_id"]) for x in res.meta.get("slots") or () if x["voice_id"]} if res is not None else None
        inp = VI.resolve(r, d.voice_id, s, self.ctl.sep.map_of(s, r), start=d.start, end=d.end, wave=VI.L1 if isinstance(s, SF.Fixed) else VI.S0, f0=f0,
                         first_frame=res.start_frame if res is not None else 0, confirmed=self.confirmed)
        same = not inp.problem and inp.slot == d.input.get("slot") and (not d.input.get("sha256") or inp.sha256 == d.input["sha256"])
        return replace(inp, confirmed=True) if same and d.input.get("confirmed") else inp if same else None

    def pick_changed(self) -> None:
        """방금 다시 맞춘 음절만 고른다."""
        if self.plan is None or self.draft is None:
            return
        self.on = {i for i in self.draft.info.get("changed") or () if any(x.key == i and x.selectable for x in self.plan.rows)}
        self.touched |= self.on
        self._show_rows()

    # --- 성부 사이 누설 (v0.8.0) --------------------------------------------------------------------

    def _tracks(self) -> list[LL.Track]:
        d, r = self.draft, self.ctl.current()
        return LL.tracks_of(r, self.items, self.sources(), self.inputs, d.draft_id if d is not None else "") if r is not None else []

    @staticmethod
    def _stamp(tracks: list[LL.Track]) -> tuple:
        """무엇을 견줬는가. 도는 사이에 달라지면 결과를 버린다."""
        return tuple((t.voice_id, t.key, t.heard.digest if t.heard is not None else "") for t in tracks)

    def find_leaks(self) -> None:
        d, w = self.draft, self.w
        if d is None or d.kind != DR.ASR or d.common:
            return
        tracks = self._tracks()
        if len(tracks) < 2:
            self._show_leaks("성부가 하나뿐이라 견줄 것이 없습니다.")
            return
        h = w.session.run_lyric_leaks(tracks, d.region_id, d.voice_id)
        if h is None:
            self.ctl.error("다른 분석이 끝난 뒤에 실행하세요.")
            return
        folder, before = w.session.folder, self._stamp(tracks)
        self.handle = h
        self._show_leaks("견주는 중…")

        def done(got) -> None:
            if w.session.folder is not folder or self.draft is not d:
                return  # 그사이 프로젝트나 초안을 바꿨다
            if self._stamp(self._tracks()) != before:
                self._show_leaks("견주는 사이에 초안이나 소리가 바뀌어 결과를 버렸습니다. 다시 견주세요.")
                return
            out, new = got
            self.leaks = {v.line: v for v in out.get(d.voice_id, ())}
            off = {k for k, v in self.leaks.items() if v.kind == LL.LEAK and k in self.on and k not in self.touched}
            self.on -= off
            n = {k: sum(v.kind == k for v in self.leaks.values()) for k in LL.LABELS}
            self._show_leaks(" · ".join(f"{LL.LABELS[k]} {c}" for k, c in n.items() if c) + (f"\n의심하는 줄 {len(off)}개를 넣기에서 뺐습니다. 듣고 나서 다시 고를 수 있습니다." if off else "") + ("\n바뀐 성부가 든 것만 다시 쟀습니다." if new < len(tracks) - 1 else "") + "\n놓치는 일이 많습니다. 의심이 없어도 두 성부를 들어 보세요.")
            self._show_rows()

        h.finished.connect(done)
        h.failed.connect(lambda msg, _d: self.draft is d and self._show_leaks(f"견주지 못했습니다: {msg}"))
        h.cancelled.connect(lambda: self.draft is d and self._show_leaks("취소했습니다."))
        h.ended.connect(lambda: self._ended(h))
        self._sync()

    def _show_leaks(self, text: str) -> None:
        p, d, r = self.page, self.draft, self.ctl.current()
        p.leak_box.setVisible(d is not None and d.kind == DR.ASR and not d.common and r is not None and len(r.voices) > 1)
        p.leak_state.setText(text)
        order = {LL.LEAK: 0, LL.HOLD: 1}
        p.show_leaks(sorted(self.leaks.values(), key=lambda v: (order.get(v.kind, 2), v.start)), {v.voice_id: v.name for v in r.voices} if r is not None else {})
        self._show_leak()

    def _leak(self) -> LL.Verdict | None:
        return self.leaks.get(row_data(self.page.leaks) or "")

    def _show_leak(self) -> None:
        p, v = self.page, self._leak()
        p.leak_why.setText(f"{v.label}: {v.why}. 자동 판단이라 틀릴 수 있습니다" if v is not None else "")
        row = self.plan.row(v.line) if v is not None and self.plan is not None and any(x.key == v.line for x in self.plan.rows) else None
        p.leak_mine.setEnabled(v is not None)
        p.leak_other.setEnabled(v is not None and bool(v.other))
        p.leak_give.setEnabled(v is not None and v.kind in (LL.LEAK, LL.HOLD) and bool(v.other) and not p.stale.text())
        p.leak_pick.setEnabled(row is not None and row.selectable and not p.stale.text())
        p.leak_pick.setText("넣기에서 빼기" if row is None or row.key in self.on else "넣기에 고르기")

    def hear_leak(self, other: bool) -> None:
        """같은 자리를 이 성부 또는 상대의 파형으로 반복한다. 번갈아 눌러 견준다."""
        v = self._leak()
        if v is None or other and not v.other:
            return
        t = next((x for x in self._tracks() if x.voice_id == (v.other if other else v.voice_id)), None)
        sid, _wave, slot, _sha = t.key.split("|") if t is not None and t.key else ("", "", "-1", "")
        s = next((x for x in self.sources() if x.sid == sid), None)
        if s is None:
            self._show_leaks("이 성부의 분리 파형이 지금은 없습니다.")
            return
        self._solo(sid, int(slot), len(s.slots))
        self.w.reveal_time(v.start)
        self.w.listening.loop_range(v.start, max(v.end, v.start + 0.3))
        self._sync()

    def toggle_leak(self) -> None:
        v = self._leak()
        if v is None or self.plan is None:
            return
        self.on ^= {v.line}
        self.touched.add(v.line)
        self._show_rows()
        self._show_leak()

    def give_leak(self) -> None:
        """고른 줄을 상대 성부의 가사에 더한다. 초안의 글자는 그대로 두고, 이 성부에 넣을 줄에서 뺀다."""
        from amp.engine.harmony import lyrics_move as LM

        v, d, r = self._leak(), self.draft, self.ctl.current()
        if v is None or d is None or r is None or not v.other or r.index(v.other) < 0:
            return
        to = r.voice(v.other)
        try:
            new = r.with_voice(replace(to, lyrics=LM.give_line(d.lyrics, v.line, to.lyrics)))
        except EditError as e:
            self.ctl.error(str(e))
            return
        if not self.ctl.push(new, "다른 성부의 말로 판단한 줄 옮기기"):
            return
        self.on.discard(v.line)
        self.touched.add(v.line)
        self._show_rows()
        self._show_leak()
        self._say(f"'{to.name}'의 가사에 한 줄을 더했습니다. 이 초안의 글자는 그대로입니다. 실행 취소할 수 있습니다.")

    def _show_counts(self) -> None:
        p, r = self.page, self.ctl.current()
        text = ""
        if self.plan is not None and r is not None and not p.stale.text():
            try:
                text = " · ".join(f"{k} {a}→{b}" if a != b else f"{k} {a}" for k, (a, b) in LP.preview(self.plan, r, self.on, p.link.isChecked()).items()) if self.on else "고른 줄이 없습니다. 작업본은 그대로입니다."
            except EditError as e:
                text = str(e)
        p.counts.setText(text)
        self._sync()

    def check_plan(self) -> None:
        """작업본이 바뀌었으면 표를 믿지 않는다. 고른 것을 지우지 않고 다시 견주라고 알린다."""
        r = self.ctl.current()
        if self.plan is None or r is None:
            self._sync()
            return
        i = r.index(self.plan.voice_id)
        old = i < 0 or VLY.fingerprint(r.voices[i], r) != self.plan.stamp
        if old and not self.page.stale.text():
            set_warning(self.page.stale, "이 표를 만든 뒤 가사나 음표가 바뀌었습니다. 초안을 다시 고르면 지금 작업본과 새로 견줍니다.")
            self._show_counts()
        elif not old and self.page.stale.text():  # 실행 취소로 되돌아왔다
            set_warning(self.page.stale, "")
            self._show_counts()
        self._sync()

    def loop_row(self) -> None:
        key = row_data(self.page.plan)
        if self.plan is not None and key:
            r = self.plan.row(key)
            self._go(r.start, r.end)

    def loop_spot(self) -> None:
        span = row_data(self.page.spots)
        if self.draft is not None and span:
            self._go(*span)

    def _go(self, a: float, b: float) -> None:
        """그 자리로 가서 초안을 만든 파형을 반복한다."""
        self.w.reveal_time(a)
        if not self._hear_draft():
            self._say("이 초안을 만든 분리 파형이 지금은 없습니다. 지금 재생하는 소리로 들려줍니다.")
        self.w.listening.loop_range(a, max(b, a + 0.3))
        self._sync()

    def apply(self) -> bool:
        plan, r = self.plan, self.ctl.current()
        if plan is None or r is None or not self.on:
            return False
        risky = [x for x in plan.rows if x.key in self.on and x.kind in (LP.CONFLICT, LP.REMOVED)]
        if risky:
            lines = [f"· {LP.LABELS[x.kind]}: '{x.before or x.text}' → '{x.text}'" for x in risky[:6]]
            ans = QMessageBox.question(self.w, "직접 고친 내용이 바뀝니다", f"고른 줄 가운데 {len(risky)}개가 직접 고치거나 지운 가사를 바꿉니다.\n\n" + "\n".join(lines) + ("\n…" if len(risky) > 6 else "") + "\n\n넣을까요? 실행 취소할 수 있습니다.",
                                       QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
            if ans != QMessageBox.StandardButton.Yes:
                return False
        try:
            new = LP.apply(plan, r, self.on, self.page.link.isChecked(), self.w.doc.lyrics.pron_dictionary)
        except EditError as e:
            self.ctl.error(str(e))
            self.check_plan()
            return False
        n, vid = len(self.on), plan.voice_id
        if not self.ctl.push(new, "가사 초안 반영"):
            return False
        self.ctl.select_voice(vid)
        self._make_plan()
        self._say(f"'{r.voice(vid).name}'에 {n}줄을 넣었습니다. 실행 취소 한 번으로 되돌릴 수 있습니다.")
        return True

    def _comparable(self, d: DR.Draft) -> bool:
        return self.draft is not None and d.draft_id != self.draft.draft_id and d.kind != DR.BOUNDS

    def compare(self) -> None:
        from amp.app.widgets.voice_text_dialogs import CompareDraftsDialog

        others = [d for d in self.items if self._comparable(d)]
        if others:
            others.sort(key=lambda d: d.voice_id != self.draft.voice_id)  # 같은 성부의 것부터
            CompareDraftsDialog(self.draft, others, self._title, self.w).exec()

    def remove(self) -> None:
        d = self.draft
        if d is None:
            return
        ans = QMessageBox.question(self.w, "초안 지우기", f"'{self._title(d)}' 초안 파일을 프로젝트에서 지웁니다. 작업본에 이미 넣은 가사는 그대로입니다. 되돌릴 수 없습니다. 지울까요?",
                                   QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
        if ans != QMessageBox.StandardButton.Yes:
            return
        try:
            VS.remove(self.w.session.folder.paths.harmony, d.draft_id)
        except AmpError as e:
            self.ctl.error(str(e))
        self.reload()
