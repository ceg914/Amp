"""화음 구간 화면 (v0.7.4 Polyphonic Vocals): 구간 분석, 성부별 피아노 롤, 성부 관리, 재분석 반영, 음정·비교, 성부별 가사.

- 저장되는 내용은 project.harmony의 불변 구간뿐이다. 성부 문서(VoiceDocument)는 그것을 열어 둔 화면용 문서이고, 고칠 때마다 되쓴다
- 메인 보컬의 음표·가사·실행 취소 기록과 섞지 않는다. 성부 피아노 롤을 켜면 가운데가 성부 화면으로 바뀌고, 끄면 원래 피아노 롤로 돌아온다
- 구간마다 실행 취소 기록이 하나다. 성부를 넘나드는 일은 구간 전체를 바꾸는 명령 하나로 넣는다
- 분석에 실패하거나 취소하면 아무것도 바꾸지 않는다. 단일 피치 결과로 대신하지 않는다
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from PySide6.QtCore import QObject, Qt, QTimer
from PySide6.QtGui import QAction, QColor, QKeySequence, QUndoStack
from PySide6.QtWidgets import (QColorDialog, QComboBox, QDialog, QHBoxLayout, QInputDialog, QLabel, QMenu, QMessageBox, QPushButton, QSplitter, QTabWidget,
                               QToolButton, QVBoxLayout, QWidget)

from shiboken6 import isValid

from amp.app import syllable_actions as SA
from amp.app.harmony_dialogs import ApplyDialog, LinkSwapDialog, MergeDialog, SwapDialog
from amp.app.harmony_doc import RegionCommand, VoiceDocument, carry_over
from amp.app.harmony_guide import HarmonyGuide
from amp.app.phone_controller import PhoneController
from amp.app.separation_controller import SeparationController
from amp.app.voice_lyrics_controller import VoiceLyricsController
from amp.app.voice_text_controller import VoiceTextController
from amp.app.pianoroll.voices import Ghost, ReadOnlyView, SideView, VoiceView, curve_layer
from amp.app.widgets import shrinkable_combos
from amp.app.widgets.harmony_panel import END_DIFF, NEXT_DIFF, PREV_DIFF, AnalyzePage, IntervalPage, LyricsPage, VoiceList, VoicesPage, editor_text, fill, fmt_time, set_warning
from amp.app.widgets.link_box import LOOP_LINK, NEXT_LINK, PREV_LINK, LinkLane, sign
from amp.app.widgets.keyboard import KEYBOARD_WIDTH, PianoKeyboard
from amp.app.widgets.lyric_lane import LyricLane
from amp.app.widgets.phone_lane import PhoneLane
from amp.compare.review import ReviewItem
from amp.core import editing
from amp.core.errors import EditError
from amp.engine.harmony import backends as BK
from amp.engine.harmony import cautions as CA
from amp.engine.harmony import compare as CMP
from amp.engine.harmony import edits as E
from amp.engine.harmony import intervals as IV
from amp.engine.harmony import links as LK
from amp.engine.harmony import lyrics_move as LM
from amp.engine.harmony import review as HREV
from amp.engine.harmony import revoice as RV
from amp.engine.harmony import state as ST
from amp.engine.harmony.analysis import SCORE_NOTES, check_region
from amp.lyrics import guard, linking, ops, pronunciation, raw, vocal
from amp.lyrics.model import LyricsState
from amp.project import voice_results as VR

OPEN_SHORTCUT, EDIT_SHORTCUT = "Shift+F8", "Ctrl+Shift+V"
OVERLAY, SPLIT, FOCUS, COMPARE, SIDES = "overlay", "split", "focus", "compare", "sides"
VIEW_MODES = {OVERLAY: "겹쳐 보기", SPLIT: "나눠 보기", FOCUS: "한 성부만", COMPARE: "원래 보컬과 비교", SIDES: "A/B 두 결과 (보기만)"}
_DOUBTFUL = (ST.REVIEW, ST.UNCERTAIN, ST.REDO)


class RollRow(QWidget):
    """이름 줄 + 건반 + 피아노 롤 + 가사 레인 한 벌."""

    def __init__(self, view, lane: LyricLane | None = None, phones: PhoneLane | None = None) -> None:
        super().__init__()
        self.view = view
        self.lane, self.phones, self._lane_on, self._phones_on = lane, phones, True, True
        self.head = QLabel()
        self.head.setContentsMargins(KEYBOARD_WIDTH + 6, 1, 4, 1)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.head)
        r = QHBoxLayout()
        r.setSpacing(0)
        self.keyboard = PianoKeyboard(view, view.mapper)
        r.addWidget(self.keyboard)
        r.addWidget(view, 1)
        lay.addLayout(r, 1)
        if lane is not None:
            r = QHBoxLayout()
            r.setSpacing(0)
            self.lane_label = QLabel("가사")
            self.lane_label.setFixedWidth(KEYBOARD_WIDTH)
            self.lane_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.lane_label.setProperty("role", "secondary")
            r.addWidget(self.lane_label)
            r.addWidget(lane, 1)
            lay.addLayout(r)
        if phones is not None:
            r = QHBoxLayout()
            r.setSpacing(0)
            r.addSpacing(KEYBOARD_WIDTH)
            r.addWidget(phones, 1)
            lay.addLayout(r)

    def set_head(self, text: str, color: str, active: bool) -> None:
        weight = 700 if active else 400
        self.head.setText(f"<span style='color:{color}'>■</span> <span style='font-weight:{weight}'>{text}</span>" + ("  · 편집 중" if active else ""))

    def show_lane(self, on: bool) -> None:
        if self.lane is not None:
            self.lane.setVisible(on)
            self.lane_label.setVisible(on)
        self._lane_on = on
        self._sync_phones()

    def show_phones(self, on: bool) -> None:
        self._phones_on = on
        self._sync_phones()

    def _sync_phones(self) -> None:
        if self.phones is not None:
            self.phones.set_wanted(self._lane_on and self._phones_on)


class RegionSpace:
    """구간 하나의 실행 취소 기록과 성부 문서·화면. 성부를 지워도 문서는 없애지 않는다 (기록 속 명령이 가리킨다)."""

    def __init__(self, region_id: str) -> None:
        self.region_id = region_id
        self.stack = QUndoStack()
        self.docs: dict[str, VoiceDocument] = {}
        self.rows: dict[str, RollRow] = {}


class HarmonyController(QObject):
    def __init__(self, window) -> None:
        super().__init__(window)
        self.export_dlg = None  # 화음 성부 내보내기 창 (하나만 띄운다)
        w = self.w = window
        self.active = False
        self.voice_id = ""
        self.mode = OVERLAY
        self.clip: list[tuple[float, float, int]] = []  # 복사한 음표 (첫 음표 기준 시작, 길이, 음높이)
        self._project = None
        self._spaces: dict[str, RegionSpace] = {}
        self._loading = False
        self._original_ok = None  # 원본으로 분석해도 된다고 고른 프로젝트 폴더 (session.folder)
        self._owner = None  # 지금 시간축을 움직이는 뷰
        self._main_row: RollRow | None = None
        self._compare = None  # (A 쪽, B 쪽, 결과)
        self._compare_of = None  # 비교를 만든 (구간 id, 작업본, A 열쇠, B 열쇠)
        self._side_rows: list[RollRow] = []  # 두 결과를 나란히 볼 때의 줄 (A, B)
        self._curves: dict[int, tuple] = {}
        self.link_key = ""  # 검토 상자에 보이는 성부 연결 경고
        self._build_panel()
        self._build_host()
        self._build_actions()
        self.guide = HarmonyGuide(self)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(120)
        self._timer.timeout.connect(self.refresh_details)
        self._connect()
        self.load_from_project()

    # --- 구성 ---------------------------------------------------------------------------

    def _build_panel(self) -> None:
        self.tabs = QTabWidget()  # 오른쪽 '화음' 탭. 처음 열 때 붙인다
        self.tabs.setDocumentMode(True)
        self.analyze_page, self.voices_page = AnalyzePage(), VoicesPage()
        self.interval_page, self.lyrics_page = IntervalPage(), LyricsPage()
        for page, name in ((self.analyze_page, "구간 분석"), (self.voices_page, "성부"), (self.interval_page, "음정·비교"), (self.lyrics_page, "성부 가사")):
            self.tabs.addTab(page, name)
        self.sep = SeparationController(self)  # v0.7.5: 성부 음원 분리
        self.tabs.addTab(self.sep.page, "음원 분리")
        self.voice_lyrics = VoiceLyricsController(self)  # v0.7.6: 성부별 가사 인식·정렬과 초안
        self.tabs.insertTab(self.tabs.indexOf(self.lyrics_page) + 1, self.voice_lyrics.page, "가사 인식")
        self.voice_text = VoiceTextController(self)  # v0.7.6: '성부 가사' 쪽의 연결·발음·사전·복사
        self.phones = PhoneController(self)  # v0.8.0: 음소 시각
        self.tabs.currentChanged.connect(lambda _i: self._refresh_voice_lyrics())
        self.w.right_tabs.currentChanged.connect(lambda _i: self.voice_text.sync_wave())
        shrinkable_combos(self.tabs)  # A/B 비교 항목이 길면 창 전체가 1700px 넘게 벌어졌다 (v0.7.4.5까지)
        self.voice_list = VoiceList()
        self.w.tracks.add_section(self.voice_list)
        self.voice_list.hide()

    def _build_host(self) -> None:
        w = self.w
        self.host = QWidget()
        lay = QVBoxLayout(self.host)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        bar = QHBoxLayout()
        bar.setContentsMargins(6, 3, 6, 3)
        self.bar_label = QLabel("화음")
        self.view_mode, self.voice_combo = QComboBox(), QComboBox()
        for k, label in VIEW_MODES.items():
            self.view_mode.addItem(label, k)
        self.voice_combo.setToolTip("편집할 성부")
        self.close_button = QPushButton("원래 피아노 롤로")
        bar.addWidget(self.bar_label, 1)
        for x in (QLabel("보기"), self.view_mode, QLabel("편집할 성부"), self.voice_combo, self.close_button):
            bar.addWidget(x)
        lay.addLayout(bar)
        self.link_row = QWidget()  # v0.7.4.5: 성부 연결 경고 줄. 경고가 있을 때만 보인다
        r = QHBoxLayout(self.link_row)
        r.setContentsMargins(0, 0, 0, 0)
        r.setSpacing(0)
        lab = QLabel("연결")
        lab.setFixedWidth(KEYBOARD_WIDTH)
        lab.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lab.setProperty("role", "secondary")
        self.link_lane = LinkLane(w.timeline)
        r.addWidget(lab)
        r.addWidget(self.link_lane, 1)
        self.link_row.hide()
        lay.addWidget(self.link_row)
        self.splitter = QSplitter(Qt.Orientation.Vertical)
        self.splitter.setChildrenCollapsible(False)
        lay.addWidget(self.splitter, 1)
        self.host.hide()
        w.center_grid.addWidget(self.host, 4, 0, 1, 2)
        self.mode_label = QLabel("화음 성부 편집 중  ? 검토 필요 · ?? 불확실 · ✓ 확정 · × 제외 · ↻ 재분석")
        self.mode_label.setProperty("role", "accent")
        self.mode_label.hide()
        w.statusBar().addPermanentWidget(self.mode_label)

    def _build_actions(self) -> None:
        w = self.w
        self.act_open = w._action("화음 분석…", self.open_panel, OPEN_SHORTCUT, icon_name="list-music")
        self.act_open.setToolTip(f"고른 구간을 여러 성부로 채보합니다 ({OPEN_SHORTCUT})")
        self.act_edit = w._action("성부 피아노 롤", self.set_active, EDIT_SHORTCUT, checkable=True)
        self.act_export = w._action("화음 성부 내보내기 (성부별·여러 트랙)…", self.export_dialog)
        m = w.menu_analysis
        m.addSeparator()
        m.addAction(self.act_open)
        m.addAction(self.act_edit)
        self.act_separate = w._action("성부 음원 분리…", self.open_separation)
        self.act_separate.setToolTip("고른 구간의 보컬을 성부별 파형으로 나눕니다 (실험 기능, 따로 받은 모델 필요)")
        m.addAction(self.act_separate)
        self.act_prev_diff = w._action("이전 차이 (화음 결과 비교)", lambda: self.step_diff(-1), PREV_DIFF)
        self.act_next_diff = w._action("다음 차이 (화음 결과 비교)", lambda: self.step_diff(1), NEXT_DIFF)
        self.act_end_diff = w._action("비교 끝내기 (화음 결과 비교)", self.end_compare, END_DIFF)
        for a in (self.act_prev_diff, self.act_next_diff, self.act_end_diff):
            a.setEnabled(False)
            m.addAction(a)
        self.act_prev_link = w._action("이전 성부 연결 경고", lambda: self.step_link(-1), PREV_LINK)
        self.act_next_link = w._action("다음 성부 연결 경고", lambda: self.step_link(1), NEXT_LINK)
        self.act_loop_link = w._action("성부 연결 경고 자리 반복", self.loop_link, LOOP_LINK)
        m.addSeparator()
        for a in (self.act_prev_link, self.act_next_link, self.act_loop_link):
            a.setEnabled(False)
            m.addAction(a)
        w.menu_export.addSeparator()
        w.menu_export.addAction(self.act_export)
        self.act_export_separated = w._action("분리한 성부 WAV 내보내기…", lambda: self.sep.export())
        w.menu_export.addAction(self.act_export_separated)
        b = QToolButton()
        b.setDefaultAction(self.act_open)
        b.setText("화음")
        b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.act_open.setIconText("화음")
        w.main_toolbar.addWidget(b)
        for text, seq, slot in (("복사", QKeySequence.StandardKey.Copy, self.copy_selected), ("붙여넣기", QKeySequence.StandardKey.Paste, self.paste_at_playhead)):
            a = QAction(text, self.host)
            a.setShortcut(QKeySequence(seq))
            a.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)  # 글 입력란의 복사·붙여넣기를 가로채지 않게
            a.triggered.connect(slot)
            self.host.addAction(a)

    def _connect(self) -> None:
        w, a, v, i, y = self.w, self.analyze_page, self.voices_page, self.interval_page, self.lyrics_page
        w.doc.projectReset.connect(self.load_from_project)
        w.doc.tempoChanged.connect(self._on_main_tempo)
        w.doc.notesReplaced.connect(lambda *_: self.active and self.mode == COMPARE and self._refresh_ghosts())
        w.timeline.changed.connect(self._follow_timeline)
        w.player.playbackChanged.connect(self._sync_loop)
        w.session.tracksChanged.connect(self._refresh_source)
        w.view.offers_harmony = True
        w.view.harmonyRequested.connect(self.request_span)
        a.region.activated.connect(lambda _i: self.select_region(a.region.currentData()))
        a.delete_region.clicked.connect(self.delete_region)
        a.edit.toggled.connect(self.set_active)
        a.use_loop.clicked.connect(self._use_loop)
        a.use_notes.clicked.connect(self._use_notes)
        a.use_region.clicked.connect(self._use_region)
        a.run_new.clicked.connect(lambda: self.analyze(False))
        a.run_again.clicked.connect(lambda: self.analyze(True))
        a.compare_same.clicked.connect(self.compare_same)
        a.model_settings.clicked.connect(self.open_model_settings)
        a.results.currentIndexChanged.connect(self._show_result_info)
        a.apply_result.clicked.connect(lambda: self.apply_stored(a.results.currentData()))
        a.check_links.clicked.connect(self.check_links)
        w.review.panel.link_box.actionRequested.connect(self.on_link_action)
        self.link_lane.chosen.connect(self.show_link)
        self.link_lane.loopRequested.connect(self.loop_link)
        self.link_lane.menuRequested.connect(self._link_menu)
        v.actionRequested.connect(self.on_action)
        v.markRequested.connect(self.mark_selected)
        v.guide.toggled.connect(self.guide.set_on)
        v.guideChanged.connect(self._on_guide_options)
        i.changed.connect(self._refresh_intervals)
        i.compareRequested.connect(self.run_compare)
        i.rowActivated.connect(self._go)
        i.endRequested.connect(self.end_compare)
        i.both.toggled.connect(lambda on: self.set_mode(SIDES if on else OVERLAY) if on != (self.mode == SIDES) else None)
        y.applyRequested.connect(self.apply_lyrics)
        y.copyRequested.connect(self.copy_main_lyrics)
        y.actionRequested.connect(lambda k: self.on_syllable_action(k, y.selected()))
        y.syllablesSelected.connect(self._on_table_syllables)
        self.voice_list.voiceChanged.connect(self.set_voice_fields)
        self.voice_list.voiceChosen.connect(self.select_voice)
        self.voice_list.colorRequested.connect(self.pick_color)
        self.view_mode.currentIndexChanged.connect(lambda _i: self.set_mode(self.view_mode.currentData()))
        self.voice_combo.activated.connect(lambda _i: self.select_voice(self.voice_combo.currentData()))
        self.close_button.clicked.connect(lambda: self.set_active(False))
        w.review.register("harmony", self)

    # --- 상태 읽기 -------------------------------------------------------------------------

    @property
    def state(self) -> ST.HarmonyState | None:
        return self.w.doc.project.harmony

    def region(self, rid: str) -> ST.HarmonyRegion | None:
        return self.state.region(rid) if self.state is not None and rid else None

    def current(self) -> ST.HarmonyRegion | None:
        return self.region(self.state.active) if self.state is not None else None

    def space(self) -> RegionSpace | None:
        r = self.current()
        return self._spaces.get(r.region_id) if r is not None else None

    @property
    def doc(self) -> VoiceDocument | None:
        """지금 편집하는 성부 문서."""
        s = self.space()
        return s.docs.get(self.voice_id) if s is not None else None

    @property
    def row(self) -> RollRow | None:
        s = self.space()
        return s.rows.get(self.voice_id) if s is not None else None

    @property
    def view(self) -> VoiceView | None:
        return self.row.view if self.row is not None else None

    def _tempo(self):
        return self.w.doc.score.tempo

    def _duration(self) -> float:
        audio = self.w.session.audio
        r = self.current()
        return float(audio.duration) if audio is not None else (r.end if r is not None else 0.0)

    def error(self, text: str) -> None:
        self.w._show_status_error(text)

    def message(self, text: str, ms: int = 8000) -> None:
        self.w.statusBar().showMessage(text, ms)

    # --- 프로젝트 ↔ 문서 ---------------------------------------------------------------------

    def load_from_project(self) -> None:
        project = self.w.doc.project
        if project is self._project:  # 메인 보컬 분석을 처음 넣을 때도 projectReset이 온다. 화음 기록은 그대로 둔다
            return
        self._project = project
        self.guide.clear()
        if self.active:
            self.set_active(False)
        for rid in list(self._spaces):
            self._drop_space(rid)
        self.voice_id = ""
        self._compare = None
        self._curves.clear()
        r = self.current()
        if r is not None:
            self._open_space(r)
            self.analyze_page.set_span(r.start, r.end)
            self.voice_id = r.voices[0].voice_id if r.voices else ""
            self._attach_tab()
        self.sep.refresh()
        self.voice_lyrics.reload()
        if self.sep.items:
            self._attach_tab()
        self.refresh()

    def _drop_space(self, rid: str) -> None:
        s = self._spaces.pop(rid)
        self.w.undo_group.removeStack(s.stack)
        for row in s.rows.values():
            row.hide()
            row.setParent(None)
            row.deleteLater()
        for d in s.docs.values():
            d.deleteLater()

    def _open_space(self, region: ST.HarmonyRegion) -> RegionSpace:
        s = self._spaces.get(region.region_id)
        if s is None:
            s = self._spaces[region.region_id] = RegionSpace(region.region_id)
            self.w.undo_group.addStack(s.stack)
        self._sync_docs(region)
        return s

    def _sync_docs(self, region: ST.HarmonyRegion) -> None:
        """구간의 성부를 문서에 맞춘다. 내용이 같은 문서는 건드리지 않는다."""
        s = self._spaces[region.region_id]
        self._loading = True
        try:
            for v in region.voices:
                d = s.docs.get(v.voice_id)
                if d is None:
                    d = s.docs[v.voice_id] = VoiceDocument(self, region.region_id, v.voice_id, s.stack)
                    d.reset(ST.voice_project(region, v, self.w.doc.project.audio, self._tempo(), self._duration()))
                    d.notesReplaced.connect(lambda *_a, d=d: self._store(d))
                    d.lyricsChanged.connect(lambda d=d: self._store(d))
                    d.synced = v
                    continue
                o = d.synced
                if o is None or o.notes != v.notes or o.curve is not v.curve or o.lyrics is not v.lyrics or o.sources != v.sources:
                    d._apply_analysis_state(ST.voice_analysis(region, v, self._tempo(), self._duration()), [n.id for n in d.score.notes()], list(v.notes),
                                            self._tempo(), v.lyrics)
                d.synced = v
        finally:
            self._loading = False

    def _store(self, d: VoiceDocument) -> None:
        """성부 문서에서 고친 내용을 저장되는 구간에 되쓴다."""
        v = d.voice()
        if self._loading or v is None:
            return
        notes = tuple(sorted(d.score.notes(), key=lambda n: (n.start, n.pitch, n.id)))
        d.synced = replace(v, notes=notes, lyrics=d.lyrics)
        self._set_region(ST.mark_deletions(d.region(), d.region().with_voice(d.synced)))

    def _set_region(self, region: ST.HarmonyRegion, activate: bool = False) -> None:
        st = self.state or ST.HarmonyState()
        self.w.doc.project.harmony = st.with_region(region, activate or not st.active)
        self.w.doc.mark_modified()
        self._light_refresh()

    def apply_snapshot(self, region: ST.HarmonyRegion, select: tuple[str, ...] = ()) -> None:
        """RegionCommand가 부른다. 보기 설정·잠금·색과 그 뒤에 쌓인 자동 결과는 지금 것을 지킨다."""
        merged = carry_over(self.region(region.region_id), region)
        self.w.doc.project.harmony = (self.state or ST.HarmonyState()).with_region(merged, self.state is None)
        self._sync_docs(merged)
        self.w.doc.mark_modified()
        s = self._spaces[merged.region_id]
        for v in merged.voices:
            ids = [i for i in select if i in s.docs[v.voice_id].score]
            if ids:
                s.docs[v.voice_id].selectionRequested.emit(ids)
            if v.voice_id in s.rows:
                s.rows[v.voice_id].view.roll.refresh_looks()
        self.refresh()

    def push(self, new: ST.HarmonyRegion, text: str, select=()) -> bool:
        """구간 전체를 바꾸는 명령 하나. 잠근 음절이 바뀌거나 없어지면 아무것도 바꾸지 않고 False."""
        old = self.current()
        try:
            for v in old.voices:
                if v.lyrics.guard.locks:
                    guard.check(v.lyrics, new.voice(v.voice_id).lyrics if new.index(v.voice_id) >= 0 else LyricsState())
        except EditError as e:
            self.error(str(e))
            return False
        self.space().stack.push(RegionCommand(self, old, new, text, tuple(select)))
        self._ensure_active()
        return True

    def _ensure_active(self) -> None:
        """성부를 고치면 성부 피아노 롤을 연다. 메인 보컬 화면인 채로 두면 Ctrl+Z가 방금 한 일이 아니라 메인 보컬을 되돌린다."""
        r = self.current()
        if not self.active and r is not None and r.voices:
            self.set_active(True)

    def _guard(self, fn):
        try:
            return fn()
        except (EditError, ValueError) as e:
            self.error(str(e))
            return None

    def _on_main_tempo(self) -> None:
        for s in self._spaces.values():
            for d in s.docs.values():
                d._apply_tempo(self._tempo())
        self.guide.schedule()

    # --- 구간 ------------------------------------------------------------------------------

    def select_region(self, rid: str) -> None:
        r = self.region(rid)
        if r is None:
            return
        if self.state.active != rid:
            self.w.doc.project.harmony = replace(self.state, active=rid)
        self._open_space(r)
        self._compare = None
        self.voice_id = self.voice_id if r.index(self.voice_id) >= 0 else (r.voices[0].voice_id if r.voices else "")
        self.analyze_page.set_span(r.start, r.end)
        if self.active:
            if r.voices:
                self.w.undo_group.setActiveStack(self._spaces[rid].stack)
                self._layout()
                self._show_region()
            else:
                self.set_active(False)
        self.refresh()
        self.guide.schedule()

    def delete_region(self) -> None:
        r = self.current()
        if r is None:
            return
        n = sum(len(v.notes) for v in r.voices)
        ans = QMessageBox.question(self.w, "화음 구간 삭제", f"'{r.name}'({r.start:.2f}~{r.end:.2f}초, 성부 {len(r.voices)}개, 음표 {n}개)을 프로젝트에서 뺍니다. "
                                   f"고친 음표와 가사도 함께 빠지며 실행 취소할 수 없습니다.\n\n이미 저장한 파일(analysis/harmony/{r.region_id})과 원본·분리한 소리는 "
                                   "지우지 않습니다. 계속할까요?")
        if ans == QMessageBox.StandardButton.Yes:
            self.remove_region(r.region_id)

    def remove_region(self, rid: str) -> None:
        if self.active and self.state.active == rid:
            self.set_active(False)
        self.w.doc.project.harmony = self.state.without_region(rid)
        if rid in self._spaces:
            self._drop_space(rid)
        self.w.doc.mark_modified()
        self.voice_id = ""
        if self.current() is not None:
            self.select_region(self.state.active)
        self.refresh()
        self.guide.schedule()

    # --- 분석 --------------------------------------------------------------------------------

    def _attach_tab(self) -> None:
        if self.w.right_tabs.indexOf(self.tabs) < 0:
            self.w.right_tabs.addTab(self.tabs, "화음")

    def show_page(self, page: QWidget) -> None:
        self._attach_tab()
        self.w.show_side_panel(page)

    def open_panel(self) -> None:
        loop = self.w.player.loop_region
        if loop is not None and (self.current() is None or not self.active):
            self.analyze_page.set_span(*loop)
        self._refresh_source()
        self.show_page(self.analyze_page)

    def open_separation(self) -> None:
        r, loop = self.current(), self.w.player.loop_region
        if self.sep.sep is None and (loop is not None or r is not None):
            self.sep.page.set_span(*(loop if loop is not None else (r.start, r.end)))
        self._refresh_source()
        self.show_page(self.sep.page)

    def request_span(self, a: float, b: float) -> None:
        self.analyze_page.set_span(a, b)
        self._refresh_source()
        self.show_page(self.analyze_page)

    def _use_loop(self) -> None:
        r = self.w.player.loop_region
        if r is None:
            self.error("반복 구간이 없습니다. 파형에서 끌어 구간을 정하세요.")
        else:
            self.analyze_page.set_span(*r)

    def _use_notes(self) -> None:
        view, doc = self.w.roll_view(), self.w.roll_doc()
        notes = [doc.score.get(i) for i in view.selected_ids() if i in doc.score]
        if not notes:
            self.error("피아노 롤에서 음표를 먼저 고르세요.")
        else:
            self.analyze_page.set_span(min(n.start for n in notes), max(n.end for n in notes))

    def _use_region(self) -> None:
        r = self.current()
        if r is not None:
            self.analyze_page.set_span(r.start, r.end)

    def analyze(self, again: bool) -> None:
        w, page = self.w, self.analyze_page
        if w.session.audio is None or w.session.folder is None:
            self.error("프로젝트와 오디오를 먼저 여세요.")
            return
        if w.session.busy:
            self.error("다른 분석이 끝난 뒤에 실행하세요.")
            return
        region = self.current() if again else None
        a, b = page.span()
        try:
            if again:
                if region is None:
                    raise ValueError("다시 분석할 화음 구간이 없습니다.")
                a, b = max(a, region.start), min(b, region.end)
                if b - a < 0.01:
                    raise ValueError(f"다시 분석할 범위가 '{region.name}'({region.start:.2f}~{region.end:.2f}초) 밖입니다.")
            a, b = check_region(a, b, float(w.session.audio.duration))
            settings = page.settings()
            settings.validate(page.ready)
        except ValueError as e:
            page.status.setText(str(e))
            self.error(str(e))
            return
        if not self.confirm_source():
            page.status.setText("분석하지 않았습니다. 보컬을 먼저 분리하거나, 다시 눌러 원본으로 분석하도록 고르세요.")
            return
        handle = w.session.run_harmony(a, b, settings, page.force.isChecked(), **page.run_options())
        if handle is None:
            return
        rid, project = (region.region_id if region is not None else None), w.doc.project
        page.status.setText(f"{a:.2f}~{b:.2f}초를 분석하는 중… (상태 표시줄의 '취소'로 멈출 수 있습니다)")
        handle.finished.connect(lambda res: self._on_result(res, rid, project))
        handle.failed.connect(lambda msg, _d: self._on_failed(msg, settings, lambda: self.analyze(again), handle.error_code))
        handle.cancelled.connect(lambda: page.status.setText("분석을 취소했습니다. 이전 결과와 음표는 그대로입니다."))

    def _on_failed(self, msg: str, settings, retry, code: str = "") -> None:
        """실패하면 아무것도 바꾸지 않는다. 다른 방식이나 장치로 몰래 대신하지 않고, 다시 할지는 사용자가 고른다."""
        page = self.analyze_page
        page.status.setText(f"분석하지 못했습니다: {msg}\n이전 결과와 음표는 그대로입니다.")
        if settings.backend == BK.DEFAULT:
            return
        box = self.failed_box = QMessageBox(QMessageBox.Icon.Warning, "화음 분석", "선택한 모델을 실행할 수 없습니다. 기존 분석 결과는 그대로 남아 있습니다.", parent=self.w)
        box.setInformativeText(f"{BK.get(settings.backend).name}: {msg}")
        cpu = box.addButton("CPU로 다시 분석", QMessageBox.ButtonRole.ActionRole) if code in ("oom_gpu", "no_cuda", "device_unsupported") else None
        again = box.addButton("Harmonic v2로 분석", QMessageBox.ButtonRole.ActionRole)
        models = box.addButton("모델 설정 열기", QMessageBox.ButtonRole.ActionRole)
        box.setEscapeButton(box.addButton("닫기", QMessageBox.ButtonRole.RejectRole))

        def done(_r) -> None:
            if cpu is not None and box.clickedButton() is cpu:
                page.device.setCurrentIndex(page.device.findData("cpu"))
                retry()
            elif box.clickedButton() is again:
                page.set_settings(replace(settings, backend=BK.DEFAULT))
                retry()
            elif box.clickedButton() is models:
                self.open_model_settings()

        box.finished.connect(done)
        box.open()

    def open_model_settings(self) -> None:
        self.w.show_model_manager("m0tet")
        self._refresh_models()

    def _refresh_models(self) -> None:
        """모델의 준비 상태와 이유를 패널에 적는다. 폴더의 파일 이름·크기·머리말만 본다."""
        st = self.w.session.model_status("m0tet")
        self.analyze_page.set_model_state({"m0tet": st.reason} if st is not None else {}, ("m0tet",) if st is not None and st.usable else ())
        self.sep.refresh_models()

    def compare_same(self) -> None:
        """같은 구간·지금 소스를 고른 방식으로 분석해 따로 보관하고, 작업본의 바탕이 된 결과와 견준다. 작업본은 바꾸지 않는다."""
        w, page, r = self.w, self.analyze_page, self.current()
        base = r.result() if r is not None else None
        if base is None:
            self.error("비교할 화음 결과가 없습니다. 먼저 구간을 분석하세요.")
            return
        if w.session.audio is None or w.session.folder is None or w.session.busy:
            self.error("다른 분석이 끝난 뒤에 실행하세요." if w.session.busy else "프로젝트와 오디오를 먼저 여세요.")
            return
        try:
            settings = page.settings()
            settings.validate(page.ready)
        except ValueError as e:
            self.error(str(e))
            return
        if settings.normalized().to_dict() == base.settings.normalized().to_dict():
            self.error("작업본의 바탕이 된 결과와 분석 방식·설정이 같습니다. '분석 방식'이나 설정을 바꾼 뒤 비교하세요.")
            return
        if not self.confirm_source():
            page.status.setText("분석하지 않았습니다. 보컬을 먼저 분리하거나, 다시 눌러 원본으로 분석하도록 고르세요.")
            return
        handle = w.session.run_harmony(base.start, base.end, settings, page.force.isChecked(), **page.run_options())
        if handle is None:
            return
        rid, bid, project = r.region_id, base.result_id, w.doc.project
        page.status.setText(f"{base.start:.2f}~{base.end:.2f}초를 '{BK.get(settings.backend).name}'(으)로 분석하는 중… 작업본은 바꾸지 않습니다.")
        handle.finished.connect(lambda res: self._on_compare_result(res, rid, bid, project))
        handle.failed.connect(lambda msg, _d: self._on_failed(msg, settings, self.compare_same, handle.error_code))
        handle.cancelled.connect(lambda: page.status.setText("비교할 분석을 취소했습니다. 이전 결과와 음표는 그대로입니다."))

    def _on_compare_result(self, result, rid: str, base_id: str, project) -> None:
        if self.w.doc.project is not project:
            return
        page, r = self.analyze_page, self.region(rid)
        if r is None:
            page.status.setText("분석하는 동안 화음 구간을 지워 비교하지 않았습니다.")
            return
        page.status.setText(self._result_text(result))
        same = next((x for x in r.results if x.settings.to_dict() == result.settings.to_dict() and (x.start, x.end) == (result.start, result.end)
                     and (x.meta.get("input") or {}).get("hash") == (result.meta.get("input") or {}).get("hash") and x.meta.get("versions_code") == result.meta.get("versions_code")), None)
        if same is None:  # 같은 조건의 결과가 이미 있으면 그것과 견준다
            if any(x.result_id == result.result_id for y in self.state.regions for x in y.results):
                result = ST.reissue(result)
            self._set_region(E.apply_result(r, result, E.SEPARATE).region)
        result = same or result
        if self.state.active != rid:
            self.select_region(rid)
        self.refresh()
        p = self.interval_page
        p.side_a.setCurrentIndex(p.side_a.findData(base_id))
        p.side_b.setCurrentIndex(p.side_b.findData(result.result_id))
        self.show_page(p)
        self.run_compare()

    def confirm_source(self) -> bool:
        """분리한 보컬이 없으면 원본으로 분석할지 묻는다. 한 번 고르면 이 프로젝트를 닫을 때까지 다시 묻지 않는다. 분리를 대신 실행하지 않는다."""
        src = self.w.session.pitch_source()
        if src is None or src["kind"] != CA.ORIGINAL or self._original_ok is self.w.session.folder:
            return True
        ans = QMessageBox.question(self.w, "원본 음원으로 분석", CA.NO_VOCALS + "\n\n원본 음원으로 화음을 분석할까요?",
                                   QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
        if ans != QMessageBox.StandardButton.Yes:
            return False
        self._original_ok = self.w.session.folder
        return True

    def _on_result(self, result, rid: str | None, project) -> None:
        if self.w.doc.project is not project:  # 분석하는 동안 다른 프로젝트를 열었다
            return
        self.analyze_page.status.setText(self._result_text(result))
        if not result.voices:
            self.analyze_page.status.setText("이 구간에서 성부를 찾지 못했습니다. 구간을 바꾸거나 민감도를 '높음'으로 해 보세요. 아무것도 바꾸지 않았습니다.")
            return
        region = self.region(rid) if rid else None
        if rid and region is None:  # 분석하는 동안 그 구간을 지웠다
            self.analyze_page.status.setText("분석하는 동안 화음 구간을 지워 결과를 넣지 않았습니다. 같은 범위를 새로 분석하면 저장해 둔 결과를 다시 씁니다.")
            return
        if region is None:
            self.add_region(result)
        else:
            self.offer_result(region, result)

    def add_region(self, result) -> ST.HarmonyRegion:
        """분석 결과를 새 구간으로 넣고 성부 피아노 롤을 연다."""
        st = self.state
        if st is not None and any(r.result(result.result_id) for r in st.regions):
            result = ST.reissue(result)  # 같은 분석을 다른 구간에서 쓰고 있다. id가 겹치지 않게 새로 매긴다
        if st is not None:
            rid = st.new_region_id()
        else:
            from amp.project import harmony_io

            folder = self.w.session.folder
            rid = f"region_{harmony_io.next_number(folder.paths.harmony) if folder is not None else 1:03d}"
        region = ST.region_from_result(rid, result)
        self.w.doc.project.harmony = (st or ST.HarmonyState()).with_region(region)
        self.w.doc.mark_modified()
        self._attach_tab()
        self.select_region(rid)
        self.set_active(True)
        self.message(f"{region.name}: 성부 {len(region.voices)}개, 음표 {sum(len(v.notes) for v in region.voices)}개를 찾았습니다. 자동 추정이므로 확인이 필요합니다.")
        return region

    def offer_result(self, region: ST.HarmonyRegion, result) -> None:
        dlg = ApplyDialog(region, result, self.w)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            now = self.region(region.region_id)
            if now is not None:
                self.apply(now, E.apply_result(now, result, E.SEPARATE))
            self.message("작업본에 반영하지 않았습니다. 새 결과는 '보관한 자동 결과'에 남겨 두었습니다.")
            return
        plan = dlg.plan()
        if not self.apply(region, plan):  # 그래도 새 결과는 남긴다
            now = self.region(region.region_id)
            if now is not None:
                self._set_region(E.apply_result(now, result, E.SEPARATE).region)
                self.refresh()
                self._replan(region.region_id, result, plan.mode)

    def _replan(self, rid: str, result, mode: str) -> None:
        """미리보기 뒤에 작업본이 바뀌었을 때: 지금 작업본으로 다시 계산한 개수를 보여 준다. 반영은 사용자가 다시 연 확인 창에서 한다."""
        now = self.region(rid)
        if now is None or mode == E.SEPARATE:
            return
        vid = self.sep.target_of(now, result) if RV.is_voice_result(result) else ""
        if RV.is_voice_result(result) and not vid:
            return
        counts = " · ".join(f"{k} {n}" for k, n in (RV.plan(now, vid, result, mode) if vid else E.apply_result(now, result, mode)).counts().items())
        self.analyze_page.status.setText("미리보기를 만든 뒤 작업본이 바뀌어 반영하지 않았습니다.\n"
                                         f"지금 작업본으로 다시 계산한 내역: {counts}\n'보관한 자동 결과'에서 골라 다시 확인하세요.")

    def apply(self, region: ST.HarmonyRegion, plan: E.ApplyPlan, text: str = "화음 재분석 반영") -> bool:
        """region: 미리보기를 만든 작업본. 그 뒤에 작업본이 바뀌었으면 반영하지 않는다."""
        if self.region(region.region_id) is not region:
            self.error("미리보기를 만든 뒤 작업본이 바뀌어 반영하지 않았습니다. 바뀐 작업본으로 다시 확인하세요.")
            return False
        if plan.mode == E.SEPARATE:  # 작업본은 그대로, 결과만 쌓는다
            if plan.region is not region:
                self._set_region(plan.region)
            self.refresh()
            self.message(plan.text())
            return True
        if self.state.active != region.region_id:
            self.select_region(region.region_id)
        if not self.push(plan.region, text):
            return False
        self.message(plan.text().replace("\n", " "), 12000)
        return True

    def apply_stored(self, result_id: str) -> None:
        r = self.current()
        res = r.result(result_id) if r is not None and result_id else None
        if res is None:
            return
        if ST.scope_of(res) == ST.UNCLEAR:
            self.error(f"{res.start:.2f}~{res.end:.2f}초의 이 결과는 구간 전체를 분석한 것인지, 성부 하나만 채보한 것인지 기록이 맞지 않습니다. "
                       f"반영하면 그 사이 다른 성부의 음표가 지워질 수 있어 막았습니다. 결과는 지우지 않고 그대로 두었습니다.")
            return
        if RV.is_voice_result(res):  # 성부 하나를 다시 채보한 결과다. 구간 전체에 반영하면 다른 성부의 음표가 지워진다
            vid = self.sep.target_of(r, res)
            if vid:
                self.sep.offer(r, vid, res)
            else:
                self.error("성부 하나를 다시 채보한 결과입니다. '음원 분리' 쪽에서 반영할 성부를 고르세요.")
            return
        dlg = ApplyDialog(r, res, self.w)
        if dlg.exec() == QDialog.DialogCode.Accepted and not self.apply(r, dlg.plan()):
            self._replan(r.region_id, res, dlg.plan().mode)

    @staticmethod
    def _result_text(res) -> str:
        m = res.meta
        rs = m.get("resources") or {}
        t = [f"{(m.get('model') or {}).get('name', res.settings.backend)} · {res.start:.2f}~{res.end:.2f}초 · 성부 {len(res.voices)}개 · 음표 "
             f"{sum(len(v.notes) for v in res.voices)}개"]
        src = (m.get("input") or {}).get("label")
        if src:
            t.append(f"분석한 소리: {src}")
        cost = []
        if m.get("elapsed_s") is not None:
            run = m.get("model_run") or {}
            cost.append(f"{m['elapsed_s']:.1f}초" + (f" (모델 불러오기 {run['load_s']:.1f}초, 추론 {run['infer_s']:.1f}초)" if run.get("infer_s") is not None else ""))
        if rs.get("peak_rss_mb"):
            cost.append(f"최대 RAM {rs['peak_rss_mb']:.0f}MB")
        cost.append(f"장치 {str(m.get('device', 'cpu')).upper()}" + (f" (VRAM {rs['gpu_peak_mb']:.0f}MB)" if rs.get("gpu_peak_mb") else ""))
        t.append(" · ".join(cost) + (" · 저장해 둔 결과를 다시 씀" if m.get("reused") else ""))
        off = [f"{x['slot'] + 1}번 {x['voiced_s']:.2f}초 ({x['reason']})" for x in m.get("slots") or () if x["voiced_s"] and not x["used"]]
        if off:
            t.append("성부로 쓰지 않은 모델 출력: " + ", ".join(off))
        t.append(HarmonyController._link_text(res))
        t += [f"주의: {x}" for x in CA.of_result(res)]
        return "\n".join(t)

    @staticmethod
    def _link_text(res) -> str:
        if not LK.checked(res):
            return "성부 연결: 검사하지 않음" if res.links is None else "성부 연결: 다시 검사해야 함"
        n = [sum(x["link"]["state"] == k for x in LK.of(res)) for k in (LK.SUSPECT, LK.UNSURE)]
        return f"성부 연결: 뒤바뀜 의심 {n[0]}곳, 연결 불확실 {n[1]}곳 (규칙으로 찾은 후보이며, 놓친 자리가 있을 수 있습니다)"

    def _result_label(self, region: ST.HarmonyRegion, res) -> str:
        i = [r.result_id for r in region.results].index(res.result_id) + 1
        n = "자동" if res.settings.expected_voices is None else f"{res.settings.expected_voices}성부"
        name = (res.meta.get("model") or {}).get("name", res.settings.backend)
        part = "" if res.start <= region.start + 0.02 and res.end >= region.end - 0.02 else f" · {res.start:.1f}~{res.end:.1f}초"
        return f"결과 {i}: {name} · {n}{part}" + (" · 출처 불명, 반영할 수 없음" if ST.scope_of(res) == ST.UNCLEAR else "") + (" (작업본의 바탕)" if res.result_id == region.active_result else "")

    # --- 보기 --------------------------------------------------------------------------------

    def set_active(self, on: bool) -> None:
        """성부 피아노 롤을 켜고 끈다. 메인 보컬의 피아노 롤은 숨기기만 하고 바꾸지 않는다."""
        on, w = bool(on), self.w
        r = self.current()
        if on and (r is None or not r.voices):
            self.error("먼저 '화음 분석'으로 구간을 분석하세요." if r is None else "이 구간에 성부가 없습니다. '빈 성부 추가'로 만들 수 있습니다.")
            on = False
            if r is None and not self.active:
                self.show_page(self.analyze_page)
        if on == self.active:
            self._sync_toggles()
            return
        if on and w.bass.active:
            w.bass.set_active(False)
        self.active = on
        for x in (w.view, w.keyboard):
            x.setVisible(not on)
        show_lyrics = w.lyrics.act_show.isChecked()
        w.lyric_lane.setVisible(show_lyrics and not on)
        w.lyric_label.setVisible(show_lyrics and not on)
        self.host.setVisible(on)
        self.mode_label.setVisible(on)
        if on:
            w.view.timeline_owner = False
            s = self._open_space(r)
            if r.index(self.voice_id) < 0:
                self.voice_id = r.voices[0].voice_id
            w.undo_group.setActiveStack(s.stack)
            self._layout()
            QTimer.singleShot(0, self._show_region)
            self.view.setFocus()
        else:
            if self._owner is not None:
                self._owner.timeline_owner = False
                self._owner = None
            self._drop_main_row()
            self._drop_side_rows()
            w.view.timeline_owner = True
            w.view.match_timeline()
            w.view.set_playhead(w.current_time())
            w.undo_group.setActiveStack(w.doc.undo_stack)
            w.view.setFocus()
        self._sync_toggles()
        self.refresh()
        w._update_actions()

    def _sync_toggles(self) -> None:
        for b in (self.analyze_page.edit, self.act_edit):
            if b.isChecked() != self.active:
                b.blockSignals(True)
                b.setChecked(self.active)
                b.blockSignals(False)

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        both = self.interval_page.both
        if both.isChecked() != (mode == SIDES):
            both.setChecked(mode == SIDES)
        if mode == SIDES and not self.active and self._compare is not None:
            self.set_active(True)
        i = self.view_mode.findData(mode)
        if self.view_mode.currentIndex() != i:
            self.view_mode.setCurrentIndex(i)
            return
        if self.active:
            self._layout()
            QTimer.singleShot(0, self._center_rows)  # 줄 높이가 정해진 뒤 음표가 보이는 높이로

    def _center_rows(self) -> None:
        for v in self.shown_views():
            notes = v.doc.score.notes()
            v.center_on_pitch((min(n.pitch for n in notes) + max(n.pitch for n in notes)) / 2) if notes else v.center_on_content()

    def select_voice(self, vid: str) -> None:
        r = self.current()
        if r is None or r.index(vid) < 0:
            return
        if vid != self.voice_id:
            old = self.view if self.active else None
            self.voice_id = vid
            if self.active:
                self._layout(old)
            self.refresh()
            self.w._update_actions()

    def _make_row(self, space: RegionSpace, vid: str) -> RollRow:
        w = self.w
        d = space.docs[vid]
        view = VoiceView(d, w.timeline, self)
        lane = LyricLane(d, w.timeline)
        lane.empty_text = "이 성부의 가사 없음 — '성부 가사' 탭에서 넣거나 메인 가사를 복사하세요"
        lane.can_realign = False
        lane.duration = self._duration()
        row = space.rows[vid] = RollRow(view, lane, PhoneLane(d, w.timeline))
        self.phones.connect_lane(row.phones, vid)
        row.show_phones(self.phones.shown)
        view.roll.refresh_looks(self.region(space.region_id).color(vid))
        if w.session.audio is not None:
            view.roll.set_audio_duration(w.session.audio.duration)
        view.set_snap_beats(w.view.snap_beats)
        view.mapper.row_height = w.view.mapper.row_height
        view.roll.relayout()
        view.roll.set_notes_visible(w.act_show_notes.isChecked())
        view.roll.curve_item.setVisible(w.act_show_curve.isChecked())
        view.roll.set_loop_region(w.player.loop_region if w.player.loop_enabled else None)
        view.entered.connect(self._own)
        view.chosen.connect(lambda _v, vid=vid: self.select_voice(vid))
        view.editFailed.connect(self.error)
        view.notePreviewRequested.connect(w.listening.preview_pitch)
        view.selectionInfoChanged.connect(lambda s, vid=vid: self.active and vid == self.voice_id and w.selection_label.setText(s))
        view.hoverInfoChanged.connect(lambda s: self.active and w.hover_label.setText(s))
        view.roll.selectionChanged.connect(self._on_selection)
        lane.syllablesSelected.connect(lambda ids, vid=vid: self._on_lane_syllables(vid, ids))
        lane.seekRequested.connect(w.seek)
        lane.playFromRequested.connect(w.lyrics.play_from)
        lane.actionRequested.connect(self.on_syllable_action)
        lane.editFailed.connect(self.error)
        w.range_fit.connect_lane(lane)
        self.splitter.addWidget(row)
        view.center_on_content()
        return row

    def _shown_ids(self, region: ST.HarmonyRegion) -> list[str]:
        if self.mode == SPLIT:
            return [v.voice_id for v in region.voices if v.visible or v.voice_id == self.voice_id]
        if self.mode == SIDES and self._compare is not None:
            return []
        return [self.voice_id]

    def _layout(self, old_view: VoiceView | None = None) -> None:
        """보기 방식에 맞춰 보일 줄을 고른다."""
        r, s = self.current(), self.space()
        if r is None or s is None or not self.active:
            return
        if self.mode == SIDES and self._compare is None:
            self.message("먼저 '음정·비교' 쪽에서 두 결과를 비교하세요.")
            self.set_mode(OVERLAY)
            return
        shown = self._shown_ids(r)
        for vid in shown or [self.voice_id]:
            if vid not in s.rows:
                self._make_row(s, vid)
        self._drop_side_rows()
        if self.mode == SIDES:
            self._make_side_rows(r)
        if self.mode == COMPARE and self._main_row is None:
            view = ReadOnlyView(self.w.doc, self.w.timeline)
            view.timeline_owner = False
            view.mapper.row_height = self.w.view.mapper.row_height
            view.roll.relayout()
            view.set_snap_beats(self.w.view.snap_beats)
            view.entered.connect(self._own)
            view.hoverInfoChanged.connect(self.w.hover_label.setText)
            self._main_row = RollRow(view)
            self._main_row.set_head("원래 보컬 (단일 피치 분석 · 여기서는 보기만)", "#A29BAB", False)
            self.splitter.insertWidget(0, self._main_row)
            if self.w.session.audio is not None:
                view.roll.set_audio_duration(self.w.session.audio.duration)
        elif self.mode != COMPARE:
            self._drop_main_row()
        lyrics = self.w.lyrics.act_show.isChecked()
        for sp in self._spaces.values():
            for vid, row in sp.rows.items():
                row.setVisible(sp is s and vid in shown)
        for i, vid in enumerate(shown):
            row = s.rows[vid]
            self.splitter.insertWidget(i + (1 if self._main_row is not None else 0), row)
            row.show_lane(lyrics and vid == self.voice_id)
        self.splitter.setSizes([1000 if not self.splitter.widget(i).isHidden() else 0 for i in range(self.splitter.count())])
        view = self.view
        if old_view is not None and old_view is not view and self.mode in (OVERLAY, FOCUS):  # 성부를 바꿔도 세로 위치·배율이 그대로 보이게
            view.mapper.row_height = old_view.mapper.row_height
            view.roll.relayout()
            view.verticalScrollBar().setValue(old_view.verticalScrollBar().value())
        self._own(self._side_rows[0].view if self._side_rows else view)
        t = self.w.current_time()
        for vw in self.shown_views():
            vw.match_timeline()
            vw.roll.set_playhead(t)
        self._refresh_list()
        self._refresh_ghosts()
        self._refresh_protect()

    def _refresh_protect(self) -> None:
        if getattr(self.w, "protect", None) is not None:
            self.w.protect.refresh()

    def set_protect_bands(self, pick) -> None:
        """v0.7.4.2: 성부마다 걸린 보호 구간을 피아노 롤 배경에. pick(구간들) → 그릴 것."""
        r, s = self.current(), self.space()
        if not self.active or r is None or s is None:
            return
        for vid, row in s.rows.items():
            row.view.roll.set_protect_spans(pick([x for x in r.protect.spans if x.applies_to(vid)]))

    def _drop_main_row(self) -> None:
        if self._main_row is not None:
            self._drop_row(self._main_row)
            self._main_row = None

    def _drop_row(self, row: RollRow) -> None:
        if self._owner is row.view:
            self._owner = None
        row.hide()
        row.setParent(None)
        row.deleteLater()

    def _drop_side_rows(self) -> None:
        for row in self._side_rows:
            self._drop_row(row)
        self._side_rows = []

    def _make_side_rows(self, region: ST.HarmonyRegion) -> None:
        """비교한 두 결과를 위아래 두 줄로. 짝지은 성부는 두 줄에서 같은 색이고, 확인할 차이는 두 줄에 함께 칠한다."""
        a, b, out = self._compare
        pair = {a.names.index(p["a"]): b.names.index(p["b"]) for p in out["pairs"]}
        color = {i: ST.PALETTE[i % len(ST.PALETTE)] for i in range(len(a.names))}
        rest = [j for j in range(len(b.names)) if j not in pair.values()]
        color_b = {**{j: color[i] for i, j in pair.items()}, **{j: ST.PALETTE[(len(a.names) + k) % len(ST.PALETTE)] for k, j in enumerate(rest)}}
        marks = [{"start": d["start"], "end": d["end"]} for d in out["review"]]
        for tag, side, colors in (("A", a, color), ("B", b, color_b)):
            d = VoiceDocument(self, region.region_id, "", QUndoStack(self))
            d.reset(ST.voice_project(region, ST.Voice("", side.label), self.w.doc.project.audio, self._tempo(), self._duration()))
            view = SideView(d, self.w.timeline)
            view.timeline_owner = False
            view.mapper.row_height = self.w.view.mapper.row_height
            view.roll.relayout()
            if self.w.session.audio is not None:
                view.roll.set_audio_duration(self.w.session.audio.duration)
            view.roll.set_ghosts([Ghost(f"{tag}{i}", f"{i + 1}", colors[i], tuple((n.start, n.end, n.pitch) for n in notes)) for i, notes in enumerate(side.notes)])
            view.roll.set_region_items(marks)
            view.entered.connect(self._own)
            view.hoverInfoChanged.connect(self.w.hover_label.setText)
            row = RollRow(view)
            row.set_head(f"{tag}: {side.label} (보기만)", ST.PALETTE[0] if tag == "A" else ST.PALETTE[1], False)
            self.splitter.addWidget(row)
            self._side_rows.append(row)
            view.center_on_content()

    def shown_views(self) -> list:
        s, r = self.space(), self.current()
        if not self.active or s is None or r is None:
            return []
        out = [s.rows[v].view for v in self._shown_ids(r) if v in s.rows] + [x.view for x in self._side_rows]
        return out + ([self._main_row.view] if self._main_row is not None else [])

    def _own(self, view) -> None:
        """가로 위치·배율은 한 뷰만 바꾼다. 마우스가 올라간 뷰가 주인이 되고 나머지는 따라간다."""
        if not self.active or view is self._owner:
            return
        if self._owner is not None:
            self._owner.timeline_owner = False
        view.match_timeline()
        self._owner = view
        view.timeline_owner = True
        self.sync_follow()

    def timeline_view(self):
        return self._owner or self.view

    def sync_follow(self) -> None:
        on = self.w.act_follow.isChecked()
        for v in self.shown_views():
            v.follow_playhead = on and v is self._owner

    def _follow_timeline(self) -> None:
        for v in self.shown_views():
            if v is not self._owner:
                v.match_timeline()

    def set_playhead(self, t: float) -> None:
        for v in self.shown_views():
            v.set_playhead(t)
        row = self.row
        if row is not None and row.lane.isVisible():
            sid = row.lane.set_playhead(t)
            row.view.roll.set_highlights(current=set(row.view.doc.lyrics.alignment.linked_notes(sid)) if sid else set())

    def set_snap(self, beats: float) -> None:
        for s in self._spaces.values():
            for row in s.rows.values():
                row.view.set_snap_beats(beats)

    def set_layers_visible(self, notes: bool | None = None, curve: bool | None = None, lyrics: bool | None = None) -> None:
        """보기 메뉴의 음표·피치 곡선·가사 표시를 성부 화면에도 적용한다."""
        for s in self._spaces.values():
            for vid, row in s.rows.items():
                if notes is not None:
                    row.view.roll.set_notes_visible(notes)
                if curve is not None:
                    row.view.roll.curve_item.setVisible(curve)
                if lyrics is not None:
                    row.view.roll.set_lyrics_visible(lyrics)
                    row.show_lane(lyrics and vid == self.voice_id)
        if lyrics and self.active:  # 성부 화면이 켜져 있으면 메인 가사 레인은 계속 숨긴다
            self.w.lyric_lane.hide()
            self.w.lyric_label.hide()

    def set_audio_duration(self, seconds: float) -> None:
        for s in self._spaces.values():
            for row in s.rows.values():
                row.view.roll.set_audio_duration(seconds)
                row.lane.duration = seconds

    def _sync_loop(self) -> None:
        p = self.w.player
        r = p.loop_region if p.loop_enabled else None
        for s in self._spaces.values():
            for row in s.rows.values():
                row.view.roll.set_loop_region(r)

    def _show_region(self) -> None:
        r = self.current()
        if self.active and r is not None:
            pad = max(0.3, 0.05 * (r.end - r.start))
            self.w.zoom_to_span(r.start - pad, r.end + pad)
            self._center_rows()

    def _go(self, a: float, b: float) -> None:
        self.w.reveal_time(a)
        self.w.seek(a)
        if self._side_rows and self._compare is not None:  # 두 줄의 세로 위치도 그 자리의 음에 함께 맞춘다
            near = sorted(n.pitch for side in self._compare[:2] for notes in side.notes for n in notes if n.end > a and n.start < b)
            if near:
                for row in self._side_rows:
                    row.view.center_on_pitch((near[0] + near[-1]) / 2)

    def _curve_layer(self, curve):
        """피치 곡선 → 겹쳐 그릴 MIDI 배열. 같은 곡선이면 다시 계산하지 않는다."""
        if curve is None:
            return None
        hit = self._curves.get(id(curve))
        if hit is None or hit[0] is not curve:
            if len(self._curves) > 32:
                self._curves.clear()
            hit = self._curves[id(curve)] = (curve, curve_layer(curve))
        return hit[1]

    def _refresh_ghosts(self) -> None:
        r, s = self.current(), self.space()
        if not self.active or r is None or s is None:
            return
        base = r.result()
        region_items = [it for it in (LK.base_items(base) if base is not None else ()) if r.marks.get(HREV.region_item_key(r, it)) not in (ST.CONFIRMED, ST.IGNORED)]
        links = HREV.link_rows(r)
        region_items += [x.item for x in links if x.open]
        self.link_lane.set_rows(links, self.link_key)
        self.link_row.setVisible(bool(links) and self.mode != SIDES)
        for vid in self._shown_ids(r):
            ghosts = []
            if vid == self.voice_id:
                if self.mode == OVERLAY:
                    for i, v in enumerate(r.voices):
                        if v.voice_id != vid and v.visible:
                            ghosts.append(Ghost(v.voice_id, f"{i + 1}", r.color(v.voice_id), tuple((n.start, n.end, n.pitch) for n in r.used_notes(v)),
                                                self._curve_layer(v.curve) if self.w.act_show_curve.isChecked() else None))
                elif self.mode == COMPARE:
                    ghosts.append(Ghost("main", "원", "#A29BAB", tuple((n.start, n.end, n.pitch) for n in self.w.doc.score.notes()
                                                                      if n.end > r.start and n.start < r.end), None, True))
                if self._compare is not None and self.interval_page.overlay.isChecked():
                    b = self._compare[1]
                    for i, notes in enumerate(b.notes):
                        ghosts.append(Ghost(f"cmp{i}", f"B{i + 1}", "#F0ECF6", tuple((n.start, n.end, n.pitch) for n in notes), None, True))
            roll = s.rows[vid].view.roll
            roll.set_ghosts(ghosts)
            roll.set_region_items(region_items)

    # --- 화면 갱신 -----------------------------------------------------------------------------

    def fill_sides(self) -> None:
        """'음정·비교'에서 고를 두 쪽: 작업본, 보관한 자동 결과, 그리고 '음원 분리'에서 고른 슬롯의 결과."""
        r, ip = self.current(), self.interval_page
        sides = [] if r is None else [("작업본 (편집 반영)", "work"), *((self._result_label(r, x), x.result_id) for x in r.results), *self.sep.sides()]
        for c, default in ((ip.side_a, 1), (ip.side_b, 0)):
            keep = c.currentData()
            c.clear()
            for name, key in sides:
                c.addItem(name, key)
            i = c.findData(keep)
            c.setCurrentIndex(i if i >= 0 else min(default, c.count() - 1))
        self._sync_compare()

    def _light_refresh(self) -> None:
        """음표 하나를 고칠 때마다 부르는 가벼운 갱신. 나머지는 잠깐 뒤 한 번에."""
        self._refresh_list()
        self._refresh_ghosts()
        self._sync_compare()
        self._timer.start()

    def refresh(self) -> None:
        r = self.current()
        if r is not None and r.index(self.voice_id) < 0:
            self.voice_id = r.voices[0].voice_id if r.voices else ""
            if self.active:
                if not r.voices:
                    self.set_active(False)
                    return
                self._layout()
        p = self.analyze_page
        p.region.blockSignals(True)
        p.region.clear()
        for x in (self.state.regions if self.state is not None else ()):
            p.region.addItem(f"{x.name} · {fmt_time(x.start)}~{fmt_time(x.end)} · 성부 {len(x.voices)}개", x.region_id)
        if r is not None:
            p.region.setCurrentIndex(p.region.findData(r.region_id))
        else:
            p.region.addItem("분석한 화음 구간이 없습니다")
        p.region.setEnabled(r is not None)
        p.region.blockSignals(False)
        keep = p.results.currentData()
        p.results.blockSignals(True)
        p.results.clear()
        for x in (r.results if r is not None else ()):
            p.results.addItem(self._result_label(r, x), x.result_id)
        i = p.results.findData(keep)
        p.results.setCurrentIndex(i if i >= 0 else p.results.count() - 1)
        p.results.blockSignals(False)
        self._show_result_info()
        voices = [(v.name, v.voice_id) for v in (r.voices if r is not None else ())]
        for c, keep in ((self.voice_combo, self.voice_id), (self.voices_page.target, None), (self.interval_page.a, None), (self.interval_page.b, None)):
            keep = keep or c.currentData()
            c.blockSignals(True)
            c.clear()
            for name, vid in voices:
                if c is not self.voices_page.target or vid != self.voice_id:  # 옮길 곳에 지금 성부는 넣지 않는다
                    c.addItem(name, vid)
            c.setCurrentIndex(max(0, c.findData(keep)) if c.count() else -1)
            c.blockSignals(False)
        ip = self.interval_page
        if len(voices) > 1 and ip.a.currentIndex() == ip.b.currentIndex():
            ip.b.blockSignals(True)
            ip.b.setCurrentIndex(1 if ip.a.currentIndex() == 0 else 0)
            ip.b.blockSignals(False)
        self._refresh_source()
        self.fill_sides()
        self._refresh_models()
        self._refresh_list()
        self._refresh_ghosts()
        self._refresh_protect()
        self.refresh_details()
        self.w._update_actions()
        self.w.range_fit.sync_target()

    def _refresh_list(self) -> None:
        r = self.current()
        counts = {v.voice_id: sum(1 for n in v.notes if r.note_state(v, n) in _DOUBTFUL) for v in (r.voices if r is not None else ())}
        self.voice_list.set_region(r, self.voice_id, counts)
        if r is None:
            return
        self.bar_label.setText(f"{r.name} · {r.start:.2f}~{r.end:.2f}초 · 자동 추정, 확인 필요 {sum(counts.values())}곳")
        s = self.space()
        for vid, row in (s.rows if s is not None else {}).items():
            if r.index(vid) >= 0:
                row.set_head(r.voice(vid).name + (" (잠김)" if r.voice(vid).locked else ""), r.color(vid), vid == self.voice_id)
                if row.view.roll.voice_color.name().lower() != r.color(vid).lower():
                    row.view.roll.refresh_looks(r.color(vid))

    def _refresh_source(self) -> None:
        """지금 보컬이 분석할 때와 다르면 알린다. 결과는 지우지 않는다."""
        src = self.w.session.pitch_source()
        p = self.analyze_page
        p.source.setText(f"분석할 소리: {src['label']}" if src else "프로젝트를 먼저 여세요.")
        set_warning(p.no_vocals, CA.NO_VOCALS if src is not None and src["kind"] == CA.ORIGINAL else "")
        r = self.current()
        res = r.result() if r is not None else None
        inp = (res.meta.get("input") or {}) if res is not None else {}
        old = src is not None and bool(inp) and (inp.get("kind"), inp.get("id")) != (src["kind"], src["input_id"])
        text = f"이 구간은 다른 소리({inp.get('label', '?')})로 분석한 결과입니다. 지금 소리는 {src['label']}입니다. 필요하면 다시 분석하세요." if old else ""
        if r is not None and r.missing:
            text += ("\n" if text else "") + f"읽지 못한 자동 결과가 {len(r.missing)}개 있습니다. 파일은 그대로 두었습니다."
        f = self.w.session.folder
        if r is not None and r.takes and f is not None and VR.left_behind(f.paths.harmony, replace(self.state, regions=(r,))):
            text += ("\n" if text else "") + ("0.7.5가 저장한 재채보 결과가 구간 전체의 결과 목록에 섞여 있습니다. 0.7.4~0.7.4.5에서 그것을 반영하면 다른 성부의 음표가 지워집니다. "
                                              "이 버전에서 한 번 저장하면 구버전이 보지 못하는 자리로 옮깁니다. 아직 파일을 바꾸지 않았습니다.")
        set_warning(p.stale, text)
        self.sep.refresh()

    def saved(self) -> None:
        """저장을 마쳤다. 옮길 것이 있다는 안내를 거둔다."""
        r = self.current()
        if r is not None and r.takes:
            self._refresh_source()

    def _show_result_info(self, *_a) -> None:
        r, p = self.current(), self.analyze_page
        res = r.result(p.results.currentData()) if r is not None and p.results.currentData() else None
        p.apply_result.setEnabled(res is not None)
        p.result_info.setText(self._result_text(res) + (f"\n만든 때: {res.meta['created'][:19].replace('T', ' ')} UTC" if res.meta.get("created") else "")
                              if res is not None else "")

    def refresh_details(self) -> None:
        self._refresh_groups()
        self._refresh_selection()
        self._refresh_intervals()
        self._refresh_lyrics()
        self.sep.notes_changed()
        self._refresh_voice_lyrics()
        self.w.review.set_harmony_items(HREV.items(self.state))
        self._refresh_links()
        self.guide.schedule()

    def _refresh_voice_lyrics(self) -> None:
        """'가사 인식' 쪽이 보일 때만 새로 그린다. 안 보이면 그 쪽을 열 때 한다."""
        if self.tabs.currentWidget() is self.voice_lyrics.page:
            self.voice_lyrics.refresh()
        self.voice_text.sync_wave()

    def update_actions(self, has_audio: bool, is_open: bool, busy: bool) -> None:
        p, r = self.analyze_page, self.current()
        self.act_open.setEnabled(is_open)
        p.run_new.setEnabled(has_audio and is_open and not busy)
        p.run_again.setEnabled(has_audio and is_open and not busy and r is not None)
        for b in (p.delete_region, p.edit, p.use_region, self.act_edit, self.act_export):
            b.setEnabled(r is not None)
        base = r.result() if r is not None else None
        p.check_links.setEnabled(has_audio and is_open and not busy and base is not None and len(base.voices) > 1 and not LK.checked(base))
        if self.active:
            self.w.act_revert.setEnabled(False)  # 메인 보컬에 하는 일이다. 성부는 '보관한 자동 결과'에서 되돌린다
        self.act_separate.setEnabled(is_open)
        self.act_export_separated.setEnabled(is_open and self.sep.sep is not None)
        self.sep.update_actions(has_audio, is_open, busy)
        self.voice_lyrics.update_actions(busy)
        self.voices_page.setEnabled(r is not None)
        self.interval_page.setEnabled(r is not None and bool(r.voices))
        self.lyrics_page.setEnabled(self.doc is not None)

    # --- 고른 음표 ------------------------------------------------------------------------------

    def selected(self) -> list:
        d, v = self.doc, self.view
        if d is None or v is None:
            return []
        try:
            return sorted((d.score.get(i) for i in v.selected_ids() if i in d.score), key=lambda n: n.start)
        except RuntimeError:  # 창을 닫는 중
            return []

    def selected_ids(self) -> list[str]:
        return [n.id for n in self.selected()]

    def _on_selection(self) -> None:
        if self.active and isValid(self.voices_page.note_info):  # 창을 닫을 때 장면이 지워지며 오는 신호는 넘긴다
            self._refresh_selection()
            self.w._update_actions()
            notes = self.selected()
            row = self.row
            if notes and row is not None:
                n2s = row.view.doc.lyrics.alignment.note_to_syllables
                sids = list(dict.fromkeys(s for n in notes for s in n2s.get(n.id, ())))
                if sids:
                    row.lane.select(sids, emit=False)
                    self.lyrics_page.select(sids)

    def _refresh_selection(self) -> None:
        from amp.app.pianoroll.voices import note_tip
        from amp.core.pitch import note_name

        notes, d, r = self.selected(), self.doc, self.current()
        p = self.voices_page
        has = bool(notes)
        for b in (*p.marks.values(), p.buttons["split"]):
            b.setEnabled(has)
        for b in (p.buttons["move"], p.target):
            b.setEnabled(has and p.target.count() > 0)
        if r is None or not has:
            p.note_info.setText("음표를 고르면 상태와 이유를 보여 줍니다.")
        elif len(notes) == 1:
            n, info = notes[0], d.note_info(notes[0])
            score = f"\n{info.score_text()} ({SCORE_NOTES[info.score_kind]})" if info is not None and info.score is not None else ""
            p.note_info.setText(f"{note_name(n.pitch)} · {n.start:.3f}~{n.end:.3f}초\n{note_tip(d, n)}{score}")
        else:
            states = {}
            for n in notes:
                k = ST.STATE_LABELS[d.note_state(n)]
                states[k] = states.get(k, 0) + 1
            p.note_info.setText(f"음표 {len(notes)}개: " + ", ".join(f"{k} {c}" for k, c in states.items()))
        text = "음표 두 개를 고르면 두 음의 간격을 보여 줍니다. 한 음만 고르면 함께 울리는 다른 성부와의 간격을 보여 줍니다."
        if r is not None and len(notes) == 2:
            x = IV.of_notes(r, notes[0].id, notes[1].id)
            text = self._interval_text(x)
        elif r is not None and len(notes) == 1:
            lines = []
            for v in r.voices:
                if v.voice_id == self.voice_id:
                    continue
                for m in v.notes:
                    if min(m.end, notes[0].end) - max(m.start, notes[0].start) >= IV.MIN_OVERLAP_S:
                        lines.append(self._interval_text(IV.of_notes(r, notes[0].id, m.id)))
            text = "\n".join(lines) or "함께 울리는 다른 성부의 음이 없습니다."
        self.interval_page.selected.setText(text)

    @staticmethod
    def _interval_text(x: dict | None) -> str:
        if x is None:
            return ""
        c = f"{x['semitones']:+d}반음" + (f", 실제 {x['cents']:+.0f}센트" if x["cents"] is not None else "")
        return f"{x['voice_a']} → {x['voice_b']}: {x['name']} ({c}), 함께 울림 {x['overlap_s']:.2f}초"

    def mark_selected(self, mark: str | None) -> None:
        ids = self.selected_ids()
        if not ids:
            self.error("표시할 음표를 먼저 고르세요.")
            return
        self.mark({i: mark for i in ids}, ids)

    def mark(self, updates: dict, select=()) -> None:
        r = self.current()
        new = self._guard(lambda: r.with_marks(updates))
        if new is not None and new.marks != r.marks:
            label = next((ST.STATE_LABELS[m] for m in updates.values() if m), "표시 지움")
            self.push(new, f"성부 음표 표시: {label}", select)

    # --- 성부 관리 --------------------------------------------------------------------------------

    def set_voice_fields(self, vid: str, fields: dict) -> None:
        """보기·재생 설정, 잠금, 색. 음표를 바꾸지 않으므로 실행 취소 기록에 넣지 않는다."""
        r = self.current()
        if r is None or r.index(vid) < 0:
            return
        new = replace(r.voice(vid), **fields)
        s = self.space()
        if vid in s.docs:
            s.docs[vid].synced = new
        self.w.doc.project.harmony = self.state.with_region(r.with_voice(new))
        self.w.doc.mark_modified()
        if "visible" in fields and self.active and self.mode == SPLIT:
            self._layout()
        self._refresh_list()
        self._refresh_ghosts()
        self.guide.apply_mix()

    def pick_color(self, vid: str) -> None:
        c = QColorDialog.getColor(QColor(self.current().color(vid)), self.w, "성부 색")
        if c.isValid():
            self.set_voice_fields(vid, {"color": c.name()})

    def on_action(self, key: str) -> None:
        r = self.current()
        if r is None:
            return
        vid = self.voice_id
        if key == "add":
            new, nid = E.add_voice(r)
            self.push(new, "성부 추가")
            self.select_voice(nid)
        elif not vid:
            self.error("성부가 없습니다. '빈 성부 추가'로 만드세요.")
        elif key == "rename":
            name, ok = QInputDialog.getText(self.w, "성부 이름", "이름:", text=r.voice(vid).name)
            if ok:
                self.rename(vid, name)
        elif key == "delete":
            v = r.voice(vid)
            ans = QMessageBox.question(self.w, "성부 삭제", f"'{v.name}'(음표 {len(v.notes)}개)을 작업본에서 뺍니다. 실행 취소로 되살릴 수 있습니다. 계속할까요?")
            if ans == QMessageBox.StandardButton.Yes:
                self._do(lambda: E.delete_voice(r, vid), "성부 삭제")
        elif key == "link":
            self.link_dialog()
        elif key == "split":
            self.split_selected()
        elif key == "move":
            self.move_selected(self.voices_page.target.currentData())
        elif len(r.voices) < 2:
            self.error("성부가 둘 이상 있어야 합니다.")
        elif key == "merge":
            dlg = MergeDialog(r, vid, self.w)
            if dlg.exec() == QDialog.DialogCode.Accepted:
                self.merge(*dlg.values())
        elif key == "swap":
            dlg = SwapDialog(r, vid, self._swap_span(r), self.w)
            if dlg.exec() == QDialog.DialogCode.Accepted:
                self.swap(*dlg.values())

    def _swap_span(self, r: ST.HarmonyRegion) -> tuple[float, float]:
        notes, loop = self.selected(), self.w.player.loop_region
        if loop is not None and loop[1] > r.start and loop[0] < r.end:
            return max(loop[0], r.start), min(loop[1], r.end)
        return (notes[0].start, max(n.end for n in notes)) if notes else (r.start, r.end)

    def _do(self, fn, text: str, select=()) -> bool:
        """새 구간을 만들어 기록에 넣는다. 만들지 못하면(잠금 등) 이유만 알리고 바꾸지 않는다."""
        new = self._guard(fn)
        if new is None:
            return False
        self.push(new, text, select)
        return True

    def link_candidates(self) -> list[tuple[str, str, str]]:
        """다른 구간의 성부 (표시할 글, 구간 id, 성부 id). 가운데 음높이가 가까운 것부터. 순서는 제안일 뿐이고 같은 사람이라는 뜻이 아니다."""
        from amp.core.pitch import note_name

        r = self.current()
        mid = lambda v: float(np.median([n.pitch for n in v.notes])) if v.notes else None  # noqa: E731
        me = mid(r.voice(self.voice_id))
        out = []
        for x in self.state.regions:
            for v in x.voices if x.region_id != r.region_id else ():
                m = mid(v)
                far = abs(m - me) if m is not None and me is not None else 999.0
                out.append((far, f"{x.name} · {v.name}" + (f" (가운데 음 {note_name(round(m))})" if m is not None else ""), x.region_id, v.voice_id))
        return [(label, rid, vid) for _far, label, rid, vid in sorted(out, key=lambda t: t[0])]

    def link_dialog(self) -> None:
        cands = self.link_candidates()
        if not cands:
            self.error("성부가 있는 다른 화음 구간이 없습니다.")
            return
        label, ok = QInputDialog.getItem(self.w, "다른 구간의 성부와 잇기",
                                         f"'{self.current().voice(self.voice_id).name}'에 이름과 색을 그대로 쓸 성부를 고르세요. 음높이가 가까운 순서로 보여 주며, 같은 사람인지는 판정하지 않습니다. "
                                         "음표는 합치지 않습니다.", [c[0] for c in cands], 0, False)
        if ok:
            _l, rid, vid = next(c for c in cands if c[0] == label)
            self.link_voice(rid, vid)

    def link_voice(self, rid: str, vid: str) -> bool:
        """다른 구간의 성부와 같은 이름·색을 쓴다 (사용자가 고른 경우에만). 두 구간의 음표는 각각 그대로다."""
        src, me = self.region(rid), self.voice_id
        ok = src.voice(vid).name == self.current().voice(me).name or self.rename(me, src.voice(vid).name)
        if ok:
            self.set_voice_fields(me, {"color": src.color(vid)})
        return ok

    def rename(self, vid: str, name: str) -> bool:
        return self._do(lambda: E.rename_voice(self.current(), vid, name), "성부 이름")

    def move_selected(self, target: str | None) -> bool:
        ids = self.selected_ids()
        if not ids or not target:
            self.error("옮길 음표를 먼저 고르세요.")
            return False
        return self._do(lambda: E.move_notes(self.current(), ids, target), f"음표 {len(ids)}개 성부 옮기기", ids)

    def split_selected(self) -> bool:
        ids = self.selected_ids()
        made = self._guard(lambda: E.split_voice(self.current(), self.voice_id, ids))
        if made is None:
            return False
        self.push(made[0], "새 성부로 나누기", ids)
        self.select_voice(made[1])
        return True

    def merge(self, target: str, other: str) -> bool:
        r = self.current()
        dup = E.merge_preview(r, target, other).duplicates
        moved = [n.id for n in r.voice(other).notes]
        ok = self._do(lambda: E.merge_voices(r, target, other), "성부 합치기", moved)
        if ok:
            self.select_voice(target)
            if dup:
                self.message(f"같은 음 {len(dup)}쌍을 지우지 않고 남겼습니다. 필요 없는 쪽을 지우거나 '제외'로 표시하세요.", 10000)
        return ok

    def swap(self, a: str, b: str, t0: float, t1: float) -> bool:
        return self._do(lambda: E.swap_voices(self.current(), a, b, t0, t1), "구간에서 성부 바꾸기")

    # --- 복사·붙여넣기 -------------------------------------------------------------------------------

    def copy_selected(self) -> None:
        notes = self.selected()
        if not notes:
            self.error("복사할 음표를 먼저 고르세요.")
            return
        self.clip = [(n.start - notes[0].start, n.duration, n.pitch) for n in notes]
        self.message(f"음표 {len(notes)}개를 복사했습니다. Ctrl+V로 재생 위치에 붙여넣습니다.", 4000)

    def paste_at_playhead(self) -> None:
        self.paste(self.w.current_time())

    def paste(self, t: float) -> bool:
        """t초부터 지금 성부에 붙여넣는다. 붙여넣은 음표는 직접 추가한 음표가 된다."""
        if not self.clip or self.doc is None:
            self.error("붙여넣을 음표가 없습니다. 음표를 골라 복사하세요.")
            return False
        t = max(0.0, t)
        return self._guard(lambda: (self.doc.paste_notes([editing.create_note(t + s, t + s + d, p) for s, d, p in self.clip]), True)[1]) or False

    # --- 오른쪽 클릭 메뉴 ------------------------------------------------------------------------------

    def fill_menu(self, menu: QMenu, view: VoiceView, note, pos) -> None:
        r, d = self.current(), view.doc
        t = view.mapper.x_to_time(pos.x())

        def add(m, text, slot, enabled=True):
            a = m.addAction(text)
            a.setEnabled(bool(enabled))
            a.triggered.connect(lambda _c=False: slot())
            return a

        if note is not None:
            at = view._snap(t, False)
            if not note.start + editing.MIN_NOTE_DURATION <= at <= note.end - editing.MIN_NOTE_DURATION:
                at = t
            add(menu, "여기서 분할", lambda: view._guard(lambda: d.split_note(note.id, at)))
            add(menu, "선택한 음표 병합", lambda: view._guard(lambda: d.merge_notes(view.selected_ids())), len(view.selected_ids()) >= 2)
            menu.addSeparator()
            sub = menu.addMenu("다른 성부로 옮기기")
            for v in r.voices:
                if v.voice_id != d.voice_id:
                    add(sub, v.name, lambda vid=v.voice_id: self.move_selected(vid), not v.locked)
            add(menu, "새 성부로 나누기", self.split_selected)
            sub = menu.addMenu("표시")
            for key, label in ((ST.CONFIRMED, "확정"), (ST.IGNORED, "검토 안 함(무시)"), (ST.EXCLUDED, "제외"), (ST.REDO, "재분석 필요"), (None, "표시 지우기")):
                add(sub, label, lambda k=key: self.mark_selected(k))
            menu.addSeparator()
            add(menu, "복사", self.copy_selected)
            add(menu, "이 음표 반복 재생", self.w.listening.loop_selected_notes)
            add(menu, "이 음표 구간 다시 분석…", self._reanalyze_selected)
            menu.addSeparator()
            add(menu, "삭제", self.w.delete_selected)
        else:
            add(menu, "여기에 음표 추가", lambda: view.add_note_at(pos))
            add(menu, "여기에 붙여넣기", lambda: self.paste(view._snap(t, False)), self.clip)
            menu.addSeparator()
            add(menu, "구간에서 성부 서로 바꾸기…", lambda: self.on_action("swap"), len(r.voices) > 1)
            near = min((x for x in HREV.link_rows(r) if abs(x.at - t) <= 0.6), key=lambda x: abs(x.at - t), default=None)
            if near is not None:
                self._fill_link_menu(menu.addMenu(f"성부 연결 경고 {near.at:.2f}초 ({sign(near)[1]})"), near)
            if view.roll.loop_region is not None:
                add(menu, "반복 구간 다시 분석…", lambda: self.request_span(*view.roll.loop_region))
        menu.addSeparator()
        self.w.fill_roll_menu(menu, note, t)  # v0.7.4.2: 보호 구간 등 보컬 피아노 롤과 같은 항목

    def _reanalyze_selected(self) -> None:
        notes = self.selected()
        if notes:
            self.request_span(notes[0].start, max(n.end for n in notes))

    # --- 음정·비교 ------------------------------------------------------------------------------------

    def _refresh_intervals(self) -> None:
        r, p = self.current(), self.interval_page
        a, b = p.a.currentData(), p.b.currentData()
        segs = IV.segments(r, a, b) if r is not None and a and b and a != b else []
        fill(p.segments, [(fmt_time(s.start), s.name, "—" if s.cents is None else f"{s.cents:+.0f}", f"{s.duration:.2f}초", "불확실" if s.uncertain else "") for s in segs],
             [(s.start, s.end) for s in segs])
        dist = IV.distribution(segs)
        p.dist.setText("구간 분포: " + " · ".join(f"{name} {t:.1f}초" + (f"(불확실 {u:.1f})" if u >= 0.05 else "") for name, t, u in dist[:8]) if dist else
                       "두 성부가 함께 울리는 곳이 없습니다." if a and b and a != b else "서로 다른 성부 둘을 고르세요.")

    def _side(self, key: str):
        """비교할 한쪽. 없어진 결과면 None."""
        r = self.current()
        if key == "work":
            return CMP.side_of_region(r)
        if ":" in key:
            return self.sep.side(r, key)
        res = r.result(key)
        return CMP.side_of_result(res, self._result_label(r, res)) if res is not None else None

    def run_compare(self) -> None:
        p, r = self.interval_page, self.current()
        if r is None or not p.side_a.currentData() or not p.side_b.currentData():
            return
        try:
            a, b = self._side(p.side_a.currentData()), self._side(p.side_b.currentData())
            out = CMP.compare(a, b)
        except ValueError as e:
            p.result.setText(str(e))
            return
        self._compare = (a, b, out)
        self._compare_of = (r.region_id, r, p.side_a.currentData(), p.side_b.currentData())
        p.set_running(True)
        p.result.setText(self.compare_text(out))
        warn = CMP.OCTAVE, CMP.CROSS, CMP.JOINT
        fill(p.diffs, [(fmt_time(d["start"]), f"{d['end'] - d['start']:.2f}초", ("⚠ " if d["group"] in warn else "") + CMP.GROUP_LABELS[d["group"]], d["voices"])
                       for d in out["review"]], [(d["start"], d["end"], d["text"]) for d in out["review"]])
        self._sync_compare()
        if self.active and self.mode == SIDES:
            self._layout()
        self._refresh_ghosts()

    def _sync_compare(self) -> None:
        """비교 뒤에 작업본이나 구간이 바뀌었는지 보고, 지난 비교를 지금 것처럼 보이지 않게 한다."""
        r = self.current()
        if self._compare_of is not None:
            rid, was, a, b = self._compare_of
            if r is None or r.region_id != rid or any((self._side(k) if ":" in k else k == "work" or r.result(k)) in (None, False) for k in (a, b)):
                self.end_compare()
            else:
                work = any(k == "work" or k.startswith("voice:") for k in (a, b))
                set_warning(self.interval_page.stale, "비교한 뒤 작업본이 바뀌었습니다. '비교'를 다시 누르세요." if work and r is not was else "")
        for x in (self.act_prev_diff, self.act_next_diff):
            x.setEnabled(self._compare is not None and self.interval_page.diffs.rowCount() > 0)
        self.act_end_diff.setEnabled(self._compare is not None)

    def step_diff(self, by: int) -> None:
        if self._compare is None:
            return
        if not self.interval_page.step(by):
            self.message("더 이상 차이가 없습니다." if by > 0 else "첫 차이입니다.", 3000)

    def end_compare(self, *_a) -> None:
        self._compare = self._compare_of = None
        self.interval_page.set_running(False)
        if self.mode == SIDES:
            self.set_mode(OVERLAY)
        self._sync_compare()
        self._refresh_ghosts()

    @staticmethod
    def compare_text(c: dict) -> str:
        def cost(s: dict) -> str:
            out = [f"{s['elapsed_s']:.1f}초"] if s.get("elapsed_s") is not None else []
            out += [f"RAM {s['peak_rss_mb']:.0f}MB"] if s.get("peak_rss_mb") else []
            out += [f"VRAM {s['gpu_peak_mb']:.0f}MB"] if s.get("gpu_peak_mb") else []
            return " · 처리 " + ", ".join(out) if out else ""

        lines = [f"{k}: 성부 {s['voices']}개, 음표 {s['notes']}개, 교차 {len(s['crossings'])}곳, 불확실 {s['uncertain_s']:.1f}초{cost(s)}"
                 for k, s in (("A", c["a"]), ("B", c["b"]))]
        for p in c["pairs"]:
            med = "—" if p["median_abs_cents"] is None else f"{p['median_abs_cents']:.0f}센트"
            lines.append(f"{p['a']} ↔ {p['b']}: 같은 음표 {p['notes_same']}개, A에만 {p['notes_only_a']}, B에만 {p['notes_only_b']}, 피치 차이 중앙값 {med}")
        for key, names in (("A에만 있는 성부", c["only_a"]), ("B에만 있는 성부", c["only_b"])):
            if names:
                lines.append(f"{key}: {', '.join(names)}")
        if c["onset_diff_ms"] is not None:
            lines.append(f"같은 음표의 시작 차이 중앙값 {c['onset_diff_ms']:.0f}ms, 끝 차이 {c['offset_diff_ms']:.0f}ms")
        if not c["same_input"]:
            lines.append("⚠ 두 결과는 분석한 소리가 다릅니다. 방식의 차이와 소리의 차이가 섞여 있으므로 분석 방식끼리 견주는 근거로 쓰지 마세요.")
        if c["review"]:
            n = {g: sum(d["group"] == g for d in c["review"]) for g in CMP.GROUP_LABELS}
            lines.append("확인할 차이: " + " · ".join(f"{CMP.GROUP_LABELS[g]} {k}곳" for g, k in n.items() if k))
        else:
            lines.append("확인할 차이를 찾지 못했습니다.")
        return "\n".join(lines + ["성부는 번호가 아니라 음높이가 이어지는 모양으로 짝지었습니다. 어느 쪽이 맞는지는 판단하지 않습니다."])

    # --- 성부별 가사 -----------------------------------------------------------------------------------

    def _refresh_groups(self) -> None:
        """멜리스마 판정은 보컬과 같은 규칙을 성부의 음표·곡선에 쓴다. 겹친 소리의 시작 세기는 성부별 근거가 아니므로 넣지 않는다."""
        row, d = self.row, self.doc
        if row is None or d is None:
            return
        a = d.project.analysis
        d.groups = vocal.analyze(d.lyrics, d.score.notes(), a.pitch_curve if a is not None else None) if not d.lyrics.is_empty else {}
        row.lane.set_vocal_groups(d.groups)
        row.view.roll.set_vocal_groups(d.groups)

    def _refresh_lyrics(self) -> None:
        self.voice_text.refresh()
        self.phones.refresh()

    def apply_lyrics(self, text: str) -> bool:
        d = self.doc
        if d is None:
            return False
        self._ensure_active()
        kept = raw.original(d.lyrics)
        text = kept if text == editor_text(kept) else text  # 편집기는 줄바꿈 종류와 붙임 공백을 바꿔 보여 준다. 고치지 않았으면 원문 그대로 둔다
        ok = SA.push(d, lambda s: guard.set_text(s, text), "성부 가사 수정", self.error)
        self._refresh_lyrics()
        return ok

    def copy_main_lyrics(self) -> None:
        r, d = self.current(), self.doc
        if d is None:
            return
        new = LM.copy_range(self.w.doc.lyrics, r.start, r.end)
        if new.is_empty:
            self.error("이 구간에 시간이 정렬된 메인 가사가 없습니다. 먼저 메인 가사를 정렬하거나 직접 입력하세요.")
            return
        n = len(new.text.syllables)
        text = f"메인 가사 {n}음절을 '{r.voice(self.voice_id).name}'에 복사하고 이 성부의 음표에 이을까요?\n\n이 성부가 실제로 같은 가사를 부르는지는 확인하지 않았습니다."
        if not d.lyrics.is_empty:
            text += "\n지금 있는 성부 가사는 바뀝니다. 실행 취소할 수 있습니다."
        if QMessageBox.question(self.w, "메인 가사 복사", text) == QMessageBox.StandardButton.Yes:
            self._ensure_active()
            self._guard(lambda: d.push_lyrics(guard.with_guard(linking.auto_link(new, d.score.notes()), removed=d.lyrics.guard.removed), "메인 가사 복사"))
            self._refresh_lyrics()

    def on_syllable_action(self, kind: str, ids: list) -> None:
        d = self.doc
        ids = [i for i in ids if d is not None and i in d.lyrics.text.index]
        if not ids:
            self.error("음절을 먼저 고르세요.")
            return
        self._ensure_active()
        if kind == "range_fit":
            self.w.range_fit.open(ids)
        elif kind == "loop":
            ts = [d.lyrics.alignment.timing(i) for i in ids if d.lyrics.alignment.timing(i).aligned]
            if ts:
                self.w.listening.loop_range(min(t.start for t in ts), max(t.end for t in ts))
            else:
                self.error("시간이 있는 음절이 아니라 반복할 구간이 없습니다.")
        elif kind == "pron":
            e = d.lyrics.pronunciation.get(ids[0])
            text, ok = QInputDialog.getText(self.w, "발음 고치기", f"'{d.lyrics.text.syllable(ids[0]).text}'의 발음:", text=e.text if e is not None else "")
            if ok:
                self.set_pronunciation(ids[0], text)
        elif not self.voice_text.action(kind, ids):
            try:
                if not SA.link_action(d, self.selected(), kind, ids, self.w, self.error):
                    SA.vocal_action(d, getattr(d, "groups", {}), self.selected_ids(), kind, ids, self.error, self.w.statusBar())
            except ValueError as e:
                self.error(str(e))

    def set_pronunciation(self, sid: str, text: str) -> None:
        self._guard(lambda: self.doc.push_lyrics(pronunciation.set_user(self.doc.lyrics, sid, text.strip()), "성부 발음 수정"))

    def _highlight(self, ids: list) -> None:
        d, v = self.doc, self.view
        if d is not None and v is not None:
            v.roll.set_highlights(notes={n for s in ids for n in d.lyrics.alignment.linked_notes(s)})

    def _on_lane_syllables(self, vid: str, ids: list) -> None:
        if vid == self.voice_id:
            self.lyrics_page.select(ids)
            self._highlight(ids)

    def _on_table_syllables(self, ids: list) -> None:
        if self.row is not None:
            self.row.lane.select(ids, emit=False)
            self._highlight(ids)
            t = self.doc.lyrics.alignment.timing(ids[0]) if ids else None
            if t is not None and t.aligned and self.active:
                self.w.reveal_time(t.start)

    # --- 검토 목록 (ReviewController.register) ----------------------------------------------------------------

    def review_mark(self, items: list[ReviewItem], status: str) -> None:
        by_region: dict[str, list[ReviewItem]] = {}
        for it in items:
            hit = HREV.find(self.state, it)
            if hit is not None:
                by_region.setdefault(hit[0].region_id, []).append(it)
        for rid, its in by_region.items():
            if self.state.active != rid:
                self.select_region(rid)
            self.mark(HREV.mark_updates(its, status))

    def review_span(self, it: ReviewItem) -> tuple[float, float]:
        """'구간 반복'·'구간 확대'로 들려주고 보여 줄 범위. 연결 경고는 만나기 전과 헤어진 뒤가 모두 들어가야 비교할 수 있다."""
        row = self.link(it.key)
        return self.link_span(row) if row is not None else (it.start - 0.3, it.end + 0.3)

    def review_reveal(self, it: ReviewItem) -> None:
        hit = HREV.find(self.state, it)
        if hit is None:
            return
        region, voice = hit
        row = self.link(it.key)
        if row is not None:
            self._focus_link(row)
            return
        if self.state.active != region.region_id:
            self.select_region(region.region_id)
        self.set_active(True)
        if voice is not None:
            self.select_voice(voice.voice_id)
            self.view.roll.select_ids(list(it.note_ids))
            self.view.center_on_pitch(self.doc.score.get(it.note_ids[0]).pitch)
        self.w.reveal_time(it.start)

    def review_edit(self, it: ReviewItem, lyrics: bool) -> None:
        self.review_reveal(it)
        self.show_page(self.lyrics_page if lyrics else self.voices_page)
        if self.view is not None:
            self.view.setFocus()

    # --- 성부 연결 경고 (v0.7.4.5) ---------------------------------------------------------------------
    # 경고는 자동 결과에, 결정은 구간의 표시에 있다. 경고만으로 음표를 바꾸지 않는다. 교환은 사용자가 확인 창에서 누를 때만 한다

    def links(self) -> list[HREV.LinkRow]:
        """모든 구간의 연결 경고 (시간 순)."""
        return [x for r in (self.state.regions if self.state is not None else ()) for x in HREV.link_rows(r)]

    def link(self, key: str) -> HREV.LinkRow | None:
        return next((x for x in self.links() if x.key == key), None) if HREV.is_link(key) else None

    @staticmethod
    def link_span(row: HREV.LinkRow) -> tuple[float, float]:
        return max(0.0, min(row.at - 1.2, float(row.item["start"]) - 0.4)), max(row.at + 1.8, float(row.item["end"]) + 1.0)

    def _focus_link(self, row: HREV.LinkRow) -> None:
        """그 자리로 옮겨 두 성부가 보이게 하고 확인 상자를 채운다."""
        if self.state.active != row.region_id:
            self.select_region(row.region_id)
        self.set_active(True)
        self.link_key = row.key
        if self.voice_id not in (row.a, row.b):
            self.select_voice(row.a)
        a, b = self.link_span(row)
        self.w.review.panel.show_link_box(True)  # 상자가 열리며 화면 폭이 바뀔 수 있어 옮기기 전에 연다
        self.w.seek(a)  # 재생 위치를 따라 화면이 움직이므로 화면은 그 뒤에 맞춘다
        self.w.reveal_span(a, b, row.at)
        _t, m = HREV.pair_midi(self.current(), row.a, row.b, a, b)
        if self.view is not None and np.isfinite(m).any():
            self.view.center_on_pitch(float(np.nanmedian(m)))
        self._refresh_ghosts()
        self._refresh_links()

    def show_link(self, key: str) -> None:
        row = self.link(key)
        if row is None:
            return
        panel = self.w.review.panel
        self._focus_link(row)
        if panel.current_key() != key and not panel.select_key(key):
            panel.table.clearSelection()  # 필터에 가려 목록에 없다. 다른 항목이 골라진 채로 두면 단추가 그 항목에 걸린다
            panel.show_link_box(True)
        self.w.show_side_panel(panel)
        if self.view is not None:
            self.view.setFocus()

    def step_link(self, by: int) -> None:
        """남은(정하지 않았거나 보류한) 경고 가운데 앞뒤 것으로."""
        rows = self.links()
        here = self.link(self.link_key)
        at = (here.at, here.key) if here is not None else (self.w.current_time(), "")
        rest = [x for x in rows if x.open and x.key != self.link_key and ((x.at, x.key) > at if by > 0 else (x.at, x.key) < at)]
        if not rest:
            left = sum(x.open for x in rows)
            self.message(("뒤에" if by > 0 else "앞에") + " 남은 연결 경고가 없습니다." + (f" 모두 {left}곳이 남아 있습니다." if left else ""))
            return
        self.show_link((min if by > 0 else max)(rest, key=lambda x: (x.at, x.key)).key)

    def loop_link(self, key: str = "") -> None:
        row = self.link(key or self.link_key)
        if row is None:
            self.message("성부 연결 경고를 먼저 고르세요.")
            return
        self.w.listening.set_region(*self.link_span(row), enable=True, play=True)

    def on_link_action(self, kind: str) -> None:
        if kind in ("prev", "next"):
            self.step_link(-1 if kind == "prev" else 1)
        elif kind == "loop":
            self.loop_link()
        elif self.link(self.link_key) is not None:
            self.decide_link(self.link_key, kind)

    def decide_link(self, key: str, kind: str) -> bool:
        """keep·hold·open은 표시만 바꾸고, swap은 확인 창을 거쳐 두 성부를 바꾼다."""
        row = self.link(key)
        if row is None:
            return False
        if self.state.active != row.region_id:
            self.select_region(row.region_id)
        if kind == "swap":
            region = self.current()
            dlg = LinkSwapDialog(region, row, self.w)
            return dlg.exec() == QDialog.DialogCode.Accepted and self.apply_swap(dlg.plan, key)
        mark = HREV.DECISIONS.get(kind)
        new = self.current().with_marks({key: mark})
        if new.marks != self.current().marks:
            self.push(new, f"성부 연결 경고: {HREV.DECISION_NAMES.get(kind, '검토 필요로')}")
        return True

    def apply_swap(self, plan: E.SwapPlan, key: str = "") -> bool:
        """교환과 '교환함' 표시를 실행 취소 한 단계로 넣는다. 미리보기를 만든 뒤 작업본이 바뀌었으면 넣지 않는다."""
        if self.region(plan.before.region_id) is not plan.before:
            self.error("미리보기를 만든 뒤 작업본이 바뀌어 교환하지 않았습니다. 바뀐 작업본으로 다시 확인하세요.")
            return False
        if plan.blocked:
            self.error(plan.blocked)
            return False
        if self.state.active != plan.before.region_id:
            self.select_region(plan.before.region_id)
        self.push(plan.region.with_marks({key: HREV.DECISIONS[HREV.SWAPPED]}) if key else plan.region, "이 자리부터 두 성부 바꾸기")
        self.message(plan.text().replace("\n", " "), 12000)
        return True

    def _fill_link_menu(self, menu: QMenu, row: HREV.LinkRow) -> None:
        for text, slot in (("확인 상자 열기", lambda: self.show_link(row.key)), ("이 자리 반복", lambda: self.loop_link(row.key)), ("", None),
                           ("유지", lambda: self.decide_link(row.key, HREV.KEEP)), ("교환…", lambda: self.decide_link(row.key, "swap")),
                           ("보류", lambda: self.decide_link(row.key, HREV.HOLD)), ("결정 지우기", lambda: self.decide_link(row.key, ""))):
            if slot is None:
                menu.addSeparator()
            else:
                menu.addAction(text).triggered.connect(lambda _c=False, f=slot: f())

    def _link_menu(self, key: str, pos) -> None:
        row = self.link(key)
        if row is not None:
            menu = QMenu(self.w)
            self._fill_link_menu(menu, row)
            menu.exec(pos)

    def _refresh_links(self) -> None:
        """확인 상자와 동작의 켜짐. 경고가 사라졌으면(실행 취소·성부 삭제·다시 분석) 상자를 닫는다."""
        rows = self.links()
        for a in (self.act_prev_link, self.act_next_link, self.act_loop_link):
            a.setEnabled(bool(rows))
        r = self.current()
        res = r.result() if r is not None else None
        self.analyze_page.link_info.setText("" if res is None or len(res.voices) < 2 or LK.checked(res) else "작업본의 바탕이 된 결과는 아직 연결을 검사하지 않았습니다.")
        box = self.w.review.panel.link_box
        row = next((x for x in rows if x.key == self.link_key), None)
        if row is None:
            self.link_key = ""
            if not box.isHidden():
                self.w.review.panel.show_link_box(False)
            return
        if box.isHidden():
            return
        region = self.region(row.region_id)
        names = region.voice(row.a).name, region.voice(row.b).name
        mark, name = sign(row)
        box.head.setText(f"<b>{mark} {name}</b> · {row.at:.2f}초 · {names[0]} ↔ {names[1]}<br>{row.item['text']}")
        times, now = HREV.pair_midi(region, row.a, row.b, max(region.start, row.at - 1.5), min(region.end, row.at + 1.5))
        after = times >= row.at - 1e-6
        box.compare.set_data(times, now, np.where(after, now[::-1], now), (row.at,), names, (region.color(row.a), region.color(row.b)))
        k = row.item["link"]
        left = sum(x.open for x in rows)
        done = ""
        if row.decision != HREV.SWAPPED and HREV.exchanged(region, row):  # 앞자리에서 교환한 범위가 여기서 끝나면 이 자리의 연결도 함께 바뀐다
            done = "앞의 교환으로 이 자리도 자동 결과와 반대로 이어져 있습니다. 왼쪽 그림이 맞으면 유지를 고르세요. "
        box.note.setText(f"{done}근거: {LK.CAUSES[k['cause']]}. 규칙이 찾은 후보이며 확률이 아닙니다. 들어 보고 정하세요. 남은 경고 {left}곳.")
        locked = [region.voice(x).name for x in (row.a, row.b) if region.voice(x).locked]
        box.buttons["swap"].setEnabled(not locked)
        box.buttons["swap"].setToolTip(f"{', '.join(locked)} 성부가 잠겨 있습니다" if locked else "이 자리부터 두 성부를 바꿉니다. 옮길 음표와 남는 음표를 먼저 보여 줍니다")

    def check_links(self) -> None:
        """이미 있는 결과의 성부 연결만 검사한다 (0.7.4.4까지 분석해 둔 구간, 또는 검사에 실패한 구간)."""
        w, r, page = self.w, self.current(), self.analyze_page
        res = r.result() if r is not None else None
        if res is None or w.session.busy:
            return
        src, inp = w.session.pitch_source(), res.meta.get("input") or {}
        if src is None or (inp and (inp.get("kind"), inp.get("id")) != (src["kind"], src["input_id"])):
            self.error("이 구간은 지금과 다른 소리로 분석한 결과라 연결만 따로 검사할 수 없습니다. 분석할 소리를 되돌리거나 구간을 다시 분석하세요.")
            return
        handle = w.session.run_links(res)
        if handle is None:
            return
        rid, project = r.region_id, w.doc.project
        page.status.setText("성부 연결을 검사하는 중…")

        def done(new) -> None:
            now = self.region(rid) if w.doc.project is project else None
            if now is None or now.result(new.result_id) is None:
                return
            self._set_region(now.with_result(new))
            self.refresh()
            page.status.setText(self._link_text(new) + "\n음표는 바꾸지 않았습니다. '검토' 탭이나 피아노 롤 위의 '연결' 줄에서 확인하세요.")

        handle.finished.connect(done)
        handle.failed.connect(lambda msg, _d: page.status.setText(f"성부 연결 검사를 끝내지 못했습니다: {msg}\n음표와 분석 결과는 그대로입니다. 뒤바뀐 곳이 없다는 뜻이 아닙니다."))
        handle.cancelled.connect(lambda: page.status.setText("성부 연결 검사를 취소했습니다. 바뀐 것은 없습니다."))

    # --- 가이드·내보내기 --------------------------------------------------------------------------------------

    def _on_guide_options(self) -> None:
        self.guide.apply_mix()
        self.guide.schedule()

    def project_closed(self) -> None:
        self.sep.project_closed()
        self.voice_lyrics.project_closed()
        self.voices_page.guide.setChecked(False)
        self.guide.clear()

    def export_dialog(self) -> None:
        r = self.current()
        if r is None or self.w.session.folder is None:
            self.error("내보낼 화음 구간이 없습니다.")
            return
        from amp.app.harmony_export_dialog import HarmonyExportDialog

        if self.export_dlg is not None:
            self.export_dlg.reject()  # 다른 구간일 수 있으니 새로 연다
        dlg = self.export_dlg = HarmonyExportDialog(self, self.w)
        dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dlg.finished.connect(lambda _c, d=dlg: setattr(self, "export_dlg", None) if self.export_dlg is d else None)
        dlg.show()


