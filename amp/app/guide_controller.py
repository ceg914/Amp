"""처음 쓰는 사람이 다음에 무엇을 할지 보이는 것들 (v0.9.0): 시작 화면, '다음 할 일' 상자, 지금 듣는 소리와 고치는 대상, 창을 화면에 맞추기.

문서와 설정을 바꾸지 않는다. 상태를 읽어 보이기만 하고, 단추는 메뉴에 있는 일을 그대로 부른다."""

from __future__ import annotations

from datetime import datetime

from PySide6.QtCore import QEvent, QObject, QRect, QSize, Qt, QTimer
from PySide6.QtWidgets import QAbstractItemView, QApplication, QDialog, QLabel, QLineEdit, QPlainTextEdit, QSizePolicy, QTextEdit, QToolBar, QToolButton

from amp.app.range_fit_controller import TICKS
from amp.app.theme.icons import icon
from amp.app.widgets.fold import scrollable
from amp.app.widgets.next_step import Facts, NextStepBox, step
from amp.app.widgets.start_page import StartPage
from amp.app.widgets.track_panel import ROW_HINTS

SOUND_NAMES = {**ROW_HINTS, "midi": "음표 소리"}
SHORT = 480  # 가운데 칸이 이보다 낮으면 파형과 안내 글을 줄여 피아노 롤에 자리를 준다
CRAMPED = 560  # 가운데 칸이 이보다 좁으면 구간 맞추기 단추가 여러 줄로 접혀 피아노 롤을 가린다
NARROW = 1000  # 화면이 이보다 좁으면(예: 1920×1080의 200%) 오른쪽 패널을 접은 채로 연다. 펴 두면 피아노 롤이 240px만 남는다
LEGEND_MIN_WIDTH = 1500  # 이보다 좁으면 음표 범례를 접는다. 같은 글이 도움말(F1)에 있다


def fit_rect(size: QSize, area: QRect, frame: QSize = QSize(0, 34)) -> QRect:
    """화면 안에 들어가는 창 자리. 크면 줄이고, 가운데에 둔다."""
    w, h = min(size.width(), area.width() - frame.width()), min(size.height(), area.height() - frame.height())
    return QRect(area.x() + (area.width() - w) // 2, area.y() + frame.height() + max(0, (area.height() - frame.height() - h) // 2), w, h)


def heard(player) -> list[str]:
    """지금 들리는 소리의 이름. 믹서와 같은 규칙이다: 솔로가 있으면 솔로만, 없으면 음소거하지 않은 것."""
    skip = {n for n, _f in TICKS.values()}
    names = [n for n in player.tracks if n not in skip]
    state = {n: player.track_state(n) for n in names}
    solo = [n for n in names if state[n]["solo"]]
    on = solo or [n for n in names if not state[n]["mute"]]
    return [SOUND_NAMES.get(n, n) for n in on if state[n]["gain"] > 0]


class GuideController(QObject):
    def __init__(self, window) -> None:
        super().__init__(window)
        self.w = w = window
        self.saved_at = ""
        self.running = ""
        self._opened: bool | None = None
        self._folded = False
        self.page = StartPage()
        w.center_grid.addWidget(self.page, 0, 0, 20, 2)  # 가운데 전체를 덮는다. 프로젝트를 열면 사라진다
        self.page.open_audio.clicked.connect(lambda: w.act_new.trigger())
        self.page.open_project.clicked.connect(lambda: w.act_open_project.trigger())
        self.page.projectChosen.connect(lambda p: w.maybe_save() and w.open_project(p))
        self.box = NextStepBox()
        w.tracks.add_guide(self.box)
        scrollable(w.tracks)  # 안내 상자까지 넣으면 최소 높이가 340이라 낮은 화면에서 창을 키웠다
        self.box.chosen.connect(self.do)
        self.context = QLabel("")
        self.context.setTextFormat(Qt.TextFormat.RichText)
        self.context.setAccessibleName("지금 듣는 소리와 고치는 대상")
        self.context.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        w.statusBar().insertPermanentWidget(2, self.context)  # 안내 문구가 떠도 가려지지 않는 쪽
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(60)
        self._timer.timeout.connect(self.refresh)
        for sig in (w.doc.dirtyChanged, w.doc.projectReset, w.doc.analysisChanged, w.doc.lyricsChanged, w.doc.notesReplaced, w.session.opened, w.session.closed, w.session.audioReady, w.session.tracksChanged,
                    w.session.originalChanged, w.session.busyChanged, w.player.mixChanged, w.right_tabs.currentChanged):
            sig.connect(lambda *_a: self.later())
        w.session.taskStarted.connect(self._started)
        w.installEventFilter(self)
        w.act_delete.installEventFilter(self)
        self.center = w.view.parentWidget()
        self.center.installEventFilter(self)
        self._wave_height = w.waveform.height()
        for tb in w.findChildren(QToolBar):
            b = tb.findChild(QToolButton, "qt_toolbar_ext_button")
            if b is not None:
                b.setIcon(icon("chevrons-right"))
                b.setToolTip("창이 좁아 가려진 단추 보기")
                b.setAccessibleName("가려진 단추 보기")
        self.refresh()

    # --- 상태 -----------------------------------------------------------------------------------

    def later(self) -> None:
        if not self._timer.isActive():
            self._timer.start()

    def _started(self, _handle, label: str) -> None:
        self.running = label
        self.later()

    def facts(self) -> Facts:
        w, s = self.w, self.w.session
        f = s.folder
        if f is None:
            return Facts()
        st = w.doc.lyrics
        syl = st.text.syllables
        a = w.doc.project.analysis
        o = s.original
        return Facts(True, s.audio is not None, o is None or o.state != "missing", f.meta.original.mode == "link", (self.running or "작업") if s.busy else "", a is not None, len(w.doc.score), len(syl),
                     sum(not st.alignment.timing(x.id).aligned for x in syl), len(getattr(w.review, "items", ())))

    def target(self) -> tuple[str, int, bool]:
        """(고치는 것의 이름, 잠근 음절 수, 성부 자체가 잠겼나)."""
        w = self.w
        if w.bass.active:
            return "베이스", 0, False
        h = w.harmony
        if h.active and h.current() is not None and h.voice_id:
            v = next((v for v in h.current().voices if v.voice_id == h.voice_id), None)
            if v is not None:
                return f"화음 '{v.name}'", len(v.lyrics.guard.locks), v.locked
        return "메인 보컬", len(w.doc.lyrics.guard.locks), False

    def refresh(self) -> None:
        w = self.w
        try:
            f = self.facts()
        except RuntimeError:  # 창을 닫는 중
            return
        opened = f.opened
        if self._opened is not opened:
            self._opened = opened
            w.tracks.open_folder.setVisible(opened)
            self.saved_at = ""
            if opened:
                w.view.setFocus()  # 시작 화면이 사라지며 엉뚱한 단추로 초점이 가지 않게
                self.page.hide()
            else:
                self.page.fill(w.session.recent())
                self.page.show()
                self.page.raise_()
                self.page.open_audio.setFocus()
        self.box.show_step(step(f), w.doc.is_dirty, self.saved_at)
        if not opened:
            self.context.setText("프로젝트 없음")
            self.context.setToolTip("")
            return
        name, locks, shut = self.target()
        on = heard(w.player)
        sound = "없음 (모두 음소거)" if w.player.tracks and not on else " + ".join(on[:2]) + (f" 외 {len(on) - 2}" if len(on) > 2 else "") or "원본"
        twice = "원본" in on and any(n in on for n in ("보컬", "반주"))
        if twice:
            sound += " ⚠ 겹쳐 들림"
        lock = " · 성부 잠김" if shut else f" · 잠근 음절 {locks}" if locks else ""
        self.context.setText(f"고치는 것 <b>{name}</b>{lock}&nbsp;&nbsp;│&nbsp;&nbsp;듣는 것 <b>{sound}</b>")
        self.context.setToolTip("고치는 것: 피아노 롤에서 옮기거나 지우면 바뀌는 대상입니다.\n듣는 것: " + (", ".join(on) or "없음") + "\n왼쪽 트랙의 솔로·음소거로 바꿉니다. 듣는 것을 바꿔도 고치는 것은 그대로입니다."
                                + ("\n⚠ 원본에는 보컬과 반주가 이미 들어 있어 소리가 두 배로 들립니다. 헤드폰 단추로 하나만 들으세요." if twice else ""))

    def mark_saved(self) -> None:
        self.saved_at = datetime.now().strftime("%H:%M")
        self.later()

    # --- 단추 -----------------------------------------------------------------------------------

    def do(self, key: str) -> None:
        w = self.w
        if key == "lyrics":
            w.show_side_panel(w.lyrics_panel)
            w.lyrics_panel.focus_editor()
        elif key == "review":
            w.show_side_panel(w.review.panel)
        elif key == "settings":
            w.show_side_panel(w.inspector)
            w.inspector.ensureWidgetVisible(w.inspector.analysis)
        elif key == "align":
            w.lyrics.align("all")
        else:
            {"analyze": w.act_analyze, "stems": w.act_import_stems, "cancel": w.act_cancel_analysis, "relink": w.act_relink, "folder": w.act_open_folder, "export": w.exporter.act, "save": w.act_save}[key].trigger()

    # --- 옆 패널 ---------------------------------------------------------------------------------

    def build_menu(self, view_menu, toolbar) -> None:
        """피아노 롤을 넓게 쓰도록 양옆을 접는다. 접은 것은 저장하지 않는다 (다시 켜면 보인다)."""
        w = self.w
        view_menu.addSeparator()
        self.act_left = w._action("왼쪽 패널 (다음 할 일·트랙)", lambda on: self._panel(w.tracks, on), "Shift+F9", checkable=True, checked=True, icon_name="panel-left")
        self.act_right = w._action("오른쪽 패널 (분석 설정·가사·악기)", lambda on: self._panel(w.right_tabs, on), "F9", checkable=True, checked=True, icon_name="panel-right")
        toolbar.addSeparator()
        for a in (self.act_left, self.act_right):
            view_menu.addAction(a)
            toolbar.addAction(a)

    def _panel(self, panel, on: bool) -> None:
        panel.setVisible(on)
        if not on:
            self.w.view.setFocus()

    def reveal(self) -> None:
        """접어 둔 오른쪽 패널을 편다. 패널 안의 것을 보여 줘야 하는 일(가사 넣기, 검토 등)이 부른다."""
        if not self.act_right.isChecked():
            self.act_right.trigger()

    def make_room(self) -> None:
        """가운데가 좁으면 구간 맞추기를 하는 동안만 오른쪽 패널을 접는다. 끝나면 ``give_back``이 다시 편다."""
        if self.center.width() < CRAMPED and self.act_right.isChecked():
            self._folded = True
            self.act_right.setChecked(False)

    def give_back(self) -> None:
        if self._folded:
            self._folded = False
            self.act_right.setChecked(True)

    # --- 창 크기 --------------------------------------------------------------------------------

    def eventFilter(self, obj, ev) -> bool:  # noqa: N802
        if obj is self.w.act_delete:
            return ev.type() == QEvent.Type.Shortcut and self._not_for_notes()
        if obj is self.w and ev.type() == QEvent.Type.ChildPolished and isinstance(ev.child(), QDialog):
            ev.child().installEventFilter(self)
        elif isinstance(obj, QDialog):
            if ev.type() == QEvent.Type.Show:
                self._fit_dialog(obj)
            return False
        if obj is self.w and ev.type() == QEvent.Type.Resize:
            self.w.legend.setVisible(self.w.width() >= LEGEND_MIN_WIDTH)
        elif obj is self.center and ev.type() == QEvent.Type.Resize:
            short = self.center.height() < SHORT
            self.w.waveform.setFixedHeight(self._wave_height // 2 + 3 if short else self._wave_height)
            self.w.range_fit.bar.set_short(short)
        return False

    def _not_for_notes(self) -> bool:
        """Delete·Backspace를 누른 자리가 글이나 다른 목록이면 음표를 지우지 않는다 (v0.9.2). 메뉴와 단추로 지우는 것은 막지 않는다.

        글을 고치는 칸은 원래 글쇠를 먼저 가져간다. 읽기 전용 글과 가사·이력 목록은 그러지 않아, 거기서 누르면 골라 둔 음표가 지워졌다."""
        at = QApplication.focusWidget()
        if not isinstance(at, (QLineEdit, QPlainTextEdit, QTextEdit, QAbstractItemView)) or at.property("notes"):
            return False
        self.w.statusBar().showMessage("음표를 지우지 않았습니다. 피아노 롤의 음표를 누른 뒤 Delete를 누르세요.", 6000)
        return True

    def _fit_dialog(self, dlg: QDialog) -> None:
        """창 안에서 연 대화 상자가 화면보다 크면 줄인다. 낮은 화면에서 아래쪽 단추가 화면 밖으로 밀리던 것 (내보내기 창 높이 760)."""
        screen = dlg.screen()
        if screen is None:
            return
        area = screen.availableGeometry()
        room = QSize(area.width() - 8, area.height() - 34)
        if dlg.width() > room.width() or dlg.height() > room.height():
            dlg.resize(dlg.size().boundedTo(room))
            dlg.move(area.x() + (area.width() - dlg.width()) // 2, area.y())

    def fit_window(self) -> None:
        """저장된 자리나 처음 크기가 지금 화면보다 크면 줄인다. 화면을 바꿔 창이 밖에 놓였으면 안으로 데려온다."""
        w = self.w
        screen = w.screen()
        if screen is None or w.isMaximized() or w.isFullScreen():
            return
        area = screen.availableGeometry()
        g = w.geometry()
        if g.width() > area.width() or g.height() + 34 > area.height() or not area.adjusted(-8, -8, 8, 8).contains(g):
            w.setGeometry(fit_rect(g.size(), area))
        if area.width() < NARROW and self.act_right.isChecked():
            self.act_right.setChecked(False)
            w.session.message.emit("화면이 좁아 오른쪽 패널을 접었습니다. F9나 둘째 도구 줄 끝의 단추로 폅니다.", 10_000)
