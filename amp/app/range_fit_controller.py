"""피아노 롤에서 고른 구간의 가사 시각만 다시 맞춘다 (v0.8.7).

순서: 구간 고르기 → 반복해서 듣기 → 시작점 한두 개 찍기(안 찍어도 된다) → 다시 맞추기 → 전후를 듣고 견주기 → 고른 음절만 넣기.
- 경고가 없는 자리도 고친다. 의심 구간 넘기기는 거드는 것일 뿐이다
- 후보는 문서 밖에 둔다. 넣기 전에는 문서, 실행 취소 기록, 저장 파일이 바뀌지 않는다
- 넣기는 실행 취소 한 번이다. 취소하거나 실패하면 고른 것, 시작점, 재생 위치, 반복 구간을 돌려놓는다
- 늦게 끝난 계산은 작업 번호, 프로젝트, 성부가 모두 같을 때만 받는다
- 메인 보컬과, 화음에서 지금 고치는 성부에 똑같이 쓴다. 성부는 분리해 둔 그 성부의 소리로 맞춘다"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from PySide6.QtCore import QObject
from PySide6.QtGui import QKeySequence

from amp.app.player import PlaybackState
from amp.app.widgets.range_fit_bar import MARKS, RangeFitBar
from amp.audio.data import AudioData
from amp.core.errors import AmpError, EditError
from amp.lyrics import range_fit as RF

TICKS = {"before": ("구간 맞추기 전", 700.0), "after": ("구간 맞추기 후", 1600.0)}
NUDGE_S = 0.01
LISTEN_S = 3.0
HELP = "재생하면서 음절이 시작하는 순간에 Alt+1을 누르면 시작점이 찍힙니다. 찍지 않고 바로 다시 맞춰도 됩니다."


@dataclass(frozen=True)
class Target:
    """고칠 가사 하나."""

    key: tuple  # (프로젝트 폴더, 성부). 늦은 결과를 가릴 때 견준다
    name: str
    doc: object
    lane: object
    view: object
    lo: float
    hi: float
    voice: str = ""

    @property
    def lyrics(self):
        return self.doc.lyrics


def ticks(times: list[float], frames: int, sr: int, freq: float) -> np.ndarray:
    """음절 시작마다 짧은 딱 소리 (모노). 나머지는 쓰지 않은 0이라 긴 곡에서도 실제 메모리는 거의 들지 않는다."""
    out = np.zeros((frames, 1), dtype=np.float32)
    n = int(0.018 * sr)
    t = np.arange(n) / sr
    click = (0.45 * np.sin(2 * np.pi * freq * t) * np.exp(-t * 260.0)).astype(np.float32)
    for x in times:
        i = int(round(x * sr))
        if 0 <= i < frames:
            m = min(n, frames - i)
            out[i:i + m, 0] += click[:m]
    return out


class RangeFitController(QObject):
    def __init__(self, window) -> None:
        super().__init__(window)
        self.w = window
        self.bar = RangeFitBar()
        self.target: Target | None = None
        self.picked: list[str] = []  # 사람이 고른 음절
        self.ids: list[str] = []  # 다시 놓을 음절. 시작점이 이웃을 넘으면 picked보다 넓다
        self.pins: dict[str, float] = {}
        self.pin_order: list[str] = []  # 찍은 차례. 미세 이동은 마지막 것에 한다
        self.candidate: RF.Candidate | None = None
        self.handle = None
        self.job = 0  # 바꿀 때마다 는다. 예전 작업의 결과는 버린다
        self.spots: list[dict] | None = None
        self.spots_of = None  # 의심 구간을 잰 가사 상태
        self.spot_at = -1
        self.listening_to = ""
        self.before_open: dict = {}
        self.applied = False
        window.center_grid.addWidget(self.bar, 8, 0, 1, 2)
        self._build_actions()
        self._connect()

    # --- 구성 ----------------------------------------------------------------------------------

    def _build_actions(self) -> None:
        A = self.w._action  # noqa: SLF001
        self.act_open = A("구간 다시 맞추기…", self._on_toggled, "Alt+F", checkable=True)
        self.act_open.setToolTip("고른 음표나 음절의 구간만 가사 시각을 다시 맞춥니다")
        rows: tuple[tuple[str, Callable, str], ...] = (
            ("시작점 1 찍기", lambda: self.pin_here(0), "Alt+1"), ("시작점 2 찍기", lambda: self.pin_here(1), "Alt+2"), ("시작점 모두 지우기", self.clear_pins, "Alt+0"),
            ("시작점 10ms 앞으로", lambda: self.nudge(-NUDGE_S), "Alt+Down"), ("시작점 10ms 뒤로", lambda: self.nudge(NUDGE_S), "Alt+Up"),
            ("앞 음절 고르기", lambda: self.step_syllable(-1), "Alt+Left"), ("뒤 음절 고르기", lambda: self.step_syllable(1), "Alt+Right"),
            ("앞의 의심 구간", lambda: self.step_spot(-1), "Alt+Shift+Left"), ("다음 의심 구간", lambda: self.step_spot(1), "Alt+Shift+Right"),
            ("구간 반복 듣기", self.play, "Alt+Shift+Space"), ("다시 맞추기", self.run, "Alt+R"), ("전후 바꿔 듣기", self.swap, "Alt+B"), ("고른 음절 넣기", self.apply, "Alt+Return"))
        self.keys = []
        for text, slot, key in rows:
            a = A(text, slot, key)
            if key == "Alt+Return":
                a.setShortcuts([QKeySequence("Alt+Return"), QKeySequence("Alt+Enter")])
            a.setEnabled(False)  # 줄이 열려 있을 때만 단축키를 쓴다
            self.keys.append(a)

    def build_menu(self, menu) -> None:
        """단축키는 메뉴에 달려야 듣는다. 줄이 닫혀 있으면 흐리게 보인다."""
        sub = menu.addMenu("구간 맞추기에서 할 일")
        for a in self.keys:
            sub.addAction(a)

    def _connect(self) -> None:
        b, w = self.bar, self.w
        self.connect_lane(w.lyric_lane)
        b.close_button.clicked.connect(lambda: self.close())
        b.prev.clicked.connect(lambda: self.step_spot(-1))
        b.next.clicked.connect(lambda: self.step_spot(1))
        b.take.clicked.connect(lambda: self.take())
        b.loop.clicked.connect(lambda: self.play())
        for k, p in enumerate(b.pin):
            p.clicked.connect(lambda _c=False, k=k: self.pin_here(k))
        b.earlier.clicked.connect(lambda: self.nudge(-NUDGE_S))
        b.later.clicked.connect(lambda: self.nudge(NUDGE_S))
        b.clear.clicked.connect(lambda: self.clear_pins())
        b.run.clicked.connect(lambda: self.run())
        b.cancel.clicked.connect(lambda: self.cancel())
        b.hear_before.clicked.connect(lambda on: self.hear("before" if on else ""))
        b.hear_after.clicked.connect(lambda on: self.hear("after" if on else ""))
        b.apply.clicked.connect(lambda: self.apply())
        b.drop.clicked.connect(lambda: self.discard())
        b.chosenChanged.connect(self._sync)
        b.syllable.currentIndexChanged.connect(lambda _i: self._show_current())
        w.doc.projectReset.connect(self.abandon)
        w.doc.lyricsChanged.connect(self._on_lyrics)
        w.session.busyChanged.connect(lambda _b: self._sync())

    def connect_lane(self, lane) -> None:
        """가사 줄에서 끌어 찍기, 오른쪽 단추로 지우기, Ctrl+클릭으로 넣을 음절 고르기."""
        mine = lambda: self.target is not None and self.target.lane is lane  # noqa: E731
        lane.pinMoved.connect(lambda sid, t: mine() and self.set_pin(sid, t))
        lane.pinRemoved.connect(lambda sid: mine() and self.remove_pin(sid))
        lane.pinToggled.connect(lambda sid: mine() and self.bar.toggle(sid))
        lane.syllablesSelected.connect(lambda ids: mine() and self._point(ids))

    def _point(self, ids: list) -> None:
        k = self.bar.syllable.findData(ids[0]) if ids else -1
        if k >= 0:
            self.bar.syllable.setCurrentIndex(k)

    # --- 무엇을 고치나 --------------------------------------------------------------------------

    def _target(self) -> Target | None:
        w = self.w
        if w.session.folder is None or w.session.audio is None:
            return None
        h = w.harmony
        if h.active and h.doc is not None:
            r, s = h.current(), h.space()
            row = s.rows.get(h.voice_id) if s is not None else None
            if r is None or row is None:
                return None
            v = r.voice(h.voice_id)
            return Target((w.session.folder, r.region_id, h.voice_id), f"'{v.name}'", h.doc, row.lane, h.view, r.start, r.end, h.voice_id)
        if w.bass.active:
            return None
        return Target((w.session.folder, "", ""), "메인 보컬", w.doc, w.lyric_lane, w.view, 0.0, w.session.audio.duration)

    def _picked(self, t: Target) -> list[str]:
        """고른 음절 → 고른 음표에 이은 음절 → 그 음표와 겹치는 음절 → 재생 위치의 줄. 하나만 골랐으면 그 줄 전체."""
        st = t.lyrics
        order = {s.id: k for k, s in enumerate(st.text.syllables)}
        ids = [i for i in t.lane.selected if i in order]
        if not ids:
            notes = [n for i in t.view.selected_ids() if i in t.doc.score and (n := t.doc.score.get(i)) is not None]
            back = st.alignment.note_to_syllables
            ids = list(dict.fromkeys(s for n in notes for s in back.get(n.id, ()) if s in order))
            if not ids and notes:
                a, b = min(n.start for n in notes), max(n.end for n in notes)
                ids = [i for i in order if (x := st.alignment.timing(i)).aligned and x.start < b and x.end > a]
        if not ids:
            now = self.w.current_time()
            timed = [(abs(x.start - now) if not x.start <= now < x.end else 0.0, i) for i in order if (x := st.alignment.timing(i)).aligned]
            ids = [min(timed)[1]] if timed else [s.id for s in st.text.syllables[:1]]
        if len(ids) == 1:
            ids = RF.line_ids(st, ids[0])
        a, b = min(order[i] for i in ids), max(order[i] for i in ids)
        return [s.id for s in st.text.syllables[a:b + 1]]

    def span(self) -> tuple[float, float] | None:
        """구간의 앞뒤 시각. 시각이 없는 음절만 있으면 이웃 사이."""
        if self.target is None or not self.ids:
            return None
        st, rows = self.target.lyrics, []
        for i in self.ids:
            x = st.alignment.timing(i)
            if x.aligned:
                rows += [x.start, x.end]
        rows += list(self.pins.values())
        if self.candidate is not None:
            rows += [v for c in self.candidate.changes for v in c.new]
        if rows:
            return min(rows), max(rows)
        order = [s.id for s in st.text.syllables]
        k0, k1 = order.index(self.ids[0]), order.index(self.ids[-1])
        a = next((st.alignment.timing(order[j]).end for j in range(k0 - 1, -1, -1) if st.alignment.timing(order[j]).aligned), self.target.lo)
        b = next((st.alignment.timing(order[j]).start for j in range(k1 + 1, len(order)) if st.alignment.timing(order[j]).aligned), self.target.hi)
        return a, max(b, a + 0.3)

    # --- 열고 닫기 ------------------------------------------------------------------------------

    @property
    def active(self) -> bool:
        return self.target is not None

    def _on_toggled(self, on: bool) -> None:
        if on and not self.active:
            self.open()
        elif not on and self.active:
            self.close()

    def _check(self, on: bool) -> None:
        self.act_open.blockSignals(True)
        self.act_open.setChecked(on)
        self.act_open.blockSignals(False)

    def open(self, ids: list[str] | None = None) -> bool:
        t = self._target()
        why = ("베이스 편집에는 가사가 없습니다." if self.w.session.folder is not None and self.w.bass.active else "프로젝트를 먼저 여세요.") if t is None else \
            "맞출 가사가 없습니다. 오른쪽 '노래 분석 > 가사'에서 가사를 넣으세요." if t.lyrics.text.is_empty else ""
        if why:
            self._check(False)
            self.w._show_status_error(why)  # noqa: SLF001
            return False
        p = self.w.player
        if not self.active:
            self.before_open = {"syllables": list(t.lane.selected), "notes": list(t.view.selected_ids()), "position": self.w.current_time(), "region": p.loop_region, "loop": p.loop_enabled,
                                "view": t.view, "lane": t.lane}
            self.applied = False
        self.target = t
        self._check(True)
        for a in self.keys:
            a.setEnabled(True)
        self.bar.relink.setChecked(self.w.lyrics_panel.link_after.isChecked())
        self.bar.show()
        self.w.guide.make_room()
        self.take(ids)
        return True

    def take(self, ids: list[str] | None = None) -> None:
        """구간을 다시 정한다. 찍어 둔 시작점과 후보는 버린다."""
        t = self.target
        if t is None:
            return
        now = self._target()
        if now is None or now.key != t.key:  # 다른 성부로 옮겼다
            self.close(restore=False)
            if now is not None:
                self.open(ids)
            return
        self._drop_candidate()
        self.ids = self.picked = list(ids) if ids else self._picked(t)
        self.pins, self.pin_order = {}, []
        t.lane.select(self.ids, emit=False)
        a = self.span()
        if a is not None:
            self.w.reveal_time(a[0])
        self._fill(self.ids[0] if self.ids else "")
        self._refresh()

    def close(self, restore: bool = True) -> None:
        """후보를 버리고 닫는다. 넣은 것이 없으면 열기 전의 고른 것, 재생 위치, 반복 구간으로 돌아간다."""
        t, old = self.target, self.before_open
        self._stop_job()
        self._drop_candidate()
        self.target, self.ids, self.picked, self.pins, self.pin_order, self.before_open = None, [], [], {}, [], {}
        self.spots, self.spots_of, self.spot_at = None, None, -1
        self._check(False)
        for a in self.keys:
            a.setEnabled(False)
        self.bar.hide()
        self.w.guide.give_back()
        if t is None:
            return
        try:
            t.lane.set_fit(None, {})
            if restore and old:
                p = self.w.player
                p.set_loop_region(old["region"])
                p.set_loop_enabled(old["loop"] and old["region"] is not None)
                if not self.applied:
                    old["view"].roll.select_ids(old["notes"])
                    old["lane"].select(old["syllables"], emit=False)
                    if p.state is not PlaybackState.PLAYING:
                        self.w.seek(old["position"])
        except RuntimeError:  # 성부 줄을 다시 만들어 위젯이 사라졌다
            pass

    def abandon(self) -> None:
        """프로젝트가 바뀌었다. 하던 계산은 버리고 되돌릴 것도 없다."""
        if self.active:
            self.close(restore=False)
        else:
            self._stop_job()

    # --- 시작점 --------------------------------------------------------------------------------

    def current(self) -> str:
        return self.bar.syllable.currentData() or ""

    def step_syllable(self, by: int) -> None:
        c = self.bar.syllable
        if self.active and c.count():
            c.setCurrentIndex(max(0, min(c.count() - 1, c.currentIndex() + by)))

    def _show_current(self) -> None:
        if self.active:
            self.target.lane.set_fit(self.span(), self._marks(), self.current())

    def _marks(self) -> dict[str, tuple[float, str]]:
        return {i: (t, MARKS[k]) for k, (i, t) in enumerate(sorted(self.pins.items(), key=lambda x: x[1]))}

    def pin_here(self, slot: int) -> None:
        """지금 재생 위치를 고른 음절의 시작으로 적는다. slot: 몇 번째 시작점인가 (이미 있으면 그 자리의 것을 바꾼다)."""
        if self.active:
            self.set_pin(self.current(), self.w.player.position() if self.w.player.has_audio else self.w.current_time(), slot)

    def set_pin(self, sid: str, at: float, slot: int | None = None) -> None:
        t = self.target
        if t is None or sid not in t.lyrics.text.index:
            return
        pins = dict(self.pins)
        if sid not in pins:
            if slot is not None and slot < len(self.pin_order) and len(pins) >= slot + 1:  # 그 번호의 시작점을 이 음절로 옮긴다
                gone = sorted(pins, key=pins.get)[slot]
                pins.pop(gone)
            elif len(pins) >= RF.MAX_PINS:
                self.bar.set_note(f"시작점은 {RF.MAX_PINS}개까지 찍을 수 있습니다. '지우기'를 누르고 다시 찍으세요.", warn=True)
                return
        pins[sid] = round(max(t.lo, min(float(at), t.hi)), 3)
        self.pins = pins
        self.pin_order = [i for i in self.pin_order if i in pins and i != sid] + [sid]
        if sid not in self.picked:  # 구간 밖의 음절을 끌었다. 구간을 거기까지 넓힌다
            order = [s.id for s in t.lyrics.text.syllables]
            at_ = sorted(order.index(i) for i in (*self.picked, sid))
            self.picked = order[at_[0]:at_[-1] + 1]
        self._pins_changed(sid)

    def remove_pin(self, sid: str) -> None:
        if self.pins.pop(sid, None) is not None:
            self.pin_order = [i for i in self.pin_order if i != sid]
            self._pins_changed()

    def clear_pins(self) -> None:
        if self.pins:
            self.pins, self.pin_order = {}, []
            self._pins_changed()

    def _pins_changed(self, sid: str = "") -> None:
        """시작점이 이웃 음절을 넘으면 그 이웃까지 구간을 넓혀 보인다. 보이지 않는 곳을 말없이 옮기지 않는다."""
        t, was = self.target, self.current()
        self._drop_candidate()
        try:
            self.ids = RF.reach(t.lyrics, self.picked, self.pins, t.lo, t.hi)
        except EditError:  # 부딪힌 까닭은 _refresh가 알린다
            self.ids = list(self.picked)
        self._fill(sid or was)
        self._refresh()

    def _fill(self, current: str) -> None:
        self.bar.fill_syllables([(i, f"{k + 1}. {self.target.lyrics.text.syllable(i).text}") for k, i in enumerate(self.ids)], current)

    def nudge(self, dt: float) -> None:
        if self.active and self.pin_order:
            sid = self.pin_order[-1]
            self.set_pin(sid, self.pins[sid] + dt)

    def conflict(self) -> str:
        """지금 시작점이 고정한 경계와 부딪히는 까닭. 모델을 부르지 않는다."""
        t = self.target
        try:
            RF.plan(t.lyrics, self.ids, self.pins, t.lo, t.hi)
        except EditError as e:
            return str(e)
        return ""

    # --- 의심 구간 -------------------------------------------------------------------------------

    def step_spot(self, by: int) -> None:
        t = self.target
        if t is None:
            return
        if self.spots is None or self.spots_of is not t.lyrics.alignment:
            self._find_spots(lambda: self._go_spot(by))
        else:
            self._go_spot(by)

    def _go_spot(self, by: int) -> None:
        rows = self.spots or []
        if not rows:
            self.bar.set_note("크게 어긋났다고 볼 자리가 없습니다. 자동 판단이라 놓칠 수 있습니다. 들어 보고 어색한 곳은 음표를 고른 뒤 '고른 음절로'를 누르세요.")
            return
        now = (self.span() or (self.w.current_time(),))[0]
        if self.spot_at < 0:  # 지금 자리에서 가장 가까운 다음 것부터
            k = next((k for k, r in enumerate(rows) if r["start"] >= now - 1e-6), len(rows) - 1) if by > 0 else next((k for k in range(len(rows) - 1, -1, -1) if rows[k]["start"] < now - 1e-6), 0)
        else:
            k = max(0, min(len(rows) - 1, self.spot_at + by))
        self.spot_at = k
        r = rows[k]
        ids = [i for i in r["ids"] if i in self.target.lyrics.text.index]
        if ids:
            self.take(ids)
        self.bar.set_note(f"의심 구간 {k + 1}/{len(rows)} · {r['start']:.2f}~{r['end']:.2f}초\n{r['why'].splitlines()[-1].lstrip('· ')}. 맞는 자리일 수도 있으니 들어 보세요.")
        self.play()

    def _find_spots(self, then) -> None:
        t, w = self.target, self.w
        if t.voice:
            vl = w.harmony.voice_lyrics
            from amp.engine.harmony import align_risk as AR
            from amp.lyrics import draft as DR

            d = next((x for x in vl.items if x.voice_id == t.voice and x.kind == DR.ALIGN), None)
            if d is None:
                self.bar.set_note("이 성부는 '시간 맞추기'를 한 적이 없어 의심 구간을 모릅니다. 음표나 음절을 직접 고르세요.", warn=True)
                return
            self.spots, self.spots_of, self.spot_at = sorted((dict(r) for r in d.reasons if r["kind"] == AR.RISK and r.get("ids")), key=lambda r: r["start"]), t.lyrics.alignment, -1
            then()
            return
        req = self._request()
        if req is None:
            return
        st, notes, dur = t.lyrics, list(t.doc.score.notes()), t.hi
        h = self._submit("의심 구간 찾기", lambda p, tok: RF.suspects(st, req, notes, duration=dur, progress=p, token=tok))

        def done(rows, n=self.job) -> None:
            if n == self.job and self.target is not None and self.target.key == t.key and self.target.lyrics.alignment is st.alignment:
                self.spots, self.spots_of, self.spot_at = rows, st.alignment, -1
                then()

        if h is not None:
            h.finished.connect(done)

    # --- 계산 ----------------------------------------------------------------------------------

    def _request(self):
        """메인 보컬의 입력. 모델을 받아야 하면 묻는다."""
        ly = self.w.lyrics
        s = ly._ready(False, True)  # noqa: SLF001
        if s is None:
            return None
        try:
            return self.w.session.lyrics_request(s, ly._analysis_settings())  # noqa: SLF001
        except AmpError as e:
            self.bar.set_note(str(e), warn=True)
            return None

    def _submit(self, label: str, fn):
        ses = self.w.session
        if ses.busy:
            self.bar.set_note("다른 분석이 끝난 뒤에 다시 누르세요.", warn=True)
            return None
        self.job += 1
        h = self.handle = ses.runner.submit(label, fn)
        ses.taskStarted.emit(h, label)
        ses._track_analysis(h)  # noqa: SLF001 - 분석 취소 단추와 진행 표시를 함께 쓴다
        h.failed.connect(lambda msg, _tb, n=self.job: self._failed(n, msg))
        h.cancelled.connect(lambda n=self.job: self._failed(n, "멈췄습니다. 시작점과 고른 구간은 그대로입니다."))
        h.ended.connect(lambda: self._ended(h))
        self._sync()
        return h

    def _ended(self, h) -> None:
        if self.handle is h:
            self.handle = None
        self._sync()

    def _failed(self, n: int, msg: str) -> None:
        if n == self.job and self.active:
            self.bar.set_note(msg.strip().splitlines()[0] if msg.strip() else "끝내지 못했습니다. 가사는 그대로입니다.", warn=True)

    def _stop_job(self) -> None:
        self.job += 1
        if self.handle is not None:
            self.handle.cancel()

    def cancel(self) -> None:
        if self.handle is not None:
            self.handle.cancel()

    def run(self) -> None:
        t = self.target
        if t is None or self.handle is not None:
            return
        why = self.conflict()
        if why:
            self.bar.set_note(why, warn=True)
            return
        self._drop_candidate()
        ids, pins, st = tuple(self.ids), dict(self.pins), t.lyrics
        if t.voice:
            fn = self._voice_job(t, ids, pins)
        else:
            req = self._request()
            fn = None if req is None else lambda p, tok: RF.fit(st, req, ids, pins, t.hi, progress=p, token=tok)
        if fn is None:
            return
        h = self._submit("구간 다시 맞추기", fn)
        if h is not None:
            h.finished.connect(lambda c, n=self.job: self._done(n, t.key, c))
            self.bar.set_note("다시 맞추는 중입니다. 기다리는 동안 들을 수 있습니다.")

    def _voice_job(self, t: Target, ids: tuple, pins: dict):
        """화음 성부: 분리해 둔 그 성부의 소리로 맞춘다."""
        from amp.engine.harmony import range_align as RA
        from amp.lyrics import draft as DR

        vl, r = self.w.harmony.voice_lyrics, self.w.harmony.current()
        base, inp = r.voice(t.voice), vl.input_of(t.voice)
        if inp.problem or inp.hold:
            self.bar.set_note(inp.problem or "이 소리가 고른 성부의 것인지 먼저 확인하세요. 오른쪽 '화음 > 가사 만들기'에서 듣고 '이 성부가 맞음'을 누르면 됩니다.", warn=True)
            return None
        opt = vl.options(DR.ALIGN)
        if opt is None:
            self.bar.set_note(vl.page.status.text().splitlines()[0] if vl.page.status.text() else "모델이 없어 맞추지 못했습니다.", warn=True)
            return None
        st = base.lyrics
        free = {i: replace(x, user_edited=False) for i in pins if (x := st.alignment.timing(i)).user_edited and i not in st.guard.locks}  # 찍은 음절은 다시 옮긴다
        loose = replace(base, lyrics=replace(st, alignment=st.alignment.with_timings(free))) if free else base
        walls = RF.held(st, pins)

        def fn(p, tok):
            d = RA.run(inp, loose, r, opt, [i for i in ids if i not in walls], pins, None, p, tok)
            al = d.lyrics.alignment
            times = {it["id"]: replace(al.timing(it["id"]), user_edited=True) if it["id"] in pins else al.timing(it["id"]) for it in d.items}
            return RF.Candidate(st, times, ids, pins, tuple(d.info["range"]), tuple(d.info.get("trimmed") or ()), d.failed, d.warnings[1:], d.info.get("aligner_info") or {}, d.info["elapsed_s"])

        return fn

    def _done(self, n: int, key: tuple, c: RF.Candidate) -> None:
        now = self._target() if self.active else None
        if n != self.job or now is None or now.key != key or self.target.key != key:
            return  # 늦게 끝났다. 다른 프로젝트나 다른 성부에 넣지 않는다
        if not [x for x in c.changes if x.origin != "trim"]:
            self.bar.set_note("다시 맞췄지만 자리가 같습니다. 시작점을 한두 개 찍고 다시 맞춰 보세요.")
            self._sync()
            return
        self.candidate = c
        name = self.target.lyrics.text.syllable
        f = lambda v: f"{v:.2f}" if v is not None else "없음"  # noqa: E731
        self.bar.fill_changes([(x.id, f"{name(x.id).text}   {f(x.old[0])} → {f(x.new[0])}초" + ("  (직접 찍음)" if x.origin == "pinned" else "")) for x in c.changes if x.origin != "trim"])
        self._refresh()

    # --- 견주고 넣기 ------------------------------------------------------------------------------

    def _drop_candidate(self) -> None:
        self.hear("")
        self.candidate = None
        if self.target is not None:
            try:
                self.target.lane.set_guides([])
            except RuntimeError:
                pass

    def discard(self) -> None:
        self._drop_candidate()
        self._refresh()

    def apply(self) -> bool:
        t, c = self.target, self.candidate
        if t is None or c is None:
            return False
        ids = self.bar.chosen()
        try:
            new = RF.apply(t.lyrics, c, ids, list(t.doc.score.notes()), self.bar.relink.isChecked())
            pushed = t.doc.push_lyrics(new, RF.ACTION)
        except EditError as e:
            self.bar.set_note(str(e), warn=True)
            return False
        if not pushed:
            return False
        self.applied = True
        self._drop_candidate()
        self.pins, self.pin_order, self.spots = {}, [], None
        self._refresh()
        self.bar.set_note(f"{len(ids)}음절을 옮겼습니다. Ctrl+Z 한 번으로 되돌립니다.")
        return True

    def room(self) -> tuple[float, float] | None:
        """들을 범위. 맞는 자리는 구간 밖, 이웃 음절과의 사이에 있을 수 있어 거기까지 넓힌다 (한쪽 LISTEN_S초까지)."""
        s = self.span()
        if s is None:
            return None
        st = self.target.lyrics
        order = [x.id for x in st.text.syllables]
        k0, k1 = order.index(self.ids[0]), order.index(self.ids[-1])
        a = next((x.start for j in range(k0 - 1, -1, -1) if (x := st.alignment.timing(order[j])).aligned), self.target.lo)
        b = next((x.start for j in range(k1 + 1, len(order)) if (x := st.alignment.timing(order[j])).aligned), self.target.hi)
        return min(s[0], max(a, s[0] - LISTEN_S)), max(s[1], min(b, s[1] + LISTEN_S), s[0] + 0.3)

    def play(self) -> None:
        s = self.room()
        if s is not None:
            self.w.listening.loop_range(*s)

    def swap(self) -> None:
        if self.candidate is not None:
            self.hear("before" if self.listening_to == "after" else "after")

    def hear(self, which: str) -> None:
        """전 또는 후의 음절 시작에 딱 소리를 얹어 반복한다. 듣고 있던 소리(원본·보컬)는 그대로다."""
        p, c = self.w.player, self.candidate
        which = which if c is not None else ""
        self.listening_to = which
        for k, b in (("before", self.bar.hear_before), ("after", self.bar.hear_after)):
            b.setChecked(k == which)
        audio = p._audio  # noqa: SLF001
        if not which or audio is None:
            for name, _f in TICKS.values():
                if name in p.tracks:
                    p.set_track(name, None)
            return
        a, b = self.room()
        st = c.base.alignment
        rows = {s.id: st.timing(s.id).start for s in c.base.text.syllables if st.timing(s.id).aligned}
        if which == "after":
            rows |= {i: x.start for i, x in c.times.items()}
        lo, hi = a - 1.0, b + 1.0
        for k, (name, freq) in TICKS.items():
            if k != which and name in p.tracks:
                p.set_track(name, None)
        name, freq = TICKS[which]
        p.set_track_over(name)
        p.set_track(name, AudioData(ticks([x for x in rows.values() if lo <= x <= hi], audio.frames, audio.sample_rate, freq), audio.sample_rate))
        self.play()

    # --- 화면 ----------------------------------------------------------------------------------

    def _on_lyrics(self) -> None:
        """메인 보컬의 가사가 바뀌었다 (실행 취소 포함)."""
        if self.active and not self.target.voice:
            self.lyrics_changed()

    def sync_target(self) -> None:
        """화음 화면이 새로 그려졌다. 고치던 성부가 아니면 닫고, 같으면 바뀐 가사를 따라간다."""
        if not self.active:
            return
        now = self._target()
        if now is None or now.key != self.target.key:
            self.close(restore=False)
        elif now.voice:
            if now.lane is not self.target.lane:
                self.target = now
            self.lyrics_changed()

    def lyrics_changed(self) -> None:
        t = self.target
        if t is None:
            return
        live = t.lyrics.text.index
        if any(i not in live for i in self.ids):
            self.ids, self.picked = ([i for i in x if i in live] for x in (self.ids, self.picked))
            self.pins = {i: x for i, x in self.pins.items() if i in live}
            if not self.ids:
                self.close(restore=False)
                return
        self._refresh()

    def _refresh(self) -> None:
        """글과 표시를 지금 상태에 맞춘다. 알림은 부딪힘이 있거나 할 일을 알릴 때만 바꾼다."""
        t, b, c = self.target, self.bar, self.candidate
        if t is None:
            return
        s, text = self.span(), t.lyrics.text
        words = "".join(text.syllable(i).text for i in self.ids)
        b.set_head(f"구간 맞추기 · {t.name} · {len(self.ids)}음절" + (f" · {s[0]:.2f}~{s[1]:.2f}초" if s else "") + f" · {words[:14]}{'…' if len(words) > 14 else ''}")
        b.pins.setText("   ".join(f"{m} {text.syllable(i).text} {at:.2f}초" for i, (at, m) in self._marks().items()) or "찍지 않음")
        b.result.setVisible(c is not None)
        b.summary.setVisible(c is not None)
        why = self.conflict()
        if c is not None:
            rows = [x for x in c.changes if x.origin != "trim"]
            far = max((abs(x.new[0] - x.old[0]) for x in rows if x.old[0] is not None), default=0.0)
            outside = sum(x.id not in self.ids for x in rows)
            b.summary.setText(f"바뀔 음절 {len(rows)}개 · 가장 큰 이동 {far:.2f}초 · 구간 밖 이동 {outside}개")
            extra = [f"앞 음절의 끝 {len(c.trimmed)}개는 겹치지 않게 당깁니다"] if c.trimmed else []
            extra += [f"찾지 못한 음절 {len(c.failed)}개는 그대로 둡니다"] if c.failed else []
            b.set_note(" · ".join(["가사 줄의 점선이 전, 실선이 후입니다. 들어 보고 넣으세요", *extra, *c.warnings[:2]]) + ".")
            t.lane.set_guides([(tuple(x.old), tuple(x.new)) for x in rows if x.old[0] is not None])
        elif why:
            b.set_note(why, warn=True)
        else:
            more = [i for i in self.ids if i not in set(self.picked)]
            b.set_note(f"시작점이 이웃 음절을 넘어 구간을 {len(more)}음절 넓혔습니다: {''.join(text.syllable(i).text for i in more)[:12]}. 함께 다시 놓습니다." if more else "" if self.pins else HELP)
        t.lane.set_fit(s, self._marks(), self.current())
        self._sync()

    def _sync(self) -> None:
        b = self.bar
        running, busy = self.handle is not None, self.w.session.busy
        b.run.setVisible(not running)
        b.cancel.setVisible(running)
        b.run.setEnabled(self.active and not busy and bool(self.ids) and not self.conflict())
        for x in (b.prev, b.next, b.take):
            x.setEnabled(not running)
        for x in (b.earlier, b.later, b.clear):
            x.setEnabled(bool(self.pins))
        n, total = len(b.chosen()), b.table.count()
        b.apply.setText(f"{n}음절 넣기" if n != total else "모두 넣기")
        b.apply.setEnabled(self.candidate is not None and n > 0)
