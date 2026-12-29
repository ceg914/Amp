"""음소 시각의 동작 (v0.8.0): 재기, 경계 옮기기·넣기·지우기, 확정·잠금·되돌리기, 반복해서 듣기.

재기는 사용자가 누를 때만 하고 음소 기록만 넣는다. 가사·음절 시각·음표는 바꾸지 않는다. 재는 사이에 성부의 가사나 소리가 바뀌었으면 결과를 버린다."""

from __future__ import annotations

from PySide6.QtCore import QObject

from amp.app.widgets.phone_lane import ZOOM
from amp.engine.harmony import align_risk as AR
from amp.engine.harmony import voice_input as VI
from amp.lyrics import draft as DR
from amp.lyrics import phones as PH

SHOW = "voice_lyrics/phones"


class PhoneController(QObject):
    def __init__(self, ctl) -> None:
        super().__init__(ctl)
        self.ctl, self.w, self.page = ctl, ctl.w, ctl.lyrics_page
        self.handle = None
        p = self.page
        p.show_phones.setChecked(str(self.w.settings.value(SHOW, "1")) != "0")
        p.show_phones.toggled.connect(self._toggle)
        p.phoneRequested.connect(lambda kind: self.action(kind, p.selected()))

    @property
    def shown(self) -> bool:
        return self.page.show_phones.isChecked()

    def _toggle(self, on: bool) -> None:
        self.w.settings.setValue(SHOW, "1" if on else "0")
        row = self.ctl.row
        if row is not None:
            row.show_phones(on)

    def connect_lane(self, lane, vid: str) -> None:
        mine = lambda: vid == self.ctl.voice_id  # noqa: E731
        lane.edgeMoved.connect(lambda sid, k, t: mine() and self._push(lambda s: PH.set_edge(s, sid, k, t), "음소 경계 옮기기"))
        lane.actionRequested.connect(lambda kind, ids, k, t: mine() and self.action(kind, ids, k, t))
        lane.loopRequested.connect(self.loop)
        lane.chosen.connect(lambda sid: mine() and (self.page.select([sid]), self.ctl._highlight([sid])))

    def loop(self, a: float, b: float) -> None:
        self.w.listening.loop_range(a, max(b, a + 0.05))

    def refresh(self) -> None:
        d, p = self.ctl.doc, self.page
        if d is None or d.lyrics.text.is_empty:
            p.phone_state.setText("")
            return
        n = PH.summary(d.lyrics)
        text = f"음소 경계 {n['edges']}개: 소리에서 잼 {n['measured']} · 직접 정함 {n['user']} · 모름 {n['blank']}"
        if n["no_phones"]:
            text += f" · 음소로 나누지 못한 음절 {n['no_phones']}"
        if n["stale"]:
            text += f" · 다시 볼 음절 {n['stale']}"
        p.phone_state.setText(text + f"\n피아노 롤을 1초에 {ZOOM:.0f}px 넘게 확대하면 가사 아래에 보입니다.")

    def _push(self, fn, label: str) -> bool:
        self.ctl._ensure_active()
        d = self.ctl.doc
        return bool(self.ctl._guard(lambda: d.push_lyrics(fn(d.lyrics), label)))

    def action(self, kind: str, ids: list[str], k: int = -1, t: float = 0.0) -> bool:
        d = self.ctl.doc
        if d is None:
            return False
        ids = [i for i in ids if i in d.lyrics.text.index]
        if kind == "phone_measure":
            return self.measure(ids)
        if not ids:
            self.ctl.error("음절을 먼저 고르세요.")
            return False
        if kind == "phone_set":
            return self._push(lambda s: PH.set_edge(s, ids[0], k, t), "음소 경계 넣기")
        if kind == "phone_clear":
            return self._push(lambda s: PH.set_edge(s, ids[0], k, None), "음소 경계 지우기")
        if kind == "phone_confirm":
            ok = self._push(lambda s: PH.confirm(s, ids), "음소 경계 확정")
            if not ok:
                self.ctl.message("확정할 경계가 없습니다. 시각을 아는 경계가 있는 음절만 확정합니다.")
            return ok
        if kind == "phone_lock":
            on = not all((p := PH.of(d.lyrics, i)) is not None and p.locked for i in ids)
            return self._push(lambda s: PH.lock(s, ids, on), "음소 경계 잠금" if on else "음소 경계 잠금 풀기")
        if kind == "phone_restore":
            return self._push(lambda s: PH.restore(s, ids), "음소 경계 되돌리기")
        return False

    def _doubtful(self, vid: str, ids) -> set[str]:
        """이 성부의 정렬 초안에서 시각을 의심한 음절. 그 뒤에 사용자가 시각을 고친 음절은 뺀다."""
        ly = self.ctl.doc.lyrics
        risk = {i for d in self.ctl.voice_lyrics.items if d.voice_id == vid and d.kind == DR.ALIGN for r in d.reasons if r.get("kind") == AR.RISK for i in r.get("ids") or ()}
        return {i for i in ids if i in risk and not ly.alignment.timing(i).user_edited}

    def measure(self, ids: list[str]) -> bool:
        """고른 음절(없으면 모든 음절)의 음소 경계를 소리에서 잰다. 자주 틀리는 유형과 자리가 뚜렷하지 않은 경계는 비워 둔다."""
        c, w = self.ctl, self.w
        d, vid, r = c.doc, c.voice_id, c.current()
        ly = d.lyrics
        inp = c.voice_lyrics.input_of(vid)
        if inp.problem:
            c.error("음소 시각을 잴 소리가 없습니다. " + inp.problem)
            return False
        spans = {}
        for i in ids or [s.id for s in ly.text.syllables]:
            t = ly.alignment.timing(i)
            if t.aligned and PH.symbols_of(ly, i)[0] and t.end > inp.start and t.start < inp.end:
                spans[i] = (t.start, t.end)
        if not spans:
            c.error("시각과 발음이 있는 음절이 없습니다.")
            return False
        near = {i: (*s, PH.symbols_of(ly, i)[0]) for i, s in spans.items() if len(PH.symbols_of(ly, i)[0]) > 1 and not PH.held(PH.of(ly, i))}
        doubt = self._doubtful(vid, near)
        h = w.session.run_phone_times(inp, near)
        if h is None:
            c.error("다른 분석이 끝난 뒤에 실행하세요.")
            return False
        folder, stamp, before = w.session.folder, (inp.sid, inp.slot, inp.sha256), ly
        self.handle = h

        def done(found) -> None:
            if w.session.folder is not folder or c.current() is None or c.current().region_id != r.region_id:
                return
            now = c.voice_lyrics.input_of(vid) if c.current().index(vid) >= 0 else None
            if now is None or (now.sid, now.slot, now.sha256) != stamp or c.space().docs.get(vid) is not d or d.lyrics is not before or VI.traded(r, c.current(), vid):
                c.message("재는 사이에 가사나 소리가 바뀌어 결과를 버렸습니다. 바꾼 것은 없습니다.")
                return
            new, n = PH.put_measured(before, {i: found.get(i) for i in spans})
            changed = d.push_lyrics(new, "음소 시각 재기")
            edges = sum(1 for i in near if (p := PH.of(new, i)) is not None for e in p.edges if e.time is not None)
            c.message(f"음절 {n['put']}개에서 경계 {edges}개를 쟀습니다. 재지 못한 음절 {n['blank']}개는 음절 단위로 두었습니다." + (f" 직접 정했거나 확정·잠근 {n['kept']}개는 그대로입니다." if n["kept"] else "") + (" 음절의 시각이 어긋나 있으면 이 경계도 어긋납니다. 들어 보고 확정하세요." if n["put"] else "") + (f" 시각이 의심되는 음절 {len(doubt)}개가 들어 있습니다. 그 음절부터 고치세요." if n["put"] and doubt else "") + ("" if changed else " 바뀐 것은 없습니다."))

        h.finished.connect(done)
        h.failed.connect(lambda msg, _d: c.error(f"음소 시각을 재지 못했습니다: {msg}"))
        h.cancelled.connect(lambda: c.message("음소 시각 재기를 취소했습니다. 바꾼 것은 없습니다."))
        return True
