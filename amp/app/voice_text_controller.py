"""'성부 가사' 쪽의 동작 (v0.7.6): 음표 연결·나누기, 발음 후보·언어·사전, 성부 간 복사, 확인할 음절, 위 파형.

문서는 모두 ``VoiceDocument.push_lyrics`` / ``split_at_syllables`` 로만 바꾼다 (실행 취소 한 번, 잠금 확인 포함)."""

from __future__ import annotations

from PySide6.QtCore import QObject
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QMessageBox

from amp.app import syllable_actions as SA
from amp.app.widgets.harmony_panel import set_warning
from amp.audio.peaks import WaveformPeaks
from amp.core.errors import AmpError, EditError
from amp.engine.harmony import lyrics_move as LM
from amp.lyrics import attention, linking, split
from amp.lyrics import draft as DR
from amp.lyrics import guard as GD
from amp.lyrics import pronunciation as P
from amp.lyrics.pronunciation import candidates, common
from amp.lyrics.pronunciation import dictionary as D

LANGS = (("", "글자에 따라 자동"), *P.LANG_NAMES.items())
MAX_CANDIDATES = 14


class VoiceTextController(QObject):
    def __init__(self, ctl) -> None:
        super().__init__(ctl)
        self.ctl, self.w, self.page = ctl, ctl.w, ctl.lyrics_page
        self._peaks: tuple | None = None  # (열쇠, WaveformPeaks). 마지막에 보인 성부 하나만 갖고 있는다
        self.page.copyVoiceRequested.connect(self.copy_from_voice)
        self.page.waveToggled.connect(lambda _on: self.sync_wave())
        self.page.pron_menu.aboutToShow.connect(self.fill_menu)

    # --- 보이기 ----------------------------------------------------------------------------

    def refresh(self) -> None:
        d, r = self.ctl.doc, self.ctl.current()
        if d is None or r is None:
            self.page.title.setText("성부를 고르세요")
            return
        same = getattr(self, "_shown", None) == (r.region_id, self.ctl.voice_id)
        self._shown = (r.region_id, self.ctl.voice_id)
        self.page.set_lyrics(r.voice(self.ctl.voice_id).name, d.lyrics, same, attention.of(d.lyrics, d.score.notes()))
        old = common.outdated(d.lyrics, d.shared_dictionary())
        set_warning(self.page.dict_note, "발음 사전이 바뀌었습니다. 이 성부의 발음은 그대로 두었습니다. '발음 후보·언어·사전'의 '다시 계산…'에서 바뀔 것을 보고 정하세요." if old else "")

    def sync_wave(self) -> None:
        """맨 위 파형을 고른 성부의 분리 파형으로. 이어진 파형이 없거나 이 쪽을 떠나면 트랙 파형으로 돌아간다."""
        self.w.waveform.set_voice(*self._wave())
        self.w.sync_wave_label()

    def _wave(self) -> tuple:
        c = self.ctl
        near = c.tabs.currentWidget() in (self.page, c.voice_lyrics.page) and self.w.right_tabs.currentWidget() is c.tabs
        if not (c.active and near and self.page.show_wave.isChecked() and c.doc is not None):
            return (None,)
        inp = c.voice_lyrics.input_of(c.voice_id)
        if inp.problem:
            return (None,)
        key = (inp.sid, inp.slot, inp.sha256)
        if self._peaks is None or self._peaks[0] != key:
            try:
                self._peaks = (key, WaveformPeaks.build(inp.separation.read(inp.slot), inp.separation.sample_rate))
            except (OSError, ValueError, AmpError):  # 까닭은 '가사 인식' 쪽에서 말한다
                return (None,)
        return self._peaks[1], inp.separation.offset / inp.separation.sample_rate, QColor(c.current().color(c.voice_id)), f"{inp.voice_name} · {inp.label}" + (" · 확인 전" if inp.hold else "")

    # --- 음표 ------------------------------------------------------------------------------

    def _yes(self, title: str, text: str) -> bool:
        return QMessageBox.question(self.w, title, text, QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes

    def near_enough(self, pairs) -> bool:
        """음절에서 먼 음표에 이으려 하면 먼저 묻는다."""
        d = self.ctl.doc
        loop = self.w.player.loop_region if self.w.player.loop_enabled else None
        far = linking.far(d.lyrics, pairs, {n.id: n for n in d.score.notes()}, loop)
        return not far or self._yes("범위를 벗어난 연결", "고른 음표가 음절의 자리에서 벗어나 있습니다.\n\n" + "\n".join("· " + x for x in far[:6]) + ("\n…" if len(far) > 6 else "") + "\n\n그래도 이을까요?")

    def action(self, kind: str, ids: list[str]) -> bool:
        """이 파일이 맡는 명령이면 True."""
        c, d = self.ctl, self.ctl.doc
        notes = sorted(c.selected(), key=lambda n: (n.start, n.pitch))
        order = d.lyrics.text.order
        if kind in ("link", "link_replace", "link_add", "link_sequential", "mel_set"):
            one = len(ids) == 1
            if kind == "link":
                kind = "link_replace" if one else "link_sequential"
            pairs = [(ids[0], notes)] if one else [(s, [n]) for s, n in zip(sorted(ids, key=order.get), notes)]
            if notes and not (kind == "mel_set" and len(notes) < 2) and not self.near_enough(pairs):
                return True
            if kind == "mel_set":
                return False  # 뒤는 보컬과 같은 코드
            if kind == "link_replace" and one and notes and not d.lyrics.alignment.timing(ids[0]).aligned:  # 시각이 없던 음절은 이은 음표의 시각을 쓴다
                SA.push(d, lambda s: linking.times_from_links(linking.set_links(s, ids[0], [n.id for n in notes]), ids, {n.id: n for n in notes}), "음표 연결 편집", c.error)
            else:
                SA.link_action(d, notes, kind, ids, self.w, c.error)
        elif kind == "split_at":
            self.split_at(ids)
        elif kind == "lock":
            on = not all(i in d.lyrics.guard.locks for i in ids)
            if d.push_lyrics(GD.lock(d.lyrics, ids, on), "음절 잠금" if on else "음절 잠금 풀기"):
                c.message(f"음절 {len(ids)}개를 {'잠갔습니다' if on else '풀었습니다'}.")
        else:
            return False
        return True

    def split_at(self, ids: list[str]) -> None:
        d = self.ctl.doc
        plan = self.ctl._guard(lambda: d.split_at_syllables(ids))
        if plan is None:
            return
        why = {split.NO_TIME: "시작 시각에 걸친 음표가 없음", split.NO_SYLLABLE: "그 음표에 앞 음절이 이어져 있지 않음"}
        left = [f"{why.get(r, split.REASONS[r])} {n}개" for r in (split.NO_TIME, split.NO_SYLLABLE, split.TOO_SHORT, split.SAME_START) if (n := plan.count(r))]
        if plan.removed:
            self.ctl.message(f"음표 {len(plan.removed)}개를 {len(plan.added)}개로 나눴습니다." + (" 나누지 않음: " + ", ".join(left) if left else ""))
        else:
            self.ctl.error("나누지 않았습니다. " + (", ".join(left) or "고른 음절에 시각이 없습니다") + ".")

    # --- 발음 ------------------------------------------------------------------------------

    def fill_menu(self) -> None:
        m, d = self.page.pron_menu, self.ctl.doc
        m.clear()
        ids = [i for i in self.page.selected() if d is not None and i in d.lyrics.text.index]
        found = candidates.of(d.lyrics, ids[0]) if len(ids) == 1 else []
        head = m.addAction(f"'{d.lyrics.text.syllable(ids[0]).text}'의 다른 발음 {len(found)}개" if found else "다르게 읽는 발음을 찾지 못했습니다" if len(ids) == 1 else "음절을 하나만 고르면 발음 후보가 나옵니다")
        head.setEnabled(False)
        for c in found[:MAX_CANDIDATES]:
            now = all((e := d.lyrics.pronunciation.get(i)) is not None and (e.text, e.ipa) == (t, p or e.ipa) for i, t, p in zip(c.ids, c.texts, c.ipas, strict=True))
            act = m.addAction(f"{'✓ ' if now else ''}[{c.label}] {' '.join(x for x in c.ipas if x)}  —  {c.why}")
            act.triggered.connect(lambda _=False, c=c: self.choose(c))
        m.addSeparator()
        lang = m.addMenu("이 말의 언어")
        lang.setEnabled(bool(ids))
        words = {s.id: w.id for ln in d.lyrics.text.lines for w in ln.words for s in w.syllables} if d is not None else {}
        now = {d.lyrics.guard.langs.get(words[i], "") for i in ids}
        for key, name in LANGS:
            act = lang.addAction(name)
            act.setCheckable(True)
            act.setChecked(now == {key})
            act.triggered.connect(lambda _=False, k=key: self.set_language(ids, k))
        act = m.addAction("기본 발음으로 되돌리기")
        act.setEnabled(bool(ids))
        act.triggered.connect(lambda: self.ctl.on_syllable_action("pron_reset", ids))
        m.addSeparator()
        m.addAction("다시 계산…").triggered.connect(self.recalculate)
        act = m.addAction("이 말을 프로젝트 사전에 넣기…")
        act.setEnabled(bool(ids))
        act.triggered.connect(lambda: self.to_dictionary(ids[0]))
        m.addAction("발음 사전…").triggered.connect(self.w.vocal.edit_dictionary)

    def _push(self, fn, label: str) -> bool:
        self.ctl._ensure_active()
        d = self.ctl.doc
        return bool(self.ctl._guard(lambda: d.push_lyrics(fn(d.lyrics), label)))

    def choose(self, c: candidates.Candidate) -> bool:
        return self._push(lambda s: candidates.apply(s, c), "발음 후보 고르기")

    def set_language(self, ids: list[str], lang: str) -> bool:
        return self._push(lambda s: P.set_language(s, ids, lang), "말의 언어")

    def plan(self) -> P.Plan:
        d = self.ctl.doc
        return P.plan(d.lyrics, project=P.used(d.lyrics.text, d.shared_dictionary()), common=common.entries())

    def recalculate(self) -> bool:
        from amp.app.widgets.voice_text_dialogs import PronPlanDialog

        d, r = self.ctl.doc, self.ctl.current()
        if d is None or d.lyrics.is_empty:
            self.ctl.error("발음을 계산할 가사가 없습니다.")
            return False
        p, before = self.plan(), d.lyrics
        if not p.changes:
            if p.state is not before:  # 값은 같고 쓴 사전 기록만 다르다
                self._push(lambda _s: p.state, "발음 다시 계산")
            self.ctl.message(f"바뀔 자동 발음이 없습니다. 직접 정하거나 잠근 발음 {p.kept}개도 그대로입니다.")
            return False
        dlg = PronPlanDialog(p, r.voice(self.ctl.voice_id).name, self.w)
        if dlg.exec() != PronPlanDialog.DialogCode.Accepted:
            return False
        if self.ctl.doc is not d or d.lyrics is not before:
            self.ctl.error("미리보기를 연 뒤 가사가 바뀌었습니다. 다시 계산하세요. 바꾼 것은 없습니다.")
            return False
        ok = self._push(lambda _s: p.state, "발음 다시 계산")
        self.ctl.message(f"자동 발음 {len(p.changes)}개를 바꿨습니다. 직접 정하거나 잠근 발음 {p.kept}개는 그대로입니다.")
        return ok

    def to_dictionary(self, sid: str) -> bool:
        """이 말의 지금 발음을 프로젝트 사전에 넣는다. 다른 자리의 자동 발음이 어떻게 바뀌는지 먼저 보인다."""
        st = self.ctl.doc.lyrics
        word = next(w for ln in st.text.lines for w in ln.words if any(s.id == sid for s in w.syllables))
        entry, why = D.entry_for_word(word.text, [st.pronunciation.get(s.id) for s in word.syllables])
        if entry is None:
            self.ctl.error(why)
            return False
        d = D.PronDictionary.of(self.w.doc.lyrics.pron_dictionary).add(P.replace(entry, source="음절에서 고친 발음"))
        text = self.w.vocal.preview_text(d.as_tuple(), common.entries())
        if not self._yes("프로젝트 사전에 넣기", f"'{word.text}' → [{entry.text}]\n\n{text}\n\n이 프로젝트의 발음 사전에 넣을까요?"):
            return False
        return self.w.vocal.apply_dictionary(d.as_tuple(), common.entries())

    # --- 성부 간 복사 -------------------------------------------------------------------------

    def sources(self) -> dict[str, tuple]:
        """가사가 있는 다른 성부. {열쇠: (구간, 성부)}. 같은 구간이 먼저다."""
        st, here = self.ctl.state, self.ctl.current()
        rs = sorted(st.regions, key=lambda r: (r.region_id != here.region_id, r.start)) if st is not None and here is not None else []
        return {f"{r.region_id}/{v.voice_id}": (r, v) for r in rs for v in r.voices if not v.lyrics.text.is_empty and (r.region_id, v.voice_id) != (here.region_id, self.ctl.voice_id)}

    def copy_from_voice(self) -> bool:
        from amp.app.widgets.voice_text_dialogs import CopyVoiceDialog

        here, d, xs = self.ctl.current(), self.ctl.doc, self.sources()
        if d is None:
            return False
        if not xs:
            self.ctl.error("가사가 있는 다른 성부가 없습니다.")
            return False
        rows = [(k, v.name if r is here else f"{r.name} · {v.name}", r is here) for k, (r, v) in xs.items()]
        dlg = CopyVoiceDialog(here.voice(self.ctl.voice_id).name, rows, d.lyrics.text.is_empty, self.w)
        if dlg.exec() != CopyVoiceDialog.DialogCode.Accepted:
            return False
        c = dlg.choice()
        r, v = xs[c["key"]]
        if c["times"] and r is not here:
            raise EditError("다른 구간의 시각은 가져오지 않습니다.")
        if not self._push(lambda s: LM.copy_voice(v.lyrics, s, times=c["times"], pron=c["pron"], append=c["append"]), "다른 성부에서 가사 복사"):
            return False
        self.refresh()
        self.ctl.message(f"'{v.name}'의 가사를 복사했습니다. 이 성부가 같은 말을 부르는지는 들어 보고 확인하세요.")
        if c["then"]:
            vl = self.ctl.voice_lyrics
            self.ctl.show_page(vl.page)
            vl.page.job.setCurrentIndex(vl.page.job.findData(DR.ALIGN))
        return True
