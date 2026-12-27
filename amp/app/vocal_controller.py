"""발음·가창 길이·멜리스마 화면 연결 (STEP 4).

분석은 ``amp.lyrics.vocal``·``amp.lyrics.pronunciation`` (Qt 비의존)이 하고, 여기서는
- 문서가 바뀔 때 판정을 다시 계산해 피아노 롤·가사 레인·가사 패널에 넘기고 (캐시)
- 패널·레인 메뉴의 발음/멜리스마 편집을 실행 취소 가능한 가사 편집(push_lyrics)으로 바꾸고
- 보기 메뉴의 표시 방식(가사만·발음만·가사+발음·가사+IPA·전체, 멜리스마 강조, 음절 길이)을 관리한다.
"""

from __future__ import annotations

import logging
import time
from dataclasses import replace

from PySide6.QtCore import QObject, QSettings, Signal
from PySide6.QtGui import QAction, QActionGroup

from amp.app import syllable_actions as SA
from amp.core.errors import AmpError, EditError
from amp.lyrics import pronunciation, vocal
from amp.lyrics.pronunciation import common

log = logging.getLogger(__name__)

DISPLAY_MODES = (("lyrics", "가사만"), ("pron", "발음만"), ("lyrics_pron", "가사 + 발음"), ("lyrics_ipa", "가사 + IPA"),
                 ("all", "전체 (가사·발음·IPA)"))
LANE_SUB = {"lyrics": "none", "pron": "pron", "lyrics_pron": "pron", "lyrics_ipa": "ipa", "all": "pron"}
VOCAL_ACTIONS = {"pron_to_dict", "pron_dict_edit", "pron_confirm", "pron_reset", "pron_regen", "pron_regen_all", "mel_set",
                 "mel_not", "mel_clear", "mel_add", "mel_remove", "mel_reviewed"}


class VocalDetailController(QObject):
    analysisUpdated = Signal()

    def __init__(self, window) -> None:
        super().__init__(window)
        self.w = window
        self.doc = window.doc
        self.panel = window.lyrics_panel
        self.lane = window.lyric_lane
        self.scene = window.view.roll
        self.settings: QSettings = window.settings
        self.groups: dict = {}
        self.durations: dict = {}
        self.last_refresh_ms = 0.0
        mode = str(self.settings.value("vocal/display", "lyrics"))
        self.mode = mode if mode in dict(DISPLAY_MODES) else "lyrics"
        self.emphasis = str(self.settings.value("vocal/melisma_emphasis", "true")) != "false"
        self.show_lengths = str(self.settings.value("vocal/show_lengths", "false")) == "true"
        self._build_actions()
        self._connect()
        self._apply_display()
        self.refresh()

    # --- 구성 -----------------------------------------------------------------

    def _build_actions(self) -> None:
        self.mode_group = QActionGroup(self)
        self.mode_actions: dict[str, QAction] = {}
        for key, label in DISPLAY_MODES:
            a = QAction(label, self)
            a.setCheckable(True)
            a.setChecked(key == self.mode)
            a.triggered.connect(lambda _c=False, k=key: self.set_mode(k))
            self.mode_group.addAction(a)
            self.mode_actions[key] = a
        self.act_emphasis = QAction("멜리스마 강조 (괄호선·판정 불확실 점선)", self)
        self.act_emphasis.setCheckable(True)
        self.act_emphasis.setChecked(self.emphasis)
        self.act_emphasis.toggled.connect(self.set_emphasis)
        self.act_lengths = QAction("음절 구간 길이 표시 (가사 레인, ms)", self)
        self.act_lengths.setCheckable(True)
        self.act_lengths.setChecked(self.show_lengths)
        self.act_lengths.toggled.connect(self.set_show_lengths)
        self.act_regen_all = QAction("발음 전체 다시 생성 (자동 발음만)", self)
        self.act_regen_all.triggered.connect(lambda: self.on_action("pron_regen_all", []))
        self.act_dictionary = QAction("발음 사전…", self)
        self.act_dictionary.triggered.connect(self.edit_dictionary)

    def build_menu(self, view_menu, lyrics_menu=None) -> None:
        m = view_menu.addMenu("가사·발음 표시")
        for key, _label in DISPLAY_MODES:
            m.addAction(self.mode_actions[key])
        m.addSeparator()
        m.addAction(self.act_emphasis)
        m.addAction(self.act_lengths)
        self.display_menu = m
        if lyrics_menu is not None:
            lyrics_menu.addSeparator()
            lyrics_menu.addAction(self.act_regen_all)
            lyrics_menu.addAction(self.act_dictionary)

    def _connect(self) -> None:
        d = self.doc
        d.lyricsChanged.connect(self.refresh)
        d.notesReplaced.connect(lambda *_a: self.refresh())
        d.analysisChanged.connect(self.refresh)
        d.projectReset.connect(self.refresh)
        self.w.inspector.analysis.settingsChanged.connect(lambda _s: self.refresh())
        self.panel.pronunciationEdited.connect(self.set_pronunciation)
        self.panel.vocalActionRequested.connect(self.on_action)

    # --- 표시 -----------------------------------------------------------------

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        self.settings.setValue("vocal/display", mode)
        self._apply_display()

    def set_emphasis(self, on: bool) -> None:
        self.emphasis = on
        self.settings.setValue("vocal/melisma_emphasis", "true" if on else "false")
        self._apply_display()

    def set_show_lengths(self, on: bool) -> None:
        self.show_lengths = on
        self.settings.setValue("vocal/show_lengths", "true" if on else "false")
        self._apply_display()

    def _apply_display(self) -> None:
        self.mode_actions[self.mode].setChecked(True)
        self.scene.set_display(self.mode, self.emphasis)
        self.lane.set_display(LANE_SUB[self.mode], self.show_lengths)

    # --- 분석 (캐시) ------------------------------------------------------------

    def refresh(self) -> None:
        """음표·가사·피치에서 판정과 길이를 다시 계산한다. 음표·가사 데이터는 읽기만 한다."""
        t0 = time.perf_counter()
        ly = self.doc.lyrics
        notes = self.doc.score.notes()
        an = self.doc.project.analysis
        curve = an.pitch_curve if an is not None else None
        onset = an.onset_envelope if an is not None else None
        ranges = self.w.inspector.analysis.settings().no_vocal_ranges
        try:
            prec = getattr(self.w, "precision", None)
            alt = prec.check.purpose_curve("melisma") if prec is not None else None  # v0.7.2 목적별 피치 소스
            vib = prec.acoustics.vibrato_spans() if prec is not None else []
            self.groups = vocal.analyze(ly, notes, alt if alt is not None else curve, onset, ranges, vibrato=vib)
            self.durations = vocal.all_durations(ly, {n.id: n for n in notes}, curve, ranges)
        except Exception:  # noqa: BLE001 - 판정이 실패해도 편집 화면은 살린다 (데이터는 바꾸지 않았다)
            log.exception("멜리스마·길이 분석 실패")
            self.groups, self.durations = {}, {}
        self.scene.set_vocal_groups(self.groups)
        self.lane.set_vocal_groups(self.groups)
        self.panel.set_vocal(self.groups, self.durations)
        self.last_refresh_ms = (time.perf_counter() - t0) * 1000
        self.analysisUpdated.emit()

    def melisma_records(self) -> list[dict]:
        return vocal.melisma_records(self.groups)

    # --- 편집 -----------------------------------------------------------------

    def _push(self, new, text: str) -> bool:
        return self.doc.push_lyrics(new, text)

    def set_pronunciation(self, sid: str, value: str, ipa) -> None:
        if sid not in self.doc.lyrics.text.index:
            return
        self._push(pronunciation.set_user(self.doc.lyrics, sid, value, ipa), "발음 수정")

    def _selected_notes(self) -> list[str]:
        try:
            return [n for n in self.w.view.selected_ids() if n in self.doc.score]
        except RuntimeError:
            return []

    def _add_to_dictionary(self, st, sid: str) -> None:
        """v0.7.0: 음절이 든 단어의 지금 발음을 이 프로젝트의 발음 사전에 넣고 자동 발음을 다시 만든다 (실행 취소 가능)."""
        from amp.lyrics.pronunciation import dictionary as D

        word = next((w for ln in st.text.lines for w in ln.words if any(s.id == sid for s in w.syllables)), None)
        if word is None:
            return
        entry, why = D.entry_for_word(word.text, [st.pronunciation.get(s.id) for s in word.syllables])
        if entry is None:
            self.w._show_status_error(why)
            return
        d = D.PronDictionary.of(st.pron_dictionary).add(replace(entry, source="음절에서 고친 발음"))
        new, n, kept = pronunciation.set_dictionary(st, d.as_tuple(), "발음 사전에 추가", f"{word.text} → [{entry.text}]")
        if new is st:
            self.w.statusBar().showMessage(f"'{word.text}'는 이미 같은 발음으로 사전에 있습니다.", 5000)
            return
        self._push(new, "발음 사전에 추가")
        self.w.statusBar().showMessage(f"'{word.text}' → [{entry.text}]를 이 프로젝트의 발음 사전에 넣었습니다 ({len(d)}개). "
                                       f"자동 발음 {n}개가 바뀌었고 직접 고친 발음 {kept}개는 그대로 두었습니다.", 8000)

    def edit_dictionary(self) -> None:
        """발음 사전 창. '적용'하면 바뀐 사전을 실행 취소 가능한 편집 하나로 넣는다."""
        from amp.app.pron_dictionary_dialog import PronDictionaryDialog

        st = self.doc.lyrics
        start = ""
        try:
            start = str(self.w.session.folder.root) if self.w.session.folder is not None else ""
        except AttributeError:
            pass
        dlg = PronDictionaryDialog(st.pron_dictionary, self.w, start, common=common.entries(), preview=self.preview_text, problem=common.problem)
        if dlg.exec() != PronDictionaryDialog.DialogCode.Accepted:
            return
        self.apply_dictionary(dlg.entries(), dlg.common_entries())

    def _voice(self):
        """지금 편집하는 화음 성부 문서. 메인 보컬을 보고 있으면 None."""
        h = getattr(self.w, "harmony", None)
        return h.doc if h is not None and h.active else None

    def preview_text(self, entries, common_entries) -> str:
        """v0.7.6: 이 사전으로 바꾸면 달라질 자동 발음. 사전을 저장하거나 가사를 바꾸지 않는다."""
        lines = []
        for name, doc in (("메인 가사", self.doc), ("지금 성부", self._voice())):
            if doc is None or doc.lyrics.is_empty:
                continue
            p = pronunciation.plan(doc.lyrics, project=entries if doc is self.doc else pronunciation.used(doc.lyrics.text, entries), common=common_entries)
            some = ", ".join(dict.fromkeys(f"{c.word}: {c.before or '—'}→{c.after or '—'}" for c in p.changes[:40]))
            lines.append(f"{name}: 자동 발음 {len(p.changes)}개가 바뀝니다" + (f" ({some[:160]}{'…' if len(some) > 160 else ''})" if some else "") + f". 직접 정하거나 잠근 발음 {p.kept}개는 그대로입니다.")
        return "\n".join(lines) or "발음이 바뀔 가사가 아직 없습니다."

    def apply_dictionary(self, entries, common_entries=None) -> bool:
        """프로젝트 사전(과 공통 사전)을 바꾸고 메인 가사와 지금 성부의 자동 발음에 쓴다. 다른 성부는 '다시 계산…'에서 미리 보고 바꾼다."""
        st, entries, saved = self.doc.lyrics, tuple(entries), False
        if common_entries is not None and tuple(common_entries) != common.entries():
            try:
                common.save(common_entries)
                saved = True
            except (AmpError, OSError, ValueError) as e:
                self.w._show_status_error(f"공통 사전을 저장하지 못해 아무것도 바꾸지 않았습니다: {e}")
                return False
        if common_entries is None:
            new, n, kept = pronunciation.set_dictionary(st, entries, "발음 사전 수정", f"{len(entries)}개")
        else:
            p = pronunciation.plan(st, project=entries, common=common.entries(), action="발음 사전 수정")
            new, n, kept = p.state, len(p.changes), p.kept
        done = new is not st and self._push(new, "발음 사전 수정")
        voice, more = self._voice(), ""
        if voice is not None and not voice.lyrics.is_empty:
            p = pronunciation.plan(voice.lyrics, project=pronunciation.used(voice.lyrics.text, entries), common=common.entries(), action="발음 사전 수정")
            if p.state is not voice.lyrics:
                try:
                    done = voice.push_lyrics(p.state, "발음 사전 수정") or done
                    more = f" 지금 성부는 {len(p.changes)}개가 바뀌었습니다."
                except EditError as e:
                    more = f" 지금 성부에는 쓰지 못했습니다: {e}"
        if not done and not saved:
            return False
        self.w.statusBar().showMessage((f"공통 사전 {len(common.entries())}개를 저장했습니다. " if saved else "")
                                       + f"발음 사전 {len(entries)}개를 적용했습니다. 자동 발음 {n}개가 바뀌었고 직접 고친 발음 {kept}개는 그대로 두었습니다." + more, 8000)
        if getattr(self.w, "harmony", None) is not None:
            self.w.harmony.voice_text.refresh()
        return True

    def on_action(self, kind: str, ids: list) -> None:
        st = self.doc.lyrics
        ids = [i for i in ids if i in st.text.index]
        status = self.w.statusBar()
        if kind == "pron_dict_edit":
            self.edit_dictionary()
            return
        if kind == "pron_regen_all":
            new, n, kept = pronunciation.regenerate(st)
            if common.outdated(st):  # 공통 사전이 바뀌었으면 다시 만들 때 함께 쓴다 (v0.7.6)
                new = pronunciation.plan(st, common=common.entries(), action="발음 다시 생성").state
            self._push(new, "발음 다시 생성")
            status.showMessage(f"자동 발음 {n}개를 다시 만들었습니다. 직접 고치거나 확정한 발음 {kept}개는 그대로 두었습니다.", 8000)
            return
        if not ids:
            self.w._show_status_error("음절을 먼저 고르세요.")
            return
        try:
            if kind == "pron_to_dict":
                self._add_to_dictionary(st, ids[0])
            else:  # 화음 성부와 같은 코드
                SA.vocal_action(self.doc, self.groups, self._selected_notes(), kind, ids, self.w._show_status_error, status)
        except ValueError as e:
            self.w._show_status_error(str(e))
