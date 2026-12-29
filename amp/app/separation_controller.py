"""'음원 분리' 쪽의 동작 (v0.7.5): 실행·취소, 결과 고르기, 듣기, 슬롯과 편집 성부의 대응, 다시 채보와 비교·반영, WAV 내보내기.

- 분리 결과는 프로젝트의 analysis/harmony/separations에 바로 보관된다. 음표·가사·실행 취소 기록과는 따로다
- 슬롯(모델이 낸 번호) ↔ 편집 성부 ↔ 내보낼 파일의 대응은 mapping() 하나에서 나온다. 듣는 화면과 내보내기가 같은 값을 쓴다
- 다시 채보한 결과는 이어 둔 성부 하나에만, 사용자가 확인한 뒤 반영한다. 분리하지 못했을 때 합성 가이드로 대신하지 않는다
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime

import numpy as np
from PySide6.QtCore import QObject
from PySide6.QtWidgets import QDialog, QMessageBox

from amp.app.harmony_dialogs import VoiceApplyDialog
from amp.app.separation_listen import SeparationListen
from amp.app.widgets.harmony_panel import fill, fmt_time, row_data, set_warning
from amp.app.widgets.separation_page import KINDS, LISTEN, SeparationPage
from amp.core.errors import AmpError
from amp.engine.harmony import cautions as CA
from amp.engine.harmony import compare as CMP
from amp.engine.harmony import edits as E
from amp.engine.harmony import joins as J
from amp.engine.harmony import m0tet as M
from amp.engine.harmony import patches as P
from amp.engine.harmony import repair as RP
from amp.engine.harmony import revoice as RV
from amp.engine.harmony import separate as SP
from amp.engine.harmony import state as ST
from amp.engine.harmony import suspects as SU
from amp.engine.harmony import vespa as V
from amp.engine.harmony.analysis import check_region
from amp.export import separated_export as SX
from amp.project import separation_fix as SF
from amp.project import separation_store as SS

BINS = 600
LINEAR = "m0tet"  # 화음 분석 결과의 모델 id
PARTS = ("vespa_transcriber", "vespa_head")
FULL_SONG = ("분리하지 않은 원본을 넣으면 반주도 성부로 나뉘거나 성부에 섞입니다. 이 모델은 목소리만 있는 녹음(아카펠라)을 입력으로 만들어졌습니다. "
             "보컬을 먼저 분리하거나 아카펠라 음원을 쓰는 편이 맞습니다.")
VOCALS = "반주나 잔향이 남은 보컬은 성부 사이로 샐 수 있습니다. 좌우 채널은 합쳐서 처리하므로 결과는 모노입니다."


def envelope(y: np.ndarray, bins: int = BINS) -> tuple[np.ndarray, np.ndarray]:
    n = min(bins, len(y))
    edges = np.linspace(0, len(y), n + 1).astype(int)[:-1]
    return (np.minimum.reduceat(y, edges), np.maximum.reduceat(y, edges)) if n else (np.zeros(0), np.zeros(0))


class SeparationController(QObject):
    def __init__(self, ctl) -> None:
        super().__init__(ctl)
        self.ctl, self.w = ctl, ctl.w
        self.page = SeparationPage()
        self.listen = SeparationListen(self.w)
        self.items: list[SS.Separation] = []
        self.sep: SS.Separation | None = None
        self.slot = -1
        self.ready = False
        self.handle = None  # 돌고 있는 분리
        self.export_dlg = None
        self._folder = None
        self._original_ok = None
        self._waves: dict[str, dict[int, object]] = {}  # 결과 id → 슬롯 → 파형 요약 또는 오류 글
        self._f0: dict[str, object] = {}
        self._maps: dict[str, dict] = {}
        self._takes: dict[tuple[str, int], object] = {}
        self._fix_text = {}  # 원본 결과 id → 마지막 '경계 클릭 고치기'의 결과 글
        self._fixing = False
        self._busy = False
        self._connect()

    def _connect(self) -> None:
        p = self.page
        p.use_region.clicked.connect(self._use_region)
        p.use_loop.clicked.connect(self._use_loop)
        for s in (p.start, p.end):
            s.valueChanged.connect(self._show_size)
        p.show_quiet.toggled.connect(lambda _on: self.refresh())
        p.linear.toggled.connect(lambda _on: self._show_doubts())
        p.other.activated.connect(lambda _i: self.set_other(p.other.currentData() or ""))
        p.swap.toggled.connect(self.listen.set_swap)
        p.model_settings.clicked.connect(self.open_models)
        p.run.clicked.connect(self.run)
        p.cancel.clicked.connect(lambda: self.handle is not None and self.handle.cancel())
        p.results.activated.connect(lambda _i: self.select(p.results.currentData()))
        p.remove.clicked.connect(self.remove)
        p.fix.clicked.connect(self.fix)
        p.listen.currentIndexChanged.connect(lambda _i: self.listen.set_mode(p.listen.currentData()))
        p.level.toggled.connect(self.listen.set_match)
        p.loop.clicked.connect(lambda: self.sep and self.w.listening.set_region(self.sep.start, self.sep.end, enable=True, play=True))
        p.doubts.itemSelectionChanged.connect(self._go_doubt)
        p.loop_doubt.clicked.connect(self.loop_doubt)
        p.revoice.clicked.connect(self.revoice)
        p.apply.clicked.connect(self.apply)
        p.compare_roll.clicked.connect(self.compare_roll)
        p.export.clicked.connect(lambda: self.export())
        self.listen.changed.connect(self._on_listen)

    # --- 읽기 ------------------------------------------------------------------------------

    @property
    def region(self) -> ST.HarmonyRegion | None:
        """지금 화음 구간이 고른 분리 결과와 시간이 겹치면 그 구간."""
        r, s = self.ctl.current(), self.sep
        return r if r is not None and s is not None and min(r.end, s.end) - max(r.start, s.start) > 0.03 else None

    def f0(self, s: SS.Separation):
        """분리에 쓴 모델의 내부 F0 (RegionResult). 읽지 못하면 None."""
        if s.sid not in self._f0:
            try:
                self._f0[s.sid] = s.result()
            except (OSError, ValueError, KeyError, AmpError):
                self._f0[s.sid] = None
        return self._f0[s.sid]

    def f0_voice(self, slot: int):
        r = self.f0(self.sep) if self.sep is not None else None
        vid = next((x["voice_id"] for x in (r.meta.get("slots") or ()) if x["slot"] == slot), "") if r is not None else ""
        return r.voice(vid) if vid else None

    def take(self, slot: int):
        """이 슬롯을 다시 채보해 둔 결과."""
        if self.sep is None:
            return None
        k = (self.sep.sid, slot)
        if k not in self._takes:
            self._takes[k] = SS.load_take(self.sep, slot)
        return self._takes[k]

    def pair_with(self, other: SS.Separation) -> dict[int, int]:
        """{지금 결과의 슬롯: 다른 결과에서 같은 음으로 겹치는 슬롯}. 모델 내부 F0로 맞춘다."""
        if self.sep is not None and other.folder == self.sep.folder:  # 원본과 그 보정본. 슬롯이 그대로다
            return {i: i for i in range(len(other.slots))}
        r = self.f0(self.sep) if self.sep is not None else None
        if r is None or self.f0(other) is None:
            return {}
        of = {x["voice_id"]: x["slot"] for x in r.meta.get("slots") or () if x["voice_id"]}
        return {of[v]: k for k, v in SP.suggest(other, [(v.voice_id, r.start_frame, np.asarray(v.f0_hz, float)) for v in r.voices]).items()}

    def linear_review(self) -> list[dict] | None:
        """저장해 둔 M0TET linear 결과와 다른 자리. linear 결과가 없으면 None. 여기서 모델을 돌리지 않고, 어느 쪽이 맞는지도 정하지 않는다."""
        r, res = self.region, self.f0(self.sep) if self.sep is not None else None
        got = [x for x in (r.results if r is not None else ()) if (x.meta.get("model") or {}).get("id") == LINEAR] if res is not None else []
        if not got:
            return None
        try:
            return CMP.compare(CMP.side_of_result(res, "성부 분리"), CMP.side_of_result(got[-1], "M0TET linear"))["review"]
        except ValueError:  # 시간이 겹치지 않는다
            return None

    def _params(self):
        return self.w.inspector.analysis.settings().note_params()

    # --- 대응 ------------------------------------------------------------------------------

    def _map(self) -> dict | None:
        return self.map_of(self.sep, self.region) if self.region is not None else None

    def map_of(self, s: SS.Separation, r: ST.HarmonyRegion) -> dict:
        """분리 결과 s와 구간 r의 대응. 고른 결과가 아니어도 된다 (v0.7.6: 성부 가사가 함께 쓴다)."""
        maps = self._maps.get(s.folder.name)  # 보정본은 원본과 대응을 함께 쓴다
        if maps is None:
            maps = self._maps[s.folder.name] = SS.read_map(s)
        m = maps.get(r.region_id)
        if m is None or (m["auto"] and any(r.index(v) < 0 for v in m["voices"].values())):  # 처음 보거나, 자동으로 이은 성부가 없어졌다
            f = r.matrix()
            m = {"voices": SP.suggest(s, [(v.voice_id, r.start_frame, f[i]) for i, v in enumerate(r.voices)]) if self.f0(s) is not None else {}, "auto": True}
            self._store_map(s, r.region_id, m)
        return m

    def linked(self, s: SS.Separation, rid: str, slot: int, vid: str) -> bool:
        """슬롯과 성부가 아직 이어져 있는가. 읽기만 하므로 작업 스레드에서 물어도 된다 (v0.8.5)."""
        m = (self._maps.get(s.folder.name) or {}).get(rid)
        return m is None or m["voices"].get(slot) == vid

    def _store_map(self, s: SS.Separation, rid: str, m: dict) -> None:
        self._maps.setdefault(s.folder.name, {})[rid] = m
        try:
            SS.write_map(s, rid, m["voices"], m["auto"])
        except AmpError as e:
            self.ctl.error(f"슬롯과 성부의 대응을 저장하지 못했습니다: {e}")

    def mapping(self) -> dict[int, str]:
        """{슬롯: 편집 성부 id}. 지금 구간에 있는 성부만."""
        m, r = self._map(), self.region
        return {s: v for s, v in m["voices"].items() if r.index(v) >= 0} if m else {}

    def set_mapping(self, slot: int, vid: str) -> None:
        r = self.region
        if r is None:
            return
        voices = {s: v for s, v in self.mapping().items() if s != slot and v != vid}  # 한 성부에는 슬롯 하나만
        if vid:
            voices[slot] = vid
        self._store_map(self.sep, r.region_id, {"voices": voices, "auto": False})
        self.refresh()
        self.ctl.fill_sides()
        if self.export_dlg is not None:
            self.export_dlg.reload()

    def export_items(self) -> list[SX.Item]:
        """슬롯마다 내보낼 파일. 화면의 대응과 같은 값에서 만든다."""
        r = self.region
        return SX.items(self.sep.slots, [(v.voice_id, v.name) for v in r.voices] if r is not None else [], self.mapping(), isinstance(self.sep, SF.Fixed)) if self.sep is not None else []

    # --- 고르기·보이기 -----------------------------------------------------------------------

    def reload(self, keep: str = "") -> None:
        """보관한 결과 목록을 폴더에서 다시 읽는다."""
        folder = self.w.session.folder
        if folder is not self._folder:
            self._forget()
            self._folder = folder
        warnings: list[str] = []
        self.items = []
        for s in SS.listing(folder.paths.harmony, warnings) if folder is not None else ():
            self.items.append(s)
            if SF.exists(s):
                try:
                    self.items.append(SF.load(s))
                except AmpError as e:
                    self._fix_text[s.sid] = str(e)
                    warnings.append(str(e))
        for x in warnings:
            self.ctl.message(x)
        self.sep = next((s for s in self.items if s.sid == keep), None)
        if self.sep is None and keep.endswith(SF.TAG):  # 고른 보정본이 없어졌다. 원본을 고르되 알린다
            self.sep = next((s for s in self.items if s.sid + SF.TAG == keep), None)
            self.page.status.setText("고른 경계 보정본을 읽지 못해 원본 분리 결과로 바꿨습니다. 지금 듣고 내보내는 소리는 고치지 않은 원본입니다.")
        self.refresh()
        self.ctl.fill_sides()

    def _forget(self) -> None:
        self._waves, self._f0, self._maps, self._takes = {}, {}, {}, {}
        self.items, self.sep, self.slot = [], None, -1
        self._fix_text, self._fixing = {}, False

    def project_closed(self) -> None:
        """다른 프로젝트를 연 뒤에 온다. 이때 session.folder와 화음 상태는 이미 새 프로젝트 것이다."""
        if self.export_dlg is not None:
            self.export_dlg.reject()
        self.listen.clear()
        self._forget()
        self.handle = None
        self.page.status.setText("")
        self.page.revoice_status.setText("")
        self.page.set_span(0.0, 0.0)
        self.reload()

    def select(self, sid: str) -> None:
        s = next((x for x in self.items if x.sid == sid), None)
        if s is not None and s is not self.sep:
            self.sep, self.slot = s, -1
            self.page.revoice_status.setText("")
            self.refresh()
            self.ctl.fill_sides()

    def select_slot(self, slot: int) -> None:
        if slot != self.slot:
            self.slot = slot
            self.page.revoice_status.setText("")
            self.refresh()
            self.ctl.fill_sides()

    def refresh(self) -> None:
        """화면을 지금 상태에 맞춘다. 폴더가 바뀌었으면 목록부터 다시 읽는다."""
        if self.w.session.folder is not self._folder:
            self.reload()
            return
        p, r = self.page, self.ctl.current()
        near = lambda s: r is not None and min(r.end, s.end) - max(r.start, s.start) > 0.03  # noqa: E731
        items = sorted(self.items, key=lambda s: not near(s))
        if self.sep is None and items:
            self.sep = items[0]
        s = self.sep
        p.results.blockSignals(True)
        p.results.clear()
        for x in items:
            p.results.addItem(self._label(x), x.sid)
        if not items:
            p.results.addItem("분리한 결과가 없습니다")
        p.results.setCurrentIndex(max(0, p.results.findData(s.sid if s else "")))
        p.results.blockSignals(False)
        slots = [i for i, x in enumerate(s.slots) if x["sounding"] or (p.show_quiet.isChecked() and x["peak"] > 0)] if s is not None else []
        if self.slot not in slots:
            self.slot = slots[0] if slots else -1
        self.listen.set_source(s)
        self._fill_other(items)
        for row in p.set_slots(slots):
            row.chosen.connect(self.select_slot)
            row.mapped.connect(self.set_mapping)
            row.mixed.connect(self.listen.set_mix)
            row.exportRequested.connect(lambda i: self.export([i]))
            row.wave.seekRequested.connect(self.w.seek)
        for b in (p.result_box, p.listen_box, p.doubt_box):
            b.setEnabled(s is not None)
        p.revoice_box.setEnabled(self.slot >= 0)
        if s is not None and s.sid not in self._waves:
            self._read_waves(s)
        self._show_info()
        self.refresh_rows()
        self._show_doubts()
        self._show_source()
        self._show_compare()
        self._sync_buttons()

    def _label(self, s: SS.Separation) -> str:
        n = sum(x["sounding"] for x in s.slots)
        try:
            at = datetime.fromisoformat(s.meta["created"]).astimezone().strftime("%m-%d %H:%M")
        except (KeyError, ValueError):
            at = "?"
        way = " · 겹쳐 잇기" if SP.method_of(s) == J.OVERLAP else ""
        first = "경계 보정본 · " if isinstance(s, SF.Fixed) else ""  # 상자가 좁으면 뒤가 잘린다. 원본과 헷갈리지 않게 앞에 적는다
        return f"{first}{fmt_time(s.start)}~{fmt_time(s.end)} · 소리가 있는 슬롯 {n}개{way} · {s.meta['input'].get('label', '?')} · {at}"

    def _show_info(self) -> None:
        p, s = self.page, self.sep
        if s is None:
            p.info.setText("")
            p.quiet.setText("")
            p.map_state.setText("")
            set_warning(p.stale, "")
            p.show_quiet.setVisible(False)
            p.fix_box.setVisible(False)
            return
        t, res = s.meta.get("timing") or {}, s.meta.get("resources") or {}
        lines = [f"{s.start:.2f}~{s.end:.2f}초 · {s.sample_rate}Hz 모노 · {s.frames}샘플 · 장치 {str(s.meta.get('device', '?')).upper()}"
                 + (f" · {t['total_s']:.1f}초 걸림" if t.get("total_s") is not None else "") + (f" · 최대 RAM {res['peak_rss_mb']:.0f}MB" if res.get("peak_rss_mb") else ""),
                 f"잔차 {s.meta['residual_db']:.1f}dB (분리에 쓴 보컬에서 다섯 슬롯의 합을 뺀 값. 반주나 빠진 성부를 뜻하지 않고, 작다고 잘 나뉜 것도 아닙니다)", V.LICENSE_NOTE]
        joins = s.meta.get("joins") or []
        if isinstance(s, SF.Fixed):
            lines.insert(1, f"경계 보정본 (실험): 원본에서 튀던 자리 {len(s.patches)}개만 다시 썼습니다. 고친 자리는 경계 앞뒤 {RP.SETTING.reach / V.RATE * 1000:.0f}ms 안이고 나머지 소리는 원본과 같습니다")
        elif joins:
            lines.insert(1, f"30초 경계 {len(joins)}곳을 " + ("겹쳐 이었습니다 (평가 도구의 방식. 공식 구현의 출력과 다릅니다)" if SP.method_of(s) == J.OVERLAP else "공식 방식대로 그대로 이어 붙였습니다. 이은 자리에서 딱 소리가 날 수 있습니다"))
        p.info.setText("\n".join(lines))
        quiet = [f"{x['slot'] + 1}번 ({x['reason'] or '소리 없음'})" for x in s.slots if not x["sounding"]]
        p.quiet.setText("소리가 거의 없어 숨긴 슬롯: " + ", ".join(quiet) + ". 파형은 그대로 있습니다" if quiet else "")
        p.show_quiet.setVisible(any(not x["sounding"] and x["peak"] > 0 for x in s.slots))
        self._show_fix()
        src, inp = self.w.session.pitch_source(), s.meta["input"]
        old = src is not None and (inp.get("kind"), inp.get("id")) != (src["kind"], src["input_id"])
        set_warning(p.stale, f"지금 고른 소리({src['label']})가 아니라 '{inp.get('label', '?')}'에서 분리한 결과입니다. 듣기와 내보내기는 그대로 됩니다." if old else "")
        r, m = self.region, self._map()
        p.map_state.setText("지금 화음 구간과 겹치지 않아 편집 성부와 이어 두지 않았습니다. 듣기와 내보내기는 됩니다." if r is None else
                            "슬롯 → 편집 성부: " + ("음높이가 겹치는 시간으로 자동 제안했습니다. 들어 보고 틀리면 바꾸세요." if m["auto"] else "직접 정한 대응입니다.")
                            + " 음표를 교환하거나 대응을 바꿔도 저장된 분리 파형은 그대로입니다.")

    # --- 경계 클릭 고치기 -----------------------------------------------------------------------

    def _show_fix(self) -> None:
        """30초 경계가 있는 원본에만 단추를 보인다. 보정본을 고르면 무엇을 고치고 무엇을 남겼는지 적는다."""
        p, s = self.page, self.sep
        fixed = isinstance(s, SF.Fixed)
        p.fix_box.setVisible(fixed or not RP.can(s))
        p.fix.setVisible(not fixed)
        p.fix.setEnabled(not self._fixing and not self._busy)
        p.fix_state.setText(self._fix_report(s.fix["log"]) if fixed else self._fix_text.get(s.sid, "경계 보정본이 있습니다. 위의 목록에서 고르면 듣고 내보낼 수 있습니다." if any(x.sid == s.sid + SF.TAG for x in self.items) else ""))

    @staticmethod
    def _fix_report(rows: list[dict]) -> str:
        return "\n".join(f"{fmt_time(x['t'])} 슬롯 {x['slot'] + 1}: {P.STATES[x['state']]}" + (f". {x['why']}" if x["why"] else "") for x in rows)

    def fix(self) -> None:
        s, w = self.sep, self.w
        if s is None or self._fixing or RP.can(s):
            return
        folder, p = w.session.folder, self.page
        self._fixing = True
        p.fix.setEnabled(False)
        p.remove.setEnabled(False)
        p.fix_state.setText("경계를 확인하는 중…")
        h = w.runner.submit("경계 클릭 고치기", lambda progress, token: RP.run(s, progress, token, lambda: w.session.folder is folder))

        def ended(text: str, got=None) -> None:
            if w.session.folder is not folder:
                return
            self._fixing = False
            self._fix_text[s.sid] = text
            if got is not None:
                self._waves.pop(s.sid + SF.TAG, None)
                self._takes = {k: v for k, v in self._takes.items() if k[0] != s.sid + SF.TAG}
                self.listen.forget(s.sid + SF.TAG)
                now = self.sep.sid if self.sep is not None else ""
                self.reload(now)
                if now == s.sid:  # 그사이 다른 결과를 고르지 않았다. 원본을 고른 채로 두고 B에 보정본을 건다
                    self.set_other(got.sid)
            self.refresh()

        def done(out) -> None:
            ended(out.text() + (" 원본은 그대로 있습니다. 'B 듣기'로 같은 자리에서 견줘 보고, 쓰려면 위의 목록에서 '경계 보정본'을 고르세요." if out.fixed is not None else "")
                  + ("\n" + self._fix_report(out.log) if out.log else ""), out.fixed)

        h.finished.connect(done)
        h.failed.connect(lambda msg, _d: ended(f"고치지 못했습니다: {msg}\n원본 분리 결과는 그대로입니다."))
        h.cancelled.connect(lambda: ended("취소했습니다. 원본 분리 결과는 그대로입니다."))

    def refresh_rows(self) -> None:
        """슬롯 줄의 이름·색·상태. 음표를 고칠 때마다 '음표만 교환됨'도 다시 본다."""
        s, r = self.sep, self.region
        if s is None:
            return
        of, waves = self.mapping(), self._waves.get(s.sid) or {}
        voices = [(v.voice_id, v.name) for v in r.voices] if r is not None else []
        res = self.f0(s)
        doubt = SU.find(s.slots, res, s.end - s.start)
        for i, row in self.page.rows.items():
            x, vid = s.slots[i], of.get(i, "")
            color = r.color(vid) if vid else "#8A8494"
            spans = [(d["start"], d["end"]) for d in s.meta["doubts"] if i in d["slots"] or d["kind"] == "join"]  # 이음매는 모든 슬롯에 있다
            bad = waves.get(i) if isinstance(waves.get(i), str) else ""
            state = s.file_state(i)
            info = f"활성 {x['voiced_s']:.1f}초 · 의심 {len(spans)}곳 · 파일 {SS.FILE_LABELS[SS.CHANGED if bad and state == SS.OK else state]}"
            n = RV.moved_only(r, vid, s.start, s.end, self.f0_voice(i), res.start_frame if res is not None else 0) if vid else 0
            swapped = f"음표만 교환됨: 다른 성부에서 온 음표 {n}개. 분리 WAV의 소리는 바뀌지 않았습니다." if n else ""
            row.set_state(voices, vid, color, info, swapped, i == self.slot, f"숨긴 이유: {x['reason'] or '소리 없음'}. 약한 성부일 수도 있으니 들어 보세요." if not x["sounding"] else
                          "진짜 성부인지 들어 보세요. " + ". ".join(doubt[i]) + "." if i in doubt else "")
            row.set_mix(self.listen.state(i))
            row.wave.set_wave(waves.get(i) if not bad else ((), ()), s.start, s.end, spans, color)

    def notes_changed(self) -> None:
        """작업본의 음표를 고친 뒤. 비교표와 '음표만 교환됨' 표시만 다시 만든다."""
        if self.sep is not None:
            self.refresh_rows()
            self._show_compare()
            self._sync_buttons()
            if self.export_dlg is not None:
                self.export_dlg.reload()

    def _read_waves(self, s: SS.Separation) -> None:
        self._waves[s.sid] = {}
        slots = [i for i, x in enumerate(s.slots) if x["sounding"] or x["peak"] > 0]

        def job(_p, token):
            out = {}
            for i in slots:
                token.raise_if_cancelled()
                try:
                    out[i] = envelope(s.read(i))
                except AmpError as e:  # 파일 하나가 없거나 깨져도 나머지는 보여 준다
                    out[i] = str(e)
            return out

        def done(out) -> None:
            if s.sid in self._waves and any(x.sid == s.sid for x in self.items):  # 읽는 동안 목록을 다시 읽었으면 같은 결과라도 객체는 다르다
                self._waves[s.sid] = out
                if self.sep is not None and self.sep.sid == s.sid:
                    self.refresh_rows()
                    self._sync_buttons()

        self.w.runner.submit("분리 파형 읽기", job).finished.connect(done)

    def set_playhead(self, t: float) -> None:
        if self.page.isVisible():
            for row in self.page.rows.values():
                row.wave.set_playhead(t)

    # --- 입력·모델 상태 ------------------------------------------------------------------------

    def _use_region(self) -> None:
        r = self.ctl.current()
        self.page.set_span(r.start, r.end) if r is not None else self.ctl.error("화음 구간이 없습니다. 시작과 끝을 직접 적거나 반복 구간을 쓰세요.")

    def _use_loop(self) -> None:
        r = self.w.player.loop_region
        self.page.set_span(*r) if r is not None else self.ctl.error("반복 구간이 없습니다. 파형에서 끌어 구간을 정하세요.")

    def _show_size(self, *_a) -> None:
        a, b = self.page.span()
        audio = self.w.session.audio
        self.page.size.setText(f"약 {SP.size_bytes(b - a, audio.sample_rate) / 1e6:.0f}MB (다섯 슬롯과 분리에 쓴 보컬, 32비트 WAV)" if audio is not None and b > a else "—")
        self.page.form.setRowVisible(self.page.join_hint, b - a > M.CHUNK_S)

    # --- 두 결과 번갈아 듣기 --------------------------------------------------------------------

    def _fill_other(self, items) -> None:
        p, s, now = self.page, self.sep, self.listen.other
        same = [x for x in items if s is not None and x.sid != s.sid and min(x.end, s.end) - max(x.start, s.start) > 0.03]
        p.other.blockSignals(True)
        p.other.clear()
        p.other.addItem("고르지 않음" if same else "같은 시간의 다른 결과가 없습니다", "")
        for x in same:
            p.other.addItem(self._label(x), x.sid)
        k = p.other.findData(now.sid if now is not None else "")
        p.other.setCurrentIndex(max(0, k))
        p.other.blockSignals(False)
        p.other.setEnabled(bool(same))
        if now is not None and k < 0:
            self.set_other("")
        else:
            self._sync_swap()

    def set_other(self, sid: str) -> None:
        other = next((x for x in self.items if x.sid == sid), None) if sid else None
        self.listen.set_other(other, self.pair_with(other) if other is not None else {})
        p = self.page
        p.other.blockSignals(True)
        p.other.setCurrentIndex(max(0, p.other.findData(sid)))
        p.other.blockSignals(False)
        self._sync_swap()

    def _sync_swap(self) -> None:
        b = self.page.swap
        on = self.listen.other is not None
        b.setEnabled(on)
        if not on and b.isChecked():
            b.setChecked(False)

    def _show_source(self) -> None:
        p, src = self.page, self.w.session.pitch_source()
        if p.span() == (0.0, 0.0) and self.ctl.current() is not None:
            p.set_span(self.ctl.current().start, self.ctl.current().end)
        p.source.setText(f"입력: {src['label']}. {VOCALS}" if src else "프로젝트를 먼저 여세요.")
        set_warning(p.source_warning, FULL_SONG if src is not None and src["kind"] == CA.ORIGINAL else "")
        self._show_size()

    def refresh_models(self) -> None:
        """두 부분이 다 있어야 실행한다. 폴더의 파일 이름·크기·머리말만 본다."""
        st = [self.w.session.model_status(m) for m in PARTS]
        self.ready = all(x is not None and x.usable for x in st)
        if self.ready:
            text = "실행할 수 있음. 채보기(PQ-STFT)와 분리 헤드를 모두 찾았습니다. 가중치는 비상업용(CC BY-NC 4.0)입니다."
        else:
            text = "미연결\n" + "\n".join(f"{x.name}: {x.reason}" for x in st if x is not None and not x.usable)
            linear = self.w.session.model_status("m0tet")
            if linear is not None and linear.usable:
                text += "\n설치된 M0TET linear는 화음 분석에 계속 쓸 수 있지만 성부 분리에는 쓰지 않습니다."
        self.page.model_state.setText(text)
        self._sync_buttons()

    def open_models(self) -> None:
        self.w.show_model_manager(next((m for m in PARTS if not getattr(self.w.session.model_status(m), "usable", False)), PARTS[0]))
        self.refresh_models()

    def update_actions(self, has_audio: bool, is_open: bool, busy: bool) -> None:
        self._busy = busy
        self._sync_buttons(has_audio and is_open)

    def _sync_buttons(self, is_open: bool | None = None) -> None:
        p, s = self.page, self.sep
        if is_open is None:
            is_open = self.w.session.folder is not None and self.w.session.audio is not None
        p.run.setEnabled(is_open and self.ready and not self._busy)
        p.run.setToolTip("고른 구간을 성부별 파형으로 나눠 프로젝트에 보관합니다. 음표·가사·기존 보컬 파일은 바꾸지 않습니다" if self.ready else "모델 두 부분을 모두 연결해야 실행할 수 있습니다")
        p.cancel.setEnabled(self.handle is not None)
        bad = isinstance((self._waves.get(s.sid) or {}).get(self.slot), str) if s is not None else True
        p.revoice.setEnabled(s is not None and self.slot >= 0 and not bad and not self._busy)
        got = self.take(self.slot) if self.slot >= 0 else None
        p.apply.setEnabled(got is not None and bool(self.mapping().get(self.slot)))
        p.compare_roll.setEnabled(bool(self.mapping().get(self.slot)) and (got is not None or self.f0_voice(self.slot) is not None))
        p.export.setEnabled(s is not None)
        p.remove.setEnabled(s is not None and not self._busy and not self._fixing)
        p.fix.setEnabled(s is not None and not self._busy and not self._fixing)
        p.loop_doubt.setEnabled(row_data(p.doubts) is not None)

    # --- 실행 ------------------------------------------------------------------------------

    def _confirm_original(self) -> bool:
        src = self.w.session.pitch_source()
        if src is None or src["kind"] != CA.ORIGINAL or self._original_ok is self.w.session.folder:
            return True
        ans = QMessageBox.question(self.w, "원본 음원으로 성부 분리", FULL_SONG + "\n\n그래도 원본 음원으로 분리할까요?",
                                   QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
        if ans == QMessageBox.StandardButton.Yes:
            self._original_ok = self.w.session.folder
        return ans == QMessageBox.StandardButton.Yes

    def run(self) -> None:
        w, p = self.w, self.page
        if w.session.audio is None or w.session.folder is None:
            self.ctl.error("프로젝트와 오디오를 먼저 여세요.")
            return
        if w.session.busy:
            self.ctl.error("다른 분석이 끝난 뒤에 실행하세요.")
            return
        try:
            a, b = check_region(*p.span(), float(w.session.audio.duration))
        except ValueError as e:
            p.status.setText(str(e))
            self.ctl.error(str(e))
            return
        if not self.ready:
            p.status.setText("모델이 연결되지 않아 실행하지 않았습니다. '모델 설정 열기'에서 두 폴더를 정하세요.")
            return
        if not self._confirm_original():
            p.status.setText("분리하지 않았습니다.")
            return
        project, r = w.doc.project, self.ctl.current()
        rid = r.region_id if r is not None and min(r.end, b) - max(r.start, a) > 0.03 else ""

        def wanted() -> bool:  # 작업 스레드에서 부른다. 구간은 불변 객체라 읽기만 한다
            st = project.harmony
            return w.doc.project is project and (not rid or (st is not None and st.region(rid) is not None))

        h = w.session.run_separation(a, b, p.device.currentData(), p.force.isChecked(), rid, wanted)
        if h is None:
            return
        self.handle, folder = h, w.session.folder
        p.status.setText(f"{a:.2f}~{b:.2f}초를 분리하는 중…")
        h.progress.connect(lambda f, m: self.handle is h and p.status.setText(f"{m} ({f * 100:.0f}%)"))
        h.finished.connect(lambda s: self._on_done(s, folder))
        h.failed.connect(lambda msg, _d: w.session.folder is folder and self._on_failed(msg, h.error_code))
        h.cancelled.connect(lambda: w.session.folder is folder and p.status.setText("분리를 취소했습니다. 만들던 파일은 지웠고, 전에 보관한 결과와 음표는 그대로입니다."))
        h.ended.connect(lambda: self._ended(h))
        self._sync_buttons()

    def _ended(self, h) -> None:
        if self.handle is h:
            self.handle = None
        self._sync_buttons()

    def _on_done(self, s: SS.Separation, folder) -> None:
        if self.w.session.folder is not folder:  # 분리하는 동안 다른 프로젝트를 열었다. 결과는 원래 프로젝트에 있다
            return
        old = any(x.sid == s.sid for x in self.items)
        self.slot = -1
        self.reload(s.sid)
        n = sum(x["sounding"] for x in s.slots)
        self.page.status.setText(("같은 조건으로 보관해 둔 결과를 다시 씁니다." if old else "분리해서 프로젝트에 보관했습니다.")
                                 + (f" 소리가 있는 슬롯 {n}개. 들어 보고 확인하세요." if n else " 소리가 있는 슬롯이 없습니다."))

    def _on_failed(self, msg: str, code: str = "") -> None:
        p = self.page
        p.status.setText(f"분리하지 못했습니다: {msg}\n전에 보관한 결과와 음표는 그대로입니다. 합성 가이드로 대신하지 않습니다.")
        box = self.failed_box = QMessageBox(QMessageBox.Icon.Warning, "성부 음원 분리", "성부 음원을 분리하지 못했습니다. 기존 결과는 그대로 남아 있습니다.", parent=self.w)
        box.setInformativeText(msg)
        cpu = box.addButton("CPU로 다시 분리", QMessageBox.ButtonRole.ActionRole) if code in ("oom_gpu", "no_cuda", "device_unsupported") else None
        models = box.addButton("모델 설정 열기", QMessageBox.ButtonRole.ActionRole) if code.startswith("vespa") else None
        box.setEscapeButton(box.addButton("닫기", QMessageBox.ButtonRole.RejectRole))

        def done(_r) -> None:
            if cpu is not None and box.clickedButton() is cpu:
                p.device.setCurrentIndex(p.device.findData("cpu"))
                self.run()
            elif models is not None and box.clickedButton() is models:
                self.open_models()

        box.finished.connect(done)
        box.open()

    def remove(self) -> None:
        s = self.sep
        if s is None:
            return
        if isinstance(s, SF.Fixed):
            self._remove_fix(s)
            return
        also = "경계 보정본, " if SF.exists(s) else ""
        ans = QMessageBox.question(self.w, "분리 결과 지우기", f"{fmt_time(s.start)}~{fmt_time(s.end)}의 분리 결과를 프로젝트에서 지웁니다. {also}성부 파형과 이 파형을 다시 채보한 결과도 함께 지워지며 "
                                   "되돌릴 수 없습니다.\n\n원본·보컬·작업본의 음표와 이미 내보낸 WAV는 지우지 않습니다. 계속할까요?",
                                   QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
        if ans != QMessageBox.StandardButton.Yes:
            return
        try:
            SS.remove(s)
        except AmpError as e:
            self.ctl.error(str(e))
            return
        self.sep, self.slot = None, -1
        self.reload()
        self.page.status.setText("분리 결과를 지웠습니다.")

    def _remove_fix(self, s: SF.Fixed) -> None:
        ans = QMessageBox.question(self.w, "경계 보정본 지우기", "경계 보정본과 이것을 다시 채보한 결과만 지웁니다. 원본 분리 결과와 작업본의 음표, 이미 내보낸 WAV는 그대로입니다. 계속할까요?",
                                   QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
        if ans != QMessageBox.StandardButton.Yes:
            return
        try:
            SF.remove(s.base)
        except AmpError as e:
            self.ctl.error(str(e))
            return
        self.listen.forget(s.sid)
        self._waves.pop(s.sid, None)
        self._takes = {k: v for k, v in self._takes.items() if k[0] != s.sid}
        self._fix_text.pop(s.base.sid, None)
        self.sep = None
        self.reload(s.base.sid)
        self.page.status.setText("경계 보정본을 지웠습니다. 원본 분리 결과를 골랐습니다.")

    # --- 듣기·의심 구간 ------------------------------------------------------------------------

    def _on_listen(self, text: str) -> None:
        p = self.page
        p.listen_status.setText(text)
        if p.listen.currentData() != self.listen.mode:  # 읽지 못해 꺼졌거나 프로젝트를 닫았다
            p.listen.blockSignals(True)
            p.listen.setCurrentIndex(list(LISTEN).index(self.listen.mode))
            p.listen.blockSignals(False)

    def _show_doubts(self) -> None:
        t, s = self.page.doubts, self.sep
        rows = list(s.meta["doubts"]) if s is not None else []
        other = self.linear_review() if s is not None else None
        c = self.page.linear
        c.setEnabled(other is not None)
        c.setText(f"M0TET linear와 다른 자리도 보기 ({len(other)}곳)" if other is not None else "M0TET linear와 다른 자리도 보기")
        c.setToolTip("분리에 쓴 채보기와 M0TET linear가 다르게 본 자리입니다. 어느 쪽도 정답이 아닙니다" if other is not None else
                     "이 화음 구간을 '화음 분석'에서 M0TET linear로 분석해 두면 견줄 수 있습니다. 자동으로 실행하지 않습니다")
        if other and c.isChecked():
            rows = sorted(rows + [{"kind": "model", "start": x["start"], "end": x["end"], "slots": [], "text": f"{CMP.GROUP_LABELS[x['group']]}: {x['voices']}. {x['text']}"} for x in other],
                          key=lambda d: d["start"])
        fill(t, [(fmt_time(d["start"]), KINDS.get(d["kind"], d["kind"]), ", ".join(str(i + 1) for i in d["slots"]) or ("모두" if d["kind"] == "join" else "—"), d["text"]) for d in rows],
             [(d["start"], d["end"]) for d in rows])

    def _go_doubt(self) -> None:
        x = row_data(self.page.doubts)
        self.page.loop_doubt.setEnabled(x is not None)
        if x is not None:
            self.ctl._go(*x)

    def loop_doubt(self) -> None:
        x = row_data(self.page.doubts)
        if x is not None and self.sep is not None:
            a, b = max(self.sep.start, x[0] - 1.0), min(self.sep.end, x[1] + 1.0)
            self.w.listening.set_region(a, b, enable=True, play=True)

    # --- 다시 채보 ----------------------------------------------------------------------------

    def revoice(self) -> None:
        s, i, p, w = self.sep, self.slot, self.page, self.w
        if s is None or i < 0:
            return
        h = w.session.run_revoice(s, i, self._params())
        if h is None:
            self.ctl.error("다른 분석이 끝난 뒤에 실행하세요.")
            return
        p.revoice_status.setText(f"슬롯 {i + 1}의 분리 파형을 채보하는 중…")

        def done(res) -> None:
            if s not in self.items:
                return
            self._takes[(s.sid, i)] = res
            if self.sep is s and self.slot == i:
                p.revoice_status.setText(f"음표 {len(res.voices[0].notes)}개를 찾아 분리 결과와 함께 따로 보관했습니다. 작업본은 바꾸지 않았습니다.")
                self._show_compare()
                self._sync_buttons()
                self.ctl.fill_sides()

        h.finished.connect(done)
        h.failed.connect(lambda msg, _d: p.revoice_status.setText(f"다시 채보하지 못했습니다: {msg}\n작업본은 그대로입니다."))
        h.cancelled.connect(lambda: p.revoice_status.setText("다시 채보하기를 취소했습니다. 작업본은 그대로입니다."))

    def _show_compare(self) -> None:
        """작업본 · 모델 내부 F0 · 분리 파형 재분석을 같은 시간에서 나란히."""
        t, s, i, r = self.page.compare, self.sep, self.slot, self.region
        if s is None or i < 0:
            fill(t, [])
            return
        g0, n = int(np.ceil(s.start * 100 - 1e-6)), int(np.floor(s.end * 100 + 1e-6)) - int(np.ceil(s.start * 100 - 1e-6)) + 1
        vid, res, got, fv = self.mapping().get(i, ""), self.f0(s), self.take(i), self.f0_voice(i)
        sides = []
        if r is not None and vid:
            k = r.index(vid)
            sides.append(RV.describe(f"작업본 · {r.voices[k].name}", r.start_frame, r.matrix()[k], r.used_notes(r.voices[k]), g0, n))
        base = sides[0] if sides else None
        if fv is not None:
            sides.append(RV.describe(RV.F0_NAME, res.start_frame, fv.f0_hz, fv.notes, g0, n))
        if got is not None:
            sides.append(RV.describe(RV.MODEL_NAME, got.start_frame, got.voices[0].f0_hz, got.voices[0].notes, g0, n))
        rows = []
        for x in sides:
            c = RV.agree(base, x) if base is not None and x is not base else None
            rows.append((x["name"], x["count"], f"{x['voiced_s']:.1f}초", f"{c['same_notes']}개" if c else "—", f"{c['same_pitch'] * 100:.0f}%" if c and c["same_pitch"] is not None else "—"))
        if base is None:
            rows.insert(0, ("작업본 · 이어 둔 성부 없음", "—", "—", "—", "—"))
        if got is None:
            rows.append((RV.MODEL_NAME + " · 아직 안 함", "—", "—", "—", "—"))
        elif got.meta["versions_code"].get("params") != RV.params_key(self._params())["params"]:
            self.page.revoice_status.setText("지금 음표 검출 설정과 다른 설정으로 채보해 둔 결과입니다. 필요하면 다시 채보하세요.")
        fill(t, rows)

    def target_of(self, region: ST.HarmonyRegion, result) -> str:
        """성부 하나를 다시 채보한 결과를 반영할 성부: 이미 받아들인 성부, 없으면 이 슬롯과 이어 둔 성부."""
        v = next((v for v in region.voices if any(r == result.result_id for r, _v in v.sources)), None)
        if v is not None:
            return v.voice_id
        x = result.meta.get("separation")
        return self.mapping().get(x["slot"], "") if isinstance(x, dict) and self.sep is not None and self.sep.sid == x.get("id") else ""

    def apply(self) -> None:
        r, res = self.region, self.take(self.slot) if self.slot >= 0 else None
        vid = self.mapping().get(self.slot, "")
        if r is None or res is None or not vid:
            self.ctl.error("반영할 성부를 슬롯 옆에서 먼저 고르고, 다시 채보하세요.")
            return
        if any(x.result_id == res.result_id for y in self.ctl.state.regions if y is not r for x in (*y.results, *y.takes)):
            res = ST.reissue(res)  # 다른 구간이 같은 결과를 쓰고 있다. id가 겹치지 않게 새로 매긴다
        self.offer(r, vid, res)

    def offer(self, region: ST.HarmonyRegion, vid: str, result) -> None:
        dlg = VoiceApplyDialog(region, vid, result, self.w)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            self.ctl.message("작업본에 반영하지 않았습니다. 다시 채보한 결과는 따로 남아 있습니다.")
            return
        plan = dlg.plan()
        ok = self.ctl.apply(region, plan, "분리 파형 재채보 반영")
        if not ok:
            self.page.revoice_status.setText("미리보기를 만든 뒤 작업본이 바뀌어 반영하지 않았습니다. '작업본에 반영…'을 다시 눌러 지금 작업본으로 확인하세요.")
        elif plan.mode != E.SEPARATE:
            self.page.revoice_status.setText(plan.text() + "\n실행 취소 한 번으로 되돌릴 수 있습니다.")

    # --- A/B 비교의 한쪽 ------------------------------------------------------------------------

    def sides(self) -> list[tuple[str, str]]:
        """'음정·비교'에서 고를 수 있는 항목 (이름, 열쇠)."""
        s, i, r = self.sep, self.slot, self.region
        if s is None or i < 0 or r is None:
            return []
        vid, out = self.mapping().get(i, ""), []
        if vid:
            out.append((f"작업본 · {r.voices[r.index(vid)].name}만", f"voice:{vid}"))
        if self.f0_voice(i) is not None:
            out.append((f"슬롯 {i + 1} · {RV.F0_NAME}", f"sep:{s.sid}:{i}:f0"))
        if self.take(i) is not None:
            out.append((f"슬롯 {i + 1} · {RV.MODEL_NAME}", f"sep:{s.sid}:{i}:pitch"))
        return out

    def side(self, region: ST.HarmonyRegion, key: str) -> CMP.Side | None:
        """열쇠 → 비교할 한쪽. 없어졌으면 None."""
        kind, _, rest = key.partition(":")
        if kind == "voice":
            v = next((x for x in region.voices if x.voice_id == rest), None)
            return CMP.side_of_region(replace(region, voices=(v,)), f"작업본 · {v.name}만") if v is not None else None
        sid, slot, what = rest.split(":")
        if self.sep is None or self.sep.sid != sid:
            return None
        res = self.f0(self.sep) if what == "f0" else self.take(int(slot))
        v = self.f0_voice(int(slot)) if what == "f0" else res.voices[0] if res is not None else None
        name = f"슬롯 {int(slot) + 1} · {RV.F0_NAME if what == 'f0' else RV.MODEL_NAME}"
        return CMP.side_of_result(replace(res, voices=(replace(v, name=f"슬롯 {int(slot) + 1}"),), items=()), name) if v is not None else None

    def compare_roll(self) -> None:
        keys = {k: k for _n, k in self.sides()}
        a = next((k for k in keys if k.startswith("voice:")), "")
        b = next((k for k in keys if k.endswith(":pitch")), next((k for k in keys if k.endswith(":f0")), ""))
        if not a or not b:
            return
        self.ctl.fill_sides()
        ip = self.ctl.interval_page
        ip.side_a.setCurrentIndex(ip.side_a.findData(a))
        ip.side_b.setCurrentIndex(ip.side_b.findData(b))
        self.ctl.show_page(ip)
        self.ctl.run_compare()

    # --- 내보내기 -----------------------------------------------------------------------------

    def export(self, slots: list[int] | None = None) -> None:
        from amp.app.separation_export_dialog import SeparatedExportDialog

        if self.sep is None or self.w.session.folder is None:
            self.ctl.error("내보낼 분리 결과가 없습니다. 먼저 '성부 음원 분리'를 실행하세요.")
            return
        if self.export_dlg is not None:
            self.export_dlg.reject()
        dlg = self.export_dlg = SeparatedExportDialog(self, slots, self.w)
        dlg.finished.connect(lambda _c, d=dlg: setattr(self, "export_dlg", None) if self.export_dlg is d else None)
        dlg.show()
