"""구버전이 재채보 결과를 구간 전체에 반영해 사라진 음표와 편집을 되돌리는 창 (v0.7.5.1, v0.7.5.2에서 저장본 비교를 더함).

- 저장된 사본이 있으면 지금 작업본·저장본·최초 자동 분석을 나란히 보여 주고, 고친 음표·넣은 음표·가사 연결을 되돌린다 (amp.project.edit_recovery)
- 쓸 수 있는 사본이 없으면 자동 음표만 되돌릴 수 있다고 적는다 (amp.project.take_recovery)
- 보여 줄 때는 파일을 쓰지 않는다. 되돌릴 때 지금 작업본과 쓴 저장본을 backup/에 먼저 남기고, 남기지 못하면 되돌리지 않는다
- 되돌리기와 그대로 두기는 구간마다 실행 취소할 수 있는 편집 하나이고, 다음 저장 때 기록한다. '나중에 정하기'는 아무것도 바꾸지 않는다
"""

from __future__ import annotations

import html
from datetime import datetime

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QComboBox, QDialog, QHBoxLayout, QLabel, QMessageBox, QVBoxLayout

from amp.app.widgets.harmony_panel import button, fill, fmt_time, hint, set_warning, table, warn_label
from amp.core.errors import AmpError
from amp.core.pitch import note_name
from amp.core.protect import KIND_LABELS
from amp.project import edit_recovery as ER
from amp.project import take_recovery as TR
from amp.project import voice_results as VR

AUTO_ONLY = "최초 자동 분석 — 자동 음표만 복원 가능 (고친 값이 있는 저장본 없음)"
COLUMNS = ("되돌리기", "구간", "성부", "시각", "음", "상태", "이유", "종류", "지금 작업본", "수정 전 저장본", "최초 자동 분석")
SHOWN = (0, 1, 2, 3, 7, 8, 9, 10, 5, 6, 4)  # 화면에 놓는 차례 (열 번호는 v0.7.5.1과 같다)


def _notes(placed) -> str:
    return " + ".join(f"{note_name(n.pitch)} {n.start:.2f}~{n.end:.2f}" for _v, n in placed) or "없음"


class Row:
    """표의 한 줄. 저장본에서 온 것(ER.Item)과 자동 음표뿐인 것(TR.Item)을 같은 모양으로 보여 준다."""

    def __init__(self, rid: str, it) -> None:
        self.rid, self.it = rid, it
        self.old = isinstance(it, TR.Item)
        self.key = it.note.id if self.old else it.key
        self.ok, self.level = it.ok, it.level

    def cells(self, region, name: str) -> tuple:
        it = self.it
        if self.old:
            n = it.note
            return ("", name, it.name + ("" if it.voice_id else " (성부째 사라짐)"), f"{fmt_time(n.start)} ~ {fmt_time(n.end)}", note_name(n.pitch), ER.LEVELS[it.level], it.why,
                    ER.KINDS[ER.AUTO], "없음", "저장본 없음", _notes([("", n)]))
        said = f" · 가사 '{' '.join(it.links)}'" if it.links else ""
        gone = it.kind != ER.DELETED and region.index(it.voice_id) < 0 and it.voice_id
        if it.kind == ER.SPAN:
            s = it.span
            now, was, auto, pitch, end = "없음", f"{KIND_LABELS[s.kind]} {s.start:.2f}~{s.end:.2f}", "", "", s.end
        elif it.kind == ER.LYRICS:
            now, was, auto, pitch, end = "없음", f"{len(it.links)}음절{said}", "", "", region.end
        else:
            ns = [n for _v, n in it.was] or [n for _v, n in it.now] or list(it.auto)
            pitch, end = "+".join(note_name(n.pitch) for n in ns), max(n.end for n in ns)
            now, was = _notes(it.now), _notes(it.was) + said if it.was else "직접 지움"
            auto = _notes([("", n) for n in it.auto]) if it.auto else "없음 (직접 넣음)"
            if it.kind == ER.LINK:
                now += " (연결·표시 빠짐)"
        return ("", name, it.name + (" (성부째 사라짐)" if gone else ""), f"{fmt_time(it.start)} ~ {fmt_time(end)}", pitch, ER.LEVELS[it.level], it.why, ER.KINDS[it.kind], now, was, auto)


class TakeRecoveryDialog(QDialog):
    def __init__(self, offers, parent=None) -> None:
        """offers: 구간마다 하나 (ER.Offer)."""
        super().__init__(parent)
        self.setWindowTitle("사라진 화음 음표 되돌리기")
        self.resize(1180, 560)
        self.offers: dict[str, ER.Offer] = {o.region.region_id: o for o in offers}
        self.source: dict[str, ER.Copy | None] = {}  # 구간 → 고른 저장본. None이면 자동 음표만
        lay = QVBoxLayout(self)
        self.head = QLabel()
        self.head.setWordWrap(True)
        self.about = hint()
        lay.addWidget(self.head)
        lay.addWidget(self.about)
        self.boxes: dict[str, QComboBox] = {}
        for rid, o in self.offers.items():
            row = QHBoxLayout()
            row.addWidget(QLabel(f"{o.region.name}의 저장본"))
            box = self.boxes[rid] = QComboBox()
            box.setToolTip("파일 시각만 보고 고르지 않습니다. 구간·분석 결과·성부가 지금 작업본과 이어지는 저장본만 보여 줍니다")
            row.addWidget(box, 1)
            lay.addLayout(row)
            box.currentIndexChanged.connect(lambda _i, rid=rid: self._choose(rid))
        self.table = table(COLUMNS, stretch=6)
        head = self.table.horizontalHeader()
        for at, c in enumerate(SHOWN):
            head.moveSection(head.visualIndex(c), at)
        lay.addWidget(self.table, 1)
        lay.addWidget(hint("고친 값은 저장본에 있는 것만 되돌립니다. 저장본이 없으면 처음 분석한 자동 음표만 돌아오고, 고쳤던 모습으로는 돌아오지 않습니다.\n"
                           "저장본 뒤에 고치거나 지운 음표, 새로 이은 음절, 잠근 성부는 바꾸지 않습니다. 고르지 않은 것도 그대로입니다.\n"
                           "되돌리기 전에 지금 작업본을 backup 폴더에 따로 남깁니다. 되돌리기와 그대로 두기는 Ctrl+Z로 취소할 수 있고, 저장할 때 기록합니다."))
        self.warn = warn_label()
        lay.addWidget(self.warn)
        self.all = button("보류한 것도 모두 고르기", "직접 바꾸거나 지운 것이 섞여 있을 수 있습니다. 고른 뒤 확인하세요")
        self.put = button("고른 것 되돌리기", "고르지 않은 것은 그대로 남아 다음에 다시 정할 수 있습니다", primary=True)
        self.leave = button("지금 그대로 두기", "음표를 바꾸지 않습니다. 저장하면 다시 묻지 않습니다")
        self.later = button("나중에 정하기", "아무것도 바꾸지 않습니다. 저장해도 이 기록은 남습니다")
        self.leave.setAutoDefault(False)
        self.all.setAutoDefault(False)
        self.later.setDefault(True)  # Enter를 눌러도 아무것도 바뀌지 않는다
        row = QHBoxLayout()
        row.addWidget(self.leave)
        row.addWidget(self.all)
        row.addStretch(1)
        row.addWidget(self.later)
        row.addWidget(self.put)
        lay.addLayout(row)
        self.choice = ""
        self.rows: list[Row] = []
        self.commit = lambda _d: True  # 창을 연 쪽이 정한다. False면 창을 닫지 않는다
        self.all.clicked.connect(self._check_all)
        self.put.clicked.connect(lambda: self._done("restore"))
        self.leave.clicked.connect(lambda: self._done("dismiss"))
        self.later.clicked.connect(self.reject)
        self.table.itemChanged.connect(lambda _i: self._sync())
        for rid in self.offers:
            self._fill_box(rid)
        self._fill()

    # --- 채우기 ----------------------------------------------------------------------

    def _fill_box(self, rid: str) -> None:
        o, box = self.offers[rid], self.boxes[rid]
        box.blockSignals(True)
        box.clear()
        for c, its in o.copies:
            n = {k: sum(it.kind == k and it.ok for it in its) for k in (ER.EDITED, ER.ADDED, ER.MARKED, ER.AUTO, ER.LINK, ER.LYRICS, ER.SPAN)}
            text = " · ".join(f"{ER.KINDS[k]} {v}" for k, v in n.items() if v)
            box.addItem(f"{datetime.fromtimestamp(c.saved):%Y-%m-%d %H:%M:%S} 저장 · {c.where}" + (f" · {text}" if text else ""), c)
        if not o.copies or TR.items(o.region) and not any(c.after is not None for c, _its in o.copies):
            box.addItem(AUTO_ONLY, None)
        old = self.source.get(rid)
        at = next((i for i in range(box.count()) if old is not None and box.itemData(i) is not None and box.itemData(i).digest == old.digest), 0)
        if not any(it.level == ER.SURE for _c, its in o.copies for it in its) and TR.items(o.region) and box.itemData(box.count() - 1) is None:
            at = box.count() - 1  # 구버전이 지웠다는 근거가 있는 저장본이 없다
        box.setCurrentIndex(at)
        box.blockSignals(False)
        self.source[rid] = box.currentData()

    def _choose(self, rid: str) -> None:
        self.source[rid] = self.boxes[rid].currentData()
        self._fill()

    def _items(self, rid: str) -> list[Row]:
        o, c = self.offers[rid], self.source[rid]
        its = TR.items(o.region) if c is None else next(its for x, its in o.copies if x is c)
        return [Row(rid, it) for it in its]

    def _fill(self) -> None:
        was = {(r.rid, r.key): c for r, c in zip(self.rows, self._states())} if self.rows else {}
        self.rows = [r for rid in self.offers for r in self._items(rid)]
        fill(self.table, [r.cells(self.offers[r.rid].region, self.offers[r.rid].region.name) for r in self.rows], list(range(len(self.rows))))
        self.table.blockSignals(True)
        for i, r in enumerate(self.rows):
            c = self.table.item(i, 0)
            c.setFlags(Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable if r.ok else Qt.ItemFlag.NoItemFlags)
            if r.ok:  # 직접 바꾼 것일 수 있으면 미리 고르지 않는다
                c.setCheckState(was.get((r.rid, r.key), Qt.CheckState.Checked if r.level == ER.SURE else Qt.CheckState.Unchecked))
        self.table.blockSignals(False)
        n = {k: sum(r.level == k for r in self.rows) for k in ER.LEVELS}
        old = any(o.region.misapplied is not None for o in self.offers.values()) or any(c.after is not None for o in self.offers.values() for c, _i in o.copies)
        self.head.setText(("성부 하나만 다시 채보한 결과를 구버전에서 구간 전체에 반영한 기록이 있습니다. 그때 다른 성부의 음표와 편집이 지워졌을 수 있습니다.\n" if old
                           else "구버전이 지웠다는 기록은 없습니다. 저장본과 지금 작업본이 다른 곳을 보여 줍니다.\n")
                          + f"되돌릴 수 있는지 살펴본 것 {len(self.rows)}개: " + " · ".join(f"{ER.LEVELS[k]} {c}개" for k, c in n.items() if c))
        self.about.setText("\n".join(self._about(o) for o in self.offers.values()))
        self._sync()

    def _about(self, o: ER.Offer) -> str:
        r, c = o.region, self.source[o.region.region_id]
        if c is None:
            t = f"{r.name}: 고친 값이 있는 저장본을 찾지 못했습니다. 자동 음표만 복원 가능합니다. " + (TR.WHY[r.misapplied.why] if r.misapplied else "")
        else:
            t = f"{r.name}: {c.where}{'과' if c.where.endswith('본') else '의 저장본과'} 견줍니다."
        if r.misapplied is not None and r.misapplied.writer:
            t += f" (마지막 저장: {r.misapplied.writer})"
        if o.unusable:
            t += f" 쓰지 않은 저장본 {len(o.unusable)}개: " + ", ".join(f"{x.where}/{x.path.name} — {ER.COPY_STATES[x.state]}, {x.why}" for x in o.unusable) + "."
        return t

    def reload(self, offers, why: str) -> None:
        """작업본이 바뀌어 다시 견줬다. 고른 것은 같은 항목이면 지킨다."""
        self.offers = {o.region.region_id: o for o in offers if o.region.region_id in self.boxes}
        for rid, box in self.boxes.items():
            box.setEnabled(rid in self.offers)
        for rid in self.offers:
            self._fill_box(rid)
        self._fill()
        set_warning(self.warn, why)

    # --- 고르기 ----------------------------------------------------------------------

    def _done(self, choice: str) -> None:
        self.choice = choice
        if self.commit(self):
            self.accept()

    def _check_all(self) -> None:
        for i, r in enumerate(self.rows):
            if r.ok:
                self.table.item(i, 0).setCheckState(Qt.CheckState.Checked)

    def _states(self) -> list:
        return [self.table.item(i, 0).checkState() for i in range(len(self.rows))]

    def picked(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for r, c in zip(self.rows, self._states()):
            if r.ok and c == Qt.CheckState.Checked:
                out.setdefault(r.rid, []).append(r.key)
        return out

    def _sync(self) -> None:
        self.put.setEnabled(bool(self.picked()))


class TakeRecovery:
    """프로젝트를 연 뒤 구버전이 지운 음표나 편집이 있으면 알린다. 창은 막지 않고 띄운다."""

    def __init__(self, window) -> None:
        self.w = window
        self.dlg: TakeRecoveryDialog | None = None
        self.note: QMessageBox | None = None  # 0.7.5가 섞어 둔 재채보 결과가 있다는 안내
        self.act = window._action("사라진 화음 음표 되돌리기…", lambda: self.show(True))
        self.act.setToolTip("구버전이 재채보 결과를 구간 전체에 반영해 사라진 음표와 편집을 저장본에서 찾습니다")
        window.session.opened.connect(lambda: QTimer.singleShot(0, self._opened))

    @property
    def _paths(self):
        f = self.w.session.folder
        return f.paths if f is not None else None

    def _offers(self) -> list[ER.Offer]:
        state, p = self.w.doc.project.harmony, self._paths
        return [] if state is None or p is None else [ER.offer(p.harmony, p.backup, r) for r in state.regions]

    def _opened(self) -> None:
        first = self.w.protect_recovery.dlg
        if first is not None and first.isVisible():
            first.finished.connect(lambda _c: QTimer.singleShot(0, lambda: self.show(False)))  # 창 두 개를 한꺼번에 띄우지 않는다
        else:
            self.show(False)

    def show(self, asked: bool) -> None:
        """asked: 사용자가 메뉴에서 골랐다 (할 일이 없으면 없다고 알린다)."""
        for d in (self.dlg, self.note):
            if d is not None:
                d.close()
        self.dlg = self.note = None
        offers = [o for o in self._offers() if (o.copies or TR.items(o.region) if asked else o.asks)]
        if offers:
            d = self.dlg = TakeRecoveryDialog(offers, self.w)
            d.commit = self._apply
            d.finished.connect(lambda _c: QTimer.singleShot(0, self._warn_mixed))
            d.open()
        elif asked:
            self.w.statusBar().showMessage("구버전의 재채보 반영으로 사라진 음표나 되돌릴 편집을 찾지 못했습니다.", 6000)
        else:
            self._warn_mixed()

    def _warn_mixed(self) -> None:
        """0.7.5가 재채보 결과를 구간 전체의 결과 목록에 다시 섞어 두었으면 저장하도록 알린다. 열기만 해서는 아무 파일도 옮기지 않는다."""
        state, p = self.w.doc.project.harmony, self._paths
        if state is None or p is None or self.w.doc.is_dirty or self.dlg is not None and self.dlg.isVisible() or not VR.left_behind(p.harmony, state):
            return
        d = self.note = QMessageBox(self.w)
        d.setWindowTitle("0.7.5에서 다시 채보한 결과")
        d.setText("0.7.5가 저장한 재채보 결과가 구간 전체의 결과 목록에 섞여 있습니다.")
        d.setInformativeText("이대로 0.7.4~0.7.4.5에서 열어 그 결과를 반영하고 저장하면 다른 성부의 음표가 지워집니다. 이미 배포한 구버전이 그렇게 하는 것은 이 버전에서 막을 수 없습니다.\n\n"
                             "• 저장해서 옮기기: 구버전이 보지 못하는 자리로 옮깁니다. 옮기기 전 파일은 backup 폴더에 남깁니다. 그 뒤에는 구버전에서 열어 저장해도 이 까닭으로 지워지지 않습니다.\n"
                             "• 원본 보존 사본 만들기: 지금 저장된 그대로 다른 폴더에 복사합니다. 옮기기 전에 남겨 두거나, 구버전에서 꼭 이 상태로 열어야 할 때 쓰세요.\n\n"
                             "지금은 아무 파일도 바꾸지 않았습니다.")
        save = d.addButton("저장해서 옮기기", QMessageBox.ButtonRole.AcceptRole)
        keep = d.addButton("원본 보존 사본 만들기…", QMessageBox.ButtonRole.ActionRole)
        d.addButton("나중에", QMessageBox.ButtonRole.RejectRole)
        d.buttonClicked.connect(lambda b: self.w.save() if b is save else self.w.keep_copy() if b is keep else None)
        d.open()

    def _apply(self, d: TakeRecoveryDialog) -> bool:
        """고른 것을 되돌린다. 견준 뒤 작업본이 바뀌었으면 다시 견주고, 사본을 남기지 못하면 아무것도 하지 않는다. 창을 닫아도 되면 True."""
        h, ids, p = self.w.harmony, d.picked(), self._paths
        if p is None or any(h.region(rid) is not o.region for rid, o in d.offers.items()):
            d.reload([o for o in self._offers() if o.region.region_id in d.offers], "견준 뒤 작업본이 바뀌어 다시 견주었습니다. 고른 것을 확인하고 다시 누르세요.")
            return False
        new, n, left = {}, 0, 0
        try:
            for rid, o in d.offers.items():
                r, c = o.region, d.source[rid]
                if d.choice != "restore":
                    if r.misapplied is not None or o.copies:
                        new[rid] = ER.settle(r, [x for x, _its in o.copies])
                    continue
                if rid in ids:
                    new[rid] = TR.restore(r, ids[rid]) if c is None else ER.apply(r, c, ids[rid])
                    n += len(ids[rid])
            if d.choice == "restore":
                for rid in new:
                    ER.keep(p.backup, d.offers[rid].region, d.source[rid])
        except (AmpError, OSError) as e:
            set_warning(d.warn, "되돌리지 않았습니다. 작업본은 그대로입니다: " + html.escape(str(e)))
            return False
        first = self.w.doc.project.harmony.active
        for rid, r in new.items():
            h.select_region(rid)
            h.push(r, "사라진 음표와 편집 되돌리기" if d.choice == "restore" else "사라진 음표를 그대로 두기")
        if h.region(first) is not None:
            h.select_region(first)
        if d.choice == "restore":
            left = sum(1 for o in self._offers() if o.region.region_id in d.offers for r in ([Row("", it) for it in (o.copies[0][1] if o.copies else TR.items(o.region))]) if r.ok)
        more = f" 남은 {left}개는 '사라진 화음 음표 되돌리기…'에서 다시 정할 수 있습니다." if left else ""
        self.w.statusBar().showMessage(f"{n}개를 되돌렸습니다. 저장하면 기록됩니다.{more}" if d.choice == "restore" else "음표를 그대로 두었습니다. 저장하면 기록됩니다.", 8000)
        return True
