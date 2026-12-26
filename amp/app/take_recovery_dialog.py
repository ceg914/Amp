"""구버전이 재채보 결과를 구간 전체에 반영해 사라진 음표를 되돌리는 창 (v0.7.5.1).

보여 주기만 하고 파일은 쓰지 않는다. 되돌리기와 그대로 두기는 실행 취소할 수 있는 편집 하나이고, 다음 저장 때 기록한다. '나중에 정하기'는 아무것도 바꾸지 않는다.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QVBoxLayout

from amp.app.widgets.harmony_panel import button, fill, fmt_time, hint, table
from amp.core.pitch import note_name
from amp.project import take_recovery as TR


class TakeRecoveryDialog(QDialog):
    def __init__(self, regions, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("사라진 화음 음표 되돌리기")
        self.resize(940, 500)
        self.rows = [(r.region_id, it) for r in regions for it in TR.items(r)]
        lay = QVBoxLayout(self)
        n = {k: sum(it.level == k for _r, it in self.rows) for k in TR.LEVELS}
        head = QLabel("성부 하나만 다시 채보한 결과를 구버전에서 구간 전체에 반영한 기록이 있습니다. 그때 다른 성부의 자동 음표가 지워졌을 수 있습니다.\n"
                      f"작업본에 없는 자동 음표 {len(self.rows)}개: " + " · ".join(f"{TR.LEVELS[k]} {c}개" for k, c in n.items() if c))
        head.setWordWrap(True)
        lay.addWidget(head)
        about = [f"{r.name}: {TR.WHY[r.misapplied.why]}" + (f" (마지막 저장: {r.misapplied.writer})" if r.misapplied.writer else "") for r in regions]
        lay.addWidget(hint("\n".join(about)))
        self.table = table(("되돌리기", "구간", "성부", "시각", "음", "상태", "이유"), stretch=6)
        names = {r.region_id: r.name for r in regions}
        fill(self.table, [("", names[rid], it.name + ("" if it.voice_id else " (성부째 사라짐)"), f"{fmt_time(it.note.start)} ~ {fmt_time(it.note.end)}", note_name(it.note.pitch),
                           TR.LEVELS[it.level], it.why) for rid, it in self.rows], list(range(len(self.rows))))
        for i, (_rid, it) in enumerate(self.rows):
            c = self.table.item(i, 0)
            c.setFlags(Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable if it.ok else Qt.ItemFlag.NoItemFlags)
            if it.ok:  # 직접 지운 음표일 수 있으면 미리 고르지 않는다
                c.setCheckState(Qt.CheckState.Checked if it.level == TR.SURE else Qt.CheckState.Unchecked)
        lay.addWidget(self.table, 1)
        lay.addWidget(hint("되돌리는 것은 처음 분석한 자동 음표뿐입니다. 직접 고쳤던 음표가 함께 사라졌다면 여기서 고친 모습으로 돌아오지 않습니다.\n"
                           "반영하기 직전의 저장본이 있으면 그 음표에 이어 둔 가사 연결도 함께 돌아옵니다. 그 뒤에 다른 음표로 이은 음절은 그대로 둡니다.\n"
                           "지금 있는 음표·가사·표시는 바꾸지 않습니다. 되돌리기와 그대로 두기는 Ctrl+Z로 취소할 수 있고, 저장할 때 기록합니다."))
        self.all = button("보류한 음표도 모두 고르기", "직접 지웠던 음표가 섞여 있을 수 있습니다. 고른 뒤 확인하세요")
        self.put = button("고른 음표 되돌리기", "고르지 않은 것은 그대로 남아 다음에 다시 정할 수 있습니다", primary=True)
        self.leave = button("지금 그대로 두기", "음표를 바꾸지 않습니다. 저장하면 다시 묻지 않습니다")
        self.later = button("나중에 정하기", "아무것도 바꾸지 않습니다. 저장해도 이 기록은 남습니다")
        row = QHBoxLayout()
        row.addWidget(self.leave)
        row.addWidget(self.all)
        row.addStretch(1)
        row.addWidget(self.later)
        row.addWidget(self.put)
        lay.addLayout(row)
        self.choice = ""
        self.all.clicked.connect(self._check_all)
        self.put.clicked.connect(lambda: self._done("restore"))
        self.leave.clicked.connect(lambda: self._done("dismiss"))
        self.later.clicked.connect(self.reject)
        self.table.itemChanged.connect(lambda _i: self._sync())
        self._sync()

    def _done(self, choice: str) -> None:
        self.choice = choice
        self.accept()

    def _check_all(self) -> None:
        for i, (_rid, it) in enumerate(self.rows):
            if it.ok:
                self.table.item(i, 0).setCheckState(Qt.CheckState.Checked)

    def picked(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for i, (rid, it) in enumerate(self.rows):
            if it.ok and self.table.item(i, 0).checkState() == Qt.CheckState.Checked:
                out.setdefault(rid, []).append(it.note.id)
        return out

    def _sync(self) -> None:
        self.put.setEnabled(bool(self.picked()))


class TakeRecovery:
    """프로젝트를 연 뒤 사라진 음표의 후보가 있으면 알린다. 창은 막지 않고 띄운다."""

    def __init__(self, window) -> None:
        self.w = window
        self.dlg: TakeRecoveryDialog | None = None
        self.act = window._action("사라진 화음 음표 되돌리기…", lambda: self.show(True))
        self.act.setToolTip("구버전이 재채보 결과를 구간 전체에 반영해 사라진 다른 성부의 음표를 찾습니다")
        window.session.opened.connect(lambda: QTimer.singleShot(0, self._opened))

    def _opened(self) -> None:
        first = self.w.protect_recovery.dlg
        if first is not None and first.isVisible() and TR.lost_regions(self.w.doc.project.harmony):
            first.finished.connect(lambda _c: QTimer.singleShot(0, lambda: self.show(False)))  # 창 두 개를 한꺼번에 띄우지 않는다
        else:
            self.show(False)

    def show(self, asked: bool) -> None:
        """asked: 사용자가 메뉴에서 골랐다 (할 일이 없으면 없다고 알린다)."""
        if self.dlg is not None:
            self.dlg.close()
            self.dlg = None
        state = self.w.doc.project.harmony
        lost = TR.lost_regions(state)
        if lost:
            d = self.dlg = TakeRecoveryDialog(lost, self.w)
            d.accepted.connect(lambda: self._apply(d))
            d.open()
        elif asked:
            self.w.statusBar().showMessage("구버전의 재채보 반영으로 사라진 음표를 찾지 못했습니다.", 6000)

    def _apply(self, d: TakeRecoveryDialog) -> None:
        h, ids, n, left = self.w.harmony, d.picked(), 0, 0
        first = self.w.doc.project.harmony.active
        for rid in dict.fromkeys(rid for rid, _it in d.rows):
            r = h.region(rid)
            if r is None or r.misapplied is None:
                continue
            if d.choice == "restore" and rid not in ids:  # 고른 것이 없는 구간은 건드리지 않는다
                left += len(TR.items(r))
                continue
            h.select_region(rid)
            if d.choice == "restore":
                new = TR.restore(r, ids[rid])
                n += sum(len(v.notes) for v in new.voices) - sum(len(v.notes) for v in r.voices)
                left += len(TR.items(new))
                h.push(new, "사라진 음표 되돌리기")
            else:
                h.push(TR.dismiss(r), "사라진 음표를 그대로 두기")
        if h.region(first) is not None:
            h.select_region(first)
        more = f" 남은 {left}개는 '사라진 화음 음표 되돌리기…'에서 다시 정할 수 있습니다." if left else ""
        self.w.statusBar().showMessage(f"음표 {n}개를 되돌렸습니다. 저장하면 기록됩니다.{more}" if d.choice == "restore" else "음표를 그대로 두었습니다. 저장하면 기록됩니다.", 8000)
