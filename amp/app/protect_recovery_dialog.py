"""구버전이 저장하면서 빠진 화음 보호 구간을 되돌리는 창 (v0.7.4.3).

보여 주기만 하고 파일은 쓰지 않는다. 되돌리기와 비워 두기는 실행 취소할 수 있는 편집이고, 다음 저장 때 기록한다. '나중에 정하기'는 아무것도 바꾸지 않는다.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QMessageBox, QVBoxLayout

from amp.app.widgets.harmony_panel import button, fill, fmt_time, hint, table
from amp.core import protect as PT
from amp.core.errors import AmpError
from amp.project import protect_recovery as PR


class ProtectRecoveryDialog(QDialog):
    def __init__(self, regions, sha256: str, where: str, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("화음 보호 구간 복구")
        self.resize(900, 460)
        self.rows: list[tuple[str, PR.Item]] = []  # (구간 id, 항목)
        lay = QVBoxLayout(self)
        n = sum(len(r.lost.spans) for r in regions)
        head = QLabel(f"화음 구간 {len(regions)}개에서 보호 구간 {n}개가 빠져 있습니다. 되돌릴 것을 고르세요.")
        head.setWordWrap(True)
        lay.addWidget(head)
        lay.addWidget(hint("\n".join(f"{r.name}: {PR.EVIDENCE[r.lost.evidence]}" for r in regions)))
        self.table = table(("되돌리기", "구간", "시각", "성부", "보호 구간", "상태"), stretch=5)
        rows = []
        for r in regions:
            names = {str(v["voice_id"]): str(v.get("name") or "") for v in r.lost.entry.get("voices", ())}
            for it in PR.check(r, sha256):
                s = it.span
                who = ", ".join(names.get(v, v) for v in s.voice_ids) or "모든 성부"
                rows.append(("", r.name, f"{fmt_time(s.start)} ~ {fmt_time(s.end)}", who, f"{PT.STATUS_LABELS[s.status]} · {PT.KIND_LABELS[s.kind]}",
                             f"되돌릴 수 없음: {it.problem}" if it.problem else it.note or "되돌릴 수 있음"))
                self.rows.append((r.region_id, it))
        fill(self.table, rows, list(range(len(rows))))
        evidence = {r.region_id: r.lost.evidence for r in regions}
        for i, (rid, it) in enumerate(self.rows):
            c = self.table.item(i, 0)
            c.setFlags(Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable if it.ok else Qt.ItemFlag.NoItemFlags)
            if it.ok:  # 옛 버전이 버린 것이 확실할 때만 미리 고른다
                c.setCheckState(Qt.CheckState.Checked if evidence[rid] == PR.OLD_APP else Qt.CheckState.Unchecked)
        lay.addWidget(self.table, 1)
        lay.addWidget(hint("음표와 가사는 지금 작업본 그대로 둡니다. 되돌리기와 비워 두기는 Ctrl+Z로 취소할 수 있고, 저장할 때 기록합니다.\n"
                           f"복구 자료: {where}\n정한 뒤 처음 저장할 때 이 파일의 사본을 프로젝트의 backup 폴더에 남깁니다."))
        self.put = button("고른 구간 되돌리기", "고르지 않은 것은 그대로 남아 다음에 다시 정할 수 있습니다", primary=True)
        self.leave = button("모두 비워 두기", "여기 보이는 보호 구간을 되돌리지 않습니다. 저장하면 다시 묻지 않습니다")
        self.later = button("나중에 정하기", "아무것도 바꾸지 않습니다. 저장해도 빠진 내용은 복구 자료에 남습니다")
        row = QHBoxLayout()
        row.addWidget(self.leave)
        row.addStretch(1)
        row.addWidget(self.later)
        row.addWidget(self.put)
        lay.addLayout(row)
        self.choice = ""
        self.put.clicked.connect(lambda: self._done("restore"))
        self.leave.clicked.connect(lambda: self._done("dismiss"))
        self.later.clicked.connect(self.reject)
        self.table.itemChanged.connect(lambda _i: self._sync())
        self._sync()

    def _done(self, choice: str) -> None:
        self.choice = choice
        self.accept()

    def picked(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for i, (rid, it) in enumerate(self.rows):
            if it.ok and self.table.item(i, 0).checkState() == Qt.CheckState.Checked:
                out.setdefault(rid, []).append(it.span.span_id)
        return out

    def _sync(self) -> None:
        self.put.setEnabled(bool(self.picked()))


class ProtectRecovery:
    """프로젝트를 연 뒤 빠진 보호 구간이나 복구본이 없는 프로젝트를 알린다. 창은 막지 않고 띄운다."""

    def __init__(self, window) -> None:
        self.w = window
        self.dlg: QDialog | None = None
        self.act = window._action("화음 보호 구간 복구…", lambda: self.show(True))
        self.act.setToolTip("구버전이 저장하면서 빠진 화음 보호 구간을 되돌리거나, 복구본을 만듭니다")
        window.session.opened.connect(lambda: QTimer.singleShot(0, lambda: self.show(False)))

    @property
    def _state(self):
        return self.w.doc.project.harmony

    @property
    def _folder(self):
        return self.w.session.folder

    def show(self, asked: bool) -> None:
        """asked: 사용자가 메뉴에서 골랐다 (할 일이 없으면 없다고 알린다)."""
        if self.dlg is not None:
            self.dlg.close()
            self.dlg = None
        f = self._folder
        lost = PR.lost_regions(self._state)
        if f is not None and lost:
            d = self.dlg = ProtectRecoveryDialog(lost, f.meta.original.sha256, str(f.paths.harmony / PR.FILE), self.w)
            d.accepted.connect(lambda: self._apply(d))
            d.open()
        elif f is not None and f.protect_at_risk(self._state):
            d = self.dlg = QMessageBox(self.w)
            d.setWindowTitle("화음 보호 구간의 복구본")
            d.setText("이 프로젝트의 화음 보호 구간에는 아직 복구본이 없습니다.")
            d.setInformativeText("0.7.4나 0.7.4.1에서 이 프로젝트를 저장하면 화음 보호 구간이 사라집니다. 복구본을 만들어 두면 이 버전에서 되돌릴 수 있습니다. "
                                 "이 버전에서 저장할 때도 저절로 만듭니다.\n\n지금은 파일을 바꾸지 않았습니다.")
            make = d.addButton("복구본 만들기", QMessageBox.ButtonRole.AcceptRole)
            d.addButton("나중에", QMessageBox.ButtonRole.RejectRole)
            d.buttonClicked.connect(lambda b: self.make() if b is make else None)
            d.open()
        elif asked:
            self.w.statusBar().showMessage("빠진 화음 보호 구간이 없습니다.", 6000)

    def make(self) -> None:
        try:
            done = self._folder.make_protect_recovery()
        except (AmpError, OSError) as e:
            self.w._show_error("복구본을 만들지 못했습니다", f"{e}\n프로젝트 파일은 그대로입니다.")
            return
        self.w.statusBar().showMessage(f"복구본을 만들었습니다: {self._folder.paths.harmony / PR.FILE}" if done else "만들 복구본이 없습니다.", 8000)

    def _apply(self, d: ProtectRecoveryDialog) -> None:
        h, ids, n, left = self.w.harmony, d.picked(), 0, 0
        first = self._state.active
        for rid in dict.fromkeys(rid for rid, _it in d.rows):
            r = h.region(rid)
            if r is None or r.lost is None:
                continue
            if d.choice == "restore" and rid not in ids:  # 고른 것이 없는 구간은 건드리지 않는다
                left += len(r.lost.spans)
                continue
            h.select_region(rid)
            if d.choice == "restore":
                new = PR.restore(r, self._folder.meta.original.sha256, ids.get(rid, ()))
                n += len(new.protect) - len(r.protect)
                left += len(new.lost.spans) if new.lost is not None else 0
                h.push(new, "보호 구간 되돌리기")
            else:
                h.push(PR.dismiss(r), "보호 구간 비워 두기")
        if h.region(first) is not None:
            h.select_region(first)
        more = f" 남은 {left}개는 '화음 보호 구간 복구…'에서 다시 정할 수 있습니다." if left else ""
        self.w.statusBar().showMessage(f"보호 구간 {n}개를 되돌렸습니다. 저장하면 기록됩니다.{more}" if d.choice == "restore" else "보호 구간을 비워 두었습니다. 저장하면 기록됩니다.", 8000)
