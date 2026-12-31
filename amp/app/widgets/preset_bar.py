"""내보내기 프리셋 고르기와 설정 저장 (v0.7.4.2). 두 내보내기 창이 함께 쓴다."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import replace

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QComboBox, QFileDialog, QHBoxLayout, QInputDialog, QMenu, QMessageBox, QPushButton, QVBoxLayout, QWidget

from amp.app.widgets.harmony_panel import hint
from amp.core.errors import AmpError
from amp.export import presets as P

FILTER = "SONATLAS 내보내기 프리셋 (*.json)"


class PresetBar(QWidget):
    message = Signal(str)

    def __init__(self, store, kind: str, get: Callable[[], P.Settings], put: Callable[[P.Settings], None], parent=None) -> None:
        """get: 창의 지금 설정, put: 창에 설정 넣기."""
        super().__init__(parent)
        self.store, self.kind, self._get, self._put = store, kind, get, put
        self.source = ""
        self.current = P.LEGACY_PRESET
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self.combo = QComboBox()
        self.combo.setAccessibleName("내보내기 프리셋")
        self.combo.activated.connect(self._chosen)
        self.manage, self.more = QPushButton("프리셋 관리"), QPushButton("설정 저장")
        for b, build in ((self.manage, self._preset_menu), (self.more, self._settings_menu)):
            b.setAutoDefault(False)
            m = QMenu(b)
            m.aboutToShow.connect(lambda m=m, build=build: (m.clear(), build(m)))
            b.setMenu(m)
        row.addWidget(self.combo, 1)
        row.addWidget(self.manage)
        row.addWidget(self.more)
        lay.addLayout(row)
        self.about = hint("")
        self.origin = hint("")
        lay.addWidget(self.about)
        lay.addWidget(self.origin)
        self._ready = False  # 창이 다 만들어져 set_current를 부르기 전에는 설정을 읽지 않는다
        self.reload()

    # --- 목록 ------------------------------------------------------------------------

    def preset(self) -> P.Preset | None:
        return next((p for p in self._all if p.id == self.current), None)

    def reload(self) -> None:
        self._all = self.store.presets(self.kind)
        self.combo.blockSignals(True)
        self.combo.clear()
        for p in self._all:
            self.combo.addItem(p.name if p.builtin else f"{p.name} (내 프리셋)", p.id)
        self.combo.blockSignals(False)
        self.show_state()

    def set_current(self, pid: str, source: str | None = None) -> None:
        self.current, self._ready = pid, True
        if source is not None:
            self.source = source
        self.show_state()

    def show_state(self) -> None:
        """고른 프리셋과, 고른 뒤 바꾼 것이 있는지."""
        if not self._ready:
            return
        p = self.preset()
        i = self.combo.findData(self.current)
        self.combo.blockSignals(True)
        self.combo.setCurrentIndex(i)
        self.combo.blockSignals(False)
        changed = p is not None and not p.matches(self._get())
        self.about.setText((p.about if p is not None else "저장할 때 쓴 프리셋이 이 컴퓨터에 없습니다. 설정 값은 그대로 불러왔습니다.")
                           + ("\n프리셋을 고른 뒤 바꾼 설정이 있습니다." if changed else ""))
        self.about.setVisible(bool(self.about.text()))
        self.origin.setText(f"불러온 곳: {self.source}" if self.source else "")
        self.origin.setVisible(bool(self.source))

    def _chosen(self, i: int) -> None:
        p = next((x for x in self._all if x.id == self.combo.itemData(i)), None)
        if p is not None:
            self.apply(p)

    def apply(self, p: P.Preset) -> None:
        self.current = p.id
        self._put(p.apply(self._get()))
        self.show_state()

    def use(self, pid: str) -> None:
        p = next((x for x in self._all if x.id == pid), None)
        if p is not None:
            self.apply(p)

    # --- 프리셋 관리 -------------------------------------------------------------------

    def _preset_menu(self, m: QMenu) -> None:
        p = self.preset()
        mine = p is not None and not p.builtin
        for text, fn, on in (("지금 설정으로 새 프리셋…", self.create, True), ("이 프리셋을 지금 설정으로 바꾸기", self.overwrite, mine),
                             ("복제…", self.duplicate, p is not None), ("이름 바꾸기…", self.rename, mine), ("삭제", self.delete, mine), (None, None, False),
                             ("파일로 내보내기…", self.export_file, p is not None), ("파일에서 가져오기…", self.import_file, True)):
            if text is None:
                m.addSeparator()
            else:
                m.addAction(text, fn).setEnabled(on)

    def _name(self, title: str, start: str) -> str:
        text, ok = QInputDialog.getText(self, title, "프리셋 이름", text=start)
        return text.strip()[:60] if ok else ""

    def _keep(self, p: P.Preset, msg: str) -> None:
        self.store.put(p)
        self.current = p.id
        self.reload()
        self.message.emit(msg)

    def create(self) -> None:
        if name := self._name("새 프리셋", ""):
            self._keep(P.custom(name, self._get()), f"프리셋 '{name}'을(를) 만들었습니다.")

    def overwrite(self) -> None:
        p = self.preset()
        if p is not None and not p.builtin:
            self._keep(replace(P.custom(p.name, self._get()), id=p.id, about=p.about), f"프리셋 '{p.name}'을(를) 바꿨습니다.")

    def duplicate(self) -> None:
        p = self.preset()
        if p is not None and (name := self._name("프리셋 복제", f"{p.name.split(' — ')[0]} 사본")):
            self._keep(replace(P.custom(name, p.apply(self._get())), about=p.about), f"프리셋 '{name}'을(를) 만들었습니다.")
            self.apply(self.preset())

    def rename(self) -> None:
        p = self.preset()
        if p is not None and not p.builtin and (name := self._name("이름 바꾸기", p.name)):
            self._keep(replace(p, name=name), f"이름을 '{name}'(으)로 바꿨습니다.")

    def delete(self) -> None:
        p = self.preset()
        if p is None or p.builtin:
            return
        if QMessageBox.question(self, "프리셋 삭제", f"프리셋 '{p.name}'을(를) 지울까요? 지금 창의 설정은 그대로 남습니다.") != QMessageBox.StandardButton.Yes:
            return
        self.store.delete(p.id)
        self.reload()
        self.message.emit(f"프리셋 '{p.name}'을(를) 지웠습니다.")

    def export_file(self) -> None:
        p = self.preset()
        if p is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "프리셋 내보내기", f"{p.name.split(' — ')[0]}.json", FILTER)
        if path:
            try:
                P.write_preset(p, path if path.lower().endswith(".json") else path + ".json")
            except (AmpError, OSError) as e:
                QMessageBox.warning(self, "프리셋 내보내기", f"저장하지 못했습니다: {e}")
            else:
                self.message.emit(f"프리셋을 저장했습니다: {os.path.basename(path)}")

    def import_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "프리셋 가져오기", "", FILTER)
        if not path:
            return
        try:
            p = P.read_preset(path)
        except (AmpError, OSError) as e:
            QMessageBox.warning(self, "프리셋 가져오기", str(e))
            return
        self._keep(p, f"프리셋 '{p.name}'을(를) 가져왔습니다.")
        self.apply(p)

    # --- 설정 저장 ---------------------------------------------------------------------

    def _settings_menu(self, m: QMenu) -> None:
        has_project = self.store.project().get(self.kind) is not None
        m.addAction("이 프로젝트 설정으로 저장", self.save_project)
        m.addAction("내 기본 설정으로 저장", self.save_default)
        m.addSeparator()
        m.addAction("프로젝트 설정 다시 불러오기", lambda: self.restore(self.store.project().get(self.kind), "이 프로젝트에 저장된 설정")).setEnabled(has_project)
        m.addAction("프로그램 기본값으로", lambda: self.restore(P.program_default(self.kind), "프로그램 기본값 (0.7.4.1과 같음)"))
        m.addAction("내 기본 설정 지우기", lambda: (self.store.clear_default(self.kind), self.message.emit("내 기본 설정을 지웠습니다.")))

    def restore(self, s: P.Settings | None, source: str) -> None:
        if s is not None:
            self.current, self.source = s.preset, source
            self._put(s)
            self.show_state()

    def save_project(self) -> None:
        self.message.emit(self.store.save_project(self.kind, self._get()) or "이 프로젝트의 내보내기 설정으로 저장했습니다.")

    def save_default(self) -> None:
        self.store.save_default(self.kind, self._get())
        self.message.emit("내 기본 설정으로 저장했습니다. 따로 저장한 설정이 없는 프로젝트에서 이 설정으로 시작합니다.")
