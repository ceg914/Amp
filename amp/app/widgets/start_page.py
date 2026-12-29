"""프로젝트를 열기 전의 첫 화면 (v0.9.0). 음원 열기와 프로젝트 열기, 최근 프로젝트만 둔다."""

from __future__ import annotations

import os

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from amp.app.theme.icons import icon
from amp.app.widgets.flow import FlowLayout

STEPS = "① 노래를 엽니다   →   ② 보컬을 음표로 바꿉니다   →   ③ 들으며 고치고, 가사를 넣고, 내보냅니다"


class StartPage(QFrame):
    projectChosen = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("start_page")
        self.setAccessibleName("시작 화면")
        title = QLabel("무엇을 열까요?")
        title.setObjectName("startTitle")
        self.open_audio = QPushButton("음원 열기…")
        self.open_audio.setProperty("primary", True)
        self.open_audio.setToolTip("MP3, WAV, FLAC 같은 노래 파일로 새 프로젝트를 만듭니다 (Ctrl+O)")
        self.open_project = QPushButton("프로젝트 열기…")
        self.open_project.setToolTip("전에 저장한 SONATLAS 프로젝트를 엽니다 (Ctrl+Shift+O)")
        for b, name in ((self.open_audio, "file-audio"), (self.open_project, "folder-open")):
            b.setMinimumHeight(44)
            b.setMinimumWidth(150)
            b.setIcon(icon(name, "#111") if b is self.open_audio else icon(name))
            b.setIconSize(QSize(20, 20))
        row = FlowLayout(gap=10)
        row.add(self.open_audio, self.open_project)
        self.steps = QLabel(STEPS)
        self.steps.setProperty("role", "secondary")
        self.steps.setWordWrap(True)
        self.recent_title = QLabel("최근 프로젝트")
        self.recent_title.setProperty("role", "secondary")
        self.recent = QListWidget()
        self.recent.setAccessibleName("최근 프로젝트")
        self.recent.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.recent.setMinimumHeight(60)
        self.recent.setSizeAdjustPolicy(QListWidget.SizeAdjustPolicy.AdjustToContents)
        self.recent.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        self.recent.itemActivated.connect(self._chosen)
        self.recent.itemClicked.connect(self._chosen)
        box = QWidget()
        box.setMaximumWidth(620)
        v = QVBoxLayout(box)
        v.setSpacing(12)
        v.addStretch(1)
        for x in (title, self.steps, None, self.recent_title, self.recent):
            v.addLayout(row) if x is None else v.addWidget(x)
        v.addStretch(2)
        outer = QHBoxLayout(self)
        outer.setContentsMargins(16, 24, 16, 24)
        self.setMinimumSize(200, 160)  # 좁은 창에서 가운데 칸을 넓히지 않는다
        outer.addStretch(1)
        outer.addWidget(box, 8)
        outer.addStretch(1)
        self.setTabOrder(self.open_audio, self.open_project)
        self.setTabOrder(self.open_project, self.recent)

    def _chosen(self, item: QListWidgetItem) -> None:
        self.projectChosen.emit(item.data(Qt.ItemDataRole.UserRole))

    def fill(self, paths: list[str]) -> None:
        self.recent.clear()
        for p in paths[:8]:
            it = QListWidgetItem(f"{os.path.basename(p.rstrip('/' + os.sep))}   ·   {os.path.dirname(p)}")
            it.setData(Qt.ItemDataRole.UserRole, p)
            it.setToolTip(p)
            self.recent.addItem(it)
        for x in (self.recent, self.recent_title):
            x.setVisible(bool(paths))
