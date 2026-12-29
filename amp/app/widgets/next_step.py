"""'다음 할 일' 상자 (v0.9.0): 지금 상태에서 할 일 하나와 단추, 저장 상태."""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from amp.app.widgets.flow import FlowLayout


@dataclass(frozen=True)
class Step:
    text: str
    buttons: tuple[tuple[str, str], ...] = ()  # (글자, 할 일). 첫 번째가 권하는 것


@dataclass(frozen=True)
class Facts:
    opened: bool = False
    audio: bool = False
    original_ok: bool = True
    linked: bool = False
    busy: str = ""
    analyzed: bool = False
    notes: int = 0
    syllables: int = 0
    untimed: int = 0
    checks: int = 0


def step(f: Facts) -> Step | None:
    """상태 하나에 할 일 하나. None이면 시작 화면이 안내한다."""
    if not f.opened:
        return None
    if f.busy:
        return Step(f"{f.busy} 중입니다. 기다리는 동안 들을 수 있습니다. 취소하면 지금까지의 음표와 가사는 그대로입니다.", (("취소", "cancel"),))
    if not f.audio:
        if f.original_ok:
            return Step("음원을 읽고 있습니다.")
        return Step("원본 음원을 찾지 못했습니다. 음표와 가사는 그대로 있습니다.", (("원본 다시 연결…", "relink"),) if f.linked else (("프로젝트 폴더 열기", "folder"),))
    if not f.analyzed and not f.notes:
        return Step("보컬을 분리해 음표로 바꾸세요. 분리해 둔 파일이 있으면 가져와도 됩니다.", (("보컬 분석 실행", "analyze"), ("분리 파일 가져오기…", "stems")))
    if not f.notes:
        return Step("음표를 찾지 못했습니다. 분석 설정을 바꿔 다시 찾거나, 피아노 롤의 빈 곳을 두 번 눌러 직접 넣으세요.", (("분석 설정 보기", "settings"),))
    if not f.syllables:
        return Step(f"음표 {f.notes}개가 있습니다. 들으며 고치고 가사를 넣으세요. 가사 없이 내보내도 됩니다.", (("가사 넣기", "lyrics"), ("내보내기…", "export")))
    if f.untimed:
        return Step(f"가사 {f.syllables}음절 가운데 {f.untimed}음절에 시각이 없습니다.", (("시간 맞추기", "align"), ("가사 보기", "lyrics")))
    if f.checks:
        return Step(f"들으며 확인하세요. 살펴볼 곳이 {f.checks}군데 있습니다. 어긋난 곳은 음표를 고르고 Alt+F를 누르세요.", (("검토 목록", "review"), ("내보내기…", "export")))
    return Step("들으며 확인하세요. 어긋난 곳은 음표를 고르고 Alt+F를 누르세요. 다 됐으면 내보냅니다.", (("내보내기…", "export"), ("검토 목록", "review")))


class NextStepBox(QFrame):
    chosen = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("next_step")
        self.head = QLabel("다음 할 일")
        self.head.setProperty("role", "heading")
        self.text = QLabel("")
        self.text.setWordWrap(True)
        self.keys = ["", ""]
        self.buttons = [QPushButton(), QPushButton()]
        self.buttons[0].setProperty("primary", True)
        self.saved = QLabel("")
        self.saved.setProperty("role", "secondary")
        self.saved.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.save = QPushButton("저장")
        self.save.setToolTip("Ctrl+S")
        self.save.clicked.connect(lambda: self.chosen.emit("save"))
        v = QVBoxLayout(self)
        v.setContentsMargins(8, 8, 8, 8)
        v.setSpacing(6)
        v.addWidget(self.head)
        v.addWidget(self.text)
        flow = FlowLayout()
        for k, b in enumerate(self.buttons):
            b.clicked.connect(lambda _c=False, k=k: self.chosen.emit(self.keys[k]))
            flow.add(b)
        v.addLayout(flow)
        r = QHBoxLayout()
        r.addWidget(self.saved, 1)
        r.addWidget(self.save)
        v.addLayout(r)

    def show_step(self, s: Step | None, dirty: bool, saved_at: str = "") -> None:
        self.setVisible(s is not None)
        if s is None:
            return
        self.text.setText(s.text)
        for k, b in enumerate(self.buttons):
            label, key = s.buttons[k] if k < len(s.buttons) else ("", "")
            self.keys[k] = key
            b.setText(label)
            b.setVisible(bool(label))
        lead = self.keys[0] != "cancel"  # 권하는 일이 아니면 눈에 띄는 색을 쓰지 않는다
        if self.buttons[0].property("primary") is not lead:
            self.buttons[0].setProperty("primary", lead)
            self.buttons[0].style().unpolish(self.buttons[0])
            self.buttons[0].style().polish(self.buttons[0])
        self.saved.setText("● 저장하지 않은 변경 있음" if dirty else f"✓ 저장됨{f' {saved_at}' if saved_at else ''}")
        self.save.setVisible(dirty)
