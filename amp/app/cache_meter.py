"""캐시 폴더의 용량을 화면 밖에서 잰다.

v0.9.9까지는 음표를 고를 때마다 화면을 그리는 스레드가 캐시 폴더를 모두 훑었다. 캐시가 쌓일수록 클릭이 느려졌다.
이제 프로젝트를 열거나 작업이 끝나거나 캐시를 비웠을 때만 재고, 잰 값은 신호로 알린다.
"""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import QObject, QRunnable, QThreadPool, QTimer, Signal

from amp.engine.cache import AnalysisCache

WAIT_MS = 300  # 작업이 잇달아 끝나면 한 번만 잰다


class _Walk(QRunnable):
    def __init__(self, meter: "CacheMeter", root: Path) -> None:
        super().__init__()
        self.meter, self.root = meter, root

    def run(self) -> None:
        try:
            size = AnalysisCache(self.root).size_bytes()
        except OSError:  # 재는 사이에 폴더가 없어졌다
            size = None
        try:
            self.meter._measured.emit(self.root, size)
        except RuntimeError:  # 창이 먼저 닫혔다
            pass


class CacheMeter(QObject):
    changed = Signal(object)  # 바이트 수. 아직 모르거나 프로젝트가 없으면 None
    _measured = Signal(object, object)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.root: Path | None = None
        self.size: int | None = None
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._running = self._again = False
        self._timer = QTimer(self, singleShot=True, interval=WAIT_MS)
        self._timer.timeout.connect(self._measure)
        self._measured.connect(self._done)

    def watch(self, root: str | os.PathLike | None) -> None:
        """잴 폴더를 정한다. 같은 폴더면 아무 일도 하지 않는다."""
        root = None if root is None else Path(root)
        if root == self.root:
            return
        self.root = root
        self._set(None)
        self.soon()

    def soon(self) -> None:
        """캐시가 바뀌었을 수 있다: 조금 뒤에 다시 잰다."""
        if self.root is not None:
            self._timer.start()

    def _measure(self) -> None:
        if self.root is None:
            return
        if self._running:
            self._again = True
            return
        self._running = True
        self._pool.start(_Walk(self, self.root))

    def _done(self, root: Path, size: int | None) -> None:
        self._running = False
        if root == self.root:
            self._set(size)
        if self._again or root != self.root:
            self._again = False
            self.soon()

    def _set(self, size: int | None) -> None:
        if size != self.size:
            self.size = size
            self.changed.emit(size)
