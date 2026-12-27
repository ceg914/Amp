"""함께 도는 작업 프로세스끼리 CPU 스레드를 나눈다 (v0.7.6.1). Qt 비의존.

PyTorch는 프로세스마다 코어 수만큼 스레드를 쓴다. 둘이 함께 돌면 스레드가 코어보다 많아지고, 스레드들이 서로를 기다리느라 훨씬 느려진다.
4코어에서 Whisper turbo의 인코더 한 번이 혼자 4.3초, 둘이 4스레드씩 쓰면 89.5초, 2스레드씩 쓰면 7.8초였다 (docs/eval_v080/timing.md).

- 작업 프로세스마다 임시 폴더에 작은 파일 하나를 두고 2초마다 시각을 새로 적는다. 그 파일의 수가 함께 도는 작업의 수다. 앱을 둘 켜도 서로 보인다
- 계산하는 쪽은 층 하나를 시작할 때마다 몫(처음 스레드 수 ÷ 작업 수)이 바뀌었는지 보고 바꾼다. 다른 작업이 끝나면 도로 늘어난다
- 파일을 만들지 못하면 나누지 않고 하던 대로 돈다. 사용자가 OMP_NUM_THREADS로 정한 수를 넘지 않는다
"""

from __future__ import annotations

import os
import tempfile
import threading
import time
from pathlib import Path

BEAT_S, DEAD_S = 2.0, 15.0
FOLDER = "sonatlas-workers"


CURRENT: "Share | None" = None  # 이 작업 프로세스의 것. 작업 프로세스가 아니면(시험, 도구) None이라 아무것도 나누지 않는다


class Share:
    def __init__(self, folder: str | os.PathLike | None = None, beat: float = BEAT_S) -> None:
        self.dir = Path(folder or os.environ.get("SONATLAS_WORKERS_DIR") or Path(tempfile.gettempdir()) / FOLDER)
        self.me = self.dir / f"{os.getpid()}-{threading.get_ident()}.run"
        self.beat, self.n, self.seen = beat, 1, 1  # n: 지금 함께 도는 수, seen: 가장 많았던 때
        self.full: int | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "Share":
        global CURRENT
        CURRENT = self
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            self.me.write_bytes(b"")
        except OSError:
            return self
        self.count()
        self._thread = threading.Thread(target=self._watch, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_e) -> None:
        global CURRENT
        CURRENT = None
        self._stop.set()
        if self._thread is not None:
            self._thread.join(self.beat)
        try:
            self.me.unlink()
        except OSError:
            pass

    def _watch(self) -> None:
        while not self._stop.wait(self.beat):
            self.count()

    def count(self) -> int:
        """살아 있는 작업의 수. 갑자기 꺼진 프로세스의 파일은 시각이 오래되어 세지 않고, 치운다."""
        try:
            os.utime(self.me)
            now, n = time.time(), 0
            for p in self.dir.glob("*.run"):
                try:
                    age = now - p.stat().st_mtime
                    if age < DEAD_S:
                        n += 1
                    elif age > 100 * DEAD_S:
                        p.unlink()
                except OSError:
                    pass
            self.n = max(1, n)
        except OSError:
            self.n = 1
        self.seen = max(self.seen, self.n)
        return self.n

    def apply(self, *_a) -> None:
        """계산하는 스레드에서 부른다. 몫이 그대로면 아무것도 하지 않는다."""
        import torch

        if self.full is None:
            self.full = torch.get_num_threads()
        want = max(1, self.full // self.n)
        if torch.get_num_threads() != want:
            torch.set_num_threads(want)


def attach(*layers) -> None:
    """층마다 시작하기 전에 몫을 확인하게 한다. CPU로 돌 때만 부른다."""
    if CURRENT is not None:
        share = CURRENT
        for m in layers:
            m.register_forward_pre_hook(lambda _m, _x: share.apply())
        share.apply()


def record() -> dict:
    """실행 기록에 남길 것: 함께 돈 작업의 가장 큰 수와 처음 스레드 수."""
    return {} if CURRENT is None else {"workers_seen": CURRENT.seen, "threads": CURRENT.full}
