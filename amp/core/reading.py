"""한 번 다시 그리는 동안 같은 파일을 되풀이해 읽지 않게 한다.

프로젝트를 열면 여러 화면이 저마다 분리 결과 목록과 설치된 패키지의 버전을 찾는다. ``once()`` 안에서는
``remember()``가 처음 읽은 값을 돌려준다. 블록이 끝나면 버리므로 다음에는 다시 읽는다.
파일을 바꾸는 쪽은 ``changed()``를 부른다. 어느 스레드에서 불러도 그 전에 읽은 값은 쓰지 않는다.
"""

from __future__ import annotations

import itertools
import threading
from contextlib import contextmanager
from typing import Callable, Hashable, Iterator, TypeVar

T = TypeVar("T")
_local = threading.local()  # 블록을 연 스레드만 기억한 값을 쓴다
_count = itertools.count(1)
_version = 0


def changed() -> None:
    """파일을 바꿨다: 지금까지 기억한 값을 모두 버린다."""
    global _version
    _version = next(_count)


@contextmanager
def once() -> Iterator[None]:
    if getattr(_local, "memo", None) is not None:  # 이미 블록 안이면 바깥 것을 같이 쓴다
        yield
        return
    _local.memo = {}
    try:
        yield
    finally:
        _local.memo = None


def remember(key: Hashable, read: Callable[[], T]) -> T:
    """``once()`` 안이면 key마다 한 번만 읽는다. 밖이면 늘 읽는다. 읽다 난 오류는 기억하지 않는다."""
    memo = getattr(_local, "memo", None)
    if memo is None:
        return read()
    hit = memo.get(key)
    if hit is None or hit[0] != _version:
        at = _version  # 읽는 사이에 바뀌면 다음에 다시 읽는다
        hit = memo[key] = (at, read())
    return hit[1]
