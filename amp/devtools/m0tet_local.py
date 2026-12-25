"""개발·평가용: 받아 둔 M0TET 폴더로 실제 모델을 부른다 (v0.7.4.4). 앱은 이 파일을 쓰지 않는다.

폴더는 환경 변수 SONATLAS_M0TET_DIR로 알려 준다. 가중치는 저장소에 없고 내려받지도 않는다."""

from __future__ import annotations

import os
from functools import lru_cache

ENV = "SONATLAS_M0TET_DIR"


def folder() -> str:
    """환경 변수가 가리키는 linear 폴더. 없거나 깨졌으면 ModelError."""
    from amp.engine.harmony.m0tet import require

    return require(os.environ.get(ENV, "")).path


@lru_cache(maxsize=1)
def network():
    from amp.engine.harmony import m0tet_model as MM

    return MM.load(folder())


def analyze_array(y, sr: int, settings, start: float | None = None, end: float | None = None):
    """설정의 백엔드가 M0TET이면 불러 둔 모델로, 아니면 내장 방식으로 분석한다. 둘 다 앱이 쓰는 함수다."""
    if settings.backend != "m0tet":
        from amp.engine.harmony import analysis as HA

        return HA.analyze_array(y, sr, settings, start, end)
    from amp.engine.harmony import m0tet_model as MM

    return MM.analyze_array(y, sr, settings, start, end, net=network())
