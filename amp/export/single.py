"""메인 보컬 한 성부 내보내기 (v0.7.4.2): 어떤 형식이든 저장할 바이트를 먼저 만든다. Qt 비의존."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import replace

from amp.core.model import Project
from amp.core.protect import ProtectState, Span
from amp.export import formats as F
from amp.export import lyric_check as LC
from amp.export import ufdata, ustx
from amp.export.common import ExportOptions, pick_notes
from amp.export.files import OutFile


def snapshot(project: Project, spans: Iterable[Span] | None = None) -> Project:
    """작업 스레드에 넘길 사본. 음표 목록만 바뀔 수 있는 객체라 복사하고 나머지는 불변이다. spans: 지금 적용되는 보호 구간."""
    return replace(project, score=project.score.copy(), protect=project.protect if spans is None else ProtectState(tuple(spans)))


def build(kind: str, project: Project, opts: ExportOptions, name: str = "SONATLAS", durations: Mapping | None = None, groups: Mapping | None = None) -> list[OutFile]:
    """형식 하나. CSV는 음표 표와 음절 표 두 개를 돌려준다."""
    if kind == "ustx":
        return [ustx.build_file(project, opts, name)]
    if kind == "ufdata":
        return [ufdata.build_file(project, opts, name)]
    if kind == "midi":
        return [F.build_midi(project, opts)]
    if kind == "musicxml":
        return [F.build_musicxml(project, opts, title=name)]
    if kind == "json":
        return [F.build_json(project, opts, {"melisma": [r for g in (groups or {}).values() if (r := g.melisma_record()) is not None]})]
    if kind == "csv":
        return F.build_csv(project, opts, dict(durations or {}), dict(groups or {}))
    if kind == "lrc":
        return [F.build_lrc(project, opts, title=name)]
    raise ValueError(f"알 수 없는 형식: {kind}")


def lyric_issues(kind: str, project: Project, opts: ExportOptions, files: list[OutFile]) -> list[LC.Issue]:
    """이 파일에서 빠지거나 확인이 필요한 가사 (연결 점검 + 만든 파일을 다시 읽은 결과)."""
    return LC.for_project(project, pick_notes(project, opts)[0], kind, opts) + LC.for_files(files)
