"""내보내기 설정과 프리셋을 어디에 두는지 (v0.7.4.2).

- 사용자 프리셋·내 기본 설정: 사용자 설정(QSettings). 프로젝트와 무관하다
- 프로젝트 설정: ``<프로젝트>/export_settings.json`` 하나. 분석·편집 파일과 저장 표시(●)는 건드리지 않는다
- 창에서 바꾼 값: 내보내거나 '저장'을 고르기 전까지 그 창에만 있다
"""

from __future__ import annotations

import json
import logging

from amp.core.errors import AmpError
from amp.export import presets as P

log = logging.getLogger(__name__)
PRESETS_KEY = "export/presets"
DEFAULT_KEY = "export/defaults/{}"
PROJECT_SOURCE, USER_SOURCE, PROGRAM_SOURCE = "이 프로젝트에 저장된 설정", "내 기본 설정", "프로그램 기본값 (0.7.4.1과 같음)"


class ExportSettingsStore:
    def __init__(self, window) -> None:
        self.w = window
        self._root = None
        self._project = P.ProjectSettings()

    # --- 사용자 프리셋 ---------------------------------------------------------------

    def _load(self) -> tuple[list[P.Preset], list]:
        return P.load_presets(self.w.settings.value(PRESETS_KEY, ""))

    def _save(self, ps: list[P.Preset], kept: list) -> None:
        self.w.settings.setValue(PRESETS_KEY, json.dumps([P.preset_to_dict(p) for p in ps] + kept, ensure_ascii=False))
        self.w.settings.sync()

    def custom(self) -> list[P.Preset]:
        return self._load()[0]

    def presets(self, kind: str) -> list[P.Preset]:
        mine = self.custom()
        have = {p.id for p in mine}
        return [*P.builtins(kind), *mine, *(p for p in self.project().presets if p.id not in have)]

    def put(self, p: P.Preset) -> None:
        ps, kept = self._load()
        self._save([p if x.id == p.id else x for x in ps] if any(x.id == p.id for x in ps) else [*ps, p], kept)

    def delete(self, pid: str) -> None:
        ps, kept = self._load()
        self._save([x for x in ps if x.id != pid], kept)

    # --- 설정 ----------------------------------------------------------------------

    def project(self) -> P.ProjectSettings:
        folder = self.w.session.folder
        root = folder.root if folder is not None else None
        if root != self._root:
            self._root = root
            self._project = P.load_project(folder.paths.export_settings_json) if folder is not None else P.ProjectSettings()
        return self._project

    def load(self, kind: str) -> tuple[P.Settings, str]:
        """창을 열 때 쓸 설정과 그 출처."""
        s = self.project().get(kind)
        if s is not None:
            return s, PROJECT_SOURCE
        s = P.settings_from_json(self.w.settings.value(DEFAULT_KEY.format(kind), ""), kind)
        return (s, USER_SOURCE) if s is not None else (P.program_default(kind), PROGRAM_SOURCE)

    def save_project(self, kind: str, s: P.Settings, excluded: tuple[str, tuple[str, ...]] | None = None) -> str:
        """프로젝트 설정 파일만 쓴다. 실패해도 내보내기를 막지 않고 이유를 돌려준다."""
        folder = self.w.session.folder
        if folder is None:
            return "열린 프로젝트가 없습니다."
        p = self.project()
        if not p.writable:
            return p.problem
        setattr(p, "single" if kind == P.SINGLE else "harmony", s)
        if excluded is not None:
            p.excluded[excluded[0]] = excluded[1]
        used = {x.preset for x in (p.single, p.harmony) if x is not None}
        known = {x.id: x for x in [*p.presets, *self.custom()]}
        p.presets = [known[i] for i in sorted(used) if i in known]
        try:
            P.save_project(folder.paths.export_settings_json, p)
        except (AmpError, OSError) as e:
            log.warning("내보내기 설정을 저장하지 못했습니다: %s", e)
            return f"내보내기 설정을 저장하지 못했습니다: {e}"
        return ""

    def save_default(self, kind: str, s: P.Settings) -> None:
        self.w.settings.setValue(DEFAULT_KEY.format(kind), P.settings_to_json(s))
        self.w.settings.sync()

    def clear_default(self, kind: str) -> None:
        self.w.settings.remove(DEFAULT_KEY.format(kind))
        self.w.settings.sync()
