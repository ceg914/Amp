"""프로젝트 폴더 구조와 이름 규칙.

    SONATLAS Projects/
    └── <프로젝트 이름>/
        ├── original.<ext>          원본 사본 (복사 방식일 때만)
        ├── stems/                  분리 결과 (정식 결과, 원본과 같은 시간축)
        │   ├── vocals.wav
        │   ├── instrumental.wav
        │   └── stems.json          분리 결과 목록·검증 정보
        ├── analysis/               분석 결과 (정식 결과 + 사용자 편집)
        │   ├── pitch.json
        │   ├── notes.json           음표 (자동 분석 원본 + 사용자 편집본). 가사를 모른다
        │   ├── tempo.json
        │   ├── lyrics.json          가사 텍스트·언어·자동 인식 원본 (STEP 3)
        │   └── alignment.json       음절 시간·음절↔음표 연결 (STEP 3)
        ├── cache/                  다시 만들 수 있는 중간 결과 (지워도 안전)
        ├── exports/                사용자가 내보낸 파일
        ├── backup/                 마이그레이션 전 백업
        └── project.json            프로젝트 상태
"""

from __future__ import annotations

import os
import re
import unicodedata
from pathlib import Path

PROJECT_FILE = "project.json"
STEMS_DIR = "stems"
ANALYSIS_DIR = "analysis"
CACHE_DIR = "cache"
EXPORTS_DIR = "exports"
BACKUP_DIR = "backup"
LOCK_FILE = ".sonatlas.lock"
DEFAULT_ROOT_NAME = "SONATLAS Projects"
MAX_NAME_LEN = 80  # Windows 경로 길이 제한(260자)을 고려한 폴더 이름 상한

_INVALID = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


class ProjectPaths:
    def __init__(self, root: str | os.PathLike) -> None:
        self.root = Path(root)

    @property
    def project_json(self) -> Path:
        return self.root / PROJECT_FILE

    @property
    def stems(self) -> Path:
        return self.root / STEMS_DIR

    @property
    def analysis(self) -> Path:
        return self.root / ANALYSIS_DIR

    @property
    def pitch_json(self) -> Path:
        return self.analysis / "pitch.json"

    @property
    def notes_json(self) -> Path:
        return self.analysis / "notes.json"

    @property
    def tempo_json(self) -> Path:
        return self.analysis / "tempo.json"

    @property
    def lyrics_json(self) -> Path:
        return self.analysis / "lyrics.json"

    @property
    def alignment_json(self) -> Path:
        return self.analysis / "alignment.json"

    @property
    def review_json(self) -> Path:
        return self.analysis / "review.json"

    @property
    def reference_json(self) -> Path:
        return self.analysis / "reference_score.json"

    @property
    def hybrid_json(self) -> Path:
        """v0.6: Hybrid 보컬 구간 계획 (구간마다 고른 분리 모델)."""
        return self.analysis / "hybrid.json"

    @property
    def suggestions_json(self) -> Path:
        """v0.6: 교정 제안과 사용자 처리 상태."""
        return self.analysis / "suggestions.json"

    @property
    def bass_json(self) -> Path:
        """v0.6.3: 베이스 TAB (옵션, 베이스 자동 분석·피치, 사용자 작업본)."""
        return self.analysis / "bass.json"

    @property
    def protect_json(self) -> Path:
        """v0.7.4.2: 메인 보컬의 보호 구간 (사용자가 정한 호흡·쉼표·프레이즈 경계)."""
        return self.analysis / "protect.json"

    @property
    def export_settings_json(self) -> Path:
        """v0.7.4.2: 이 프로젝트의 내보내기 설정. 분석·편집 데이터와 따로 쓴다."""
        return self.root / "export_settings.json"

    @property
    def harmony(self) -> Path:
        """v0.7.4: 화음 구간 분석 (manifest.json, region_NNN/region.json, region_NNN/results/)."""
        return self.analysis / "harmony"

    @property
    def scores(self) -> Path:
        """가져온 악보 파일 사본 (프로젝트를 옮겨도 다시 읽을 수 있게 복사해 둔다)."""
        return self.root / "scores"

    @property
    def cache(self) -> Path:
        return self.root / CACHE_DIR

    @property
    def exports(self) -> Path:
        return self.root / EXPORTS_DIR

    @property
    def backup(self) -> Path:
        return self.root / BACKUP_DIR

    @property
    def lock(self) -> Path:
        return self.root / LOCK_FILE

    def ensure_dirs(self) -> None:
        for d in (self.stems, self.analysis, self.cache, self.exports):
            d.mkdir(parents=True, exist_ok=True)


def sanitize_name(name: str) -> str:
    """Windows에서 쓸 수 있는 폴더 이름으로 바꾼다. 한글·공백·대부분의 특수문자는 그대로 둔다."""
    name = unicodedata.normalize("NFC", name).strip()
    name = _INVALID.sub("_", name)
    name = name.rstrip(" .")
    if not name:
        name = "Untitled"
    if name.split(".")[0].upper() in _RESERVED:
        name = f"_{name}"
    return name[:MAX_NAME_LEN].rstrip(" .") or "Untitled"


def unique_folder(parent: str | os.PathLike, name: str) -> Path:
    """parent 안에서 겹치지 않는 폴더 경로. 기존 폴더는 절대 재사용하지 않는다."""
    parent = Path(parent)
    base = sanitize_name(name)
    candidate = parent / base
    n = 2
    while candidate.exists():
        candidate = parent / f"{base} ({n})"
        n += 1
    return candidate


def is_project_folder(path: str | os.PathLike) -> bool:
    return (Path(path) / PROJECT_FILE).is_file()
