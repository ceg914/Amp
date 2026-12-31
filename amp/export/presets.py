"""내보내기 설정 한 벌과 프리셋 (v0.7.4.2). Qt 비의존.

설정은 세 층이다. 뒤엣것이 있으면 앞엣것을 덮는다.
1. 프로그램 기본값 (0.7.4.1과 같은 Legacy)  2. 내 기본 설정 (사용자 전역)  3. 프로젝트 설정 (``<프로젝트>/export_settings.json``)
창에서 바꾸는 것은 내보내거나 저장하기 전까지 그 창에만 있다. 설정을 저장해도 분석·편집 파일은 다시 쓰지 않는다.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

from amp.audio import voice_guide as VG
from amp.core.errors import ProjectFormatError
from amp.core.fileio import atomic_write_bytes
from amp.core.ids import new_id
from amp.export import harmony_export as X
from amp.export import sung
from amp.export import synth_prep as SP
from amp.export.synth_prep import GUIDED, STRICT, SynthPrep
from amp.project import schema

SINGLE, HARMONY = "single", "harmony"  # 메인 보컬 창 / 화음 성부 창
SINGLE_FORMATS = ("ustx", "ufdata", "midi", "musicxml", "json", "csv", "lrc")
HARMONY_FORMATS = (*X.LABELS, *X.LYRIC_LABELS)
CSV_TABLES = tuple(X.CSV_TABLES)

ORIGINAL_FIDELITY, NATURAL, CLEAN, VOX, OPENUTAU, LEGACY_PRESET = "original", "natural", "clean", "vox_factory", "openutau", "legacy"


@dataclass(frozen=True)
class Settings:
    """창에서 고른 것 한 벌. 단일 보컬과 화음 성부가 같은 자료형을 쓰고, 각자 쓰는 항목만 읽는다."""

    preset: str = LEGACY_PRESET  # 마지막으로 고른 프리셋 id
    fmt: str = "ustx"  # 메인 보컬
    formats: tuple[str, ...] = ("midi", "json")  # 화음 성부 (여러 개)
    combined: bool = True
    individual: bool = True
    prep: bool = True  # 음표 정리를 켰는가
    synth: SynthPrep = field(default_factory=SynthPrep)
    lyrics: bool = True
    pitch: str = "none"  # none / simple / detailed
    vibrato: str = "none"  # none / params
    transpose: int = 0
    encoding: str = "utf-8"
    extend_ufdata: str = "-"
    extend_midi: str = ""
    lrc_words: bool = False
    sing_as: str = "text"  # 음표에 적는 가사: text / reading (v0.7.6)
    score_time: str = "bars"  # MusicXML: bars / clock (v0.8.5)
    source: str = "user"  # 메인 보컬: user / auto / reference
    timeline: str = "original"  # 화음 성부: original / region
    csv_tables: tuple[str, ...] = CSV_TABLES
    guide_mode: str = "pitch"
    timbre: str = "soft"


# 프리셋이 정하는 항목. 조옮김·음표 출처·고른 성부는 곡마다 다르므로 넣지 않는다
PRESET_FIELDS = ("fmt", "formats", "combined", "individual", "prep", "synth", "lyrics", "pitch", "vibrato", "encoding", "extend_ufdata", "extend_midi",
                 "lrc_words", "sing_as", "score_time", "timeline", "csv_tables")

_CHOICES = {"fmt": SINGLE_FORMATS, "sing_as": tuple(sung.LABELS), "score_time": ("bars", "fine", "clock"), "pitch": ("none", "simple", "detailed"), "vibrato": ("none", "params"), "encoding": ("utf-8", "cp949"),
            "extend_ufdata": ("-", "+", ""), "extend_midi": ("-", "+", ""), "source": ("user", "auto", "reference"), "timeline": tuple(X.TIMELINE_LABELS),
            "guide_mode": tuple(VG.MODES), "timbre": tuple(VG.TIMBRES)}
_MANY = {"formats": HARMONY_FORMATS, "csv_tables": (*CSV_TABLES, *X.CSV_EXTRA)}
_SYNTH_CHOICES = {"method": tuple(SP.METHOD_LABELS), "edit_level": tuple(SP.LEVEL_LABELS), "link": tuple(SP.LINK_LABELS), "join": tuple(SP.JOIN_LABELS),
                  "grid_beats": tuple(v for v, _l in SP.GRID_CHOICES)}
_SYNTH_MAX = {"min_note_s": 0.3, "legato_gap_s": 1.0, "other_gap_s": 1.0, "flex_extend_s": 0.5}


def _read(cls, d: object, choices: Mapping, limits: Mapping) -> dict:
    """읽을 수 있는 항목만. 모르는 항목·틀린 값은 버리고 기본값을 쓰게 한다."""
    out: dict = {}
    if not isinstance(d, Mapping):
        return out
    default = cls()
    for f in fields(cls):
        if f.name not in d:
            continue
        v, cur = d[f.name], getattr(default, f.name)
        if f.name in choices:
            if isinstance(v, (str, int, float)) and not isinstance(v, bool) and v in choices[f.name]:
                out[f.name] = type(cur)(v)
        elif isinstance(cur, bool):
            if isinstance(v, bool):
                out[f.name] = v
        elif isinstance(cur, (int, float)):
            if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v:
                hi = limits.get(f.name, 24)
                out[f.name] = type(cur)(min(hi, max(0.0 if f.name in limits else -hi, v)))
        elif isinstance(cur, tuple):
            if isinstance(v, (list, tuple)):
                out[f.name] = tuple(x for x in _MANY[f.name] if x in v)
        elif isinstance(cur, str) and isinstance(v, str):
            out[f.name] = v[:200]
    return out


def synth_from_dict(d: object) -> SynthPrep:
    return SynthPrep(**_read(SynthPrep, d, _SYNTH_CHOICES, _SYNTH_MAX))


def values_from_dict(d: object) -> dict:
    out = _read(Settings, {k: v for k, v in d.items() if k != "synth"} if isinstance(d, Mapping) else d, _CHOICES, {})
    if isinstance(d, Mapping) and isinstance(d.get("synth"), Mapping):
        out["synth"] = synth_from_dict(d["synth"])
    return out


def to_dict(s: Settings) -> dict:
    d = asdict(s)
    return {k: list(v) if isinstance(v, tuple) else v for k, v in d.items()}


def program_default(kind: str) -> Settings:
    """0.7.4.1의 창이 열릴 때 값: 메인 보컬은 정리가 켜져 있고, 화음 성부는 꺼져 있다."""
    return Settings(prep=kind == SINGLE)


# --- 프리셋 -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Preset:
    id: str
    name: str
    values: Mapping[str, object]  # Settings 항목 가운데 이 프리셋이 정하는 것
    about: str = ""
    builtin: bool = True

    def apply(self, s: Settings) -> Settings:
        return replace(s, **self.values, preset=self.id)

    def matches(self, s: Settings) -> bool:
        return all(getattr(s, k) == v for k, v in self.values.items())


def _guided(**k) -> SynthPrep:
    return SynthPrep(method=GUIDED, edit_level=STRICT, **k)


def builtins(kind: str) -> tuple[Preset, ...]:
    base = program_default(kind)
    P = Preset
    return (
        P(ORIGINAL_FIDELITY, "Original Fidelity — 분석 그대로",
          {"prep": True, "synth": _guided(min_note_s=0.0, legato_gap_s=0.0, other_gap_s=0.0, grid_beats=0.0, align_bars=False, split_syllables=False)},
          "빈틈 메우기·짧은 음표 합치기·격자 맞춤을 모두 끕니다. 음원 0초가 파일의 0초입니다. 음절 나누기와 피치는 필요하면 켜세요. "
          "한 트랙에 겹친 음이 있으면 앞 음의 끝만 줄입니다. MusicXML은 형식 자체가 16분음표 격자이고, MIDI·UFData·USTX는 박을 480칸으로 나눈 틱에 맞춰 적습니다."),
        P(NATURAL, "Vocal Synthesis — Natural",
          {"prep": True, "synth": _guided(min_note_s=0.0, legato_gap_s=0.30, other_gap_s=0.06, protect_breath=True)},
          "호흡과 쉼표를 지키고, 같은 음절이 이어지는 빈틈부터 잇습니다. 멜리스마와 다시 발음한 음은 따로 남깁니다. 고친 음표는 그대로 두고 격자에 맞추지 않습니다."),
        P(CLEAN, "Vocal Synthesis — Clean",
          {"prep": True, "synth": _guided(min_note_s=0.10, legato_gap_s=0.30, other_gap_s=0.12, protect_breath=True)},
          "Natural에 더해 100ms보다 짧은 가사 없는 조각을 이웃에 합치고, 다른 음절 사이의 짧은 빈틈도 소리가 이어지면 조금 더 메웁니다. 격자 맞춤은 필요하면 켜세요."),
        P(VOX, "VOX Factory",
          {"fmt": "ufdata", "formats": ("ufdata",), "combined": False, "individual": True, "prep": True, "lyrics": True, "pitch": "none", "vibrato": "none",
           "extend_ufdata": "-", "synth": _guided(min_note_s=0.10, legato_gap_s=0.30, other_gap_s=0.30, link=SP.LENGTH, split_syllables=True)},
          "한 음표에 한 음절, UFData, 성부마다 파일 하나. 확인한 것: 단일 트랙 UFData의 음표와 가사가 VOX Factory에서 열림. "
          "확인하지 못한 것: 여러 트랙 파일, 피치 곡선(넣은 파일은 생성이 실패한 적이 있어 뺍니다), 이 버전에서 새로 정리한 결과의 음질."),
        P(OPENUTAU, "OpenUtau",
          {"fmt": "ustx", "formats": ("ustx",), "prep": True, "lyrics": True, "extend_midi": "-",
           "synth": _guided(min_note_s=0.0, legato_gap_s=0.50, other_gap_s=0.06, link=SP.SAME, split_syllables=True)},
          "USTX로 내보냅니다. 이어 부르는 음은 '+~'로 앞 음절에 잇습니다. 피치와 비브라토는 '피치 표현'에서 고르세요. "
          "OpenUtau 공개 소스의 불러오기 코드로 확인한 범위이며, 가수·phonemizer마다 결과가 다릅니다."),
        P(LEGACY_PRESET, "Legacy — 0.7.4.1과 같은 출력", {"prep": base.prep, "synth": SynthPrep()},
          "0.7.4.1과 같은 설정이면 같은 파일을 만듭니다. 보호 구간을 보지 않고 빈틈의 길이만으로 잇습니다."),
    )


def custom(name: str, s: Settings) -> Preset:
    """지금 설정으로 만든 사용자 프리셋."""
    return Preset(f"user_{new_id()}", name.strip()[:60] or "새 프리셋", {k: getattr(s, k) for k in PRESET_FIELDS}, "", False)


def preset_to_dict(p: Preset) -> dict:
    vals = to_dict(p.apply(Settings()))
    return schema.stamp(schema.EXPORT_PRESET, {"id": p.id, "name": p.name, "about": p.about, "values": {k: vals[k] for k in p.values}})


def preset_from_dict(d: object, fresh_id: bool = False) -> Preset:
    """형식이 틀리면 ProjectFormatError. fresh_id: 가져올 때 (있던 프리셋을 덮지 않는다)."""
    d, _ = schema.migrate(schema.EXPORT_PRESET, d)
    vals = {k: v for k, v in values_from_dict(d.get("values")).items() if k in PRESET_FIELDS}
    if not vals:
        raise ProjectFormatError("내보내기 프리셋 파일에 읽을 수 있는 설정이 없습니다.")
    pid = str(d.get("id") or "")
    if fresh_id or not pid.startswith("user_"):
        pid = f"user_{new_id()}"
    return Preset(pid, str(d.get("name") or "가져온 프리셋").strip()[:60], vals, str(d.get("about") or "")[:500], False)


def write_preset(p: Preset, path: str | os.PathLike) -> None:
    atomic_write_bytes(path, json.dumps(preset_to_dict(p), ensure_ascii=False, indent=1).encode("utf-8"))


def read_preset(path: str | os.PathLike) -> Preset:
    try:
        if os.path.getsize(path) > 1_000_000:
            raise ProjectFormatError("내보내기 프리셋 파일이 아닙니다.")
        d = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (ValueError, UnicodeDecodeError, RecursionError):
        raise ProjectFormatError("내보내기 프리셋 파일을 읽을 수 없습니다. JSON 형식이 아닙니다.") from None
    return preset_from_dict(d, fresh_id=True)


def dump_presets(ps: list[Preset]) -> str:
    return json.dumps([preset_to_dict(p) for p in ps], ensure_ascii=False)


def load_presets(text: object) -> tuple[list[Preset], list[object]]:
    """(읽은 프리셋, 읽지 못해 그대로 둘 항목). 하나가 깨져도 나머지는 읽고, 더 새로운 버전의 것도 버리지 않는다."""
    try:
        raw = json.loads(text) if isinstance(text, str) and text else []
    except ValueError:
        return [], []
    out, kept = [], []
    for d in raw if isinstance(raw, list) else []:
        try:
            out.append(preset_from_dict(d))
        except ProjectFormatError:
            kept.append(d)
    return out, kept


# --- 프로젝트 설정 파일 ---------------------------------------------------------------------


@dataclass
class ProjectSettings:
    """프로젝트 하나의 내보내기 설정. 창마다 한 벌, 화음 구간마다 뺀 성부."""

    single: Settings | None = None
    harmony: Settings | None = None
    excluded: dict[str, tuple[str, ...]] = field(default_factory=dict)  # 구간 id → 내보내지 않을 성부 id
    presets: list[Preset] = field(default_factory=list)  # 이 프로젝트가 쓰는 사용자 프리셋 사본 (다른 PC에서 열어도 이름과 값이 남게)
    writable: bool = True  # 더 새로운 버전이 쓴 파일이면 False (덮어쓰지 않는다)
    problem: str = ""

    def get(self, kind: str) -> Settings | None:
        return self.single if kind == SINGLE else self.harmony


def load_project(path: Path) -> ProjectSettings:
    """없으면 빈 설정. 읽지 못해도 프로젝트를 여는 데는 지장이 없다."""
    if not path.exists():
        return ProjectSettings()
    try:
        d, _ = schema.migrate(schema.EXPORT_SETTINGS, json.loads(path.read_text(encoding="utf-8")))
    except ProjectFormatError as e:
        newer = "더 새로운 버전" in str(e)
        return ProjectSettings(writable=not newer, problem=str(e))
    except (OSError, ValueError, UnicodeDecodeError, RecursionError):
        return ProjectSettings(problem="내보내기 설정 파일을 읽을 수 없어 기본 설정으로 시작합니다.")
    out = ProjectSettings()
    for kind in (SINGLE, HARMONY):
        if isinstance(d.get(kind), dict):
            setattr(out, kind, replace(program_default(kind), **values_from_dict(d[kind])))
    ex = d.get("excluded_voices")
    if isinstance(ex, dict):
        out.excluded = {str(k): tuple(str(x) for x in v) for k, v in ex.items() if isinstance(v, list)}
    out.presets, _ = load_presets(json.dumps(d.get("presets") or []))
    return out


def save_project(path: Path, s: ProjectSettings) -> bool:
    """이 파일 하나만 쓴다. 더 새로운 버전의 파일은 건드리지 않고, 읽지 못한 파일은 이름을 바꿔 남긴다."""
    if not s.writable:
        return False
    if s.problem and path.exists():
        keep = path.with_name(path.stem + ".broken.json")
        if not keep.exists():
            shutil.copy2(path, keep)
    body = {k: to_dict(v) for k in (SINGLE, HARMONY) if (v := s.get(k)) is not None}
    body["excluded_voices"] = {k: list(v) for k, v in s.excluded.items() if v}
    body["presets"] = [preset_to_dict(p) for p in s.presets]
    atomic_write_bytes(path, json.dumps(schema.stamp(schema.EXPORT_SETTINGS, body), ensure_ascii=False, indent=1).encode("utf-8"))
    s.problem = ""
    return True


def settings_from_json(text: object, kind: str) -> Settings | None:
    """전역 기본 설정 (QSettings의 글자)."""
    try:
        d = json.loads(text) if isinstance(text, str) and text else None
    except ValueError:
        return None
    return replace(program_default(kind), **values_from_dict(d)) if isinstance(d, dict) else None


def settings_to_json(s: Settings) -> str:
    return json.dumps(to_dict(s), ensure_ascii=False)

