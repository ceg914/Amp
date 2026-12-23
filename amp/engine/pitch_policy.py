"""분석 목적별 피치 소스 (v0.7.2 Feature A·E). Qt 비의존.

목적마다 어느 피치 결과를 쓸지 정한다. 기본은 모두 pYIN이다 (독립 평가 전에 기본 모델을 바꾸지 않는다).
- 음표 분석: pYIN 고정 (보컬 분석 파이프라인이 쓰는 것과 같은 결과). 다른 모델로 바꾸면 음표 검출 기준을 다시 맞춰야 한다
- 성부 분석: 다중 피치 분석기 고정 (단선율 피치 모델은 두 음을 동시에 내지 못한다)
- 비브라토·발성 경계·피치 이동·음정 비교·멜리스마 보조: 고를 수 있다. 바꾸면 그 분석과 그에 딸린 분석만 다시 한다
- 'composite'는 구간마다 고른 모델을 이은 합성 곡선(실험). 원래 결과는 그대로 두고 따로 저장한다

파일: analysis/pitch_policy.json. 사용자가 고른 값이므로 다시 분석해도 바꾸지 않는다. 읽지 못하면 기본값으로 시작하고
원래 파일은 옆에 남긴다.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, replace
from pathlib import Path

from amp.core.result_meta import now_iso

SCHEMA = "sonatlas.pitch_policy"
SCHEMA_VERSION = 1
FILE_NAME = "pitch_policy.json"
COMPOSITE = "composite"
MULTIPITCH = "multipitch"

PURPOSES = {"notes": "음표 분석", "vibrato": "비브라토", "onsets": "발성 경계", "pitch_change": "피치 이동",
            "intonation": "음정 비교", "voices": "성부 분석", "melisma": "멜리스마 보조"}
FIXED = {"notes": "pyin", "voices": MULTIPITCH}
FIXED_REASON = {"notes": "음표 검출 기준이 pYIN에 맞춰져 있어 바꾸지 않습니다.",
                "voices": "단선율 피치 모델은 겹친 음을 내지 못해 다중 피치 분석기를 씁니다."}
CHOOSABLE = tuple(p for p in PURPOSES if p not in FIXED)
DEFAULT = {"notes": "pyin", "vibrato": "pyin", "onsets": "pyin", "pitch_change": "pyin", "intonation": "pyin",
           "voices": MULTIPITCH, "melisma": "pyin"}
MODELS = ("pyin", "fcpe", "crepe_full", "crepe_tiny", COMPOSITE)

MODES = {"manual": "직접 고르기", "basic": "기본 (모두 pYIN)", "vibrato": "비브라토 자세히", "boundary": "발성 경계 자세히",
         "adaptive": "적응형 추천 (실험)"}
# 프리셋: 목적 → 모델 우선순위 (설치된 것 중 첫째). 앞 모델이 없으면 다음, 모두 없으면 pYIN
PRESETS = {"basic": {}, "vibrato": {"vibrato": ("fcpe", "crepe_full", "crepe_tiny"), "pitch_change": ("fcpe", "crepe_full", "crepe_tiny")},
           "boundary": {"onsets": ("fcpe", "crepe_full")}}
PRESET_REASONS = {
    "basic": "모든 목적에 pYIN을 씁니다. 추가 설치가 필요 없습니다.",
    "vibrato": "외부 모델 곡선으로 비브라토를 찾습니다. 폭은 어느 모델이든 파형에서 다시 재므로, 합성 평가에서는 pYIN과 차이가 거의 없었습니다. "
               "실제 노래에서는 확인하지 않았습니다.",
    "boundary": "발성 경계를 외부 모델의 유성 판정으로 다시 봅니다. 어느 쪽이 정확한지는 평가하지 않았습니다 (비교용).",
}


@dataclass(frozen=True)
class RegionChoice:
    """합성 곡선에서 이 구간에 쓸 모델. origin: user(직접) · recommend(추천을 사용자가 채택)."""

    start: float
    end: float
    model_id: str
    run_id: str = ""
    origin: str = "user"
    reasons: tuple = ()
    created_at: str = ""

    def to_dict(self) -> dict:
        return {"start": round(self.start, 3), "end": round(self.end, 3), "model_id": self.model_id, "run_id": self.run_id,
                "origin": self.origin, "reasons": list(self.reasons), "created_at": self.created_at}


@dataclass(frozen=True)
class PitchPolicy:
    mode: str = "basic"
    sources: dict = field(default_factory=lambda: dict(DEFAULT))
    regions: tuple = ()  # RegionChoice

    def model_for(self, purpose: str) -> str:
        if purpose in FIXED:
            return FIXED[purpose]
        m = self.sources.get(purpose, DEFAULT[purpose])
        return m if m in MODELS else DEFAULT[purpose]

    def with_source(self, purpose: str, model_id: str) -> PitchPolicy:
        if purpose not in PURPOSES:
            raise ValueError(f"알 수 없는 분석 목적: {purpose}")
        if purpose in FIXED:
            raise ValueError(FIXED_REASON[purpose])
        if model_id not in MODELS:
            raise ValueError(f"알 수 없는 피치 모델: {model_id}")
        return replace(self, mode="manual", sources={**self.sources, purpose: model_id})

    def with_preset(self, preset: str, available) -> PitchPolicy:
        src = dict(DEFAULT)
        if preset == "adaptive":
            src.update({p: COMPOSITE for p in ("vibrato", "onsets", "pitch_change", "intonation")})
        for purpose, order in PRESETS.get(preset, {}).items():
            src[purpose] = next((m for m in order if m in available), DEFAULT[purpose])
        return replace(self, mode=preset, sources=src)

    def with_region(self, choice: RegionChoice) -> PitchPolicy:
        """겹치는 이전 선택은 새 구간만큼 잘라 낸다."""
        out = []
        for r in self.regions:
            if r.end <= choice.start or r.start >= choice.end:
                out.append(r)
                continue
            if r.start < choice.start:
                out.append(replace(r, end=choice.start))
            if r.end > choice.end:
                out.append(replace(r, start=choice.end))
        c = choice if choice.created_at else replace(choice, created_at=now_iso())
        return replace(self, regions=tuple(sorted([*out, c], key=lambda r: r.start)))

    def without_region(self, index: int) -> PitchPolicy:
        return replace(self, regions=tuple(r for i, r in enumerate(self.regions) if i != index))

    def models(self, purposes=None) -> tuple[str, ...]:
        """이 목적들에 필요한 피치 모델 (다중 피치 제외, 중복 없음)."""
        return tuple(dict.fromkeys(m for m in (self.model_for(p) for p in (purposes or PURPOSES)) if m != MULTIPITCH))

    def to_dict(self) -> dict:
        return {"schema": SCHEMA, "schema_version": SCHEMA_VERSION, "mode": self.mode, "sources": {p: self.model_for(p) for p in PURPOSES},
                "regions": [r.to_dict() for r in self.regions], "updated_at": now_iso()}


def from_dict(d: dict) -> PitchPolicy:
    src = {p: str((d.get("sources") or {}).get(p, DEFAULT[p])) for p in PURPOSES}
    regs = []
    for r in d.get("regions") or ():
        a, b = float(r["start"]), float(r["end"])
        if b > a:
            regs.append(RegionChoice(a, b, str(r["model_id"]), str(r.get("run_id", "")), str(r.get("origin", "user")),
                                     tuple(r.get("reasons") or ()), str(r.get("created_at", ""))))
    mode = str(d.get("mode", "manual"))
    return PitchPolicy(mode if mode in MODES else "manual", src, tuple(sorted(regs, key=lambda r: r.start)))


def load(analysis_dir: str | Path) -> PitchPolicy:
    p = Path(analysis_dir) / FILE_NAME
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("schema") != SCHEMA or int(d.get("schema_version", 0)) > SCHEMA_VERSION:
            raise ValueError("모르는 형식")
        return from_dict(d)
    except FileNotFoundError:
        return PitchPolicy()
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return PitchPolicy()


def save(analysis_dir: str | Path, policy: PitchPolicy) -> None:
    from amp.core.fileio import atomic_write_json

    d = Path(analysis_dir)
    d.mkdir(parents=True, exist_ok=True)
    p = d / FILE_NAME
    if p.is_file():
        try:
            old = json.loads(p.read_text(encoding="utf-8"))
            ok = old.get("schema") == SCHEMA and int(old.get("schema_version", 0)) <= SCHEMA_VERSION
        except (OSError, ValueError, AttributeError, TypeError):
            ok = False
        if not ok:  # 읽지 못한 파일(손상·새 버전)은 지우지 않고 이름을 바꿔 남긴다
            k = 1
            while (d / f"{FILE_NAME}.unread-{k}").exists():
                k += 1
            os.replace(p, d / f"{FILE_NAME}.unread-{k}")
    atomic_write_json(p, policy.to_dict())
