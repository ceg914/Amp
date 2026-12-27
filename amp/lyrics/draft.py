"""성부 가사 초안 (v0.7.6). Qt 비의존.

인식·정렬·경계 검토의 결과 하나다. 만든 뒤에는 고치지 않고, 작업본(``Voice.lyrics``)과 따로 보관한다. 작업본에 넣는 일은 ``engine.harmony.lyric_plan``
이 사용자가 고른 것만 한다. 시각은 모두 원곡 시각(초)이고, 모델이 낸 시각과 변환 근거는 ``axis`` 와 ``raw`` 에 그대로 남긴다.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone

from amp.core.errors import ProjectFormatError
from amp.core.ids import new_id
from amp.lyrics import io as LIO
from amp.lyrics.model import LyricsState

ASR, ALIGN, BOUNDS = "asr", "align", "bounds"
KINDS = {ASR: "가사 인식", ALIGN: "가사 시간 맞추기", BOUNDS: "발성 경계 검토"}
SLOT, MIX = "slot", "mix"  # 성부 하나의 분리 파형 / 나누지 않은 보컬 (공통 초안)


@dataclass(frozen=True, eq=False)
class Draft:
    draft_id: str
    kind: str
    region_id: str
    voice_id: str  # 공통 초안(나누지 않은 보컬)이면 ""
    voice_name: str
    start: float  # 요청한 구간 (원곡 초)
    end: float
    input: dict  # 어떤 소리인가: source·sid·slot·wave(S0/L1)·sha256·confirmed·label
    axis: dict  # 원곡 시각으로 바꾼 근거: sample_rate·first·last(원본 샘플)·offset_s
    base: str = ""  # 시작할 때 작업본의 지문
    lyrics: LyricsState = field(default_factory=LyricsState)  # 인식: 새 가사. 정렬: 요청할 때의 가사에 결과를 얹은 것
    items: tuple[dict, ...] = ()  # 정렬·경계: 음절마다의 결과
    failed: tuple[str, ...] = ()  # 시간을 찾지 못한 음절
    reasons: tuple[dict, ...] = ()  # 검토할 까닭 {"kind","start","end","text","why","level", ...}
    raw: dict = field(default_factory=dict)  # 모델이 낸 시각 그대로
    info: dict = field(default_factory=dict)  # 모델·장치·걸린 시간
    warnings: tuple[str, ...] = ()
    created: str = ""

    @property
    def common(self) -> bool:
        """성부 하나의 결과가 아니라 나누지 않은 보컬에서 나온 공통 초안인가."""
        return self.input.get("source") == MIX

    @property
    def label(self) -> str:
        who = "공통 초안 (나누지 않은 보컬)" if self.common else self.voice_name
        return f"{KINDS.get(self.kind, self.kind)} · {who} · {self.start:.2f}~{self.end:.2f}초 · {self.input.get('wave', '?')}"


def new(kind: str, **kw) -> Draft:
    return Draft(f"draft_{new_id()[:12]}", kind, created=datetime.now(timezone.utc).isoformat(timespec="seconds"), **kw)


def _plain(x):
    """JSON으로 한 번 다녀온 값 (튜플 → 목록, 유한하지 않은 수 → None)."""
    import math

    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if hasattr(x, "item") and not isinstance(x, (str, bytes)):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def digest(body: dict) -> str:
    text = json.dumps({k: v for k, v in body.items() if k != "digest"}, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def to_dict(d: Draft) -> dict:
    out = {"draft_id": d.draft_id, "kind": d.kind, "region_id": d.region_id, "voice_id": d.voice_id, "voice_name": d.voice_name, "start": d.start, "end": d.end,
           "input": _plain(d.input), "axis": _plain(d.axis), "base": d.base, "lyrics": LIO.lyrics_to_dict(d.lyrics), "alignment": LIO.alignment_to_dict(d.lyrics),
           "items": _plain(d.items), "failed": list(d.failed), "reasons": _plain(d.reasons), "raw": _plain(d.raw), "info": _plain(d.info),
           "warnings": list(d.warnings), "created": d.created}
    return {**out, "digest": digest(out)}


def from_dict(d: dict, warnings: list[str] | None = None) -> Draft:
    if d.get("digest") != digest({k: v for k, v in d.items() if k not in ("schema", "schema_version")}):
        raise ProjectFormatError("가사 초안의 내용이 검증값과 다릅니다.")
    if d["kind"] not in KINDS:
        raise ProjectFormatError(f"알 수 없는 가사 초안입니다: {d['kind']}")
    return Draft(str(d["draft_id"]), str(d["kind"]), str(d["region_id"]), str(d["voice_id"]), str(d["voice_name"]), float(d["start"]), float(d["end"]),
                 dict(d["input"]), dict(d["axis"]), str(d["base"]), LIO.state_from_dicts(d["lyrics"], d["alignment"], [] if warnings is None else warnings),
                 tuple(d["items"]), tuple(d["failed"]), tuple(d["reasons"]), dict(d["raw"]), dict(d["info"]), tuple(d["warnings"]), str(d["created"]))
