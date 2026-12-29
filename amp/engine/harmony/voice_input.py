"""성부 가사 작업에 넣을 소리를 정한다 (v0.7.6). Qt 비의존.

편집 성부 하나에 분리 파형 하나를 짝짓고, 쓸 수 없거나 확인이 필요하면 까닭을 말한다. 나누지 않은 보컬이나 합성 가이드로 대신하지 않는다.
'음원 분리' 쪽에서 무엇을 골라 두었는지와 상관없이 (구간, 성부, 분리 결과, 대응)만으로 정한다.

시간
- 파일의 첫 샘플은 원곡의 ``offset`` 번째 샘플이다 (분리에 넣은 소리의 샘플레이트 그대로). 범위는 반열린 [first, last)
- 잘라 넣은 소리의 t초 = 원곡 (offset + first) / sample_rate + t초. 이 변환은 ``Axis`` 한 곳에서 한 번만 한다
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from amp.core.errors import AmpError
from amp.core.fileio import long_path
from amp.engine.harmony import revoice as RV
from amp.engine.harmony import state as ST
from amp.lyrics.draft import MIX, SLOT
from amp.project import separation_store as SS

S0, L1 = "S0", "L1"
WAVES = {S0: "S0 (원본 분리)", L1: "L1 (경계 보정본)", MIX: "나누지 않은 보컬"}
MIN_S = 0.2
OTHER_WAYS = "가사를 직접 입력해 음표에 잇는 일은 지금도 할 수 있습니다."


@dataclass(frozen=True)
class Axis:
    """잘라 낸 소리와 원곡의 시간 대응."""

    sample_rate: int
    offset: int  # 파일 첫 샘플의 원곡 샘플 번호
    first: int  # 파일 안에서 쓴 범위 [first, last)
    last: int

    @property
    def zero(self) -> float:
        """잘라 낸 소리의 0초에 해당하는 원곡 시각."""
        return (self.offset + self.first) / self.sample_rate

    @property
    def end(self) -> float:
        return (self.offset + self.last) / self.sample_rate

    @property
    def duration(self) -> float:
        return (self.last - self.first) / self.sample_rate

    def song(self, t: float) -> float:
        return (self.offset + self.first + t * self.sample_rate) / self.sample_rate

    def wav(self, t: float) -> float:
        return (t * self.sample_rate - self.offset - self.first) / self.sample_rate

    def to_dict(self) -> dict:
        return {"sample_rate": self.sample_rate, "offset": self.offset, "first": self.first, "last": self.last, "zero_s": self.zero}


@dataclass(frozen=True, eq=False)
class VoiceInput:
    region_id: str
    region_name: str
    voice_id: str
    voice_name: str
    start: float  # 요청한 범위 (원곡 초). 소리가 있는 데까지 줄인 것
    end: float
    source: str = SLOT
    wave: str = S0
    sid: str = ""
    slot: int = -1
    sha256: str = ""
    axis: Axis | None = None
    problem: str = ""  # 쓸 수 없는 까닭과 할 수 있는 일. 있으면 실행하지 않는다
    doubts: tuple[str, ...] = ()  # 듣고 확인해야 하는 까닭
    confirmed: bool = False
    notes: tuple[str, ...] = ()  # 알리기만 하는 것 (범위가 줄었다 등)
    separation: object | None = field(default=None, repr=False)

    @property
    def hold(self) -> bool:
        """듣고 확인하기 전에는 실행하지 않는다."""
        return bool(self.doubts) and not self.confirmed

    @property
    def stamp(self) -> str:
        """확인한 대응. 슬롯·성부·까닭이 바뀌면 다시 확인한다."""
        return hashlib.sha256(json.dumps([self.sid, self.slot, self.voice_id, list(self.doubts)], ensure_ascii=False).encode()).hexdigest()[:16]

    @property
    def identity(self) -> str:
        """캐시에 쓰는 소리의 이름: 파형 내용과 자른 자리만으로 정한다."""
        a = self.axis
        return hashlib.sha256(json.dumps([self.source, self.sha256, a.sample_rate, a.first, a.last]).encode()).hexdigest()

    def record(self) -> dict:
        """초안에 적는 입력 기록."""
        return {"source": self.source, "sid": self.sid, "slot": self.slot, "wave": self.wave, "sha256": self.sha256, "confirmed": self.confirmed, "doubts": list(self.doubts), "label": self.label}

    @property
    def label(self) -> str:
        return "나누지 않은 보컬 (공통 초안)" if self.source == MIX else f"슬롯 {self.slot + 1} · {WAVES[self.wave]}" if self.slot >= 0 else "소리 없음"

    def summary(self) -> str:
        """실행 전에 보여 주는 한 줄."""
        return f"{self.region_name} · {self.voice_name} · {self.label} · {self.start:.2f}~{self.end:.2f}초"

    def read(self) -> np.ndarray:
        """[first, last)의 파형. 저장할 때와 내용이 다르면 ProjectFormatError."""
        s = self.separation
        y = s.read_mix() if self.source == MIX else s.read(self.slot)
        return y[self.axis.first: self.axis.last]

    def write(self, folder: Path) -> Path:
        """작업 프로세스에 넘길 파일. 샘플 값은 보관한 것과 같다."""
        import soundfile as sf

        p = Path(folder) / "voice.wav"
        sf.write(long_path(p), self.read(), self.axis.sample_rate, format="WAV", subtype="FLOAT")
        return p


def _axis(s: SS.Separation, a: float, b: float) -> Axis:
    sr = s.sample_rate
    first = min(max(0, math.ceil(a * sr - s.offset - 1e-6)), s.frames)
    last = min(max(first, math.ceil(b * sr - s.offset - 1e-6)), s.frames)
    return Axis(sr, s.offset, first, last)


def resolve(region: ST.HarmonyRegion, voice_id: str, s: SS.Separation | None, mapping: dict | None, *, start: float | None = None, end: float | None = None, wave: str = S0,
            f0=None, first_frame: int = 0, confirmed=frozenset()) -> VoiceInput:
    """성부 voice_id에 쓸 분리 파형.

    s: 원본 분리 결과 또는 경계 보정본(wave=L1). mapping: ``separation_store.read_map`` 의 한 구간 {"voices", "auto"}.
    f0: {슬롯: AutoVoice} 분리에 쓴 F0. 음표만 교환했는지 볼 때 쓴다. confirmed: 사용자가 듣고 확인한 stamp 모음."""
    v = region.voice(voice_id)
    a, b = region.start if start is None else max(region.start, start), region.end if end is None else min(region.end, end)
    base = dict(region_id=region.region_id, region_name=region.name, voice_id=voice_id, voice_name=v.name, start=a, end=b, wave=wave)
    if b - a < MIN_S:
        return VoiceInput(**base, problem=f"고른 범위가 너무 짧습니다 ({max(0.0, b - a):.2f}초). {MIN_S}초보다 길게 고르세요.")
    if s is None:
        return VoiceInput(**base, problem=f"이 구간에 보관한 분리 파형이 없습니다. '음원 분리'에서 성부별 파형을 먼저 만드세요. {OTHER_WAYS}")
    slot = next((k for k, x in (mapping or {}).get("voices", {}).items() if x == voice_id), -1)
    if slot < 0:
        return VoiceInput(**base, sid=s.sid, problem=f"'{v.name}'과(와) 이어진 분리 슬롯이 없습니다. '음원 분리'에서 슬롯을 들어 보고 이 성부를 고르세요. {OTHER_WAYS}")
    base |= dict(sid=s.sid, slot=slot, sha256=s.slots[slot]["sha256"], separation=s)
    st = s.file_state(slot)
    if st != SS.OK:
        return VoiceInput(**base, problem=f"슬롯 {slot + 1}의 분리 파일을 쓸 수 없습니다: {SS.FILE_LABELS[st]}. 백업에서 되돌리거나 다시 분리하세요. 나누지 않은 보컬로 대신하지 않았습니다. {OTHER_WAYS}")
    ax = _axis(s, a, b)
    if ax.duration < MIN_S:
        return VoiceInput(**base, problem=f"이 분리 파형은 {s.start:.2f}~{s.end:.2f}초만 담고 있어 고른 범위({a:.2f}~{b:.2f}초)와 겹치지 않습니다.")
    notes = []
    if s.start > a + 0.01 or s.end < b - 0.01:
        notes.append(f"분리 파형이 {s.start:.2f}~{s.end:.2f}초에만 있어 그 안만 처리합니다.")
        base["start"], base["end"] = max(a, s.start), min(b, s.end)
    doubts = []
    if (mapping or {}).get("auto"):
        doubts.append("슬롯과 성부를 자동으로 이었고 아직 확인하지 않았습니다")
    n = RV.moved_only(region, voice_id, base["start"], base["end"], (f0 or {}).get(slot), first_frame)
    if n:
        doubts.append(f"다른 성부에서 옮겨 온 음표 {n}개가 이 소리의 높이와 맞지 않습니다. 음표를 바꿔도 분리 파형의 소리는 바뀌지 않습니다")
    swaps = [d for d in s.meta.get("doubts", ()) if d.get("kind") == "link" and slot in d.get("slots", ()) and min(base["end"], d["end"]) > max(base["start"], d["start"])]
    if swaps:
        doubts.append(f"분리할 때 다른 성부와 뒤바뀌었을 수 있는 자리가 {len(swaps)}곳 있습니다 ({swaps[0]['start']:.2f}초 등)")
    out = VoiceInput(**base, axis=ax, doubts=tuple(doubts), notes=tuple(notes))
    return replace(out, confirmed=not doubts or out.stamp in confirmed)


def common(region: ST.HarmonyRegion, s: SS.Separation | None, *, start: float | None = None, end: float | None = None) -> VoiceInput:
    """사용자가 따로 요청했을 때만 쓰는 나누지 않은 보컬. 결과는 어느 성부의 것도 아닌 공통 초안이다."""
    a, b = region.start if start is None else max(region.start, start), region.end if end is None else min(region.end, end)
    base = dict(region_id=region.region_id, region_name=region.name, voice_id="", voice_name="공통", start=a, end=b, source=MIX, wave=MIX)
    if s is None:
        return VoiceInput(**base, problem="이 구간에 보관한 분리 결과가 없어 분리에 쓴 보컬도 없습니다.")
    ax = _axis(s, a, b)
    if ax.duration < MIN_S:
        return VoiceInput(**base, problem="보관한 보컬과 고른 범위가 겹치지 않습니다.")
    try:
        s.read_mix()
    except AmpError as e:
        return VoiceInput(**base, problem=str(e))
    return VoiceInput(**base, sid=s.sid, sha256=s.meta["mix"]["sha256"], axis=ax, confirmed=True, separation=s)


def traded(old: ST.HarmonyRegion, new: ST.HarmonyRegion, voice_id: str) -> bool:
    """그사이 이 성부가 다른 성부와 음표를 주고받았는가 (맞바꾸기·옮기기·합치기). 제 음표를 고치거나 더하거나 지운 것은 아니다."""
    if old is new:
        return False
    home = {n.id: v.voice_id for v in old.voices for n in v.notes}
    return any((v.voice_id == voice_id) != (home.get(n.id, v.voice_id) == voice_id) for v in new.voices for n in v.notes)


def changed(inp: VoiceInput) -> str:
    """작업을 시작한 뒤 보관한 파형이 없어졌거나 다른 것으로 바뀌었으면 그 까닭."""
    s = inp.separation
    try:
        now = SS.load(s.folder)
        if inp.wave == L1:
            from amp.project import separation_fix as SF

            now = SF.load(now)
        sha = now.meta["mix"]["sha256"] if inp.source == MIX else now.slots[inp.slot]["sha256"]
    except (AmpError, OSError, KeyError, IndexError):
        return "작업하는 동안 분리 결과가 없어졌거나 읽을 수 없게 됐습니다"
    if sha != inp.sha256:
        return "작업하는 동안 분리 파형이 다른 것으로 바뀌었습니다"
    return "" if inp.source == MIX or now.file_state(inp.slot) == SS.OK else "작업하는 동안 분리 파일이 없어졌거나 바뀌었습니다"
