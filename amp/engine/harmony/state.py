"""화음 구간의 프로젝트 상태 (v0.7.4). Qt 비의존. 모두 불변 객체라 실행 취소는 스냅샷 교체로 끝난다.

- ``HarmonyState`` (project.harmony) → ``HarmonyRegion`` (선택 구간 하나) → ``Voice`` (사용자가 편집하는 성부)
- 자동 분석 결과(``RegionResult``)는 구간마다 여러 개를 그대로 보관하고 고치지 않는다. 작업본(Voice)은 어느 결과에서 왔는지만 적는다
- 음표의 분석 정보(점수·이유·잘림)는 작업본이 아니라 자동 결과에 있다. 작업본 음표는 ``origin_ids`` 로 찾아가므로 나누기·합치기·
  다른 성부로 옮기기를 해도 따라간다
- 사용자 표시(확정·무시·제외·재분석 필요)는 ``marks`` 에 따로 둔다. 표시가 있는 음표는 재분석이 덮어쓰지 않는다
- 성부 하나만 다시 채보한 결과는 ``takes`` 에 따로 둔다 (v0.7.5.1). ``results`` 는 구간 전체를 분석한 결과만 담는다. 구버전은 results를 모두
  구간 전체의 결과로 보고, 거기에 성부 하나짜리가 있으면 반영하면서 다른 성부의 음표를 지운다
- 성부 번호·이름은 표시용이다. 실제 가수가 몇 명인지, 누구인지, 다른 구간의 성부와 같은 사람인지는 정하지 않는다
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from amp.core.ids import new_id
from amp.core.model import AnalysisResult, AudioRef, ModelInfo, Note, PitchCurve, Project, Score
from amp.core.protect import ProtectState
from amp.core.tempo import TempoMap
from amp.engine.harmony.analysis import REASONS, NoteInfo, RegionResult
from amp.lyrics.model import LyricsState

# 사용자 표시
CONFIRMED, IGNORED, EXCLUDED, REDO = "confirmed", "ignored", "excluded", "redo"
MARKS = (CONFIRMED, IGNORED, EXCLUDED, REDO)
GONE = "gone:"  # v0.7.4.3: marks의 "gone:<자동 음표 id>" = 사용자가 지운 자동 음표. 0.7.4~0.7.4.2도 이 표시를 버리지 않는다
# 화면에 보이는 음표 상태
AUTO, REVIEW, UNCERTAIN, EDITED = "auto", "review", "uncertain", "edited"
STATE_LABELS = {AUTO: "자동 추정", REVIEW: "검토 필요", UNCERTAIN: "불확실", EDITED: "사용자 수정", CONFIRMED: "사용자 확정",
                IGNORED: "검토 안 함(무시)", EXCLUDED: "제외", REDO: "재분석 필요"}

# 자동 결과가 구간 전체의 것인가 (v0.7.5.1)
WHOLE, TAKE, UNCLEAR = "whole", "take", "unclear"
APPLIED = "applied"  # 재채보 결과의 meta에 적는 반영 자리 {"region_id", "voice_id", "voice_name"}
TAKE_MODEL = "separated_pyin"  # 분리한 파형 하나를 다시 채보한 결과의 모델 이름 (revoice.MODEL_ID)

PALETTE = ("#AD96F5", "#66C8BE", "#E6B879", "#82A8E8", "#D693B9", "#A9C88C")
MAX_GAIN_DB = 12.0


@dataclass(frozen=True, eq=False)
class Voice:
    """성부 하나의 작업본."""

    voice_id: str
    name: str
    color: str = ""  # '' = 순서에 따른 기본 색
    notes: tuple[Note, ...] = ()
    curve: PitchCurve | None = None  # 구간 프레임 격자의 피치 궤적 (작업본)
    lyrics: LyricsState = field(default_factory=LyricsState)
    sources: tuple[tuple[str, str], ...] = ()  # (자동 결과 id, 그 결과의 성부 id). 직접 만든 성부면 비어 있음
    curve_edited: bool = False  # 궤적이 첫 출처의 자동 궤적과 다르다 (교환·병합·부분 재분석)
    locked: bool = False
    # 아래는 보기·재생 설정 (실행 취소 대상이 아님)
    visible: bool = True
    solo: bool = False
    mute: bool = False
    gain_db: float = 0.0

    @property
    def is_empty(self) -> bool:
        return not self.notes and self.lyrics.is_empty and (self.curve is None or not np.isfinite(self.curve.f0_hz).any())


VIEW_FIELDS = ("visible", "solo", "mute", "gain_db")


def scope_of(result: RegionResult) -> str:
    """구간 전체의 결과(WHOLE), 분리한 파형 하나를 다시 채보한 결과(TAKE), 어느 쪽인지 알 수 없는 결과(UNCLEAR).

    분리 기록·모델·입력 종류가 모두 재채보를 가리킬 때만 TAKE다. 성부 수는 보지 않는다: 혼자 부른 구간의 결과도 성부가 하나다."""
    m = result.meta
    sep, inp = m.get("separation"), m.get("input")
    signs = ("separation" in m, (m.get("model") or {}).get("id") == TAKE_MODEL, isinstance(inp, dict) and inp.get("kind") == "separated")
    if not any(signs):
        return WHOLE
    sound = isinstance(sep, dict) and bool(sep.get("id")) and isinstance(sep.get("slot"), int)
    return TAKE if all(signs) and sound and len(result.voices) == 1 else UNCLEAR


@dataclass(frozen=True, eq=False)
class HarmonyRegion:
    region_id: str
    name: str
    start: float
    end: float
    voices: tuple[Voice, ...] = ()
    results: tuple[RegionResult, ...] = ()  # 구간 전체를 분석한 결과. 오래된 것부터. 지우기는 사용자가 고를 때만
    active_result: str = ""  # 작업본이 마지막으로 받아들인 결과
    marks: dict = field(default_factory=dict)  # 음표 id 또는 검토 항목 키 → MARKS
    missing: tuple[str, ...] = ()  # 파일을 읽지 못한 결과 id. 다시 저장할 때 목록에서 빠지지 않게 들고 있는다
    protect: ProtectState = field(default_factory=ProtectState)  # v0.7.4.2: 이 구간의 보호 구간 (성부마다 또는 모든 성부)
    # v0.7.4.3 (amp.project.protect_recovery)
    protect_file: tuple[bool, int | None] = (False, None)  # 읽은 파일에 보호 구간 기록이 있었는지, 그 세대
    lost: object | None = None  # 구버전이 저장하면서 빠진 보호 구간. 사용자가 정할 때까지 달아 둔다
    # v0.7.5.1 (amp.project.voice_results)
    takes: tuple[RegionResult, ...] = ()  # 이 구간의 성부 하나에 반영한 재채보 결과. 구간 전체의 결과를 고르는 목록에는 나오지 않는다
    misapplied: object | None = None  # 구버전이 재채보 결과를 구간 전체에 반영한 흔적 (amp.project.take_recovery.Misapplied)
    settled: tuple[str, ...] = ()  # v0.7.5.2: 편집을 되돌리지 않기로 정한 사본의 sha256 (amp.project.edit_recovery). 열 때 다시 묻지 않는다
    lyrics_marked: bool = False  # v0.7.6: 읽은 파일에 성부 가사 기록의 표시가 있었다 (amp.project.voice_lyrics)
    phones_marked: bool = False  # v0.8.0: 음소 시각의 표시가 있었다. 0.7.6까지는 이 표시를 모르고 버린다

    # --- 찾기 --------------------------------------------------------------------------

    def voice(self, vid: str) -> Voice:
        for v in self.voices:
            if v.voice_id == vid:
                return v
        raise KeyError(f"성부를 찾을 수 없습니다: {vid}")

    def index(self, vid: str) -> int:
        return next((i for i, v in enumerate(self.voices) if v.voice_id == vid), -1)

    def result(self, rid: str | None = None) -> RegionResult | None:
        """id로 찾는다. 재채보 결과도 찾는다 (음표의 출처를 물을 때). 구간 전체의 결과만 볼 때는 whole."""
        rid = rid or self.active_result
        return next((r for r in (*self.results, *self.takes) if r.result_id == rid), None)

    def whole(self, rid: str | None = None) -> RegionResult | None:
        """구간 전체를 분석한 결과."""
        rid = rid or self.active_result
        return next((r for r in self.results if r.result_id == rid), None)

    def voice_of_note(self, nid: str) -> Voice | None:
        return next((v for v in self.voices for n in v.notes if n.id == nid), None)

    def color(self, vid: str) -> str:
        i = self.index(vid)
        return self.voices[i].color or PALETTE[i % len(PALETTE)] if i >= 0 else PALETTE[0]

    # --- 바꾸기 ------------------------------------------------------------------------

    def with_voice(self, voice: Voice) -> "HarmonyRegion":
        return replace(self, voices=tuple(voice if v.voice_id == voice.voice_id else v for v in self.voices))

    def with_marks(self, updates: dict) -> "HarmonyRegion":
        m = dict(self.marks)
        for k, v in updates.items():
            if v is None:
                m.pop(k, None)
            elif v in MARKS:
                m[k] = v
            else:
                raise ValueError(f"알 수 없는 표시: {v}")
        return replace(self, marks=m)

    def with_result(self, result: RegionResult) -> "HarmonyRegion":
        old = next((r for r in self.results if r.result_id == result.result_id), None)
        if old is not None:  # 같은 분석이다. 연결 검사만 새로 한 것이면 그것만 받는다
            if result.links is None or result.links == old.links:
                return self
            return replace(self, results=tuple(replace(r, links=result.links) if r is old else r for r in self.results))
        return replace(self, results=self.results + (result,))

    def with_take(self, take: RegionResult, vid: str = "") -> "HarmonyRegion":
        """성부 vid에 반영한 재채보 결과를 더한다. 같은 id면 그대로 둔다. 처음 반영한 자리를 meta에 적는다: 색인이 깨져도 어느 구간의 것인지 안다."""
        if any(r.result_id == take.result_id for r in self.takes):
            return self
        if not isinstance(take.meta.get(APPLIED), dict):
            v = next((v for v in self.voices if v.voice_id == vid or not vid and any(r == take.result_id for r, _v in v.sources)), None)
            take = replace(take, meta={**take.meta, APPLIED: {"region_id": self.region_id, "voice_id": v.voice_id if v else "", "voice_name": v.name if v else ""}})
        return replace(self, takes=self.takes + (take,))

    def next_voice_name(self) -> str:
        used = {v.name for v in self.voices}
        n = 1
        while f"Voice {n:02d}" in used:
            n += 1
        return f"Voice {n:02d}"

    # --- 음표 정보 ----------------------------------------------------------------------

    def _infos(self) -> dict[str, NoteInfo]:
        cache = self.__dict__.get("_info_cache")
        if cache is None:
            cache = {}
            for r in (*self.results, *self.takes):
                for v in r.voices:
                    cache.update(v.info)
            object.__setattr__(self, "_info_cache", cache)
        return cache

    def info(self, note: Note) -> NoteInfo | None:
        """자동 결과에서 온 음표의 분석 정보. 여러 음표를 합친 음표는 이유를 모으고 점수는 낮은 쪽. 직접 넣은 음표면 None."""
        infos = [i for i in (self._infos().get(o) for o in note.origin_ids) if i is not None]
        if not infos:
            return None
        if len(infos) == 1:
            return infos[0]
        reasons = tuple(k for k in REASONS if any(k in i.reasons for i in infos))
        kind = infos[0].score_kind
        scores = [i.score for i in infos if i.score is not None] if all(i.score_kind == kind for i in infos) else []  # 뜻이 다른 점수는 섞지 않는다
        first, last = infos[0], infos[-1]
        clip = {(True, True): "both", (True, False): "start", (False, True): "end", (False, False): ""}[
            (first.clipped in ("start", "both"), last.clipped in ("end", "both"))]
        return NoteInfo(min(scores) if scores else None, reasons, clip, first.est_start, last.est_end, first.boundary, kind if scores else "")

    def score_kind(self, voice: Voice) -> str:
        """곡선에 붙은 점수의 뜻: '' 규칙 점수, 'voicing' 모델의 유성 확률, 'mixed' 두 방식의 결과가 섞임."""
        kinds = {str(r.meta.get("score") or "") for r in (self.result(rid) for rid, _vid in voice.sources) if r is not None}
        return kinds.pop() if len(kinds) == 1 else "mixed" if kinds else ""

    def auto_notes(self, voice: Voice) -> tuple[Note, ...]:
        """이 성부가 받아들인 자동 음표 원본 (바꾸지 않은 음표를 가리는 기준)."""
        out = []
        for rid, vid in voice.sources:
            r = self.result(rid)
            v = r.voice(vid) if r else None
            if v is not None:
                out.extend(v.notes)
        return tuple(out)

    def _auto_map(self, voice: Voice) -> dict[str, Note]:
        cache = self.__dict__.setdefault("_auto_cache", {})
        m = cache.get(voice.sources)
        if m is None:
            m = cache[voice.sources] = {n.id: n for n in self.auto_notes(voice)}
        return m

    def note_status(self, voice: Voice, note: Note) -> str:
        """original / modified / user. 다른 성부로 옮긴 음표는 modified."""
        if not note.origin_ids:
            return "user"
        if len(note.origin_ids) == 1:
            src = self._auto_map(voice).get(note.origin_ids[0])
            if src is not None and abs(src.start - note.start) < 1e-9 and abs(src.end - note.end) < 1e-9 and src.pitch == note.pitch:
                return "original"
        return "modified"

    def note_state(self, voice: Voice, note: Note, status: str | None = None) -> str:
        mark = self.marks.get(note.id)
        if mark:
            return mark
        if (status or self.note_status(voice, note)) != "original":
            return EDITED
        info = self.info(note)
        sev = max((REASONS[r][1] for r in info.reasons), default=0) if info else 0
        return UNCERTAIN if sev >= 2 else REVIEW if sev == 1 else AUTO

    def is_protected(self, voice: Voice, note: Note, status: str | None = None) -> bool:
        """재분석이 덮어쓰면 안 되는 음표: 사용자가 고치거나 넣거나 표시한 음표, 잠근 성부의 음표."""
        return (voice.locked or self.marks.get(note.id) in (CONFIRMED, IGNORED, EXCLUDED)
                or (status or self.note_status(voice, note)) != "original")

    def used_notes(self, voice: Voice) -> tuple[Note, ...]:
        """내보내기·가이드에 쓰는 음표 ('제외' 표시한 음표를 뺀다)."""
        return tuple(sorted((n for n in voice.notes if self.marks.get(n.id) != EXCLUDED), key=lambda n: (n.start, n.pitch, n.id)))

    # --- 프레임 격자 --------------------------------------------------------------------

    @property
    def frame_rate(self) -> float:
        return self.results[0].frame_rate if self.results else 100.0

    @property
    def start_frame(self) -> int:
        return int(np.ceil(self.start * self.frame_rate - 1e-6))

    @property
    def frames(self) -> int:
        return int(np.floor(self.end * self.frame_rate + 1e-6)) - self.start_frame + 1

    def matrix(self, voices=None) -> np.ndarray:
        """작업본 성부들의 (V, T) Hz. 무성 NaN."""
        vs = self.voices if voices is None else voices
        out = np.full((len(vs), self.frames), np.nan)
        for i, v in enumerate(vs):
            if v.curve is not None:
                paste(out[i], self.start_frame, v.curve.f0_hz, int(round(v.curve.start_time * self.frame_rate)))
        return out


def paste(dst: np.ndarray, dst0: int, src: np.ndarray, src0: int) -> None:
    """프레임 번호를 맞춰 src를 dst에 덮어쓴다 (겹치는 부분만)."""
    a, b = max(dst0, src0), min(dst0 + len(dst), src0 + len(src))
    if b > a:
        dst[a - dst0:b - dst0] = src[a - src0:b - src0]


def curve_of(region_start_frame: int, frame_rate: float, f0: np.ndarray, conf: np.ndarray | None = None) -> PitchCurve:
    f0 = np.asarray(f0, dtype=np.float32)
    c = np.where(np.isfinite(f0), 1.0, 0.0) if conf is None else conf
    return PitchCurve(region_start_frame / frame_rate, frame_rate, f0, np.asarray(c, dtype=np.float32))


def auto_voice_curve(result: RegionResult, vid: str) -> PitchCurve | None:
    v = result.voice(vid)
    return None if v is None else curve_of(result.start_frame, result.frame_rate, v.f0_hz, v.confidence)


def working_note(n: Note) -> Note:
    return n.with_(origin_ids=(n.id,))


@dataclass(frozen=True, eq=False)
class HarmonyState:
    regions: tuple[HarmonyRegion, ...] = ()
    active: str = ""
    next_number: int = 1  # 다음 구간 번호. 지운 구간의 번호는 다시 쓰지 않는다 (남은 폴더와 섞이지 않게)
    unread: tuple[dict, ...] = ()  # 파일을 읽지 못한 구간의 목록 항목. 저장할 때 그대로 되돌려 쓴다

    def region(self, rid: str | None = None) -> HarmonyRegion | None:
        rid = rid or self.active
        return next((r for r in self.regions if r.region_id == rid), None)

    def with_region(self, region: HarmonyRegion, activate: bool = True) -> "HarmonyState":
        found = any(r.region_id == region.region_id for r in self.regions)
        regs = tuple(region if r.region_id == region.region_id else r for r in self.regions) if found else self.regions + (region,)
        num = self.next_number
        try:
            num = max(num, int(region.region_id.rsplit("_", 1)[1]) + 1)
        except (IndexError, ValueError):
            pass
        return replace(self, regions=tuple(sorted(regs, key=lambda r: (r.start, r.region_id))),
                       active=region.region_id if activate else self.active, next_number=num)

    def without_region(self, rid: str) -> "HarmonyState":
        regs = tuple(r for r in self.regions if r.region_id != rid)
        active = self.active if self.active != rid else (regs[0].region_id if regs else "")
        return replace(self, regions=regs, active=active)

    def new_region_id(self) -> str:
        return f"region_{self.next_number:03d}"


def _origins(region: HarmonyRegion) -> set[str]:
    return {o for v in region.voices for n in v.notes for o in n.origin_ids}


def mark_deletions(old: HarmonyRegion, new: HarmonyRegion) -> HarmonyRegion:
    """편집으로 사라진 자동 음표를 표시하고, 되살아난 것은 표시를 지운다. 재분석이 지운 음표를 도로 넣지 않게 한다."""
    a, b = _origins(old), _origins(new)
    up = {GONE + i: EXCLUDED for i in a - b if i in new._infos()} | {GONE + i: None for i in b - a if GONE + i in new.marks}
    return new.with_marks(up) if up else new


def deleted_notes(region: HarmonyRegion) -> list[tuple[str, Note]]:
    """사용자가 지운 자동 음표: [(작업본 성부 id, 자동 음표)]. 그 성부가 이제 없으면 id는 ''."""
    owner = {s: v.voice_id for v in region.voices for s in v.sources}
    ids = {k[len(GONE):] for k in region.marks if k.startswith(GONE)}
    sources = {s for v in region.voices for s in v.sources}
    # 표시가 없던 0.7.4.2까지의 작업본: 첫 결과에서 만든 뒤 다시 반영한 적이 없으면, 빠진 음표는 모두 사용자가 지운 것이다.
    # 한 번이라도 반영했으면 반영하면서 넣지 않은 음표와 가릴 수 없다. 대신 반영할 때 그때까지 지운 것을 표시로 옮겨 적는다(edits.apply_result)
    first = {rid for rid, _v in sources}
    fresh = bool(region.results) and region.active_result == region.results[0].result_id and first <= {region.active_result} and all(len(v.sources) <= 1 for v in region.voices)
    have = _origins(region)
    out = []
    for r in (*region.results, *region.takes):
        for av in r.voices:
            for n in av.notes:
                if n.id in ids or (fresh and r is region.results[0] and n.id not in have):
                    out.append((owner.get((r.result_id, av.voice_id), ""), n))
    return out


def region_from_result(region_id: str, result: RegionResult, name: str = "") -> HarmonyRegion:
    """첫 분석 결과로 작업본을 만든다."""
    region = HarmonyRegion(region_id, name or f"구간 {region_id.rsplit('_', 1)[-1].lstrip('0') or '0'}", result.start, result.end,
                           (), (result,), result.result_id)
    voices = tuple(Voice(new_voice_id(), v.name, "", tuple(working_note(n) for n in v.notes), auto_voice_curve(result, v.voice_id),
                         sources=((result.result_id, v.voice_id),)) for v in result.voices)
    return replace(region, voices=voices)


def reissue(result: RegionResult) -> RegionResult:
    """같은 분석을 다른 구간에서 다시 쓸 때 결과·성부·음표 id를 새로 매긴다 (id가 겹치지 않게)."""
    voices = []
    ids = {}
    for v in result.voices:
        notes = tuple(n.with_(id=new_id()) for n in v.notes)
        info = {new.id: v.info[old.id] for old, new in zip(v.notes, notes) if old.id in v.info}
        ids[v.voice_id] = f"v_{new_id()[:10]}"
        voices.append(replace(v, voice_id=ids[v.voice_id], notes=notes, info=info))
    moved = lambda xs: [{**it, "voice_ids": [ids.get(x, x) for x in it.get("voice_ids", ())]} for it in xs]  # noqa: E731
    links = result.links and {**result.links, "items": moved(result.links.get("items", ()))}
    return replace(result, result_id=f"r_{new_id()[:10]}", voices=tuple(voices), items=tuple(moved(result.items)), links=links)


def new_voice_id() -> str:
    return f"voice_{new_id()}"


# --- 문서로 열기 -------------------------------------------------------------------------


def voice_analysis(region: HarmonyRegion, voice: Voice, tempo: TempoMap, duration: float) -> AnalysisResult:
    """피아노 롤 문서용 '원본 분석'. 자동 음표는 이 성부가 받아들인 결과, 곡선은 작업본 궤적."""
    models = {}
    for rid, _vid in voice.sources:
        r = region.result(rid)
        if r is not None:
            m = r.meta.get("model") or {}
            models[rid] = ModelInfo(str(m.get("id") or r.settings.backend), str(m.get("version") or ""), params=r.settings.to_dict())
    return AnalysisResult(duration=duration, tempo=tempo, notes=region.auto_notes(voice), pitch_curve=voice.curve, models=models)


def voice_project(region: HarmonyRegion, voice: Voice, audio: AudioRef | None, tempo: TempoMap, duration: float) -> Project:
    return Project(audio=audio, analysis=voice_analysis(region, voice, tempo, duration), score=Score(tempo, voice.notes), lyrics=voice.lyrics)
