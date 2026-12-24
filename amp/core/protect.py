"""보호 구간: 내보내기 정리가 메우거나 침범하면 안 되는 호흡·쉼표·프레이즈 경계 (v0.7.4.2). Qt 비의존, 불변 객체.

- 저장하는 것은 사용자가 정한 것뿐이다 (추가·확정·제외·고침). 자동으로 찾은 후보는 음향 분석 결과에서 그때그때 읽고 여기 베끼지 않는다
- 자동 후보에 대한 결정은 후보의 시각(``origin``)으로 다시 잇는다. 번호는 검출 순서라 다시 분석하면 다른 숨을 가리킨다
- 화음 성부는 구간(HarmonyRegion)마다 따로 둔다. 혼합 보컬에서 찾은 숨을 성부에 저절로 넣지 않는다
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace

from amp.core.errors import EditError
from amp.core.ids import new_id

BREATH, REST, PHRASE, CUSTOM = "breath", "rest", "phrase", "custom"
KINDS = (BREATH, REST, PHRASE, CUSTOM)
KIND_LABELS = {BREATH: "호흡", REST: "쉼표", PHRASE: "프레이즈 경계", CUSTOM: "사용자 정의"}
CONFIRMED, CANDIDATE, EXCLUDED = "confirmed", "candidate", "excluded"
STATUSES = (CONFIRMED, CANDIDATE, EXCLUDED)
STATUS_LABELS = {CONFIRMED: "확정", CANDIDATE: "후보", EXCLUDED: "제외"}
USER = "user"
VERSION = "1"  # 직접 만든 구간의 생성 버전
MIN_SPAN_S = 0.02
MATCH = 0.5  # 후보와 결정이 이만큼 겹치면(짧은 쪽이 아니라 합집합 기준) 같은 자리로 본다


@dataclass(frozen=True)
class Span:
    span_id: str
    start: float
    end: float
    kind: str = BREATH
    status: str = CONFIRMED
    source: str = USER  # 분석 출처: user 또는 자동 분석 이름 (breath/2 …)
    voice_ids: tuple[str, ...] = ()  # 화음: 적용할 성부. 비우면 그 구간의 모든 성부 (메인 보컬에서는 언제나 빔)
    user_edited: bool = False  # 시각이나 종류를 사용자가 정했거나 고쳤다
    version: str = VERSION  # 자동 분석 또는 생성 버전
    origin: tuple[float, float] | None = None  # 자동 후보에서 왔으면 그 후보의 원래 시각

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def label(self) -> str:
        """화면·보고에 쓰는 이름. 자동 후보와 사용자가 정한 것을 가른다."""
        if self.status == CANDIDATE:
            return f"{KIND_LABELS[self.kind]} 후보"
        if self.status == EXCLUDED:
            return f"제외한 {KIND_LABELS[self.kind]}"
        return {BREATH: "확정한 호흡", REST: "지정한 쉼표", PHRASE: "확정한 프레이즈 경계", CUSTOM: "보호 구간"}[self.kind]

    def applies_to(self, voice_id: str) -> bool:
        return not self.voice_ids or voice_id in self.voice_ids

    def shifted(self, offset: float) -> Span:
        return replace(self, start=self.start - offset, end=self.end - offset,
                       origin=None if self.origin is None else (self.origin[0] - offset, self.origin[1] - offset))


def overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def same_place(a: tuple[float, float], b: tuple[float, float]) -> float:
    """두 구간이 얼마나 같은 자리인가 (겹침 / 합집합)."""
    o = overlap(*a, *b)
    return o / max(1e-9, max(a[1], b[1]) - min(a[0], b[0])) if o > 0 else 0.0


@dataclass(frozen=True)
class ProtectState:
    """사용자가 정한 보호 구간 (시작 순)."""

    spans: tuple[Span, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "spans", tuple(sorted(self.spans, key=lambda s: (s.start, s.end, s.span_id))))

    def __len__(self) -> int:
        return len(self.spans)

    def get(self, span_id: str) -> Span | None:
        return next((s for s in self.spans if s.span_id == span_id), None)

    def put(self, span: Span) -> ProtectState:
        """넣거나 같은 id를 바꾼다."""
        check(span)
        return ProtectState((*(s for s in self.spans if s.span_id != span.span_id), span))

    def drop(self, span_ids: Iterable[str]) -> ProtectState:
        ids = set(span_ids)
        return ProtectState(tuple(s for s in self.spans if s.span_id not in ids))

    def without_voice(self, voice_id: str, into: str = "") -> ProtectState:
        """성부가 없어질 때: 그 성부에만 걸린 구간을 뺀다. into를 주면(합치기) 그 성부로 옮긴다.
        성부 목록이 비면 '모든 성부'라는 뜻이 되므로, 남는 성부가 없는 구간은 지운다."""
        out = []
        for s in self.spans:
            if voice_id not in s.voice_ids:
                out.append(s)
                continue
            ids = tuple(dict.fromkeys(into if v == voice_id else v for v in s.voice_ids if v != voice_id or into))
            if ids:
                out.append(replace(s, voice_ids=ids))
        return ProtectState(tuple(out))

    def confirmed(self) -> tuple[Span, ...]:
        return tuple(s for s in self.spans if s.status == CONFIRMED)


def check(s: Span) -> None:
    if s.kind not in KINDS or s.status not in STATUSES:
        raise EditError("알 수 없는 보호 구간 종류입니다.")
    if not (0.0 <= s.start < s.end) or s.end - s.start < MIN_SPAN_S - 1e-9:
        raise EditError(f"보호 구간은 0초 이후이고 {MIN_SPAN_S * 1000:.0f}ms 이상이어야 합니다.")


def new_span(start: float, end: float, kind: str = BREATH, voice_ids: Iterable[str] = ()) -> Span:
    s = Span(f"protect_{new_id()}", round(float(min(start, end)), 4), round(float(max(start, end)), 4), kind, CONFIRMED, USER, tuple(voice_ids), True)
    check(s)
    return s


# --- 자동 후보 -------------------------------------------------------------------------


def _auto(kind: str, i: int, a: float, b: float, status: str, source: str, version: str) -> Span:
    return Span(f"auto:{kind}:{round(a * 1000)}", round(float(a), 4), round(float(b), 4), kind, status, source, (), False, version, (round(float(a), 4), round(float(b), 4)))


def candidates(acoustic) -> tuple[Span, ...]:
    """음향 분석 결과(AcousticResult) → 호흡·프레이즈 경계 후보. 음향 탭에서 확정·제외한 숨은 그 상태를 따른다.

    소리가 바뀌어 지난 결과가 된 분석의 후보는 쓰지 않는다. 사용자가 확정한 숨은 남긴다."""
    if acoustic is None:
        return ()
    meta = acoustic.meta.get("breath") if acoustic.meta else None
    stale = meta is not None and getattr(meta, "status", "") == "stale"
    ver = str(getattr(acoustic, "breath_version", "") or "")
    src = f"breath/{ver}" if ver else "breath"
    out = []
    for i, b in enumerate(acoustic.breaths):
        status = {"confirmed": CONFIRMED, "rejected": EXCLUDED}.get(b.status, CANDIDATE)
        if (stale and status == CANDIDATE) or b.end - b.start < MIN_SPAN_S:
            continue
        out.append(_auto(BREATH, i, b.start, b.end, status, src, ver))
    if not stale:
        ps = sorted(acoustic.phrases, key=lambda p: p.start)
        for i, (p, q) in enumerate(zip(ps, ps[1:], strict=False)):
            if q.start - p.end >= MIN_SPAN_S:
                out.append(_auto(PHRASE, i, p.end, q.start, CANDIDATE, f"phrase/{ver}" if ver else "phrase", ver))
    return tuple(sorted(out, key=lambda s: (s.start, s.end)))


def effective(state: ProtectState | None, auto: Iterable[Span] = ()) -> tuple[Span, ...]:
    """화면과 내보내기가 쓰는 목록: 사용자가 정한 것 + 아직 결정하지 않은 자동 후보. 같은 자리의 후보는 사용자 결정이 가린다."""
    mine = state.spans if state is not None else ()
    # 후보에서 온 결정은 후보의 종류와 시각으로 견준다 (유형을 쉼표로 바꿔도 원래 숨 후보가 다시 나오지 않게)
    decided = [(s.kind, (s.start, s.end)) if s.origin is None else (s.source.split("/")[0], s.origin) for s in mine]
    rest = [c for c in auto if not any(k == c.kind and same_place(at, (c.start, c.end)) >= MATCH for k, at in decided)]
    return tuple(sorted((*mine, *rest), key=lambda s: (s.start, s.end, s.span_id)))


def decide(span: Span, status: str, **changes) -> Span:
    """후보나 구간에 결정을 적는다. 자동 후보면 새 id로 저장할 구간을 만든다."""
    auto = span.span_id.startswith("auto:")
    out = replace(span, span_id=f"protect_{new_id()}" if auto else span.span_id, status=status, **changes)
    if (out.start, out.end, out.kind) != (span.start, span.end, span.kind):
        out = replace(out, user_edited=True)
    check(out)
    return out


def split_apply(spans: Iterable[Span], confirmed: bool = True, auto_breath: bool = False, auto_phrase: bool = False) -> tuple[Span, ...]:
    """내보내기 정리에서 지킬 구간. 자동 후보는 사용자가 고른 종류만."""
    out = []
    for s in spans:
        if (s.status == CONFIRMED and confirmed) or (s.status == CANDIDATE and ((s.kind == BREATH and auto_breath) or (s.kind == PHRASE and auto_phrase))):
            out.append(s)
    return tuple(out)


# --- 저장 ------------------------------------------------------------------------------


def to_dict(state: ProtectState) -> dict:
    return {"spans": [{"id": s.span_id, "start": s.start, "end": s.end, "kind": s.kind, "status": s.status, "source": s.source,
                       "voice_ids": list(s.voice_ids), "user_edited": s.user_edited, "version": s.version,
                       "origin": None if s.origin is None else list(s.origin)} for s in state.spans]}


def from_dict(d: dict, warnings: list[str] | None = None) -> ProtectState:
    """읽을 수 없는 항목은 건너뛰고 알린다 (나머지는 살린다)."""
    out, bad, seen = [], 0, set()
    for x in (d.get("spans") if isinstance(d, dict) else None) or ():
        try:
            o = x.get("origin")
            s = Span(str(x["id"]), float(x["start"]), float(x["end"]), str(x["kind"]), str(x["status"]), str(x.get("source") or USER),
                     tuple(str(v) for v in x.get("voice_ids") or ()), bool(x.get("user_edited")), str(x.get("version") or ""),
                     None if not o else (float(o[0]), float(o[1])))
            check(s)
            if s.span_id in seen:
                raise ValueError("id 겹침")
        except (KeyError, TypeError, ValueError, IndexError, AttributeError, EditError):
            bad += 1
            continue
        seen.add(s.span_id)
        out.append(s)
    if bad and warnings is not None:
        warnings.append(f"보호 구간 {bad}개를 읽지 못해 뺐습니다.")
    return ProtectState(tuple(out))
