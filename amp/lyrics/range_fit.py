"""메인 보컬의 고른 구간만 다시 맞추기 (v0.8.7). 순수 계산과, 정렬 모델을 부르는 ``fit``·``suspects``.

화음 성부의 구간 맞추기(``amp.engine.harmony.range_align``)와 같은 규칙을 쓴다. 다른 점은 셋이다.
- 결과는 초안 파일이 아니라 ``Candidate`` 하나다. 넣기 전까지 문서도 저장 파일도 바뀌지 않는다
- 이미 직접 고친 음절도 시작점을 새로 찍으면 옮긴다. 찍지 않은 것과 잠근 것은 벽이다
- 고른 음절만 넣을 수 있다. 넣고 나서 순서가 뒤집히는 조합은 넣지 않고 함께 골라야 할 음절을 알린다

글자, 발음, 음표, 잠금, 지운 가사는 읽기만 한다. 가사 인식(Whisper)은 부르지 않는다."""

from __future__ import annotations

import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace

from amp.core.errors import EditError
from amp.engine.harmony import align_risk as AR
from amp.engine.harmony import range_align as RA
from amp.lyrics import linking
from amp.lyrics.model import LyricsState, SyllableTiming

ACTION = "구간 다시 맞추기"
SAME_S = 0.05  # 다시 계산한 자리가 지금 자리와 이만큼 가까우면 같은 자리로 본다
FAR_S = 1.0  # 이보다 멀면 의심할 자리다
MAX_PINS = 2


@dataclass(frozen=True)
class Change:
    """음절 하나의 전후."""

    id: str
    text: str
    old: tuple[float | None, float | None]
    new: tuple[float, float]
    origin: str  # range / pinned / trim(구간 앞 음절의 끝만 당김)


@dataclass(frozen=True)
class Candidate:
    """다시 맞춘 후보. base는 계산에 쓴 가사 상태다."""

    base: LyricsState
    times: Mapping[str, SyllableTiming]
    ids: tuple[str, ...]
    pins: Mapping[str, float]
    span: tuple[float, float]
    trimmed: tuple[str, ...] = ()
    failed: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    info: dict = field(default_factory=dict)
    elapsed: float = 0.0

    @property
    def changes(self) -> tuple[Change, ...]:
        out = []
        for s in self.base.text.syllables:
            t, o = self.times.get(s.id), self.base.alignment.timing(s.id)
            if t is not None and (o.start, o.end) != (t.start, t.end):
                out.append(Change(s.id, s.text, (o.start, o.end), (t.start, t.end), "trim" if s.id in self.trimmed else "pinned" if s.id in self.pins else "range"))
        return tuple(out)


def held(state: LyricsState, pins: Iterable[str] = ()) -> set[str]:
    """움직이지 않는 음절: 잠갔거나 직접 정한 시각. 직접 정한 것은 시작점을 새로 찍으면 풀린다."""
    pins = set(pins)
    return {i for i, t in state.alignment.timings.items() if t.aligned and (i in state.guard.locks or t.user_edited and not t.stale and i not in pins)}


def spots(state: LyricsState, pins: Iterable[str] = ()) -> list[RA.Spot]:
    walls, al = held(state, pins), state.alignment
    return [RA.Spot(s.id, s.text, t.start if (t := al.timing(s.id)).aligned else None, t.end if t.aligned else None, s.id in walls) for s in state.text.syllables]


def plan(state: LyricsState, ids: Iterable[str], pins: Mapping[str, float], lo: float, hi: float):
    """(찾을 창들, (첫 순번, 끝 순번)). 고정한 경계와 부딪히면 까닭을 적은 EditError. 모델을 부르지 않으므로 시작점을 찍을 때마다 불러도 된다."""
    if len(pins) > MAX_PINS:
        raise EditError(f"시작점은 {MAX_PINS}개까지 찍을 수 있습니다. 하나를 지우고 다시 찍으세요.")
    walls = held(state, pins)
    return RA.plan(spots(state, pins), [i for i in ids if i not in walls], dict(pins), lo, hi)


def reach(state: LyricsState, ids: Iterable[str], pins: Mapping[str, float], lo: float, hi: float) -> list[str]:
    """실제로 다시 놓일 음절. 시작점이 이웃 음절을 넘어가면 그 이웃도 함께 놓아야 순서가 산다. 놓기 전에 화면에 보인다."""
    a, b = plan(state, ids, pins, lo, hi)[1]
    walls = held(state, pins)
    want = set(ids)
    return [s.id for k, s in enumerate(state.text.syllables) if s.id in want or a <= k < b and s.id not in walls]


def line_ids(state: LyricsState, sid: str) -> list[str]:
    """그 음절이 든 줄의 음절."""
    return next(([s.id for s in ln.syllables] for ln in state.text.lines if any(s.id == sid for s in ln.syllables)), [])


def fit(state: LyricsState, req, ids: Iterable[str], pins: Mapping[str, float], duration: float, *, engine=None, progress=None, token=None) -> Candidate:
    """고른 음절만 다시 놓은 후보. 시작점이 없으면 그 구간만 짧게 잘라 다시 듣는다 (같은 소리를 그대로 다시 풀면 같은 답이 나온다)."""
    from amp.engine.context import CancelToken
    from amp.engine.harmony.voice_lyrics import readable
    from amp.lyrics.engine import LyricsEngine

    progress, token, eng, t0 = progress or (lambda f, m: None), token or CancelToken(), engine or LyricsEngine(), time.monotonic()
    pins = {k: 0.0 if -RA.EDGE_S <= float(v) < 0.0 else float(v) for k, v in pins.items()}
    windows, (a, b) = plan(state, ids, pins, 0.0, duration)
    rows = spots(state, pins)
    text = readable(state)
    unread = {s.id for s in text.text.syllables if not s.reading}
    clips = None if pins else [(windows[0].start, windows[-1].end)]
    out = eng.align_windows(req, text, [(list(w.ids), w.start, w.end) for w in windows], progress, token, **({"clips": clips} if clips else {}))
    ok = set(out.aligned) - unread
    found = {r["id"]: SyllableTiming(float(r["start"]), float(r["end"]), r.get("confidence"), str(r.get("start_source", "model")), str(r.get("end_source", "inferred"))) for r in out.results if r["id"] in ok}
    new, failed, trimmed = RA.settle(rows, windows, (a, b), pins, dict(state.alignment.timings), found, unread, duration)
    new = {k: replace(t, user_edited=True) if k in pins else t for k, t in new.items()}  # 직접 찍은 시각은 다음 정렬에서도 고정점이다
    return Candidate(state, new, tuple(ids), pins, (windows[0].start, windows[-1].end), trimmed, failed, tuple(out.warnings), {**out.info, "reused": out.reused}, round(time.monotonic() - t0, 2))


def _inverted(order: list[str], times) -> set[tuple[str, str]]:
    out, last = set(), None
    for i in order:
        t = times(i)
        if not t.aligned:
            continue
        if last is not None and t.start < times(last).start - 1e-6:
            out.add((last, i))
        last = i
    return out


def apply(state: LyricsState, c: Candidate, chosen: Iterable[str] | None = None, notes=(), relink: bool = False) -> LyricsState:
    """고른 음절의 시각만 바꾼 새 상태. 나머지는 그대로다. 후보를 만든 뒤 그 음절을 고쳤으면 넣지 않는다."""
    all_ids = [x.id for x in c.changes if x.origin != "trim"]
    ids = [i for i in all_ids if chosen is None or i in set(chosen)]
    if not ids:
        raise EditError("넣을 음절을 고르세요.")
    index = state.text.index
    now, was = state.alignment, c.base.alignment
    for i in ids:
        if i not in index or state.text.syllable(i).text != c.base.text.syllable(i).text or now.timing(i) != was.timing(i) or (i in state.guard.locks) != (i in c.base.guard.locks):
            raise EditError("후보를 만든 뒤에 이 구간의 가사가 바뀌었습니다. 다시 맞춘 다음 넣으세요. 지금 가사는 그대로입니다.")
    times = {i: c.times[i] for i in ids}
    order = [s.id for s in state.text.syllables]
    cut = [i for i in c.trimmed if i in index and now.timing(i) == was.timing(i)]
    for i in cut:  # 앞 음절의 끝은 바로 뒤의 음절을 넣을 때만 당긴다
        k = order.index(i)
        nxt = next((times[j].start for j in order[k + 1:] if j in times), None)
        if nxt is not None and (now.timing(i).end or 0.0) > nxt and next((j for j in order[k + 1:] if now.timing(j).aligned or j in times), None) in times:
            times[i] = replace(now.timing(i), end=max(now.timing(i).start + 0.01, nxt))
    after = replace(state, alignment=replace(now.with_timings(times), model=dict(now.model or {}) or {k: v for k, v in c.info.items() if k != "stats"}))
    bad = _inverted(order, after.alignment.timing) - _inverted(order, now.timing)
    if bad:
        x, y = min(bad, key=lambda p: order.index(p[0]))
        name = lambda i: state.text.syllable(i).text  # noqa: E731
        raise EditError(f"고른 것만 넣으면 '{name(x)}'와(과) '{name(y)}'의 순서가 뒤집힙니다. 두 음절을 함께 고르거나 함께 빼세요. 지금 가사는 그대로입니다.")
    if relink and notes:
        after = linking.auto_link(after, notes, only=ids)
    return after.with_history(ACTION, f"{len(ids)}음절" + (f", 직접 찍은 시작점 {sum(i in c.pins for i in ids)}개" if c.pins else ""))


def outside(before: LyricsState, after: LyricsState, ids: Iterable[str]) -> list[str]:
    """고르지 않았는데 시작이 바뀐 음절. 늘 비어 있어야 한다."""
    ids = set(ids)
    return [s.id for s in before.text.syllables if s.id not in ids and before.alignment.timing(s.id).start != after.alignment.timing(s.id).start]


def suspects(state: LyricsState, req, notes=(), *, duration: float | None = None, engine=None, progress=None, token=None) -> list[dict]:
    """메인 보컬에서 크게 어긋났을 구간 [{start, end, ids, text, why}]. 시각은 고치지 않는다. 여기 없는 자리도 틀릴 수 있다.

    보관한 정렬 모델 출력으로 전체를 한 번 더 놓아 보고 견준다. 직접 정한 음절은 고정점이고 의심하지 않는다."""
    from amp.engine.harmony.voice_lyrics import readable
    from amp.lyrics.engine import LyricsEngine

    out: list[dict] = []
    al, walls = state.alignment, held(state)
    if any(t.aligned for t in al.timings.values()):
        res = (engine or LyricsEngine()).align(req, readable(state), mode="all", duration=duration, progress=progress, token=token, check=True)
        again = {r["id"]: r for r in res.results if r["id"] in set(res.aligned)}
        rows, got = [], {}
        for k, ln in enumerate(state.text.lines):
            for s in ln.syllables:
                t = al.timing(s.id)
                if t.aligned:
                    rows.append(AR.Syl(s.id, s.text, k, t.start, t.end, t.start_source))
        same = [r for r in rows if r.id in again and r.id not in walls and abs(again[r.id]["start"] - r.start) <= SAME_S]
        got = dict(AR.judge(same, res.check, lambda t: t, None, [(n.start, n.end) for n in notes]))
        for r in rows:
            if r.id in again and r.id not in walls and abs(again[r.id]["start"] - r.start) > FAR_S:
                got[r.id] = (AR.RISK, [f"전체를 다시 맞추면 {abs(again[r.id]['start'] - r.start):.1f}초 떨어진 자리에 놓입니다"])
        out += [{**x, "kind": "risk"} for x in AR.ranges(rows, got) if x["kind"] == AR.RISK]
    order = state.text.syllables
    run: list = []
    for k, s in enumerate((*order, None)):  # 시각이 없거나 글자가 바뀐 음절
        t = al.timing(s.id) if s is not None else None
        if t is not None and (not t.aligned or t.stale):
            run.append(k)
            continue
        if run:
            a = next((al.timing(order[j].id).end for j in range(run[0] - 1, -1, -1) if al.timing(order[j].id).aligned), 0.0)
            b = next((al.timing(order[j].id).start for j in range(run[-1] + 1, len(order)) if al.timing(order[j].id).aligned), duration if duration else a + 5.0)
            out.append({"kind": "missing", "start": a, "end": max(b, a + 0.3), "ids": [order[j].id for j in run], "text": "".join(order[j].text for j in run), "why": "시각이 없거나 글자가 바뀐 음절입니다"})
            run = []
    return sorted(out, key=lambda r: (r["start"], r["end"]))
