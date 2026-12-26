"""성부 편집과 재분석 반영 (v0.7.4). Qt 비의존 순수 함수: 구간(HarmonyRegion)을 받아 새 구간을 돌려준다.

지키는 것
- 음표를 저절로 지우지 않는다. 병합해도 두 성부의 음표가 모두 남고, 겹침·중복은 미리보기와 검토 항목으로 알린다
- 음표 id는 옮겨도 바뀌지 않는다 (가사 연결·표시가 따라간다). 음표는 언제나 한 성부에만 있다
- 재분석은 결과 범위 안에 완전히 들어온 음표만 바꾼다. 경계에 걸친 음표와 범위 밖은 그대로 둔다
- 잠근 성부는 어떤 재분석 방식에서도 바꾸지 않는다. 나머지 보호 규칙은 HarmonyRegion.is_protected
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Iterable

import numpy as np

from amp.core import editing
from amp.core.errors import EditError
from amp.core.ids import new_id
from amp.core.model import Note
from amp.engine.harmony import lyrics_move as LM
from amp.engine.harmony import match as MT
from amp.engine.harmony.analysis import RegionResult
from amp.engine.harmony.state import (EXCLUDED, GONE, TAKE, UNCLEAR, HarmonyRegion, Voice, auto_voice_curve, curve_of, deleted_notes, mark_deletions,
                                      new_voice_id, paste, scope_of, working_note)
from amp.lyrics import linking

EPS = 1e-6
OVERLAP_LIMIT = 0.2  # 새 음표 길이의 20%보다 많이 지킨 음표와 겹치면 넣지 않는다 (merge.plan_reanalysis와 같은 값)

# 재분석 반영 방식
SEPARATE, AUTO_ONLY, PROTECT, REPLACE = "separate", "auto_only", "protect", "replace"
MODE_LABELS = {SEPARATE: "새 결과로 따로 보관 (작업본은 그대로)",
               AUTO_ONLY: "자동 음표만 교체 (있는 성부 안에서만)",
               PROTECT: "사용자 편집을 보호하며 교체 (성부 구성도 새 결과로)",
               REPLACE: "구간 전체 교체 (고친 음표도 바뀜)"}


def _voice(region: HarmonyRegion, vid: str, *, writable: bool = True) -> Voice:
    try:
        v = region.voice(vid)
    except KeyError as e:
        raise EditError(str(e.args[0])) from None
    if writable and v.locked:
        raise EditError(f"'{v.name}' 성부가 잠겨 있습니다. 잠금을 풀고 다시 하세요.")
    return v


# --- 궤적 --------------------------------------------------------------------------------


def _arrays(region: HarmonyRegion, voice: Voice) -> tuple[np.ndarray, np.ndarray]:
    f = np.full(region.frames, np.nan, dtype=np.float32)
    c = np.zeros(region.frames, dtype=np.float32)
    if voice.curve is not None:
        s = int(round(voice.curve.start_time * voice.curve.frame_rate))
        paste(f, region.start_frame, voice.curve.f0_hz, s)
        paste(c, region.start_frame, voice.curve.confidence, s)
    return f, c


def _covered(region: HarmonyRegion, notes: Iterable[Note]) -> np.ndarray:
    out = np.zeros(region.frames, bool)
    fr, g = region.frame_rate, region.start_frame
    for n in notes:
        a, b = int(np.floor(n.start * fr + EPS)) - g, int(np.ceil(n.end * fr - EPS)) - g
        out[max(0, a):max(0, b)] = True
    return out


def _with_curve(region: HarmonyRegion, voice: Voice, f: np.ndarray, c: np.ndarray, edited: bool = True) -> Voice:
    return replace(voice, curve=curve_of(region.start_frame, region.frame_rate, f, np.where(np.isfinite(f), c, 0.0)), curve_edited=edited)


def _transfer(src, dst, move: np.ndarray, keep: np.ndarray):
    """src·dst = (f0, conf). move 프레임을 src에서 dst로 옮긴다. dst가 이미 소리 내고 keep인 프레임은 dst 것을 남긴다."""
    sf, sc = (x.copy() for x in src)
    df, dc = (x.copy() for x in dst)
    on = move & np.isfinite(sf)
    put = on & ~(keep & np.isfinite(df))
    df[put], dc[put] = sf[put], sc[put]
    sf[on], sc[on] = np.nan, 0.0
    return (sf, sc), (df, dc)


# --- 성부 관리 ---------------------------------------------------------------------------


def add_voice(region: HarmonyRegion, name: str = "") -> tuple[HarmonyRegion, str]:
    v = Voice(new_voice_id(), name.strip() or region.next_voice_name())
    return replace(region, voices=region.voices + (v,)), v.voice_id


def rename_voice(region: HarmonyRegion, vid: str, name: str) -> HarmonyRegion:
    name = " ".join(name.split())
    if not name:
        raise EditError("성부 이름을 입력하세요.")
    return region.with_voice(replace(_voice(region, vid, writable=False), name=name[:40]))


def delete_voice(region: HarmonyRegion, vid: str) -> HarmonyRegion:
    _voice(region, vid)
    return mark_deletions(region, replace(region, voices=tuple(v for v in region.voices if v.voice_id != vid), protect=region.protect.without_voice(vid)))


def move_notes(region: HarmonyRegion, note_ids: Iterable[str], target: str) -> HarmonyRegion:
    """고른 음표를 다른 성부로. 그 음표 아래의 피치 궤적과, 음표가 모두 옮겨지는 어절의 가사도 함께 옮긴다."""
    ids = set(note_ids)
    dst = _voice(region, target)
    sources = [v for v in region.voices if v.voice_id != target and any(n.id in ids for n in v.notes)]
    if not sources:
        raise EditError("다른 성부로 옮길 음표가 없습니다.")
    for v in sources:
        _voice(region, v.voice_id)
    d = _arrays(region, dst)
    for v in sources:
        moving = tuple(n for n in v.notes if n.id in ids)
        rest = tuple(n for n in v.notes if n.id not in ids)
        s, d = _transfer(_arrays(region, v), d, _covered(region, moving) & ~_covered(region, rest), _covered(region, dst.notes))
        keep, moved, _ = LM.take(v.lyrics, [n.id for n in moving])
        region = region.with_voice(_with_curve(region, replace(v, notes=rest, lyrics=keep), *s))
        dst = replace(dst, notes=tuple(sorted(dst.notes + moving, key=lambda n: (n.start, n.pitch, n.id))), lyrics=LM.put(dst.lyrics, moved))
    return region.with_voice(_with_curve(region, dst, *d))


def split_voice(region: HarmonyRegion, vid: str, note_ids: Iterable[str], name: str = "") -> tuple[HarmonyRegion, str]:
    """한 성부에서 고른 음표를 새 성부로 뗀다 (새 성부는 원래 성부 바로 뒤)."""
    v = _voice(region, vid)
    ids = {n.id for n in v.notes} & set(note_ids)
    if not ids:
        raise EditError("새 성부로 나눌 음표를 고르세요.")
    if len(ids) == len(v.notes):
        raise EditError("성부의 음표를 모두 골랐습니다. 일부만 고르세요.")
    new = Voice(new_voice_id(), name.strip() or region.next_voice_name())
    i = region.index(vid) + 1
    region = replace(region, voices=region.voices[:i] + (new,) + region.voices[i:])
    return move_notes(region, ids, new.voice_id), new.voice_id


@dataclass(frozen=True)
class MergePreview:
    notes: int  # 합친 뒤 음표 수
    overlaps: int  # 시간이 겹치는 음표 쌍
    duplicates: tuple[tuple[str, str], ...]  # 같은 음높이로 절반 넘게 겹치는 (남는 쪽 음표, 합쳐질 음표)
    curve_conflicts: float  # 두 성부가 다른 높이로 함께 소리 내는 시간(초). 궤적은 남는 성부 것을 쓴다
    lyric_lines: int  # 함께 옮겨지는 가사 줄 수

    def text(self) -> str:
        t = [f"음표 {self.notes}개가 됩니다."]
        if self.overlaps:
            t.append(f"시간이 겹치는 음표가 {self.overlaps}쌍 있습니다. 지우지 않고 모두 남깁니다.")
        if self.duplicates:
            t.append(f"그중 {len(self.duplicates)}쌍은 같은 음입니다. 두 사람이 함께 부른 음일 수 있어 그대로 두고 검토 목록에 올립니다.")
        if self.curve_conflicts >= 0.05:
            t.append(f"두 성부의 피치가 다른 시간이 {self.curve_conflicts:.1f}초입니다. 이 부분 피치 곡선은 남는 성부 것을 씁니다.")
        if self.lyric_lines:
            t.append(f"가사 {self.lyric_lines}줄이 함께 옮겨집니다.")
        return "\n".join(t)


def _ov(a: Note, b: Note) -> float:
    return max(0.0, min(a.end, b.end) - max(a.start, b.start))


def _overlap_pairs(A: Iterable[Note], B: Iterable[Note]):
    return [(a, b) for a in A for b in B if _ov(a, b) > 0.02]


def same_note(a: Note, b: Note) -> bool:
    return a.pitch == b.pitch and _ov(a, b) > 0.5 * min(a.duration, b.duration)


def merge_preview(region: HarmonyRegion, target: str, other: str) -> MergePreview:
    a, b = _voice(region, target, writable=False), _voice(region, other, writable=False)
    if target == other:
        raise EditError("서로 다른 성부를 고르세요.")
    pairs = _overlap_pairs(a.notes, b.notes)
    A, B = region.matrix((a, b))
    with np.errstate(invalid="ignore"):
        conflict = float((np.abs(MT.cents(A) - MT.cents(B)) > MT.TOL_CENTS).sum()) / region.frame_rate
    return MergePreview(len(a.notes) + len(b.notes), len(pairs), tuple((x.id, y.id) for x, y in pairs if same_note(x, y)),
                        conflict, len(b.lyrics.text.lines))


def merge_voices(region: HarmonyRegion, target: str, other: str) -> HarmonyRegion:
    """other를 target에 합친다. 음표·가사는 모두 남는다. 합친 음표는 배정을 사람이 정한 것이므로 '사용자 수정'이 된다."""
    if target == other:
        raise EditError("서로 다른 성부를 고르세요.")
    a, b = _voice(region, target), _voice(region, other)
    fa = _arrays(region, a)
    _, d = _transfer(_arrays(region, b), fa, np.ones(region.frames, bool), np.ones(region.frames, bool))
    lyr = b.lyrics
    merged = replace(a, notes=tuple(sorted(a.notes + b.notes, key=lambda n: (n.start, n.pitch, n.id))), lyrics=LM.put(a.lyrics, lyr))
    region = region.with_voice(_with_curve(region, merged, *d))
    return replace(region, voices=tuple(v for v in region.voices if v.voice_id != other), protect=region.protect.without_voice(other, target))


def notes_in_span(notes: Iterable[Note], t0: float, t1: float) -> tuple[Note, ...]:
    """길이의 절반 넘게 [t0, t1]에 들어온 음표."""
    return tuple(n for n in notes if min(n.end, t1) - max(n.start, t0) > 0.5 * n.duration)


def swap_voices(region: HarmonyRegion, a: str, b: str, t0: float, t1: float) -> HarmonyRegion:
    """시간 구간 [t0, t1]에서 두 성부의 음표·피치·가사를 바꾼다. 음표를 자르지 않고, 절반 넘게 들어온 음표만 바꾼다."""
    if a == b:
        raise EditError("서로 다른 성부를 고르세요.")
    t0, t1 = max(min(t0, t1), region.start), min(max(t0, t1), region.end)
    if t1 - t0 < 0.03:
        raise EditError("교환할 시간 구간이 너무 짧습니다.")
    va, vb = _voice(region, a), _voice(region, b)
    na, nb = notes_in_span(va.notes, t0, t1), notes_in_span(vb.notes, t0, t1)
    if not na and not nb:
        raise EditError("이 구간에 교환할 음표가 없습니다.")
    return _exchange(region, a, b, {n.id for n in na}, {n.id for n in nb}, t0, t1)


def _exchange(region: HarmonyRegion, a: str, b: str, ia: set[str], ib: set[str], t0: float, t1: float) -> HarmonyRegion:
    """a의 음표 ia와 b의 음표 ib를 바꾼다. 피치는 [t0, t1]과 옮긴 음표가 덮는 프레임에서, 남는 음표가 덮는 곳은 빼고 바꾼다."""
    va, vb = _voice(region, a), _voice(region, b)
    na, nb = tuple(n for n in va.notes if n.id in ia), tuple(n for n in vb.notes if n.id in ib)
    ra, rb = tuple(n for n in va.notes if n.id not in ia), tuple(n for n in vb.notes if n.id not in ib)
    times = (region.start_frame + np.arange(region.frames)) / region.frame_rate
    span = (times >= t0 - EPS) & (times < t1 - EPS)
    ma = (span | _covered(region, na)) & ~_covered(region, ra)
    mb = (span | _covered(region, nb)) & ~_covered(region, rb)
    (fa, ca), (fb, cb) = _arrays(region, va), _arrays(region, vb)
    keep_a, keep_b = np.where(ma, np.nan, fa), np.where(mb, np.nan, fb)
    put_a, put_b = mb & np.isfinite(fb) & ~np.isfinite(keep_a), ma & np.isfinite(fa) & ~np.isfinite(keep_b)
    new_a, new_b = np.where(put_a, fb, keep_a), np.where(put_b, fa, keep_b)
    la, moved_a, _ = LM.take(va.lyrics, ia)
    lb, moved_b, _ = LM.take(vb.lyrics, ib)
    order = lambda ns: tuple(sorted(ns, key=lambda n: (n.start, n.pitch, n.id)))  # noqa: E731
    region = region.with_voice(_with_curve(region, replace(va, notes=order(ra + nb), lyrics=LM.put(la, moved_b)), new_a, np.where(put_a, cb, ca)))
    return region.with_voice(_with_curve(region, replace(vb, notes=order(rb + na), lyrics=LM.put(lb, moved_a)), new_b, np.where(put_b, ca, cb)))


# --- 연결 경고에서 교환 (v0.7.4.5) ---------------------------------------------------------------

EDGE_S = 0.05  # 경계를 이만큼까지 넘는 음표는 구간 안의 음표로 본다. 실제로 바뀌는 범위는 계획의 changed에 적는다
STRADDLE, TOUCHED, CLASH = "straddle", "touched", "clash"
STAY_REASONS = {STRADDLE: "구간 경계에 걸침", TOUCHED: "직접 고쳤거나 표시했거나 가사를 확정함", CLASH: "옮길 자리에 남는 음표와 겹침"}


@dataclass(frozen=True)
class SwapPlan:
    """두 성부를 구간에서 바꾸는 계획. before를 보고 만들었으므로 작업본이 before가 아니면 반영하지 않는다."""

    before: HarmonyRegion
    region: HarmonyRegion  # 반영한 뒤의 구간. blocked면 before와 같다
    a: str
    b: str
    t0: float
    t1: float
    moved: tuple[tuple[str, str], ...] = ()  # (음표 id, 가는 성부)
    split: tuple[str, ...] = ()  # 나눠서 뒤쪽(안쪽)만 옮긴 원래 음표 id
    stays: tuple[tuple[str, str, str], ...] = ()  # (음표 id, 있는 성부, 이유)
    words: int = 0  # 함께 옮기는 어절
    partial_words: int = 0  # 음표 일부만 옮겨 남는 어절 (옮긴 음표와의 연결만 끊긴다)
    blocked: str = ""

    @property
    def changed(self) -> tuple[float, float] | None:
        """실제로 바뀌는 시간 범위."""
        if self.blocked:
            return None
        ids = {i for i, _v in self.moved}
        ns = [n for v in self.region.voices if v.voice_id in (self.a, self.b) for n in v.notes if n.id in ids]
        return min([self.t0, *(n.start for n in ns)]), max([self.t1, *(n.end for n in ns)])

    def text(self) -> str:
        if self.blocked:
            return self.blocked
        r = self.before
        name = {x: r.voice(x).name for x in (self.a, self.b)}
        n = {x: sum(v == x for _i, v in self.moved) for x in name}
        lo, hi = self.changed
        t = [f"{name[self.a]} → {name[self.b]} 음표 {n[self.b]}개, {name[self.b]} → {name[self.a]} 음표 {n[self.a]}개를 옮깁니다. 바뀌는 범위 {lo:.2f}~{hi:.2f}초."]
        if self.split:
            t.append(f"경계에 걸친 음표 {len(self.split)}개를 나눠 구간 안쪽만 옮깁니다.")
        for why, label in STAY_REASONS.items():
            k = [i for i, _v, w in self.stays if w == why]
            if k:
                t.append(f"그대로 두는 음표 {len(k)}개: {label}")
        if self.words:
            t.append(f"음표와 연결된 가사 {self.words}어절도 함께 옮깁니다.")
        if self.partial_words:
            t.append(f"음표 일부만 옮겨지는 가사 {self.partial_words}어절은 원래 성부에 남고, 옮긴 음표와의 연결만 끊깁니다.")
        return "\n".join(t)


def _changed_by_user(auto: dict[str, Note], n: Note) -> bool:
    """사용자가 넣었거나 시간·음높이를 고친 음표인가. 성부만 옮긴 음표는 아니다 (교환을 되돌리거나 이어서 할 수 있게)."""
    src = auto.get(n.origin_ids[0]) if len(n.origin_ids) == 1 else None
    return src is None or abs(src.start - n.start) > 1e-9 or abs(src.end - n.end) > 1e-9 or src.pitch != n.pitch


def plan_swap(region: HarmonyRegion, a: str, b: str, t0: float, t1: float, *, split: bool = False, touched: bool = False) -> SwapPlan:
    """[t0, t1]에서 두 성부를 바꾸는 계획. 작업본은 바꾸지 않는다.

    처음에는 구간 안에 온전히 든 자동 음표만 옮긴다. 경계에 걸친 음표를 나눠서 옮길지(split), 직접 고친 음표도 옮길지(touched)는 사용자가 정한다.
    남는 음표와 겹치게 되는 음표는 옮기지 않는다. 잠근 성부가 있으면 아무것도 옮기지 않는다."""
    t0, t1 = max(min(t0, t1), region.start), min(max(t0, t1), region.end)
    stop = lambda why: SwapPlan(region, region, a, b, t0, t1, blocked=why)  # noqa: E731
    if a == b or min(region.index(a), region.index(b)) < 0:
        return stop("서로 다른 성부 둘을 고르세요.")
    if t1 - t0 < 0.03:
        return stop("교환할 시간 구간이 너무 짧습니다.")
    locked = [region.voice(x).name for x in (a, b) if region.voice(x).locked]
    if locked:
        return stop(f"{', '.join(locked)} 성부가 잠겨 있어 바꾸지 않습니다. 잠금을 풀고 다시 하세요.")
    pair = {a: region.voice(a), b: region.voice(b)}
    go: dict[str, list[Note]] = {a: [], b: []}  # 있던 성부 → 옮길 음표
    stay: dict[str, list[Note]] = {a: [], b: []}
    why: list[tuple[str, str, str]] = []
    cut: list[str] = []
    marks = dict(region.marks)
    auto = {n.id: n for r in (*region.results, *region.takes) for v in r.voices for n in v.notes}
    work = {}
    for vid, v in pair.items():
        sung = {lk.note_id for links in v.lyrics.alignment.links.values() for lk in links if lk.confirmed}
        notes, lyrics = [], v.lyrics
        for n in v.notes:
            if n.end <= t0 + EDGE_S and n.start < t0 or n.start >= t1 - EDGE_S and n.end > t1 or n.end <= t0 or n.start >= t1:
                stay[vid].append(n)  # 구간 밖이다. 이유를 적을 음표가 아니다
                notes.append(n)
                continue
            hard = n.id in sung or marks.get(n.id) is not None or _changed_by_user(auto, n)
            if hard and not touched:
                why.append((n.id, vid, TOUCHED))
                stay[vid].append(n)
                notes.append(n)
                continue
            if n.start < t0 - EDGE_S or n.end > t1 + EDGE_S:
                cuts = [t for t, on in ((t0, n.start < t0 - EDGE_S), (t1, n.end > t1 + EDGE_S)) if on]
                if not split:
                    why.append((n.id, vid, STRADDLE))
                    stay[vid].append(n)
                    notes.append(n)
                    continue
                parts, mark = [n], marks.pop(n.id, None)
                for t in cuts:
                    parts[-1:] = editing.split_note(parts[-1], t)
                inner = parts[1] if n.start < t0 - EDGE_S else parts[0]
                cut.append(n.id)
                for x in parts:
                    notes.append(x)
                    (go if x is inner else stay)[vid].append(x)
                    if mark:
                        marks[x.id] = mark
                lyrics = linking.reconcile(lyrics, [n], parts)
                continue
            go[vid].append(n)
            notes.append(n)
        work[vid] = replace(v, notes=tuple(notes), lyrics=lyrics)
    other = {a: b, b: a}
    while True:  # 옮기지 않는 음표가 늘면 그 음표와 겹치는 상대 음표도 못 옮긴다. 더 바뀌지 않을 때까지 본다
        bad = [(vid, n) for vid in go for n in go[vid] if any(_ov(n, k) > min(0.5 * n.duration, EDGE_S + EPS) for k in stay[other[vid]] if k.end > t0 + EPS and k.start < t1 - EPS)]
        if not bad:
            break
        for vid, n in bad:
            go[vid].remove(n)
            stay[vid].append(n)
            why.append((n.id, vid, CLASH))
    if not go[a] and not go[b]:
        reasons = ", ".join(f"{STAY_REASONS[k]} {sum(w == k for _i, _v, w in why)}개" for k in STAY_REASONS if any(w == k for _i, _v, w in why))
        return replace(stop("이 구간에 옮길 수 있는 음표가 없습니다." + (f" 남는 음표: {reasons}." if reasons else "")), stays=tuple(why))
    base = replace(region, voices=tuple(work.get(v.voice_id, v) for v in region.voices), marks=marks)
    ids = {vid: {n.id for n in go[vid]} for vid in go}
    taken = {vid: LM.take(work[vid].lyrics, ids[vid]) for vid in go}
    new = _exchange(base, a, b, ids[a], ids[b], t0, t1)
    count = lambda st: sum(len(ln.words) for ln in st.text.lines)  # noqa: E731
    return SwapPlan(region, new, a, b, t0, t1, tuple((n.id, other[vid]) for vid in (a, b) for n in go[vid]), tuple(cut), tuple(why),
                    sum(count(x[1]) for x in taken.values()), sum(x[2] for x in taken.values()))


# --- 재분석 반영 --------------------------------------------------------------------------


@dataclass(frozen=True)
class ApplyPlan:
    region: HarmonyRegion  # 반영한 뒤의 구간
    mode: str
    removed: int = 0  # 지운 자동 음표 (전체 교체면 고친 음표도 포함)
    removed_edited: int = 0  # 그중 사용자가 고쳤거나 표시한 음표
    added: int = 0
    kept: int = 0  # 범위 안에서 지킨 음표
    dropped: int = 0  # 지킨 음표와 겹쳐 넣지 않은 새 음표
    deleted: int = 0  # 사용자가 지운 자리라 넣지 않은 새 음표
    restored: int = 0  # 전체 교체: 사용자가 지운 자리에 다시 넣는 새 음표
    new_voices: tuple[str, ...] = ()
    removed_voices: tuple[str, ...] = ()
    skipped_voices: int = 0  # 새 결과에만 있어 넣지 않은 성부 (자동 음표만 교체)
    skipped_notes: int = 0  # 그 성부들의 음표
    replaced: int = 0  # 넣는 음표 가운데 같은 성부에서 지우는 음표와 겹치는 것
    vanished: int = 0  # 지우는 음표 가운데 겹치는 새 음표가 없는 것
    held: int = 0  # 잠근 성부에 들어갈 자리라 넣지 않은 새 음표
    unmatched: tuple[str, ...] = ()  # 새 결과에서 짝을 찾지 못한 기존 성부
    locked: tuple[str, ...] = ()
    pairs: tuple[tuple[str, str], ...] = field(default=())  # (기존 성부 이름, 새 결과의 성부 이름)

    def counts(self) -> dict[str, int]:
        """미리보기의 개수 (v0.7.4.3). 유지·지움은 작업본 음표, 나머지는 새 결과의 음표를 센다."""
        return {"유지": self.kept, "추가": self.added - self.replaced, "교체": self.replaced, "제외": self.deleted + self.skipped_notes + self.held,
                "충돌": self.dropped, "지움": self.vanished}

    @property
    def needs_consent(self) -> bool:
        """사용자가 고치거나 지운 내용을 되돌리는 반영인가. 확인을 따로 받는다."""
        return self.mode == REPLACE and self.removed_edited + self.restored > 0

    def text(self) -> str:
        if self.mode == SEPARATE:
            return "새 결과를 따로 보관했습니다. 작업본은 바뀌지 않습니다."
        t = [f"음표 {self.removed}개를 지우고 {self.added}개를 넣습니다. 범위 안에서 {self.kept}개를 그대로 둡니다."]
        if self.removed_edited:
            t.append(f"지우는 음표 가운데 {self.removed_edited}개는 직접 고치거나 표시한 음표, 또는 가사를 확정한 음표입니다.")
        if self.dropped:
            t.append(f"지킨 음표와 겹치는 새 음표 {self.dropped}개는 넣지 않습니다.")
        if self.deleted:
            t.append(f"직접 지운 음표 자리의 새 음표 {self.deleted}개는 넣지 않습니다.")
        if self.restored:
            t.append(f"직접 지운 음표 자리에도 새 음표 {self.restored}개를 넣습니다.")
        if self.new_voices:
            t.append("새 성부: " + ", ".join(self.new_voices))
        if self.removed_voices:
            t.append("비어서 없어지는 성부: " + ", ".join(self.removed_voices))
        if self.skipped_voices:
            t.append(f"새 결과에만 있는 성부 {self.skipped_voices}개는 넣지 않습니다.")
        if self.unmatched:
            t.append("새 결과에서 같은 성부를 찾지 못함: " + ", ".join(self.unmatched))
        if self.locked:
            t.append("잠겨 있어 바꾸지 않음: " + ", ".join(self.locked))
        return "\n".join(t)


def correspondence(region: HarmonyRegion, result: RegionResult) -> dict[int, int]:
    """작업본 성부 번호 → 새 결과 성부 번호 (결과 범위에서 비교). 짝이 없으면 넣지 않는다."""
    if not region.voices or not result.voices:
        return {}
    T = result.frames
    old = np.full((len(region.voices), T), np.nan)
    M = region.matrix()
    for i in range(len(M)):
        paste(old[i], result.start_frame, M[i], region.start_frame)
    new = np.stack([v.f0_hz for v in result.voices]).astype(np.float64)
    return {p.a: p.b for p in MT.match_voices(old, new)}


def apply_result(region: HarmonyRegion, result: RegionResult, mode: str) -> ApplyPlan:
    """재분석 결과를 반영한 구간과 바뀌는 내용. 부르는 쪽이 plan.text()를 보여 주고 확정한다."""
    if mode not in MODE_LABELS:
        raise ValueError(f"알 수 없는 반영 방식: {mode}")
    if result.start < region.start - 0.011 or result.end > region.end + 0.011:
        raise EditError("분석 결과가 이 구간을 벗어납니다.")
    kind = scope_of(result)
    if kind == TAKE and mode == SEPARATE:  # 구간 전체의 결과 목록(results)에는 넣지 않는다. 구버전이 거기서 골라 구간 전체에 반영할 수 있다
        return ApplyPlan(region.with_take(result), mode)
    if kind == TAKE:
        raise EditError("성부 하나만 다시 채보한 결과라 구간 전체에 반영할 수 없습니다. '음원 분리'에서 그 성부에만 반영하세요.")
    if kind == UNCLEAR and mode != SEPARATE:
        raise EditError("성부 하나만 채보한 결과일 수 있어 구간 전체에 반영하지 않습니다. 반영하면 다른 성부의 음표가 지워질 수 있습니다. 결과 파일은 그대로 둡니다.")
    region = region.with_result(result)
    if mode == SEPARATE:
        return ApplyPlan(region, mode)
    full = result.start <= region.start + 0.011 and result.end >= region.end - 0.011
    r0, r1 = (-np.inf, np.inf) if full else (result.start - EPS, result.end + EPS)
    pair = correspondence(region, result)
    pair_names = tuple((region.voices[i].name, result.voices[j].name) for i, j in sorted(pair.items()))
    inside = lambda n: n.start >= r0 and n.end <= r1  # noqa: E731
    overall = lambda n: n.end > r0 and n.start < r1  # noqa: E731

    protected: dict[str, set[str]] = {}
    lyric_held: set[str] = set()
    for v in region.voices:
        sung = {lk.note_id for links in v.lyrics.alignment.links.values() for lk in links if lk.confirmed}  # 사용자가 확정한 가사 연결
        lyric_held |= sung
        protected[v.voice_id] = {n.id for n in v.notes if not inside(n) or v.locked or (mode != REPLACE and (n.id in sung or region.is_protected(v, n)))}
    erased: dict[str, list[Note]] = {}
    dropped_by_user = deleted_notes(region)
    for vid, n in dropped_by_user:
        if inside(n):
            erased.setdefault(vid, []).append(n)
    taken = {n.id for v in region.voices for n in v.notes}

    def fresh(notes) -> list[Note]:
        """새 결과의 작업 음표. 같은 결과를 다시 반영할 때 지킨 음표와 id가 겹치지 않게 새 id를 준다."""
        return [working_note(n) if n.id not in taken else working_note(n).with_(id=new_id()) for n in notes]

    fresh_of = {i: fresh(result.voices[j].notes) for i, j in pair.items()}
    moved_away = []  # 사용자가 다른 성부로 옮겨 둔 자동 음표: 새 결과가 같은 음을 원래 성부에 또 넣지 않게 한다
    for i, v in enumerate(region.voices):
        for n in v.notes:
            if n.id in protected[v.voice_id] and overall(n) and not any(same_note(n, f) for f in fresh_of.get(i, ())):
                moved_away.append((v.voice_id, n))

    res_mask = np.zeros(region.frames, bool)
    paste(res_mask, region.start_frame, np.ones(result.frames, bool), result.start_frame)
    c = dict(removed=0, removed_edited=0, added=0, kept=0, dropped=0, deleted=0, restored=0, replaced=0, vanished=0, held=0)
    voices, dead_marks, gone, unmatched, locked = [], [], [], [], []

    def fit(vid, candidates, kept):
        out = []
        for n in candidates:
            clash = any(_ov(n, k) > OVERLAP_LIMIT * n.duration for k in kept)
            if clash or any(w != vid and same_note(n, k) for w, k in moved_away):
                c["dropped"] += 1
                continue
            if any(_ov(n, g) > 0.5 * n.duration and abs(n.pitch - g.pitch) <= 1 for g in erased.get(vid, ())):
                if mode != REPLACE:
                    c["deleted"] += 1
                    continue
                c["restored"] += 1
            out.append(n)
        return out

    for i, v in enumerate(region.voices):
        if v.locked:
            locked.append(v.name)
            c["held"] += len(fresh_of.get(i, ()))
            voices.append(v)
            c["kept"] += sum(1 for n in v.notes if overall(n))
            continue
        j = pair.get(i)
        if j is None:
            if v.notes:
                unmatched.append(v.name)
            if mode == AUTO_ONLY or not v.sources and not any(inside(n) for n in v.notes):
                voices.append(v)
                c["kept"] += sum(1 for n in v.notes if overall(n))
                continue
        keep_ids = protected[v.voice_id]
        kept = tuple(n for n in v.notes if n.id in keep_ids)
        removed = tuple(n for n in v.notes if n.id not in keep_ids)
        added = tuple(fit(v.voice_id, fresh_of.get(i, ()), kept))
        c["removed"] += len(removed)
        c["removed_edited"] += sum(1 for n in removed if n.id in lyric_held or region.is_protected(v, n))
        c["added"] += len(added)
        c["replaced"] += sum(1 for n in added if any(_ov(n, x) > 0 for x in removed))
        c["vanished"] += sum(1 for x in removed if not any(_ov(n, x) > 0 for n in added))
        c["kept"] += sum(1 for n in kept if overall(n))
        dead_marks += [n.id for n in removed]
        f, conf = _arrays(region, v)
        mask = res_mask & ~_covered(region, kept)
        nf, nc = np.full(region.frames, np.nan, np.float32), np.zeros(region.frames, np.float32)
        src = v.sources
        if j is not None:
            av = result.voices[j]
            paste(nf, region.start_frame, av.f0_hz, result.start_frame)
            paste(nc, region.start_frame, av.confidence, result.start_frame)
            src = ((result.result_id, av.voice_id),) + tuple(s for s in v.sources if s[0] != result.result_id)
        f, conf = np.where(mask, nf, f), np.where(mask, nc, conf)
        nv = replace(v, notes=tuple(sorted(kept + added, key=lambda n: (n.start, n.pitch, n.id))), sources=src,
                     lyrics=linking.reconcile(v.lyrics, list(removed), list(added)))
        clean = full and j is not None and not kept and (mode == REPLACE or not erased.get(v.voice_id))  # 지운 음표가 어느 성부 것인지는 출처로 찾는다
        nv = replace(nv, sources=src[:1], curve=auto_voice_curve(result, src[0][1]), curve_edited=False) if clean else _with_curve(region, nv, f, conf)
        if not nv.notes and nv.lyrics.is_empty and v.sources and (full or not v.notes):
            gone.append(v.name)
            continue
        voices.append(nv)

    names, skipped, skipped_notes = [], 0, 0
    alive, protect = {v.voice_id for v in voices}, region.protect
    for v in region.voices:
        if v.voice_id not in alive:
            protect = protect.without_voice(v.voice_id)
    region = replace(region, voices=tuple(voices), protect=protect)
    for j, av in enumerate(result.voices):
        if j in pair.values():
            continue
        if mode == AUTO_ONLY:
            skipped += 1
            skipped_notes += len(av.notes)
            continue
        vid = new_voice_id()
        erased[vid] = erased.get("", [])  # 지운 성부의 음표를 새 성부로 되살리지 않는다
        add = fit(vid, fresh(av.notes), ())
        if not add:
            continue
        c["added"] += len(add)
        name = region.next_voice_name()
        names.append(name)
        curve = auto_voice_curve(result, av.voice_id)
        nv = Voice(vid, name, "", tuple(add), curve, sources=((result.result_id, av.voice_id),))
        if not full:
            f, cf = _arrays(region, nv)
            nv = _with_curve(region, nv, f, cf)
        region = replace(region, voices=region.voices + (nv,))
    region = region.with_marks({GONE + n.id: EXCLUDED for _vid, n in dropped_by_user})  # 표시가 없던 작업본은 여기서 옮겨 적는다. 반영한 뒤에는 가릴 수 없다
    if mode == REPLACE:  # 지운 자리까지 새 결과로 바꾸기로 했다
        dead_marks += [GONE + n.id for vid, ns in erased.items() if vid not in {v.voice_id for v in region.voices if v.locked} for n in ns]
    region = replace(region.with_marks({k: None for k in dead_marks}), active_result=result.result_id)
    return ApplyPlan(region, mode, **c, new_voices=tuple(names), removed_voices=tuple(gone), skipped_voices=skipped, skipped_notes=skipped_notes,
                     unmatched=tuple(unmatched), locked=tuple(locked), pairs=pair_names)
