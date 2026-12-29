"""가사 초안을 성부 작업본에 넣는 계획 (v0.7.6). Qt 비의존 순수 함수.

초안과 지금 작업본을 견줘 바뀔 것을 줄마다(인식) 또는 음절마다(시간·경계) 적는다. 사용자가 고른 줄만 새 구간(``HarmonyRegion``)에 넣는다.
- 빈 자리에 들어가는 깨끗한 줄만 처음부터 골라 둔다. 있는 가사와 겹치거나 의심할 까닭이 있으면 사용자가 고른다
- 잠근 음절과 잠근 성부는 고를 수 없다. 지운 가사가 있던 자리는 '지운 가사'로 따로 보인다
- 계획을 만든 뒤 작업본이 바뀌었으면(``stamp``) 넣지 않는다
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from statistics import median
from typing import Iterable

from amp.core import editing
from amp.core import protect as PT
from amp.core.errors import EditError
from amp.core.ids import new_id
from amp.engine.harmony import align_risk as AR
from amp.engine.harmony import lyrics_move as LM
from amp.engine.harmony import range_align as RA
from amp.engine.harmony import state as ST
from amp.engine.harmony import voice_evidence as VE
from amp.engine.harmony.voice_lyrics import fingerprint
from amp.lyrics import draft as DR
from amp.lyrics import guard as GD
from amp.lyrics import linking, pronunciation
from amp.lyrics.model import Alignment, LyricsState, LyricsText, SyllableTiming
from amp.lyrics.pronunciation import common

ADD, SAME, REPLACE, CONFLICT, REMOVED, BLOCKED, TIME, SPLIT = "add", "same", "replace", "conflict", "removed", "blocked", "time", "split"
LABELS = {ADD: "새 가사", SAME: "이미 같음", REPLACE: "자동 가사 바꾸기", CONFLICT: "직접 고친 것과 충돌", REMOVED: "지운 가사", BLOCKED: "바꿀 수 없음", TIME: "시간 바꾸기", SPLIT: "음표 나누기"}
MARKS = {ADD: "+", SAME: "=", REPLACE: "↻", CONFLICT: "!", REMOVED: "−", BLOCKED: "■", TIME: "↔", SPLIT: "÷"}
FIXED = (SAME, BLOCKED)  # 고를 수 없는 줄
TOUCH = 0.02  # 보호 구간과 이만큼(초) 넘게 겹치면 알린다
MIN_LEN = 0.02
KEEP_DRAFT = "초안으로 보관"


@dataclass(frozen=True)
class Row:
    key: str  # 초안의 줄 id, 음절 id, 또는 "split:<음표 id>:<시각>"
    kind: str
    start: float
    end: float
    text: str  # 넣을 글자 (시간만 바꾸는 줄은 음절 글자)
    before: str = ""  # 그 자리에 있는 글자
    old: tuple[float, float] | None = None
    new: tuple[float, float] | None = None
    why: tuple[str, ...] = ()
    default: bool = False
    drop: tuple[str, ...] = ()  # 고르면 없어질 단어 id
    heard: float | None = None  # 인식 점수 (단어 확률의 가장 작은 값). 정렬 점수와 뜻이 다르며 둘 다 정확도가 아니다
    fit: float | None = None  # 정렬 점수 (음절 점수의 중앙값)

    @property
    def selectable(self) -> bool:
        return self.kind not in FIXED


@dataclass(frozen=True)
class Plan:
    draft: DR.Draft
    region_id: str
    voice_id: str
    stamp: str
    rows: tuple[Row, ...]

    @property
    def defaults(self) -> frozenset[str]:
        return frozenset(r.key for r in self.rows if r.default)

    def row(self, key: str) -> Row:
        return next(r for r in self.rows if r.key == key)

    @property
    def review(self) -> tuple[Row, ...]:
        """사용자가 봐야 하는 줄. 깨끗하게 더할 수 있는 줄과 이미 같은 줄은 뺀다."""
        return tuple(r for r in self.rows if not r.default and r.kind != SAME)


def counts(v: ST.Voice) -> dict:
    st = v.lyrics
    ids = list(st.text.index)
    return {"줄": len(st.text.lines), "음절": len(ids), "시간 있음": sum(st.alignment.timing(i).aligned for i in ids), "음표에 이음": sum(bool(st.alignment.links.get(i)) for i in ids),
            "직접 정한 발음": sum(p.user_edited for p in st.pronunciation.values()), "잠금": len(st.guard.locks), "음표": len(v.notes)}


def _spans(region: ST.HarmonyRegion, vid: str):
    return [s for s in region.protect.spans if s.status == PT.CONFIRMED and s.kind != PT.PHRASE and (not s.voice_ids or vid in s.voice_ids)]


def _protected(spans, a: float, b: float) -> tuple[str, ...]:
    return tuple(f"보호 구간({PT.KIND_LABELS[s.kind]} {s.start:.2f}~{s.end:.2f}초)과 겹칩니다" for s in spans if PT.overlap(a, b, s.start, s.end) > TOUCH)


def _reasons(d: DR.Draft, a: float, b: float) -> tuple[tuple[str, ...], bool]:
    """[a, b)에 걸린 의심의 글과, 처음에 고르지 않아야 하는지."""
    got = [r for r in d.reasons if r.get("text") and min(b, r["end"]) - max(a, r["start"]) > 0.5 * min(b - a, r["end"] - r["start"])]
    return tuple(dict.fromkeys(r["why"] for r in got)), any(r["level"] == VE.HOLD and r["kind"] != AR.RISK for r in got)  # 시각이 의심스러워도 글자는 맞을 수 있다


def spots(d: DR.Draft) -> list[tuple[float, float, str]]:
    """들어 볼 자리 (시작, 끝, 까닭들). 같은 자리의 까닭은 한 줄로 모으고 먼저 봐야 할 것(처음에 고르지 않은 까닭)을 앞에 적는다."""
    got: dict[tuple[float, float], list[dict]] = {}
    for r in d.reasons:
        got.setdefault((round(float(r["start"]), 2), round(float(r["end"]), 2)), []).append(r)
    out = []
    for (a, b), rs in sorted(got.items()):
        why = dict.fromkeys(r["why"] for r in sorted(rs, key=lambda r: r["level"] != VE.HOLD))
        text = next((r["text"] for r in rs if r.get("text")), "")
        out.append((a, b, (f"'{text}' " if text else "") + "\n".join(why)))
    return out


BOTH, START, END = "both", "start", "end"  # 경계 검토에서 넣을 쪽


def make(d: DR.Draft, region: ST.HarmonyRegion, voice_id: str = "", part: str = BOTH) -> Plan:
    """voice_id: 공통 초안을 넣을 성부. 성부 초안은 그 성부에만 넣는다. part: 경계 검토의 제안 가운데 음절의 시작만, 끝만, 또는 둘 다."""
    vid = voice_id or d.voice_id
    if d.region_id != region.region_id:
        raise EditError("다른 화음 구간의 초안입니다.")
    if not d.common and vid != d.voice_id:
        raise EditError("다른 성부의 초안입니다. 다른 성부의 가사를 쓰려면 '성부 가사' 쪽의 '다른 성부에서 복사'를 쓰세요.")
    if region.index(vid) < 0:
        raise EditError(f"초안을 만든 성부({d.voice_name})가 이 구간에 없습니다. 초안은 그대로 보관합니다.")
    v = region.voice(vid)
    rows = _bounds(d, region, v, part) if d.kind == DR.BOUNDS else {DR.ASR: _asr, DR.ALIGN: _times}[d.kind](d, region, v)
    if v.locked:
        rows = [replace(r, kind=BLOCKED, default=False, why=("잠근 성부입니다", *r.why)) if r.selectable else r for r in rows]
    return Plan(d, region.region_id, vid, fingerprint(v, region), tuple(rows))


# --- 인식 --------------------------------------------------------------------------------------


def _word_spans(st: LyricsState) -> list[tuple]:
    """(단어, 줄, 시작, 끝). 시각이 없는 단어는 앞뒤로 시각이 있는 단어 사이의 어딘가라 겹침을 따질 수 없다."""
    out = []
    for ln in st.text.lines:
        for w in ln.words:
            ts = [t for t in (st.alignment.timing(s.id) for s in w.syllables) if t.aligned]
            out.append((w, ln, min(t.start for t in ts) if ts else None, max(t.end for t in ts) if ts else None))
    return out


def _asr(d: DR.Draft, region: ST.HarmonyRegion, v: ST.Voice) -> list[Row]:
    st, spans, rows = v.lyrics, _spans(region, v.voice_id), []
    words = _word_spans(st)
    loose = {GD.letters(ln.text) for ln in st.text.lines if not any(st.alignment.timing(s.id).aligned for s in ln.syllables)}
    seg = {it["word_id"]: it for it in d.items}
    for ln in d.lyrics.text.lines:
        its = [seg[w.id] for w in ln.words if w.id in seg]
        ts = [t for t in (d.lyrics.alignment.timing(s.id) for s in ln.syllables) if t.aligned]
        a = min([t.start for t in ts] + [i["start"] for i in its if i["start"] is not None], default=its[0]["line_start"] if its else d.start)
        b = max([t.end for t in ts] + [i["end"] for i in its if i["end"] is not None], default=its[0]["line_end"] if its else d.end)
        why, hold = _reasons(d, a, b)
        hit = [(w, x) for w, x, p, q in words if p is not None and GD.shared(a, b, p, q) >= GD.OVERLAP and w.syllables]
        p = [i["probability"] for i in its if i.get("probability") is not None]
        c = [t.confidence for t in ts if t.confidence is not None and t.start_source != "asr_word"]
        base = dict(key=ln.id, start=a, end=b, text=ln.text, before=" ".join(w.text for w, _x in hit), new=(a, b), heard=min(p) if p else None, fit=median(c) if c else None)
        if hit:
            hand = sorted({x for w, _l in hit for s in w.syllables for x in GD.touched(st, s.id)})
            if GD.letters(base["before"]) == GD.letters(ln.text):
                rows.append(Row(kind=SAME, why=why, **base))
            elif "잠금" in hand:
                rows.append(Row(kind=BLOCKED, why=("잠근 음절이 있습니다", *why), **base))
            else:
                rows.append(Row(kind=CONFLICT if hand else REPLACE, why=((", ".join(hand) + "이 있습니다",) if hand else ()) + why, drop=tuple(w.id for w, _l in hit), **base))
            continue
        gone = GD.in_removed(st.guard, ln.text, a, b)
        if gone is not None:
            rows.append(Row(kind=REMOVED, why=(f"이 자리의 가사 '{gone.text}'을(를) 지웠습니다", *why), **{**base, "before": ""}))
            continue
        extra = _protected(spans, a, b)
        if GD.letters(ln.text) in loose:
            extra += ("같은 글자의 줄이 시각 없이 이미 있습니다. 새로 넣지 말고 '기존 가사 시간 맞추기'를 쓰세요",)
        elif loose:
            extra += ("시각이 없는 가사가 있어 줄의 순서를 확인해야 합니다",)
        rows.append(Row(kind=ADD, why=extra + why, default=not (extra or hold), **base))
    return rows


def _fresh(st: LyricsState, keys: set[str]) -> LyricsState:
    """고른 줄만 새 id로. 같은 초안을 두 번 넣어도 두 줄이 같은 음절을 가리키지 않는다."""
    lines, times, prons = [], {}, {}
    for ln in st.text.lines:
        if ln.id not in keys:
            continue
        words = []
        for w in ln.words:
            syls = []
            for s in w.syllables:
                n = new_id()
                syls.append(replace(s, id=n))
                if st.alignment.timing(s.id).aligned:
                    times[n] = st.alignment.timing(s.id)
                p = st.pronunciation.get(s.id)
                if p is not None:
                    prons[n] = replace(p, syllable_id=n)
            words.append(replace(w, id=new_id(), syllables=tuple(syls)))
        lines.append(replace(ln, id=new_id(), words=tuple(words)))
    return LyricsState(LyricsText(st.text.language, tuple(lines)), Alignment(times, {}, st.alignment.model, st.alignment.settings), None, (), prons)


def _drop_words(st: LyricsState, ids: set[str]) -> LyricsState:
    lines = []
    for ln in st.text.lines:
        keep = tuple(w for w in ln.words if w.id not in ids)
        if len(keep) == len(ln.words):
            lines.append(ln)
        elif keep:
            lines.append(replace(ln, text=" ".join(w.text for w in keep), words=keep))
    return LM._with_lines(st, lines)


# --- 시간과 경계 ----------------------------------------------------------------------------------


def _current(st: LyricsState, it: dict) -> str:
    """초안을 만든 뒤 이 음절이 바뀌었으면 그 까닭."""
    if it["id"] not in st.text.index:
        return "이 음절이 지금 가사에 없습니다"
    if st.text.syllable(it["id"]).text != it["text"]:
        return "초안을 만든 뒤 글자가 바뀌었습니다"
    t = st.alignment.timing(it["id"])
    if [t.start, t.end] != list(it["old"]):
        return "초안을 만든 뒤 시각이 바뀌었습니다"
    return ""


def _time_row(d: DR.Draft, st: LyricsState, it: dict, spans, why: tuple[str, ...], default: bool) -> Row:
    a, b = it["new"]
    old = tuple(it["old"]) if it["old"][0] is not None else None
    base = dict(key=it["id"], start=a, end=b, text=it["text"], old=old, new=(a, b), fit=it.get("score"))
    bad = _current(st, it)
    if not bad and it["id"] in st.guard.locks:
        bad = "잠근 음절입니다"
    if not bad and b - a < MIN_LEN:
        bad = "찾은 길이가 0에 가깝습니다"
    if bad:
        return Row(kind=BLOCKED, why=(bad, *why), **base)
    hand = [x for x in GD.touched(st, it["id"]) if x in ("직접 정한 시각", "확정한 연결")]
    extra = _protected(spans, a, b)
    if hand:
        return Row(kind=CONFLICT, why=(", ".join(hand) + "이 있습니다", *extra, *why), **base)
    return Row(kind=TIME, why=extra + why, default=default and not extra, **base)


def _times(d: DR.Draft, region: ST.HarmonyRegion, v: ST.Voice) -> list[Row]:
    st, spans = v.lyrics, _spans(region, v.voice_id)
    bad: dict[str, list[dict]] = {}
    for r in d.reasons:
        for i in r.get("ids") or (r.get("id", ""),):
            bad.setdefault(i, []).append(r)
    rows = []
    for it in d.items:
        got = bad.get(it["id"], [])
        by = (f"{RA.ORIGINS[it['origin']]}" + (f": 앞의 초안에서는 {it['before'][0]:.2f}초" if (it.get("before") or [None])[0] is not None else ""),) if it.get("origin", "auto") != "auto" else ()
        rows.append(_time_row(d, st, it, spans, by + tuple(r["why"] for r in got), not any(r["level"] == VE.HOLD for r in got)))
    return rows


def _bounds(d: DR.Draft, region: ST.HarmonyRegion, v: ST.Voice, part: str = BOTH) -> list[Row]:
    """경계 검토는 제안만 한다. 처음부터 골라 두는 줄이 없다."""
    st, spans, rows = v.lyrics, _spans(region, v.voice_id), []
    notes = {n.id: n for n in v.notes}
    for it in d.items:
        it = {**it, "new": [it["old" if part == END else "new"][0], it["old" if part == START else "new"][1]]}
        if list(it["new"]) != list(it["old"]):
            rows.append(_time_row(d, st, it, spans, (*it["conflict"], *it["why"]), False))
        for s in it["splits"]:
            n, key = notes.get(s["note_id"]), f"split:{s['note_id']}:{s['time']}"
            base = dict(key=key, start=s["time"], end=s["time"], text=it["text"], new=None)
            if n is None or not n.start + MIN_LEN < s["time"] < n.end - MIN_LEN:
                rows.append(Row(kind=BLOCKED, why=("이 음표가 바뀌었거나 없습니다", s["why"]), **base))
            elif any(i in st.guard.locks for i, ks in st.alignment.links.items() if any(k.note_id == n.id for k in ks)):
                rows.append(Row(kind=BLOCKED, why=("잠근 음절에 이은 음표입니다", s["why"]), **base))
            else:
                held = any(k.confirmed for ks in st.alignment.links.values() for k in ks if k.note_id == n.id)
                rows.append(Row(kind=SPLIT, why=(("확정한 연결이 있는 음표입니다",) if held else ()) + (s["why"],), old=(n.start, n.end), **base))
    return rows


# --- 넣기 --------------------------------------------------------------------------------------


def _ordered(old: LyricsState, new: LyricsState, moved: set[str]) -> None:
    """바꾼 시각이 이웃 음절의 순서를 뒤집으면 넣지 않는다. 바꾸지 않은 음절끼리의 문제는 건드리지 않는다."""
    row = [(s.id, new.alignment.timing(s.id)) for s in new.text.syllables if new.alignment.timing(s.id).aligned]
    for (i, a), (j, b) in zip(row, row[1:]):
        if (i in moved or j in moved) and b.start < a.start - 1e-6:
            raise EditError(f"'{new.text.syllable(i).text}'과(와) '{new.text.syllable(j).text}'의 순서가 뒤집힙니다 ({a.start:.2f}초 → {b.start:.2f}초). 이웃한 음절도 함께 고르거나 이 줄을 빼세요.")


def apply(plan: Plan, region: ST.HarmonyRegion, keys: Iterable[str], link: bool = True, project=()) -> ST.HarmonyRegion:
    """고른 줄을 넣은 새 구간. 다른 성부는 같은 객체로 남는다. project: 새 낱말에 쓸 프로젝트 발음 사전. 작업본이 계획을 만들 때와 다르면 EditError."""
    keys = set(keys)
    if region.region_id != plan.region_id or region.index(plan.voice_id) < 0:
        raise EditError("이 구간이나 성부가 바뀌었습니다. 초안을 다시 열어 비교하세요.")
    v = region.voice(plan.voice_id)
    if fingerprint(v, region) != plan.stamp:
        raise EditError("미리보기를 만든 뒤 가사나 음표가 바뀌었습니다. 초안을 다시 열어 비교하세요. 바꾼 것은 없습니다.")
    rows = [r for r in plan.rows if r.key in keys]
    if any(not r.selectable for r in rows):
        raise EditError("바꿀 수 없는 줄이 들어 있습니다.")
    if not rows:
        raise EditError("넣을 줄을 고르세요.")
    d, st, notes = plan.draft, v.lyrics, v.notes
    if d.kind == DR.ASR:
        st = _drop_words(st, {i for r in rows for i in r.drop})
        fresh = _fresh(d.lyrics, {r.key for r in rows})
        st, ids = LM.put(st, fresh), set(fresh.text.index)
        what = f"인식한 가사 {len(rows)}줄"
    else:
        times = {r.key: r for r in rows if r.kind in (TIME, CONFLICT)}
        upd = {}
        for it in d.items:
            if it["id"] in times:
                o, src = st.alignment.timing(it["id"]), d.lyrics.alignment.timing(it["id"])
                a, b = times[it["id"]].new
                upd[it["id"]] = SyllableTiming(a, b, src.confidence, src.start_source, src.end_source, src.start_source == "user") if d.kind == DR.ALIGN else replace(o, start=a, end=b, start_source=o.start_source if a == o.start else "boundary", end_source=o.end_source if b == o.end else "boundary", user_edited=False, stale=False)
        st = replace(st, alignment=st.alignment.with_timings(upd)) if upd else st
        _ordered(v.lyrics, st, set(upd))
        ids = set(upd)
        st, notes, cut = _split(st, notes, [r for r in rows if r.kind == SPLIT])
        what = " · ".join(x for x in (f"음절 시간 {len(upd)}개" if upd else "", f"음표 나누기 {cut}곳" if cut else "") if x)
    if link and ids and d.kind != DR.BOUNDS:
        st = _link(st, notes, ids)
    st = GD.with_guard(st, applied=(*(x for x in st.guard.applied if x != d.draft_id), d.draft_id)[-200:])
    st = pronunciation.sync(common.adopt(v.lyrics, st, project)).with_history(f"초안 반영 ({DR.KINDS[d.kind]})", what)
    GD.check(v.lyrics, st)
    return ST.mark_deletions(region, region.with_voice(replace(v, lyrics=st, notes=notes)))


def _link(st: LyricsState, notes, ids: set[str]) -> LyricsState:
    """새로 시각을 얻은, 아직 잇지 않은 음절만 잇는다. 이미 다른 음절이 가진 음표는 건드리지 않는다."""
    free = {i for i in ids if not st.alignment.links.get(i) and i not in st.guard.locks}
    used = {k.note_id for i, ks in st.alignment.links.items() if i not in free for k in ks}
    rest = [n for n in notes if n.id not in used]
    return linking.auto_link(st, rest, only=free) if free and rest else st


def _split(st: LyricsState, notes, rows: list[Row]):
    n = 0
    for r in sorted(rows, key=lambda r: r.start):
        at = r.start
        cur = next((x for x in notes if x.start + MIN_LEN < at < x.end - MIN_LEN and (x.start, x.end) != (at, at) and r.old[0] - 1e-9 <= x.start and x.end <= r.old[1] + 1e-9), None)
        if cur is None:
            continue
        left, right = editing.split_note(cur, at)
        # 한 음절을 다시 소리 낸 것이라 두 조각 모두 같은 음절에 이어 둔다
        links = {i: tuple(y for k in ks for y in ((replace(k, note_id=left.id), replace(k, note_id=right.id, role="")) if k.note_id == cur.id else (k,)))
                 for i, ks in st.alignment.links.items() if any(k.note_id == cur.id for k in ks)}
        st = linking._reconcile_melisma(replace(st, alignment=st.alignment.with_links(links)), [cur], [left, right])
        notes = tuple(sorted([x for x in notes if x.id != cur.id] + [left, right], key=lambda x: (x.start, x.pitch, x.id)))
        n += 1
    return st, notes, n


def preview(plan: Plan, region: ST.HarmonyRegion, keys: Iterable[str], link: bool = True) -> dict:
    """고른 줄을 넣었을 때의 수 비교. {이름: (전, 후)}. 넣을 수 없으면 EditError."""
    after = apply(plan, region, keys, link)
    a, b = counts(region.voice(plan.voice_id)), counts(after.voice(plan.voice_id))
    return {k: (a[k], b[k]) for k in a}


# --- 초안끼리 비교 ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Pair:
    start: float
    end: float
    a: str
    b: str

    @property
    def same(self) -> bool:
        return bool(self.a) and GD.letters(self.a) == GD.letters(self.b)


def compare(a: DR.Draft, b: DR.Draft) -> list[Pair]:
    """두 초안의 줄을 시각으로 짝지은 것. 어느 쪽이 맞는지는 판단하지 않는다."""
    def rows(d: DR.Draft) -> list[tuple[float, float, str]]:
        out = []
        for ln in d.lyrics.text.lines:
            ts = [t for t in (d.lyrics.alignment.timing(s.id) for s in ln.syllables) if t.aligned]
            its = [i for i in d.items if i.get("word_id") in {w.id for w in ln.words}]
            if ts or its:
                out.append((min(t.start for t in ts) if ts else its[0]["line_start"], max(t.end for t in ts) if ts else its[0]["line_end"], ln.text))
        return sorted(out)

    groups: list[list] = []  # [시작, 끝, a의 줄들, b의 줄들]
    for s, e, text, side in sorted([(*r, 2) for r in rows(a)] + [(*r, 3) for r in rows(b)]):
        if groups and min(e, groups[-1][1]) - max(s, groups[-1][0]) > 0.3 * min(e - s, groups[-1][1] - groups[-1][0]):
            groups[-1][1] = max(e, groups[-1][1])
        else:
            groups.append([s, e, [], []])
        groups[-1][side].append(text)
    return [Pair(s, e, " / ".join(x), " / ".join(y)) for s, e, x, y in groups]
