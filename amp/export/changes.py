"""내보내기에서 무엇이 바뀌었는지 (v0.7.4.2). Qt 비의존.

- 정리 엔진이 남기는 기록(``Change``): 왜 바꿨는지, 왜 그대로 뒀는지, 사용자가 확인할 충돌
- 파일을 다시 읽어 원래 음표와 견준 결과(``Diff``): 실제로 쓰일 음표가 기준이다. 작성기가 틱·격자에 맞추며 바꾼 것도 잡는다
"""

from __future__ import annotations

import bisect
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, field

from amp.core import protect as PT

CHANGED, KEPT, CONFLICT, EXPRESSION = "changed", "kept", "conflict", "expression"
KINDS: dict[str, tuple[str, str]] = {  # 종류 → (묶음, 이름)
    "absorbed": (CHANGED, "짧은 조각을 이웃에 합침"), "merged": (CHANGED, "이어진 음표 합침"), "gap_filled": (CHANGED, "빈틈 메움"),
    "trimmed": (CHANGED, "겹친 끝을 줄임"), "shifted": (CHANGED, "시작을 옮김"), "dropped": (CHANGED, "음표를 뺌"),
    "split": (CHANGED, "음절마다 나눔"), "quantized": (CHANGED, "격자에 맞춤"), "fitted": (CHANGED, "음절 시작에 맞춤 (실험)"),
    "recut": (CHANGED, "음절에 맞춰 다시 잡음 (실험)"), "joined": (CHANGED, "한 음절의 조각을 합침 (실험)"), "length": (CHANGED, "길이가 바뀜"), "moved": (CHANGED, "시작이 바뀜"), "deleted": (CHANGED, "음표가 빠짐"), "lyric": (CHANGED, "가사가 바뀜"),
    "pitch": (CHANGED, "음높이가 바뀜"), "added": (CHANGED, "음표가 늘어남"),
    "kept_breath": (KEPT, "호흡을 지킴"), "kept_rest": (KEPT, "쉼표를 지킴"), "kept_phrase": (KEPT, "프레이즈 경계를 지킴"),
    "kept_custom": (KEPT, "보호 구간을 지킴"), "kept_edited": (KEPT, "고친 음표를 지킴"), "kept_melisma": (KEPT, "멜리스마 음을 남김"),
    "kept_rearticulation": (KEPT, "다시 발음한 음을 남김"), "kept_broken": (KEPT, "소리가 끊긴 빈틈을 남김"),
    "kept_unsure": (KEPT, "근거가 모자라 그대로 둠"),
    "conflict_span": (CONFLICT, "원래 음표가 보호 구간과 겹침"), "conflict_overlap": (CONFLICT, "고친 음표끼리 겹침"),
    "conflict_split": (CONFLICT, "고친 음표에 음절이 여러 개"), "conflict_lyric": (CONFLICT, "가사가 있는 음표가 빠짐"),
    "conflict_grid": (CONFLICT, "격자에 둘 자리가 없음"), "conflict_invaded": (CONFLICT, "보호 구간을 침범함"),
    "conflict_edited": (CONFLICT, "고친 음표가 바뀜"),
    "vibrato": (EXPRESSION, "비브라토를 적음"), "vibrato_skipped": (EXPRESSION, "비브라토를 적지 못함"),
}

LYRIC_NEAR_S = 1.0  # 가사 글자를 견줄 때 음표에서 이만큼 떨어진 글자까지 같은 글자로 본다


@dataclass(frozen=True)
class Change:
    kind: str
    start: float  # 출력 시각
    end: float
    note_ids: tuple[str, ...] = ()
    text: str = ""
    amount: float = 0.0  # 초: 메운 길이, 옮긴 양

    @property
    def group(self) -> str:
        return KINDS[self.kind][0]

    @property
    def label(self) -> str:
        return KINDS[self.kind][1]


@dataclass
class Diff:
    """원래 음표와 파일에 든 음표의 차이."""

    before: int = 0
    after: int = 0
    items: list[Change] = field(default_factory=list)
    preserved: dict[str, int] = field(default_factory=dict)  # 보호 구간 종류 → 지킨 수
    invaded: list[PT.Span] = field(default_factory=list)  # 정리하며 새로 침범한 보호 구간
    edited_total: int = 0
    edited_kept: int = 0  # 시작·끝·음높이가 그대로
    edited_allowed: int = 0  # 고른 보호 수준 안에서 바뀜 (Flexible의 끝 연장, 허락한 음절 나누기, 기존 방식)
    edited_changed: list[str] = field(default_factory=list)  # 보호 수준을 벗어나 바뀐 고친 음표 id
    filled: int = 0
    filled_s: float = 0.0
    split: int = 0
    merged: int = 0
    lyric_changes: int = 0
    lost_lyrics: list[Change] = field(default_factory=list)  # 파일 어디에도 없는 글자 (형식 한계·합치기). 이웃 음표로 옮겨 간 것은 넣지 않는다
    quantize_mean: float = 0.0
    quantize_max: float = 0.0
    conflicts: int = 0
    spans: tuple[PT.Span, ...] = ()  # 견준 보호 구간 (미리보기에 그린다)
    pitches: dict[str, int] = field(default_factory=dict)  # 원래 음표 id → 높이

    def summary(self, quantized: bool = False) -> list[str]:
        out = [f"음표 {self.before}개 → {self.after}개", f"나눈 음표 {self.split}개, 합친 음표 {self.merged}개",
               f"메운 빈틈 {self.filled}곳, 모두 {self.filled_s:.2f}초"]
        kept = [f"{PT.KIND_LABELS[k]} {n}곳" for k, n in self.preserved.items() if n]
        out.append("지킨 보호 구간: " + (", ".join(kept) if kept else "없음"))
        if self.edited_total:
            out.append(f"직접 고친 음표 {self.edited_total}개 중 {self.edited_kept}개가 그대로"
                       + (f", {self.edited_allowed}개는 허용한 범위에서 바뀜" if self.edited_allowed else "")
                       + (f", {len(self.edited_changed)}개는 확인 필요" if self.edited_changed else ""))
        out.append(f"가사 연결 변경 {self.lyric_changes}개")
        if quantized:
            out.append(f"격자 맞춤 이동: 평균 {self.quantize_mean * 1000:.0f}ms, 최대 {self.quantize_max * 1000:.0f}ms")
        out.append(f"확인할 충돌 {self.conflicts}건")
        return out


def _ov(a0, a1, b0, b1) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


class _Intervals:
    """음표 구간들. 어떤 범위가 얼마나 덮이는지 빨리 잰다."""

    def __init__(self, ivs: Iterable[tuple[float, float]]) -> None:
        self.ivs = sorted(ivs)
        self.starts = [a for a, _b in self.ivs]
        self.longest = max((b - a for a, b in self.ivs), default=0.0)

    def covered(self, a: float, b: float) -> float:
        total, cur = 0.0, a
        for s, e in self.ivs[bisect.bisect_left(self.starts, a - self.longest):bisect.bisect_left(self.starts, b)]:
            s, e = max(s, cur), min(e, b)
            if e > s:
                total += e - s
                cur = e
        return total


def plain_lyric(text: str, extend: Iterable[str] = ()) -> str:
    """이어 부르기 표기를 뺀 가사."""
    return "" if text in {"-", "+", "+~", *extend} else text


def _pair(o, f, ids) -> tuple[list[int | None], list[int | None]]:
    """(파일 음표마다 원래 음표, 원래 음표마다 가장 가까운 파일 음표).

    ids가 있으면 (파일 음표 순서대로 정리 뒤 음표의 id) 그것으로 짝짓는다. 음절마다 나눈 조각은 'id#2' 꼴이다.
    없거나 개수가 다르면 겹친 길이로 짝짓는다. 음높이가 같은 쪽을 먼저 본다."""
    starts_f, starts_o = [x[0] for x in f], [n.start for n in o]
    long_f, long_o = max((x[1] - x[0] for x in f), default=0.0), max((n.end - n.start for n in o), default=0.0)
    index = {n.id: i for i, n in enumerate(o)}
    owner: list[int | None] = [None] * len(f)
    if ids is not None and len(ids) == len(f):
        owner = [index.get(x, index.get(x.rsplit("#", 1)[0])) for x in ids]
    for j, (s, e, p, _ly) in enumerate(f):
        if owner[j] is None:
            near = range(bisect.bisect_left(starts_o, s - long_o), bisect.bisect_left(starts_o, e))
            hit = [((o[i].pitch == p), _ov(o[i].start, o[i].end, s, e), i) for i in near]
            hit = [h for h in hit if h[1] > 1e-6]
            owner[j] = max(hit, key=lambda h: h[1] + 1e-3 * h[0])[2] if hit else None
    home: list[int | None] = []
    for n in o:
        near = range(bisect.bisect_left(starts_f, n.start - long_f), bisect.bisect_left(starts_f, n.end))
        hit = [(_ov(n.start, n.end, f[j][0], f[j][1]) + 1e-3 * (f[j][2] == n.pitch), j) for j in near if _ov(n.start, n.end, f[j][0], f[j][1]) > 1e-6]
        home.append(max(hit)[1] if hit else None)
    return owner, home


def _real_default(final: Sequence, ids: Sequence[str] | None, lyric_ids: Collection[str] | None, default_lyric: str) -> set[int] | None:
    """작성기가 채운 기본 글자(USTX의 'a')와 똑같이 적혔지만 진짜 가사인 파일 음표 번호. 글자로는 가릴 수 없어 그 음표에 가사가 있었는지(lyric_ids)로 가린다.

    기본 글자가 없는 형식이거나 어느 음표에 가사가 있었는지 모르면 None. 그때는 기본 글자와 같은 가사를 견주지 않는다."""
    if not default_lyric or ids is None or lyric_ids is None or len(ids) != len(final):
        return None
    return {j for j, (x, n) in enumerate(zip(ids, final, strict=True)) if x in lyric_ids and plain_lyric(n[3]) == default_lyric}


def _lost_lyrics(o: Sequence, f: Sequence, owner: Sequence[int | None], real: set[int] | None, default_lyric: str) -> list[Change]:
    """파일에 없는 가사. real: _real_default의 결과 (f의 번호).

    - 음절이 여럿 붙은 음표('ma'+'a')에서 나뉜 'a': 원래 글자('maa')와 글자끼리 견준다 (_lost)
    - 원래 가사가 'a'뿐인 음표: 그 음표가 가사를 지닌 채 파일에 있는지만 본다. 이웃의 'a'와 짝지어 빠진 것을 가리거나, 이웃의 경고를 바꾸지 않는다"""
    if real is None:
        return _lost(o, f, default_lyric)
    alone = {i for i, n in enumerate(o) if plain_lyric(n.lyric or "") == default_lyric}
    there = {owner[j] for j in real}
    out = _lost(o, f, default_lyric, {j for j in real if owner[j] not in alone})
    out += [Change("lyric", o[i].start, o[i].end, (o[i].id,), default_lyric) for i in sorted(alone - there)]
    return sorted(out, key=lambda c: c.start)


def _lost(o: Sequence, f: Sequence, default_lyric: str, pieces: Collection[int] = ()) -> list[Change]:
    """원래 가사 가운데 파일에 없는 글자를 음표별로.

    순서를 지키면서 시각이 가까운 글자끼리 가장 많이 짝짓고, 짝이 없는 글자를 빠진 것으로 본다 (같은 가사가 되풀이돼도 자리를 헷갈리지 않는다).
    가사가 default_lyric뿐인 음표는 양쪽에서 뺀다. pieces: 글자가 같아도 빼지 않을 파일 음표 번호 (_lost_lyrics)."""
    src = [(c, i) for i, n in enumerate(o) if (t := plain_lyric(n.lyric or "")) != default_lyric for c in t]
    dst = [(c, x[0]) for j, x in enumerate(f) if (t := plain_lyric(x[3])) != default_lyric or j in pieces for c in t]
    if [c for c, _i in src] == [c for c, _t in dst]:
        return []
    times = [t for _c, t in dst]
    tree: list[tuple[float, tuple | None]] = [(0.0, None)] * (len(dst) + 1)  # 앞쪽 최댓값 (펜윅 트리): (점수, (src 번호, 앞 사슬))
    for k, (c, i) in enumerate(src):
        n = o[i]
        found = []
        for j in range(bisect.bisect_left(times, n.start - LYRIC_NEAR_S), bisect.bisect_right(times, n.end + LYRIC_NEAR_S)):
            if dst[j][0] == c:
                best, x = (0.0, None), j
                while x > 0:
                    best = max(best, tree[x], key=lambda v: v[0])
                    x -= x & -x
                found.append((j, (best[0] + 1.0 - 0.01 * min(1.0, abs(times[j] - n.start)), (k, best[1]))))
        for j, v in found:
            x = j + 1
            while x <= len(dst):
                if v[0] > tree[x][0]:
                    tree[x] = v
                x += x & -x
    best, x = (0.0, None), len(dst)
    while x > 0:
        best = max(best, tree[x], key=lambda v: v[0])
        x -= x & -x
    kept, link = set(), best[1]
    while link is not None:
        kept.add(link[0])
        link = link[1]
    out: dict[int, str] = {}
    for k, (c, i) in enumerate(src):
        if k not in kept:
            out[i] = out.get(i, "") + c
    return [Change("lyric", o[i].start, o[i].end, (o[i].id,), t) for i, t in out.items()]


def compare(original: Sequence, final: Sequence[tuple[float, float, int, str]], *, spans: Iterable[PT.Span] = (), log: Iterable[Change] = (),
            tol: float = 0.002, edit_level: str = "strict", flex_s: float = 0.0, lyrics: bool = True, default_lyric: str = "",
            grid_limit: bool = False, ids: Sequence[str] | None = None, lyric_ids: Collection[str] | None = None) -> Diff:
    """original: ExportNote 목록 (정리 전, 조옮김 뒤). final: 파일을 다시 읽은 (시작, 끝, 음높이, 가사). log: 정리 엔진의 기록.

    tol: 틱 반올림 허용치(초). grid_limit: 형식 자체가 격자에 맞춰 적는다(MusicXML) — 차이를 고친 음표 위반으로 세지 않는다.
    ids: 파일에 적은 순서(시작·음높이)대로 정리 뒤 음표의 id. lyric_ids: 그 가운데 가사가 있는 음표 (None = 모름). 나머지에 적힌 default_lyric은 작성기가 채운 글자다."""
    o = sorted(original, key=lambda n: (n.start, n.pitch))
    f = sorted(final)
    spans = tuple(spans)
    d = Diff(len(o), len(f), spans=spans, pitches={n.id: n.pitch for n in o})
    log = list(log)
    owner, home = _pair(o, f, ids)
    parts: list[list[int]] = [[] for _ in o]
    for j, i in enumerate(owner):
        if i is not None:
            parts[i].append(j)
        else:
            d.items.append(Change("added", f[j][0], f[j][1], (), "원래 음표가 없는 자리"))
    edited_conflict = {x for c in log if c.kind in ("conflict_overlap",) for x in c.note_ids}
    approved = {x for c in log if c.kind == "split" for x in c.note_ids}
    joined = {c.note_ids[0] for c in log if c.kind in ("absorbed", "merged")}
    for i, n in enumerate(o):
        edited = n.status in ("user", "modified")
        d.edited_total += edited
        ps = parts[i]
        if not ps:
            j = home[i]
            if j is None and n.id not in joined:
                d.items.append(Change("deleted", n.start, n.end, (n.id,), f"{n.lyric or '가사 없음'}"))
            else:
                d.merged += 1
                d.items.append(Change("merged", n.start, n.end, (n.id,), "이웃 음표에 합쳐짐"))
            if edited and edit_level == "legacy":
                d.edited_allowed += 1
            elif edited:
                d.edited_changed.append(n.id)
            continue
        s0, e1 = f[ps[0]][0], f[ps[-1]][1]
        if len(ps) > 1:
            d.split += 1
            d.items.append(Change("split", n.start, n.end, (n.id,), f"{len(ps)}조각"))
        ds, de = s0 - n.start, e1 - n.end
        if abs(ds) > tol:
            d.items.append(Change("moved", min(n.start, s0), max(n.start, s0), (n.id,), f"시작 {ds * 1000:+.0f}ms", ds))
        if abs(de) > tol:
            d.items.append(Change("length", min(n.end, e1), max(n.end, e1), (n.id,), f"끝 {de * 1000:+.0f}ms", de))
        pitch_ok = all(f[j][2] == n.pitch for j in ps)
        if not pitch_ok:
            d.items.append(Change("pitch", n.start, n.end, (n.id,), "음높이가 다른 음표와 합쳐짐"))
        if edited:
            same = abs(ds) <= tol and abs(de) <= tol and pitch_ok and len(ps) == 1
            end_ok = abs(de) <= tol or (edit_level == "flexible" and -tol <= de <= flex_s + tol)
            if same:
                d.edited_kept += 1
            elif edit_level == "legacy" or (abs(ds) <= tol and end_ok and pitch_ok and (len(ps) == 1 or n.id in approved)):
                d.edited_allowed += 1
            else:
                d.edited_changed.append(n.id)
    if lyrics:
        real = _real_default(final, ids, lyric_ids, default_lyric)
        words = f if real is None else final  # 파일에 적힌 순서. 시각으로 다시 정렬하면 1틱 안에 몰린 음표의 순서가 ids와 어긋난다
        got: dict[int, str] = {}
        for j, (_s, _e, _p, ly) in enumerate(words):
            if owner[j] is not None:
                t = plain_lyric(ly)
                got[owner[j]] = got.get(owner[j], "") + ("" if t == default_lyric and j not in (real or ()) else t)
        for i, n in enumerate(o):
            want = plain_lyric(n.lyric or "")  # '+'(같은 단어의 다음 음절)처럼 이어 부르는 표기는 글자가 아니다
            if want == default_lyric and real is None:
                want = ""
            if got.get(i, "") != want or (len(parts[i]) > 1 and want):
                d.lyric_changes += 1
                d.items.append(Change("lyric", n.start, n.end, (n.id,), f"'{want or '없음'}' → " + (" / ".join(f"'{plain_lyric(words[j][3]) or '이어짐'}'" for j in parts[i]) or "빠짐")))
        d.lost_lyrics = _lost_lyrics(o, words, owner, real, default_lyric)
    # 빈틈: 원래 비어 있던 자리가 메워진 길이
    io, if_ = _Intervals([(n.start, n.end) for n in o]), _Intervals([(s, e) for s, e, *_ in f])
    reach = 0.0
    for a, b in zip(o, o[1:], strict=False):
        reach = max(reach, a.end)
        gap = b.start - reach
        if gap > tol and (got_s := if_.covered(reach, b.start)) > gap - tol:
            d.filled += 1
            d.filled_s += got_s
    for sp in spans:
        extra = if_.covered(sp.start, sp.end) - io.covered(sp.start, sp.end)
        if extra > tol:
            d.invaded.append(sp)
            d.items.append(Change("conflict_invaded", sp.start, sp.end, (), f"{sp.label}을(를) {extra * 1000:.0f}ms 침범" + (" (형식의 격자 때문)" if grid_limit else ""), extra))
        else:
            d.preserved[sp.kind] = d.preserved.get(sp.kind, 0) + 1
    q = [abs(c.amount) for c in log if c.kind == "quantized"]
    if q:
        d.quantize_mean, d.quantize_max = sum(q) / len(q), max(q)
    if d.edited_changed and not grid_limit and edit_level != "legacy":
        by = {n.id: n for n in o}
        d.items += [Change("conflict_edited", by[x].start, by[x].end, (x,), "보호 수준을 벗어나 바뀜") for x in d.edited_changed if x not in edited_conflict]
    # 엔진 기록 가운데 파일 비교로 알 수 없는 것 (지킨 이유, 충돌, 격자 맞춤, 실험 기능)
    d.items += [c for c in log if c.group in (KEPT, CONFLICT, EXPRESSION) or c.kind in ("quantized", "fitted")]
    d.items.sort(key=lambda c: (c.start, c.end, c.kind))
    d.conflicts = sum(1 for c in d.items if c.group == CONFLICT)
    return d
