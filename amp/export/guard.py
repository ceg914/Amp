"""내보내기 손실 차단 (v0.7.4.3). 단일 보컬·개별 성부·다중 트랙의 미리보기와 저장이 이 판정기 하나를 쓴다. Qt 비의존.

세 자리에서 본다.
- 정리 전 → 정리 뒤: 겹침 때문에 고친 음표가 줄거나, 음표·음절이 없어지거나, 확정한 보호 구간을 덮었는가
- 정리 뒤 → 파일: 작성기가 줄이거나 빠뜨린 음표, 다른 음표로 옮겨 간 가사
- 파일의 틱: 같은 채널의 같은 음을 울리는 도중에 다시 시작하는가, 끝나지 않는 음이 있는가

작성기는 고치지 않는다(기존 출력 바이트를 지킨다). 막는 곳은 저장 직전 하나다: ``check_files``.
앞 음표를 줄이면 풀리는 것(``Block.cut``)은 사용자가 바뀔 시각을 보고 이번 내보내기에만 동의할 수 있다. 악보(MusicXML)의 16분음표 격자에
자리가 없어 빠지는 음표도 목록을 보고 뺄 수 있다. 동의는 만든 바이트와 그 목록에만 듣는다.
"""

from __future__ import annotations

import bisect
import hashlib
import io
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from amp.core import protect as PT
from amp.core.errors import ExportBlockedError
from amp.export.common import TICKS_PER_BEAT, ExportNote

EDITED = ("user", "modified")
SHORTENED, DROPPED, LYRIC, RESTART, STUCK, PROTECTED, CHANGED, GRID = (
    "shortened", "dropped", "lyric", "restart", "stuck", "protected", "changed", "grid")
LABELS = {
    SHORTENED: "뒤 음표와 겹쳐 앞 음표가 짧아짐", DROPPED: "음표가 빠짐", LYRIC: "가사가 빠지거나 다른 음표로 감",
    RESTART: "같은 높이의 두 음이 겹쳐 앞 음이 끊김", STUCK: "끝나지 않는 음", PROTECTED: "확정한 보호 구간을 덮음",
    CHANGED: "고친 음표가 바뀜", GRID: "악보 격자에 자리가 없는 고친 음표"}
MIN_KEEP_S = 0.03  # 줄인 뒤 이보다 짧게 남으면 음표를 잃은 것으로 본다


@dataclass(frozen=True)
class Block:
    """저장을 막는 이유 하나. 시각은 출력 시각(초)."""

    kind: str
    start: float
    end: float
    note_ids: tuple[str, ...] = ()  # 앞 음표, 뒤 음표
    text: str = ""
    voice: str = ""
    cut: tuple[float, float, float] | None = None  # 앞 음표를 줄이면 풀린다: (시작, 지금 끝, 줄인 끝)

    @property
    def label(self) -> str:
        return LABELS[self.kind]

    @property
    def fixable(self) -> bool:
        """목록을 보고 이번 내보내기에만 동의할 수 있는가."""
        return self.cut is not None or self.kind == GRID

    def cut_text(self) -> str:
        if self.kind == GRID:
            return "이 파일에서 뺌"
        if self.cut is None:
            return "음표를 고쳐야 함"
        a, b, c = self.cut
        return f"끝 {b:.3f}초 → {c:.3f}초 (길이 {b - a:.3f} → {c - a:.3f}초)"


@dataclass(frozen=True)
class Consent:
    """이번 내보내기에서 앞 음 줄이기에 동의한 것. 파일 바이트와 줄일 목록이 그대로일 때만 듣는다."""

    files: frozenset[str]
    cuts: frozenset[tuple]


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _cut_key(b: Block) -> tuple:
    return (b.voice, b.note_ids[:1], *(round(x, 4) for x in b.cut or ()))


def agreed_cuts(blocks: Iterable[Block]) -> frozenset[tuple]:
    """사용자에게 보여 준 목록에서 동의할 수 있는 것."""
    return frozenset(_cut_key(b) for b in blocks if b.fixable)


def consent(files: Iterable, shown: frozenset[tuple] | None = None) -> Consent | None:
    """지금 만든 파일들에 대한 동의. shown: 사용자가 본 목록(``agreed_cuts``). 파일이 그 목록에 없는 음표까지 줄였으면 None."""
    files = list(files)
    cuts = agreed_cuts(b for f in files for b in f.blocks)
    if shown is not None and not cuts <= shown:
        return None
    return Consent(frozenset(digest(f.data) for f in files), cuts)


def pending(files: Iterable, given: Consent | None = None) -> list[Block]:
    """아직 풀리지 않은 이유. 여러 형식에서 같은 음표가 걸리면 한 번만 센다."""
    out: dict[tuple, Block] = {}
    for f in files:
        for b in f.blocks:
            if b.fixable and given is not None and digest(f.data) in given.files and _cut_key(b) in given.cuts:
                continue
            out.setdefault((b.kind, b.voice, b.note_ids, b.cut), b)
    return sorted(out.values(), key=lambda b: (b.start, b.end, b.kind))


def check_files(files: Iterable, given: Consent | None = None) -> None:
    """저장 직전 검사. 풀리지 않은 이유가 하나라도 있으면 아무 파일도 쓰지 않는다."""
    files = list(files)
    left = pending(files, given)
    if left:
        names = ", ".join(sorted({f.path or f.fmt for f in files if pending([f], given)})[:4])
        raise ExportBlockedError(f"음표나 가사를 잃는 곳이 {len(left)}군데 있어 저장하지 않았습니다 ({names}). "
                                 + "; ".join(summary(left)), left)


def summary(blocks: Sequence[Block]) -> list[str]:
    c = Counter(b.kind for b in blocks)
    return [f"{LABELS[k]} {c[k]}곳" for k in LABELS if c[k]]


# --- 정리 전 → 정리 뒤 ---------------------------------------------------------------------


def preparation(before: Sequence[ExportNote], after: Sequence[ExportNote], spans: Iterable[PT.Span] = (), log: Iterable = (), synth=None, voice: str = "") -> list[Block]:
    """정리 엔진이 겹침 때문에 잃은 것. 짧은 조각 합치기·빈틈 메우기처럼 사용자가 고른 정리는 잃은 것이 아니다."""
    out: list[Block] = []
    ids = {n.id for n in before}
    left: dict[str, list[ExportNote]] = defaultdict(list)
    for n in after:  # 음절마다 나눈 조각은 'id#2' 꼴이다
        left[n.id if n.id in ids else n.id.rsplit("#", 1)[0]].append(n)
    o = sorted(before, key=lambda n: (n.start, n.pitch))
    log = list(log)
    joined = {c.note_ids[0] for c in log if c.kind in ("absorbed", "merged") and c.note_ids}
    grid = synth is not None and synth.grid_beats > 0
    longest = max((n.end - n.start for n in o), default=0.0)
    for i, n in enumerate(o):
        parts, hit = left.get(n.id, []), _collisions(o, i, longest)
        if not parts:
            # 가사 없는 짧은 조각을 이웃에 합친 것은 고른 정리의 결과다. 겹쳐서 밀려났거나 가사가 있던 음표는 잃은 것이다
            if n.id not in joined and (n.lyric or (hit and (n.status in EDITED or any(abs(x.start - n.start) < 1e-3 for x in hit)))):
                out.append(Block(DROPPED, n.start, n.end, (n.id, *(x.id for x in hit[:1])), _who(n) + " 겹친 다른 음표에 가려 들어가지 않습니다", voice))
            continue
        start, end = min(p.start for p in parts), max(p.end for p in parts)
        if n.status not in EDITED or not hit:
            continue
        nxt = next((x for x in hit if x.start >= n.start), None)
        if end < n.end - 1e-3 and nxt is not None:
            out.append(shortened(n, nxt, n.start, n.end, end, voice))
        elif start > n.start + 1e-3 and not grid:
            out.append(Block(CHANGED, n.start, n.end, (n.id, hit[0].id), _who(n) + f" 시작이 {start - n.start:+.3f}초 바뀝니다", voice))
    seen = {b.note_ids[0] for b in out}
    out += [Block(DROPPED, c.start, c.end, c.note_ids, c.text, voice) for c in log if c.kind == "conflict_lyric" and c.note_ids[0] not in seen]
    if synth is not None and synth.guided and synth.protect_confirmed:
        out += _invaded(o, after, spans, voice)
    return out


def _collisions(o: Sequence[ExportNote], i: int, longest: float) -> list[ExportNote]:
    """n과 1ms 넘게 겹치는 다른 음표 (시작 순)."""
    n, out = o[i], []
    j = i - 1
    while j >= 0 and o[j].start > n.start - longest - 1e-6:
        if o[j].end > n.start + 1e-3:
            out.append(o[j])
        j -= 1
    out.reverse()
    for x in o[i + 1:]:
        if x.start >= n.end - 1e-3:
            break
        out.append(x)
    return out


def _invaded(before, after, spans, voice) -> list[Block]:
    """확정한 보호 구간을 정리 단계가 새로 덮었는가 (원래 겹쳐 있던 만큼은 뺀다)."""
    out = []
    for sp in spans:
        if sp.status != PT.CONFIRMED:
            continue
        was, now = _cover(before, sp), _cover(after, sp)
        if now > was + 1e-3:
            out.append(Block(PROTECTED, sp.start, sp.end, (), f"{sp.label}을(를) {(now - was) * 1000:.0f}ms 덮습니다", voice))
    return out


def _cover(notes, sp) -> float:
    total, cur = 0.0, sp.start
    for n in sorted(notes, key=lambda n: n.start):
        a, b = max(n.start, cur), min(n.end, sp.end)
        if b > a:
            total += b - a
            cur = b
    return total


def _who(n) -> str:
    return f"{'고친 ' if n.status in EDITED else ''}음표{f' {chr(39)}{n.lyric}{chr(39)}' if n.lyric else ''}:"


def shortened(n, nxt, start: float, old: float, new: float, voice: str, kind: str = SHORTENED) -> Block:
    ids = (n.id, *((nxt.id,) if nxt is not None else ()))
    if new - start < min(MIN_KEEP_S, 0.5 * (old - start)):
        return Block(DROPPED if kind == SHORTENED else kind, start, old, ids, _who(n) + " 겹친 음표를 피하면 남는 길이가 없습니다", voice)
    return Block(kind, start, old, ids, _who(n) + f" 뒤 음표와 {old - new:.3f}초 겹칩니다", voice, (start, old, new))


# --- 정리 뒤 → 파일 -------------------------------------------------------------------------


def written(notes: Sequence[ExportNote], final: Sequence[tuple[float, float, int, str]], tol: float, *, options, default_lyric: str = "", voice: str = "",
            encoded=None, skip: Iterable[str] = ()) -> list[Block]:
    """작성기에 넘긴 음표와 파일을 다시 읽은 음표를 하나씩 견준다.

    tol: 1틱(초). encoded: 고른 인코딩으로 적고 다시 읽은 글자. skip: 끝 시각을 따로 판정한 음표 (겹쳐 울리는 같은 음)."""
    o = sorted((n for n in notes if n.end > n.start), key=lambda n: (n.start, n.pitch))
    f = sorted(final, key=lambda x: (x[0], x[2]))
    skip = set(skip)
    fits = lambda n, x: abs(x[0] - n.start) <= tol + 1e-9 and x[2] == n.pitch
    pair: list[int | None] = [None] * len(o)
    if len(o) == len(f) and all(fits(n, x) for n, x in zip(o, f, strict=True)):
        pair = list(range(len(o)))
    else:
        free = set(range(len(f)))
        starts = [x[0] for x in f]
        for i, n in enumerate(o):
            near = [j for j in range(bisect.bisect_left(starts, n.start - tol - 1e-9), bisect.bisect_right(starts, n.start + tol + 1e-9)) if j in free and fits(n, f[j])]
            if near:
                pair[i] = min(near, key=lambda j: abs(f[j][1] - n.end))
                free.discard(pair[i])
    out: list[Block] = []
    marks = {"-", "+", "+~", default_lyric, options.extend_lyric, options.midi_extend_lyric}
    for i, n in enumerate(o):
        nxt = next((x for x in o[i + 1:i + 9] if x.start < n.end), None)
        j = pair[i]
        if j is None:
            other = nxt or next((x for x in reversed(o[max(0, i - 8):i]) if x.end > n.start - tol), None)
            out.append(Block(DROPPED, n.start, n.end, (n.id, *((other.id,) if other else ())), _who(n) + " 파일에 들어가지 않습니다", voice))
            continue
        _a, b, _p, ly = f[j]
        if b < n.end - tol - 1e-9 and n.end - n.start > 2 * tol and n.id not in skip:
            out.append(shortened(n, nxt, n.start, n.end, b, voice))
        if options.lyrics:
            want = n.lyric or ""
            if ly != want and (want or ly not in marks) and ly != (encoded(want) if encoded is not None else want):
                out.append(Block(LYRIC, n.start, n.end, (n.id,), f"'{want or '없음'}'이(가) 파일에는 '{'없음' if ly in marks else ly or '없음'}'(으)로 적힙니다", voice))
    used = {j for j in pair if j is not None}
    out += [Block(CHANGED, x[0], x[1], (), "정리한 음표에 없는 음표가 파일에 있습니다", voice) for j, x in enumerate(f) if j not in used]
    return out


def on_grid(notes: Sequence[ExportNote], grid: Sequence[Sequence], time_at, div_at, voice: str = "", cell: str = "16분음표") -> list[Block]:
    """격자 악보(MusicXML)에서 고친 음표가 빠지거나 겹쳐서 짧아졌는가. grid: [시작 칸, 끝 칸, 음높이, 가사, 이어짐, 음표 id].

    시각을 격자에 맞추는 것은 형식의 성질이라 막지 않는다. 자동 음표가 자리가 없어 빠지는 것은 경고와 가사 확인 창이 알린다."""
    have = {x[5]: x for x in grid}
    o = sorted(notes, key=lambda n: (n.start, n.pitch))
    longest = max((n.end - n.start for n in o), default=0.0)
    out = []
    for i, n in enumerate(o):
        if n.status not in EDITED:
            continue
        hit = _collisions(o, i, longest)
        x = have.get(n.id)
        if x is None:
            if hit:
                out.append(Block(DROPPED, n.start, n.end, (n.id, hit[0].id), _who(n) + " 겹친 다른 음표에 가려 악보에 들어가지 않습니다", voice))
            else:
                out.append(Block(GRID, n.start, n.end, (n.id,), _who(n) + f" {cell} 격자에서 다른 음표와 같은 칸이라 들어가지 않습니다", voice))
            continue
        want = max(div_at(n.end), x[0] + 1)
        nxt = next((y for y in hit if y.start >= n.start), None)
        if x[1] < want and nxt is not None:
            out.append(shortened(n, nxt, n.start, n.end, max(n.start, time_at(x[1])), voice))
    return out


# --- 파일의 틱 (MIDI) ------------------------------------------------------------------------


@dataclass(frozen=True)
class RawNote:
    track: int
    channel: int
    pitch: int
    on: int
    off: int | None  # None = 끝나지 않음
    lyric: str
    restart: bool  # 같은 채널의 같은 음이 울리는 도중에 시작했다


def midi_notes(data: bytes, encoding: str = "utf-8") -> list[RawNote]:
    """미리보기와 다른 길로 MIDI를 읽는다: 트랙을 합친 시간 순서로, 채널·음높이마다 소리 나는 음을 센다.

    미리보기 읽기(files.read_midi)는 받는 프로그램처럼 뒤 음이 앞 음을 덮는다. 여기서는 겹친 시작과 닫히지 않은 음을 그대로 드러낸다."""
    import mido

    events = []
    for k, tr in enumerate(mido.MidiFile(file=io.BytesIO(data)).tracks):
        t = 0
        lyric = ""
        for i, m in enumerate(tr):
            t += m.time
            if m.type == "lyrics":
                lyric = lyric + m.text.encode("latin-1").decode(encoding, errors="replace")
            elif m.type == "note_on" and m.velocity > 0:
                events.append((t, 1, k, i, m.channel, m.note, lyric))
                lyric = ""
            elif m.type in ("note_on", "note_off"):
                events.append((t, 0, k, i, m.channel, m.note, ""))
    # 같은 트랙은 적힌 순서대로, 다른 트랙끼리는 끝을 시작보다 먼저 (같은 틱에서 앞 음이 끝나고 뒤 음이 시작하는 것은 겹침이 아니다)
    order = sorted(events, key=lambda e: (e[0], e[1] if len({x[2] for x in events}) > 1 else 0, e[2], e[3]))
    open_: dict[tuple[int, int], list[dict]] = defaultdict(list)
    out: list[dict] = []
    for t, on, k, _i, ch, p, lyric in order:
        now = open_[ch, p]
        if on:
            n = {"track": k, "channel": ch, "pitch": p, "on": t, "off": None, "lyric": lyric, "restart": bool(now)}
            now.append(n)
            out.append(n)
        elif now:
            mine = next((x for x in now if x["track"] == k), now[0])
            mine["off"] = t
            now.remove(mine)
    return [RawNote(**n) for n in out]


def midi_ticks(data: bytes, tm, tracks: Sequence[tuple[str, Sequence[ExportNote]]], options, encoding: str = "utf-8") -> list[Block]:
    """tracks: 트랙마다 (성부 이름, 작성기에 넘긴 음표). 채널을 함께 쓰는 트랙끼리의 충돌과 닫히지 않은 음도 잡는다."""
    raw = midi_notes(data, encoding)
    enc = lambda t: t.encode(encoding, errors="replace").decode(encoding, errors="replace")
    out: list[Block] = []
    owner: dict[int, tuple[str, ExportNote | None]] = {}
    used = [t for t in tracks if t[1]]
    rows = []
    for k, (name, notes) in zip(sorted({n.track for n in raw}), used, strict=False):
        by = defaultdict(list)
        for n in sorted(notes, key=lambda n: (n.start, n.pitch)):
            by[tm.tick(n.start), int(n.pitch)].append(n)
        mine = [i for i, r in enumerate(raw) if r.track == k]
        for i in mine:
            q = by.get((raw[i].on, raw[i].pitch))
            owner[i] = (name, q.pop(0) if q else None)
        rows.append((name, notes, [raw[i] for i in mine]))
    if len(rows) < len(used):
        out += [Block(DROPPED, t[1][0].start, t[1][-1].end, (), "트랙의 음표가 파일에 없습니다", t[0]) for t in used[len(rows):]]
    ringing: dict[tuple[int, int], list[int]] = defaultdict(list)
    done, struck = set(), set()
    for i, r in enumerate(raw):  # raw는 시작 순서다
        name, n = owner.get(i, ("", None))
        if r.off is None:
            out.append(Block(STUCK, tm.seconds(r.on), tm.seconds(r.on), (n.id,) if n else (), "끝내는 신호(note_off)가 없습니다", name))
        now = ringing[r.channel, r.pitch]
        now[:] = [j for j in now if raw[j].off is None or raw[j].off > r.on]
        for j in now:
            a_name, a = owner.get(j, ("", None))
            struck |= {x.id for x in (a, n) if x is not None}
            if j in done:
                continue
            done.add(j)  # 앞 음표마다 처음 끊기는 자리 한 번만
            src = a or ExportNote("", tm.seconds(raw[j].on), tm.seconds(raw[j].off or raw[j].on + 1), r.pitch)
            if raw[j].track == r.track:
                out.append(shortened(src, n, src.start, src.end, tm.seconds(r.on), a_name, RESTART))
            else:
                out.append(Block(RESTART, src.start, src.end, tuple(x.id for x in (a, n) if x is not None),
                                 _who(src) + f" 트랙 '{name}'이(가) 같은 채널({r.channel + 1})에서 같은 음을 냅니다", a_name))
        now.append(i)
    tick = 1.05 * max(60.0 / bpm for _tk, bpm in tm.tempo_ticks()) / TICKS_PER_BEAT
    for name, notes, mine in rows:
        got = [(tm.seconds(r.on), tm.seconds(r.off if r.off is not None else r.on + 1), r.pitch, r.lyric) for r in mine]
        out += written(notes, got, tick, options=options, voice=name, encoded=enc, skip=struck)
    return out


# --- 한 파일 판정 ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Input:
    """작성기가 넘기는 것. prepared: 트랙마다 정리한 뒤, 작성기가 손대기 전의 음표."""

    prepared: Sequence[Sequence[ExportNote]]
    options: object
    encoding: str = "utf-8"
    grids: Sequence | None = None  # MusicXML: 트랙마다 격자
    tempo: object | None = None
    names: Sequence[str] = ()  # 성부 이름 (단일 보컬은 비움)
    div: int = 4  # MusicXML: 4분음표의 칸 수


def judge(f, notes: Sequence[Sequence[ExportNote]], projects: Sequence, logs: Sequence, synth, tm, default_lyric: str, g: Input) -> list[Block]:
    """f(OutFile)를 저장하면 잃는 것 전부. 미리보기와 저장이 이 결과를 함께 쓴다."""
    names = list(g.names) or [""] * len(notes)
    out: list[Block] = []
    for name, before, after, p, log in zip(names, notes, g.prepared, projects, logs, strict=True):
        spans = p.protect.spans if p.protect is not None else ()
        out += preparation(before, after, spans, log, synth, name)
    if f.fmt == "midi":
        out += midi_ticks(f.data, tm, list(zip(names, g.prepared, strict=True)), g.options, g.encoding)
    elif g.grids is not None:
        from amp.export.formats import GRID_LABELS

        for name, after, grid in zip(names, g.prepared, g.grids, strict=True):
            out += on_grid(after, grid, lambda d: g.tempo.time_at(d / g.div), lambda t: int(round(g.tempo.beat_at(t) * g.div)), name, GRID_LABELS[g.div])
    elif len(f.tracks) != len(notes):
        out += [Block(DROPPED, a[0].start, a[-1].end, (), "트랙이 파일에 없습니다", n) for n, a in zip(names, g.prepared, strict=True) if a]
    else:
        tick = 1.05 * max(60.0 / bpm for _tk, bpm in tm.tempo_ticks()) / TICKS_PER_BEAT
        for name, after, t in zip(names, g.prepared, f.tracks, strict=True):
            out += written(after, t.notes, tick, options=g.options, default_lyric=default_lyric, voice=name)
    return sorted(dict.fromkeys(out), key=lambda b: (b.start, b.end, b.kind))
