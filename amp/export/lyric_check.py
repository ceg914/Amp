"""내보내기 전 가사 연결 점검 (v0.7.4.2). 단일 보컬과 화음 성부, 모든 형식이 같은 규칙을 쓴다. Qt 비의존, 읽기만 한다.

실제로 파일에 들어갈 음표(``pick_notes`` 결과)에 음절이 실렸는지로 판단한다. 가사를 만들거나 다른 성부에서 가져오지 않는다.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from amp.export import sung
from amp.export.common import ExportNote, ExportOptions

UNLINKED, NO_NOTE, DEAD, OUTSIDE, UNTIMED, ENCODING = "unlinked", "no_note", "dead", "outside", "untimed", "encoding"
FILE, MISPLACED, MULTI, PART_DEAD = "file", "misplaced", "multi", "part_dead"
LABELS = {UNLINKED: "음표에 연결되지 않은 가사", NO_NOTE: "음표가 없는 음절", DEAD: "지운 음표를 가리키는 연결", OUTSIDE: "내보내지 않는 음표에 연결됨",
          UNTIMED: "시각이 없는 음절", ENCODING: "고른 인코딩으로 쓸 수 없는 글자",
          FILE: "형식 한계나 음표 정리로 파일에서 빠지는 가사",
          MISPLACED: "순서나 자리가 맞지 않는 연결", MULTI: "한 음표에 음절 여러 개", PART_DEAD: "일부가 지운 음표를 가리킴"}
LOST = (UNLINKED, NO_NOTE, DEAD, OUTSIDE, UNTIMED, ENCODING, FILE)  # 파일에 가사가 빠지거나 다른 글자로 바뀐다
FAR_S = 0.5  # 음절 시각과 연결된 음표가 이보다 멀면 잘못된 연결로 본다


@dataclass(frozen=True)
class Issue:
    kind: str
    text: str  # 음절 글자
    syllable_id: str
    start: float | None = None  # 출력 시각. 자리를 모르면 None
    end: float | None = None
    note_ids: tuple[str, ...] = ()
    voice: str = ""  # 성부 이름

    @property
    def lost(self) -> bool:
        return self.kind in LOST

    @property
    def label(self) -> str:
        return LABELS[self.kind]


def check(lyrics, notes: Sequence[ExportNote], known: Iterable[str], fmt: str, options: ExportOptions, voice: str = "", span: tuple[float, float] | None = None) -> list[Issue]:
    """notes: 내보낼 음표 (정리 전). known: 악보에 있는 모든 음표 id. span: 내보낼 범위(출력 시각). 비우면 전체."""
    if not options.lyrics or lyrics is None or lyrics.text.is_empty or options.source == "reference":
        return []
    al, known = lyrics.alignment, set(known)
    by_id = {n.id: n for n in notes}
    carried = {sid: n for n in notes for sid in n.syllable_ids}
    out: list[Issue] = []

    def add(kind, s, a=None, b=None, ids=()):
        out.append(Issue(kind, s.text, s.id, a, b, tuple(ids), voice))

    enc = options.midi_lyric_encoding if fmt == "midi" else ""
    prev = None
    for s in lyrics.text.syllables:
        t = al.timing(s.id)
        a, b = (t.start, t.end) if t.aligned else (None, None)
        ids = al.linked_notes(s.id)
        here = [by_id[i] for i in ids if i in by_id]
        if span is not None and not here and a is not None and not span[0] - 1e-6 <= a < span[1]:
            continue  # 고른 범위 밖의 가사
        if fmt == "lrc":
            if a is None:
                add(UNTIMED, s)
            continue
        dead = [i for i in ids if i not in known]
        n = carried.get(s.id)
        if n is None:
            if not ids:
                near = [x for x in notes if a is not None and min(x.end, b) - max(x.start, a) > 1e-6]
                add(UNLINKED if near or a is None else NO_NOTE, s, a, b, [x.id for x in near])
            elif len(dead) == len(ids):
                add(DEAD, s, a, b, ids)
            elif span is None or here or a is not None:
                add(OUTSIDE, s, a, b, ids)
            continue
        if dead:
            add(PART_DEAD, s, n.start, n.end, dead)
        far = a is not None and not t.stale and max(n.start - b, a - n.end) > FAR_S
        if far or (prev is not None and n.start < prev.start - 1e-6):
            add(MISPLACED, s, n.start, n.end, [n.id])
        prev = n
        if enc and enc != "utf-8":
            try:
                s.text.encode(enc)
            except UnicodeEncodeError:
                add(ENCODING, s, n.start, n.end, [n.id])
    split = options.synth is not None and options.synth.split_syllables and fmt in (("midi", "ufdata", "ustx", "musicxml") if options.synth.guided else ("midi", "ufdata"))
    if fmt != "lrc" and not split:
        first = {}
        for s in lyrics.text.syllables:
            if (n := carried.get(s.id)) is not None and len(n.syllable_ids) > 1:
                first.setdefault(n.id, []).append(s)
        for nid, ss in first.items():
            n = by_id[nid]
            out.append(Issue(MULTI, "".join(s.text for s in ss), ss[0].id, n.start, n.end, (nid,), voice))
    out.sort(key=lambda i: (not i.lost, i.start is None, i.start or 0.0))
    return out


def for_project(project, notes: Sequence[ExportNote], fmt: str, options: ExportOptions) -> list[Issue]:
    """단일 보컬."""
    known = [n.id for n in (project.analysis.notes if options.source == "auto" and project.analysis is not None else project.score.notes())]
    project, notes, _i, _s = sung.apply(project, notes, options, fmt)  # 파일에 적힐 글자로 인코딩을 점검한다
    return check(project.lyrics, notes, known, fmt, options, span=options.range)


def for_voices(prepared, fmt: str, voices=None) -> list[Issue]:
    """화음 성부 (amp.export.harmony_export.Prepared). 시각은 출력 시각이다."""
    from amp.export.harmony_export import REGION

    o, out = prepared.options, []
    if fmt == "wav":
        return []
    limited = o.span is not None or o.timeline == REGION
    span = (prepared.span[0] - prepared.axis.offset, prepared.span[1] - prepared.axis.offset) if limited else None
    for v in voices or prepared.voices:
        project, notes, _i, _s = sung.apply(v.project, v.notes, o.base(), fmt)
        out += check(project.lyrics, notes, [n.id for n in v.voice.notes], fmt, o.base(), v.voice.name, span)
    return out


def for_files(files, voices: Sequence[str] = ()) -> list[Issue]:
    """만든 파일을 다시 읽어, 연결은 멀쩡한데 파일에 없는 글자를 찾는다 (겹친 음표, 16분음표 격자, 합치기)."""
    out = []
    for f in files:
        for t, d in zip(f.tracks, f.diffs, strict=False):
            name = t.name if len(f.tracks) > 1 or f.voices else ""
            out += [Issue(FILE, c.text, "", c.start, c.end, c.note_ids, name) for c in d.lost_lyrics]
    return out


def summary(issues: Sequence[Issue]) -> list[str]:
    """종류별 개수 (가사가 빠지는 것부터)."""
    out = []
    for k in LABELS:
        hit = [i for i in issues if i.kind == k]
        if hit:
            words = ", ".join(f"'{i.text}'" for i in hit[:5]) + (" …" if len(hit) > 5 else "")
            out.append(f"{LABELS[k]} {len(hit)}개: {words}")
    return out
