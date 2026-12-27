"""합성 엔진에 넣을 가사 표기 (v0.7.6). 내보내기 복사본에서만 바꾸고 프로젝트의 원문·발음은 건드리지 않는다. Qt 비의존.

'발음대로'를 고르면 음표에 적는 글자를 다음으로 바꾼다. 읽는 법을 모르는 음절은 원문을 그대로 두고 개수를 알린다.
- 한국어: 발음 표기의 한글 (국물 → 궁·물). 고정하거나 직접 고친 발음도 그대로 쓴다
- 일본어: 히라가나 (歌 → うた, は[조사] → わ). 장음 'ー'는 앞 박의 모음으로 적는다. 음원에 따라 'ー'라는 소리가 없기 때문이다
- 영어: USTX만 바꾼다. OpenUtau의 영어 phonemizer는 첫 음표에 단어 전체를, 다음 음절 음표에 '+'를 받는다
  (SyllableBasedPhonemizer.ApplyExtensions: '+~'·'+*'가 아닌 이어 부르기 음표마다 다음 모음으로 넘어간다). 다른 형식은 음절 조각 그대로 둔다
음표 수는 바꾸지 않는다. 한 음표에 가나가 여러 박이어도 억지로 나누지 않고 개수만 알린다.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import replace

from amp.core import protect as PT
from amp.export.common import ExportNote
from amp.lyrics.model import LyricsState, PronEntry

TEXT, READING = "text", "reading"
LABELS = {TEXT: "원문 그대로", READING: "발음대로 (합성 엔진용)"}
FORMATS = ("ustx", "ufdata", "midi", "musicxml")  # 음표에 가사를 적는 형식. JSON·CSV는 원문과 발음을 따로 담는다
NEXT = "+"  # OpenUtau: 같은 단어의 다음 음절
WORD_GAP_S = 0.5  # 단어 안 음표 사이가 이보다 멀면 '+'로 잇지 않는다 (ustx.GAP_CLOSE_S와 같다)
ABOUT = "가사 자리에 원문 대신 발음을 적습니다. 프로젝트의 원문은 바뀌지 않습니다."

_SMALL = "ぁぃぅぇぉゃゅょゎ"
_VOWELS = ("あかがさざただなはばぱまやらわゃゎぁ", "いきぎしじちぢにひびぴみりぃ", "うくぐすずつづぬふぶぷむゆるゅぅゔ", "えけげせぜてでねへべぺめれぇ", "おこごそぞとどのほぼぽもよろをょぉ")


def hiragana(kana: str, before: str = "") -> str:
    """가타카나 → 히라가나. 장음 기호는 앞 박의 모음으로 (앞이 없으면 그대로). before: 앞 음절의 히라가나."""
    out = ""
    for c in kana:
        if c == "ー":
            last = (before + out)[-1:]
            c = next(("あいうえお"[i] for i, row in enumerate(_VOWELS) if last and last in row), c)
        elif 0x30A1 <= ord(c) <= 0x30F6:
            c = chr(ord(c) - 0x60)
        out += c
    return out


def morae(text: str) -> int:
    return sum(1 for c in text if 0x3041 <= ord(c) <= 0x30FC and c not in _SMALL)


def _known(e: PronEntry | None) -> bool:
    return e is not None and (e.user_edited or (e.status != "unavailable" and bool(e.text)))


def _english(ly: LyricsState, notes: Sequence[ExportNote], spans) -> tuple[dict[str, str], int]:
    """OpenUtau 단어 표기 {음절 id: 단어 또는 '+'}. 음절마다 음표가 하나씩 이어진 단어만. (표기, 조각으로 남긴 단어 수)."""
    order = sorted(notes, key=lambda n: (n.start, n.pitch))
    at = {n.syllable_ids[0]: i for i, n in enumerate(order) if len(n.syllable_ids) == 1}
    shared = {sid for n in order if len(n.syllable_ids) > 1 for sid in n.syllable_ids}
    out, left = {}, 0
    for w in (w for ln in ly.text.lines for w in ln.words):
        ids = [s.id for s in w.syllables]
        if len(ids) < 2 or not re.fullmatch(r"[A-Za-z][A-Za-z'’\-]*", w.text.strip(".,!?\"“”()…")) or not any(i in at or i in shared for i in ids):
            continue
        got = [at.get(i) for i in ids]
        ok = None not in got and got == sorted(got)
        if ok:
            inside = order[got[0]:got[-1] + 1]
            ok = all(n.syllable_ids[0] in ids if n.syllable_ids else n.extend for n in inside)
            ok = ok and all(b.start - a.end <= WORD_GAP_S and not any(s.start < b.start - 1e-6 and s.end > a.end + 1e-6 for s in spans) for a, b in zip(inside, inside[1:]))
        if ok:
            out.update({ids[0]: w.text.strip(".,!?\"“”()…"), **dict.fromkeys(ids[1:], NEXT)})
        elif not all(i in shared for i in ids) or len({n.id for n in order if set(n.syllable_ids) & set(ids)}) > 1:
            left += 1
    return out, left


def texts(ly: LyricsState, notes: Sequence[ExportNote], fmt: str, spans=()) -> tuple[dict[str, str], list[str]]:
    """(바꿀 글자 {음절 id: 표기}, 알릴 것). 바꾸지 않는 음절은 넣지 않는다."""
    used = {sid for n in notes for sid in n.syllable_ids}
    out: dict[str, str] = {}
    unknown, before = [], ""
    latin = 0
    for ln in ly.text.lines:
        before = ""
        for s in ln.syllables:
            e = ly.pronunciation.get(s.id)
            if e is not None and e.language == "en" and re.search("[A-Za-z]", s.text):
                latin += s.id in used
                before = ""
                continue
            if not _known(e):
                if s.id in used:
                    unknown.append(s.text)
                before = ""
                continue
            t = hiragana(e.text, before) if e.language == "ja" or morae(e.text) else e.text
            before = t or before
            if t != s.text:
                out[s.id] = t
    said = []
    if fmt == "ustx" and latin:
        words, left = _english(ly, notes, [s for s in spans if s.status == PT.CONFIRMED])
        out.update(words)
        if words:
            said.append(f"여러 음절인 영어 단어 {sum(1 for t in words.values() if t != NEXT)}개를 첫 음표에 단어 전체, 다음 음절에 '{NEXT}'로 적었습니다 (OpenUtau 영어 표기).")
        if left:
            said.append(f"영어 단어 {left}개는 음절과 음표가 하나씩 이어지지 않아 음절 조각 그대로 적었습니다.")
    elif latin:
        said.append(f"영어 음절 {latin}개는 철자 조각 그대로 적었습니다 (단어 단위 표기는 USTX에만 씁니다).")
    if unknown:
        said.append(f"읽는 법을 몰라 원문으로 둔 음절 {len(unknown)}개: " + ", ".join(f"'{t}'" for t in unknown[:5]) + (" …" if len(unknown) > 5 else ""))
    many = [t for n in notes if (t := "".join(out.get(i, "") for i in n.syllable_ids)) and morae(t) > 1]
    if many:
        said.append(f"한 음표에 가나가 두 박 이상인 곳 {len(many)}개: " + ", ".join(f"'{t}'" for t in many[:5]) + (" …" if len(many) > 5 else "") + ". 한 음표에 한 박만 받는 음원에서는 음표를 나눠야 합니다.")
    return out, said


def _with(ly: LyricsState, new: dict[str, str]) -> LyricsState:
    lines = tuple(replace(ln, words=tuple(replace(w, syllables=tuple(replace(s, text=new.get(s.id, s.text)) for s in w.syllables)) for w in ln.words)) for ln in ly.text.lines)
    return replace(ly, text=replace(ly.text, lines=lines))


def apply(project, notes: Sequence[ExportNote], options, fmt: str) -> tuple[object, list[ExportNote], list[str], list[str]]:
    """(가사 글자만 바꾼 프로젝트 사본, 음표 사본, 알림, 주의). 원문 그대로면 받은 것을 그대로 돌려준다."""
    ly = project.lyrics
    if fmt not in FORMATS or not options.lyrics or options.source == "reference" or ly is None or ly.is_empty:
        return project, list(notes), [], []
    if options.sing_as != READING:
        used = {sid for n in notes for sid in n.syllable_ids}
        mine = sum(1 for k, e in ly.pronunciation.items() if k in used and e.user_edited and e.text not in ("", ly.text.syllable(k).text))
        return project, list(notes), [], [f"직접 정한 발음 {mine}개는 이 파일에 들어가지 않습니다. 가사 표기를 '발음대로'로 고르면 가사 자리에 적습니다."] if mine else []
    new, said = texts(ly, notes, fmt, project.protect.spans if project.protect is not None else ())
    orig = {s.id: s.text for s in ly.text.syllables}
    out = []
    for n in notes:
        t = "".join(new.get(i, orig.get(i, "")) for i in n.syllable_ids) if n.syllable_ids else n.lyric
        out.append(replace(n, lyric=t) if t else replace(n, lyric=None, extend=n.extend or bool(n.syllable_ids)))
    return replace(project, lyrics=_with(ly, new)), out, [f"가사 표기: {LABELS[READING]} — 음절 {sum(1 for i in new if any(i in n.syllable_ids for n in notes))}개를 바꿔 적음. 프로젝트의 원문은 그대로입니다."], said
