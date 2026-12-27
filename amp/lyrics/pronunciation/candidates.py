"""발음 후보 (v0.7.6). 자동 발음은 그대로 두고, 다르게 읽을 수 있는 자리마다 근거를 붙여 고르게 한다. Qt 비의존.

- 한국어: 낱말마다 외워야 하는 소리(ㄴ 첨가, 합성어의 받침, 사잇소리 된소리, ㄴㄹ 예외, 조사 '의')를 표준 발음법 조항대로 바꿔 본 것
- 일본어: 형태소 분석기가 낸 다른 읽기, 여러 한자의 읽기를 글자마다 나눈 것, 조사 は·へ, 늘여 읽는 う·い
- 영어: CMUdict에 있는 발음 전부, 모두 대문자인 말은 글자 이름으로 읽은 것
- 숫자: numbers의 읽는 법
후보도 글자에서 정한 것이다. 실제 부른 발음을 들은 것이 아니다."""

from __future__ import annotations

import re
from dataclasses import dataclass

from amp.lyrics import pronunciation as P
from amp.lyrics import text as tx
from amp.lyrics.model import LyricsState
from amp.lyrics.pronunciation import japanese, korean, numbers


@dataclass(frozen=True)
class Candidate:
    ids: tuple[str, ...]  # 이 후보가 정하는 음절들
    texts: tuple[str, ...]
    ipas: tuple[str, ...]
    language: str
    why: str

    @property
    def label(self) -> str:
        return "·".join(t or "∅" for t in self.texts)


def _find(state: LyricsState, sid: str):
    for ln in state.text.lines:
        for wi, w in enumerate(ln.words):
            for k, s in enumerate(w.syllables):
                if s.id == sid:
                    return ln, wi, w, k
    raise KeyError(sid)


def of(state: LyricsState, sid: str) -> list[Candidate]:
    """이 음절(이 든 낱말)의 후보. 지금 발음과 같은 것도 넣는다. 지금과 다른 후보가 하나도 없으면 빈 목록."""
    line, wi, word, k = _find(state, sid)
    syl = word.syllables[k]
    lang = state.guard.langs.get(word.id, "")
    if syl.kind == tx.HANGUL:
        out = _korean(line, word)
    elif syl.kind in (tx.KANA, tx.KANJI):
        out = _japanese(line, sid) if lang in ("", "ja") else []
    elif syl.kind == tx.LATIN:
        out = _latin(line, wi, word, lang)
    elif syl.kind == tx.NUMBER:
        out = _number(syl, word, k, lang or state.text.language)
    else:
        out = []
    seen, uniq = set(), []
    for c in out:
        if (c.ids, c.texts, c.ipas) not in seen:
            seen.add((c.ids, c.texts, c.ipas))
            uniq.append(c)
    now = lambda i: e.text if (e := state.pronunciation.get(i)) is not None else ""  # noqa: E731
    return uniq if any(tuple(map(now, c.ids)) != c.texts for c in uniq) else []


# --- 한국어 --------------------------------------------------------------------------------

_Y = "ㅣㅑㅕㅛㅠ"


def _korean(line, word) -> list[Candidate]:
    flat = [(s, i, b) for s, i, b in P._line_units(line) if s.kind == tx.HANGUL]
    mine = {s.id for s in word.syllables if s.kind == tx.HANGUL}
    base = [(s.text, i) for s, i, _b in flat]
    breaks = {n for n, (_s, _i, b) in enumerate(flat) if b}
    at = [n for n, (s, _i, _b) in enumerate(flat) if s.id in mine]
    ids = tuple(flat[n][0].id for n in at)

    def said(units, why: str, plain: dict | None = None) -> Candidate:
        res = [r.text for r in korean.pronounce(units, breaks)]
        for n, cho in (plain or {}).items():
            _c, v, j = korean.decompose(res[n])
            res[n] = korean.compose(cho, v, j)
        ipa = korean.syllable_ipa([(t, u[1]) for t, u in zip(res, base)])
        return Candidate(ids, tuple(res[n] for n in at), tuple(ipa[n] for n in at), "ko", why)

    def swap(n: int, cho: str) -> list:
        _c, v, j = korean.decompose(base[n][0])
        return [*base[:n], (korean.compose(cho, v, j), base[n][1]), *base[n + 1:]]

    out = [said(base, "규칙")]
    now = korean.pronounce(base, breaks)
    for a, b in zip(at, at[1:]):
        if b != a + 1 or a in breaks:
            continue
        coda, (cho, vowel, _j) = korean.decompose(base[a][0])[2], korean.decompose(base[b][0])
        if coda and coda != "ㅇ" and cho == "ㅇ":
            split = [(t, i + (0.5 if n >= b and i == base[b][1] else 0)) for n, (t, i) in enumerate(base)]
            out.append(said(split, "합성어로 끊어 읽기(제15항, 예: 겉옷[거돋])"))
        if coda and cho == "ㅇ" and vowel in _Y:
            out.append(said(swap(b, "ㄴ"), "ㄴ 첨가(제29항, 예: 담요[담뇨])"))
        if coda == "ㄴ" and cho == "ㄹ":
            out.append(said(swap(b, "ㄴ"), "ㄴㄹ을 [ㄴㄴ]으로(제20항 예외, 예: 의견란[의견난])"))
        got = korean.decompose(now[b].text)[0]
        if cho in korean.LENIS and coda in ("ㄴ", "ㄹ", "ㅁ", "ㅇ") and got == cho:
            out.append(said(swap(b, korean.TENSE[cho]), "된소리(제24·26·28항, 예: 등불[등뿔])"))
        elif cho in korean.LENIS and coda in ("ㄴ", "ㄹ", "ㅁ") and got == korean.TENSE[cho]:
            out.append(said(base, "예사소리(예: 신고[신고])", {b: cho}))
    n = at[-1]
    if base[n][0] == "의":
        prev = len(at) > 1
        for v, why in (("ㅔ", "조사 '의'를 [에]로(제5항 허용)"), ("ㅣ", "첫음절 아닌 '의'를 [이]로(제5항 허용)")):
            if v == "ㅔ" or prev:
                out.append(said([*base[:n], (korean.compose("ㅇ", v, ""), base[n][1]), *base[n + 1:]], why))
    return out


# --- 일본어 --------------------------------------------------------------------------------


def _japanese(line, sid: str) -> list[Candidate]:
    flat = P._line_units(line)
    at = next(i for i, (s, _w, _b) in enumerate(flat) if s.id == sid)
    out = _kana(flat, at) if flat[at][0].kind == tx.KANA else []
    kanji = next((a for a in P._EXTRA if getattr(a, "name", "") == "japanese-mecab-unidic"), None)
    return out + (_kanji(kanji, flat, at) if kanji is not None and kanji.tagger() is not None else [])


def _kana(flat, at: int) -> list[Candidate]:
    s = flat[at][0]
    kata = japanese.to_katakana(s.text)
    alone = lambda t, why: Candidate((s.id,), (t,), (P._kana_ipa(t),), "ja", why)  # noqa: E731
    out = []
    if kata in ("ハ", "ヘ"):
        out = [alone(kata, "글자 소리"), alone("ワ" if kata == "ハ" else "エ", "조사로 읽기")]
    prev = flat[at - 1][0] if at and flat[at - 1][0].kind == tx.KANA and not flat[at - 1][2] else None
    if prev is not None and kata in ("ウ", "イ"):
        v = prev.reading[-1:]
        if (kata, v) in (("ウ", "o"), ("ウ", "u"), ("イ", "e"), ("イ", "i")):
            long = {"o": "オ", "u": "ウ", "e": "エ", "i": "イ"}[v]
            out = [alone(kata, "글자 소리"), Candidate((s.id,), (long,), ("ː",), "ja", f"앞소리를 늘여 읽기({japanese.to_katakana(prev.text)}ー)")]
    return out


def _nodes(tagger, text: str, n: int):
    """[(표기, 읽기) …]의 목록. 앞이 더 그럴듯한 분석이다."""
    if not hasattr(tagger, "nbestToNodeList"):
        return []
    out = []
    try:
        for nodes in tagger.nbestToNodeList(text, num=n):
            out.append([(w.surface, getattr(w.feature, "kana", None) or "") for w in nodes])
    except Exception:  # noqa: BLE001 - 후보를 못 내도 자동 발음은 남는다
        return []
    return out


def _spread(blocks, sylls) -> tuple[str, ...] | None:
    """낱말 읽기를 한자 음절에 나눈다. 나눌 근거가 없으면 첫 한자에 모두."""
    out = []
    for blk, reading in blocks:
        out += [reading] + [""] * (len(blk) - 1)
    return tuple(out) if len(out) == sum(1 for s in sylls if s.kind == tx.KANJI) else None


def _kanji(adapter, flat, at: int) -> list[Candidate]:
    from amp.lyrics.pronunciation.kanji import split_reading

    text = "".join(s.text for s, _w, _b in flat)
    offs, p = [], 0
    for s, _w, _b in flat:
        offs.append(p)
        p += len(s.text)
    word = next(((a, b) for a, b, _r in adapter._readings(text) if a <= offs[at] < b), None)
    if word is None:
        return []
    a, b = word
    mine = [s for (s, _w, _b), o in zip(flat, offs) if a <= o < b]
    kanji = [s for s in mine if s.kind == tx.KANJI]
    if not kanji:
        return []
    surface, tagger, out = text[a:b], adapter.tagger(), []
    ids = tuple(s.id for s in kanji)

    def add(parts, why: str) -> None:
        if parts and len(parts) == len(ids) and parts[0] and all(japanese.to_katakana(c) in _KATA for t in parts for c in t):
            out.append(Candidate(ids, tuple(parts), tuple(P._kana_ipa(t) if t else "" for t in parts), "ja", why))

    for best in _nodes(tagger, surface, 8):
        if all(r and r != "*" for _s, r in best):
            whole = "".join(r for _s, r in best)
            parts = _spread(split_reading(surface, whole), mine)
            if parts is None:
                continue
            each = _each(tagger, surface, whole) if len(kanji) > 1 else None
            if each is not None:
                add(each, "글자마다 나눈 읽기")
            add(parts, "사전의 읽기" if len(kanji) == 1 else "낱말 읽기를 첫 글자에")
    return out[:8]


_KATA = {chr(c) for c in range(0x30A1, 0x30FD)}


def _each(tagger, surface: str, whole: str) -> list[str] | None:
    """한자만 이어진 낱말의 읽기를 글자마다. 글자 하나의 읽기들을 이어 낱말 읽기가 되는 길이 하나뿐일 때만."""
    if any(not tx._is_kanji(c) for c in surface):
        return None
    of_char = []
    for c in surface:
        got = {nodes[0][1] for nodes in _nodes(tagger, c, 12) if len(nodes) == 1 and nodes[0][1]}
        of_char.append({r for r in got if r != "*"})
    ways: list[list[str]] = [[]]
    for rs in of_char:
        ways = [w + [r] for w in ways for r in rs if whole.startswith("".join(w) + r)]
    ways = [w for w in ways if "".join(w) == whole]
    return ways[0] if len(ways) == 1 else None


# --- 영어와 다른 라틴 문자 --------------------------------------------------------------------------

_LETTERS = dict(zip("abcdefghijklmnopqrstuvwxyz", "EY1|B IY1|S IY1|D IY1|IY1|EH1 F|JH IY1|EY1 CH|AY1|JH EY1|K EY1|EH1 L|EH1 M|EH1 N|OW1|P IY1|K Y UW1|AA1 R|EH1 S|T IY1|Y UW1|V IY1|D AH1 B AH0 L Y UW0|EH1 K S|W AY1|Z IY1".split("|")))
_LETTERS_KO = dict(zip("abcdefghijklmnopqrstuvwxyz", "에이 비 시 디 이 에프 지 에이치 아이 제이 케이 엘 엠 엔 오 피 큐 아르 에스 티 유 브이 더블유 엑스 와이 제트".split()))
_ROMAJI = {}


def _latin(line, wi: int, word, lang: str) -> list[Candidate]:
    sylls = [s for s in word.syllables if s.kind == tx.LATIN]
    ids = tuple(s.id for s in sylls)
    raw = "".join(s.text for s in sylls)
    letters = re.sub(r"[^A-Za-z]", "", raw)
    out = []
    en = next((a for a in P._EXTRA if getattr(a, "language", "") == "en"), None)
    if en is not None and lang in ("", "en"):
        from amp.lyrics.pronunciation import english

        def put(pron: str, why: str) -> None:
            rs = en.spread(pron, len(ids))
            out.append(Candidate(ids, tuple(r.text for r in rs), tuple(r.ipa for r in rs), "en", why))

        prons = en.lookup(raw)
        after = _next_word(line, wi)
        vowel = bool(after) and bool(q := en.lookup(after)) and q[0].split()[0][:2] in english.VOWELS
        for n, p in enumerate(prons):
            why = f"CMUdict {n + 1}번째"
            if raw.lower() == "the" and p.endswith("IY0"):
                why += " (모음 앞" + (", 이 문맥)" if vowel else ")")
            put(p, why)
        if letters.isupper() and 2 <= len(letters) <= 5:
            put(" ".join(_LETTERS[c] for c in letters.lower()), "글자 이름(영어)")
    if letters.isupper() and 2 <= len(letters) <= 5 and lang != "en":
        ko = "".join(_LETTERS_KO[c] for c in letters.lower())
        out.append(Candidate(ids, (ko, *[""] * (len(ids) - 1)), (P._any_ipa(ko), *[""] * (len(ids) - 1)), "ko", "글자 이름(한국어)"))
    if lang == "ja":
        kana = romaji(raw)
        if kana:
            out.append(Candidate(ids, (kana, *[""] * (len(ids) - 1)), (P._kana_ipa(kana), *[""] * (len(ids) - 1)), "ja", "로마자 일본어(헵번식)"))
    return out


def _next_word(line, wi: int) -> str:
    if wi + 1 >= len(line.words) or line.words[wi].text[-1:] in P._PUNCT_BREAK:
        return ""
    return "".join(s.text for s in line.words[wi + 1].syllables if s.kind == tx.LATIN)


def romaji(word: str) -> str:
    """헵번식 로마자 → 가타카나. 끝까지 옮기지 못하면 빈 문자열."""
    if not _ROMAJI:
        for a in range(0x30A1, 0x30F7):
            for b in ("", "ャ", "ュ", "ョ"):
                ms = tx.kana_morae(chr(a) + b)
                if len(ms) == 1 and ms[0][1] and chr(a) not in tx._SMALL and chr(a) not in "ッヂヅヲヰヱ":
                    _ROMAJI.setdefault(ms[0][1], ms[0][0])
    r, out = re.sub(r"[^a-z]", "", word.lower()), ""
    while r:
        if len(r) > 1 and r[0] == r[1] and r[0] not in "aeioun" or r.startswith("tch"):
            out, r = out + "ッ", r[1:]
            continue
        hit = next((r[:n] for n in (3, 2, 1) if r[:n] in _ROMAJI and r[:n] != "n"), None)
        if hit is None and r[0] == "n":
            out, r = out + "ン", r[1:]
        elif hit is None:
            return ""
        else:
            out, r = out + _ROMAJI[hit], r[len(hit):]
    return out


# --- 숫자 ----------------------------------------------------------------------------------


def _number(syl, word, k: int, lang: str) -> list[Candidate]:
    rows = numbers.readings(tx.normalize_text(syl.text).replace(",", ""))
    nxt = word.syllables[k + 1].kind if k + 1 < len(word.syllables) else ""
    first = {tx.HANGUL: "ko", tx.KANA: "ja", tx.KANJI: "ja"}.get(nxt, lang)
    out = []
    for lg, said, why in sorted(rows, key=lambda r: r[0] != first):
        if lg == "en":
            en = next((a for a in P._EXTRA if getattr(a, "language", "") == "en"), None)
            prons = [en.lookup(w) for w in said.split()] if en is not None else []
            if not prons or not all(prons):
                continue
            r = en.spread(" ".join(p[0] for p in prons), 1)[0]
            out.append(Candidate((syl.id,), (r.text,), (r.ipa,), "en", f"영어 {why} ({said})"))
        else:
            text = "".join(x.text for x in korean.pronounce([(c, 0) for c in said])) if lg == "ko" else said
            out.append(Candidate((syl.id,), (text,), (P._any_ipa(said),), lg, f"{'한국어' if lg == 'ko' else '일본어'} {why}"))
    return out


# --- 고르기 ---------------------------------------------------------------------------------


def apply(state: LyricsState, c: Candidate) -> LyricsState:
    """후보를 직접 정한 발음으로 넣는다. 원문은 바꾸지 않는다. 잠근 음절이 있으면 막는다."""
    from amp.lyrics import guard as GD

    new = state
    for sid, t, ipa in zip(c.ids, c.texts, c.ipas):
        new = P.set_user(new, sid, t, ipa or None)
    GD.check(state, new)
    return new


def several(state: LyricsState, sid: str) -> bool:
    """사용자가 확인하지 않은 발음인데 사전에 서로 다른 발음이 여럿인가 (검토 목록용)."""
    e = state.pronunciation.get(sid)
    if e is None or e.user_edited or e.language != "en" or e.rules == ("사용자 사전",):
        return False
    return any(n.startswith("사전에 다른 발음") for n in e.notes)
