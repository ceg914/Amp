"""원문과 분석용 글자의 대응 (v0.7.6). Qt 비의존 순수 함수.

가사를 넣으면 ``text.normalize_text`` 가 풀어쓴 한글·전각 글자·반각 가나를 고르고 줄 끝 공백과 끝의 빈 줄을 뺀 글자를 만든다. 음절 나누기·정렬·
내보내기는 그 글자를 쓴다. 여기서는 입력한 그대로의 글자를 지키고, 음절 하나가 원문의 어느 글자에서 왔는지 되짚는다.
"""

from __future__ import annotations

import difflib
import unicodedata
from functools import lru_cache

from amp.lyrics import text as tx
from amp.lyrics.model import LyricsState, LyricsText


def _joins(c: str) -> bool:
    """앞 글자에 붙어 한 글자가 될 수 있는가: 결합 문자, 한글 중성·종성 자모, 반각 가나의 탁점."""
    o = ord(c)
    return unicodedata.combining(c) != 0 or 0x1160 <= o <= 0x11FF or 0xD7B0 <= o <= 0xD7FB or c in "ﾞﾟ"


@lru_cache(maxsize=16)
def normalized(raw: str) -> tuple[str, tuple[tuple[int, int], ...]]:
    """(분석용 글자, 글자마다 원문의 [시작, 끝)). 글자는 ``text.normalize_text(raw)`` 와 언제나 같다."""
    cuts, i, n = [], 0, len(raw)
    while i < n:
        j = i + (2 if raw.startswith("\r\n", i) else 1)
        while j < n and _joins(raw[j]):
            j += 1
        cuts.append((i, j))
        i = j
    out, at = [], []
    for a, b in cuts:
        t = tx.normalize_text(raw[a:b])
        out.append(t)
        at += [(a, b)] * len(t)
    text = "".join(out)
    whole = tx.normalize_text(raw)
    if text != whole:  # 조각으로 나누면 달라지는 드문 글자. 줄 단위로만 되짚는다
        text, at, pos = whole, [], 0
        src = raw.splitlines(keepends=True) or [raw]
        for k, ln in enumerate(whole.split("\n")):
            end = pos + len(src[k]) if k < len(src) else len(raw)
            at += [(min(pos, len(raw)), end)] * (len(ln) + 1)
            pos = end
        at = at[: len(whole)]
    return text, tuple(at)


def _lines(raw: str) -> list[tuple[str, list[tuple[int, int]]]]:
    """``text.split_lines`` 와 같은 줄 목록과 글자마다의 원문 위치."""
    text, at = normalized(raw)
    out, pos = [], 0
    for ln in text.split("\n"):
        keep = ln.rstrip()
        out.append((keep, list(at[pos: pos + len(keep)])))
        pos += len(ln) + 1
    while out and not out[-1][0].strip():
        out.pop()
    return out


def matches(state: LyricsState) -> bool:
    """지킨 원문이 지금 가사와 같은 글자인가. 다른 버전이나 다른 자리에서 가사를 고쳤으면 아니다."""
    return bool(state.guard.raw) and [ln for ln, _ in _lines(state.guard.raw)] == [ln.text for ln in state.text.lines]


def original(state: LyricsState) -> str:
    """입력한 그대로의 글자. 원문을 넣은 뒤 일부 줄을 고쳤으면 고치지 않은 줄만 원문의 것을 쓴다."""
    raw = state.guard.raw
    if not raw:
        return state.text.text
    if matches(state):
        return raw
    src = _lines(raw)
    spans = [(raw[at[0][0]: at[-1][1]] if at else "") for _ln, at in src]
    now = [ln.text for ln in state.text.lines]
    out = list(now)
    for i, j, n in difflib.SequenceMatcher(None, [ln for ln, _ in src], now, autojunk=False).get_matching_blocks():
        out[j: j + n] = spans[i: i + n]
    return "\n".join(out)


def by_line(state: LyricsState) -> list[str]:
    """줄마다의 원문. 줄 수가 맞지 않으면 분석용 글자를 쓴다."""
    now, got = [ln.text for ln in state.text.lines], original(state)
    src = _lines(got)
    return [got[at[0][0]: at[-1][1]] if at else "" for _ln, at in src] if [ln for ln, _ in src] == now else now


def _in_line(line) -> dict[str, tuple[int, int]]:
    """음절 id → 줄 글자 안의 [시작, 끝). 음절이 단어 글자에 그대로 들어 있지 않으면 그 단어 전체."""
    out, pos = {}, 0
    for w in line.words:
        a = line.text.find(w.text, pos)
        if a < 0:
            continue
        cur = 0
        for s in w.syllables:
            k = w.text.find(s.text, cur) if s.text else -1
            out[s.id] = (a, a + len(w.text)) if k < 0 else (a + k, a + k + len(s.text))
            cur = cur if k < 0 else k + len(s.text)
        pos = a + len(w.text)
    return out


def spans(state: LyricsState) -> dict[str, tuple[int, int]]:
    """음절 id → ``original(state)`` 안의 [시작, 끝)."""
    raw = original(state)
    src, out = _lines(raw), {}
    if [ln for ln, _ in src] != [ln.text for ln in state.text.lines]:
        return {}
    for ln, (_t, at) in zip(state.text.lines, src):
        for sid, (a, b) in _in_line(ln).items():
            if at and b > a:
                out[sid] = (at[a][0], at[b - 1][1])
    return out


def pieces(text: LyricsText) -> dict[str, str]:
    """음절 id → 분석용 글자 (줄 글자에서 잘라 낸 것). 원문 대응을 견줄 때 쓴다."""
    return {sid: ln.text[a:b] for ln in text.lines for sid, (a, b) in _in_line(ln).items()}
