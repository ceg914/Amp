"""로그에 가사와 사용자 폴더 이름이 남지 않게 하는 문 (v0.8.6).

로그는 이 컴퓨터에만 있지만, 오류를 알릴 때 그대로 붙여 넣는다. 예외 메시지에는 다루던 글이 들어간다: ``KeyError('…')``, 편집 거부 안내의 음절 이름, 작업 프로세스가 돌려준 스택.
글을 로그로 보내는 자리마다 조심하는 대신, 마지막에 쓰는 자리 하나에서 거른다.

- 지금 연 프로젝트의 가사(원문, 인식 결과, 성부별 가사)와 네 글자(한글·가나·한자) 또는 영어 세 낱말이 이어서 같으면 가린다. 따옴표, 쉼표, 줄바꿈이 끼어 있거나 ``\\uAC00`` 꼴로 적혀 있어도 잇달아 있으면 찾는다
- 예상하지 못한 예외의 메시지에서 따옴표 안의 글을 가린다. 아직 프로젝트에 넣지 않은 가사(인식 결과를 읽다가 난 오류)는 위의 방법으로 못 찾는다. 파일 오류(OSError)는 경로가 필요하므로 뺀다
- 사용자 폴더는 ``~``로 바꾼다

가리는 것은 로그뿐이다. 화면의 오류 창은 사용자가 자기 가사를 보는 자리이므로 그대로 둔다."""

from __future__ import annotations

import logging
import os
import re
import weakref

CJK_RUN, WORD_RUN = 4, 3
_TOKEN = re.compile(r"\\[nrtfv]|\\u([0-9a-fA-F]{4})|([\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7a3\u1100-\u11ff\u3130-\u318f])|([A-Za-z]+(?:'[A-Za-z]+)*)")
_EXC = re.compile(r"^((?:[A-Za-z_]\w*\.)*[A-Za-z_]\w*(?:Error|Exception|Warning|Exit|Interrupt)): (.*)$")
_QUOTED = re.compile(r"'(?:[^'\\\n]|\\.)*'|\"(?:[^\"\\\n]|\\.)*\"")
_FILE_ERRORS = ("OSError", "FileNotFoundError", "PermissionError", "FileExistsError", "NotADirectoryError", "IsADirectoryError", "ModuleNotFoundError", "ImportError", "AttributeError", "NameError")
_watched: list = []


def _tokens(text: str):
    """(종류, 글, 시작, 끝). 한글·가나·한자는 한 글자씩, 영어는 낱말씩."""
    for m in _TOKEN.finditer(text):
        if m.group(1):
            c = chr(int(m.group(1), 16))
            if _TOKEN.fullmatch(c):
                yield ("c" if not c.isascii() else "w"), c.lower(), m.start(), m.end()
        elif m.group(0)[0] == "\\":  # 글로 적힌 줄바꿈('\\n'). n을 낱말로 읽으면 앞뒤가 끊긴다
            continue
        elif m.group(2):
            yield "c", m.group(2), m.start(), m.end()
        else:
            yield "w", m.group(3).lower(), m.start(), m.end()


def _runs(text: str):
    """같은 종류가 이어진 토막들."""
    run: list = []
    for t in _tokens(text):
        if run and run[-1][0] != t[0]:
            yield run
            run = []
        run.append(t)
    if run:
        yield run


def grams(texts) -> set[tuple]:
    out = set()
    for text in texts:
        for run in _runs(text):
            n = CJK_RUN if run[0][0] == "c" else WORD_RUN
            words = tuple(t[1] for t in run)
            out |= {words[i:i + n] for i in range(len(words) - n + 1)}
    return out


def mask_known(text: str, known: set[tuple]) -> str:
    """known과 이어서 같은 자리를 가린다."""
    if not known:
        return text
    cuts = []
    for run in _runs(text):
        n = CJK_RUN if run[0][0] == "c" else WORD_RUN
        hit = [False] * len(run)
        for i in range(len(run) - n + 1):
            if tuple(t[1] for t in run[i:i + n]) in known:
                hit[i:i + n] = [True] * n
        i = 0
        while i < len(run):
            if hit[i]:
                j = i
                while j + 1 < len(run) and hit[j + 1]:
                    j += 1
                cuts.append((run[i][2], run[j][3], j - i + 1, run[i][0]))
                i = j
            i += 1
    for a, b, n, kind in reversed(cuts):
        text = f"{text[:a]}<가사 {n}{'자' if kind == 'c' else '낱말'}>{text[b:]}"
    return text


def _mask_quotes(text: str) -> str:
    def one(m: re.Match) -> str:
        t = [x[0] for x in _tokens(m.group(0))]
        n = t.count("c")
        return f"{m.group(0)[0]}<글 {n or len(t)}{'자' if n else '낱말'}>{m.group(0)[0]}" if n >= 2 or len(t) >= WORD_RUN + 1 else m.group(0)

    return _QUOTED.sub(one, text)


def mask_exceptions(text: str) -> str:
    """'이름Error: 메시지' 줄과 그 아래 이어지는 줄에서 따옴표 안의 글을 가린다. 우리가 적은 안내문(amp.…)은 따옴표 밖이라 남는다."""
    out, inside = [], False
    for line in text.split("\n"):
        m = _EXC.match(line)
        if m:
            inside = m.group(1).rsplit(".", 1)[-1] not in _FILE_ERRORS
        elif line.startswith(("Traceback ", "  File ", "    ", "During handling", "The above exception")) or re.match(r"\d{4}-\d\d-\d\d ", line):
            inside = False
        out.append(_mask_quotes(line) if inside else line)
    return "\n".join(out)


def _homes() -> list[str]:
    home = os.path.expanduser("~")
    out = {home, home.replace("\\", "/"), home.replace("\\", "\\\\")} if len(home) > 3 and home != "~" else set()
    return sorted(out, key=len, reverse=True)


def watch(owner, texts) -> None:
    """texts(owner)가 지금 다루는 가사를 돌려준다. owner가 사라지면 함께 사라진다."""
    _watched.append((weakref.ref(owner), texts))


def known() -> set[tuple]:
    out: set[tuple] = set()
    for ref, texts in list(_watched):
        owner = ref()
        if owner is None:
            _watched.remove((ref, texts))
            continue
        try:
            out |= grams(texts(owner))
        except (AttributeError, RuntimeError):  # 창을 닫는 중. 거를 것이 없다고 보지 않고 다른 규칙은 계속 쓴다
            continue
    return out


def lyric_texts(state) -> list[str]:
    """가사 상태에서 글을 모은다 (본문과 인식 원본)."""
    out = [x.text for x in state.text.lines]
    if state.recognition is not None:
        out += [s.text for s in state.recognition.segments]
    return out


def mask(text: str, more=()) -> str:
    """로그에 쓸 글. more는 이번에만 가릴 가사."""
    text = mask_exceptions(mask_known(text, known() | grams(more)))
    for h in _homes():
        text = re.sub(re.escape(h) + r"(?=[\\/\s'\":,)]|$)", "~", text)
    return text


class LogFormatter(logging.Formatter):
    """스택까지 다 만든 뒤에 거른다. 거르다가 실패해도 로그 한 줄 때문에 앱이 멈추지 않게 하고, 그때는 내용을 적지 않는다."""

    def format(self, record: logging.LogRecord) -> str:
        text = super().format(record)
        try:
            return mask(text)
        except Exception as e:  # noqa: BLE001
            return f"{self.formatTime(record)} {record.levelname} {record.name}: <거르기 실패 {type(e).__name__}. 내용을 적지 않음>"
