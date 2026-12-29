"""평가 기록을 쓰는 하나뿐인 문. 허용 목록에 든 모양만 지나간다 (v0.8.6).

v0.8.5의 결과 파일 여섯 개에 노래 가사 조각이 사전의 **키**로 들어간 적이 있다. 금지할 글을 찾는 방식으로는 다음 실수를 못 막으므로, 허용하는 모양을 정하고 나머지를 모두 막는다.

지나가는 것
- 수, 참거짓, None
- 짧은 이름: 영문·숫자와 ``_ - . : / + % < > = * # @ ( ) , ·`` 로 된 48자 이하 (사례 번호, 해시, 버전, 모델 이름, 시각)
- 부르는 쪽이 ``labels``로 준 문구 (갈래 이름, 설명). 코드에 적힌 문구만 넣는다. 자료에서 읽은 글을 넣으면 안 된다

막을 때 오류에는 **글이 들어가지 않는다**. 자리와 길이만 적는다. 오류가 다시 기록에 들어가도 새지 않게 하려는 것이다."""

from __future__ import annotations

import json
import os
import re
import tempfile
import traceback
from pathlib import Path

NAME = re.compile(r"[A-Za-z0-9_.:/+%<>=*#@(),·\-±]{1,48}")
WORDS = re.compile(r"[a-z']+(?:[ ,/_.\-]+[a-z']+){3,}", re.I)  # 밑줄이나 쉼표로 이은 영어 네 낱말은 글이다


class Refused(ValueError):
    """허용하지 않은 글. 메시지에는 자리와 길이만 있다."""


def _ok(s: str, labels) -> bool:
    if not s or s in labels:
        return True
    return bool(NAME.fullmatch(s)) and not (WORDS.search(s) and not re.search(r"\d", s))


def problems(data, labels=frozenset(), at: str = "$") -> list[str]:
    """허용하지 않은 자리들. 글은 담지 않는다."""
    if data is None or isinstance(data, (bool, int, float)):
        return []
    if isinstance(data, str):
        return [] if _ok(data, labels) else [f"{at}: 글 {len(data)}자"]
    if isinstance(data, dict):
        out = []
        for i, (k, v) in enumerate(data.items()):
            if isinstance(k, str) and not _ok(k, labels):
                out.append(f"{at}.<{i}번째 키>: 글 {len(k)}자")
                here = f"{at}.<{i}번째 키>"
            else:
                here = f"{at}.{k}"
            out += problems(v, labels, here)
        return out
    if isinstance(data, (list, tuple)):
        return [x for i, v in enumerate(data) for x in problems(v, labels, f"{at}[{i}]")]
    return [f"{at}: 쓸 수 없는 형식 {type(data).__name__}"]


def check(data, labels=frozenset()) -> None:
    bad = problems(data, frozenset(labels))
    if bad:
        raise Refused(f"평가 기록에 허용하지 않은 글이 {len(bad)}곳 있습니다. " + ", ".join(bad[:5]))


def failure(e: BaseException) -> dict:
    """실패를 적는 모양. 메시지는 가사나 경로를 담을 수 있어 버린다. 어디서 났는지는 파일 이름과 줄 번호로 안다."""
    f = traceback.extract_tb(e.__traceback__)
    code = str(getattr(e, "code", "") or "")
    return {"failed": type(e).__name__, "code": code if NAME.fullmatch(code) else "", "at": f"{os.path.basename(f[-1].filename)}:{f[-1].lineno}" if f else ""}


def save(path: str | Path, data, labels=frozenset()) -> Path:
    """검사한 뒤 한 번에 바꿔 쓴다. 막히면 앞의 파일이 그대로 남는다."""
    check(data, labels)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".record-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
            f.write("\n")
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return path
