"""성부 가사 평가의 채점 규칙 (v0.7.6, 명세 8장). 모델·음원 없이 숫자만 다룬다.

- 글자 오류율(CER, 한국어·일본어)과 단어 오류율(WER, 영어)은 틀린 수와 전체 수를 함께 낸다. 언어끼리 평균 내지 않는다
- 정규화 전(raw)과 후(norm)를 함께 낸다. raw는 NFKC와 이어진 공백만 정리하고, norm은 문장부호·공백·대소문자를 없앤다
- 정렬은 정답 조각마다 시작 오차를 잰다. 찾지 못한 조각은 오차에서 빼고 수를 따로 낸다
- 연결은 (조각, 음표) 쌍의 집합을 견준다
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

import numpy as np

VERSION = 1


def raw(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s)).strip()


def norm(s: str) -> str:
    return re.sub(r"[\W_]+", "", raw(s).casefold())


def words(s: str, normal: bool = True) -> list[str]:
    s = raw(s)
    if not normal:
        return s.split()
    return [w for w in (re.sub(r"[^\w']+", "", x).strip("'_") for x in s.casefold().split()) if w]


def kana(s: str) -> str:
    """가타카나로 모으고 장음을 앞 모음으로 편다. 받아쓰기의 히라가나·가타카나 차이를 오류로 세지 않으려는 것이다."""
    s = "".join(chr(ord(c) + 0x60) if 0x3041 <= ord(c) <= 0x3096 else c for c in norm(s))
    rows = ["アァカガサザタダナハバパマヤャラワヮ", "イィキギシジチヂニヒビピミリ", "ウゥクグスズツヅヌフブプムユュルッ", "エェケゲセゼテデネヘベペメレ", "オォコゴソゾトドノホボポモヨョロヲ"]
    out = ""
    for c in s:
        if c == "ー" and out:
            c = next(("アイウエオ"[k] for k, r in enumerate(rows) if out[-1] in r), "")
        out += c
    return out.replace("ヲ", "オ").replace("ヅ", "ズ").replace("ヂ", "ジ")


def edits(ref, hyp) -> tuple[int, int, int]:
    """(바뀜, 빠짐, 더함). 합이 가장 작은 것 가운데 하나."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), int)
    d[:, 0], d[0] = np.arange(n + 1), np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]), d[i - 1, j] + 1, d[i, j - 1] + 1)
    i, j, s, x, a = n, m, 0, 0, 0
    while i or j:
        if i and j and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            s += ref[i - 1] != hyp[j - 1]
            i, j = i - 1, j - 1
        elif i and d[i, j] == d[i - 1, j] + 1:
            x, i = x + 1, i - 1
        else:
            a, j = a + 1, j - 1
    return int(s), int(x), int(a)


@dataclass
class Rate:
    """틀린 수 ÷ 전체 수. 더해 모은다."""

    sub: int = 0
    gone: int = 0
    extra: int = 0
    total: int = 0

    def add(self, ref, hyp) -> "Rate":
        s, x, a = edits(ref, hyp)
        return Rate(self.sub + s, self.gone + x, self.extra + a, self.total + len(ref))

    def __add__(self, o: "Rate") -> "Rate":
        return Rate(self.sub + o.sub, self.gone + o.gone, self.extra + o.extra, self.total + o.total)

    @property
    def errors(self) -> int:
        return self.sub + self.gone + self.extra

    @property
    def value(self) -> float | None:
        return self.errors / self.total if self.total else None

    def text(self) -> str:
        return f"{100 * self.value:.1f}% ({self.errors}/{self.total})" if self.total else "정보 없음"


def text_rates(lang: str, ref: str, hyp: str, ref_said: str = "", hyp_said: str = "") -> dict[str, Rate]:
    """언어 하나의 오류율. 일본어는 읽기끼리도 견준다 (ref_said는 사람이 적은 읽기)."""
    if lang == "en":
        return {"WER 원문": Rate().add(words(ref, False), words(hyp, False)), "WER 정규화": Rate().add(words(ref), words(hyp))}
    out = {"CER 원문": Rate().add(raw(ref), raw(hyp)), "CER 정규화": Rate().add(norm(ref), norm(hyp))}
    if lang == "ja" and ref_said:
        out["CER 읽기"] = Rate().add(kana(ref_said), kana(hyp_said))
    return out


@dataclass
class Times:
    """정렬 오차 (초). 부호는 결과 − 정답."""

    errors: list[float] = field(default_factory=list)
    missing: int = 0

    def __add__(self, o: "Times") -> "Times":
        return Times(self.errors + o.errors, self.missing + o.missing)

    def row(self) -> dict:
        e = np.abs(self.errors)
        n = len(e) + self.missing
        if not len(e):
            return {"조각": n, "찾지 못함": self.missing}
        return {"조각": n, "찾지 못함": self.missing, "중앙값(ms)": round(1000 * float(np.median(e))), "P90(ms)": round(1000 * float(np.percentile(e, 90))),
                "±50ms": f"{int((e <= 0.05).sum())}/{n}", "±100ms": f"{int((e <= 0.1).sum())}/{n}", "치우침(ms)": round(1000 * float(np.median(self.errors)))}


def pieces(texts: list[str], syllables: list[str]) -> list[list[int]]:
    """정답 조각마다 거기에 드는 음절 번호. 글자를 차례로 이어 맞춘다. 두 조각에 걸친 음절은 앞 조각의 것이다."""
    a = [(k, c) for k, t in enumerate(texts) for c in norm(t)]
    out: list[list[int]] = [[] for _ in texts]
    p = 0
    for i, s in enumerate(syllables):
        for q, c in enumerate(norm(s)):
            if p >= len(a) or a[p][1] != c:
                raise ValueError(f"글자가 이어지지 않습니다: {''.join(texts)} / {''.join(syllables)} ({i})")
            if q == 0:
                out[a[p][0]].append(i)
            p += 1
    if p != len(a):
        raise ValueError("음절이 모자랍니다")
    return out


@dataclass
class Links:
    hit: int = 0
    said: int = 0  # 결과의 쌍
    true: int = 0  # 정답의 쌍

    def __add__(self, o: "Links") -> "Links":
        return Links(self.hit + o.hit, self.said + o.said, self.true + o.true)

    @classmethod
    def of(cls, truth: set, got: set) -> "Links":
        return cls(len(truth & got), len(got), len(truth))

    def row(self) -> dict:
        p = self.hit / self.said if self.said else 0.0
        r = self.hit / self.true if self.true else 0.0
        return {"정밀도": f"{p:.3f} ({self.hit}/{self.said})", "재현율": f"{r:.3f} ({self.hit}/{self.true})", "F1": f"{2 * p * r / (p + r) if p + r else 0.0:.3f}"}
