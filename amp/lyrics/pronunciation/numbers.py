"""숫자를 읽는 법의 후보 (v0.7.6). 세 개·삼 년처럼 문맥마다 달라 자동으로 고르지 않는다. 사용자가 고를 후보만 만든다.

- 한국어: 한자어 수(삼백이십일), 고유어 수(스물넷, 단위 앞 스물네), 한 자리씩(공일공). 근거: 한글 맞춤법 제44항의 만 단위, 표준국어대사전 표제어
- 일본어: 한자어 수(さんびゃく 등 소리 바뀜 포함), 1~10의 고유어 수(ひとつ …), 한 자리씩
- 영어: 기수와 한 자리씩. 100부터 'and'는 넣지 않는다 (미국식)
"""

from __future__ import annotations

LIMIT = 10 ** 12

_KO = "영일이삼사오육칠팔구"
_KO_ONES = ("", "하나", "둘", "셋", "넷", "다섯", "여섯", "일곱", "여덟", "아홉")
_KO_ONES_UNIT = ("", "한", "두", "세", "네", "다섯", "여섯", "일곱", "여덟", "아홉")
_KO_TENS = ("", "열", "스물", "서른", "마흔", "쉰", "예순", "일흔", "여든", "아흔")

_JA = ("ゼロ", "イチ", "ニ", "サン", "ヨン", "ゴ", "ロク", "ナナ", "ハチ", "キュウ")
_JA_HUNDRED = ("", "ヒャク", "ニヒャク", "サンビャク", "ヨンヒャク", "ゴヒャク", "ロッピャク", "ナナヒャク", "ハッピャク", "キュウヒャク")
_JA_THOUSAND = ("", "セン", "ニセン", "サンゼン", "ヨンセン", "ゴセン", "ロクセン", "ナナセン", "ハッセン", "キュウセン")
_JA_NATIVE = ("", "ヒトツ", "フタツ", "ミッツ", "ヨッツ", "イツツ", "ムッツ", "ナナツ", "ヤッツ", "ココノツ", "トオ")

_EN = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen").split()
_EN_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")


def _four_ko(n: int) -> str:
    out = ""
    for unit, name in ((1000, "천"), (100, "백"), (10, "십")):
        d = n // unit % 10
        if d:
            out += ("" if d == 1 else _KO[d]) + name
    return out + (_KO[n % 10] if n % 10 else "")


def korean(n: int) -> str:
    if n == 0:
        return "영"
    out = ""
    for unit, name in ((10 ** 8, "억"), (10 ** 4, "만"), (1, "")):
        part = n // unit % 10 ** 4
        if part:
            out += ("" if part == 1 and name == "만" and not out else _four_ko(part)) + name
    return out


def korean_native(n: int, unit: bool = False) -> str:
    """1~99. unit: '개·번' 같은 단위 앞의 꼴 (스물네 번, 스무 살)."""
    if not 1 <= n <= 99:
        return ""
    if unit and n == 20:
        return "스무"
    return _KO_TENS[n // 10] + (_KO_ONES_UNIT if unit else _KO_ONES)[n % 10]


def _four_ja(n: int) -> str:
    t = n // 10 % 10
    return _JA_THOUSAND[n // 1000] + _JA_HUNDRED[n // 100 % 10] + (("" if t == 1 else _JA[t]) + "ジュウ" if t else "") + (_JA[n % 10] if n % 10 else "")


def japanese(n: int) -> str:
    if n == 0:
        return "ゼロ"
    out = ""
    for unit, name in ((10 ** 8, "オク"), (10 ** 4, "マン"), (1, "")):
        part = n // unit % 10 ** 4
        if part:
            out += _four_ja(part) + name
    return out


def english(n: int) -> str:
    if n < 20:
        return _EN[n]
    if n < 100:
        return _EN_TENS[n // 10] + (" " + _EN[n % 10] if n % 10 else "")
    for unit, name in ((10 ** 9, "billion"), (10 ** 6, "million"), (1000, "thousand"), (100, "hundred")):
        if n >= unit:
            rest = n % unit
            return english(n // unit) + " " + name + (" " + english(rest) if rest else "")
    return ""


def readings(digits: str) -> list[tuple[str, str, str]]:
    """[(언어, 읽는 법, 근거)]. 숫자만 들어 있을 때. 0으로 시작하거나 너무 크면 한 자리씩만."""
    if not digits.isascii() or not digits.isdigit():
        return []
    each_ko = "".join("공" if d == "0" else _KO[int(d)] for d in digits)
    each_ja = "".join(_JA[int(d)] for d in digits)
    each_en = " ".join("oh" if d == "0" and len(digits) > 1 else _EN[int(d)] for d in digits)
    n = int(digits)
    if digits != str(n) or n >= LIMIT:
        return [("ko", each_ko, "한 자리씩"), ("ja", each_ja, "한 자리씩"), ("en", each_en, "한 자리씩")]
    out = [("ko", korean(n), "한자어 수")]
    if 1 <= n <= 99:
        out += [("ko", korean_native(n), "고유어 수")] + ([("ko", korean_native(n, True), "고유어 수, 단위 앞")] if korean_native(n, True) != korean_native(n) else [])
    out.append(("ja", japanese(n), "한자어 수"))
    if 1 <= n <= 10:
        out.append(("ja", _JA_NATIVE[n], "고유어 수"))
    out.append(("en", english(n), "기수"))
    if len(digits) > 1:
        out += [("ko", each_ko, "한 자리씩"), ("ja", each_ja, "한 자리씩"), ("en", each_en, "한 자리씩")]
    return out
