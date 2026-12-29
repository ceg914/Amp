"""인식한 줄이 실제로 부른 가사인지 근거를 모아 정한다 (v0.7.6.1). Qt·모델 비의존.

자막에 흔한 말이라는 까닭만으로 버리지 않는다. 실제 가사가 그 말과 같을 수 있고, 후렴은 같은 말이 되풀이된다.
- 강한 근거는 하나로도 처음 선택에서 뺀다: 소리의 근거(무음·숨·잔향·허밍·누설), 깨진 글자, 낮은 인식 확신·단어 확률·정렬 점수
- 자막 문구는 처음에 고르지 않는다. 다만 인식 모델과 상관없는 정렬 모델이 그 자리에서 그 글자를 찾았고, 시각이 맞고, 앞뒤에 받아쓰지 못한 소리가 없으면 고른다
- 되풀이는 하나만으로는 알리기만 한다
빼는 것은 '처음에 고르지 않는다'는 뜻이다. 원문은 초안에 그대로 있고 사용자가 고를 수 있다. 깨진 글자를 추측해 고치지 않는다.
문턱은 개발 자료로 정했다 (docs/eval_v080/false_lyrics.md)."""

from __future__ import annotations

from dataclasses import dataclass

from amp.engine.harmony import voice_evidence as VE
from amp.lyrics import review

BROKEN, PHRASE, REPEAT, WEAK, BLIND = "broken", "phrase", "repeat", "weak", "blind"
BAD = "\ufffd"
WORD_MIN = 0.50  # 단어 확률의 평균. v0.7.6의 값 그대로
FIT_MIN = 0.12  # 정렬 점수의 평균. v0.7.6의 값 그대로. 단어 확률이 높으면 봐주는 규칙은 재 보고 버렸다 (맞는 줄 하나에 틀린 줄 열 개 넘게 딸려 왔다)
WORD_FAIR = 0.62  # 자막 문구를 고르려면 단어 확률이 이만큼은 되어야 한다
PHRASE_FIT = 0.30  # 자막 문구를 고르려면 정렬 점수가 이만큼은 되어야 한다
PHRASE_SYL = 4  # 이보다 짧은 문구("아멘")는 우연히 맞을 수 있어 고르지 않는다
LEFT_S = 1.0  # 문구의 앞뒤에 받아쓰지 못한 소리가 이만큼 이어지면
NEAR_S = 0.6


@dataclass(frozen=True)
class Line:
    """초안의 한 줄과 모델 둘이 낸 값. word: 단어 확률의 평균, fit: 정렬 점수의 평균 (없으면 None)."""

    start: float
    end: float
    text: str
    word: float | None
    fit: float | None
    syllables: int
    hand: bool = False  # 시각을 모두 사용자가 정했다


def broken(text: str) -> bool:
    """글자로 바꾸지 못한 바이트(U+FFFD)나 짝 없는 대용 문자가 있는가."""
    return any(c == BAD or 0xD800 <= ord(c) <= 0xDFFF for c in text)


def from_model(start: float, end: float, text: str, review_reasons) -> list[dict]:
    """인식 모델이 낸 값에서 나온 까닭."""
    out = []
    for w in review_reasons:
        if w == review.R_NO_VOCAL:  # 성부에서는 파형으로 따로 본다
            continue
        kind = PHRASE if w == review.R_PHRASE else REPEAT if w in (review.R_REPETITIVE, review.R_REPEATED_LINE) else "model"
        why = "영상 자막에 자주 나오는 말과 같습니다. 실제 가사일 수도 있습니다" if kind == PHRASE else w
        out.append({"kind": kind, "level": VE.HOLD if w in (review.R_LOW_CONF, review.R_PHRASE) else VE.CHECK, "start": start, "end": end, "text": text, "why": why})
    if broken(text):
        out.append({"kind": BROKEN, "level": VE.HOLD, "start": start, "end": end, "text": text, "why": "깨진 글자(\ufffd)가 있습니다. 원래 글자를 알 수 없어 고치지 않았습니다. 들어 보고 직접 입력하세요"})
    return out


def scores(start: float, end: float, text: str, word: float | None, fit: float | None, hand: bool = False) -> list[dict]:
    """단어 확률과 정렬 점수에서 나온 까닭. hand: 사용자가 시각을 정한 줄이라 모델의 값이 없는 것이 당연하다."""
    row = lambda level, why: {"kind": WEAK, "level": level, "start": start, "end": end, "text": text, "why": why}  # noqa: E731
    out = []
    if word is not None and word < WORD_MIN:
        out.append(row(VE.HOLD, f"단어 확률이 평균 {word:.2f}로 낮습니다"))
    if fit is not None and fit < FIT_MIN:
        out.append(row(VE.HOLD, f"정렬 모델이 이 소리에서 이 글자를 거의 찾지 못했습니다 (점수 평균 {fit:.2f})"))
    if word is None and fit is None and text.strip() and not hand:  # v0.8.1: 값이 없는 것은 높은 것이 아니다
        out.append({**row(VE.HOLD, "얼마나 확실한지 알려 주는 값이 하나도 없습니다 (단어 확률·정렬 점수). 확실한 것으로 보지 않습니다"), "kind": BLIND})
    return out


def settle(reasons: list[dict], lines: list[Line]) -> list[dict]:
    """줄마다 근거를 모은다. 까닭을 지우지 않고, 뺐거나 고르기로 했으면 무엇 때문인지 적는다."""
    missed = [(r["start"], r["end"]) for r in reasons if r["kind"] == "missed"]
    out = list(reasons)
    for ln in lines:
        own = [k for k, r in enumerate(out) if r.get("text") and _in(r, ln)]
        kinds = {out[k]["kind"] for k in own}
        left = sum(min(y, ln.start) - max(x, ln.start - 3.0) for x, y in missed if x < ln.start and y > ln.start - NEAR_S) + sum(min(y, ln.end + 3.0) - max(x, ln.end) for x, y in missed if y > ln.end and x < ln.end + NEAR_S)
        if PHRASE in kinds:
            against = []
            if ln.fit is None or ln.fit < PHRASE_FIT:
                against.append("정렬 모델이 확인하지 못함" if ln.fit is None else f"정렬 점수 {ln.fit:.2f}")
            if ln.word is None or ln.word < WORD_FAIR:
                against.append("단어 확률을 모름" if ln.word is None else f"단어 확률 {ln.word:.2f}")
            if ln.syllables < PHRASE_SYL:
                against.append(f"{ln.syllables}음절로 짧음")
            if "disagree" in kinds:
                against.append("인식과 정렬의 시각이 다름")
            if left >= LEFT_S:
                against.append(f"앞뒤에 받아쓰지 못한 소리 {left:.1f}초")
            for k in own:
                if out[k]["kind"] == PHRASE:
                    more = "부르지 않은 말로 보고 처음에 고르지 않았습니다: " + ", ".join(against) if against else "정렬 모델도 이 자리에서 같은 글자를 찾아 처음에 고릅니다"
                    out[k] = {**out[k], "level": VE.HOLD if against else VE.CHECK, "why": f"{out[k]['why']}. {more}"}
    return out


def _in(r: dict, ln: Line) -> bool:
    """까닭이 이 줄의 것인가. 단어 하나에 붙은 까닭(시각 어긋남)도 그 줄로 모은다."""
    mid = (r["start"] + r["end"]) / 2
    return r["text"] == ln.text and abs(r["start"] - ln.start) < 0.01 or r["kind"] == "disagree" and ln.start - 0.5 <= mid <= ln.end + 0.5 and r["text"].strip() in ln.text
