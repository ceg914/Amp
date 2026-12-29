"""정렬이 크게 어긋났을 자리를 짚는다 (v0.7.6.1). Qt·모델 비의존. 시각을 고치지 않고 '확인 필요' 구간만 만든다.

근거는 여섯 가지다. 정답 시각은 쓰지 않는다 (평가할 때만 쓴다).
- 다른 자리에서 시작할 확률: 정렬 모델의 글자 확률로 가능한 모든 놓는 방법을 더해 잰다 (``ctc.cross_check`` 의 near)
- 1초 넘게 떨어진 다른 자리가 똑같이 그럴듯함 (rival. v0.8.5)
- 줄 하나만 따로 다시 맞춘 시각과의 차이 (line)
- 조건을 조금 바꿔 전체를 다시 놓은 시각과의 차이 (cool, star. v0.8.1): 옳은 자리는 잘 움직이지 않는다
- 음절 안의 무음과 이웃 음절과의 간격: 소리가 끊긴 뒤에야 다음 음절이 나오거나 두 음절이 거의 같은 때에 붙었다
- 분리 파형의 유성 구간·음표와의 차이: 소리도 음표도 없는 자리에 놓였다

near, line, cool·star는 v0.8.1부터 하나의 점수로 묶는다 (``score``). 계수는 개발 자료 1,712음절에서, 문턱은 새 곡 42조각(N-dev)에서 정했고 공개 회귀 자료에서 그대로 확인했다 (docs/eval_v085/warnings.md).

읽을 소리가 없거나 근거를 얻지 못한 음절은 '괜찮음'이 아니라 '미확정'이다. 문턱은 개발 자료로 정했다 (docs/eval_v080/align_risk.md)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from amp.engine.harmony import voice_evidence as VE

RISK, UNSURE = "align_risk", "align_unknown"
VERSION = 2
NEAR_MIN = 0.55  # 고른 시작 ±0.15초 안에서 시작할 확률이 이보다 낮으면 까닭에 적는다
LINE_S = 0.25  # 줄만 따로 맞추거나 조건을 바꾼 시작이 이만큼 다르면 까닭에 적는다
WEIGHTS = {"near": 1.792, "line": 0.333, "cool": 1.197, "star": 1.012}  # 개발 자료에서 맞춘 로지스틱 회귀
BIAS = -0.939
SCORED = False  # 아래의 점수로 짚는가. 끄면 v0.8.0의 규칙(NEAR_MIN, LINE_S)만 쓴다. 봉인한 새 노래에서 탐지가 늘지 않아(46 → 49/221) 껐다 (docs/eval_v085/warnings.md)
LEVEL = 1.0  # 점수가 이보다 높으면 위험. 맞는 음절의 5% 안에 들게 검증 자료(N-dev)에서 정했다
HALF = 0.3  # 이 근처에서 시작할 확률이 이보다 낮으면 다른 근거가 없어도 위험
TWIN = 0.9  # 1초 넘게 떨어진 다른 한 자리의 확률이 고른 자리의 이만큼이면 둘 가운데 하나를 찍은 것이다
STILL_S = 0.1  # 이만큼 움직인 것은 같은 자리로 본다
FAR_S = 3.0  # 차이는 여기까지만 센다. 다시 찾지 못한 것도 이만큼으로 본다
SOFT_NEAR = 0.65  # 아래의 약한 근거는 확률도 이보다 낮을 때만 본다
HOLE_S = 0.35  # 줄 안에서 음절이 시작한 뒤 다음 음절 전까지의 무음
CRAMP_S = 0.05  # 다음 음절까지의 간격
JOIN = 1  # 위험한 음절 사이에 이만큼 이하의 음절이 끼면 한 구간으로 잇는다
STABLE = 0.9  # 다시 들을 때 고정점으로 쓸 만큼 확실한 시작 (v0.7.7)
BETTER = 0.8  # 다시 들은 결과의 평균이 이보다 높고 앞의 것보다 올랐을 때만 바꾼다. S-dev·R 개발·V-dev에서 골랐다 (docs/eval_v080/align_risk.md)


@dataclass(frozen=True)
class Syl:
    """정렬한 음절 하나 (원곡 시각)."""

    id: str
    text: str
    line: int
    start: float
    end: float
    source: str = "model"  # estimated면 읽을 소리가 없어 이웃 사이에서 정한 값이다


def score(c: dict, start: float, to_song) -> float:
    """LEVEL보다 크면 크게 어긋났을 만하다. 확률로 읽으면 안 된다 (개발 자료의 비율로 맞춘 값이다)."""
    size = lambda x: math.log1p(min(FAR_S, max(0.0, x - STILL_S)) / 0.1)  # noqa: E731
    line = abs(to_song(c["line"]) - start) if c.get("line") is not None else 0.0
    moved = {k: abs(to_song(c[k]) - start) if c.get(k) is not None else FAR_S for k in ("cool", "star")}
    return BIAS + WEIGHTS["near"] * (1.0 - c["near"]) + WEIGHTS["line"] * size(line) + sum(WEIGHTS[k] * size(x) for k, x in moved.items())


def judge(rows: list[Syl], check: dict[str, dict], to_song, ev: VE.Evidence | None, notes: list[tuple[float, float]] = (), scored: bool | None = None) -> dict[str, tuple[str, list[str]]]:
    """음절 id → (RISK 또는 UNSURE, 근거들). 괜찮아 보이는 음절은 없다. scored를 주지 않으면 ``SCORED``를 따른다."""
    scored = SCORED if scored is None else scored
    out: dict[str, tuple[str, list[str]]] = {}
    rows = sorted(rows, key=lambda s: s.start)
    for j, s in enumerate(rows):
        c = check.get(s.id) or {}
        near, line = c.get("near"), c.get("line")
        if s.source != "model" or near is None:
            out[s.id] = (UNSURE, ["읽을 소리를 몰라 모델로 확인하지 못했습니다" if s.source != "model" else "이 음절은 다시 확인하지 못했습니다"])
            continue
        why, new = [], scored and ("cool" in c or "star" in c)  # 옛 초안에는 다시 놓아 본 시각이 없다. 그때는 v0.8.0의 규칙으로 읽는다
        twin = near < NEAR_MIN and c.get("rival", 0.0) >= TWIN * near  # 다른 한 자리도 똑같이 그럴듯하다
        bad = new and (near < HALF or twin or score(c, s.start, to_song) > LEVEL)
        if near < NEAR_MIN:
            why.append(f"정렬 모델로 보면 이 근처에서 시작할 가능성이 {100 * near:.0f}%입니다")
        if new and twin:
            why.append(f"1초 넘게 떨어진 다른 자리도 {100 * c['rival']:.0f}%로 비슷합니다")
        if line is not None and abs(to_song(line) - s.start) > LINE_S:
            why.append(f"이 줄만 따로 맞추면 {to_song(line):.2f}초입니다 ({to_song(line) - s.start:+.2f}초)")
        move = max((abs(to_song(c[k]) - s.start) for k in ("cool", "star") if c.get(k) is not None), default=0.0)
        if new and move > LINE_S:
            why.append(f"정렬 조건을 조금 바꾸면 {move:.2f}초 옮겨 갑니다")
        if new and not bad:
            why = []
        elif new and not why:
            why.append("여러 근거를 합치면 어긋났을 가능성이 큽니다")
        if near < SOFT_NEAR:
            nxt = rows[j + 1] if j + 1 < len(rows) and rows[j + 1].line == s.line else None
            if nxt is not None and nxt.start - s.start < CRAMP_S:
                why.append(f"다음 음절과 {1000 * (nxt.start - s.start):.0f}ms 간격으로 붙어 있습니다")
            if ev is not None and nxt is not None:
                quiet = float((~ev.sound[ev.idx(s.start, nxt.start)]).sum()) / VE.FR
                if quiet > HOLE_S:
                    why.append(f"다음 음절 전까지 {quiet:.1f}초 동안 소리가 끊깁니다")
            if ev is not None and not ev.sound[ev.idx(s.start, min(s.end, s.start + 0.2))].any():
                why.append("시작하는 자리에 소리가 없습니다")
            if notes and all(b <= s.start or a >= s.end for a, b in notes):
                why.append("이 자리에 음표가 없습니다")
        if why:
            out[s.id] = (RISK, why)
    return out


def ranges(rows: list[Syl], got: dict[str, tuple[str, list[str]]]) -> list[dict]:
    """위험한 음절을 줄 안에서 이어 구간으로. 초안의 까닭 목록에 그대로 넣는다."""
    out: list[dict] = []
    rows = sorted(rows, key=lambda s: s.start)
    for kind, level in ((RISK, VE.HOLD), (UNSURE, VE.CHECK)):
        at = [j for j, s in enumerate(rows) if got.get(s.id, ("",))[0] == kind]
        groups: list[list[int]] = []
        for j in at:
            if groups and rows[j].line == rows[groups[-1][-1]].line and j - groups[-1][-1] - 1 <= (JOIN if kind == RISK else 0):
                groups[-1] += range(groups[-1][-1] + 1, j + 1)
            else:
                groups.append([j])
        for g in groups:
            text = "".join(rows[j].text for j in g)
            why = list(dict.fromkeys(w for j in g for w in got.get(rows[j].id, ("", []))[1]))
            head = "확인 필요: 시각이 크게 어긋났을 수 있습니다" if kind == RISK else "미확정: 시각이 맞는지 판단할 근거가 모자랍니다"
            out.append({"kind": kind, "level": level, "start": rows[g[0]].start, "end": max(rows[j].end for j in g), "text": text, "ids": [rows[j].id for j in g],
                        "why": head + "\n" + "\n".join("· " + w for w in why[:4])})
    return sorted(out, key=lambda r: r["start"])


def suspects(rows: list[Syl], got: dict[str, tuple[str, list[str]]], check: dict[str, dict], held=frozenset()) -> list[tuple[int, int]]:
    """다시 들을 묶음 [(첫 순번, 끝 순번(미포함))]. 위험한 음절에서 앞뒤로, 확실한 음절이나 사용자가 정한 음절(held)을 만날 때까지 넓힌다 (v0.7.7)."""
    sure = [s.id in held or got.get(s.id, ("",))[0] != RISK and s.source == "model" and (check.get(s.id) or {}).get("near", 0.0) >= STABLE for s in rows]
    out: list[tuple[int, int]] = []
    j = 0
    while j < len(rows):
        if rows[j].id in held or got.get(rows[j].id, ("",))[0] != RISK:
            j += 1
            continue
        a = b = j
        while a > 0 and not sure[a - 1]:
            a -= 1
        while b + 1 < len(rows) and not sure[b + 1]:
            b += 1
        out.append((a, b + 1))
        j = b + 1
    return out


def improved(ids: list[str], old: dict[str, dict], new: dict[str, dict], found) -> bool:
    """다시 들은 묶음을 쓸 것인가. 하나라도 못 찾았으면 쓰지 않는다."""
    if any(i not in found for i in ids):
        return False
    mean = lambda c: sum((c.get(i) or {}).get("near") or 0.0 for i in ids) / len(ids)  # noqa: E731
    return mean(new) >= max(BETTER, mean(old) + 1e-6)
