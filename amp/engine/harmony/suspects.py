"""소리가 있다고 본 슬롯이 진짜 성부가 아닐 수 있는 이유 (v0.7.5.1). Qt·PyTorch 비의존.

알려 주기만 한다. 슬롯을 지우거나 숨기거나 음표를 바꾸지 않는다. 짧거나 약한 화음도 똑같이 보이므로 이 표시만으로 가짜라고 정할 수 없다."""

from __future__ import annotations

import math

import numpy as np

SHARE, NEAR_CENTS = 0.7, 50.0  # 소리 낸 시간의 이만큼이 다른 슬롯과 같은 관계일 때
LOWER_DB, WEAK_DB = 6.0, 20.0
BRIEF_S, BRIEF_SHARE = 1.0, 0.05


def find(slots: list[dict], result, duration: float) -> dict[int, list[str]]:
    """{슬롯: 이유들}. slots: 분리 기록의 슬롯(rms_db, voiced_s, sounding), result: 분리에 쓴 F0 결과."""
    of = {x["slot"]: x["voice_id"] for x in result.meta.get("slots") or () if x.get("voice_id")} if result is not None else {}
    f0 = {v.voice_id: np.asarray(v.f0_hz, np.float64) for v in result.voices} if result is not None else {}
    on = [x for x in slots if x["sounding"] and x["peak"] > 0 and x["voiced_s"] > 0]
    level = {x["slot"]: x["rms_db"] + 10 * math.log10(max(duration, 1e-3) / x["voiced_s"]) for x in on}  # 소리 낸 동안의 크기
    out: dict[int, list[str]] = {}
    for x in on:
        k, why = x["slot"], []
        a = f0.get(of.get(k, ""))
        for y in on:
            b, less = f0.get(of.get(y["slot"], "")), level[y["slot"]] - level[k]
            if y is x or a is None or b is None or less < LOWER_DB:
                continue
            voiced = np.isfinite(a)
            with np.errstate(invalid="ignore", divide="ignore"):
                d = 1200 * np.log2(a / b)
            for n, name in ((0, "같은 음"), (1, "한 옥타브 위"), (-1, "한 옥타브 아래"), (2, "두 옥타브 위"), (-2, "두 옥타브 아래")):
                share = float((np.abs(d[voiced] - 1200 * n) <= NEAR_CENTS).mean()) if voiced.any() else 0.0
                if share >= SHARE:
                    why.append(f"소리 낸 시간의 {share * 100:.0f}%가 슬롯 {y['slot'] + 1}의 {name}이고 {less:.0f}dB 작습니다. 누설이나 배음일 수도, 약한 화음일 수도 있습니다")
        top = max(level.values())
        if top - level[k] >= WEAK_DB:
            why.append(f"가장 큰 슬롯보다 {top - level[k]:.0f}dB 작습니다")
        if x["voiced_s"] < BRIEF_S or x["voiced_s"] < BRIEF_SHARE * duration:
            why.append(f"소리 낸 시간이 {x['voiced_s']:.1f}초뿐입니다")
        if why:
            out[k] = why
    return out
