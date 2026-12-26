"""화음 분석 결과를 읽을 때 주의할 점 (v0.7.4.1). Qt 비의존. 화면·검토 목록·내보내기가 같은 판단과 같은 문장을 쓴다.

여기서는 이미 나온 결과를 보고 알려 주기만 한다. 음표를 더하거나 복제하지 않고, 성부 추적 계산도 바꾸지 않는다.
"""

from __future__ import annotations

ORIGINAL = "original"  # PitchInput.kind: 분리하지 않은 원본

LIMITS = ("같은 음을 계속 함께 부르면 성부 수를 알 수 없어 한 성부로 나옵니다. 두 성부가 엇갈리면 그 뒤로 서로 바뀔 수 있고, "
          "한 옥타브 떨어진 성부는 배음으로 보고 빠뜨릴 수 있습니다.")
MODEL_LIMITS = ("M0TET은 반주 없는 5성부 이하의 노래로 학습한 모델입니다. 반주, 긴 울림, 여섯 이상의 성부가 있으면 덜 맞을 수 있습니다. "
                "30초마다 끊어 음색으로 이으므로 음색이 비슷한 성부는 그 자리에서 서로 바뀔 수 있습니다.")
ONE_VOICE = "성부가 1개로 나왔지만 한 사람이 불렀다는 뜻은 아닙니다. 여러 명이 같은 음을 불러도 한 성부로 나옵니다."
NO_VOCALS = ("분리한 보컬이 없어 원본 음원으로 분석하게 됩니다. 반주 음이 성부로 잡힐 수 있습니다. "
             "보컬 분리는 자동으로 하지 않습니다. 먼저 분리하려면 '보컬 분석 실행'을 하세요.")
FROM_ORIGINAL = "분리하지 않은 원본 음원으로 분석한 결과입니다. 반주 음이 성부에 섞였을 수 있습니다."


def used_original(result) -> bool:
    return (result.meta.get("input") or {}).get("kind") == ORIGINAL


def shortfall(result) -> tuple[int, int] | None:
    """(지정한 성부 수, 찾은 성부 수). 지정하지 않았거나 모자라지 않으면 None. 0개면 결과를 쓰지 않으므로 None."""
    want, got = result.settings.expected_voices, len(result.voices)
    return (want, got) if want is not None and 0 < got < want else None


def shortfall_text(want: int, got: int) -> str:
    return f"성부 {want}개를 지정했지만 {got}개만 찾음. 같은 음이나 옥타브로 부른 성부가 빠졌을 수 있습니다"


def of_result(result) -> list[str]:
    out = []
    if used_original(result):
        out.append(FROM_ORIGINAL)
    s = shortfall(result)
    if s is not None:
        out.append(shortfall_text(*s) + ".")
    if len(result.voices) == 1:
        out.append(ONE_VOICE)
    if (result.links or {}).get("failed"):
        out.append(f"성부 연결 검사를 끝내지 못했습니다 ({result.links['failed']}). 뒤바뀐 곳이 없다는 뜻이 아닙니다.")
    return out


def used_results(region) -> list:
    """작업본의 바탕이 된 자동 결과와, 일부를 다시 분석해 받아들인 결과."""
    ids = {rid for v in region.voices for rid, _vid in v.sources} | {region.active_result}
    return [r for r in (*region.results, *region.takes) if r.result_id in ids]


def region_items(region) -> list[dict]:
    """구간 검토 항목. 저장하지 않고 결과에서 바로 만든다 (0.7.4에서 만든 구간에도 나온다). 모양은 RegionResult.items와 같다."""
    out, seen = [], set()
    for r in used_results(region):
        s = shortfall(r)
        if s is None or (r.start, r.end) in seen:
            continue
        seen.add((r.start, r.end))
        out.append({"kind": "count_short", "start": r.start, "end": r.end, "voice_ids": [], "text": shortfall_text(*s), "wanted": s[0]})
    return out
