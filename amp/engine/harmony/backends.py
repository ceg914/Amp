"""화음 구간 분석 백엔드 목록 (v0.7.4). Qt·torch 비의존.

기능을 나눠 적는다. 프레임마다 여러 음높이만 주는 모델을 '성부를 따라가는 모델'로 다루지 않기 위해서다.
usable은 바로 쓸 수 있는 내장 방식이다. needs_model은 사용자가 받아 둔 모델 파일이 있어야 하므로, 폴더와 PyTorch를 확인한 뒤에만 고를 수 있다 (v0.7.4.4).
"""

from __future__ import annotations

from dataclasses import dataclass

FEATURE_LABELS = {
    "multi_f0": "프레임별 다중 피치",
    "voice_slots": "모델이 주는 성부 슬롯",
    "tracking": "성부 추적 (SONATLAS 규칙)",
    "activity": "성부 활동 구간",
    "confidence": "모델이 주는 성부별 신뢰도",
    "variable_voices": "성부 수 자동 추정",
}
USABLE, NEEDS_MODEL = "usable", "needs_model"
STATE_LABELS = {USABLE: "사용 가능", NEEDS_MODEL: "모델 연결 필요"}
SETTING_NAMES = ("expected_voices", "auto_count", "max_voices", "sensitivity", "strength", "device")


@dataclass(frozen=True)
class Backend:
    backend_id: str
    name: str
    version: str
    features: tuple[str, ...]
    settings: tuple[str, ...] = ()  # 바꿀 수 있는 설정. 나머지는 화면에서 끄고 이유를 보여 준다
    max_voices: int = 4
    devices: tuple[str, ...] = ("cpu",)
    state: str = USABLE
    experimental: bool = True
    code_license: str = ""
    weights_license: str = ""
    note: str = ""

    @property
    def usable(self) -> bool:
        """모델 파일 없이 바로 쓸 수 있는가."""
        return self.state == USABLE

    def ready(self, models=()) -> bool:
        """지금 실행할 수 있는가. models는 폴더와 패키지까지 확인된 모델의 id."""
        return self.usable or self.backend_id in models

    def has(self, feature: str) -> bool:
        return feature in self.features

    def why_disabled(self, setting: str) -> str:
        """이 백엔드에서 못 바꾸는 설정의 이유. 바꿀 수 있으면 ''."""
        if setting in self.settings:
            return ""
        return {
            "expected_voices": "이 백엔드는 예상 성부 수를 받지 않습니다.",
            "auto_count": "이 백엔드는 성부 수를 스스로 정하지 않습니다.",
            "max_voices": "이 백엔드는 최대 성부 수가 정해져 있습니다.",
            "sensitivity": "이 백엔드에는 민감도 설정이 없습니다.",
            "strength": "이 백엔드에는 추적 강도 설정이 없습니다.",
            "device": "이 백엔드는 CPU에서만 계산합니다 (GPU 메모리를 쓰지 않습니다).",
        }.get(setting, "이 백엔드에서 지원하지 않습니다.")


BACKENDS: dict[str, Backend] = {b.backend_id: b for b in (
    Backend("harmonic_v2", "배음 합 + 구간 전체 연결 (v0.7.4)", "2",
            ("multi_f0", "tracking", "activity", "variable_voices"),
            ("expected_voices", "auto_count", "max_voices", "sensitivity", "strength"), max_voices=5,
            code_license="SONATLAS 내장",
            note="모델 파일이 필요 없습니다. 점수는 배음 크기로 만든 규칙 점수이며 확률이 아닙니다."),
    Backend("harmonic_v3", "배음 합 + 교차 경로 비교 (실험)", "3",
            ("multi_f0", "tracking", "activity", "variable_voices"),
            ("expected_voices", "auto_count", "max_voices", "sensitivity", "strength"), max_voices=5,
            code_license="SONATLAS 내장",
            note="찾는 음은 v0.7.4 방식과 같습니다. 두 성부가 만나는 자리에서 '그대로'와 '교환'을 비교해 성부만 다시 잇습니다. "
                 "합성 자료로 만든 실험 기능이며 실제 노래에서 확인하지 않았습니다."),
    Backend("harmonic_v1", "기존 다중 보컬 (v0.7.0)", "1", ("multi_f0", "tracking", "activity"),
            ("expected_voices", "max_voices"), max_voices=3, code_license="SONATLAS 내장",
            note="v0.7.0의 성부 추적을 그대로 씁니다. 비교용입니다."),
    Backend("m0tet", "M0TET (실험 · 가중치 비상업용)", "linear 93bb9b5", ("multi_f0", "voice_slots", "activity", "variable_voices"),
            ("expected_voices", "auto_count", "device"), max_voices=5, devices=("cpu", "cuda"), state=NEEDS_MODEL, code_license="MIT",
            weights_license="CC BY-NC 4.0 (비상업)",
            note="받아 둔 linear 가중치와 PyTorch가 있어야 합니다. 반주 없는 노래로 학습한 모델이라 반주나 긴 울림이 있으면 덜 맞을 수 있습니다. "
                 "30초마다 끊어 음색으로 성부를 잇습니다. 음표의 점수는 모델이 낸 유성 확률이며 음높이가 맞을 확률이 아닙니다. "
                 "성부 번호는 실제 가수나 원래 파트를 뜻하지 않습니다."),
)}
DEFAULT = "harmonic_v2"


def get(backend_id: str) -> Backend:
    b = BACKENDS.get(backend_id)
    if b is None:
        raise ValueError(f"모르는 화음 분석 방식입니다: {backend_id}")
    return b


def usable() -> list[Backend]:
    return [b for b in BACKENDS.values() if b.usable]
