"""오류의 까닭 옆에 지금 할 수 있는 일을 하나 붙인다 (v0.9.0). 표에 없으면 붙이지 않는다. 짐작으로 권하지 않는다."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Remedy:
    pattern: str  # 제목과 내용에서 찾는 말
    text: str
    button: str
    action: str  # 메인 창의 QAction 이름. 지금 쓸 수 없으면 단추 없이 글만 보인다


RULES = (
    Remedy(r"분리된 보컬이 없습니다", "보컬을 분리하면 이 일을 이어서 할 수 있습니다. 반주 없는 음원이면 '분석 설정 > 보컬 분리'에서 '분리 안 함'을 고르세요.", "보컬 분석 실행", "act_analyze"),
    Remedy(r"피치 분석 결과가 없습니다", "보컬 분석을 한 번 하면 음표를 다시 찾을 수 있습니다.", "보컬 분석 실행", "act_analyze"),
    Remedy(r"No space left|디스크.*(부족|가득)|공간이 (없|부족)", "디스크에 자리를 만든 뒤 다시 저장하세요. 다른 드라이브에 저장해도 됩니다. 앱을 닫지 않으면 지금 작업은 그대로 있습니다.", "다른 이름으로 저장…", "act_save_as"),
    Remedy(r"저장하지 못했습니다|Permission denied|권한|읽기 전용", "쓸 수 있는 폴더에 따로 저장하면 지금 작업을 지킬 수 있습니다. 앱을 닫지 않으면 지금 작업은 그대로 있습니다.", "다른 이름으로 저장…", "act_save_as"),
    Remedy(r"원본.*(찾을 수 없|연결하지 못)|분석할 오디오가 없습니다", "음표와 가사는 그대로입니다. 옮긴 음원을 다시 찾아 주세요.", "원본 다시 연결…", "act_relink"),
    Remedy(r"폴더가 없습니다|프로젝트 폴더가 아닙니다", "프로젝트 폴더를 옮겼거나 이름을 바꿨을 수 있습니다. 옮긴 곳의 project.json을 고르세요.", "프로젝트 열기…", "act_open_project"),
    Remedy(r"프로젝트와 오디오를 먼저 여세요|열린 프로젝트가 없습니다", "노래를 먼저 열어야 합니다.", "음원 열기…", "act_new"),
    Remedy(r"out of memory|GPU 메모리", "다른 프로그램을 닫고 다시 하거나, '분석 설정 > 고급 설정 > 처리 장치'에서 CPU를 고르세요.", "GPU·장치 확인", "act_probe"),
)


def find(title: str, message: str) -> Remedy | None:
    text = f"{title}\n{message}"
    return next((r for r in RULES if re.search(r.pattern, text, re.IGNORECASE)), None)
