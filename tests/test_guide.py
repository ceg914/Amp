"""v0.9.0 T141: 상태마다 다음 할 일 하나. 화면 없이 규칙만 본다."""

import pytest

from amp.app import remedy
from amp.app.widgets.next_step import Facts, step

OPEN = dict(opened=True, audio=True)


@pytest.mark.parametrize("facts, first", [
    (Facts(**OPEN), "analyze"),
    (Facts(**OPEN, busy="보컬 분석"), "cancel"),
    (Facts(opened=True, original_ok=False, linked=True), "relink"),
    (Facts(opened=True, original_ok=False), "folder"),
    (Facts(**OPEN, analyzed=True), "settings"),
    (Facts(**OPEN, analyzed=True, notes=5), "lyrics"),
    (Facts(**OPEN, analyzed=True, notes=5, syllables=5, untimed=2), "align"),
    (Facts(**OPEN, analyzed=True, notes=5, syllables=5, checks=3), "review"),
    (Facts(**OPEN, analyzed=True, notes=5, syllables=5), "export"),
])
def test_t141_every_state_offers_one_next_action(facts, first):
    s = step(facts)
    assert s.buttons[0][1] == first and s.text.endswith((".", "요"))


def test_t141_no_project_means_the_start_page_guides_and_loading_only_waits():
    assert step(Facts()) is None
    assert step(Facts(opened=True)).buttons == ()


@pytest.mark.parametrize("title, message, action", [
    ("저장하지 못했습니다", "[Errno 28] No space left on device", "act_save_as"),
    ("저장하지 못했습니다", "[Errno 13] Permission denied: 'project.json'", "act_save_as"),
    ("프로젝트를 열 수 없습니다", "폴더가 없습니다: D:/노래", "act_open_project"),
    ("음표를 다시 검출할 수 없습니다", "피치 분석 결과가 없습니다. 먼저 보컬 분석을 실행하세요.", "act_analyze"),
    ("보컬 분석 실패", "CUDA out of memory. Tried to allocate 1.2 GiB", "act_probe"),
])
def test_errors_get_a_recovery_action(title, message, action):
    assert remedy.find(title, message).action == action


def test_t143_text_and_input_contrast():
    """WCAG 2.1: 글자 4.5:1, 끈 글자와 입력 칸 테두리 3:1."""
    from amp.app.theme import tokens as T

    def light(c):
        v = [int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        v = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in v]
        return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]

    def ratio(a, b):
        hi, lo = sorted((light(a), light(b)), reverse=True)
        return (hi + 0.05) / (lo + 0.05)

    for bg in (T.BG_PRIMARY, T.BG_PANEL, T.BG_RAISED):
        for fg in (T.TEXT, T.TEXT_2, T.SUCCESS, T.WARNING, T.ERROR, T.ACCENT):
            assert ratio(fg, bg) >= 4.5, (fg, bg)
        assert ratio(T.DISABLED, bg) >= 3.0
    assert ratio(T.BORDER_INPUT, T.BG_PANEL) >= 3.0 and ratio(T.BG_PRIMARY, T.ACCENT) >= 4.5


def test_unknown_errors_get_no_guess():
    assert remedy.find("내보내기 실패", "알 수 없는 오류") is None
