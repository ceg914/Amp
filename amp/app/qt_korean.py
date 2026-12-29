"""Qt가 만드는 단추와 메뉴의 한국어 (v0.9.0). 확인 창에 'OK', 'Show Details...'가 영어로 나오던 것을 바꾼다.

번역 파일을 싣지 않고 앱이 쓰는 말만 적는다. 표에 없는 말은 Qt의 원문 그대로 나온다."""

from __future__ import annotations

from PySide6.QtCore import QCoreApplication, QTranslator

WORDS = {
    "OK": "확인", "&OK": "확인", "Cancel": "취소", "&Cancel": "취소", "&Yes": "예(&Y)", "Yes": "예", "&No": "아니요(&N)", "No": "아니요", "Yes to &All": "모두 예(&A)", "N&o to All": "모두 아니요(&O)",
    "Save": "저장", "&Save": "저장(&S)", "Save All": "모두 저장", "Discard": "저장 안 함", "Don't Save": "저장 안 함", "Close without Saving": "저장 안 함", "Close": "닫기", "&Close": "닫기(&C)", "Open": "열기",
    "Apply": "적용", "Reset": "되돌리기", "Restore Defaults": "처음 값으로", "Retry": "다시 시도", "Ignore": "무시", "Abort": "그만두기", "Help": "도움말",
    "Show Details...": "자세히…", "Hide Details...": "자세히 접기", "&Undo": "실행 취소(&U)", "&Redo": "다시 실행(&R)", "Cu&t": "잘라내기(&T)", "&Copy": "복사(&C)", "&Paste": "붙여넣기(&P)", "Delete": "지우기",
    "Select All": "모두 고르기", "Copy &Link Location": "링크 주소 복사(&L)", "&Step up": "늘리기(&S)", "Step &down": "줄이기(&D)", "Go Back": "뒤로", "Go Forward": "앞으로",
}


class Korean(QTranslator):
    def translate(self, _context, source, _disambiguation=None, _n=-1):  # noqa: D102
        return WORDS.get(source)  # 없으면 None(빈 QString이 아니라 null)이어야 Qt가 원문을 쓴다. ""를 돌려주면 글자가 사라진다

    def isEmpty(self) -> bool:  # noqa: N802 - Qt가 정한 이름
        return False


_installed: Korean | None = None


def install() -> None:
    global _installed
    app = QCoreApplication.instance()
    if app is not None and _installed is None:
        _installed = Korean(app)
        app.installTranslator(_installed)
