"""애플리케이션 시작: 로깅, 전역 예외 처리, 메인 창 생성."""

from __future__ import annotations

import logging
import logging.handlers
import os
import sys
import traceback

from PySide6.QtCore import QStandardPaths, QTimer
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication, QMessageBox

from amp import APP_DISPLAY_NAME, APP_NAME, ORGANIZATION, VERSION_LABEL
from amp.core.privacy import LogFormatter

log = logging.getLogger("amp")

# 작업 표시줄에서 python.exe가 아니라 SONATLAS로 묶이게 한다. installer/launcher.c의 APP_ID와 같아야 한다.
APP_USER_MODEL_ID = "SONATLAS.SONATLAS"
ICON_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "theme", "icons", "sonatlas.ico")


def set_app_user_model_id() -> None:
    if sys.platform != "win32":
        return
    import ctypes

    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(ctypes.c_wchar_p(APP_USER_MODEL_ID))
    except (AttributeError, OSError):  # 아이콘 묶음만 달라질 뿐 실행에는 지장이 없다
        log.warning("작업 표시줄 ID를 정하지 못했습니다.", exc_info=True)


def setup_logging() -> str:
    base = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation)
    log_dir = os.path.join(base or os.path.expanduser("~/.sonatlas"), "logs")
    os.makedirs(log_dir, exist_ok=True)
    path = os.path.join(log_dir, "amp.log")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    fmt = LogFormatter("%(asctime)s %(levelname)s %(name)s: %(message)s")  # v0.8.6 가사와 사용자 폴더 이름을 거른다
    file_handler = logging.handlers.RotatingFileHandler(path, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
    file_handler.setFormatter(fmt)
    root.addHandler(file_handler)
    stream = logging.StreamHandler()
    stream.setFormatter(fmt)
    root.addHandler(stream)
    return path


def install_excepthook(log_path: str) -> None:
    """UI 슬롯에서 난 예외가 조용히 사라지지 않도록 대화상자로 보여 준다."""

    def hook(exc_type, exc, tb):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc, tb)
            return
        details = "".join(traceback.format_exception(exc_type, exc, tb))
        log.error("처리되지 않은 예외\n%s", details)
        app = QApplication.instance()
        if app is not None:
            box = QMessageBox(QMessageBox.Icon.Critical, "오류", f"예상하지 못한 오류가 발생했습니다.\n{exc}\n\n로그: {log_path}")
            box.setDetailedText(details)
            box.exec()

    sys.excepthook = hook


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv if argv is None else argv
    QApplication.setOrganizationName(ORGANIZATION)
    QApplication.setApplicationName(APP_NAME)
    QApplication.setApplicationDisplayName(APP_DISPLAY_NAME)
    QApplication.setApplicationVersion(VERSION_LABEL)
    set_app_user_model_id()
    app = QApplication(argv)
    app.setWindowIcon(QIcon(ICON_PATH))

    from amp.app.main_window import MainWindow
    from amp.app.theme import apply_theme

    log_path = setup_logging()
    install_excepthook(log_path)
    apply_theme(app)
    log.info("%s %s 시작", APP_NAME, VERSION_LABEL)

    window = MainWindow()
    window.show()
    QTimer.singleShot(0, window.check_recovery)
    if len(argv) > 1:
        path = argv[1]
        if path.lower().endswith((".ampproj", ".json")) or os.path.isdir(path):
            QTimer.singleShot(0, lambda: window.open_project(path))
        else:
            QTimer.singleShot(0, lambda: window.create_project_from_audio(path))
    return app.exec()
