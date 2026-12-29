"""모델을 받기 전에 묻는다 (v0.8.6).

v0.8.5까지 메인 보컬의 가사 인식·정렬과 Demucs 분리는 가중치가 없으면 묻지 않고 받았다(80MB~3GB). 이제 화음 성부와 같은 창에서 이름, 용량, 이용 조건을 보여 주고 고르게 한다.
작업 프로세스에도 '받지 말 것'을 함께 넘긴다. 여기서 놓친 길이 있어도 몰래 받지 않고 model_missing으로 멈춘다."""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QMessageBox

from amp.core.install_hints import launcher as install_launcher
from amp.core.install_hints import located as install_located

NC = "비상업적 이용만"


@dataclass(frozen=True)
class Need:
    key: str
    name: str
    size: str
    terms: str
    use: str

    def text(self) -> str:
        return f"{self.name} (약 {self.size}, {self.terms})"


DEMUCS = {"htdemucs": Need("htdemucs", "Demucs htdemucs", "84MB", "MIT", "보컬과 반주 나누기"),
          "htdemucs_6s": Need("htdemucs_6s", "Demucs htdemucs_6s", "55MB", "MIT", "기타·피아노까지 나누기")}
WHISPER = {"turbo": "1.6GB", "large-v3": "3GB", "medium": "1.5GB", "small": "465MB", "base": "145MB", "tiny": "75MB"}
MMS = Need("mms", "MMS 강제 정렬", "1.2GB", "CC BY-NC 4.0 비상업적 이용", "가사의 시각 맞추기")
MMS_NOTICE = "시간을 맞추는 모델(MMS_FA)은 CC BY-NC 4.0이라 비상업적 이용만 허용합니다. 직접 입력하고 손으로 맞추는 데에는 이 모델이 필요 없습니다."


def whisper_need(model: str) -> Need:
    name = "turbo" if model in ("auto", "") else model
    return Need("whisper", f"Whisper {name}", WHISPER.get(name, "1.6GB"), "MIT", "소리에서 가사 받아 적기")


def whisper_ready(model: str, files: list[str]) -> bool:
    """files: 받아 둔 .pt 이름 (확장자 없이). auto는 turbo나 large-v3 가운데 있는 것을 쓴다."""
    if model in ("auto", ""):
        return "large-v3-turbo" in files or "large-v3" in files
    return {"turbo": "large-v3-turbo"}.get(model, model) in files


def ask(parent, needs: list[Need], otherwise: str = "") -> bool:
    """받아도 되는지 묻는다. 처음 고른 단추는 '받지 않음'이다."""
    box = QMessageBox(QMessageBox.Icon.Question, "모델 받기", "이 작업에 필요한 모델이 이 컴퓨터에 없습니다.", parent=parent)
    text = "\n".join(f"• {n.text()}\n   {n.use}" for n in needs)
    if any(n.key == "mms" for n in needs):
        text += "\n\nMMS는 비상업적 이용만 허용합니다. 수익을 내는 작업에는 쓸 수 없습니다."
    text += "\n\n받아서 이어 할까요? 한 번만 받으면 됩니다. 노래와 가사는 밖으로 보내지 않습니다."
    if otherwise:
        text += f"\n\n받지 않으면: {otherwise}"
    box.setInformativeText(text)
    yes = box.addButton("받고 실행", QMessageBox.ButtonRole.AcceptRole)
    no = box.addButton("받지 않음", QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(no)
    box.setEscapeButton(no)
    box.exec()
    return box.clickedButton() is yes


def without_separation(window) -> str:
    """보컬 분리에 쓸 프로그램(PyTorch·Demucs)이 없을 때 할 일을 묻는다. "none" 분리 없이, "import" 파일 가져오기, "install" 설치, "" 그만둠.

    v0.8.5까지는 분석을 시작한 뒤에 영어 단추가 달린 오류 창만 떴다."""
    box = QMessageBox(QMessageBox.Icon.Information, "보컬 분리 기능이 없습니다", "이 컴퓨터에는 노래에서 보컬만 떼어 내는 기능이 설치돼 있지 않습니다.", parent=window)
    box.setInformativeText("반주가 없는 녹음이면 분리하지 않고 바로 분석하면 됩니다. 반주가 있는 노래를 분리하지 않고 분석하면 악기 소리가 음표로 섞입니다.\n\n"
                           "다른 프로그램으로 나눈 보컬 파일이 있으면 가져와 쓸 수 있습니다.\n"
                           f"설치하려면 {install_located('separation')}을 실행하세요. 수백 MB~수 GB를 받습니다.")
    keys = {box.addButton("분리 없이 분석", QMessageBox.ButtonRole.AcceptRole): "none", box.addButton("분리한 파일 가져오기…", QMessageBox.ButtonRole.ActionRole): "import"}
    if install_launcher() is not None:
        keys[box.addButton("설치 창 열기…", QMessageBox.ButtonRole.ActionRole)] = "install"
    no = box.addButton("닫기", QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(no)
    box.setEscapeButton(no)
    box.exec()
    return keys.get(box.clickedButton(), "")


def must_separate(session, model: str, force: bool) -> bool:
    """이번 분석이 분리를 새로 하나. 있는 결과를 쓰면 분리 프로그램도 가중치도 필요 없다."""
    m = session.manifest
    return force or m is None or m.model not in (model, "external")


def separation_need(session, model: str, force: bool = False) -> Need | None:
    """이번 분석이 새로 받아야 하는 분리 가중치. 있는 분리 결과를 쓰면 필요 없다."""
    need = DEMUCS.get(model)
    if need is None or not must_separate(session, model, force):
        return None
    from amp.engine.model_registry import demucs_ready

    return None if demucs_ready(model) else need


def allow_separation(window, model: str, force: bool = False) -> bool:
    """분리 모델을 받아야 하면 묻는다. False면 이번 작업을 하지 않는다."""
    need = separation_need(window.session, model, force)
    if need is None:
        return True
    if not ask(window, [need], "분석 설정의 보컬 분리에서 '분리 안 함'을 고르면 원본으로 분석합니다. 이미 나눈 파일이 있으면 분석 > 외부 분리 결과 가져오기로 넣을 수 있습니다."):
        window.statusBar().showMessage("모델을 받지 않아 실행하지 않았습니다. 바꾼 것은 없습니다.", 8000)
        return False
    window.session.downloads.add(model)
    return True


def ask_when_missing(window, handle, model: str, again) -> None:
    """작업이 '모델 없음'으로 멈추면 오류 창 대신 받을지 묻고, 받겠다고 하면 다시 한다. 있는 결과를 쓸 수 있는지는 작업만 안다."""
    handle.asks = {"model_missing"}

    def failed(*_a) -> None:
        if handle.error_code == "model_missing" and model in DEMUCS and model not in window.session.downloads:
            if ask(window, [DEMUCS[model]]):
                window.session.downloads.add(model)
                QTimer.singleShot(0, again)

    handle.ended.connect(failed)


def lyric_needs(status: dict, model: str, asr: bool, align: bool) -> list[Need]:
    out = []
    if asr and status["whisper"] and not whisper_ready(model, status["whisper_models"]):
        out.append(whisper_need(model))
    if align and status["torch"] and not status["mms"]:
        out.append(MMS)
    return out


def allow_lyrics(window, model: str, asr: bool, align: bool) -> bool | None:
    """True: 받아도 됨, False: 받을 것 없음(받지 않음), None: 그만둠."""
    needs = lyric_needs(window.session.lyrics_install_status(), model, asr, align)
    if not needs:
        return False
    if ask(window, needs, "가사를 직접 입력하고 음표와 잇는 일은 지금도 됩니다."):
        return True
    window.statusBar().showMessage("모델을 받지 않아 실행하지 않았습니다. 가사와 음표는 그대로입니다.", 8000)
    return None
