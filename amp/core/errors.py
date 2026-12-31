"""프로그램 전체에서 쓰는 예외 계층."""


class AmpError(Exception):
    """사용자에게 그대로 보여 줄 수 있는 메시지를 담는 기본 예외."""


class AudioLoadError(AmpError):
    """오디오 파일을 열거나 디코딩하지 못했을 때."""


class ProjectFormatError(AmpError):
    """프로젝트 파일이 손상됐거나 지원하지 않는 형식일 때."""


class EditError(AmpError):
    """편집 요청이 유효하지 않을 때 (예: 길이가 너무 짧은 음표)."""


class AnalysisError(AmpError):
    """분석 단계가 실패했을 때."""


class AnalysisCancelled(AmpError):
    """사용자가 분석을 취소했을 때."""


class AnalysisTimeout(AnalysisError):
    """정한 시간 안에 끝나지 않아 멈췄을 때 (v0.7.6.1). 취소나 실패와 구별한다."""

    code = "timeout"


class RenderError(AmpError):
    """합성 프로그램에서 받은 소리를 프로젝트와 맞출 수 없을 때 (악보가 다르거나 소리가 비었음)."""


class StorageError(AmpError):
    """파일을 쓰거나 읽지 못했을 때 (디스크 부족, 권한, 잠김 등)."""


class SaveConflictError(StorageError):
    """연 뒤에 다른 곳에서 프로젝트 파일이 바뀌어, 덮어쓰지 않고 멈췄을 때."""

    def __init__(self, message: str, changed: list[str]) -> None:
        super().__init__(message)
        self.changed = changed


class ExportBlockedError(AmpError):
    """저장하면 음표나 가사를 잃는 내보내기를 멈췄을 때."""

    def __init__(self, message: str, blocks: list) -> None:
        super().__init__(message)
        self.blocks = blocks
