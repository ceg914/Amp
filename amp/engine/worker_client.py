"""분석 작업 프로세스를 실행하고 진행률·결과·오류를 받는다.

이 함수는 GUI의 작업 스레드(TaskRunner)에서 호출된다. 취소 토큰을 0.1초마다 확인하고,
취소되면 프로세스를 종료한 뒤 AnalysisCancelled를 던진다. 임시 결과 폴더 정리는 호출한 쪽
(``AnalysisCache.writer``)이 맡는다.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path

from amp.core.install_hints import located as install_located
from amp.core.errors import AnalysisCancelled, AnalysisError, AnalysisTimeout
from amp.engine.context import CancelToken, ProgressFn

log = logging.getLogger(__name__)

PROJECT_ROOT = str(Path(__file__).resolve().parents[2])

ERROR_HINTS = {
    "missing_dependency": f"보컬 분리에는 PyTorch와 Demucs가 필요합니다. {install_located('separation')}을 실행하세요. "
                          "반주가 없는 음원이라면 분석 설정에서 보컬 분리를 '분리 안 함'으로 바꿔도 됩니다.",
    "model_download": "처음 분석할 때 Demucs 모델(약 80MB)을 인터넷에서 내려받습니다. 인터넷 연결과 디스크 여유 공간을 확인하세요.",
    "oom": "메모리가 부족합니다. 다른 프로그램을 닫거나, 분석 설정에서 처리 장치를 CPU로 바꿔 보세요.",
    "oom_gpu": "",  # 모델 비교: CPU로 다시 실행할지 사용자에게 묻는다
    "oom_model": "",  # 메시지에 이미 해결 방법(더 작은 모델)이 들어 있다
    "decode": "오디오 파일을 다시 확인하세요.",
    "model_file": "분석 설정의 보컬 분리에서 RoFormer 모델 파일(.ckpt)을 다시 고르세요.",
    "model_config": "모델과 함께 받은 .yaml 설정 파일을 분석 설정에서 지정하세요. 다른 구조의 RoFormer(BS-RoFormer 등)는 아직 지원하지 않습니다.",
    "disk_full": "디스크 공간을 확보한 뒤 다시 실행하세요. 분리 결과는 곡 1분당 약 30MB가 필요합니다.",
    **dict.fromkeys(("missing_torch", "torch_version", "m0tet_missing", "m0tet_broken", "device_unsupported"), ""),  # M0TET: 메시지에 이유와 할 일이 들어 있다 (v0.7.4.4)
    **dict.fromkeys(("vespa_missing", "vespa_broken", "bad_output", "sep_disk"), ""),  # 성부 음원 분리 (v0.7.5)
    "missing_pitch_model": "",  # 메시지에 설치 방법(install_pitch)이 들어 있다 (v0.7.0)
    "pitch_model_file": "install_pitch로 가중치 패키지를 다시 설치해 보세요. 모델 파일을 직접 바꾸지는 않습니다.",
    "no_cuda": "",
    "killed": "메모리 부족이나 외부 요인으로 분석 프로세스가 강제 종료되었을 수 있습니다. 다른 프로그램을 닫거나 "
              "처리 장치를 CPU로 바꿔 다시 시도하세요. 완성되지 않은 결과는 저장하지 않았습니다.",
}
# 명령마다 다른 안내. 같은 오류라도 고칠 자리가 다르다
COMMAND_HINTS = {
    "dereverb": {"missing_dependency": "",  # 메시지에 설치 방법이 들어 있다
                 "model_file": "리버브 제거 모델 파일(.ckpt)을 다시 고르세요. 받다가 끊긴 파일일 수도 있습니다.",
                 "model_config": "모델과 함께 받은 .yaml 파일은 .ckpt와 같은 폴더에 두면 알아서 찾습니다."},
}
# Windows 예외 종료 코드 (접근 위반, 스택 오버런, 메모리 부족 등)
_WINDOWS_CRASH_CODES = {0xC0000005, 0xC0000409, 0xC0000017, 0xC00000FD, 0xC0000374}
# 잘못된 주소를 읽어 죽은 경우 (POSIX SIGSEGV, Windows 접근 위반). numba 캐시가 어긋났을 때 이렇게 끝난다
_BAD_ADDRESS_CODES = {-11, 0xC0000005}
# numba로 컴파일한 librosa 함수를 쓰는 명령 (pYIN, 박자)
_JIT_COMMANDS = {"pitch", "pitch_region", "tempo"}


class WorkerError(AnalysisError):
    def __init__(self, code: str, message: str, detail: str = "", command: str = "") -> None:
        hint = COMMAND_HINTS.get(command, {}).get(code, ERROR_HINTS.get(code, ""))
        super().__init__(f"{message}\n{hint}".strip())
        self.code = code
        self.detail = detail
        self.exit_code: int | None = None  # 오류를 알리지 못하고 죽었을 때의 종료 코드


def worker_env(numba_cache_dir: str | None = None) -> dict:
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONPATH"] = PROJECT_ROOT + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    if numba_cache_dir and "NUMBA_CACHE_DIR" not in env:
        env["NUMBA_CACHE_DIR"] = numba_cache_dir  # 다음 실행부터 JIT 컴파일 결과를 재사용
    return env


def drop_jit_index(numba_cache_dir: str | None) -> int:
    """numba 캐시의 색인(.nbi)만 지운다. 다음 실행이 다시 컴파일한다. 사용자가 NUMBA_CACHE_DIR로 정한 폴더는 건드리지 않는다."""
    if not numba_cache_dir or "NUMBA_CACHE_DIR" in os.environ:
        return 0
    n = 0
    for f in Path(numba_cache_dir).rglob("*.nbi"):
        try:
            f.unlink()
            n += 1
        except OSError:
            pass  # 다른 창이 쓰는 중이면 그대로 둔다
    return n


def run_worker(
    command: str,
    args: dict,
    progress: ProgressFn | None = None,
    token: CancelToken | None = None,
    numba_cache_dir: str | None = None,
    python: str | None = None,
) -> dict:
    """작업 프로세스를 돌린다. 어긋난 numba 캐시 때문에 죽었을 수 있으면 캐시 색인을 지우고 한 번만 다시 한다 (v0.7.4.1).
    두 창이 처음 분석을 동시에 하면 캐시 파일의 짝이 어긋나고, 그 뒤로는 분석할 때마다 죽었다.

    args의 limit_s (v0.7.6.1): 이만큼(초) 지나도 끝나지 않으면 프로세스를 끝내고 AnalysisTimeout을 낸다. 모델 호출이 돌아오지 않아도 멈춘다.
    작업 쪽이 'limit' 이벤트로 남은 시간을 다시 알리면 그때부터 다시 센다. 진행률 알림으로는 늘어나지 않는다: 멈춘 호출 옆에서도 진행률은 계속 올 수 있다."""
    try:
        return _run_once(command, args, progress, token, numba_cache_dir, python)
    except WorkerError as e:
        code = e.exit_code
        if command not in _JIT_COMMANDS or code is None or (code if code < 0 else code & 0xFFFFFFFF) not in _BAD_ADDRESS_CODES:
            raise
        n = drop_jit_index(numba_cache_dir)
        if not n:
            raise
        log.warning("분석 프로세스가 종료 코드 %s로 죽어 numba 캐시 색인 %d개를 지우고 한 번 다시 실행합니다 (명령 %s)", code, n, command)
    return _run_once(command, args, progress, token, numba_cache_dir, python)


def _run_once(
    command: str,
    args: dict,
    progress: ProgressFn | None = None,
    token: CancelToken | None = None,
    numba_cache_dir: str | None = None,
    python: str | None = None,
) -> dict:
    report = progress or (lambda f, m: None)
    limit = args.get("limit_s")
    # 인자는 임시 파일로 넘긴다. 명령줄에 JSON을 그대로 붙이면 가사 정렬(음절 수백 개의 읽기·고정점)이
    # Windows 명령줄 한도(32,767자)를 넘어 "[WinError 206] 파일 이름이나 확장명이 너무 깁니다"로 시작조차 못 했다.
    try:
        fd, args_path = tempfile.mkstemp(prefix="sonatlas-args-", suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(args, f, ensure_ascii=True)
    except OSError as e:
        raise AnalysisError(f"분석 프로세스에 넘길 임시 파일을 만들지 못했습니다 (디스크 공간을 확인하세요): {e}") from e
    cmd = [python or sys.executable, "-m", "amp.engine.worker", command, "--args-file", args_path]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    try:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, cwd=PROJECT_ROOT,
            env=worker_env(numba_cache_dir), creationflags=flags, encoding="utf-8", errors="replace",
        )
    except OSError as e:
        _remove(args_path)
        raise AnalysisError(f"분석 프로세스를 시작하지 못했습니다: {e}") from e

    events: queue.Queue = queue.Queue()
    stderr_tail: deque[str] = deque(maxlen=60)

    def read_stdout() -> None:
        for line in proc.stdout:  # type: ignore[union-attr]
            line = line.strip()
            if not line:
                continue
            try:
                events.put(json.loads(line))
            except json.JSONDecodeError:
                stderr_tail.append(line)
        events.put(None)

    def read_stderr() -> None:
        for line in proc.stderr:  # type: ignore[union-attr]
            stderr_tail.append(line.rstrip())

    readers = [threading.Thread(target=read_stdout, daemon=True), threading.Thread(target=read_stderr, daemon=True)]
    for t in readers:
        t.start()

    result: dict | None = None
    error: dict | None = None
    deadline = None if limit is None else time.monotonic() + limit
    try:
        while True:
            if token is not None and token.cancelled:
                _terminate(proc)
                raise AnalysisCancelled("분석을 취소했습니다.")
            if deadline is not None and time.monotonic() > deadline:
                _terminate(proc)
                raise AnalysisTimeout(f"정한 시간({_span(limit)}) 안에 끝나지 않아 멈췄습니다. 만들다 만 결과는 저장하지 않았습니다.")
            try:
                ev = events.get(timeout=0.1)
            except queue.Empty:
                continue
            if ev is None:
                break
            kind = ev.get("event")
            if kind == "progress":
                report(float(ev.get("fraction", 0.0)), str(ev.get("message", "")))
            elif kind == "limit" and deadline is not None:
                limit = float(ev.get("seconds", limit))
                deadline = time.monotonic() + limit
            elif kind == "result":
                result = ev
            elif kind == "error":
                error = ev
        proc.wait(timeout=30)
    finally:
        if proc.poll() is None:
            _terminate(proc)
        for t in readers:
            t.join(timeout=2)
        _remove(args_path)

    if error is not None:
        log.error("분석 프로세스 오류 (명령 %s, 코드 %s): %s\n%s", command, error.get("code"), error.get("message"),
                  error.get("detail", ""))
        raise WorkerError(str(error.get("code", "internal")), str(error.get("message", "")), str(error.get("detail", "")), command)
    if result is None or proc.returncode != 0:
        tail = "\n".join(stderr_tail)[-2000:]
        code = proc.returncode
        log.error("분석 프로세스 비정상 종료 (명령 %s, 종료 코드 %s)\n%s", command, code, tail)
        killed = code is not None and (code < 0 or (code & 0xFFFFFFFF) in _WINDOWS_CRASH_CODES)
        err = WorkerError("killed" if killed else "internal", f"분석 프로세스가 비정상 종료했습니다 (종료 코드 {code}).", tail)
        err.exit_code = code
        raise err
    result.pop("event", None)
    return result


def _span(seconds: float) -> str:
    return f"{seconds / 60:.0f}분" if seconds >= 120 else f"{seconds:.0f}초"


def _remove(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass  # 남아도 임시 폴더라 다음 정리 때 지워진다


def _terminate(proc: subprocess.Popen) -> None:
    try:
        proc.terminate()
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
    except OSError:
        pass
