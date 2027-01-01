"""설치 환경과 자료 보존의 점검 (v0.8.0). windows_check.py --diagnose와 --snapshot·--compare가 부른다.

    python scripts/windows_check.py --diagnose                          한 번에: 장치, 기능, 분리, 가사, 설치 환경. 결과 파일 하나
    python scripts/windows_check.py --snapshot 앞.json --project <폴더>    업그레이드하기 전에: 설정, 모델 파일, 프로젝트의 지문
    python scripts/windows_check.py --compare 앞.json --project <폴더>     업그레이드한 뒤에: 달라진 것

- 임시 폴더(한글·공백 경로)에서만 만들고 고친다. 앱의 설정, 모델, 사용자 프로젝트에는 쓰지 않는다
- 일부러 일으킨 오류(디스크 부족, 저장 실패)는 '모의'로, 실제로 일어난 일은 '실제'로 적는다. Wine과 리눅스에서 돈 것은 환경 줄에 그렇게 적힌다
- 지문 파일에는 경로, 곡 제목, 설정 값을 적지 않는다. 이름은 해시로만 남긴다
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from amp import VERSION_LABEL
from amp.devtools.m0tet_check import FAIL, MOCK, NOT_RUN, OK, REAL, Check, _env, _failure

COMMAND = "python scripts/windows_check.py --diagnose"
MANUAL = (("새로 설치", f"빈 컴퓨터나 가상 컴퓨터에서 SONATLAS-{VERSION_LABEL.replace(' ', '-')}-Setup.exe를 실행하고 앱을 켠다"), ("0.7.6 위에 덮어 설치", "설치 전에 --snapshot, 설치한 뒤에 --compare"),
          ("스피커로 듣기", "성부 하나를 골라 '이 소리 듣기'"))
CAP_MB = 400  # 시간 맞추기 모델은 1.4GB를 쓴다. 올리는 도중에 모자란다
CAPPED = "GPU 할당 한도를 낮춘 메모리 부족 뒤 다시 실행"  # Windows에서는 드라이버가 컴퓨터 메모리를 빌려 주어 위의 방법으로 모자라지 않을 수 있다
HOG = """
import sys, torch
free, total = torch.cuda.mem_get_info()
x = torch.empty(max(0, free - int(sys.argv[1]) * 2**20), dtype=torch.uint8, device='cuda')
print('ready', torch.cuda.mem_get_info()[0] // 2**20, flush=True)
sys.stdin.read()
"""


def where(d) -> tuple[str, str]:
    """작업이 실제로 돈 장치와 알림. 인식은 장치를 바로 적고 알림은 초안의 경고에, 시간 맞추기는 둘 다 정렬 모델의 정보에 적는다."""
    a = d.info.get("aligner_info") or {}
    return str(d.info.get("device") or a.get("device") or ""), " ".join(x for x in (str(a.get("note") or ""), *getattr(d, "warnings", ())) if x)


def shortage(kind: str, code: str, device: str, note: str, light: bool = False) -> tuple[str, str]:
    """GPU 메모리를 모자라게 하고 돌린 결과 → (상태, 말). 앱이 정한 대로인지 본다: 시간 맞추기와 가벼운 인식 모델(turbo까지)은 CPU로 끝내고 알린다.
    무거운 인식 모델(medium, large-v3)은 CPU로 넘기지 않고 멈추고 알린다. light: 인식에 쓴 모델이 가벼운 것인가."""
    if code == "oom_gpu":
        return OK, "메모리 부족을 알리고 멈춤"
    if code:
        return FAIL, f"메모리 부족으로 알리지 않음: {code}"
    if device == "cuda":  # 확인하지 못한 것이지 통과나 실패가 아니다
        return NOT_RUN, "메모리 부족이 일어나지 않음. CUDA에서 끝까지 돎"
    if device == "cpu" and (kind == "시간 맞추기" or light) and re.search(r"메모리(?:\([^)]*\))?가 부족", note):
        return OK, "메모리 부족을 알리고 CPU로 끝냄"
    return FAIL, f"메모리 부족으로 알리지 않음: {device or '장치를 알 수 없음'}에서 끝까지 돎"


@contextlib.contextmanager
def hogged(left: int = 500):
    """다른 프로세스가 GPU 메모리를 거의 다 차지하게 한다."""
    p = subprocess.Popen([sys.executable, "-c", HOG, str(left)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        said = p.stdout.readline().strip()
        if not said.startswith("ready"):
            raise RuntimeError("GPU 메모리를 채우지 못함")
        yield f"남은 {said.split()[-1]}MB"
    finally:
        p.stdin.close()
        p.wait(60)


@contextlib.contextmanager
def capped(total_mb: float, mb: int = CAP_MB):
    """이 안에서 띄우는 작업 프로세스는 GPU 메모리를 mb까지만 쓴다. 넘으면 PyTorch가 실제로 메모리 부족을 낸다 (PyTorch 2.10부터)."""
    key = "PYTORCH_CUDA_ALLOC_CONF"
    old = os.environ.get(key)
    os.environ[key] = f"per_process_memory_fraction:{mb / total_mb:.4f}"
    try:
        yield f"한도 {mb}MB"
    finally:
        if old is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = old


def _tone(path: Path, seconds: float = 3.0, sr: int = 44100) -> None:
    import soundfile as sf

    t = np.arange(int(seconds * sr)) / sr
    sf.write(path, (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), sr)


def _tree(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*")) if p.is_file() and "cache" not in p.parts and not p.name.startswith(".sonatlas")}


class InstallCheck(Check):
    def __init__(self, whisper: str, mms: str, model: str, have: dict, devices, log=print) -> None:
        super().__init__("", devices, (10,), 1, log)
        self.whisper, self.mms, self.model, self.have = whisper, mms, model, have

    # --- 프로젝트 ---

    def project(self, work: Path):
        from amp.core.model import Note, Project, Score
        from amp.project.workspace import create_project

        wav = work / "내 노래 (시험).wav"
        _tone(wav)
        f = create_project(str(wav), work, "한글 이름과 공백")
        return f, Project(score=Score(notes=[Note("n1", 0.5, 1.0, 60), Note("n2", 1.0, 2.0, 62)]))

    def paths(self, work: Path) -> None:
        def go():
            from amp.project import keep_copy as KC
            from amp.project.workspace import open_folder

            f, p = self.project(work)
            f.save(p)
            q, _report = open_folder(f.root)[0].load_project()
            if [(n.start, n.end, n.pitch) for n in q.score.notes()] != [(0.5, 1.0, 60), (1.0, 2.0, 62)]:
                raise RuntimeError("다시 연 음표가 다름")
            k = KC.make(f.root, work, "원본 보존 사본")
            if KC.check(k.folder):
                raise RuntimeError("보존 사본이 원래 파일과 다름")
            return f"만들기·저장·다시 열기·원본 보존 사본 {k.files}개 파일"
        self.run("한글·공백 경로의 프로젝트", REAL, go)

    def failures(self, work: Path) -> None:
        import errno

        from amp.core import fileio
        from amp.core.errors import AmpError

        def broken(kind: str, err: OSError):
            def go():
                d = work / f"저장 {kind}"
                d.mkdir()
                f, p = self.project(d)
                f.save(p)
                was, old = _tree(f.root), fileio._replace
                p.score = type(p.score)(p.score.tempo, [n.with_(pitch=n.pitch + 1) for n in p.score.notes()])

                def fail(src, dst):
                    raise err
                fileio._replace = fail
                try:
                    f.save(p)
                except (AmpError, OSError) as e:
                    said = str(e)
                else:
                    raise RuntimeError("저장하지 못했는데 알리지 않음")
                finally:
                    fileio._replace = old
                same = lambda t: {k: v for k, v in t.items() if not k.endswith((".tmp", ".part", ".bak"))}  # noqa: E731 - .bak은 바꾸기 전에 지금 파일을 베껴 둔 것
                if same(_tree(f.root)) != same(was):
                    raise RuntimeError("실패한 저장이 앞의 파일을 바꿈")
                f.save(p)
                return "앞의 파일 그대로, 다시 저장하면 됨. 안내: " + said.split(":")[0]
            return go
        self.run("디스크가 가득 찬 저장", MOCK, broken("디스크 부족", OSError(errno.ENOSPC, "No space left on device")))
        self.run("다른 프로그램이 파일을 잡고 있는 저장", MOCK, broken("잠김", PermissionError(errno.EACCES, "Permission denied")))
        if os.name != "nt" and os.geteuid() == 0:  # 관리자는 읽기 전용 폴더에도 쓴다
            self.add("쓸 수 없는 폴더·파일에 저장", REAL, NOT_RUN, "관리자 권한이라 읽기 전용이 듣지 않음")
        else:
            self.run("쓸 수 없는 폴더·파일에 저장", REAL, lambda: self.readonly(work))

    def readonly(self, work: Path) -> str:
        from amp.core.errors import AmpError
        from amp.core.fileio import atomic_write_bytes

        d = work / "읽기 전용"
        d.mkdir()
        (d / "a.json").write_bytes(b"1")
        if os.name == "nt":  # 폴더의 읽기 전용 표시는 Windows에서 듣지 않는다. 파일을 연 채로 바꾸기를 시도한다
            with open(d / "a.json", "rb"):
                try:
                    atomic_write_bytes(d / "a.json", b"2")
                except (AmpError, OSError):
                    pass
                else:
                    raise RuntimeError("다른 곳에서 연 파일을 알리지 않고 바꿈")
            if (d / "a.json").read_bytes() != b"1":
                raise RuntimeError("실패한 저장이 앞의 파일을 바꿈")
            atomic_write_bytes(d / "a.json", b"2")
            return "열려 있는 파일은 바꾸지 못한다고 알리고, 닫은 뒤에는 저장됨"
        d.chmod(0o500)
        try:
            atomic_write_bytes(d / "a.json", b"2")
        except (AmpError, OSError):
            return "쓰지 못한다고 알리고 앞의 파일은 그대로"
        finally:
            d.chmod(0o700)
        raise RuntimeError("읽기 전용 폴더에 쓴 것으로 알림")

    # --- 모델 ---

    def _job(self, work: Path, device: str, name: str, **k):
        from amp.devtools.voice_lyrics_check import Counter, LyricsCheck, world
        from amp.engine.harmony import voice_lyrics as VLY
        from amp.lyrics import engine as LE

        root = work / name
        s, region, m = world(root / "harmony", 10)
        me = LyricsCheck(k.pop("whisper", self.whisper), k.pop("mms", self.mms), self.model, self.have, (device,), log=lambda *_a: None)
        kind = "인식" if k.pop("asr", self.have["asr"]) else "시간 맞추기"
        opt = me.options(root, device, use_cache=False, then_align=False, **k)
        inp = me.inp(s, region, m)
        eng = LE.LyricsEngine(Counter())
        t = time.perf_counter()
        d = VLY.recognize(inp, region.voices[0], region, opt, engine=eng) if kind == "인식" else VLY.align(inp, region.voices[0], region, opt, engine=eng)
        info = me._stats(d)
        return kind, time.perf_counter() - t, info, d

    def damaged(self, work: Path) -> None:
        from amp.core.errors import AmpError

        try:
            import whisper
        except ImportError:  # PyTorch와 MMS_FA만 있는 컴퓨터. 시간 맞추기는 볼 수 있다 (v0.9.9)
            whisper = None
        kinds = (True, False) if whisper else (False,)

        def go():
            from amp.lyrics import mms

            bad = work / "손상된 모델"
            bad.mkdir()
            if whisper:
                (bad / os.path.basename(whisper._MODELS[self.model])).write_bytes(b"not a model" * 1000)  # noqa: SLF001
            Path(mms.model_path(str(bad))).write_bytes(b"not a model" * 1000)
            was, said = _tree(bad), []
            for kind in kinds:
                try:
                    self._job(work, "cpu", f"손상 {kind}", whisper=str(bad), mms=str(bad), asr=kind)
                except AmpError as e:
                    said.append(str(getattr(e, "code", "") or type(e).__name__))
                else:
                    raise RuntimeError("손상된 파일로 결과를 냄")
            if _tree(bad) != was:
                raise RuntimeError("손상된 파일을 바꾸거나 새로 받음")
            return f"{'두 작업 모두' if whisper else '시간 맞추기가'} 결과를 내지 않고 멈춤, 파일은 그대로 (" + ", ".join(said) + ")"
        self.run("손상된 모델 파일", REAL, go)
        if not whisper:
            self.add("손상된 모델 파일: 가사 인식", REAL, NOT_RUN, "openai-whisper가 설치되어 있지 않음")

    def offline(self, work: Path, device: str) -> None:
        """작업 프로세스가 바깥으로 나가는 길을 막고 실제 모델을 돌린다."""
        keys = ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy", "ALL_PROXY", "NO_PROXY", "no_proxy")

        def go():
            old = {k: os.environ.get(k) for k in keys}
            os.environ.update({k: "http://127.0.0.1:9" for k in keys[:5]})
            os.environ.update({k: "" for k in keys[5:]})
            try:
                kind, sec, _i, _d = self._job(work, device, "오프라인")
            finally:
                for k, v in old.items():
                    os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
            return f"{kind} {sec:.1f}초. 프록시를 닫힌 자리로 돌림. 랜선을 뽑은 확인은 아님"
        self.run(f"바깥 연결 없이 실행 ({device.upper()})", REAL, go)

    def switch(self, work: Path, why: str = "CUDA를 쓸 수 없음") -> None:
        if "cuda" not in self.devices:
            self.add("장치 전환 CPU → CUDA → CPU", REAL, NOT_RUN, why)
            self.add("GPU 메모리 부족 뒤 다시 실행", REAL, NOT_RUN, why)
            self.add(CAPPED, MOCK, NOT_RUN, why)
            return
        from amp.devtools.gpu_check import gpu_used_mb

        def go():
            before, out = gpu_used_mb(), []
            for n, want in enumerate(("cpu", "cuda", "cpu", "cuda")):
                _kind, sec, info, d = self._job(work, want, f"전환 {n}")
                if (ran := where(d)[0]) != want:
                    raise RuntimeError(f"{want.upper()}를 골랐는데 {ran.upper() or '알 수 없는 장치'}에서 돎")
                out.append(f"{want.upper()} {sec:.1f}초" + (f"/{info.get('gpu_peak_mb')}MB" if want == "cuda" else ""))
            after = gpu_used_mb()
            left = "" if None in (before, after) else f". 끝난 뒤 GPU 사용량 {after - before:+.0f}MB"
            if left and after - before > 300:
                raise RuntimeError("끝난 뒤에도 GPU 메모리가 남음" + left)
            return " → ".join(out) + left
        self.run("장치 전환 CPU → CUDA → CPU → CUDA", REAL, go)
        self.short(work, "GPU 메모리 부족 뒤 다시 실행", REAL, "부족", hogged())
        import torch

        if tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2]) < (2, 10):
            self.add(CAPPED, MOCK, NOT_RUN, "PyTorch 2.10부터 한도를 밖에서 정할 수 있음")
        else:
            self.short(work, CAPPED, MOCK, "한도", capped(torch.cuda.get_device_properties(0).total_memory / 2**20))

    def short(self, work: Path, name: str, how: str, label: str, squeeze) -> None:
        """GPU 메모리를 모자라게 하고 돌린 뒤, 풀고 다시 돌린다. 다시 돌린 것은 CUDA에서 끝나야 한다."""
        from amp.lyrics.asr import HEAVY_MODELS

        t = time.perf_counter()
        try:
            with squeeze as left:
                try:
                    kind, _sec, info, d = self._job(work, "cuda", label)
                    code, (ran, note) = "", where(d)
                except Exception as e:  # noqa: BLE001
                    kind, code, ran, note, info = "", _failure(e)["error"], "", "", {}
            status, said = shortage(kind, code, ran, note, kind == "인식" and self.model not in HEAVY_MODELS)
            if status == NOT_RUN and info.get("gpu_free_before_bytes"):  # Windows에서는 다른 프로세스가 차지한 것이 여기에 보이지 않을 수 있다
                said += f". 시작할 때 PyTorch가 본 빈 자리 {info['gpu_free_before_bytes'] / 2**20:.0f}MB"
            if status == OK:
                _kind, sec, _info, d = self._job(work, "cuda", f"{label} 뒤")
                if (ran := where(d)[0]) != "cuda":
                    status, said = FAIL, f"{said}. 메모리를 비운 뒤에도 {ran or '알 수 없는 장치'}에서 돎"
                else:
                    said += f". 메모리를 비운 뒤에는 CUDA에서 {sec:.1f}초"
            more = {}
        except Exception as e:  # noqa: BLE001 - 항목 하나의 실패로 점검을 멈추지 않는다
            f = _failure(e)
            status, left, said, more = FAIL, "", f["message"] or f["error"], {k: f[k] for k in ("error", "exit_code")}
        self.add(name, how, status, f"{left}: {said}" if left else said, seconds=round(time.perf_counter() - t, 2), **more)


def run_all(models_dir: str = "", device: str = "both", model: str = "turbo", log=print) -> dict:
    from amp.app.session import app_data_dir
    from amp.devtools.windows_check import _probe
    from amp.lyrics import asr, mms

    env = _env(_probe())
    whisper, align = (str(Path(models_dir) / n) if models_dir else app_data_dir("models", n) for n in ("whisper", "mms"))
    have = {"asr": asr.model_downloaded(model, whisper), "mms": mms.is_downloaded(align)}
    want = ("cpu", "cuda") if device in ("both", "auto") else (device,)
    todo = tuple(d for d in want if d == "cpu" or env["cuda"]) if env["torch"] else ()
    c = InstallCheck(whisper, align, model, have, todo, log)
    with tempfile.TemporaryDirectory(prefix="sonatlas 진단 ") as tmp:
        work = Path(tmp) / "한글 폴더와 공백"
        work.mkdir()
        c.paths(work)
        c.failures(work)
        if todo and any(have.values()):
            c.damaged(work)
            for d in todo:
                c.offline(work, d)
            c.switch(work, "이번에는 CPU만 골랐음. --device cuda로 돌리면 잼" if env["cuda"] else "CUDA를 쓸 수 없음")
        else:
            why = "PyTorch가 없음" if not env["torch"] else "받아 둔 Whisper와 MMS_FA가 없음"
            for n in ("손상된 모델 파일", "바깥 연결 없이 실행", "장치 전환 CPU → CUDA → CPU", "GPU 메모리 부족 뒤 다시 실행"):
                c.add(n, REAL, NOT_RUN, why)
    for n, how in MANUAL:
        c.checks.append({"name": n, "how": REAL, "status": NOT_RUN, "detail": "사람이 직접: " + how})
    return {"env": env, "rows": [], "checks": c.checks, "command": COMMAND}


def text(rep: dict) -> str:
    lines = ["설치 환경과 자료 보존 점검"]
    for how, title in ((REAL, "실제로 돌린 항목"), (MOCK, "모의로 일으킨 오류 (실제 장비에서 난 오류가 아님)")):
        lines += ["", title]
        lines += [f"- [{x['status']}] {x['name']}" + (f": {x['detail']}" if x["detail"] else "") for x in rep["checks"] if x["how"] == how]
    return "\n".join(lines) + "\n"


# --- 업그레이드 앞뒤 ---------------------------------------------------------------------------------


def _name(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:12]


def _head(p: Path) -> str:
    """크기와 앞뒤 1MB의 해시. 수 GB짜리 가중치를 끝까지 읽지 않는다."""
    n, h = p.stat().st_size, hashlib.sha256()
    with open(p, "rb") as f:
        h.update(f.read(2**20))
        if n > 2**21:
            f.seek(-(2**20), 2)
            h.update(f.read(2**20))
    return f"{n}:{h.hexdigest()[:32]}"


def snapshot(projects: list[str], models: str | None = None, settings: dict | None = None) -> dict:
    """업그레이드 앞뒤로 견줄 지문. 읽기만 한다."""
    if models is None:
        from amp.app.session import app_data_dir

        models = app_data_dir("models")
    if settings is None:
        from PySide6.QtCore import QSettings

        q = QSettings()
        settings = {k: repr(q.value(k)) for k in q.allKeys()}
    root = Path(models)
    return {"tool": "upgrade_snapshot", "app": VERSION_LABEL, "settings": {_name(k): _name(v) for k, v in settings.items()},
            "models": {_name(p.relative_to(root).as_posix()): _head(p) for p in sorted(root.rglob("*")) if p.is_file()} if root.is_dir() else {},
            "projects": [{_name(k): v for k, v in _tree(Path(d)).items()} for d in projects]}


def compare(old: dict, new: dict) -> tuple[list[str], bool]:
    """(적을 줄, 지켜졌는가). 설정은 새로 생긴 것이 있어도 된다. 있던 것이 없어지거나 값이 달라지면 적는다. 창 크기처럼 앱을 켜면 바뀌는 값도 있어 설정 값의 차이만으로 실패로 하지 않는다."""
    lines, ok = [f"{old['app']} → {new['app']}"], True
    a, b = old["settings"], new["settings"]
    gone = [k for k in a if k not in b]
    lines.append(f"설정: {len(a)}개 가운데 그대로 {sum(b.get(k) == v for k, v in a.items())}, 값이 달라짐 {sum(k in b and b[k] != v for k, v in a.items())}, 없어짐 {len(gone)}, 새로 생김 {len(set(b) - set(a))}")
    ok &= not gone
    a, b = old["models"], new["models"]
    bad = [k for k, v in a.items() if b.get(k) != v]
    lines.append(f"모델 파일: {len(a)}개 가운데 그대로 {len(a) - len(bad)}, 달라지거나 없어짐 {len(bad)}")
    ok &= not bad
    if len(old["projects"]) != len(new["projects"]):
        lines.append("프로젝트: 고른 폴더의 수가 다릅니다. 앞과 같은 폴더를 같은 순서로 고르세요")
        return lines, False
    for i, (x, y) in enumerate(zip(old["projects"], new["projects"]), 1):
        bad = [k for k, v in x.items() if y.get(k) != v]
        lines.append(f"프로젝트 {i}: 파일 {len(x)}개 가운데 그대로 {len(x) - len(bad)}, 달라지거나 없어짐 {len(bad)}")
        ok &= not bad
    return lines, ok


def save_snapshot(path: str, projects: list[str]) -> str:
    s = snapshot(projects)
    Path(path).write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    return f"지문을 적었습니다: 설정 {len(s['settings'])}개, 모델 파일 {len(s['models'])}개, 프로젝트 {len(s['projects'])}개"
