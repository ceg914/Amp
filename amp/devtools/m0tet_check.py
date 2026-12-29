"""M0TET 실기기 점검 (v0.7.4.5). windows_check.py --m0tet-check가 부른다. '추가 기능 설치' 창에서는 m을 고른다.

    python scripts/windows_check.py --m0tet-check                         모델 관리에서 고른 M0TET 폴더로
    python scripts/windows_check.py --m0tet-check --m0tet "D:\\\\모델\\\\linear"   폴더를 직접 적어서

한 번 실행하면 끝까지 돌고 결과 파일(.txt·.json)을 남긴다. 소리는 이 도구가 만든 합성음만 쓴다.

- CPU와 CUDA에서 10·30·60초: 최초 실행, 앱처럼 매번 불러오는 반복, 모델을 메모리에 둔 채 반복, 캐시 적중. 반복은 3회 이상, 중앙값과 범위
- 작업 프로세스의 최대 RAM, CUDA 최대 할당·예약 VRAM, 시작 전에 다른 프로그램이 쓰던 GPU 메모리, 두 분석을 동시에 돌렸을 때의 시간
- 30초 경계, 1,024샘플 이하의 마지막 조각, 44.1·48kHz, 취소, 손상된 가중치(복사본), 강제 종료 뒤 재실행, 모델을 치운 뒤 기존 결과 편집
- 실제로 일어난 일은 '실제', 일부러 꾸민 오류는 '모의' 표에 따로 적는다. 돌리지 못한 것은 '미실행'과 이유·명령을 적는다
- 접근 위반(3221225477)이 나면 기본 설정의 결과를 그대로 적고, 진단용 작업 프로세스 하나에서만 oneDNN을 끄고 견준다. 앱과 시스템의 설정은 바꾸지 않는다
- PyTorch와 RoFormer 체크포인트는 읽지도 바꾸지도 않는다. 점검 앞뒤의 버전·크기·수정 시각을 견줘 적는다
- GPU에서 실패해도 CPU로 몰래 다시 돌리지 않는다. 결과에 음원·가사·절대 경로·사용자 이름을 적지 않는다 (scrub)
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

REAL, MOCK = "실제", "모의"
OK, FAIL, NOT_RUN = "통과", "실패", "미실행"
ACCESS_VIOLATION = 0xC0000005
SECONDS, REPEAT = (10, 30, 60), 3
COMMAND = 'python scripts/windows_check.py --m0tet-check --m0tet "<M0TET linear 폴더>"'
MANUAL = ("Windows 10/11 x64에서 새로 설치하고 이전 판 위에 덮어 설치", "추가 기능 설치 뒤에도 기존 PyTorch·RoFormer 파일이 그대로인지", "모델 관리에서 M0TET 폴더를 고르고 장치(자동·CPU·CUDA)를 바꿔 분석",
          "실제 스피커로 재생, 구간 반복, 성부별 음소거", "저장하고 앱을 닫았다가 다시 열기")
_KEEP = (".ckpt", ".safetensors", ".yaml", ".exe", ".dll", ".py", ".pyd")
_WIN = re.compile(r"(?:\\\\\?\\)?(?:[A-Za-z]:[\\/]|\\\\[^\\/\s]+[\\/])[^\"'<>|*?\r\n]*")
_NIX = re.compile(r"(?<![\w.<])/(?:home|root|Users|mnt|media|tmp|var|opt|usr|data|srv)/[^\"'<>|*?\r\n:,)]*")


# --- 개인정보 -----------------------------------------------------------------------------------

def _hide(m: re.Match) -> str:
    text = m.group(0)
    for ext in _KEEP:  # 프로그램·모델 파일은 이름만 남긴다. 폴더와 노래 파일은 이름도 적지 않는다
        k = re.search(rf"([^\\/]+{re.escape(ext)})\b", text, re.IGNORECASE)
        if k:
            return "<경로>/" + k.group(1) + text[k.end():]
    return "<경로>"


def scrub(x):
    """글과 목록 안의 절대 경로와 사용자 이름을 지운다. 결과 파일에 쓰기 직전에 전체를 거친다."""
    if isinstance(x, dict):
        return {scrub(k) if isinstance(k, str) else k: scrub(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [scrub(v) for v in x]
    if not isinstance(x, str):
        return x
    from amp.core.privacy import mask  # v0.8.6 점검에 쓰는 가사와 예외 메시지 안의 글도 지운다

    x = _NIX.sub(_hide, _WIN.sub(_hide, mask(x)))
    for name in {os.environ.get(k, "") for k in ("USERNAME", "USER", "COMPUTERNAME", "HOSTNAME")} | {platform.node()}:
        if len(name) >= (3 if name.isascii() else 2) and name.lower() not in ("root", "user", "runner"):
            x = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", "<이름>", x, flags=re.IGNORECASE)
    return x


# --- 바깥에서 재는 것 -----------------------------------------------------------------------------

def _python(args: list[str], timeout: float = 900):
    from amp.devtools.gpu_check import _no_window
    from amp.engine.worker_client import PROJECT_ROOT, worker_env

    return subprocess.run([sys.executable, *args], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, env=worker_env(), cwd=PROJECT_ROOT,
                          **_no_window())


def _code(rc: int) -> int:
    return rc if rc >= 0 else rc if os.name != "nt" else rc & 0xFFFFFFFF


def _child(mode: str, job: dict, work: Path) -> dict:
    """점검용 작업 프로세스. torch를 쓰는 일은 모두 여기서 한다 (이 도구의 프로세스에 모델이나 CUDA가 올라오지 않게)."""
    f, out = work / f"{mode}.json", work / f"{mode}.out.json"
    f.write_text(json.dumps({**job, "mode": mode, "out": str(out)}, ensure_ascii=False), encoding="utf-8")
    out.unlink(missing_ok=True)
    r = _python(["-m", "amp.devtools.m0tet_check", "--child", str(f)])
    if out.is_file():
        return json.loads(out.read_text(encoding="utf-8"))
    return {"error": "crashed", "exit_code": _code(r.returncode), "message": (r.stderr or "").strip()[-300:]}


def _material(path: Path, seconds: float, sr: int, extra: int = 0) -> None:
    import soundfile as sf

    from amp.devtools.harmony_speed import material
    from amp.devtools.synth import SR

    y = material(int(np.ceil(seconds)) + 1)
    if sr != SR:
        n = int(len(y) / SR * sr)
        y = np.interp(np.arange(n) / sr, np.arange(len(y)) / SR, y).astype(np.float32)
    y = y[: int(round(seconds * sr)) + extra]
    sf.write(path, np.stack([y, y], 1), sr, subtype="FLOAT")


def _input(path: Path, seconds: float, tag: str):
    from amp.engine.pitch_runs import PitchInput

    return PitchInput(str(path), "original", "", (tag + "0" * 64)[:64], "", float(seconds))


def _stat(v: list[float]) -> dict:
    return {"median": round(statistics.median(v), 3), "min": round(min(v), 3), "max": round(max(v), 3), "n": len(v)}


def _failure(e: Exception) -> dict:
    code = getattr(e, "code", None) or type(e).__name__
    rc = getattr(e, "exit_code", None)
    return {"error": str(code), "exit_code": None if rc is None else _code(rc), "message": str(e).splitlines()[0][:300] if str(e) else ""}


class Check:
    """점검 한 번. rows는 시간표, checks는 항목마다 {name, how, status, stage, detail}."""

    def __init__(self, folder: str, devices: tuple[str, ...], seconds=SECONDS, repeat: int = REPEAT, log=print) -> None:
        self.folder, self.devices, self.seconds, self.repeat, self.log = folder, devices, tuple(seconds), max(1, repeat), log
        self.rows: list[dict] = []
        self.checks: list[dict] = []
        self.crashed: dict[str, int] = {}  # 장치 → 접근 위반이 난 횟수

    def add(self, name: str, how: str, status: str, detail: str = "", **data) -> None:
        self.checks.append({"name": name, "how": how, "status": status, "detail": detail, **data})
        self.log(f"[{status}] {name} ({how})" + (f": {scrub(detail)}" if detail else ""))

    def run(self, name: str, how: str, fn) -> None:
        t = time.perf_counter()
        try:
            self.add(name, how, OK, fn() or "", seconds=round(time.perf_counter() - t, 2))
        except Exception as e:  # noqa: BLE001 - 항목 하나의 실패로 점검을 멈추지 않는다
            f = _failure(e)
            self.add(name, how, FAIL, f["message"] or f["error"], seconds=round(time.perf_counter() - t, 2), **{k: f[k] for k in ("error", "exit_code")})

    def analyze(self, wav: Path, seconds: float, device: str, cache: Path, *, force: bool = True, token=None, progress=None, folder: str | None = None, start: float = 0.0):
        from amp.engine.harmony import run as HR
        from amp.engine.harmony.analysis import HarmonySettings
        from amp.engine.worker_client import run_worker

        return HR.run_region(_input(wav, seconds, wav.stem.encode().hex()), start, seconds, HarmonySettings(backend="m0tet"), run_worker, cache, progress, token,
                             str(cache / "numba"), force=force, m0tet_dir=self.folder if folder is None else folder, device=device)

    # --- 시간표 ---

    def timing(self, work: Path, device: str, seconds: int) -> None:
        from amp.devtools.gpu_check import gpu_used_mb

        wav, base = work / f"소리 {seconds}초.wav", work / f"{device} {seconds}"
        if not wav.exists():
            _material(wav, seconds, 44100)
        row: dict = {"device": device, "seconds": seconds, "gpu_used_before_mb": gpu_used_mb() if device == "cuda" else None}
        self.rows.append(row)

        def once(force: bool):
            t = time.perf_counter()
            r = self.analyze(wav, seconds, device, base, force=force)
            return time.perf_counter() - t, r

        try:
            first, r = once(True)
            again = [once(True) for _ in range(self.repeat)]
            hits = [once(False) for _ in range(self.repeat)]
        except Exception as e:  # noqa: BLE001
            row.update(_failure(e))
            if row.get("exit_code") == ACCESS_VIOLATION:
                self.crashed[device] = self.crashed.get(device, 0) + 1
            self.log(f"[{FAIL}] {device.upper()} {seconds}초: {scrub(row['message'])} (종료 코드 {row.get('exit_code')})")
            return
        res = [x.meta["resources"] for _t, x in [(first, r), *again]]
        top = lambda k: max((x[k] for x in res if x.get(k) is not None), default=None)  # noqa: E731
        runs = [x.meta["model_run"] for _t, x in again]
        row.update(used_device=r.meta["device"], voices=len(r.voices), first_s=round(first, 3), again_s=_stat([t for t, _r in again]), cache_hit_s=_stat([t for t, _r in hits]),
                   load_s=_stat([m["load_s"] for m in runs]), infer_s=_stat([m["infer_s"] for m in runs]),
                   ram_peak_mb=top("peak_rss_mb"), vram_allocated_mb=top("gpu_peak_mb"), vram_reserved_mb=top("gpu_reserved_mb"))
        if not all(x.meta["reused"] for _t, x in hits):
            row["message"] = "캐시를 다시 쓰지 못함"
        k = _child("resident", {"folder": self.folder, "device": device, "wav": str(wav), "repeat": self.repeat}, work)
        if "times" in k:
            row.update(resident_first_s=round(k["times"][0], 3), resident_s=_stat(k["times"][1:]), resident_load_s=k["load_s"], resident_ram_mb=k["ram_peak_mb"],
                       resident_vram_allocated_mb=k.get("allocated_mb"), resident_vram_reserved_mb=k.get("reserved_mb"))
        else:
            row["resident_error"] = k
        g = row["again_s"]
        self.log(f"[{OK}] {device.upper()} {seconds}초: 최초 {row['first_s']:.2f}초, 반복 {g['median']:.2f}초({g['min']:.2f}~{g['max']:.2f}), 캐시 {row['cache_hit_s']['median']:.2f}초")

    def together(self, work: Path, device: str, seconds: int) -> None:
        """같은 분석 두 개를 동시에. 다른 모델이 함께 돌 때 얼마나 느려지고 메모리가 버티는지 본다."""
        wav = work / f"소리 {seconds}초.wav"
        if not wav.exists():
            _material(wav, seconds, 44100)

        def go():
            alone = self._timed(wav, seconds, device, work / f"혼자 {device}")
            out: list = [None, None]

            def job(i: int) -> None:
                try:
                    out[i] = self._timed(wav, seconds, device, work / f"함께 {device} {i}")
                except Exception as e:  # noqa: BLE001
                    out[i] = e
            ts = [threading.Thread(target=job, args=(i,)) for i in range(2)]
            [t.start() for t in ts]
            [t.join() for t in ts]
            bad = [x for x in out if isinstance(x, Exception)]
            if bad:
                raise bad[0]
            return f"혼자 {alone:.2f}초, 둘이 함께 {out[0]:.2f}초·{out[1]:.2f}초 ({seconds}초 구간)"
        self.run(f"동시에 두 분석 ({device.upper()})", REAL, go)

    def _timed(self, wav: Path, seconds: float, device: str, cache: Path) -> float:
        t = time.perf_counter()
        self.analyze(wav, seconds, device, cache)
        return time.perf_counter() - t

    # --- 항목 ---

    def edges(self, work: Path, device: str) -> None:
        from amp.engine.harmony import m0tet as M

        D = device.upper()
        span = M.CHUNK_S

        def voiced(r) -> str:
            f = np.array([v.f0_hz for v in r.voices])
            if not np.isfinite(f).any():
                raise RuntimeError("소리가 있는데 성부를 찾지 못함")
            return f"성부 {len(r.voices)}개, 음표 {sum(len(v.notes) for v in r.voices)}개"

        def boundary():
            wav = work / "경계.wav"
            _material(wav, span + 4, 44100)
            r = self.analyze(wav, span + 4, device, work / f"경계 {device}")
            t = (r.start_frame + np.arange(r.frames)) / r.frame_rate
            f = np.array([v.f0_hz for v in r.voices])
            for a, b in ((span - 2, span), (span, span + 2)):
                if not np.isfinite(f[:, (t >= a) & (t < b)]).any():
                    raise RuntimeError(f"{a:.0f}~{b:.0f}초에 피치가 없음")
            return voiced(r)
        self.run(f"30초 경계를 지나는 구간 ({D})", REAL, boundary)

        def tail(n: int):
            wav = work / f"끝 {n}.wav"
            _material(wav, span, 44100, n)
            r = self.analyze(wav, span + n / 44100, device, work / f"끝 {n} {device}")
            return voiced(r) + f", 마지막 조각 {n}샘플"
        for n in (1, 512, 1024):
            self.run(f"마지막 조각 {n}샘플 ({D})", REAL, lambda n=n: tail(n))

        def rates():
            got = []
            for sr in (44100, 48000):
                wav = work / f"{sr}.wav"
                _material(wav, 6, sr)
                got.append(self.analyze(wav, 6.0, device, work / f"{sr} {device}"))
            a, b = ([float(np.nanmedian(v.f0_hz)) for v in r.voices] for r in got)
            if len(a) != len(b):
                raise RuntimeError(f"성부 수가 다름: 44.1kHz {len(a)}개, 48kHz {len(b)}개")
            off = max(abs(1200 * np.log2(x / y)) for x, y in zip(sorted(a), sorted(b), strict=True))
            if off > 30:
                raise RuntimeError(f"중앙 피치 차이 {off:.0f}센트")
            return f"성부 {len(a)}개, 중앙 피치 차이 최대 {off:.1f}센트"
        self.run(f"44.1kHz와 48kHz ({D})", REAL, rates)

        def cancel():
            from amp.core.errors import AnalysisCancelled
            from amp.engine.context import CancelToken

            wav, cache, token, at = work / f"소리 {max(self.seconds)}초.wav", work / f"취소 {device}", CancelToken(), []
            if not wav.exists():
                _material(wav, max(self.seconds), 44100)

            def stop(_f, m):
                if "추론" in m and not at:
                    at.append(time.perf_counter())
                    token.cancel()
            try:
                self.analyze(wav, max(self.seconds), device, cache, token=token, progress=stop)
            except AnalysisCancelled:
                took = time.perf_counter() - at[0]
                left = [p.name for p in cache.rglob("result.npz")] if cache.exists() else []
                if left:
                    raise RuntimeError("취소했는데 캐시에 결과가 남음") from None
                return f"추론 중 취소하고 {took:.2f}초 만에 멈춤, 남은 결과 없음"
            raise RuntimeError("취소가 듣지 않음")
        self.run(f"분석 취소 ({D})", REAL, cancel)

        def killed():
            wav, d = work / "다시.wav", work / f"강제 종료 {device}"
            _material(wav, 12, 44100)
            d.mkdir(exist_ok=True)
            from amp.devtools.gpu_check import _no_window
            from amp.engine.harmony.analysis import HarmonySettings
            from amp.engine.worker_client import PROJECT_ROOT, worker_env

            f = d / "args.json"
            f.write_text(json.dumps({"input": str(wav), "start": 0.0, "end": 12.0, "settings": HarmonySettings(backend="m0tet").to_dict(), "model_dir": self.folder,
                                     "device": device, "out_dir": str(d)}, ensure_ascii=False), encoding="utf-8")
            p = subprocess.Popen([sys.executable, "-m", "amp.engine.worker", "harmony_region", "--args-file", str(f)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                 env=worker_env(), cwd=PROJECT_ROOT, **_no_window())
            try:
                for line in iter(p.stdout.readline, b""):
                    if b"M0TET" in line:  # 불러오기 시작했거나 추론 중
                        break
            finally:
                p.kill()
                p.wait(30)
                p.stdout.close()
            if (d / "result.npz").exists():
                raise RuntimeError("강제 종료했는데 결과 파일이 있음")
            return "강제 종료 뒤 다시 실행: " + voiced(self.analyze(wav, 12.0, device, work / f"재실행 {device}"))
        self.run(f"작업 프로세스 강제 종료 뒤 재실행 ({D})", REAL, killed)

    def broken(self, work: Path, device: str) -> None:
        from amp.engine.harmony.m0tet import FILES

        def go():
            src, bad = Path(self.folder), work / "손상된 복사본"
            shutil.copytree(src, bad)
            w = bad / FILES[0]
            os.chmod(w, 0o644)
            with open(w, "r+b") as f:
                f.seek(w.stat().st_size // 2)
                x = f.read(1)
                f.seek(-1, 1)
                f.write(bytes([x[0] ^ 0xFF]))
            wav = work / "손상.wav"
            _material(wav, 4, 44100)
            try:
                self.analyze(wav, 4.0, device, work / "손상 캐시", folder=str(bad))
            except Exception as e:  # noqa: BLE001
                f = _failure(e)
                if f["error"] != "m0tet_broken":
                    raise
                return "크기는 같고 한 바이트가 다른 복사본을 실행하지 않고 이유를 알림"
            finally:
                shutil.rmtree(bad, ignore_errors=True)
            raise RuntimeError("손상된 가중치를 그대로 실행함")
        self.run("손상된 가중치 (복사본의 한 바이트를 바꿈)", REAL, go)

    def without_model(self, work: Path, device: str) -> None:
        def go():
            from amp.engine.harmony import edits as E
            from amp.engine.harmony import state as ST
            from amp.project import workspace as W

            wav = work / "저장.wav"
            _material(wav, 6, 44100)
            r = self.analyze(wav, 6.0, device, work / "저장 캐시")
            folder = W.create_project(wav, work / "프로젝트들", "점검", audio_info={"duration": 6.0, "sample_rate": 44100, "channels": 2})
            project, _rep = folder.load_project()
            project.harmony = ST.HarmonyState().with_region(ST.region_from_result("region_001", r))
            folder.save(project)
            again, _r = W.open_folder(folder.root)
            back = again.load_project()[0].harmony.region("region_001")
            a, b = (v.voice_id for v in back.voices[:2])
            plan = E.plan_swap(back, a, b, 0.0, 6.0)
            if not plan.moved or plan.region is None:
                raise RuntimeError("다시 연 결과에서 성부를 교환하지 못함")
            try:
                self.analyze(wav, 6.0, device, work / "모델 없음", folder="")
            except Exception as e:  # noqa: BLE001
                return f"모델 폴더 없이 열고 편집함. 새 분석은 '{_failure(e)['error']}'로 알림 (내려받지 않음)"
            raise RuntimeError("모델 폴더가 없는데 분석이 됨")
        self.run("모델을 치운 뒤 기존 결과 열기·편집", REAL, go)

    def errors(self, work: Path, cuda: bool) -> None:
        """메모리 부족. GPU가 있으면 할당 한도를 낮춰 실제 할당 오류를 내고, 없으면 같은 예외를 꾸며 낸다. 둘 다 '모의'다."""
        wav = work / "메모리.wav"
        _material(wav, 6, 44100)
        job = {"folder": self.folder, "device": "cuda" if cuda else "cpu", "wav": str(wav), "repeat": 1}

        def judge(mode: str, want: str, text: str):
            k = _child(mode, job, work)
            if k.get("error") != want:
                raise RuntimeError(f"기대한 오류({want})가 아님: {k}")
            return f"{text} → '{want}'로 알림. CPU로 저절로 다시 돌리지 않음"
        if cuda:
            self.run("CUDA 메모리 부족 (할당 한도를 낮춤)", MOCK, lambda: judge("oom_limit", "oom_gpu", "이 프로세스의 GPU 한도를 1%로 낮춤"))
        self.run("CUDA 메모리 부족 (예외를 꾸밈)", MOCK, lambda: judge("oom_mock", "oom_gpu", "추론 중 torch.cuda.OutOfMemoryError"))
        if cuda:
            self.add("CUDA가 없을 때 CUDA를 고름", REAL, NOT_RUN, "이 컴퓨터에는 CUDA가 있음")
        else:
            def none():
                try:
                    self.analyze(wav, 6.0, "cuda", work / "없는 장치")
                except Exception as e:  # noqa: BLE001
                    if _failure(e)["error"] == "no_cuda":
                        return "CPU로 몰래 바꾸지 않고 알림"
                    raise
                raise RuntimeError("CUDA가 없는데 분석이 됨")
            self.run("CUDA가 없을 때 CUDA를 고름", REAL, none)

    def onednn(self, work: Path) -> None:
        """기본 설정에서 접근 위반이 났을 때만. 진단용 프로세스 하나에서 oneDNN을 끄고 같은 소리를 돌린다."""
        wav = work / f"소리 {min(self.seconds)}초.wav"
        k = _child("no_onednn", {"folder": self.folder, "device": "cpu", "wav": str(wav), "repeat": 1}, work)
        n = self.crashed["cpu"]
        if "times" in k:
            self.add("oneDNN을 끈 진단용 프로세스", REAL, OK, f"기본 설정에서는 접근 위반(3221225477) {n}회, oneDNN을 끄면 끝까지 실행됨. 앱의 설정은 바꾸지 않았음", exit_code=0)
        else:
            self.add("oneDNN을 끈 진단용 프로세스", REAL, FAIL, f"기본 설정과 같이 실패: {k.get('error')} (종료 코드 {k.get('exit_code')})", exit_code=k.get("exit_code"))


# --- 전체 -----------------------------------------------------------------------------------------

def _files(ckpt: str) -> dict:
    """건드리면 안 되는 것들의 지금 모습. 경로는 적지 않는다."""
    from importlib import metadata

    out: dict = {}
    for name in ("torch", "torchaudio"):
        try:
            d = metadata.distribution(name)
            rec = Path(str(d.locate_file(""))) / f"{d.metadata['Name']}-{d.version}.dist-info" / "RECORD"
            out[name] = [d.version, rec.stat().st_mtime_ns if rec.is_file() else None]
        except metadata.PackageNotFoundError:
            out[name] = None
    p = Path(ckpt) if ckpt else None
    out["roformer_checkpoint"] = [p.stat().st_size, p.stat().st_mtime_ns] if p is not None and p.is_file() else None
    return out


def _env(probe: dict) -> dict:
    from amp import __version__
    from amp.devtools.feature_check import is_wine
    from amp.devtools.gpu_check import nvidia_smi

    smi = nvidia_smi("driver_version,name,memory.total")
    return {"app": __version__, "os": platform.platform(), "machine": platform.machine(), "wine": is_wine(), "real_windows": os.name == "nt" and not is_wine(),
            "python": platform.python_version(), "cpus": os.cpu_count(), "torch": probe.get("torch"), "torch_cuda": probe.get("torch_cuda"), "cuda": bool(probe.get("cuda_available")),
            "gpu": probe.get("gpu_name"), "gpu_total_mb": probe.get("gpu_total_mb"), "gpu_free_mb": probe.get("gpu_free_mb"), "driver": smi[0] if smi else None,
            "torch_error": probe.get("torch_error") or probe.get("error")}


def run_all(folder: str, device: str = "both", seconds=SECONDS, repeat: int = REPEAT, ckpt: str = "", log=print) -> dict:
    """점검 전체. 결과 dict에는 아직 경로가 있을 수 있다. 파일에 쓰기 전에 scrub을 거친다."""
    from amp.devtools.windows_check import _probe
    from amp.engine.harmony import m0tet as M

    env = _env(_probe())
    f = M.inspect_folder(folder)
    why = "PyTorch가 없습니다. '추가 기능 설치'에서 보컬 분리를 설치하세요" if not env["torch"] else f.reason if f.state != M.FILES_OK else M.weights_issue(f)
    want = ("cpu", "cuda") if device in ("both", "auto") else (device,)
    todo = tuple(d for d in want if d == "cpu" or env["cuda"]) if not why else ()
    before = _files(ckpt)
    c = Check(f.path if not why else "", todo, seconds, repeat, log)
    for d in want:
        if d not in todo:
            text = why or "이 컴퓨터의 PyTorch가 CUDA를 쓰지 못합니다"
            for s in c.seconds:
                c.rows.append({"device": d, "seconds": s, "not_run": text})
            c.add(f"{d.upper()} 점검 전체", REAL, NOT_RUN, f"{text}. 명령: {COMMAND}")
    if todo:
        with tempfile.TemporaryDirectory(prefix="sonatlas 점검 ") as tmp:  # 한글과 공백이 든 경로에서 돌린다
            work = Path(tmp) / "한글 폴더"
            work.mkdir()
            for d in todo:
                for s in c.seconds:
                    c.timing(work, d, s)
                if all(r.get("error") for r in c.rows if r["device"] == d):
                    if d == "cpu" and c.crashed.get("cpu"):
                        c.onednn(work)
                    c.add(f"경계·취소·재실행 ({d.upper()})", REAL, NOT_RUN, "이 장치에서 분석이 한 번도 끝나지 않아 건너뜀")
                    continue
                c.edges(work, d)
                c.together(work, d, min(30, max(c.seconds)))
            live = [d for d in todo if any(not r.get("error") for r in c.rows if r["device"] == d)]
            c.broken(work, todo[0])
            c.errors(work, env["cuda"])
            if live:
                c.without_model(work, live[0])
    after = _files(ckpt)
    c.add("기존 PyTorch와 RoFormer 체크포인트", REAL, OK if before == after else FAIL,
          "점검 앞뒤의 버전·크기·수정 시각이 같음" + ("" if before["roformer_checkpoint"] else " (RoFormer 체크포인트는 고른 것이 없음)") if before == after else "점검 앞뒤가 다름")
    for m in MANUAL:
        c.checks.append({"name": m, "how": REAL, "status": NOT_RUN, "detail": "사람이 직접 확인"})
    return {"env": env, "seconds": list(c.seconds), "repeat": c.repeat, "rows": c.rows, "checks": c.checks, "command": COMMAND}


def text(rep: dict) -> str:
    """사람이 읽는 표. 실제와 모의를 나눈다."""
    e = rep["env"]
    f = lambda x, d=2: "-" if x is None else f"{x['median']:.{d}f} ({x['min']:.{d}f}~{x['max']:.{d}f})" if isinstance(x, dict) else f"{x:.{d}f}"  # noqa: E731
    mb = lambda x: "-" if x is None else f"{x:,.0f}"  # noqa: E731
    where = "실제 Windows" if e["real_windows"] else "Wine (실제 Windows 아님)" if e["wine"] else "Windows 아님"
    lines = ["M0TET 실기기 점검 (합성 소리로 동작과 시간만 확인, 정확도 평가 아님)",
             f"환경: {where} · {e['os']} · 앱 {e['app']} · Python {e['python']} · PyTorch {e['torch'] or '없음'} (CUDA {e['torch_cuda'] or '없음'}) · 드라이버 {e['driver'] or '-'}",
             f"GPU: {e['gpu'] or '없음'}" + (f" · 시작할 때 남은 메모리 {e['gpu_free_mb']}/{e['gpu_total_mb']}MB" if e["gpu"] else ""), "",
             f"시간(초). 반복 {rep['repeat']}회의 중앙값 (최소~최대)",
             "장치 | 구간 | 최초 | 매번 불러오는 반복 | 그중 불러오기 | 메모리에 둔 반복 | 캐시 적중 | 최대 RAM(MB) | VRAM 할당/예약(MB) | 시작 전 GPU 사용(MB)"]
    for r in rep["rows"]:
        head = f"{r['device'].upper()} | {r['seconds']}초 | "
        if r.get("not_run"):
            lines.append(head + f"미실행: {r['not_run']}")
        elif r.get("error"):
            lines.append(head + f"실패: {r['error']} · 종료 코드 {r.get('exit_code')} · {r['message']}")
        else:
            lines.append(head + " | ".join([f(r["first_s"]), f(r["again_s"]), f(r["load_s"]), f(r.get("resident_s")), f(r["cache_hit_s"]), mb(r["ram_peak_mb"]),
                                            f"{mb(r['vram_allocated_mb'])}/{mb(r['vram_reserved_mb'])}", mb(r["gpu_used_before_mb"])]))
    for how, title in ((REAL, "실제로 돌린 항목"), (MOCK, "모의로 일으킨 오류 (실제 장비에서 난 오류가 아님)")):
        lines += ["", title]
        lines += [f"- [{c['status']}] {c['name']}" + (f": {c['detail']}" if c["detail"] else "") + (f" · 종료 코드 {c['exit_code']}" if c.get("exit_code") else "")
                  for c in rep["checks"] if c["how"] == how]
    return "\n".join(lines) + "\n"


# --- 점검용 작업 프로세스 ----------------------------------------------------------------------------

def _child_main(path: str) -> int:
    job = json.loads(Path(path).read_text(encoding="utf-8"))
    out: dict = {}
    try:
        import soundfile as sf
        import torch

        from amp.engine.harmony import m0tet_model as MM
        from amp.engine.worker import _peak_rss_mb

        y, sr = sf.read(job["wav"], dtype="float32")
        y = y.mean(axis=1)
        mode, dev = job["mode"], job["device"]
        if mode == "no_onednn":
            torch.backends.mkldnn.set_flags(False)  # 이 프로세스에서만
        if mode in ("oom_limit", "oom_mock"):
            if mode == "oom_limit":
                torch.cuda.set_per_process_memory_fraction(0.01)
            else:
                def full(*_a, **_k):
                    raise torch.cuda.OutOfMemoryError("CUDA out of memory (모의)")
                MM.pick_device, MM.load, MM.transcribe = (lambda want="auto": "cuda"), (lambda folder, device="cpu": None), full
            MM.run(job["folder"], y, sr, "cuda")
            out = {"error": "", "message": "오류가 나지 않음"}
        else:
            t = time.perf_counter()
            net = MM.load(job["folder"], MM.pick_device(dev))
            out["load_s"], out["times"] = round(time.perf_counter() - t, 3), []
            for _ in range(job["repeat"] + 1):
                t = time.perf_counter()
                MM.transcribe(net, y, sr)
                out["times"].append(time.perf_counter() - t)
            out["ram_peak_mb"] = _peak_rss_mb()
            if dev == "cuda":
                out["allocated_mb"], out["reserved_mb"] = (round(g() / 2**20, 1) for g in (torch.cuda.max_memory_allocated, torch.cuda.max_memory_reserved))
    except Exception as e:  # noqa: BLE001
        out = {"error": getattr(e, "code", type(e).__name__), "message": str(e)[:300]}
    Path(job["out"]).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--child":
        raise SystemExit(_child_main(sys.argv[2]))
    print("scripts/windows_check.py --m0tet-check로 실행하세요.")
