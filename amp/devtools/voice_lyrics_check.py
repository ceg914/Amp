"""성부별 가사 작업의 실기기 점검 (v0.7.6). windows_check.py --lyrics-check가 부른다. '추가 기능 설치' 창에서는 k를 고른다.

    python scripts/windows_check.py --lyrics-check
    python scripts/windows_check.py --lyrics-check --device cuda --seconds 10 30 60

분리 모델은 부르지 않는다. 손으로 만든 두 성부의 파형을 분리 보관본과 같은 모양으로 놓고, 앱과 같은 길(VoiceInput → 작업 프로세스 → 초안)로 돌린다.
합성 배음이라 말이 들어 있지 않다. **받아쓴 글자는 뜻이 없고 정확도는 재지 않는다.** Whisper의 시간은 소리의 내용에 따라 달라지므로 실제 노래의 시간과 다를 수 있다.

- 장치마다 10·30·60초: 인식과 시간 맞추기의 최초·반복·보관본 다시 쓰기 시간, 최대 RAM, VRAM. 두 성부를 차례로 돌린 시간
- 취소한 뒤 다시 실행, 한 성부가 실패해도 나머지가 남는지, GPU 메모리 부족 뒤 다시 실행 (모의)
- 모델이 없을 때 받지 않고 멈추는지, 그때도 직접 입력·연결·저장·내보내기가 되는지
- 초안만 만들었을 때 작업본이 그대로인지, 저장하고 다시 열어 같은지
아무것도 내려받지 않는다. 가중치가 없으면 그 항목은 '미실행'으로 남긴다."""

from __future__ import annotations

import tempfile
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from amp.devtools.m0tet_check import FAIL, MOCK, NOT_RUN, OK, REAL, Check, _env, _failure, _stat, scrub

SECONDS, REPEAT, SR = (10, 30, 60), 2, 44100
COMMAND = "python scripts/windows_check.py --lyrics-check"
TEXT = "가나다라마바사아 자차카타파하 "
MANUAL = ("0.7.5.2 위에 덮어 설치한 뒤 기존 프로젝트의 가사·발음·잠금이 그대로인지", "실제 노래에서 성부를 고르고 '이 소리 듣기'로 맞는 성부인지 확인하기", "인식 초안의 줄을 눌러 반복해 들으며 고르기, 실행 취소와 다시 실행",
          "발음대로 내보낸 USTX·UFData를 OpenUtau와 VOX Factory에서 열기")


def waves(seconds: float) -> np.ndarray:
    """슬롯 5개. 앞의 두 슬롯에 0.4초 소리와 0.1초 쉼이 되풀이된다."""
    t = np.arange(int(seconds * SR)) / SR
    gate = np.clip(np.minimum(t % 0.5, 0.4 - t % 0.5) / 0.02, 0, 1)
    out = np.zeros((5, len(t)), np.float32)
    for k, root in enumerate((330.0, 220.0)):
        hz = root * 2 ** (np.array([0, 2, 4, 5, 7, 4, 2, 0])[(t / 0.5).astype(int) % 8] / 12)
        ph = 2 * np.pi * np.cumsum(hz) / SR
        out[k] = 0.12 * gate * sum(0.8 ** h * np.sin((h + 1) * ph) for h in range(12))
    return out


def world(root: Path, seconds: float):
    """(보관본, 성부 둘에 가사를 넣은 구간, 슬롯 대응)."""
    from amp.core.model import Note
    from amp.engine.harmony import analysis as HA
    from amp.engine.harmony import separate as SP
    from amp.engine.harmony import state as ST
    from amp.engine.harmony import vespa as V
    from amp.lyrics import guard as GD
    from amp.lyrics.model import LyricsState
    from amp.project import separation_store as SS

    y, n = waves(seconds), int(seconds * 100) + 1
    voices, regions = [], []
    text = (TEXT * int(seconds))[: int(seconds * 2)].strip()
    for k in range(2):
        notes = tuple(Note(f"v{k}n{i}", 0.5 * i, 0.5 * i + 0.4, (64, 57)[k] + (0, 2, 4, 5, 7, 4, 2, 0)[i % 8]) for i in range(int(seconds * 2)))
        f0 = np.where((np.arange(n) % 50) < 40, (330.0, 220.0)[k], np.nan).astype(np.float32)
        voices.append(HA.AutoVoice(f"f0v{k}", f"Voice {k + 1:02d}", f0, np.ones(n, np.float32), np.zeros(n, np.uint8), notes, {}))
        regions.append(ST.Voice(f"voice_{k}", f"성부 {k + 1}", notes=notes, lyrics=GD.set_text(LyricsState(), text)))
    meta = {"model": {"id": "check", "name": "점검"}, "slots": [{"slot": k, "voice_id": f"f0v{k}"} for k in range(2)]}
    tmp = SS.begin(root)
    files, mix = SP.write(tmp, y, HA.RegionResult("check", 0.0, seconds, 0, tuple(voices), meta=meta), SR, y.sum(0))
    slots = [{"slot": i, "voiced_s": seconds, "active": True, "sounding": i < 2, "reason": "", "mean_voicing": 0.9, "peak": float(np.abs(y[i]).max()), "rms_db": -20.0, **f} for i, f in enumerate(files)]
    s = SS.publish(tmp, {"schema": SS.SCHEMA, "created": "2026-01-01T00:00:00+00:00", "region_id": "region_001", "start": 0.0, "end": float(seconds), "key": SP.key_of("c" * 64, 0.0, seconds),
                         "input": {"kind": "vocals", "id": "check", "hash": "c" * 64, "label": "점검용 합성음"}, "source_sha256": "c" * 64, "model": V.record(), "mix": mix, "sample_rate": SR, "frames": y.shape[1],
                         "window": {"selection": [0, y.shape[1]]}, "device": "cpu", "timing": {}, "resources": {}, "slots": slots, "doubts": [], "joins": [], "slot_perms": [], "residual_db": -60.0, "input_rms_db": -20.0}, root)
    return s, ST.HarmonyRegion("region_001", "점검", 0.0, float(seconds), tuple(regions)), {"voices": {0: "voice_0", 1: "voice_1"}, "auto": False}


class Counter:
    """작업 프로세스를 부르는 자리. 부른 횟수와 자원을 적는다. before: 부르기 전에 할 일."""

    def __init__(self, before=None) -> None:
        self.calls, self.res, self.before = [], [], before

    def __call__(self, command, args, *rest):
        from amp.engine.worker_client import run_worker

        assert command == "ctc_align" or args.get("allow_download") is False, "내려받지 않는다는 표시가 없음"
        self.calls.append(command)
        if self.before:
            self.before(command)
        return run_worker(command, args, *rest)


class LyricsCheck(Check):
    def __init__(self, whisper: str, mms: str, model: str, have: dict, devices, seconds=SECONDS, repeat: int = REPEAT, log=print) -> None:
        super().__init__("", devices, seconds, repeat, log)
        self.whisper, self.mms, self.model, self.have = whisper, mms, model, have

    def options(self, root: Path, device: str, **k):
        from amp.engine.harmony import voice_lyrics as VLY

        return VLY.Options(self.whisper, self.mms, str(root / "cache"), language="ko", model=self.model, device=device, numba_cache_dir=str(root / "numba"), **k)

    @staticmethod
    def inp(s, region, m, k: int = 0):
        from amp.engine.harmony import voice_input as VI

        return replace(VI.resolve(region, f"voice_{k}", s, m), confirmed=True)

    def timing(self, work: Path, device: str, seconds: int) -> None:
        from amp.engine.harmony import voice_lyrics as VLY
        from amp.lyrics import engine as LE

        root = work / f"가사 {device} {seconds}"
        s, region, m = world(root / "harmony", seconds)
        for kind in ("인식", "시간 맞추기"):
            row: dict = {"device": device, "seconds": seconds, "job": kind}
            self.rows.append(row)
            need = "asr" if kind == "인식" else "mms"
            if not self.have[need]:
                row["not_run"] = f"{'Whisper' if need == 'asr' else 'MMS_FA'} 가중치가 없음"
                continue

            def once(fresh: bool, k: int = 0, kind=kind):
                run, opt = Counter(), self.options(root, device, use_cache=not fresh, then_align=False)
                i, t = self.inp(s, region, m, k), time.perf_counter()
                eng = LE.LyricsEngine(run)
                d = VLY.recognize(i, region.voices[k], region, opt, engine=eng) if kind == "인식" else VLY.align(i, region.voices[k], region, opt, engine=eng)
                return time.perf_counter() - t, d, run

            try:
                first, d, _r = once(False)  # 보관한 것이 없으므로 계산하고 보관한다
                again = [once(True) for _ in range(self.repeat)]
                hits = [once(False) for _ in range(self.repeat)]
                two = first + once(False, 1)[0]
            except Exception as e:  # noqa: BLE001
                row.update(_failure(e))
                self.log(f"[{FAIL}] {device.upper()} {seconds}초 {kind}: {scrub(row['message'])}")
                continue
            st = [x for _t, y, _r in [(first, d, None), *again] if (x := self._stats(y))]
            top = lambda *k, st=st: max((v for x in st for q in k if (v := x.get(q))), default=None)  # noqa: E731
            gb = lambda v: None if v is None else round(v / 2**20, 1)  # noqa: E731
            row.update(first_s=round(first, 2), again_s=_stat([t for t, _d, _r in again]), cache_hit_s=_stat([t for t, _d, _r in hits]), two_s=round(two, 2), used_device=d.info.get("device") or d.info.get("aligner_info", {}).get("device", ""),
                       ram_peak_mb=top("peak_rss_mb"), vram_allocated_mb=top("gpu_peak_mb") or gb(top("gpu_peak_bytes")), vram_reserved_mb=top("gpu_reserved_mb") or gb(top("gpu_reserved_peak_bytes")))
            if any(c in ("asr", "emissions") for _t, _d, r in hits for c in r.calls):
                row["message"] = "보관한 결과를 다시 쓰지 못함"
            self.log(f"[{OK}] {device.upper()} {seconds}초 {kind}: 최초 {first:.1f}초, 반복 {row['again_s']['median']:.1f}초, 다시 쓰기 {row['cache_hit_s']['median']:.2f}초, 두 성부 {two:.1f}초")

    @staticmethod
    def _stats(d) -> dict:
        """작업 프로세스가 적어 둔 메모리. 인식이면 인식의 것, 시간 맞추기면 정렬 모델의 것."""
        rec = d.lyrics.recognition
        return dict((rec.settings.get("stats") if rec is not None else (d.info.get("aligner_info") or {}).get("stats")) or {})

    def items(self, work: Path, device: str) -> None:
        """시간이 아니라 동작을 본다. 실제 모델로 10초."""
        from amp.core.errors import AnalysisCancelled
        from amp.engine.context import CancelToken
        from amp.engine.harmony import state as ST
        from amp.engine.harmony import voice_jobs as VJ
        from amp.engine.harmony import voice_lyrics as VLY
        from amp.lyrics import draft as DR
        from amp.lyrics import engine as LE
        from amp.project import harmony_io as HIO
        from amp.project import voice_lyrics as VS

        D = device.upper()
        kind = DR.ALIGN if self.have["mms"] else DR.ASR
        root = work / f"동작 {device}"
        s, region, m = world(root / "harmony", 10)

        def jobs(sub: str, **k):
            return [VJ.Job(kind, self.inp(s, region, m, i), region, replace(self.options(root / sub, device), **k)) for i in (0, 1)]

        def cancel():
            token, out = CancelToken(), []
            run = Counter(lambda _c: token.cancel() if len(run.calls) > 2 else None)  # 둘째 성부의 작업을 부르는 때
            try:
                VJ.run(jobs("취소"), root / "harmony", out, token=token, engine=LE.LyricsEngine(run))
                raise RuntimeError(out[0].text() if out[0].state == VJ.FAILED else "취소가 듣지 않음")  # 모델이 돌지 않은 것을 취소의 문제로 적지 않는다
            except AnalysisCancelled:
                pass
            if [o.state for o in out] != [VJ.DONE, VJ.CANCELLED] or len(VS.listing(root / "harmony", region.region_id)) != 1:
                raise RuntimeError(f"취소한 뒤의 초안이 맞지 않음: {[o.state for o in out]}")
            again: list = []
            VJ.run(jobs("취소"), root / "harmony", again, engine=LE.LyricsEngine(Counter()))
            if [o.state for o in again] != [VJ.DONE] * 2:
                raise RuntimeError("; ".join(o.text() for o in again))
            return "끝난 첫 성부의 초안은 남고, 다시 실행하니 두 성부 모두 끝남"
        self.run(f"둘째 성부에서 취소한 뒤 다시 실행 ({D})", REAL, cancel)

        def oom():
            from amp.core.errors import AnalysisError

            def full(_c):
                if len(run.calls) == 1:
                    e = AnalysisError("GPU 메모리가 부족합니다. (모의)")
                    e.code = "oom_gpu"
                    raise e
            run, out = Counter(full), []
            VJ.run(jobs("부족"), root / "harmony", out, engine=LE.LyricsEngine(run))
            if [o.state for o in out] != [VJ.FAILED, VJ.DONE]:
                raise RuntimeError("; ".join(o.text() for o in out))
            return f"첫 성부만 실패({out[0].code}), 둘째 성부는 끝남"
        self.run(f"첫 성부의 GPU 메모리 부족 ({D})", MOCK, oom)

        def reopen():
            state = ST.HarmonyState((region,), region.region_id)
            HIO.save(root / "harmony", state)
            out: list = []
            VJ.run(jobs("다시 열기")[:1], root / "harmony", out, engine=LE.LyricsEngine(Counter()))
            if out[0].state != VJ.DONE:
                raise RuntimeError(out[0].text())  # 초안이 없으면 다시 열어 볼 것도 없다
            back = HIO.load(root / "harmony", []).region(region.region_id)
            if [v.lyrics for v in back.voices] != [v.lyrics for v in region.voices] or [v.notes for v in back.voices] != [v.notes for v in region.voices]:
                raise RuntimeError("초안만 만들었는데 작업본이 바뀜")
            return f"작업본 그대로, 초안 {len(VS.listing(root / 'harmony', region.region_id))}개를 다시 읽음"
        self.run(f"초안 저장과 다시 열기 ({D})", REAL, reopen)
        self.run(f"경계 검토 (모델 없음, {D})", REAL, lambda: f"제안 {len(VLY.check_bounds(self.inp(s, self._timed(region), m), self._timed(region).voices[0], self._timed(region)).items)}곳")

    @staticmethod
    def _timed(region):
        from amp.lyrics import linking, ops

        v = region.voices[0]
        st = v.lyrics
        for x, n in zip(st.text.syllables, v.notes):
            st = linking.set_links(ops.set_times(st, {x.id: (n.start, n.end)}), x.id, [n.id])
        return region.with_voice(replace(v, lyrics=st))

    def without_models(self, work: Path) -> None:
        """가중치 폴더가 비었을 때. 받지 않고 멈추고, 손으로 하는 일은 된다."""
        from amp.core.errors import AmpError
        from amp.core.tempo import TempoMap
        from amp.engine.harmony import state as ST
        from amp.engine.harmony import voice_lyrics as VLY
        from amp.export import harmony_export as X
        from amp.project import harmony_io as HIO

        root = work / "모델 없음"
        s, region, m = world(root / "harmony", 10)

        def stop():
            empty = root / "빈 폴더"
            empty.mkdir()
            opt = VLY.Options(str(empty), str(empty), None, language="ko", model="turbo", device="cpu")
            said = []
            for f in (VLY.recognize, VLY.align):
                try:
                    f(self.inp(s, region, m), region.voices[0], region, opt)
                except AmpError as e:
                    said.append(str(getattr(e, "code", "")))
            if len(said) != 2 or any(p.is_file() for p in empty.rglob("*")):
                raise RuntimeError(f"받지 않고 멈추지 않음: {said}")
            return "두 작업 모두 받지 않고 멈춤 (" + ", ".join(said) + ")"
        self.run("가중치가 없을 때 받지 않고 멈춤", REAL, stop)

        def manual():
            r = self._timed(region)
            HIO.save(root / "harmony", ST.HarmonyState((r,), r.region_id))
            back = HIO.load(root / "harmony", []).region(r.region_id)
            if back.voices[0].lyrics != r.voices[0].lyrics:
                raise RuntimeError("저장하고 다시 연 가사가 다름")
            files = X.build_package(X.prepare(back, TempoMap.constant(120.0), X.HarmonyExportOptions(), 10.0, "점검"), ("ustx", "midi", "ufdata", "musicxml", "json", "csv", "lrc"))
            return f"직접 넣은 가사와 음표 연결 {len(back.voices[0].lyrics.alignment.links)}개를 저장·다시 열기, 내보낸 파일 {len(files)}개"
        self.run("모델 없이 직접 입력·연결·저장·내보내기", REAL, manual)


def run_all(models_dir: str = "", device: str = "both", seconds=SECONDS, repeat: int = REPEAT, model: str = "turbo", log=print) -> dict:
    from amp.devtools.windows_check import _probe
    from amp.app.session import app_data_dir
    from amp.lyrics import asr, mms

    env = _env(_probe())
    whisper, align = (str(Path(models_dir) / n) if models_dir else app_data_dir("models", n) for n in ("whisper", "mms"))
    have = {"asr": asr.model_downloaded(model, whisper), "mms": mms.is_downloaded(align)}
    why = "" if env["torch"] else "PyTorch가 없습니다. '추가 기능 설치'에서 가사 인식을 설치하세요"
    if not why and not any(have.values()):
        why = "Whisper와 MMS_FA 가중치가 없습니다. 앱에서 가사 인식을 한 번 실행해 받아 두세요"
    want = ("cpu", "cuda") if device in ("both", "auto") else (device,)
    todo = tuple(d for d in want if d == "cpu" or env["cuda"]) if not why else ()
    c = LyricsCheck(whisper, align, model, have, todo, seconds, repeat, log)
    for d in want:
        if d not in todo:
            text = why or "이 컴퓨터의 PyTorch가 CUDA를 쓰지 못합니다"
            c.rows += [{"device": d, "seconds": s, "job": j, "not_run": text} for s in c.seconds for j in ("인식", "시간 맞추기")]
            c.add(f"{d.upper()} 점검 전체", REAL, NOT_RUN, f"{text}. 명령: {COMMAND}")
    with tempfile.TemporaryDirectory(prefix="sonatlas 점검 ") as tmp:
        work = Path(tmp) / "한글 폴더"
        work.mkdir()
        for d in todo:
            for s in c.seconds:
                c.timing(work, d, s)
            c.items(work, d)
        c.without_models(work)
    for m in MANUAL:
        c.checks.append({"name": m, "how": REAL, "status": NOT_RUN, "detail": "사람이 직접 확인"})
    return {"env": env, "seconds": list(c.seconds), "repeat": c.repeat, "model": model, "have": have, "rows": c.rows, "checks": c.checks, "command": COMMAND}


def text(rep: dict) -> str:
    e = rep["env"]
    f = lambda x, d=2: "-" if x is None else f"{x['median']:.{d}f} ({x['min']:.{d}f}~{x['max']:.{d}f})" if isinstance(x, dict) else f"{x:.{d}f}"  # noqa: E731
    mb = lambda x: "-" if x is None else f"{x:,.0f}"  # noqa: E731
    where = "실제 Windows" if e["real_windows"] else "Wine (실제 Windows 아님)" if e["wine"] else "Windows 아님"
    lines = ["성부별 가사 실기기 점검 (말이 없는 합성음으로 동작과 시간만 확인, 정확도 평가 아님)",
             f"환경: {where} · {e['os']} · 앱 {e['app']} · Python {e['python']} · PyTorch {e['torch'] or '없음'} (CUDA {e['torch_cuda'] or '없음'}) · CPU {e['cpus']}개 · 드라이버 {e['driver'] or '-'}",
             f"GPU: {e['gpu'] or '없음'}" + (f" · 시작할 때 남은 메모리 {e['gpu_free_mb']}/{e['gpu_total_mb']}MB" if e["gpu"] else ""),
             f"가중치: Whisper {rep['model']} {'있음' if rep['have']['asr'] else '없음'}, MMS_FA {'있음' if rep['have']['mms'] else '없음'}", "",
             f"시간(초). 반복 {rep['repeat']}회의 중앙값 (최소~최대). 실행할 때마다 모델을 새로 불러온다. 소리의 내용이 다르면 인식 시간도 다르다",
             "장치 | 구간 | 작업 | 최초 | 반복 | 보관본 다시 쓰기 | 두 성부 차례로 | 최대 RAM(MB) | VRAM 할당/예약(MB)"]
    for r in rep["rows"]:
        head = f"{r['device'].upper()} | {r['seconds']}초 | {r['job']} | "
        if r.get("not_run"):
            lines.append(head + "미실행: " + r["not_run"])
        elif r.get("error"):
            lines.append(head + f"실패: {r['error']} · 종료 코드 {r.get('exit_code')} · {r['message']}")
        else:
            lines.append(head + " | ".join([f(r["first_s"]), f(r["again_s"]), f(r["cache_hit_s"]), f(r["two_s"]), mb(r["ram_peak_mb"]), f"{mb(r['vram_allocated_mb'])}/{mb(r['vram_reserved_mb'])}"]) + (f" · {r['message']}" if r.get("message") else ""))
    for how, title in ((REAL, "실제로 돌린 항목"), (MOCK, "모의로 일으킨 오류 (실제 장비에서 난 오류가 아님)")):
        lines += ["", title]
        lines += [f"- [{x['status']}] {x['name']}" + (f": {x['detail']}" if x["detail"] else "") for x in rep["checks"] if x["how"] == how]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(f"{COMMAND}로 실행하세요.")
