"""성부 음원 분리의 실기기 점검 (v0.7.5, v0.7.5.1에서 30초 경계의 두 이음 방식, v0.7.5.2에서 경계 보정본과 저장본에서 되찾기). windows_check.py --separation-check가 부른다. '추가 기능 설치' 창에서는 v를 고른다.

    python scripts/windows_check.py --separation-check                      모델 관리에서 고른 두 폴더로
    python scripts/windows_check.py --separation-check --vespa-transcriber "<PQ-STFT 폴더>" --vespa-head "<head 폴더>"

m0tet_check와 같은 틀이다. 합성음만 쓰고, '실제'와 '모의'를 나누고, 돌리지 못한 것은 '미실행'으로 남긴다. 음질은 재지 않는다.

- CPU와 CUDA에서 10·30·60·120초: 최초 실행, 앱처럼 매번 불러오는 반복(3회 이상), 보관한 결과를 다시 쓰는 시간. 불러오기·추론·파일 쓰기 시간, 최대 RAM, VRAM 할당/예약, 출력 크기.
  30초가 넘는 길이는 공식 방식과 겹쳐 잇기를 따로 재고, 이은 자리의 클릭 수도 적는다 (30초 이하는 두 방식의 결과가 같다)
  겹쳐 잇기는 최종 평가에서 채택하지 않아 앱에서 고를 수 없다. 실제 장치에서도 같은 값이 나오는지 보려고 점검에만 남겼다
- 30초가 넘는 길이마다 보관한 결과로 경계 보정본을 만든다: 최초·반복 3회·다시 쓰기 시간, 앞뒤 클릭 수, 모델을 부른 횟수(0이어야 한다), 고친 구간 밖에서 바뀐 표본(0이어야 한다),
  늘어난 RAM과 파일 크기. 보정본을 저장·다시 읽기·내보내기 하고, 원본 파일이 그대로인지 본다. 튀는 자리가 없으면 일부러 튀게 만든 사본으로 한 번 더 잰다 (모의)
- 화음 작업본을 구버전이 덮어쓴 모양으로 꾸며 놓고 바로 앞의 저장본에서 고친 음표를 되찾는다 (모델 없이도 돈다)
- 저장한 WAV를 다시 읽어 길이와 해시, 30초 경계와 짧은 마지막 조각, 44.1·48kHz
- 로컬 RoFormer 바로 뒤와 M0TET linear 바로 뒤의 연속 실행, 취소한 뒤 다시 실행, 강제 종료 뒤 다시 실행, 메모리 부족 뒤 다시 실행
- 한쪽 폴더가 없을 때, linear만 있을 때, 손상된 복사본, 모델을 치운 뒤 듣기·내보내기
- 접근 위반(3221225477)이 나면 진단용 프로세스 하나에서만 oneDNN을 끄고 견준다. 앱과 시스템의 설정은 바꾸지 않는다
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from amp.devtools.m0tet_check import (ACCESS_VIOLATION, FAIL, MOCK, NOT_RUN, OK, REAL, REPEAT, Check, _code, _env, _failure, _files, _input, _material, _python,
                                      _stat, scrub)
from amp.engine.harmony import joins as J

SECONDS = (10, 30, 60, 120)
NAMES = {J.OFFICIAL: "공식 (앱)", J.OVERLAP: "겹쳐 잇기 (평가용)"}
COMMAND = 'python scripts/windows_check.py --separation-check --vespa-transcriber "<PQ-STFT 폴더>" --vespa-head "<head 폴더>"'
MANUAL = ("0.7.5.1 위에 덮어 설치한 뒤 기존 프로젝트와 모델 폴더 설정이 그대로인지", "분리한 성부를 실제 스피커로 듣기, 솔로·음소거·구간 반복·합산 전환", "30초가 넘는 구간을 분리해 이은 자리의 딱 소리를 듣고, 경계 보정본(B)과 같은 자리에서 견주기", "실제 노래의 보컬에서 성부가 섞이거나 뒤바뀐 자리 들어 보기",
          "내보낸 WAV를 다른 프로그램에서 열기")


def _child(mode: str, job: dict, work: Path) -> dict:
    f, out = work / f"sep_{mode}.json", work / f"sep_{mode}.out.json"
    f.write_text(json.dumps({**job, "mode": mode, "out": str(out)}, ensure_ascii=False), encoding="utf-8")
    out.unlink(missing_ok=True)
    r = _python(["-m", "amp.devtools.voice_sep_check", "--child", str(f)])
    if out.is_file():
        return json.loads(out.read_text(encoding="utf-8"))
    return {"error": "crashed", "exit_code": _code(r.returncode), "message": (r.stderr or "").strip()[-300:]}


def began(line: bytes) -> bool:
    """작업 프로세스의 알림 한 줄이 '추론을 시작했다'인가 ('성부 음원 분리 1/2'). 오류 줄에 든 경로의 '1/'은 세지 않는다."""
    try:
        ev = json.loads(line)
    except ValueError:
        return False
    return isinstance(ev, dict) and ev.get("event") == "progress" and re.search(r" \d+/\d+$", str(ev.get("message") or "")) is not None


class SepCheck(Check):
    def __init__(self, transcriber: str, head: str, devices, seconds=SECONDS, repeat: int = REPEAT, linear: str = "", model_files: dict | None = None, log=print) -> None:
        super().__init__("", devices, seconds, repeat, log)
        self.t, self.h, self.linear, self.model_files = transcriber, head, linear, model_files or {}
        self.fixes: list[dict] = []  # 경계 보정본의 시간표

    def separate(self, wav: Path, seconds: float, device: str, store: Path, *, force: bool = True, token=None, progress=None, folders=None, **method):
        from amp.engine.harmony import separate as SP
        from amp.engine.worker_client import run_worker

        store.mkdir(parents=True, exist_ok=True)
        t, h = folders if folders is not None else (self.t, self.h)
        return SP.run_separation(_input(wav, seconds, wav.stem.encode().hex()), 0.0, seconds, store, run_worker, t, h, device, "", progress, token, str(store / "numba"), force, **method)

    # --- 시간표 ---

    def timing(self, work: Path, device: str, seconds: int, method: str = J.OFFICIAL) -> None:
        from amp.devtools.gpu_check import gpu_used_mb
        from amp.devtools.voice_sep_score import CLICK_RATIO, click

        wav, base = work / f"소리 {seconds}초.wav", work / f"분리 {device} {seconds} {method}"
        if not wav.exists():
            _material(wav, seconds, 44100)
        how = {"method": method} if method != J.OFFICIAL else {}
        row: dict = {"device": device, "seconds": seconds, "join": method, "gpu_used_before_mb": gpu_used_mb() if device == "cuda" else None}
        self.rows.append(row)

        def once(force: bool):
            t = time.perf_counter()
            s = self.separate(wav, seconds, device, base, force=force, **how)
            return time.perf_counter() - t, s

        try:
            first, s = once(True)
            again = [once(True) for _ in range(self.repeat)]
            hits = [once(False) for _ in range(self.repeat)]
        except Exception as e:  # noqa: BLE001
            row.update(_failure(e))
            if row.get("exit_code") == ACCESS_VIOLATION:
                self.crashed[device] = self.crashed.get(device, 0) + 1
            self.log(f"[{FAIL}] {device.upper()} {seconds}초 {NAMES[method]}: {scrub(row['message'])} (종료 코드 {row.get('exit_code')})")
            return
        res = [x.meta["resources"] for _t, x in [(first, s), *again]]
        top = lambda k: max((x[k] for x in res if x.get(k) is not None), default=None)  # noqa: E731
        runs = [x.meta["timing"] for _t, x in again]
        row.update(used_device=s.meta["device"], sounding=sum(x["sounding"] for x in s.slots), first_s=round(first, 3), again_s=_stat([t for t, _s in again]),
                   cache_hit_s=_stat([t for t, _s in hits]), **{k: _stat([m[k] for m in runs]) for k in ("load_s", "infer_s", "write_s")},
                   ram_peak_mb=top("peak_rss_mb"), vram_allocated_mb=top("gpu_peak_mb"), vram_reserved_mb=top("gpu_reserved_mb"),
                   output_mb=round(sum(p.stat().st_size for p in s.folder.iterdir()) / 1e6, 1))
        at = [j["sample"] for j in s.meta["joins"]]
        row.update(joins=len(at), clicked=sum(any(click(y, a, s.sample_rate) > CLICK_RATIO for y in map(s.read, range(len(s.slots)))) for a in at))
        known = {x.sid for _t, x in again} | {s.sid}
        if not all(x.sid in known for _t, x in hits):
            row["message"] = "보관한 결과를 다시 쓰지 못함"
        g = row["again_s"]
        self.log(f"[{OK}] {device.upper()} {seconds}초 {NAMES[method]}: 최초 {row['first_s']:.2f}초, 반복 {g['median']:.2f}초({g['min']:.2f}~{g['max']:.2f}), 다시 쓰기 {row['cache_hit_s']['median']:.2f}초, 이은 자리 {row['joins']}곳 중 클릭 {row['clicked']}곳")

    def fixing(self, work: Path, device: str, seconds: int) -> None:
        """timing이 보관한 공식 결과의 30초 경계를 고친다. 모델을 부르면 실패로 적는다. 튀는 자리가 없으면 고칠 것이 없으므로, 일부러 튀게 만든 사본으로 시간·메모리·크기를 잰다 (모의)."""
        from amp.project import separation_store as SS

        store = work / f"분리 {device} {seconds} {J.OFFICIAL}"
        found = lambda root: next(x for x in SS.listing(root) if x.meta["joins"])  # noqa: E731
        self._fix(f"경계 보정본 {seconds}초 ({device.upper()})", REAL, lambda: found(store), work / f"보정 내보내기 {device} {seconds}", device, seconds)
        if self.fixes and self.fixes[-1]["clicked"] == 0 and self.checks[-1]["status"] == OK:
            self._fix(f"경계 보정본 {seconds}초, 튀게 만든 사본 ({device.upper()})", MOCK, lambda: self._jumped(found(store), work / f"튀는 사본 {device} {seconds}"), work / f"사본 내보내기 {device} {seconds}", device, seconds)

    @staticmethod
    def _jumped(s, root: Path):
        """분리 결과의 사본. 경계마다 큰 두 슬롯에 0.05초 만에 줄어드는 단차를 더하고 빼서 튀게 한다. 두 슬롯의 합은 그대로다."""
        import soundfile as sf

        from amp.engine.harmony import repair as RP
        from amp.project import separation_store as SS

        at = RP.bounds_of(s)
        pair = sorted(range(len(s.slots)), key=lambda i: -s.slots[i]["rms_db"])[:2]
        step = np.zeros(s.frames, np.float32)
        for u, v in zip(at, [*at[1:], s.frames]):
            step[u:v] = 0.3 * np.abs(s.read(pair[0])).max() * np.exp(-np.arange(v - u) / (0.05 * s.sample_rate))
        to = root / s.folder.parent.name / s.folder.name
        shutil.copytree(s.folder, to)
        meta = json.loads((to / "meta.json").read_text(encoding="utf-8"))
        for i, sign in zip(pair, (1, -1)):
            f = to / meta["slots"][i]["file"]
            sf.write(f, s.read(i) + sign * step, s.sample_rate, format="WAV", subtype="FLOAT")
            meta["slots"][i] |= {"sha256": hashlib.sha256(f.read_bytes()).hexdigest(), "bytes": f.stat().st_size}
        (to / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        return SS.load(to)

    def known_click(self, work: Path, device: str) -> None:
        """시간표의 합성음은 30초 경계가 쉼이라 튈 수 없다. 리눅스 CPU에서 튀는 것을 아는 개발 자료의 첫 곡 34초를 실제로 분리하고 고친다."""
        import soundfile as sf

        wav = work / "클릭이 나는 합성 보컬.wav"

        def source():
            if not wav.exists():
                from amp.devtools.voice_patch_cases import make

                sf.write(wav, make("dev", 0).y[:34 * 44100].astype(np.float32), 44100, subtype="FLOAT")
            return self.separate(wav, 34, device, work / f"분리 클릭 {device}")
        self._fix(f"클릭이 나는 합성 보컬 34초의 분리와 경계 보정본 ({device.upper()})", REAL, source, work / f"클릭 내보내기 {device}", device, 34)

    def _fix(self, name: str, how: str, source, out_dir: Path, device: str, seconds: int) -> None:
        import tracemalloc

        from amp.devtools.voice_sep_score import CLICK_RATIO, click
        from amp.engine import worker_client
        from amp.engine.harmony import patches as P
        from amp.engine.harmony import repair as RP
        from amp.project import separation_fix as SF
        from amp.project import separation_store as SS

        def go():
            s = source()
            was = {f.name: f.read_bytes() for f in s.folder.iterdir()}
            calls, real = [], worker_client._run_once  # 어느 모듈이 어떤 이름으로 불러도 여기를 지난다

            def once(fresh: bool):
                if fresh:
                    SF.remove(s)
                t = time.perf_counter()
                out = RP.run(s)
                return time.perf_counter() - t, out
            worker_client._run_once = lambda *a, **k: calls.append(a[0]) or real(*a, **k)
            try:
                first, out = once(True)
                again, hits = [once(True)[0] for _ in range(self.repeat)], [once(False) for _ in range(self.repeat)]
                SF.remove(s)
                tracemalloc.start()
                RP.run(s)
                ram = tracemalloc.get_traced_memory()[1] / 1e6
            finally:
                tracemalloc.stop()
                worker_client._run_once = real
            if calls:
                raise RuntimeError(f"모델 작업을 {len(calls)}번 부름")
            if any((s.folder / n).read_bytes() != b for n, b in was.items()):
                raise RuntimeError("원본 결과의 파일이 바뀜")
            at, slots = RP.bounds_of(s), range(len(s.slots))
            a = [s.read(i) for i in slots]
            count = lambda ys: sum(any(click(y, x, s.sample_rate) > CLICK_RATIO for y in ys) for x in at)  # noqa: E731
            row = {"device": device, "seconds": seconds, "mock": how == MOCK, "joins": len(at), "clicked": count(a), "calls": 0, "ram_mb": round(ram, 1), "first_s": round(first, 3), "again_s": _stat(again),
                   "applied": out.count(P.APPLIED), "held": out.count(P.HELD), "failed": out.count(P.FAILED)}
            self.fixes.append(row)
            if out.fixed is None:
                if how == MOCK:
                    raise RuntimeError(f"튀는 사본을 고치지 못함: {out.text()}")
                return f"경계 {len(at)}곳. {out.text()}"
            f = SF.load(SS.load(s.folder))
            if not all(o.reused for _t, o in hits):
                raise RuntimeError("보관한 보정본을 다시 쓰지 못함")
            b, outside = [f.read(i) for i in slots], 0
            for i in slots:
                m = a[i] != b[i]
                for q in f.patches:
                    if q["slot"] == i:
                        m[q["from"]:q["to"]] = False
                outside += int(m.sum())
            row.update(clicked_after=count(b), outside=outside, cache_hit_s=_stat([t for t, _o in hits]), kb=round(sum((s.folder / n).stat().st_size for n in (SF.JSON, SF.NPZ)) / 1e3, 1))
            if outside:
                raise RuntimeError(f"고친 구간 밖에서 {outside}표본이 바뀜")
            self._fixed_export(out_dir, f, b)
            return (f"경계 {len(at)}곳 가운데 클릭 {row['clicked']}곳 → {row['clicked_after']}곳. 고침 {row['applied']}, 보류 {row['held']}, 실패 {row['failed']}. 최초 {first:.2f}초, 반복 {row['again_s']['median']:.2f}초, "
                    f"다시 쓰기 {row['cache_hit_s']['median']:.2f}초, 모델 호출 0번, 구간 밖에서 바뀐 표본 0, 원본 파일 그대로, 늘어난 RAM {ram:.0f}MB, 파일 {row['kb']:.0f}KB. 저장·다시 읽기·내보내기 확인")
        self.run(name, how, go)

    @staticmethod
    def _fixed_export(folder: Path, f, waves) -> None:
        import soundfile as sf

        from amp.export import separated_export as SX

        doc = SX.export(f, [i for i in SX.items(f.slots, [], {}, True) if i.sounding], folder, SX.FLOAT32, SX.SELECTION, f.end)
        for x in doc["files"]:
            if not np.array_equal(sf.read(folder / x["file"], dtype="float32")[0], waves[x["slot"] - 1]):
                raise RuntimeError(f"{x['file']}이 보정본과 다름")

    # --- 항목 ---

    def recovery(self, work: Path) -> None:
        """구버전의 '구간 전체 교체'가 남기는 파일 모양을 만들고, 바로 앞의 저장본에서 고친 음표를 되찾아 저장하고 다시 연다. 사용자의 파일은 쓰지 않는다."""
        def go():
            from dataclasses import replace

            from amp.core.model import Note
            from amp.engine.harmony import analysis as HA
            from amp.engine.harmony import state as ST
            from amp.project import edit_recovery as ER
            from amp.project import harmony_io as HIO

            root, backup = work / "되찾기" / "harmony", work / "되찾기" / "backup"
            f = np.full((2, 401), np.nan, np.float32)
            voices = []
            for k in range(2):
                f[k, 50:350] = 220.0 * (k + 1)
                voices.append(HA.AutoVoice(f"v{k}", f"Voice {k + 1:02d}", f[k], np.ones(401, np.float32), np.zeros(401, np.uint8), tuple(Note(f"v{k}n{i}", 0.5 + i, 1.4 + i, 57 + 12 * k) for i in range(3)), {}))
            r = ST.region_from_result("region_001", HA.RegionResult("check", 0.0, 4.0, 0, tuple(voices), meta={}))
            v = r.voices[1]
            mine = r.with_voice(replace(v, notes=(v.notes[0].with_(pitch=v.notes[0].pitch + 2), *v.notes[1:], Note("mine", 3.6, 3.9, 71))))
            HIO.save(root, ST.HarmonyState().with_region(mine))
            HIO.save(root, ST.HarmonyState().with_region(mine.with_voice(replace(mine.voices[1], notes=()))))  # 편집이 지워진 저장
            now = HIO.load(root, [], "0.7.4.5").region("region_001")
            copy, items = ER.offer(root, backup, now).copies[0]
            back = ER.apply(now, copy, [i.key for i in items if i.ok])
            kept = ER.keep(backup, now, copy)
            HIO.save(root, ST.HarmonyState().with_region(back), backup=backup)
            again = HIO.load(root, []).region("region_001")
            key = lambda x: [(n.id, n.start, n.end, n.pitch) for n in sorted(x.voices[1].notes, key=lambda n: n.start)]  # noqa: E731
            if key(again) != key(mine) or not (kept / "region.json").is_file():
                raise RuntimeError("되찾은 음표가 고친 값과 다르거나 되찾기 직전의 사본이 없음")
            return f"고친 음표와 넣은 음표를 포함해 {len(key(again))}개가 고친 값으로 돌아오고, 되찾기 직전의 작업본이 따로 남음"
        self.run("저장본에서 고친 음표 되찾기 (꾸민 프로젝트)", REAL, go)

    def edges(self, work: Path, device: str) -> None:
        from amp.engine.harmony import vespa as V

        D = device.upper()
        span = V.SEGMENT_HOPS * V.HOP

        def whole(wav: Path, frames: int, sr: int, sec: float, tag: str, **how):
            """분리하고, 저장한 파일을 처음부터 다시 읽어 길이·해시·소리가 있는지 본다."""
            import soundfile as sf

            from amp.project import separation_store as SS

            s = self.separate(wav, sec, device, work / f"분리 {tag} {device}", **how)
            SS.verify(s.folder, s.meta)  # 다르면 이유를 담은 오류
            for x in s.slots:
                i = sf.info(str(s.path(x["slot"])))
                if (i.frames, i.samplerate, i.subtype) != (frames, sr, "FLOAT"):
                    raise RuntimeError(f"슬롯 {x['slot'] + 1}: {i.frames}샘플 {i.samplerate}Hz {i.subtype}")
            if not any(x["sounding"] for x in s.slots):
                raise RuntimeError("소리가 있는데 모든 슬롯이 비었음")
            return s

        def boundary():
            wav, n = work / "분리 경계.wav", span + 4 * 44100
            _material(wav, n / 44100, 44100)
            s = whole(wav, n, 44100, n / 44100, "경계")
            y = sum(s.read(i) for i in range(V.SLOTS))
            for a in (span - 2 * 44100, span):
                if float(np.abs(y[a:a + 2 * 44100]).max()) < 1e-3:
                    raise RuntimeError("경계 앞뒤에 소리가 없음")
            return f"{n}샘플을 두 조각으로, 다시 읽은 길이·해시 같음"
        self.run(f"30초 경계를 지나는 구간 ({D})", REAL, boundary)

        def tail(extra: int, **how):
            wav, n = work / f"분리 끝 {extra}.wav", span + extra
            if not wav.exists():
                _material(wav, span / 44100, 44100, extra)
            s = whole(wav, n, 44100, n / 44100, f"끝 {extra} {len(how)}", **how)
            return f"{n}샘플, 출력 길이 같음" + (f", 이은 자리 {s.meta['joins'][0]['sample']}샘플" if how else "")
        for extra in (1, V.SHORT, V.SHORT + 1):
            self.run(f"마지막 조각 {extra}샘플 ({D})", REAL, lambda extra=extra: tail(extra))
        over = {"method": J.OVERLAP}
        for extra in (1, 512, 1024):
            self.run(f"겹쳐 잇기, 30초보다 {extra}샘플 긴 구간 ({D})", REAL, lambda extra=extra: tail(extra, **over))

        def blended():
            """같은 입력을 두 방식으로 분리한다. 이은 자리 밖의 앞부분은 같고, 겹쳐 이은 쪽에만 이음 기록 파일이 있다."""
            from amp.engine.harmony import separate as SP

            wav, n = work / "분리 겹침.wav", span + 4 * 44100
            _material(wav, n / 44100, 44100)
            a, b = whole(wav, n, 44100, n / 44100, "겹침 공식"), whole(wav, n, 44100, n / 44100, "겹침", **over)
            cut = b.meta["joins"][0]["sample"] - J.Setting().mix
            if not all(np.allclose(a.read(i)[:cut], b.read(i)[:cut], atol=1e-5) for i in range(V.SLOTS)):
                raise RuntimeError("이은 자리보다 앞의 소리가 공식 방식과 다름")
            if (a.folder / SP.JOIN_FILE).exists() or not (b.folder / SP.JOIN_FILE).is_file() or SP.method_of(b) != J.OVERLAP:
                raise RuntimeError("이음 방식의 기록이 다름")
            return f"{n}샘플, 이은 자리 앞은 공식 방식과 같음, 다시 읽은 길이·해시 같음"
        self.run(f"겹쳐 잇기로 30초 경계를 지나는 구간 ({D})", REAL, blended)

        def rates():
            for sr in (44100, 48000):
                wav = work / f"분리 {sr}.wav"
                _material(wav, 6, sr)
                whole(wav, 6 * sr, sr, 6.0, str(sr))
            return "입력과 같은 샘플레이트와 길이로 저장"
        self.run(f"44.1kHz와 48kHz ({D})", REAL, rates)

        def cancel(**how):
            from amp.core.errors import AnalysisCancelled
            from amp.engine.context import CancelToken
            from amp.project import separation_store as SS

            sec = min([x for x in self.seconds if x > 30] or [max(self.seconds)])
            wav, store, token, at = work / f"소리 {sec}초.wav", work / f"분리 취소 {device} {len(how)}", CancelToken(), []

            def stop(_f, m):
                if "/" in str(m) and not at:  # '성부 음원 분리 1/2'
                    at.append(time.perf_counter())
                    token.cancel()
            try:
                self.separate(wav, sec, device, store, token=token, progress=stop, **how)
            except AnalysisCancelled:
                took = time.perf_counter() - at[0]
                if SS.listing(store) or any(SS.root_of(store).iterdir()):
                    raise RuntimeError("취소했는데 파일이 남음") from None
                s = self.separate(wav, sec, device, store, **how)
                return f"추론 중 취소하고 {took:.2f}초 만에 멈춤, 남은 파일 없음, 다시 실행해 {s.frames}샘플"
            raise RuntimeError("취소가 듣지 않음")
        self.run(f"취소한 뒤 다시 실행 ({D})", REAL, cancel)
        self.run(f"겹쳐 잇기를 취소한 뒤 다시 실행 ({D})", REAL, lambda: cancel(**over))

        def killed():
            from amp.devtools.gpu_check import _no_window
            from amp.engine.worker_client import PROJECT_ROOT, worker_env
            from amp.project import separation_store as SS

            wav, store = work / "분리 다시.wav", work / f"분리 강제 종료 {device}"
            _material(wav, 12, 44100)
            store.mkdir()
            tmp = SS.begin(store)
            f = work / "sep_args.json"
            f.write_text(json.dumps({"input": str(wav), "start": 0.0, "end": 12.0, "transcriber_dir": self.t, "head_dir": self.h, "device": device, "out_dir": str(tmp)},
                                    ensure_ascii=False), encoding="utf-8")
            p = subprocess.Popen([sys.executable, "-m", "amp.engine.worker", "harmony_separate", "--args-file", str(f)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                 env=worker_env(), cwd=PROJECT_ROOT, **_no_window())
            seen = False
            try:
                for line in iter(p.stdout.readline, b""):
                    if began(line):
                        seen = True
                        break
            finally:
                p.kill()
                p.wait(30)
                p.stdout.close()
            if not seen:
                raise RuntimeError(f"추론을 시작하기 전에 작업 프로세스가 끝남 (종료 코드 {_code(p.returncode)})")
            if SS.listing(store):
                raise RuntimeError("강제 종료한 결과가 목록에 있음")
            s = self.separate(wav, 12.0, device, store)
            if [x.sid for x in SS.listing(store)] != [s.sid]:
                raise RuntimeError("다시 실행한 결과만 있어야 하는데 다름")
            return "목록에 미완성 결과 없음, 다시 실행해 하나만 등록"
        self.run(f"작업 프로세스 강제 종료 뒤 다시 실행 ({D})", REAL, killed)

    def after_others(self, work: Path, device: str) -> None:
        """무거운 다른 모델을 쓴 바로 뒤에 돌린다. 앞 프로세스의 메모리가 남아 있으면 여기서 드러난다."""
        D, wav = device.upper(), work / "이어서.wav"
        _material(wav, 10, 44100)

        def follow(first) -> str:
            t = time.perf_counter()
            first()
            a = time.perf_counter()
            s = self.separate(wav, 10.0, device, work / f"분리 이어서 {device} {time.time_ns()}")
            r = s.meta["resources"]
            return f"앞 작업 {a - t:.1f}초, 바로 이어 분리 {time.perf_counter() - a:.1f}초, 최대 RAM {r['peak_rss_mb']:.0f}MB" + (f", VRAM {r['gpu_peak_mb']:.0f}MB" if r.get("gpu_peak_mb") else "")

        ckpt, conf = self.model_files.get("checkpoint", ""), self.model_files.get("config", "")
        if ckpt and Path(ckpt).is_file():
            def roformer():
                from amp.engine.worker_client import run_worker

                out = work / f"로포머 {device}"
                out.mkdir(exist_ok=True)
                run_worker("separate", {"input": str(wav), "out_dir": str(out), "model": "mel_roformer", "device": device, "model_files": {"checkpoint": ckpt, "config": conf}}, None, None,
                           str(work / "numba"))
            self.run(f"RoFormer 바로 뒤에 분리 ({D})", REAL, lambda: follow(roformer))
        else:
            self.add(f"RoFormer 바로 뒤에 분리 ({D})", REAL, NOT_RUN, "로컬 RoFormer 체크포인트를 고르지 않음")
        if self.linear:
            def linear():
                from amp.engine.harmony import run as HR
                from amp.engine.harmony.analysis import HarmonySettings
                from amp.engine.worker_client import run_worker

                HR.run_region(_input(wav, 10.0, "aa"), 0.0, 10.0, HarmonySettings(backend="m0tet"), run_worker, work / f"linear {device}", None, None, str(work / "numba"), force=True,
                              m0tet_dir=self.linear, device=device)
            self.run(f"M0TET linear 바로 뒤에 분리 ({D})", REAL, lambda: follow(linear))
        else:
            self.add(f"M0TET linear 바로 뒤에 분리 ({D})", REAL, NOT_RUN, "M0TET linear 폴더를 고르지 않음")

    def broken(self, work: Path, device: str) -> None:
        from amp.engine.harmony import vespa as V

        wav = work / "분리 손상.wav"
        _material(wav, 4, 44100)

        def refused(folders, want: tuple[str, ...], text: str) -> str:
            try:
                self.separate(wav, 4.0, device, work / f"거절 {time.time_ns()}", folders=folders)
            except Exception as e:  # noqa: BLE001
                f = _failure(e)
                if f["error"] not in want:
                    raise
                return text
            raise RuntimeError("실행되면 안 되는데 실행됨")

        def flip(part, src: str):
            def go():
                bad = work / f"손상 {part.key}"
                shutil.copytree(src, bad, ignore=lambda d, names: [n for n in names if (Path(d) / n).is_dir()])
                w = bad / part.files[0]
                w.chmod(0o644)
                with open(w, "r+b") as f:
                    f.seek(w.stat().st_size // 2)
                    x = f.read(1)
                    f.seek(-1, 1)
                    f.write(bytes([x[0] ^ 0xFF]))
                try:
                    return refused((str(bad), self.h) if part is V.TRANSCRIBER else (self.t, str(bad)), ("vespa_broken",), "크기는 같고 한 바이트가 다른 복사본을 실행하지 않고 이유를 알림")
                finally:
                    shutil.rmtree(bad, ignore_errors=True)
            return go
        for part, src in ((V.TRANSCRIBER, self.t), (V.HEAD, self.h)):
            self.run(f"손상된 {part.name} (복사본의 한 바이트를 바꿈)", REAL, flip(part, src))
        self.run("분리 헤드가 없을 때", REAL, lambda: refused((self.t, ""), ("vespa_missing",), "빠진 구성 요소를 알리고 실행하지 않음 (내려받지 않음)"))
        if self.linear:
            self.run("PQ-STFT 대신 linear를 고름", REAL, lambda: refused((self.linear, self.h), ("vespa_missing",), "linear로 대신하지 않고 필요한 가중치를 알림")
                     if V.inspect_transcriber(self.linear).state != V.FILES_OK else "같은 저장소를 통째로 받은 폴더라 위의 PQ-STFT를 찾음")
        else:
            self.add("PQ-STFT 대신 linear를 고름", REAL, NOT_RUN, "M0TET linear 폴더를 고르지 않음")

    def without_model(self, work: Path, device: str) -> None:
        def go():
            from amp.export import separated_export as SX

            wav, store = work / "분리 보관.wav", work / "분리 보관"
            _material(wav, 6, 44100)
            s = self.separate(wav, 6.0, device, store)
            again = self.separate(wav, 6.0, device, store, force=False, folders=("", ""))
            if again.sid != s.sid:
                raise RuntimeError("보관한 결과를 다시 쓰지 못함")
            items = SX.items(s.slots, [], {})
            doc = SX.export(s, [i for i in items if i.sounding], work / "내보내기", SX.FLOAT32, SX.SELECTION, 6.0)
            for f in doc["files"]:
                import soundfile as sf

                y, sr = sf.read(work / "내보내기" / f["file"], dtype="float32")
                if sr != s.sample_rate or not np.array_equal(y, s.read(f["slot"] - 1)):
                    raise RuntimeError(f"{f['file']}이 보관본과 다름")
            return f"모델 폴더 없이 보관본을 읽고 WAV {len(doc['files'])}개를 내보내 다시 읽음 (샘플까지 같음)"
        self.run("모델을 치운 뒤 보관한 분리 결과 쓰기", REAL, go)

    def errors(self, work: Path, cuda: bool) -> None:
        wav = work / "분리 메모리.wav"
        _material(wav, 6, 44100)
        job = {"transcriber": self.t, "head": self.h, "device": "cuda" if cuda else "cpu", "wav": str(wav)}

        def judge(mode: str, text: str):
            k = _child(mode, job, work)
            if k.get("error") != "oom_gpu":
                raise RuntimeError(f"기대한 오류(oom_gpu)가 아님: {k}")
            return f"{text} → 'oom_gpu'로 알림. CPU로 저절로 다시 돌리지 않음"
        if cuda:
            self.run("CUDA 메모리 부족 (할당 한도를 낮춤)", MOCK, lambda: judge("oom_limit", "이 프로세스의 GPU 한도를 1%로 낮춤"))
        self.run("CUDA 메모리 부족 (예외를 꾸밈)", MOCK, lambda: judge("oom_mock", "추론 중 torch.cuda.OutOfMemoryError"))

        def retry():
            store = work / "분리 메모리 뒤"
            s = self.separate(wav, 6.0, job["device"], store)
            return f"꾸민 메모리 부족 바로 뒤에 같은 구간을 분리해 {s.frames}샘플을 저장 ({job['device'].upper()})"
        self.run("메모리 부족 뒤 다시 실행", MOCK, retry)
        if cuda:
            self.add("CUDA가 없을 때 CUDA를 고름", REAL, NOT_RUN, "이 컴퓨터에는 CUDA가 있음")
        else:
            def none():
                try:
                    self.separate(wav, 6.0, "cuda", work / "분리 없는 장치")
                except Exception as e:  # noqa: BLE001
                    if _failure(e)["error"] == "no_cuda":
                        return "CPU로 몰래 바꾸지 않고 알림"
                    raise
                raise RuntimeError("CUDA가 없는데 분리가 됨")
            self.run("CUDA가 없을 때 CUDA를 고름", REAL, none)

        def full():
            """빈 공간을 꾸민다. 실제로 디스크를 채우지 않는다."""
            from types import SimpleNamespace

            from amp.engine.harmony import separate as SP
            from amp.project import separation_store as SS

            store, old = work / "분리 디스크", SP.shutil
            SP.shutil = SimpleNamespace(disk_usage=lambda _p: SimpleNamespace(free=10_000))
            try:
                self.separate(wav, 6.0, "cpu", store)
            except Exception as e:  # noqa: BLE001
                if _failure(e)["error"] != "sep_disk" or SS.listing(store) or any(SS.root_of(store).iterdir()):
                    raise
                return "시작하기 전에 모자라는 용량을 알리고 파일을 남기지 않음"
            finally:
                SP.shutil = old
            raise RuntimeError("공간이 없는데 실행함")
        self.run("디스크 부족 (남은 공간을 10KB로 꾸밈)", MOCK, full)

    def onednn(self, work: Path) -> None:
        k = _child("no_onednn", {"transcriber": self.t, "head": self.h, "device": "cpu", "wav": str(work / f"소리 {min(self.seconds)}초.wav")}, work)
        n = self.crashed["cpu"]
        ok = not k.get("error")
        self.add("oneDNN을 끈 진단용 프로세스", REAL, OK if ok else FAIL,
                 f"기본 설정에서는 접근 위반(3221225477) {n}회, oneDNN을 끄면 끝까지 실행됨 ({k['seconds']:.1f}초). 앱의 설정은 바꾸지 않았음" if ok
                 else f"기본 설정과 같이 실패: {k.get('error')} (종료 코드 {k.get('exit_code')})", exit_code=k.get("exit_code") or 0)


# --- 전체 -----------------------------------------------------------------------------------------


def run_all(transcriber: str, head: str, device: str = "both", seconds=SECONDS, repeat: int = REPEAT, linear: str = "", model_files: dict | None = None, log=print) -> dict:
    from amp.devtools.windows_check import _probe
    from amp.engine.harmony import m0tet as M
    from amp.engine.harmony import vespa as V

    env = _env(_probe())
    found = V.inspect(transcriber, head)
    why = "PyTorch가 없습니다. '추가 기능 설치'에서 보컬 분리를 설치하세요" if not env["torch"] else V.missing_text(found)
    want = ("cpu", "cuda") if device in ("both", "auto") else (device,)
    todo = tuple(d for d in want if d == "cpu" or env["cuda"]) if not why else ()
    ckpt = (model_files or {}).get("checkpoint", "")
    before = _files(ckpt)
    lin = M.inspect_folder(linear)
    c = SepCheck(found["transcriber"].path, found["head"].path, todo, seconds, repeat, lin.path if lin.state == M.FILES_OK else "", model_files, log)
    for d in want:
        if d not in todo:
            text = why or "이 컴퓨터의 PyTorch가 CUDA를 쓰지 못합니다"
            for s in c.seconds:
                c.rows.append({"device": d, "seconds": s, "not_run": text})
            c.add(f"{d.upper()} 점검 전체", REAL, NOT_RUN, f"{text}. 명령: {COMMAND}")
    if todo:
        with tempfile.TemporaryDirectory(prefix="sonatlas 점검 ") as tmp:
            work = Path(tmp) / "한글 폴더"
            work.mkdir()
            for d in todo:
                for s in c.seconds:
                    for m in (J.OFFICIAL, J.OVERLAP) if s > 30 else (J.OFFICIAL,):
                        c.timing(work, d, s, m)
                    if s > 30 and not next(x for x in c.rows if (x["device"], x["seconds"], x.get("join")) == (d, s, J.OFFICIAL)).get("error"):
                        c.fixing(work, d, s)
                if all(r.get("error") for r in c.rows if r["device"] == d):
                    if d == "cpu" and c.crashed.get("cpu"):
                        c.onednn(work)
                    c.add(f"경계·취소·재실행 ({d.upper()})", REAL, NOT_RUN, "이 장치에서 분리가 한 번도 끝나지 않아 건너뜀")
                    continue
                c.edges(work, d)
                c.known_click(work, d)
                c.after_others(work, d)
            live = [d for d in todo if any(not r.get("error") for r in c.rows if r["device"] == d)]
            c.broken(work, todo[0])
            c.errors(work, env["cuda"])
            if live:
                c.without_model(work, live[0])
    with tempfile.TemporaryDirectory(prefix="sonatlas 점검 ") as tmp:
        c.recovery(Path(tmp) / "한글 폴더")
    after = _files(ckpt)
    c.add("기존 PyTorch와 RoFormer 체크포인트", REAL, OK if before == after else FAIL,
          "점검 앞뒤의 버전·크기·수정 시각이 같음" + ("" if before["roformer_checkpoint"] else " (RoFormer 체크포인트는 고른 것이 없음)") if before == after else "점검 앞뒤가 다름")
    for m in MANUAL:
        c.checks.append({"name": m, "how": REAL, "status": NOT_RUN, "detail": "사람이 직접 확인"})
    return {"env": env, "seconds": list(c.seconds), "repeat": c.repeat, "rows": c.rows, "fixes": c.fixes, "checks": c.checks, "command": COMMAND}


def text(rep: dict) -> str:
    e = rep["env"]
    f = lambda x, d=2: "-" if x is None else f"{x['median']:.{d}f} ({x['min']:.{d}f}~{x['max']:.{d}f})" if isinstance(x, dict) else f"{x:.{d}f}"  # noqa: E731
    mb = lambda x: "-" if x is None else f"{x:,.0f}"  # noqa: E731
    where = "실제 Windows" if e["real_windows"] else "Wine (실제 Windows 아님)" if e["wine"] else "Windows 아님"
    lines = ["성부 음원 분리 실기기 점검 (합성 소리로 동작과 시간만 확인, 음질 평가 아님)",
             f"환경: {where} · {e['os']} · 앱 {e['app']} · Python {e['python']} · PyTorch {e['torch'] or '없음'} (CUDA {e['torch_cuda'] or '없음'}) · CPU {e['cpus']}개 · 드라이버 {e['driver'] or '-'}",
             f"GPU: {e['gpu'] or '없음'}" + (f" · 시작할 때 남은 메모리 {e['gpu_free_mb']}/{e['gpu_total_mb']}MB" if e["gpu"] else ""), "",
             f"시간(초). 반복 {rep['repeat']}회의 중앙값 (최소~최대). 앱은 실행할 때마다 모델을 새로 불러온다",
             "장치 | 구간 | 이음 | 최초 | 반복 | 그중 불러오기 | 그중 추론 | 그중 파일 쓰기 | 보관본 다시 쓰기 | 최대 RAM(MB) | VRAM 할당/예약(MB) | 시작 전 GPU 사용(MB) | 출력(MB) | 이은 자리 중 클릭"]
    for r in rep["rows"]:
        head = f"{r['device'].upper()} | {r['seconds']}초 | {NAMES[r['join']] if r.get('join') and r['seconds'] > 30 else '-'} | "
        if r.get("not_run"):
            lines.append(head + "미실행: " + r["not_run"].replace("\n", " "))
        elif r.get("error"):
            lines.append(head + f"실패: {r['error']} · 종료 코드 {r.get('exit_code')} · {r['message']}")
        else:
            lines.append(head + " | ".join([f(r["first_s"]), f(r["again_s"]), f(r["load_s"]), f(r["infer_s"]), f(r["write_s"]), f(r["cache_hit_s"]), mb(r["ram_peak_mb"]),
                                            f"{mb(r['vram_allocated_mb'])}/{mb(r['vram_reserved_mb'])}", mb(r["gpu_used_before_mb"]), f(r["output_mb"], 1),
                                            f"{r['clicked']}/{r['joins']}" if r.get("joins") else "-"]))
    for how, title in ((REAL, "실제로 돌린 항목"), (MOCK, "모의로 일으킨 오류 (실제 장비에서 난 오류가 아님)")):
        lines += ["", title]
        lines += [f"- [{c['status']}] {c['name']}" + (f": {c['detail']}" if c["detail"] else "") + (f" · 종료 코드 {c['exit_code']}" if c.get("exit_code") else "")
                  for c in rep["checks"] if c["how"] == how]
    return "\n".join(lines) + "\n"


def _child_main(path: str) -> int:
    job = json.loads(Path(path).read_text(encoding="utf-8"))
    out: dict = {}
    try:
        import soundfile as sf
        import torch

        from amp.engine.harmony import vespa_model as VM

        y, sr = sf.read(job["wav"], dtype="float32")
        y, mode, dev = y.mean(axis=1), job["mode"], job["device"]
        if mode == "no_onednn":
            torch.backends.mkldnn.set_flags(False)  # 이 프로세스에서만
        elif mode == "oom_limit":
            torch.cuda.set_per_process_memory_fraction(0.01)
        elif mode == "oom_mock":
            def full(*_a, **_k):
                raise torch.cuda.OutOfMemoryError("CUDA out of memory (모의)")
            VM.pick_device, VM.load, VM.separate, dev = (lambda want="auto": "cuda"), (lambda *a, **k: None), full, "cuda"
        t = time.perf_counter()
        VM.run(job["transcriber"], job["head"], y, sr, dev)
        out = {"seconds": time.perf_counter() - t} if mode == "no_onednn" else {"error": "", "message": "오류가 나지 않음"}
    except Exception as e:  # noqa: BLE001
        out = {"error": getattr(e, "code", type(e).__name__), "message": str(e)[:300]}
    Path(job["out"]).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--child":
        raise SystemExit(_child_main(sys.argv[2]))
    print("scripts/windows_check.py --separation-check로 실행하세요.")
