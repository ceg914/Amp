"""성부 가사 인식의 처리 시간 비교 (v0.7.6.1). 입력 여섯 가지를 앱과 같은 작업 프로세스로 인식하고 걸린 시간을 적는다. 캐시는 쓰지 않는다.

    PYTHONPATH=<저장소>:<저장소>/docs/eval_v076 python docs/eval_v080/timing.py make <작업폴더> --old <v0.7.6 평가 폴더>
    PYTHONPATH=<저장소> python docs/eval_v080/timing.py run <작업폴더> --models <모델 폴더> --out base.json [--only lowconf] [--jobs 2] [--limit] [--cancel 8]
        [--recognizer qwen3-asr-0.6b --rec-path <폴더> --rec-python <파이썬>]
    python docs/eval_v080/timing.py show base.json new.json …        표로 낸다

run은 저장소를 고르지 않는다. PYTHONPATH가 가리키는 판의 코드를 잰다. --limit은 v0.7.6.1부터 있는 시간 한도를 켠다.
--cancel은 인식이 시작되고 그만큼(초) 지난 뒤 취소해서, 작업이 돌아올 때까지와 프로세스가 사라질 때까지를 잰다."""

from __future__ import annotations

import argparse
import json
import pickle
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

SR = 16000


def write(path: Path, y: np.ndarray, sr: int) -> None:
    import soundfile as sf
    from scipy.signal import resample_poly

    sf.write(path, resample_poly(np.asarray(y, float), SR, sr) if sr != SR else y, SR, subtype="FLOAT")


def make(a) -> None:
    import cases as C
    from amp.project import separation_store as SS

    a.work.mkdir(parents=True, exist_ok=True)
    long = a.old / "final" / "10"
    vs = pickle.loads((long / "voices.pkl").read_bytes())
    s0 = SS.listing(long / "harmony")[0]
    slots = [int(x) for x in json.loads((long / "result.json").read_text(encoding="utf-8"))["map"]]
    write(a.work / "normal.wav", vs[1].wave, C.SR)
    write(a.work / "lowconf.wav", s0.read(slots[0]), C.SR)
    hum = pickle.loads((a.old / "final" / "02" / "voices.pkl").read_bytes())
    write(a.work / "hum.wav", hum[1].wave, C.SR)
    rng = np.random.default_rng(761)
    write(a.work / "silence.wav", 1e-4 * rng.standard_normal(40 * SR), SR)
    line = C.LINES["dev"]["ko"][5]
    write(a.work / "repeat.wav", 0.35 * (lambda y: y / np.abs(y).max())(C.perform([line] * 9, 0.6, 57, np.random.default_rng(3), "+f2").wave), C.SR)
    write(a.work / "long.wav", np.concatenate([vs[0].wave, vs[1].wave, vs[0].wave]), C.SR)


def workers() -> int:
    """이 프로세스가 띄운 작업 프로세스의 수 (리눅스)."""
    import os

    n = 0
    for p in Path("/proc").glob("[0-9]*/stat"):
        try:
            f = p.read_text().rsplit(")", 1)[1].split()
        except OSError:
            continue
        n += f[1] == str(os.getpid()) and f[0] != "Z"
    return n


def one(a, name: str) -> dict:
    from amp.engine.context import CancelToken
    from amp.lyrics import engine as LE

    kw = {}
    if a.limit:
        from amp.lyrics import budget as BG

        kw["budget"] = BG.DEFAULT
    if a.recognizer:
        from amp.lyrics import recognizers as RC

        kw["recognizer"] = RC.Choice(a.recognizer, str(a.rec_path), a.rec_python)
    req = LE.LyricsRequest(str(a.work / f"{name}.wav"), f"time-{name}", None, str(a.models / "whisper"), str(a.models / "lyrics_align"), "cpu", "turbo", "ko", use_cache=False, allow_download=False, **kw)
    t = time.monotonic()
    seen, token, asked = [], CancelToken(), []
    if a.cancel:
        import threading

        def stop():
            while not seen or not seen[-1][1].startswith("가사 인식 중"):
                time.sleep(0.05)
            time.sleep(a.cancel)
            asked.append(time.monotonic())
            token.cancel()

        threading.Thread(target=stop, daemon=True).start()
    try:
        rec, _ = LE.LyricsEngine().recognize(req, lambda f, m: seen.append((time.monotonic(), m)), token)
    except Exception as e:  # noqa: BLE001 - 실패도 결과다
        done = time.monotonic()
        out = {"input": name, "wall_s": round(done - t, 1), "error": f"{type(e).__name__}: {e}"[:300]}
        if asked:
            while workers() and time.monotonic() < done + 30:
                time.sleep(0.02)
            out |= {"cancel_returns_s": round(done - asked[0], 2), "worker_gone_s": round(time.monotonic() - asked[0], 2), "workers_left": workers()}
        print(json.dumps(out, ensure_ascii=False), flush=True)
        return out
    wall = time.monotonic() - t
    st = rec.settings.get("stats") or {}
    ws = st.get("windows") or []
    first = [w for w in ws if w[0].startswith("가사 인식")]
    out = {"input": name, "wall_s": round(wall, 1), "audio_s": st.get("audio_s"), "rtf": round(wall / st["audio_s"], 2), "load_s": st.get("load_s"), "transcribe_s": st.get("transcribe_s"),
           "windows_first": len(first), "windows_again": len(ws) - len(first), "first_pass_s": round(sum(w[3] for w in first), 1), "again_s": round(sum(w[3] for w in ws) - sum(w[3] for w in first), 1),
           "slow_steps": sum(1 for w in ws if w[2] - w[1] <= 1.05), "slow_steps_s": round(sum(w[3] for w in ws if w[2] - w[1] <= 1.05), 1), "decode_calls": st.get("decode_calls"),
           "retries": (st.get("decode_calls") or len(ws)) - len(ws), "encoder_calls": st.get("encoder_calls"), "peak_rss_mb": st.get("peak_rss_mb"),
           "budget": st.get("budget"), "text": " / ".join(s.text for s in rec.segments), "stats": st}
    print(json.dumps({k: v for k, v in out.items() if k != "stats"}, ensure_ascii=False), flush=True)
    return out


def run(a) -> None:
    import os

    import amp

    names = a.only or ["normal", "silence", "lowconf", "repeat", "hum", "long"]
    with ThreadPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(lambda n: one(a, n), names))
    a.out.write_text(json.dumps({"code": str(Path(amp.__file__).parent.parent.name), "version": getattr(amp, "__version__", ""), "jobs": a.jobs, "cpus": os.cpu_count(), "threads": os.environ.get("OMP_NUM_THREADS"),
                                 "limit": a.limit, "recognizer": a.recognizer, "rows": [{**r, "peak_rss_mb": (r.get("stats") or {}).get("peak_rss_mb")} for r in rows]}, ensure_ascii=False, indent=1), encoding="utf-8")


KINDS = {"normal": "정상 (합성 원음)", "silence": "무음 40초", "lowconf": "낮은 신뢰도 (분리 파형)", "repeat": "같은 줄 9번", "hum": "허밍", "long": "긴 음원"}


def show(files: list[Path]) -> None:
    """run이 적은 파일들을 표로 낸다. 인식한 글은 내지 않는다."""
    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        print(f"\n**{f.stem}** · {d['version']} · 동시에 {d['jobs']}개 · 한도 {'있음' if d['limit'] else '없음'}{' · ' + d['recognizer'] if d.get('recognizer') else ''}\n")
        if any("cancel_returns_s" in r for r in d["rows"]):
            print("| 입력 | 취소를 누르고 화면으로 돌아오기까지 | 프로세스가 사라지기까지 | 남은 프로세스 |\n|---|---:|---:|---:|")
            for r in d["rows"]:
                print(f"| {KINDS[r['input']]} | {r.get('cancel_returns_s')}초 | {r.get('worker_gone_s')}초 | {r.get('workers_left')} |")
            continue
        print("| 입력 | 소리 | 걸린 시간 | RTF | 모델 불러오기 | 추론 | 다시 디코딩 | 제자리 창 | 처리하지 못한 구간 | 최대 메모리 |\n|---|---:|---:|---:|---:|---:|---:|---:|---|---:|")
        for r in d["rows"]:
            if "error" in r:
                print(f"| {KINDS[r['input']]} | | {r['wall_s']}초 | | | | | | {r['error']} | |")
                continue
            b = r.get("budget") or {}
            left = ", ".join(f"{x['start']:.1f}~{x['end']:.1f}초" if isinstance(x, dict) else f"{x[0]:.1f}~{x[1]:.1f}초" for x in b.get("unfinished") or ()) or "없음"
            again, peak = b.get("retries_done", r["retries"]), r["peak_rss_mb"] or r["stats"]["peak_rss_mb"]
            print(f"| {KINDS[r['input']]} | {r['audio_s']:.1f}초 | {r['wall_s']}초 | {r['rtf']} | {r['load_s']}초 | {r['transcribe_s']}초 | {again} | {r['slow_steps']} | {left} | {peak:.0f}MB |")


def main() -> int:
    import sys

    if sys.argv[1:2] == ["show"]:
        show([Path(x) for x in sys.argv[2:]])
        return 0
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["make", "run"])
    p.add_argument("work", type=Path)
    p.add_argument("--old", type=Path)
    p.add_argument("--models", type=Path)
    p.add_argument("--only", nargs="*")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--limit", action="store_true")
    p.add_argument("--cancel", type=float, default=0.0)
    p.add_argument("--recognizer", default="")
    p.add_argument("--rec-path", type=Path)
    p.add_argument("--rec-python", default="")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    {"make": make, "run": run}[a.step](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
