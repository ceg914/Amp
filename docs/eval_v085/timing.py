"""처리 시간과 메모리의 비교 (v0.8.5). 앱과 같은 작업 프로세스로 인식하고 시간을 맞춘다. 보관본은 쓰지 않는다. 다른 일 없이 혼자 돌려야 한다.

    PYTHONPATH=<저장소> python docs/eval_v085/timing.py <eval_v080/timing.py make로 만든 폴더> --models <모델 폴더> --out new.json [--jobs 2] [--thin] [--rounds 3]

PYTHONPATH가 가리키는 판의 코드를 잰다. 인식의 입력 여섯 가지는 v0.8.0의 것 그대로다. 여기에 두 가지를 더 잰다.
- 정렬: 'normal'과 'lowconf'에 정답 가사의 음절을 맞춘다 (작업 프로세스를 새로 띄우는 시간까지)
- 첫 결과: 누르고 나서 첫 창의 글자가 정해지기까지"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("timing_v080", HERE.parent / "eval_v080" / "timing.py")
OLD = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(OLD)


def first_result(row: dict) -> float | None:
    """첫 창이 끝난 때까지. 창마다의 시간은 작업 프로세스가 잰 것이고 모델을 불러오는 시간을 더한다."""
    ws = [w for w in (row.get("stats") or {}).get("windows") or [] if w[0].startswith("가사 인식")]
    return round(row["load_s"] + ws[0][3], 1) if ws and row.get("load_s") is not None else None


def align(a, name: str, text: str) -> dict:
    from amp.lyrics import engine as LE
    from amp.lyrics import pronunciation as PR
    from amp.lyrics import guard as GD
    from amp.lyrics.model import LyricsState

    st = PR.sync(GD.set_text(LyricsState(), text))
    req = LE.LyricsRequest(str(a.work / f"{name}.wav"), f"time-{name}", None, str(a.models / "whisper"), str(a.models / "lyrics_align"), "cpu", "turbo", "ko", use_cache=False, allow_download=False)
    t = time.monotonic()
    LE.LyricsEngine().align(req, st, check=True)
    return {"input": f"{name} 정렬", "wall_s": round(time.monotonic() - t, 1), "syllables": len(st.text.syllables)}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("work", type=Path)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--only", nargs="*", default=["normal", "silence", "lowconf", "repeat", "hum", "long"])
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--thin", action="store_true")
    p.add_argument("--cancel", type=float, default=0.0)
    p.add_argument("--text", type=Path, help="정렬에 쓸 가사 (한 줄에 한 줄). 없으면 정렬은 재지 않는다")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.limit, a.recognizer = True, ""
    import amp

    if a.thin:
        from dataclasses import replace

        from amp.lyrics import budget as BG

        BG.DEFAULT = replace(BG.DEFAULT, thin=True)
    rows = []
    for k in range(a.rounds):
        t = time.monotonic()
        with ThreadPoolExecutor(a.jobs) as ex:
            got = list(ex.map(lambda n: OLD.one(a, n), a.only))
        for r in got:
            r |= {"round": k, "first_result_s": first_result(r)}
            r.pop("text", None)  # 인식한 글은 남기지 않는다
            st = r.pop("stats", None) or {}
            r["peak_rss_mb"], r["rechecked"] = r.get("peak_rss_mb") or st.get("peak_rss_mb"), st.get("rechecked")
        rows += got + [{"input": "모두", "round": k, "wall_s": round(time.monotonic() - t, 1)}]
        if a.text:
            for n in ("normal", "lowconf"):
                rows.append({**align(a, n, a.text.read_text(encoding="utf-8").strip()), "round": k})
                print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    med = {n: statistics.median(r["wall_s"] for r in rows if r["input"] == n) for n in dict.fromkeys(r["input"] for r in rows)}
    a.out.write_text(json.dumps({"version": amp.__version__, "jobs": a.jobs, "rounds": a.rounds, "thin": a.thin, "cpus": os.cpu_count(), "cancel_after_s": a.cancel or None, "median_wall_s": med, "rows": rows}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(med)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
