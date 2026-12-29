"""30초보다 긴 되풀이 노래에서 창을 다루는 세 가지 방법을 견준다 (T112, v0.8.1·v0.8.3). 실제 Whisper turbo를 쓴다. 가사는 남기지 않고 수만 적는다.

    python docs/eval_v085/windows.py run <작업> --models <모델 폴더> --split dev --lang ja ko en --cond base thin overlap --out docs/eval_v085/results/windows_dev.json
    python docs/eval_v085/windows.py show docs/eval_v085/results/windows_dev.json

장면은 v0.8.0의 borders.py와 같다: 줄 세 개를 번갈아 이어 39~46초로 만들고, 30초 경계에 다섯 가지를 놓는다. v0.8.0에서 일본어 나머지 줄의 72%(321/446)가 빠진 그 장면이다.
- base: v0.8.0의 기본값. 30초마다 끊고 빈 구간을 다시 듣는다
- thin: 한 줄로 뭉개진 자리와 덮지 못한 소리를 짧은 창으로 다시 듣는다 (amp.lyrics.recheck)
- overlap: 30초 창을 25초씩 옮겨 5초를 겹친다. 겹친 데의 가운데에서 이어 붙이므로 같은 말이 두 번 들어가지 않는다"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE), str(HERE.parent / "eval_v080"), str(HERE.parent / "eval_v076")]
WINDOW, HOP = 30.0, 25.0


def overlap(bench, y, lang: str, options: dict, budget: dict, sr: int = 16000) -> dict:
    segs, seconds, a = [], 0.0, 0.0
    while True:
        last = a + WINDOW >= len(y) / sr
        got = bench(y[round(a * sr): None if last else round((a + WINDOW) * sr)], lang, options, budget)
        seconds += got["seconds"]
        lo, hi = a + (WINDOW - HOP) / 2 if a else 0.0, float("inf") if last else a + (WINDOW + HOP) / 2
        for s in got["segments"]:
            ws = [[w, x + a, z + a, p] for w, x, z, p in s["words"]]
            keep = [w for w in ws if lo <= (w[1] + w[2]) / 2 < hi]
            if keep:
                segs.append({"start": keep[0][1], "end": keep[-1][2], "text": "".join(w[0] for w in keep), "words": keep})
        if last:
            return {"segments": segs, "seconds": round(seconds, 1)}
        a += HOP


def run(a) -> None:
    import cases8
    import borders as B
    from conditions import COND, Bench, words

    from amp.lyrics import pronunciation as PR

    sys.modules.setdefault("cases", cases8)
    PR.enable_kanji()
    bench = Bench(a.models, a.threads)
    rows = json.loads(a.out.read_text(encoding="utf-8")) if a.out.exists() else []
    have = {(r["lang"], r["kind"], r["cond"]) for r in rows}
    for lang in a.lang:
        name, ps = next(B.pieces(a.work, a.split, lang))
        for kind in B.KINDS:
            y, truth = B.scene(kind, ps)
            for c in a.cond:
                if (lang, kind, c) in have:
                    continue
                _w, _ch, options, _l, budget = COND["base"]
                got = overlap(bench, y, lang, options, budget) if c == "overlap" else bench(y, lang, options, {**budget, "thin": c == "thin"})
                r = {"lang": lang, "kind": kind, "cond": c, "scene": name, "length_s": round(len(y) / B.SR, 1), "seconds": got["seconds"], **B.count(lang, truth, words(got))}
                rows.append(r)
                print(lang, kind, c, r["경계의 줄"], r["나머지 줄"], r["seconds"], flush=True)
                a.out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


def show(files) -> None:
    from score8 import table

    rows = [r for f in files for r in json.loads(f.read_text(encoding="utf-8"))]
    out = []
    for lang in ("ja", "ko", "en"):
        for c in ("base", "thin", "overlap"):
            rs = [r for r in rows if (r["lang"], r["cond"]) == (lang, c)]
            if not rs:
                continue
            cell = lambda part: "·".join(str(sum(r[part][k] for r in rs)) for k in ("바뀜", "빠짐", "더함")) + f" / {sum(r[part]['전체'] for r in rs)}"  # noqa: E731, B023
            size, miss, err = (sum(sum(r[p][k] for k in ks) for r in rs for p in ("경계의 줄", "나머지 줄")) for ks in (("전체",), ("빠짐",), ("바뀜", "빠짐", "더함")))
            out.append([lang, c, len(rs), cell("경계의 줄"), cell("나머지 줄"), f"{miss}/{size} ({100 * miss / size:.0f}%)", f"{err}/{size}", sum(r["같은 때의 같은 말"] for r in rs)])
    print(table(["언어", "창", "장면", "경계의 줄 (바뀜·빠짐·더함 / 전체)", "나머지 줄", "누락", "틀린 수", "같은 때 두 번 나온 말"], out))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="step", required=True)
    q = sub.add_parser("run")
    q.add_argument("work", type=Path)
    q.add_argument("--models", type=Path, required=True)
    q.add_argument("--split", default="dev")
    q.add_argument("--lang", nargs="*", default=["ja", "ko", "en"])
    q.add_argument("--cond", nargs="*", default=["base", "thin", "overlap"])
    q.add_argument("--threads", type=int, default=2)
    q.add_argument("--out", type=Path, required=True)
    q = sub.add_parser("show")
    q.add_argument("files", type=Path, nargs="+")
    a = p.parse_args()
    if a.step == "run":
        run(a)
    else:
        show(a.files)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
