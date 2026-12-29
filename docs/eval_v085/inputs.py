"""평가 입력의 명세와 겹침 검사 (T125). 곡 이름, 가사, 음원은 적지 않는다. 지문과 수만 적는다.

    python docs/eval_v085/inputs.py sources --gts <폴더> --old-gts <v0.8.0의 GTSinger 폴더> --jam <폴더> --out docs/eval_v085/results/sources.json     받은 자료: 첫 실험 전에 적는다
    python docs/eval_v085/inputs.py scenes <작업> --out docs/eval_v085/results/inputs_dev.json [--seal]                                             만든 장면

겹침: 곡 이름, 가사 본문(글자 12개 넘게 이어서 같은 조각), 소리의 SHA-256, 가수. 가사를 모델로 고치거나 정답을 바꾸지 않는다."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent / "eval_v080"), str(HERE.parent / "eval_v076")]
sys.path.append(str(HERE))
RUN = 12  # 글자. 짧은 감탄이나 흔한 말은 넘긴다
h = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731
REST = ("<AP>", "<SP>")


def norm(t: str) -> str:
    return re.sub(r"[\W_]+", "", t).casefold()


def shingles(t: str) -> set[str]:
    return {t[i:i + RUN] for i in range(max(0, len(t) - RUN + 1))}


def longest(xs: list[str], ys: list[str]) -> int:
    """두 묶음에서 이어서 같은 가장 긴 글자 수. 영어 12글자는 흔한 말 서너 낱말이라, 같은 노래인지는 이 길이로 본다."""
    best = 0
    for x in xs:
        for y in ys:
            n = max(RUN, best + 1)
            while len(x) >= n and len(y) >= n and {x[i:i + n] for i in range(len(x) - n + 1)} & {y[i:i + n] for i in range(len(y) - n + 1)}:
                best, n = n, n + 1
    return best


def clips(folder: Path, split: str) -> list[dict]:
    """GTSinger 조각: 곡·가수·가사의 지문."""
    out = []
    for x in json.loads((folder / "picked.json").read_text(encoding="utf-8"))[split]:
        t = norm("".join(w["word"] for w in json.loads((folder / "audio" / split / f"{x['id']}.json").read_text(encoding="utf-8")) if w["word"] not in REST))
        out.append({"id": x["id"], "who": x["who"], "song": h(x["path"].split("/")[3].strip().lower().encode())[:12], "wav": h((folder / "audio" / split / f"{x['id']}.wav").read_bytes()), "truth": h((folder / "audio" / split / f"{x['id']}.json").read_bytes()), "grid": h((folder / "audio" / split / f"{x['id']}.TextGrid").read_bytes()), "_t": t})
    return out


def sources(a) -> None:
    sets = {"V-dev": clips(a.old_gts, "dev"), "V-final": clips(a.old_gts, "final"), "N-dev": clips(a.gts, "dev"), "N-seal": clips(a.gts, "seal"), "N-sealJ": clips(a.gts, "sealj")}
    jam = json.loads((a.jam / "picked.json").read_text(encoding="utf-8"))
    for s in ("dev", "seal"):
        sets[f"J-{s}"] = [{"id": x["id"], "who": h(x["who"].lower().encode())[:12], "song": h(x["file"].lower().encode())[:12], "licence": x["licence"], "wav": x["sha256 song.mp3"], "truth": x["sha256 words.csv"], "text": x["sha256 words.txt"], "_t": norm((a.jam / x["id"] / "words.txt").read_text(encoding="utf-8"))} for x in jam[s]]
    pairs = {}
    ks = list(sets)
    for i, p in enumerate(ks):
        for q in ks[i + 1:]:
            x, y = sets[p], sets[q]
            sy = set().union(*(shingles(r["_t"]) for r in y))
            pairs[f"{p}·{q}"] = {"곡": len({r["song"] for r in x} & {r["song"] for r in y}), "가수": len({r["who"] for r in x} & {r["who"] for r in y}), "소리": len({r["wav"] for r in x} & {r["wav"] for r in y}), "가사가 이어서 겹치는 조각": sum(bool(shingles(r["_t"]) & sy) for r in x), "가장 긴 겹침(글자)": longest([r["_t"] for r in x], [r["_t"] for r in y])}
    out = {"run_chars": RUN, "scripts": {f.name: h(f.read_bytes()) for f in sorted(HERE.glob("*.py"))}, "overlap": pairs,
           "sets": {k: {"clips": len(v), "songs": len({r["song"] for r in v}), "singers": len({r["who"] for r in v}), "rows": [{q: z for q, z in r.items() if q != "_t"} for r in v]} for k, v in sets.items()}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print({k: (v["clips"], v["songs"], v["singers"]) for k, v in out["sets"].items()})
    print("\n".join(f"{k}: {v}" for k, v in pairs.items() if any(v.values())))


def scenes(a) -> None:
    import cases8  # noqa: F401 - 피클이 찾는다
    import numpy as np

    sys.modules.setdefault("cases", cases8)
    out: dict = {"splits": {}}
    for d in sorted(a.work.iterdir()):
        if not (d / "scenes.json").exists() or ("seal" in d.name) != a.seal:
            continue
        names, rows = json.loads((d / "scenes.json").read_text(encoding="utf-8")), []
        for k, m in enumerate(names):
            vs = pickle.loads((d / f"{k:02d}" / "voices.pkl").read_bytes())
            rows.append({"scene": k, "name": m["name"], "seconds": m["seconds"], "langs": sorted({x[0] for v in vs for x in v.lines}), "voices": len(vs), "lines": sum(len(v.lines) for v in vs), "units": sum(len(v.sounds) for v in vs), **{q: m[q] for q in ("who", "songs", "licence") if q in m and d.name[:2] != "vj"},
                         "wave_sha256": h(b"".join(np.asarray(v.wave, np.float32).tobytes() for v in vs)), "truth_sha256": h(json.dumps([[v.lines, [(s.text, s.start, s.end) for s in v.sounds]] for v in vs], ensure_ascii=False, default=float).encode())})
        out["splits"][d.name] = {"scenes": len(rows), "voices": sum(r["voices"] for r in rows), "seconds": round(sum(r["seconds"] for r in rows), 1), "frozen": (d / "FROZEN").read_text(encoding="utf-8") if (d / "FROZEN").exists() else None, "rows": rows}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print({k: (v["scenes"], v["voices"], v["seconds"]) for k, v in out["splits"].items()})


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="step", required=True)
    q = sub.add_parser("sources")
    for n in ("--gts", "--old-gts", "--jam", "--out"):
        q.add_argument(n, type=Path, required=True)
    q = sub.add_parser("scenes")
    q.add_argument("work", type=Path)
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--seal", action="store_true")
    a = p.parse_args()
    {"sources": sources, "scenes": scenes}[a.step](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
