"""평가 입력의 명세를 적는다: 장면마다 길이, 언어, 성부 수, 줄 수, 소리와 정답의 SHA-256. 가사와 음원은 적지 않는다.

    python docs/eval_v080/inputs.py <작업> [--old <v0.7.6 작업>] [--picked <picked.json>] --out docs/eval_v080/results/inputs.json

나눔끼리 겹치는 소리, 실가창의 곡과 부른 사람이 없는지도 함께 확인한다."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE), str(HERE.parent / "eval_v076")]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work", type=Path)
    ap.add_argument("--old", type=Path)
    ap.add_argument("--picked", type=Path, help="real_pick.py가 적은 목록")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import cases8
    import numpy as np

    picked = {r["id"]: r for rows in json.loads(a.picked.read_text(encoding="utf-8")).values() for r in rows} if a.picked else {}
    h = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731
    out: dict = {"seeds": {}, "splits": {}}
    waves: dict[str, set] = {}
    for f in ("cases8.py", "leak_cases.py", "real_pick.py", "real_scene.py"):
        out["seeds"][f] = h((HERE / f).read_bytes())
    todo = [(a.work, s, s) for s in ("dev", "final", "vdev", "vfinal", "mdev", "mfinal", "xdev", "xfinal")] + ([(a.old, "dev", "R 개발"), (a.old, "final", "R 최종")] if a.old else [])
    for work, split, name in todo:
        sys.modules["cases"] = cases8.OLD if name[0] == "R" else cases8
        rows = []
        names = json.loads((work / split / "scenes.json").read_text(encoding="utf-8")) if (work / split / "scenes.json").exists() else []
        for d in sorted((work / split).glob("[0-9][0-9]")):
            if not (d / "voices.pkl").exists():
                continue
            vs = pickle.loads((d / "voices.pkl").read_bytes())
            k = int(d.name)
            waves.setdefault(name, set()).update(h(np.asarray(v.wave, np.float32).tobytes()) for v in vs if split[0] not in "mx")
            rows.append({"scene": k, "name": names[k]["name"] if names else (cases8.OLD if name[0] == "R" else cases8).SCENES[split][k][0], "voices": len(vs), "seconds": round(len(vs[0].wave) / cases8.SR, 2),
                         "langs": sorted({x[0] for v in vs for x in v.lines}), "lines": sum(len(v.lines) for v in vs), "units": sum(len(v.sounds) for v in vs),
                         "wave_sha256": h(b"".join(np.asarray(v.wave, np.float32).tobytes() for v in vs)), "truth_sha256": h(json.dumps([[v.lines, [(s.text, s.start, s.end) for s in v.sounds]] for v in vs], ensure_ascii=False, default=float).encode())})
            if picked and names and names[k].get("who"):
                rows[-1] |= {"who": names[k]["who"], "source_sha256": [picked[c["id"]]["sha256.wav"] for c in names[k]["clips"]], "songs": sorted({h(picked[c["id"]]["path"].split("/")[3].lower().encode())[:12] for c in names[k]["clips"]})}  # 곡 이름은 지문만
        if rows:
            out["splits"][name] = {"scenes": len(rows), "voices": sum(r["voices"] for r in rows), "seconds": round(sum(r["seconds"] for r in rows), 1), "rows": rows}
    ks = sorted(waves)
    out["shared_waves"] = {f"{x}·{y}": len(waves[x] & waves[y]) for i, x in enumerate(ks) for y in ks[i + 1:]}
    if {"vdev", "vfinal"} <= set(out["splits"]):
        x, y = ({"who": {w for r in out["splits"][s]["rows"] for w in r.get("who", ())}, "songs": {w for r in out["splits"][s]["rows"] for w in r.get("songs", ())}} for s in ("vdev", "vfinal"))
        out["shared_singers"], out["shared_songs"] = sorted(x["who"] & y["who"]), sorted(x["songs"] & y["songs"])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print({k: (v["scenes"], v["voices"], v["seconds"]) for k, v in out["splits"].items()}, "겹치는 소리", {k: v for k, v in out["shared_waves"].items() if v}, "겹치는 사람·곡", out.get("shared_singers"), out.get("shared_songs"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
