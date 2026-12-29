"""JamendoLyrics 영어 20곡을 개발과 봉인으로 나누고 받는다. 반주가 있는 실제 노래이고 단어마다 시각이 있다. 곡마다 크리에이티브 커먼즈 조건이 다르다(meta.csv의 LicenseType).

    python -I docs/eval_v085/jam_pick.py <폴더> [--rev <커밋>]

차례는 'v085|가수'의 SHA-256. 같은 가수의 곡은 같은 쪽에 둔다. 앞의 여섯이 개발, 나머지가 봉인이다. 사용자가 허락한 경우에만 받는다. 음원과 가사는 저장소에 넣지 않는다."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = "https://huggingface.co/datasets/jamendolyrics/jamendolyrics/resolve/"
REV = "de188c963fd4539bc769b3feb83582e5a9595e36"
DEV = 6


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("--rev", default=REV)
    a = p.parse_args()
    get = lambda path: urllib.request.urlopen(ROOT + a.rev + "/" + urllib.parse.quote(path), timeout=120).read()  # noqa: E731
    a.folder.mkdir(parents=True, exist_ok=True)
    meta = get("JamendoLyrics.csv")
    rows = [r for r in csv.DictReader(meta.decode("utf-8-sig").splitlines()) if r["Language"] == "English"]
    by: dict = {}
    for r in rows:
        by.setdefault(r["Artist"].strip().lower(), []).append(r)
    order = sorted(by, key=lambda x: hashlib.sha256(("v085|" + x).encode()).hexdigest())
    out: dict = {"dev": [], "seal": []}
    for who in order:
        split = "dev" if len(out["dev"]) < DEV else "seal"
        for r in by[who]:
            out[split].append({"who": r["Artist"], "file": r["Filepath"], "licence": r["LicenseType"], "genre": r["Genre"], "overlap": r["LyricOverlap"], "polyphonic": r["Polyphonic"], "nonlexical": r["NonLexical"]})

    def one(x):
        stem = x["file"][: -len(".mp3")]
        for path, name in (("subsets/en/mp3/" + x["file"], "song.mp3"), (f"annotations/words/{stem}.csv", "words.csv"), (f"annotations/lines/{stem}.csv", "lines.csv"), (f"lyrics/{stem}.words.txt", "words.txt"), (f"lyrics/{stem}.txt", "lines.txt")):
            f = a.folder / x["id"] / name
            f.parent.mkdir(exist_ok=True)
            if not f.exists():
                f.write_bytes(get(path))
            x["sha256 " + f.name] = hashlib.sha256(f.read_bytes()).hexdigest()

    for s, xs in out.items():
        for i, x in enumerate(xs):
            x["id"] = f"j{s}{i:02d}"
    with ThreadPoolExecutor(1) as ex:  # 서버가 너무 잦은 요청(429)을 거절하면 잠시 뒤 다시 실행한다. 받은 파일은 다시 받지 않는다
        list(ex.map(one, [x for xs in out.values() for x in xs]))
    (a.folder / "picked.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print({k: (len(v), len({x["who"] for x in v})) for k, v in out.items()}, [(x["id"], x["licence"], x["overlap"], x["polyphonic"], x["nonlexical"]) for v in out.values() for x in v])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
