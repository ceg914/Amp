"""v0.8.5의 새 실가창 조각을 고르고 받는다. 규칙은 소리와 결과를 보기 전에 정했다. 음원과 가사는 저장소에 넣지 않는다.

    python -I docs/eval_v085/real_pick.py pick <파일 목록.json> <v0.8.0의 picked.json> <고른것.json>
    python -I docs/eval_v085/real_pick.py get <고른것.json> <폴더>

GTSinger(CC BY-NC-SA 4.0): v0.8.0에서 쓴 곡(개발·최종 모두)을 뺀다. 개발(dev)과 봉인 최종(seal)은 부른 사람과 곡이 겹치지 않는다. 가창 기법이 아닌 보통 노래(Control_Group)만 쓰고,
곡과 조각의 차례는 'v085|경로'의 SHA-256으로 정한다. 봉인 자료의 사람 다섯은 공개된 v0.8.0 최종 자료(V-final)의 사람과 같다. 한국어·일본어·영어로 부른 사람이 모두 여덟뿐이라 피할 수 없다.
이 자료를 받으면 이용 조건(비상업)에 동의하는 것이므로 사용자가 허락한 경우에만 받는다."""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.parse
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = "https://huggingface.co/datasets/GTSinger/GTSinger/resolve/main/"
WHO = {"dev": {"KO-Soprano-1": 16, "JA-Soprano-1": 14, "EN-Alto-1": 12}, "seal": {"KO-Soprano-2": 14, "KO-Tenor-1": 14, "JA-Tenor-1": 16, "EN-Alto-2": 10, "EN-Tenor-1": 10},
       "sealj": {"JA-Soprano-1": 14}}  # 일본어 봉인이 두 곡뿐이라 더한 층. 사람은 개발과 같고 곡만 다르다. 따로 적는다
PER_SONG = {"JA-Tenor-1": 8}  # 남은 곡이 둘뿐이다. 나머지는 곡마다 2조각
SMALL = 400_000  # 이보다 작은 파일(약 4초 이하)은 쓰지 않는다


def key(s: str) -> str:
    return hashlib.sha256(("v085|" + s).encode()).hexdigest()


def song(p: str) -> str:
    return p.split("/")[3].strip().lower()


def pick(rows: list, old: dict) -> dict:
    size = {p: s for p, s in rows}
    gone = {song(x["path"]) for v in old.values() for x in v}
    songs = defaultdict(lambda: defaultdict(list))
    for p in size:
        q = p.split("/")
        if p.endswith(".wav") and len(q) == 6 and q[4] == "Control_Group" and p[:-4] + ".json" in size and p[:-4] + ".TextGrid" in size and size[p] > SMALL and song(p) not in gone:
            songs[q[1]][song(p)].append(p)
    out: dict = {"dev": [], "seal": [], "sealj": []}
    used: set = set()
    for split in ("seal", "dev", "sealj"):  # 봉인 자료가 먼저 고른다. 남은 곡이 적다. sealj는 나중에 더해 마지막이다
        for name, want in WHO[split].items():
            got: list = []
            for s in sorted((s for s in songs[name] if s not in used), key=key):
                if len(got) >= want:
                    break
                got += sorted(songs[name][s], key=key)[: PER_SONG.get(name, 2)]
            out[split] += [{"who": name, "path": p, "bytes": size[p]} for p in got[:want]]
        used |= {song(x["path"]) for x in out[split]}
    a, b, c = ({song(x["path"]) for x in out[s]} for s in ("dev", "seal", "sealj"))
    assert not a & b and not a & c and not b & c and not (a | b | c) & gone and not set(WHO["dev"]) & set(WHO["seal"])
    return out


def get(f: Path, folder: Path) -> None:
    got = json.loads(f.read_text(encoding="utf-8"))

    def one(job):
        x, out, ext = job
        if not out.exists():
            out.write_bytes(urllib.request.urlopen(ROOT + urllib.parse.quote(x["path"][:-4] + ext), timeout=120).read())
        return x["id"], ext, hashlib.sha256(out.read_bytes()).hexdigest()

    jobs = []
    for split, xs in got.items():
        (folder / split).mkdir(parents=True, exist_ok=True)
        for i, x in enumerate(xs):
            x["id"] = f"n{split}{i:02d}"
            jobs += [(x, folder / split / (x["id"] + ext), ext) for ext in (".wav", ".json", ".TextGrid")]
    by = {x["id"]: x for xs in got.values() for x in xs}
    with ThreadPoolExecutor(6) as ex:
        for i, ext, h in ex.map(one, jobs):
            by[i]["sha256" + ext] = h
    f.write_text(json.dumps(got, ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["pick", "get"])
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path)
    p.add_argument("c", type=Path, nargs="?")
    a = p.parse_args()
    if a.step == "pick":
        got = pick(json.loads(a.a.read_text(encoding="utf-8")), json.loads(a.b.read_text(encoding="utf-8")))
        a.c.write_text(json.dumps(got, ensure_ascii=False, indent=1), encoding="utf-8")
        print({k: (len(v), len({song(x["path"]) for x in v}), round(sum(x["bytes"] for x in v) / 1e6, 1)) for k, v in got.items()}, {k: {w: sum(x["who"] == w for x in v) for w in WHO[k]} for k, v in got.items()})
    else:
        get(a.a, a.b)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
