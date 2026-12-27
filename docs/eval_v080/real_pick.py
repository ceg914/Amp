"""실제 가창 자료(GTSinger, CC BY-NC-SA 4.0)에서 쓸 조각을 고르고 받는다 (v0.8.0 평가). 음원과 가사는 저장소에 넣지 않는다.

    python -I docs/eval_v080/real_pick.py list <목록.json>            공개 파일 목록을 읽는다
    python -I docs/eval_v080/real_pick.py pick <목록.json> <고른것.json>
    python -I docs/eval_v080/real_pick.py get <고른것.json> <폴더>    받고 SHA-256을 적는다

고르는 규칙은 결과를 보기 전에 정했다. 사람으로 dev와 final을 나누고, 두 쪽에 같은 곡이 있으면 final에서 뺀다. 가창 기법이 아닌 보통 노래(Control_Group)만 쓴다.
곡의 차례와 조각의 차례는 경로의 SHA-256으로 정한다. 이 자료를 받으면 자료의 이용 조건(비상업, 사용 책임)에 동의하는 것이므로 사용자가 허락한 경우에만 받는다."""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = "https://huggingface.co/datasets/GTSinger/GTSinger/resolve/main/"
API = "https://huggingface.co/api/datasets/GTSinger/GTSinger/tree/main/"
WHO = {"dev": {"KO-Soprano-1": 10, "JA-Soprano-1": 10, "EN-Alto-1": 10}, "final": {"KO-Soprano-2": 10, "KO-Tenor-1": 10, "JA-Tenor-1": 15, "EN-Alto-2": 8, "EN-Tenor-1": 8}}
PER_SONG = 2


def tree(p: str) -> list:
    out, url = [], API + urllib.parse.quote(p) + "?recursive=true&limit=1000"
    while url:
        r = urllib.request.urlopen(url, timeout=60)
        out += json.load(r)
        link = r.headers.get("Link", "")
        url = link.split("<")[1].split(">")[0] if "next" in link else None
    return out


def key(s: str) -> str:
    return hashlib.sha256(("v080|" + s).encode()).hexdigest()


def pick(rows: list) -> dict:
    size = {p: s for p, s in rows}
    songs = defaultdict(lambda: defaultdict(list))
    for p in size:
        q = p.split("/")
        if p.endswith(".wav") and len(q) == 6 and q[4] == "Control_Group" and p[:-4] + ".json" in size and p[:-4] + ".TextGrid" in size and size[p] > 400_000:
            songs[q[1]][q[3].strip().lower()].append(p)
    out: dict = {"dev": [], "final": []}
    used: set = set()
    for split, who in WHO.items():
        for name, want in who.items():
            got = []
            for song in sorted((s for s in songs[name] if split == "dev" or s not in used), key=key):
                if len(got) >= want:
                    break
                got += sorted(songs[name][song], key=key)[:PER_SONG]
                if split == "dev":
                    used.add(song)
            out[split] += [{"who": name, "path": p, "bytes": size[p]} for p in got[:want]]
    a, b = ({x["path"].split("/")[3].strip().lower() for x in out[s]} for s in ("dev", "final"))
    assert not a & b and not set(WHO["dev"]) & set(WHO["final"])
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["list", "pick", "get"])
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path, nargs="?")
    a = p.parse_args()
    if a.step == "list":
        a.a.write_text(json.dumps([(x["path"], x["size"]) for lang in ("Korean", "Japanese", "English") for x in tree(lang) if x["type"] == "file"], ensure_ascii=False), encoding="utf-8")
    elif a.step == "pick":
        got = pick(json.loads(a.a.read_text(encoding="utf-8")))
        a.b.write_text(json.dumps(got, ensure_ascii=False, indent=1), encoding="utf-8")
        print({k: (len(v), round(sum(x["bytes"] for x in v) / 1e6, 1)) for k, v in got.items()})
    else:
        got = json.loads(a.a.read_text(encoding="utf-8"))
        for split, xs in got.items():
            for i, x in enumerate(xs):
                d = a.b / split
                d.mkdir(parents=True, exist_ok=True)
                x["id"] = f"{split}{i:02d}"
                for ext in (".wav", ".json", ".TextGrid"):
                    f = d / (x["id"] + ext)
                    if not f.exists():
                        f.write_bytes(urllib.request.urlopen(ROOT + urllib.parse.quote(x["path"][:-4] + ext), timeout=120).read())
                    x["sha256" + ext] = hashlib.sha256(f.read_bytes()).hexdigest()
        a.a.write_text(json.dumps(got, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
