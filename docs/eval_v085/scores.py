"""MusicXML의 두 가지 적는 법을 같은 자료로 견준다 (T127). 모델을 쓰지 않는다. 글자와 음표는 지어낸 것이다 (docs/eval_v080/formats.py).

    python docs/eval_v085/scores.py make <폴더>                    <폴더>/bars(기본: 마디에 맞춘 악보)와 <폴더>/clock(실제 시각 우선)을 만든다
    python docs/eval_v085/scores.py check <폴더>                   파일을 직접 풀어 읽는다 (앱의 읽기 코드를 쓰지 않는다) = 내보내기에서 생긴 차이
    python docs/eval_v085/scores.py openutau <폴더> <bars 값> <clock 값>   OpenUtau의 읽기 코드가 읽은 값 (docs/eval_v080/external) = 받는 쪽에서 생긴 차이
    python docs/eval_v085/scores.py musescore <폴더> <bars 저장본> <clock 저장본>"""

from __future__ import annotations

import functools
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent / "eval_v080")]
import formats as F  # noqa: E402

WAYS = ("bars", "fine", "clock")


def make(folder: Path) -> None:
    from amp.export import harmony_export as X

    base = X.HarmonyExportOptions
    try:
        for w in WAYS:
            X.HarmonyExportOptions = functools.partial(base, score_time=w)
            F.make(folder / w)
    finally:
        X.HarmonyExportOptions = base


def rows(folder: Path, reader, way: str) -> list[dict]:
    out = F.total(F._rows(folder / way, reader, ("musicxml",), blank=("a",)))
    return [{"적는 법": way, **{k: v for k, v in r.items() if k != "형식"}} for r in out]


def main() -> int:
    cmd, folder, *rest = sys.argv[1], Path(sys.argv[2]), *map(Path, sys.argv[3:])
    if cmd == "make":
        make(folder)
        return 0
    out = []
    for i, w in enumerate(WAYS):
        if cmd == "check":
            reader = lambda fmt, name, w=w: F.read(fmt, (folder / w / name).read_bytes())  # noqa: E731
        elif cmd == "openutau":
            seen = json.loads(rest[i].read_text(encoding="utf-8"))

            def reader(fmt, name, seen=seen):
                d = seen[name]
                if "error" in d:
                    print(name, d["error"])
                    return None
                tempo = [(t["position"] / 480, t["bpm"]) for t in d["tempos"]]
                at = F.clock(tempo)
                return [[{"start": at(n["on"] / 480), "end": at((n["on"] + n["duration"]) / 480), "pitch": n["tone"], "lyric": n["lyric"]} for n in p["notes"]] for p in d["parts"]], [(at(q), b) for q, b in tempo]
        else:
            def reader(fmt, name, d=rest[i]):
                f = d / (name + ".musicxml")
                return F.read("musicxml", f.read_bytes()) if f.exists() else None
        out += rows(folder, reader, w)
    print(F.table(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
