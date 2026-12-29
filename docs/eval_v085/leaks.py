"""성부 사이 누설 판정의 채점 (v0.8.2). 모델을 부르지 않는다. 정답의 정의와 분모는 v0.8.0과 같다 (docs/eval_v080/leaks.py).

    python docs/eval_v085/leaks.py facts <작업> --split mndev --way C --out <근거.json>
    python docs/eval_v085/leaks.py score <근거.json> …          지금 규칙
    python docs/eval_v085/leaks.py ablate <근거.json> …         근거를 하나씩 뺀 비교

facts는 줄마다 세 가지를 더 적는다. apart: 서로 다른 음이 함께 있는 비율. known: 상대 성부에 넣어 둔 가사와 맞는 비율. mine_known: 이 성부에 넣어 둔 가사와 맞는 비율.
'넣어 둔 가사'는 정답 가사를 앱이 자동으로 맞춘 것이다. 사용자가 가사를 이미 넣은 때를 흉내 낸 것이므로 받아쓰기만으로 판정한 값과 따로 적는다. 가사는 파일에 적지 않는다."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLDER = HERE.parent / "eval_v080"
sys.path[:0] = [str(HERE.parents[1]), str(OLDER), str(HERE.parent / "eval_v076")]
_spec = importlib.util.spec_from_file_location("leaks_v080", OLDER / "leaks.py")
OLD = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(OLD)
PAIR = ("same", "elsewhere", "gap_db", "own", "follow", "copy", "apart", "known")


def known(work: Path, split: str, tag: str, k: int, way: str) -> dict:
    """성부마다 넣어 둔 가사 (정답 가사를 앱이 맞춘 것)."""
    from amp.lyrics import draft as DR

    got = json.loads((work / split / f"{k:02d}" / f"result{tag}.json").read_text(encoding="utf-8"))["drafts"]
    out = {}
    for key, g in got.items():
        if key[0] == way and "align" in g:
            out[int(key[1:])] = DR.from_dict(g["align"]).lyrics
    return out


def facts(a) -> None:
    OLD.facts(a)
    from amp.engine.harmony import lyric_leak as LL
    from amp.lyrics import draft as DR

    rows = json.loads(a.out.read_text(encoding="utf-8"))
    cache: dict = {}
    for r in rows:
        at = (r["scene"], r["way"])
        if at not in cache:
            got = json.loads((a.work / a.split / f"{r['scene']:02d}" / f"result{a.tag}.json").read_text(encoding="utf-8"))["drafts"]
            cache[at] = known(a.work, a.split, a.tag, *at), {int(q[1:]): LL.of_draft(DR.from_dict(g["asr"])) for q, g in got.items() if q[0] == r["way"]}
        lyr, said = cache[at]
        x, y = next((s, e) for lid, s, e, _t in said[r["voice"]].lines if lid == r["line"])
        cs = [c for c in said[r["voice"]].chars if x <= c[1] <= y]
        text, words = "".join(c[0] for c in cs), lambda v, *at: round(LL.within(text, t), 3) if v in lyr and (t := LL.entered(lyr[v], *at)) else None  # noqa: E731, B023
        r["mine_known"] = words(r["voice"], x, y)
        for p in r["pairs"]:
            p["known"] = words(p["other"])
    a.out.write_text(json.dumps(rows, ensure_ascii=False, indent=0), encoding="utf-8")


def score(rows: list[dict], drop=(), mine=False) -> dict:
    """drop: 쓰지 않을 근거. mine: 이 성부에 넣어 둔 가사도 안다고 본다."""
    from amp.engine.harmony import lyric_leak as LL

    out: dict = {}
    for r in rows:
        ps = tuple(LL.Pair(str(p["other"]), f"성부 {p['other'] + 1}", **{k: None if k in drop else p.get(k) for k in PAIR}) for p in r["pairs"])
        kind = LL.decide(r["chars"], ps, mine=r.get("mine_known") if mine and "known" not in drop else None)[0]
        what = "정상(함께)" if r["together"] else {"normal": "정상(혼자·다른 가사)", "leak": "누설", "wrong": "틀린 말"}[r["truth"]]
        for g in (f"{r['split']} {r['way']}", "모두"):
            t = out.setdefault(g, {}).setdefault(what, dict.fromkeys((*LL.LABELS, "n"), 0))
            t[kind] += 1
            t["n"] += 1
    return out


def line(t: dict) -> str:
    leak, ok, both, wrong = (t.get(k, {}) for k in ("누설", "정상(혼자·다른 가사)", "정상(함께)", "틀린 말"))
    n = ok.get("n", 0) + both.get("n", 0)
    return (f"누설 {leak.get('leak', 0)}/{leak.get('n', 0)} (보류 {leak.get('hold', 0)}) · 정상 오경보 {ok.get('leak', 0) + both.get('leak', 0)}/{n} · 함께 부른 줄 오경보 {both.get('leak', 0)}/{both.get('n', 0)} · 정상 보류 {ok.get('hold', 0) + both.get('hold', 0)}/{n}"
            f" · 틀린 말을 누설이라 함 {wrong.get('leak', 0)}/{wrong.get('n', 0)}")


def main() -> int:
    if sys.argv[1:2] and sys.argv[1] in ("score", "ablate"):
        rows = [r for f in sys.argv[2:] for r in json.loads(Path(f).read_text(encoding="utf-8"))]
        sets = {"받아쓰기만": ({"known"}, False), "두 성부의 가사를 넣어 둠": (set(), True)}
        if sys.argv[1] == "ablate":
            sets |= {f"받아쓰기만 − {k}": ({"known", k}, False) for k in ("gap_db", "own", "copy", "apart")}
        print(json.dumps({q: {g: line(t) for g, t in score(rows, *x).items()} for q, x in sets.items()}, ensure_ascii=False, indent=1))
        return 0
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["facts"])
    p.add_argument("work", type=Path)
    p.add_argument("--split", default="dev")
    p.add_argument("--way", nargs="*", default=["C"])
    p.add_argument("--tag", default="")
    p.add_argument("--old", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    facts(p.parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
