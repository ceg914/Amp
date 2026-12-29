"""두 결과를 같은 자료에서 견주고 곡 단위로 되뽑는다 (v0.8.5). score8.py --out의 파일 둘을 읽는다. 모델을 부르지 않는다.

    python docs/eval_v085/final.py <앞.json> <뒤.json> --scenes <작업>/<나눔>/scenes.json [--name N-seal] --out docs/eval_v085/results/seal_vnseal.json
    python docs/eval_v085/final.py show <결과.json> …

- 모든 값에 분자와 분모, 곡 수와 가수 수를 적는다. 찾지 못한 음절은 분모에 남긴다
- 되뽑기: 곡을 단위로 짝지어 1만 번, 씨앗 850. 두 곡을 더한 장면은 곡이 겹치는 장면끼리 한 묶음이다. 묶음이 다섯보다 적으면 구간을 내지 않는다
- 비율의 차이는 %p, 받아쓰기 오류의 차이는 상대값(%)도 함께 적는다"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent / "eval_v080"), str(HERE.parent / "eval_v076")]
MAIN = {"en": "WER 정규화", "ja": "CER 읽기", "ko": "CER 정규화"}
ROUNDS, SEED, FEW, RIGHT, WHOLE = 10000, 850, 5, 0.30, 0.6


def clusters(scenes: list[dict]) -> list[int]:
    """장면마다 묶음 번호. 곡을 나눠 가진 장면은 한 묶음이다. 곡이 적혀 있지 않으면(합성) 장면이 곧 곡이다."""
    root = list(range(len(scenes)))

    def find(i):
        while root[i] != i:
            i = root[i]
        return i

    seen: dict[str, int] = {}
    for i, s in enumerate(scenes):
        for song in s.get("songs") or [f"#{i}"]:
            if song in seen:
                root[find(i)] = find(seen[song])
            seen.setdefault(song, i)
    return [find(i) for i in range(len(scenes))]


def table_of(o: dict) -> dict:
    """{(지표, 언어): {장면: [분자, 분모]}}"""
    out: dict = defaultdict(lambda: defaultdict(lambda: [0, 0]))

    def add(key, scene, x, n):
        for lang in {key[1], "all"}:
            c = out[key[0], lang][scene]
            c[0] += x
            c[1] += n

    lang_of = {(r["scene"], r["voice"]): r["lang"] for r in o["lines"]}
    for r in o["lines"]:
        s, g, e, n = r["all"][MAIN[r["lang"]]]
        for name, x in (("받아쓰기 오류", s + g + e), ("바뀜", s), ("빠짐", g), ("더함", e)):
            add((name, r["lang"]), r["scene"], x, n)
    for r in o["drafts"]:
        lang = lang_of.get((r["scene"], r["voice"]), "none")
        good = r["cer"] is not None and r["cer"] <= RIGHT
        add(("맞는 줄을 처음에 고름" if good else "틀린 줄을 처음에 고름", lang), r["scene"], bool(r["default"]), 1)
    for r in o["empty"]:
        lang = lang_of.get((r["scene"], r["voice"]), "none")
        add(("가사 없는 자리의 말 (초안, 성부마다)", lang), r["scene"], r["words"], 1)
        add(("가사 없는 자리의 말 (처음에 고름, 성부마다)", lang), r["scene"], r["default"], 1)
    voice: dict = {}
    for r in o["sounds"]:
        if r["way"] == "V주석확인":
            continue
        if r["q"] is None:
            voice[r["scene"], r["voice"]] = r
    for r in o["sounds"]:
        if r["way"] == "V주석확인" or r["q"] is None:
            continue
        for side, name in (("start", "시작"), ("end", "끝")):
            e = None if r[side] is None else abs(r[side])
            add((f"{name} ±50ms", r["lang"]), r["scene"], e is not None and e <= 0.05, 1)
            add((f"{name} ±100ms", r["lang"]), r["scene"], e is not None and e <= 0.1, 1)
            add((f"{name} 1초 초과", r["lang"]), r["scene"], e is not None and e > 1, 1)
        add(("정렬하지 못함", r["lang"]), r["scene"], r["start"] is None, 1)
        if r["start"] is None:
            continue
        v = voice[r["scene"], r["voice"]]
        whole = v["warn_s"] > WHOLE * v["sung"]
        if abs(r["start"]) > 1:
            add(("1초 초과 경고 탐지", r["lang"]), r["scene"], bool(r.get("warned")) and not whole, 1)
        elif abs(r["start"]) <= 0.1:
            add(("정상 음절 오경보", r["lang"]), r["scene"], bool(r.get("warned")), 1)
    for (scene, _i), v in voice.items():
        add(("경고 시간", lang_of.get((scene, _i), "none")), scene, v["warn_s"], v["sung"])
    return out


def spread(o: dict, lang: str) -> dict:
    out = {}
    for side in ("start", "end"):
        e = np.sort([np.inf if r[side] is None else abs(r[side]) for r in o["sounds"] if r["q"] is not None and r["way"] != "V주석확인" and lang in ("all", r["lang"])])
        if len(e):
            out[side] = {f"p{int(100 * p)}_ms": None if not np.isfinite(x := float(e[min(len(e) - 1, int(np.ceil(p * len(e))) - 1)])) else round(1000 * x) for p in (0.5, 0.9, 0.95)}
    return out


def compare(a: dict, b: dict, scenes: list[dict]) -> dict:
    for part in ("lines", "sounds"):  # 한쪽에만 있는 장면이 섞이면 짝지은 비교가 아니다
        x, y = ({(r["way"], r["scene"], r["voice"]) for r in o[part]} for o in (a, b))
        if x != y:
            raise SystemExit(f"두 결과의 성부가 다릅니다 ({part}: {len(x)} · {len(y)}). 빠진 것을 마저 돌리세요.")
    A, B, group = table_of(a), table_of(b), clusters(scenes)
    rng, out = np.random.default_rng(SEED), {}
    for key in sorted(set(A) | set(B)):
        x, y = A.get(key, {}), B.get(key, {})
        units = sorted({group[k] for k in {*x, *y}})
        sums = np.array([[sum(t.get(k, (0, 0))[c] for k in {*x, *y} if group[k] == u) for t in (x, y) for c in (0, 1)] for u in units], float)
        ta, na, tb, nb = sums.sum(0)
        row = {"a": [round(float(ta), 2), round(float(na), 2)], "b": [round(float(tb), 2), round(float(nb), 2)], "units": len(units)}
        if na and nb:
            row["diff_pp"] = round(float(100 * (tb / nb - ta / na)), 2)
            if ta:
                row["relative"] = round(float(100 * (tb / nb) / (ta / na) - 100), 1)
            if len(units) >= FEW:
                p = sums[rng.integers(0, len(units), (ROUNDS, len(units)))].sum(1)
                ok = (p[:, 1] > 0) & (p[:, 3] > 0)
                d = 100 * (p[ok, 2] / p[ok, 3] - p[ok, 0] / p[ok, 1])
                row["ci_pp"] = [round(float(q), 2) for q in np.percentile(d, [2.5, 97.5])]
                if ta:
                    ok &= p[:, 0] > 0
                    q = 100 * (p[ok, 2] / p[ok, 3]) / (p[ok, 0] / p[ok, 1]) - 100
                    row["ci_relative"] = [round(float(z), 1) for z in np.percentile(q, [2.5, 97.5])]
            else:
                row["ci_pp"] = None
                row["why"] = f"묶음이 {len(units)}개뿐이라 구간을 내지 않음"
        out.setdefault(key[0], {})[key[1]] = row
    langs = sorted({r["lang"] for r in a["lines"]}) + ["all"]
    size = {lang: {"scenes": len(k := [s for s in scenes if lang in ("all", s["lang"])]), "songs": len({q for s in k for q in s.get("songs", [])}) or None, "singers": len({q for s in k for q in s.get("who", [])}) or None} for lang in langs}
    return {"size": size, "times": {lang: {"a": spread(a, lang), "b": spread(b, lang)} for lang in langs}, "metrics": out}


def show(files) -> str:
    out = []
    for f in files:
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        out.append(f"### {d['name']}: {d['from']} → {d['to']}\n\n" + ", ".join(f"{k} 장면 {v['scenes']}·곡 {v['songs']}·가수 {v['singers']}" for k, v in d["size"].items()) + "\n\n| 지표 | 언어 | 앞 | 뒤 | 차이 (%p) | 95% 구간 | 상대 (%) |\n|---|---|---|---|---|---|---|")
        for m, by in d["metrics"].items():
            for lang, r in by.items():
                g = lambda v: f"{v[0]:g}/{v[1]:g}"  # noqa: E731
                out.append(f"| {m} | {lang} | {g(r['a'])} | {g(r['b'])} | {r.get('diff_pp', '')} | {r.get('ci_pp') or '없음'} | {r.get('relative', '')} |")
        out.append("")
    return "\n".join(out)


def main() -> int:
    if sys.argv[1:2] == ["show"]:
        print(show(sys.argv[2:]))
        return 0
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", type=Path, nargs=2)
    p.add_argument("--scenes", type=Path, required=True)
    p.add_argument("--name", default="")
    p.add_argument("--from", dest="a", default="v0.8.0")
    p.add_argument("--to", dest="b", default="v0.8.5")
    p.add_argument("--way", default="", help="C와 T가 함께 있는 결과에서 하나만")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    x, y = (json.loads(f.read_text(encoding="utf-8")) for f in a.files)
    for o in (x, y):
        for k in ("lines", "sounds", "empty", "drafts"):
            o[k] = [r for r in o[k] if a.way in ("", r["way"])]
    d = {"name": a.name or x["split"], "from": a.a, "to": a.b, **compare(x, y, json.loads(a.scenes.read_text(encoding="utf-8")))}
    if a.out:
        a.out.write_text(json.dumps(d, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(show([a.out]))
    else:
        print(json.dumps(d, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
