"""성부 간 누설 판정의 채점 (rules.md '누설'). 모델을 부르지 않는다. evaluate.py run이 적은 초안과 분리 파형을 읽는다.

    python docs/eval_v080/leaks.py facts <작업> --split dev [--way C T] [--old] --out <근거.json>
    python docs/eval_v080/leaks.py score <근거.json> …

정답: 줄의 때에 그 성부가 부른 정답 글자와 견줘 절반 넘게 맞으면 '정상'이고 상대도 같은 말을 불렀으면 '정상(함께)'이다. 그 성부의 정답과는 맞지 않고(35% 아래) 상대의
정답과 절반 넘게 맞으면 '누설'이다. 둘 다 아니면 '틀린 말'이고 정밀도·재현율에서 뺀다 (수는 적는다). 가사는 파일에 적지 않는다."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE), str(HERE.parent / "eval_v076")]


def truth_chars(v):
    """성부의 정답 글자와 때. 합성·주석 자료의 음절마다 (읽기, 시작, 끝)."""
    from amp.devtools import voice_lyrics_scores as S
    from amp.lyrics import guard as GD
    from amp.lyrics import ops
    from amp.lyrics import pronunciation as PR

    out = []
    for q, (lang, text, a, b) in enumerate(v.lines):
        t = ops.make_text(text, lang)
        pr = PR.generate(t)
        keys = [GD.letters((pr[s.id].text if s.id in pr else "") or s.text) for s in t.syllables]
        ss = [s for s in v.sounds if a - 0.05 <= s.start < b + 0.05]
        at = {i: (s.start, s.end) for s, g in zip(ss, S.pieces([s.text for s in ss], [x.text for x in t.syllables])) for i in g}  # 영어의 정답은 낱말마다 하나다
        out += [(c, *at.get(i, (a, b))) for i, k in enumerate(keys) for c in k]
    return sorted(out, key=lambda x: x[1])


def facts(a) -> None:
    from amp.engine.harmony import lyric_leak as LL
    from amp.engine.harmony import voice_evidence as VE
    from amp.lyrics import draft as DR
    from amp.lyrics import pronunciation as PR
    from amp.project import separation_store as SS
    from score8 import _load

    from amp.lyrics.pronunciation import english

    PR.enable_kanji()
    if (path := english.find_installed()) is not None:  # 인식할 때와 같은 발음으로 견준다. 사전이 없으면 영어 철자와 발음 기호를 견주게 된다
        PR.enable_english(path)
    rows = []
    for k, _name, vs, res, _C in _load(a.work, a.split, a.tag, a.old):
        d = a.work / a.split / f"{k:02d}"
        for way in a.way:
            ds = {int(x[1:]): DR.from_dict(g["asr"]) for x, g in res["drafts"].items() if x[0] == way}
            if not ds:
                continue
            s = SS.listing(d / ("truth" if way == "T" else "harmony"))[0]
            r = s.result()
            slot = {i: x.input["slot"] for i, x in ds.items()}
            ev = {i: VE.measure(s, slot[i], r) for i in ds}
            wave = {i: VE._to16(s.read(slot[i]), s.sample_rate) for i in ds}
            said = {i: LL.of_draft(x) for i, x in ds.items()}
            true = {i: truth_chars(vs[i]) for i in ds}
            for i, h in said.items():
                for lid, x, y, _text in h.lines:
                    cs = [c for c in h.chars if x <= c[1] <= y]
                    mine = LL.overlap(cs, true[i], 1.0)
                    pairs = []
                    for j in ds:
                        if j == i:
                            continue
                        pairs.append({"other": j, "truth": round(LL.overlap(cs, true[j], 1.0), 3), "same": round(LL.overlap(cs, said[j].chars), 3), "elsewhere": round(LL.overlap(cs, said[j].chars, 1e9), 3), **LL.sound(ev[i], ev[j], wave[i], wave[j], VE.SR, x, y)})
                    best = max((p["truth"] for p in pairs), default=0.0)
                    kind = "normal" if mine >= 0.5 else "leak" if mine < 0.35 and best >= 0.5 else "wrong"
                    rows.append({"split": a.split, "scene": k, "way": way, "voice": i, "line": lid, "start": round(x, 2), "end": round(y, 2), "chars": len(cs), "mine": round(mine, 3), "truth": kind, "together": kind == "normal" and best >= 0.5, "pairs": pairs})
    a.out.write_text(json.dumps(rows, ensure_ascii=False, indent=0), encoding="utf-8")
    from collections import Counter

    print(Counter((r["way"], r["truth"], r["together"]) for r in rows))


def score(rows: list[dict]) -> dict:
    """줄마다 판정하고 센다. 분모와 분자를 함께 낸다."""
    from amp.engine.harmony import lyric_leak as LL

    out: dict = {}
    for r in rows:
        ps = tuple(LL.Pair(str(p["other"]), f"성부 {p['other'] + 1}", *(p[k] for k in ("same", "elsewhere", "gap_db", "own", "follow", "copy"))) for p in r["pairs"])
        kind = LL.decide(r["chars"], ps)[0]
        what = "정상(함께)" if r["together"] else {"normal": "정상(혼자·다른 가사)", "leak": "누설", "wrong": "틀린 말"}[r["truth"]]
        for g in (f"{r['split']} {r['way']}", f"{r['split'].rstrip('0123456789')} 모두"):
            t = out.setdefault(g, {}).setdefault(what, dict.fromkeys((*LL.LABELS, "n"), 0))
            t[kind] += 1
            t["n"] += 1
    for g, t in out.items():
        hit, n = t.get("누설", {}).get("leak", 0), t.get("누설", {}).get("n", 0)
        false = sum(v["leak"] for k, v in t.items() if k.startswith("정상"))
        t["요약"] = {"정밀도": [hit, hit + false], "재현율": [hit, n], "정상 합창 오경보": [t.get("정상(함께)", {}).get("leak", 0), t.get("정상(함께)", {}).get("n", 0)], "정상 전체 오경보": [false, sum(v["n"] for k, v in t.items() if k.startswith("정상"))],
                     "보류": [sum(v["hold"] for k, v in t.items() if k != "요약"), sum(v["n"] for k, v in t.items() if k != "요약")]}
    return out


def main() -> int:
    if sys.argv[1:2] == ["score"]:
        got = score([r for f in sys.argv[2:] for r in json.loads(Path(f).read_text(encoding="utf-8"))])
        for g, t in got.items():
            print("==", g)
            for k, v in t.items():
                print("  ", k, v if k == "요약" else {q: n for q, n in v.items() if n})
        return 0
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
