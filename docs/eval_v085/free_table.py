"""받아쓰기 초안의 언어별 치환·삭제·삽입, 원문 점수, 가사 없는 자리의 분당 허위 줄 (v0.8.5).

    python docs/eval_v085/free_table.py <작업 폴더> <채점 폴더> --split vnseal vnsealj mnseal xnseal sseal vjseal --out docs/eval_v085/results/seal_free.json

채점은 docs/eval_v080/score8.py가 적어 둔 파일(seal_new_<이름>.json)에서 읽는다. 허위 줄은 초안에서 직접 센다: 가사 줄에서 EDGE초 넘게 떨어진 말이 하나라도 든 줄."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent / "eval_v080"), str(HERE.parent / "eval_v076")]
MAIN = {"en": "WER 정규화", "ja": "CER 읽기", "ko": "CER 정규화"}  # score8.py와 같다. 줄마다 재고 더한다
NAMES = {"vnseal": "N-seal", "vnsealj": "N-sealJ", "mnseal": "MN-seal", "xnseal": "MN-seal X", "sseal": "S85-seal", "vjseal": "J-seal"}


def false_lines(work: Path, split: str) -> dict:
    import score8 as E8
    from score import near, words_of

    from amp.engine.harmony import lyric_plan as LP
    from amp.lyrics import draft as DR

    out = defaultdict(lambda: [0, 0, 0.0])
    for _k, _name, vs, res, C in E8._load(work, split, "", False):
        end = len(vs[0].wave) / C.SR
        from evaluate import region_of  # _load가 자료의 모듈을 고른 뒤라야 한다

        region = region_of(vs, end)
        for key, got in res["drafts"].items():
            v, asr = vs[int(key[1:])], DR.from_dict(got["asr"])
            on = LP.make(asr, region).defaults
            bad = {ln for _t, a, b, ln in words_of(asr) if (near(v.lines, (a + b) / 2)[1] if v.lines else 1e9) > E8.EDGE}
            r = out["V" if split[0] == "v" else key[0]]
            r[0] += len(bad)
            r[1] += len(bad & set(on))
            r[2] += end - sum(min(end, b + E8.EDGE) - max(0.0, x - E8.EDGE) for _l, _t, x, b in v.lines)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work", type=Path)
    ap.add_argument("scores", type=Path)
    ap.add_argument("--split", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from amp.lyrics import pronunciation as PR

    PR.enable_kanji()
    res = {}
    for split in a.split:
        d = json.loads((a.scores / f"seal_new_{split}.json").read_text(encoding="utf-8"))
        lines = false_lines(a.work, split)
        for way in sorted({v["way"] for v in d["voices"]}):
            name = NAMES[split] + (f" {way}" if split in ("mnseal", "sseal") else "")
            langs = {}
            for lang in ("ko", "ja", "en"):
                ls = [x for x in d["lines"] if x["way"] == way and x["lang"] == lang]
                if not ls:
                    continue
                add = lambda part, key, ls=ls: [sum(x[part][key][i] for x in ls) for i in range(4)]  # noqa: E731
                raw = "WER 원문" if lang == "en" else "CER 원문"
                langs[lang] = {f"{who} · {what} [바뀜, 빠짐, 더함, 정답]": add(part, key) for who, part in (("초안", "all"), ("처음에 고름", "default"))
                               for what, key in (("정규화", MAIN[lang]), ("원문 그대로", raw))}
            n, on, sec = lines[way]
            res[name] = {"langs": langs, "가사 없는 자리": {"초안의 줄": n, "처음에 고른 줄": on, "초": round(sec, 1), "분당 초안": round(60 * n / sec, 2) if sec else None,
                                                      "분당 처음에 고름": round(60 * on / sec, 2) if sec else None}}
    a.out.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    T = {"ko": "한", "ja": "일", "en": "영"}
    p = lambda x: f"{x[0]} · {x[1]} · {x[2]} / {x[3]:,} ({100 * sum(x[:3]) / x[3]:.0f}%)"  # noqa: E731
    q = lambda x: f"{sum(x[:3])}/{x[3]:,} ({100 * sum(x[:3]) / x[3]:.0f}%)"  # noqa: E731
    print("| 자료 | 언어 | 초안: 바뀜 · 빠짐 · 더함 | 처음에 고른 줄만 | 원문 그대로, 초안 |\n|---|---|---|---|---|")
    for name, r in res.items():
        for lang, x in r["langs"].items():
            k = list(x.values())
            print(f"| {name} | {T[lang]} | {p(k[0])} | {p(k[2])} | {q(k[1])} |")
    print("\n| 자료 | 가사 없는 자리 | 허위 줄: 초안 | 처음에 고름 |\n|---|---|---|---|")
    for name, r in res.items():
        e = r["가사 없는 자리"]
        print(f"| {name} | {e['초'] / 60:.1f}분 | {e['초안의 줄']} (분당 {e['분당 초안']}) | {e['처음에 고른 줄']} (분당 {e['분당 처음에 고름']}) |")


if __name__ == "__main__":
    main()
