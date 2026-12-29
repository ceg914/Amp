"""가사 없는 자리에 적힌 말이 정말 부르지 않은 말인지 갈라 센다 (v0.8.1). 개수만 남기고 가사는 남기지 않는다.

    python docs/eval_v085/false_words.py <작업 폴더> <나눔> [--tag 이름] > results/…

지표의 정의(정답 줄에서 0.3초 넘게 떨어진 말)는 바꾸지 않는다. 그 말들을 소리와 정답 글자로 다시 나눌 뿐이다.
- 이웃 줄의 말: 1.5초 안에 있는 정답 줄에 그 글자들이 순서대로 60% 넘게 들어 있다. 정답 줄의 경계가 실제 노래보다 짧은 경우다
- 소리 없음: 그 자리의 크기가 그 성부의 상위 5% 크기보다 35 dB 넘게 작다
- 그 밖: 소리는 있는데 정답에 없는 말이다. 이것이 남는 허위 가사다"""

from __future__ import annotations

import argparse
import difflib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE), str(HERE.parent / "eval_v080"), str(HERE.parent / "eval_v076")]

import numpy as np  # noqa: E402
from evaluate import region_of  # noqa: E402
from score import near, words_of  # noqa: E402

from amp.engine.harmony import lyric_plan as LP  # noqa: E402
from amp.lyrics import draft as DR  # noqa: E402

EDGE, FAR, SAME = 0.3, 1.5, 0.6


def letters(text: str) -> str:
    return "".join(c for c in text.lower() if c.isalnum())


def why(v, word: str, a: float, b: float, sr: int = 44100) -> str:
    w, peak = letters(word), 20 * np.log10(np.percentile(np.abs(v.wave), 95) + 1e-9)
    for _lang, text, x, y in v.lines:
        if a < y + FAR and b > x - FAR and w:
            m = sum(k.size for k in difflib.SequenceMatcher(None, w, letters(text), False).get_matching_blocks())
            if m / len(w) >= SAME:
                return "이웃 줄의 말"
    z = v.wave[int(a * sr): max(int(a * sr) + 1, int(b * sr))]
    return "소리 없음" if 20 * np.log10(np.sqrt(float((z ** 2).mean())) + 1e-9) < peak - 35 else "그 밖"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("split")
    p.add_argument("--tag", default="")
    a = p.parse_args()
    import pickle

    out: dict[str, Counter] = {}
    for d in sorted((a.work / a.split).glob("[0-9]*")):
        f = d / f"result{a.tag}.json"
        if not f.exists():
            continue
        vs = pickle.loads((d / "voices.pkl").read_bytes())
        region = region_of(vs, len(vs[0].wave) / 44100)
        for key, got in json.loads(f.read_text(encoding="utf-8"))["drafts"].items():
            if "asr" not in got:
                continue
            v, asr = vs[int(key[1:])], DR.from_dict(got["asr"])
            on = LP.make(asr, region).defaults
            for t, x, y, ln in words_of(asr):
                if (near(v.lines, (x + y) / 2)[1] if v.lines else 1e9) > EDGE:
                    c = out.setdefault(key[0] + (" 가사 있는 성부" if v.lines else " 가사 없는 성부"), Counter())
                    kind = why(v, t, x, y)
                    c["초안 · " + kind] += 1
                    c["처음에 고름 · " + kind] += ln in on
    print(json.dumps({"split": a.split, "tag": a.tag, "count": {k: dict(sorted(v.items())) for k, v in out.items()}}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
