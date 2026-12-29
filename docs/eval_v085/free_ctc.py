"""가사로 훈련한 CTC 모델을 자유 받아쓰기로 쓰면 어떤가 (v0.8.3, T120). 저장해 둔 확률표를 탐욕 디코딩해 Whisper와 같은 성부, 같은 정규화로 센다.

    python docs/eval_v085/free_ctc.py <작업> --em <확률표 폴더> --vocab <vocab.json> --split vdev dev mdev [--out <파일.json>]

정답 가사는 디코딩에 쓰지 않는다. 성부 전체를 이어 센 오류다(score8의 voices). 가사는 적지 않는다."""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE), str(HERE.parent / "eval_v080"), str(HERE.parent / "eval_v076")]


def decode(logp: np.ndarray, vocab: dict[str, int]) -> str:
    name = {v: k for k, v in vocab.items()}
    ids = logp.argmax(1)
    out = [name.get(int(i), "") for k, i in enumerate(ids) if i and (k == 0 or i != ids[k - 1])]
    text = "".join(" " if c == "|" else "" if c.startswith("<") or c.startswith("[") else c for c in out)
    return " ".join(unicodedata.normalize("NFC", text).split())


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("work", type=Path)
    p.add_argument("--em", type=Path, required=True)
    p.add_argument("--vocab", type=Path, required=True)
    p.add_argument("--split", nargs="+", required=True)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    import score8 as S8

    from amp.devtools import voice_lyrics_scores as S
    from amp.lyrics import pronunciation as PR

    PR.enable_kanji()
    vocab, out = json.loads(a.vocab.read_text(encoding="utf-8")), {}
    for split in a.split:
        base = {(r["way"].replace("V", "T"), r["scene"], r["voice"]): r for r in S8.score(a.work, split)["voices"]}
        got: dict = defaultdict(lambda: {"whisper": [0, 0, 0, 0], "ctc": [0, 0, 0, 0], "voices": 0})
        for k, _name, vs, _res, C in S8._load(a.work, split, "", False):
            said = S8._said(C, split, a.work)
            for i, v in enumerate(vs):
                for way in ("T", "C"):
                    f, b = a.em / f"{split}_{k:02d}_{way}{i}.npz", base.get((way, k, i))
                    if b is None or not f.exists():
                        continue
                    lang = b["lang"]
                    hyp = decode(np.load(f)["logp"].astype(np.float32), vocab)
                    ref = ("" if lang == "ja" else " ").join(x[1] for x in v.lines)
                    sr = "".join(said.get(t) or S8._reading(t) for _l, t, _a, _b in v.lines) if lang == "ja" else ""
                    r = S.text_rates(lang, ref, hyp, sr, S8._reading(hyp) if lang == "ja" else "")[S8.MAIN[lang]]
                    c = got[way, lang]
                    c["voices"] += 1
                    c["ctc"] = [x + y for x, y in zip(c["ctc"], (r.sub, r.gone, r.extra, r.total))]
                    c["whisper"] = [x + y for x, y in zip(c["whisper"], b["all"])]
        out[split] = {f"{w} {lang}": {**c, "relative": round(100 * (sum(c["ctc"][:3]) / max(1, sum(c["whisper"][:3])) - 1), 1)} for (w, lang), c in sorted(got.items())}
        for key, c in out[split].items():
            print(split, key, c, flush=True)
    if a.out:
        a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
