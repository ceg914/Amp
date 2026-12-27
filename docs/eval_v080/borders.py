"""30초 창의 경계에 걸친 노래를 실제 모델로 인식해, 빠지거나 두 번 나오는 말을 센다 (v0.7.7, T94).

    python docs/eval_v080/borders.py <작업> --models <폴더> [--split dev] [--out <파일.json>]

합성 성부 하나의 줄을 잘라 새로 이어 붙인다. 30초 경계가 (1) 낱말 가운데 (2) 0.2초 쉼 (3) 같은 후렴 두 번의 사이 (4) 같은 말 네 번의 가운데
(5) 길게 끈 음절 안에 오게 놓는다. 이어 붙인 자리와 가사를 정확히 안다. 창을 기계적으로 끊는 지금의 방식(base)과 쉼에서 나누는 방식(phrase)을 견준다."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from math import gcd
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE), str(HERE.parent / "eval_v076")]
SR, EDGE = 16000, 30.0


def pieces(work: Path, split: str, lang: str):
    """(글, 소리, 음절 [(시작, 끝)])의 목록. 한 성부의 그 언어 줄만 쓴다. 줄이 둘뿐이면 첫 줄을 앞뒤 채움으로 다시 쓴다."""
    import cases8
    from scipy.signal import resample_poly

    for d in sorted((work / split).glob("[0-9][0-9]")):
        for v in pickle.loads((d / "voices.pkl").read_bytes()):
            if sum(x[0] == lang for x in v.lines) >= 2:
                g = gcd(SR, cases8.SR)
                y = resample_poly(v.wave, SR // g, cases8.SR // g).astype(np.float32)
                out = []
                for q, (l, text, a, b) in enumerate(v.lines):
                    if l != lang:
                        continue
                    lo, hi = max(0.0, a - 0.05), b + 0.05
                    z = y[round(lo * SR): round(hi * SR)].copy()
                    n = round(0.02 * SR)
                    z[:n] *= np.linspace(0, 1, n)
                    z[-n:] *= np.linspace(1, 0, n)
                    out.append((text, z, [(s.start - lo, s.end - lo) for s in v.sounds if s.line == q]))
                yield d.name, (out * 2)[:3] if len(out) < 3 else out


def stretch(z: np.ndarray, a: float, b: float, to: float) -> np.ndarray:
    """[a, b)의 가운데 3분의 1을 되풀이해 음절을 to초로 늘인다 (유성음의 주기에 맞춰 이어 붙인다)."""
    x, y = round((a + (b - a) / 3) * SR), round((a + 2 * (b - a) / 3) * SR)
    mid = z[x:y]
    if len(mid) < 800:
        return z
    ac = np.correlate(mid, mid, "full")[len(mid) - 1:]
    p = 60 + int(np.argmax(ac[60: min(400, len(ac))]))
    loop = mid[: len(mid) // p * p]
    n = max(1, round((to - (b - a)) * SR / len(loop)))
    return np.concatenate([z[:x], np.tile(loop, n + 1), z[y:]])


def scene(kind: str, ps: list) -> tuple[np.ndarray, list[tuple[str, float, float]]]:
    """(소리, [(글, 시작, 끝)]). 경계가 놓일 줄(가운데)만 다르고 앞뒤는 같은 줄들로 채운다."""
    a, b, c = ps[0], ps[1], ps[2]
    dur = lambda p: len(p[1]) / SR  # noqa: E731
    if kind == "낱말 가운데":
        k = len(b[2]) // 2
        core, mark = [(b, 0.0)], sum(b[2][k]) / 2
    elif kind == "0.2초 쉼":
        core, mark = [(b, 0.0), (c, dur(b) + 0.1)], dur(b) + 0.05
    elif kind == "같은 후렴 두 번":
        core, mark = [(b, 0.0), (b, dur(b) + 0.3)], dur(b) + 0.15
    elif kind == "같은 말 네 번":
        x, y = b[2][0][0], b[2][min(1, len(b[2]) - 1)][1]
        n = 2 if len(b[2]) > 1 else 1
        z = b[1][round(max(0, x - 0.03) * SR): round((y + 0.03) * SR)]
        word = (b[0].replace(" ", "")[:n], z, [])
        step = dur(word) + 0.25
        core, mark = [(word, i * step) for i in range(4)], 2 * step - 0.12
    else:  # 길게 끈 음절
        s, e = max(b[2], key=lambda x: x[1] - x[0])
        z = stretch(b[1], s, e, 3.0)
        core, mark = [((b[0], z, b[2]), 0.0)], s + 1.5
    rows, t = [], EDGE - mark
    fill, i = t - 1.0, 0
    before = []
    while True:  # 앞을 채운다: 0.6초 쉬어 가며 뒤에서부터
        p = (a, c)[i % 2]
        fill -= dur(p)
        if fill < 0.3:
            break
        before.append((p, fill))
        fill -= 0.6
        i += 1
    rows += before[::-1] + [(p, t + x) for p, x in core]
    end = max(x + dur(p) for p, x in rows) + 0.6
    rows += [(a, end), (c, end + dur(a) + 0.6)]
    n = round((rows[-1][1] + dur(rows[-1][0]) + 1.0) * SR)
    y = np.zeros(n, np.float32)
    for p, x in rows:
        k = round(x * SR)
        y[k: k + len(p[1])] += p[1]
    return y, [(p[0], x, x + dur(p)) for p, x in rows]


def count(lang: str, truth, words) -> dict:
    from amp.devtools import voice_lyrics_scores as S
    from score8 import _reading

    sep = "" if lang == "ja" else " "
    pair = lambda t, h: S.edits(S.words(t), S.words(h)) if lang == "en" else S.edits(S.kana(_reading(t)), S.kana(_reading(h))) if lang == "ja" else S.edits(S.norm(t), S.norm(h))  # noqa: E731
    size = lambda t: len(S.words(t) if lang == "en" else S.kana(_reading(t)) if lang == "ja" else S.norm(t))  # noqa: E731
    edge = [q for q, (_t, a, b) in enumerate(truth) if a - 0.4 < EDGE < b + 0.4]
    rows = {q: [] for q in range(len(truth))}
    for w, a, b in words:
        mid = (a + b) / 2
        rows[min(rows, key=lambda q: max(truth[q][1] - mid, mid - truth[q][2], 0))].append(w)
    out = {}
    for name, qs in (("경계의 줄", edge), ("나머지 줄", [q for q in rows if q not in edge])):
        e = np.sum([pair(truth[q][0], sep.join(rows[q])) for q in qs], 0).tolist() if qs else [0, 0, 0]
        out[name] = {"바뀜": e[0], "빠짐": e[1], "더함": e[2], "전체": sum(size(truth[q][0]) for q in qs)}
    same = lambda x, y: x[0] == y[0] and min(x[2], y[2]) - max(x[1], y[1]) > 0.5 * min(x[2] - x[1], y[2] - y[1])  # noqa: E731
    out["같은 때의 같은 말"] = sum(same(x, y) for i, x in enumerate(words) for y in words[i + 1:])
    out["순서가 거꾸로"] = sum(y[1] < x[1] - 0.02 for x, y in zip(words, words[1:]))
    return out


KINDS = ("낱말 가운데", "0.2초 쉼", "같은 후렴 두 번", "같은 말 네 번", "길게 끈 음절")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work", type=Path)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--lang", nargs="*", default=["ko", "ja", "en"])
    ap.add_argument("--cond", nargs="*", default=["base", "phrase"])
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    from conditions import COND, Bench, words
    from score8 import table

    from amp.lyrics import pronunciation as PR

    PR.enable_kanji()
    bench, rows = Bench(a.models, a.threads), []
    for lang in a.lang:
        name, ps = next(pieces(a.work, a.split, lang))
        for kind in KINDS:
            y, truth = scene(kind, ps)
            for c in a.cond:
                got = bench(y, lang, COND[c][2], COND[c][4])
                r = count(lang, truth, words(got))
                rows.append({"lang": lang, "kind": kind, "cond": c, "scene": name, "length_s": round(len(y) / SR, 1), "seconds": got["seconds"], **r})
                print(lang, kind, c, r, got["seconds"], flush=True)
                if a.out:
                    a.out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    cell = lambda x: f"{x['바뀜']}·{x['빠짐']}·{x['더함']} / {x['전체']}"  # noqa: E731
    print(table(["언어", "경계의 자리", "창", "경계의 줄 (바뀜·빠짐·더함 / 전체)", "나머지 줄", "같은 때 두 번 나온 말", "순서가 거꾸로"],
                [[r["lang"], r["kind"], {"base": "30초마다", "phrase": "쉼에서"}.get(r["cond"], r["cond"]), cell(r["경계의 줄"]), cell(r["나머지 줄"]), r["같은 때의 같은 말"], r["순서가 거꾸로"]] for r in rows]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
