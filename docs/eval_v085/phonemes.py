"""음소 경계 측정의 채점 (v0.8.4, rules.md '음소'). 음소 주석이 있는 자료에서만 잰다. 모델을 부르지 않는다.

    python docs/eval_v085/phonemes.py <조각 폴더> [--picked <listing이 읽는 나눔>] [--work <작업>/<나눔>] [--tag _x] [--out <파일.json>]

세 가지를 따로 적는다.
A. 주석의 음절·주석의 음소: 소리에서 재는 방법만 본다. v0.8.0의 23%와 같은 분모(음절 안의 모든 음소 경계)다
B. 앱이 맞춘 음절·주석의 음소: 음절 시각의 오차가 더해진다
C. 앱이 맞춘 음절·앱의 발음: 사용자가 보는 값이다. 앱의 음소와 주석의 음소를 차례대로 짝짓고, 양쪽이 모두 짝이 있는 경계만 일대일로 견준다. 짝이 없는 값은 여분, 값이 없는 정답은 누락이다

v0.8.0의 방법(무성 첫 자음만)도 같은 경계로 다시 센다. 영어는 한 낱말에 음절이 여럿이다. 음절과 음절 사이는 정렬이 정한 시각이라 잰 것으로 세지 않지만 정답의 수에는 남긴다."""

from __future__ import annotations

import argparse
import importlib.util
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE), str(HERE.parent / "eval_v080"), str(HERE.parent / "eval_v076")]
import numpy as np  # noqa: E402
import phone_fit as PF  # noqa: E402

from amp.engine.harmony import phone_edges as E  # noqa: E402
from amp.engine.harmony import phone_timing as T  # noqa: E402
from amp.lyrics import phones as PH  # noqa: E402

LIKE = {"T": 0, "D": 0, "K": 0, "S": 1, "Z": 1, "V": 2, ":": 2, "N": 3, "L": 4, "G": 5}


def pair(a: list[str], b: list[str]) -> dict[int, int]:
    """앱의 음소 a와 주석의 음소 b를 차례대로 짝짓는다 (편집 거리). 유성·무성만 다른 것은 같은 자리로 본다."""
    n, m = len(a), len(b)
    D = np.zeros((n + 1, m + 1))
    D[:, 0], D[0] = np.arange(n + 1), np.arange(m + 1)
    cost = lambda x, y: 0 if x == y else 0.3 if LIKE[x] == LIKE[y] else 1.5  # noqa: E731
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + cost(a[i - 1], b[j - 1]))
    out, i, j = {}, n, m
    while i and j:
        c = cost(a[i - 1], b[j - 1])
        if abs(D[i, j] - D[i - 1, j - 1] - c) < 1e-9:
            if c < 1:
                out[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif abs(D[i, j] - D[i - 1, j] - 1) < 1e-9:
            i -= 1
        else:
            j -= 1
    return out


def old(x: np.ndarray, a: float, b: float, sorts: list[str]) -> dict[int, float]:
    """v0.8.0의 방법: 첫머리의 무성 자음 묶음이 끝나는 자리 하나."""
    k = 0
    while k < len(sorts) and sorts[k] in "TS":
        k += 1
    if not 0 < k < len(sorts):
        return {}
    got = T.onset(x, a, b)
    return {} if got is None else {k - 1: got[0]}


def new(x: np.ndarray, a: float, b: float, sorts: list[str], symbols=None) -> dict[int, float]:
    if symbols is None:  # 주석의 음소: 갈래마다 대표 기호로 바꿔 앱의 길을 그대로 지난다
        symbols = tuple({"V": "a", "N": "n", "L": "l", "G": "j", "D": "d", "Z": "z", "T": "t", "S": "s", "K": "k̚", ":": "ː"}[s] for s in sorts)
    return {q: t for q, (t, _s, _w) in E.edges(x, a, b, tuple(symbols)).items() if t is not None}


def tally(rows: list[dict]) -> dict:
    """rows: 정답 경계마다 {type, off 또는 None}과 여분 {type, off: None, extra: True}."""
    want = [r for r in rows if not r.get("extra")]
    e = np.array([r["off"] for r in want if r["off"] is not None])
    a, more = np.abs(e), sum(1 for r in rows if r.get("extra"))
    out = {"truth": len(want), "given": len(e), "extra": more, "missing": len(want) - len(e)}
    if len(e):
        shown = len(e) + more
        out |= {"within20": int((a <= .02).sum()), "within50": int((a <= .05).sum()), "precision50": round(float((a <= .05).sum() / shown), 4), "recall50": round(float((a <= .05).sum() / len(want)), 4),
                "precision20": round(float((a <= .02).sum() / shown), 4), "recall20": round(float((a <= .02).sum() / len(want)), 4), "median_ms": round(1000 * float(np.median(a)), 1), "bias_ms": round(1000 * float(np.median(e)), 1),
                "p90_ms": round(1000 * float(np.quantile(a, .9)), 1)}
    return out


def boot(rows: list[dict], n: int = 2000) -> dict:
    """조각 단위로 다시 뽑은 95% 구간 (낸 비율, ±50ms 정밀도)."""
    by: dict[str, list] = {}
    for r in rows:
        by.setdefault(r["clip"], []).append(r)
    keys, rng = sorted(by), np.random.default_rng(0)
    cell = np.array([[sum(not r.get("extra") for r in by[k]), sum(r["off"] is not None for r in by[k]), sum(bool(r.get("extra")) for r in by[k]), sum(r["off"] is not None and abs(r["off"]) <= .05 for r in by[k])] for k in keys], float)
    s = cell[rng.integers(0, len(keys), (n, len(keys)))].sum(1)
    q = lambda x: [round(float(v), 3) for v in np.quantile(x, (.025, .975))]  # noqa: E731
    return {"clips": len(keys), "given_ci95": q(s[:, 1] / np.maximum(1, s[:, 0])), "precision50_ci95": q(s[:, 3] / np.maximum(1, s[:, 1] + s[:, 2]))}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--picked", default="")
    ap.add_argument("--work", type=Path)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    import soundfile as sf

    part = a.folder.name
    if a.picked or a.work:
        import real_scene as R

        clips = R.listing(a.folder.parent, a.picked or part)
    else:
        clips = [{"id": f.stem, "lang": "", "who": ""} for f in sorted(a.folder.glob("*.json"))]
    got: dict[str, list[dict]] = {k: [] for k in ("A 새 방법", "A v0.8.0 방법") + (("B 새 방법", "B v0.8.0 방법", "C 새 방법", "C v0.8.0 방법") if a.work else ())}
    ringing, unread = set(), Counter()
    for k, clip in enumerate(clips):
        y, sr = sf.read(a.folder / f"{clip['id']}.wav")
        x = T.to16(y, sr)
        words = [w for w in json.loads((a.folder / f"{clip['id']}.json").read_text(encoding="utf-8")) if w["word"] not in ("<AP>", "<SP>")]
        who = {"clip": clip["id"], "lang": clip["lang"]}

        def add(name, sorts, truth, values, base=who):
            got[name] += [{**base, "type": E.type_of(sorts[q], sorts[q + 1]), "off": values[q] - t if q in values else None} for q, t in enumerate(truth)]

        st = v = None
        if a.work:
            import cases8  # noqa: F401
            from amp.devtools import voice_lyrics_scores as SC
            from amp.lyrics import draft as DR
            from amp.lyrics import pronunciation as P

            if k == 0:  # 앱이 켜질 때처럼 설치된 사전을 켠다
                from amp.lyrics.pronunciation import english

                print("영어 사전", bool((f := english.find_installed()) and P.enable_english(f)), "· 한자 읽기", P.enable_kanji())
            spec = importlib.util.spec_from_file_location("score8_for_phones", HERE.parent / "eval_v080" / "score8.py")
            d = a.work / f"{k:02d}"
            sys.modules.setdefault("cases", cases8)
            import evaluate  # noqa: F401 - 꺼낸 자료가 찾는 이름들을 이어 준다

            v = pickle.loads((d / "voices.pkl").read_bytes())[0]
            draft = json.loads((d / f"result{a.tag}.json").read_text(encoding="utf-8"))["drafts"].get("T0", {}).get("align")
            if len(v.sounds) != len(words):
                raise SystemExit(f"{clip['id']}: 음절 수가 자료와 다릅니다.")
            if draft is not None:
                st = P.sync(DR.from_dict(draft).lyrics)
                syl = list(st.text.syllables)
                parts = SC.pieces([q.text for q in v.sounds], [q.text for q in syl])
            S8 = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(S8)
            gap, ring = S8.doubt(v, cases8.SR)
            if ring >= S8.DOUBT_S and ring >= 0.5 * gap:
                ringing.add(clip["id"])
        for i, w in enumerate(words):
            sorts, truth = [PF.sort_of(p) for p in w["ph"]], list(w["ph_start"][1:])
            if truth:
                add("A 새 방법", sorts, truth, new(x, w["start_time"], w["end_time"], sorts))
                add("A v0.8.0 방법", sorts, truth, old(x, w["start_time"], w["end_time"], sorts))
            if not a.work:
                continue
            mine = [syl[j] for j in parts[i]] if st is not None else []
            times = [st.alignment.timing(s.id) for s in mine]
            ok = bool(mine) and times[0].aligned and times[-1].aligned
            if truth:
                add("B 새 방법", sorts, truth, new(x, times[0].start, times[-1].end, sorts) if ok else {})
                add("B v0.8.0 방법", sorts, truth, old(x, times[0].start, times[-1].end, sorts) if ok else {})
            for name, how in (("C 새 방법", new), ("C v0.8.0 방법", old)):
                all_, at, where = [], {}, 0
                for s, t in zip(mine, times, strict=True):
                    symbols = PH.symbols_of(st, s.id)[0]
                    if not symbols:
                        unread[clip["lang"]] += name.startswith("C 새")
                        continue
                    so = [E.sort_of(q) for q in symbols]
                    if t.aligned and len(so) > 1:
                        found = how(x, t.start, t.end, so, symbols) if how is new else how(x, t.start, t.end, so)
                        at |= {where + q: z for q, z in found.items()}
                    all_ += so
                    where += len(so)
                m = pair(all_, sorts)
                hit = {m[q]: z for q, z in at.items() if q in m and m.get(q + 1) == m[q] + 1}
                add(name, sorts, truth, hit)
                got[name] += [{**who, "type": E.type_of(all_[q], all_[q + 1]), "off": None, "extra": True} for q in at if not (q in m and m.get(q + 1) == m[q] + 1)]
    out = {"part": part, "clips": len(clips), "singers": len({c["who"] for c in clips}) or None, "sure": E.SURE, "off": list(E.OFF), "unread_syllables": dict(unread), "ringing": sorted(ringing), "result": {}}
    print("| 조건 | 언어 | 낸 경계 / 정답 | 여분 | ±20ms | ±50ms | 정밀도 ±50 | 재현율 ±50 | 중앙값 | P90 |\n|---|---|---|---|---|---|---|---|---|---|")
    for name, rows in got.items():
        out["result"][name] = here = {}
        groups = {"전체": rows, **({"주석 확인분": [r for r in rows if r["clip"] not in ringing]} if ringing and name[0] in "BC" else {})}
        groups |= {lang: [r for r in rows if r["lang"] == lang] for lang in ("ko", "ja", "en") if any(r["lang"] == lang for r in rows)}
        for g, x in groups.items():
            t = here[g] = tally(x) | (boot(x) if x else {})
            if t["given"]:
                print(f"| {name} | {g} | {t['given']}/{t['truth']} ({t['given'] / t['truth']:.0%}) | {t['extra']} | {t['within20']} | {t['within50']} | {t['precision50']:.1%} | {t['recall50']:.1%} | {t['median_ms']:.0f} | {t['p90_ms']:.0f} |")
        here["types"] = {k: tally([r for r in rows if r["type"] == k]) for k in E.NAMES if any(r["type"] == k for r in rows)}
    print("\n| 유형 | " + " | ".join(n for n in got if "새" in n) + " |\n|---|" + "---|" * sum("새" in n for n in got))
    for k in E.NAMES:
        cells = [out["result"][n]["types"].get(k) for n in got if "새" in n]
        print(f"| {k} | " + " | ".join("" if c is None else f"{c['given']}/{c['truth']}, ±50ms {c.get('within50', 0)}, 여분 {c['extra']}" for c in cells) + " |")
    if a.out:
        a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
