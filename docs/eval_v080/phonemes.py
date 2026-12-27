"""음소 경계 측정의 채점 (v0.8.0, rules.md '음소'). 주석이 있는 자료에서만 잰다. 모델을 부르지 않는다.

    python docs/eval_v080/phonemes.py gts <실가창 폴더> --part dev|final [--work <작업> ] [--out <파일.json>]     --work를 주면 앱이 맞춘 음절 시각으로도 잰다
    python -I docs/eval_v080/phonemes.py lem <파일.parquet> [--site <pyarrow가 있는 폴더>] [--out <파일.json>]

앱이 재는 것은 음절 첫머리의 무성 자음(묶음)에서 유성으로 넘어가는 자리 하나다. 나머지 음소 경계는 비워 둔다. 그래서 포함률을 둘로 적는다:
잴 수 있는 경계(무성 첫 자음) 가운데 낸 비율, 음절 안의 모든 음소 경계 가운데 낸 비율. 발음 표기는 자료의 것이다. 앱의 발음 변환이 틀리면 결과가 달라진다."""

from __future__ import annotations

import argparse
import io
import json
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE), str(HERE.parent / "eval_v076")]
import numpy as np  # noqa: E402

ARPA = {"ch", "sh", "hh", "th", "k", "t", "p", "s", "f"}
ROMAJI = {"k", "ky", "s", "sh", "t", "ty", "ch", "ts", "h", "hy", "f", "p", "py"}


def head(ph: list[str], hushed) -> int:
    """첫머리의 무성 음소 수."""
    k = 0
    while k < len(ph) and hushed(ph[k]):
        k += 1
    return k


def judge(rows: list[dict]) -> dict:
    """rows: {lang, n 음절 안의 경계 수, truth 무성→유성 경계 또는 None, got}."""
    can = [r for r in rows if r["truth"] is not None]
    hit = [r for r in can if r["got"] is not None]
    e = np.array([r["got"] - r["truth"] for r in hit])
    a = np.abs(e)
    out = {"syllables": len(rows), "edges": sum(r["n"] for r in rows), "measurable": len(can), "measured": len(hit)}
    if len(a):
        out |= {"median_ms": round(1000 * float(np.median(a)), 1), "bias_ms": round(1000 * float(np.median(e)), 1), "p90_ms": round(1000 * float(np.percentile(a, 90)), 1), "p95_ms": round(1000 * float(np.percentile(a, 95)), 1), "within20": int((a <= 0.02).sum()), "within50": int((a <= 0.05).sum())}
    return out


def table(name: str, rows: list[dict]) -> tuple[list[str], dict]:
    lines, data = [], {}
    for lang in ("ko", "ja", "en", ""):
        x = [r for r in rows if not lang or r["lang"] == lang]
        if not x:
            continue
        j = data[lang or "all"] = judge(x)
        if j["measured"]:
            lines.append(f"| {name} | {lang or '전체'} | {j['measured']}/{j['measurable']} | {j['measured']}/{j['edges']} | {j['median_ms']} | {j['bias_ms']:+} | {j['p90_ms']} | {j['within20']}/{j['measured']} | {j['within50']}/{j['measured']} |")
        else:
            lines.append(f"| {name} | {lang or '전체'} | 0/{j['measurable']} | 0/{j['edges']} | | | | | |")
    return lines, data


HEAD = ["| 음절 시각 | 언어 | 잰 경계 / 잴 수 있는 경계 | 잰 경계 / 모든 음소 경계 | 오차 중앙값(ms) | 치우침 | P90 | ±20ms | ±50ms |", "|---|---|---|---|---|---|---|---|---|"]


def gts(a) -> dict:
    import cases8
    import evaluate  # noqa: F401 - v0.7.6의 채점 코드가 찾는 이름들을 이어 준다
    import real_scene as R
    import soundfile as sf
    from amp.engine.harmony import phone_timing as T
    from amp.lyrics import phones as PH
    from score8 import DOUBT_S, doubt

    hushed = lambda p: p.rstrip("012").lower() in ARPA if p.isupper() else PH.kind(p) == PH.VOICELESS  # noqa: E731
    given, mine, sure = [], [], []
    for k, clip in enumerate(R.listing(a.path, a.part)):
        y, sr = sf.read(a.path / a.part / f"{clip['id']}.wav")
        words = [w for w in json.loads((a.path / a.part / f"{clip['id']}.json").read_text(encoding="utf-8")) if w["word"] not in R.REST]
        rows = []
        for w in words:
            h = head(w["ph"], hushed)
            rows.append({"lang": clip["lang"], "n": len(w["ph"]) - 1, "truth": w["ph_start"][h] if 0 < h < len(w["ph"]) else None, "span": (w["start_time"], w["end_time"])})
        want = {i: r["span"] for i, r in enumerate(rows) if r["truth"] is not None}
        got = T.measure(y, sr, 0.0, want)
        given += [{**r, "got": got[i][0] if got.get(i) else None} for i, r in enumerate(rows)]
        if a.work is None:
            continue
        d = a.work / f"v{a.part}" / f"{k:02d}"
        res = json.loads((d / "result.json").read_text(encoding="utf-8"))["drafts"]["T0"]["align"]
        from amp.devtools import voice_lyrics_scores as S
        from amp.lyrics import draft as DR

        st = DR.from_dict(res).lyrics
        syl = list(st.text.syllables)
        v = pickle.loads((d / "voices.pkl").read_bytes())[0]
        assert len(v.sounds) == len(words)
        spans = {}
        for i, g in enumerate(S.pieces([q.text for q in v.sounds], [q.text for q in syl])):
            t = st.alignment.timing(syl[g[0]].id) if g else None  # 영어 낱말은 첫 음절에서만 첫 자음을 잰다
            if i in want and t is not None and t.aligned:
                spans[i] = (t.start, t.end)
        got = T.measure(y, sr, 0.0, spans)
        more = [{**r, "got": got[i][0] if got.get(i) else None} for i, r in enumerate(rows)]
        gap, ring = doubt(v, cases8.SR)
        mine += more
        sure += [] if ring >= DOUBT_S and ring >= 0.5 * gap else more
    return {"자료의 음절": given, **({"앱이 맞춘 음절": mine, "앱이 맞춘 음절 (주석확인)": sure} if mine else {})}


def lem(a) -> dict:
    if a.site:
        sys.path.insert(0, str(a.site))
    import pyarrow.parquet as pq
    import soundfile as sf
    from amp.engine.harmony import phone_timing as T

    rows = []
    for x in pq.read_table(a.path).to_pylist():
        y, sr = sf.read(io.BytesIO(x["audio"]["bytes"]))
        names, dur = x["ph_seq"].split(), [float(q) for q in x["ph_dur"].split()]
        at = np.concatenate([[0.0], np.cumsum(dur)])
        quiet, i, mine = ARPA if x["language"] == "en" else ROMAJI, 0, []
        for n in (int(q) for q in x["ph_num"].split()):
            ph = names[i:i + n]
            if ph and ph[0] not in ("SP", "AP"):
                h = head(ph, quiet.__contains__)
                mine.append({"lang": x["language"], "n": n - 1, "truth": float(at[i + h]) if 0 < h < n else None, "span": (float(at[i]), float(at[i + n]))})
            i += n
        got = T.measure(y, sr, 0.0, {k: r["span"] for k, r in enumerate(mine) if r["truth"] is not None})
        rows += [{**r, "got": got[k][0] if got.get(k) else None} for k, r in enumerate(mine)]
    return {"자료의 음절": rows}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", choices=["gts", "lem"])
    p.add_argument("path", type=Path)
    p.add_argument("--part", default="dev", choices=["dev", "final"])
    p.add_argument("--work", type=Path)
    p.add_argument("--site", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    got = {"gts": gts, "lem": lem}[a.data](a)
    lines, data = list(HEAD), {}
    for name, rows in got.items():
        more, data[name] = table(name, rows)
        lines += more
    print("\n".join(lines))
    if a.out:
        a.out.write_text(json.dumps({"data": a.data, "part": a.part if a.data == "gts" else "validation", "result": data}, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
