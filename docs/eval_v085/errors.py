"""1초 넘게 어긋난 정렬을 구간으로 묶고 갈래를 나눈다 (v0.8.1). 모델을 부르지 않는다. 가사는 적지 않는다.

    python docs/eval_v085/errors.py <작업> --split vfinal [--tag _x] [--out <파일.json>]

갈래는 겹칠 수 있다. 한 구간의 이름은 아래 순서로 하나만 고른다.

1. 주석 의심: 정렬 결과를 보지 않고 소리와 주석만으로 정한다. (가) v0.8.0의 `doubt` (쉼이라고 한 자리에 노래가 있음), (나) 구간 안 음절의 셋 가운데 하나 넘게가 주석의 자리에서 소리가 없음(그 조각의 최댓값보다 40dB 아래),
   (다) 0.1초보다 짧은 음절이 셋 넘게 이어짐. 부른 사람이 그렇게 부를 수도 있으므로 '틀렸다'가 아니라 '의심'이다. 사람이 듣고 확인한 것이 아니다
2. 반복 구절 이동: 앱이 놓은 자리에 주석의 같은 글자가 있다 (±0.3초, 글자 셋 가운데 둘 넘게)
3. 다른 성부 혼입: 앱이 놓은 자리에서 상대 성부가 노래하고 이 성부는 쉰다
4. 첫 진입 실패: 성부의 첫 음절부터 틀렸다
5. 일정한 시간 오프셋: 셋 넘게 이어지고 오차의 폭이 0.4초 안
6. 후반 누적 밀림: 셋 넘게 이어지고 오차가 한 방향으로 커지거나 줄어든다
7. 그 밖 (한두 음절이 이웃 자리를 차지함)

곁들여 적는 것: 가사를 모르고 받아쓴 Whisper의 낱말 시각이 주석과 앱 가운데 어느 쪽에 가까운가. 글자를 순서대로 맞춰 맞은 글자의 시각만 쓴다. 이것으로 정답을 고치지 않는다."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent / "eval_v080"), str(HERE.parent / "eval_v076")]
LONG = 1.0


def parts(ch: str) -> str:
    """견줄 글자. 한글은 첫소리+가운뎃소리로 견준다 (받침은 이어 부르며 옮겨 간다)."""
    c = ord(ch) - 0xAC00
    if 0 <= c < 11172:
        return "ㄱㄱㄴㄷㄷㄹㅁㅂㅂㅅㅅㅇㅈㅈㅊㅋㅌㅍㅎ"[c // 588] + "ㅏㅔㅑㅔㅓㅔㅕㅔㅗㅘㅙㅙㅛㅜㅝㅞㅟㅠㅡㅢㅣ"[c % 588 // 28]
    return ch


def follow(xs: list[tuple[str, float]], ys: list[tuple[str, float]]) -> dict[int, float]:
    """xs의 글자마다 순서를 지켜 맞춘 ys의 글자의 때. 맞은 글자만."""
    n, m = len(xs), len(ys)
    d = np.zeros((n + 1, m + 1))
    d[:, 0], d[0] = -np.arange(n + 1), -np.arange(m + 1)
    same = lambda a, b: sum(p == q for p, q in zip(a, b)) / max(len(a), len(b))  # noqa: E731
    sc = np.array([[3 * same(a, b) - 1.5 for b, _ in ys] for a, _ in xs]) if n and m else np.zeros((n, m))
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = max(d[i - 1, j - 1] + sc[i - 1, j - 1], d[i - 1, j] - 1, d[i, j - 1] - 1)
    out, i, j = {}, n, m
    while i and j:
        if d[i, j] == d[i - 1, j - 1] + sc[i - 1, j - 1]:
            i, j = i - 1, j - 1
            if sc[i, j] > 1:
                out[i] = ys[j][1]
        elif d[i, j] == d[i - 1, j] - 1:
            i -= 1
        else:
            j -= 1
    return out


def level(v, sr: int, a: float, b: float) -> float:
    y = v.wave[int(max(0.0, a) * sr): max(int(max(0.0, a) * sr) + 1, int(b * sr))]
    return float(20 * np.log10(1e-9 + np.sqrt(np.mean(y ** 2)))) if len(y) else -180.0


def study(vs, i: int, got: dict, sr: int) -> tuple[list[dict], dict]:
    from amp.devtools import voice_lyrics_scores as SC
    from amp.lyrics import draft as DR
    from score8 import DOUBT_S, doubt

    v = vs[i]
    al = DR.from_dict(got["align"])
    st, sy = al.lyrics, list(al.lyrics.text.syllables)
    groups = SC.pieces([s.text for s in v.sounds], [s.text for s in sy])
    app = []
    for g in groups:
        ts = [t for t in (st.alignment.timing(sy[x].id) for x in g) if t.aligned]
        app.append((ts[0].start, ts[-1].end) if ts else None)
    gap, ring = doubt(v, sr)
    dim = ring >= DOUBT_S and ring >= 0.5 * gap
    n = len(v.sounds)
    err = [None if app[q] is None else app[q][0] - v.sounds[q].start for q in range(n)]
    # Whisper가 가사를 모르고 들은 글자와 때
    asr = DR.from_dict(got["asr"])
    true = [(parts(c), s.start) for s in v.sounds for c in _read(s.text, v.lines[s.line][0])[:1] or [s.text[:1]]]
    heard = []
    for x in asr.items:
        r = _read(x["text"], v.lines[0][0])
        heard += [(parts(c), x["start"] + (x["end"] - x["start"]) * k / max(1, len(r))) for k, c in enumerate(r)]
    ear = follow(true, heard) if len(true) == n else {}
    peak = max(level(v, sr, s.start, s.end) for s in v.sounds)
    faint = [level(v, sr, s.start, s.end) < peak - 40 for s in v.sounds]
    short = [s.end - s.start < 0.1 for s in v.sounds]
    out, q = [], 0
    while q < n:
        if err[q] is None or abs(err[q]) <= LONG:
            q += 1
            continue
        e = q
        while e + 1 < n and err[e + 1] is not None and abs(err[e + 1]) > LONG:
            e += 1
        ids = list(range(q, e + 1))
        d = [err[x] for x in ids]
        near = range(max(0, q - 1), min(n, e + 2))
        runs = max((sum(1 for _ in g) for k, g in __import__("itertools").groupby(short[x] for x in near) if k), default=0)
        why = []
        if dim or sum(faint[x] for x in ids) > len(ids) / 3 or runs >= 3:
            why.append("주석 의심")
        moved = sum(any(abs(s.start - app[x][0]) < 0.3 and s.text == v.sounds[x].text for y, s in enumerate(v.sounds) if y != x) for x in ids)
        if moved > 2 * len(ids) / 3:
            why.append("반복 구절 이동")
        for o, u in enumerate(vs):
            if o != i and sum(level(u, sr, *app[x]) > level(v, sr, *app[x]) + 6 for x in ids) > len(ids) / 2:
                why.append("다른 성부 혼입")
                break
        if q == 0:
            why.append("첫 진입 실패")
        if len(ids) >= 3:
            step = np.diff(np.abs(d))
            if max(d) - min(d) <= 0.4:
                why.append("일정한 시간 오프셋")
            elif len(step) >= 2 and ((step > -0.1).mean() > 0.75 or (step < 0.1).mean() > 0.75):
                why.append("후반 누적 밀림")
        got_ear = [(ear[x] - v.sounds[x].start, ear[x] - app[x][0]) for x in ids if x in ear]
        side = None
        if got_ear:
            t, p = (float(np.median([abs(z[k]) for z in got_ear])) for k in (0, 1))
            side = "앱" if p < t - 0.3 else "주석" if t < p - 0.3 else "가르지 못함"
        out.append({"voice": i, "lang": v.lines[v.sounds[q].line][0], "first": q, "last": e, "count": len(ids), "of": n, "start": round(min(app[x][0] for x in ids), 2), "end": round(max(app[x][1] for x in ids), 2), "median_s": round(float(np.median(d)), 2), "span_s": round(max(d) - min(d), 2),
                    "why": why or ["그 밖"], "kind": (why or ["그 밖"])[0], "doubt_clip": dim, "ear": side, "ear_n": len(got_ear)})
        q = e + 1
    fair = {"syllables": n, "doubt_clip": dim, "ear": [(round(ear[x] - v.sounds[x].start, 3), None if app[x] is None else round(ear[x] - app[x][0], 3)) for x in sorted(ear)]}
    return out, fair


def _read(text: str, lang: str) -> str:
    from amp.lyrics import guard as GD
    from amp.lyrics import ops
    from amp.lyrics import pronunciation as PR

    t = ops.make_text(text, lang)
    pr = PR.generate(t)
    return "".join(GD.letters((pr[s.id].text if s.id in pr else "") or s.text) for s in t.syllables)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("work", type=Path)
    p.add_argument("--split", required=True)
    p.add_argument("--tag", default="")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    import cases8

    from amp.lyrics import pronunciation as PR
    from amp.lyrics.pronunciation import english

    sys.modules.setdefault("cases", cases8)
    PR.enable_kanji()
    if (path := english.find_installed()) is not None:
        PR.enable_english(path)
    rows = []
    for d in sorted(x for x in (a.work / a.split).iterdir() if (x / f"result{a.tag}.json").exists()):
        vs = pickle.loads((d / "voices.pkl").read_bytes())
        for key, got in json.loads((d / f"result{a.tag}.json").read_text(encoding="utf-8"))["drafts"].items():
            if "align" in got:
                rows += [{"scene": int(d.name), "way": key[0], **r} for r in study(vs, int(key[1:]), got, cases8.SR)[0]]
    n = sum(r["count"] for r in rows)
    print(f"{a.split}{a.tag}: 1초 초과 {n}개, {len(rows)}구간")
    for k in ("kind", "ear"):
        print(k, dict(Counter({x: sum(r["count"] for r in rows if r[k] == x) for x in {r[k] for r in rows}}).most_common()))
    print("주석 의심이 아닌 것 가운데 Whisper의 시각이 가까운 쪽", {x: sum(r["count"] for r in rows if r["kind"] != "주석 의심" and r["ear"] == x) for x in ("앱", "주석", "가르지 못함", None)})
    if a.out:
        a.out.write_text(json.dumps({"split": a.split + a.tag, "count": n, "runs": len(rows), "by_kind": {x: [sum(r["count"] for r in rows if r["kind"] == x), sum(r["kind"] == x for r in rows)] for x in sorted({r["kind"] for r in rows})}, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
