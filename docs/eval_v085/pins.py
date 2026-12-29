"""틀린 구간만 다시 맞출 때 직접 정한 시작점 0·1·2개가 얼마나 도움이 되는가 (v0.8.1·v0.8.3). 앱의 길(range_align.run)로 잰다.

    python docs/eval_v085/pins.py <작업> --split mdev --models <폴더> [--way C T] [--tag _x] [--out <파일.json>]

- 어디를 고치는가: '정답'은 1초 넘게 틀린 음절이 이어진 구간(사람이 듣고 찾았다고 본다), '경고'는 앱이 짚은 구간이다
- 시작점: 구간의 첫 음절(1개), 첫 음절과 끝 음절(2개)의 정답 시작에 ±50ms의 흔들림을 더한다. 사람이 손으로 놓은 것을 흉내 낸 것이며 실제 사람이 놓은 것이 아니다
- 시작점으로 정한 음절은 '나머지'의 수에서 뺀다. 넣으면 정답을 넣고 맞았다고 하는 셈이다. 모두 센 값도 따로 적는다
- 원문이 바뀌었는지, 인식 모델을 불렀는지, 순서가 뒤집혔는지를 구간마다 확인한다"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent / "eval_v080"), str(HERE.parent / "eval_v076"), str(HERE)]
SHAKE = 0.05


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work", type=Path)
    ap.add_argument("--split", required=True)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--way", nargs="*", default=["C"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--quick", type=int, default=1)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    import cases8

    sys.modules.setdefault("cases", cases8)
    import evaluate as OLD
    from quick import Runner

    from amp.core.errors import AmpError
    from amp.devtools import voice_lyrics_scores as S
    from amp.engine.harmony import align_risk as AR
    from amp.engine.harmony import range_align as RA
    from amp.engine.harmony import voice_input as VI
    from amp.engine.harmony import voice_lyrics as VLY
    from amp.lyrics import engine as LE
    from amp.lyrics import guard as GD
    from amp.lyrics import pronunciation as PR
    from amp.lyrics.model import LyricsState
    from amp.lyrics.pronunciation import english
    from amp.project import separation_store as SS

    PR.enable_kanji()
    if (path := english.find_installed()) is not None:
        PR.enable_english(path)
    calls: list[str] = []
    run = Runner(a.quick)
    eng = LE.LyricsEngine(lambda cmd, *x: (calls.append(cmd), run(cmd, *x))[1])
    rng, rows, facts = np.random.default_rng(851), [], defaultdict(int)
    for d in sorted((a.work / a.split).glob("[0-9]*")):
        if not (d / "voices.pkl").exists():
            continue
        vs = pickle.loads((d / "voices.pkl").read_bytes())
        region = OLD.region_of(vs, len(vs[0].wave) / 44100)
        for way in a.way:
            if way == "C":
                s = SS.listing(d / "harmony")[0]
                m, _corr = OLD.slot_map(s, vs)
            else:
                s, m = OLD.truth_store(d, vs, 44100), {i: f"voice_{i}" for i in range(len(vs))}
            for i, v in enumerate(vs):
                if not v.lines:
                    continue
                opt = VLY.Options("", str(a.models / "lyrics_align"), str(d / "cache"), language=v.lines[0][0], model="turbo", device="cpu")
                inp = replace(VI.resolve(region, f"voice_{i}", s, {"voices": m, "auto": False}), confirmed=True)
                st = PR.sync(GD.set_text(LyricsState(), "\n".join(x[1] for x in v.lines)))
                base = replace(region.voices[i], lyrics=st, notes=())  # 정답 음표를 근거로 쓰지 않게 비운다
                r = region.with_voice(base)
                one, sy = VLY.align(inp, base, r, opt, engine=eng), list(st.text.syllables)
                pieces = [g for g in S.pieces([q.text for q in v.sounds], [q.text for q in sy])]
                true = {sy[g[0]].id: x.start for x, g in zip(v.sounds, pieces) if g}
                order = [q.id for q in sy]

                def off(dr, true=true):
                    al = dr.lyrics.alignment
                    return {k: al.timing(k).start - t if al.timing(k).aligned else None for k, t in true.items()}

                first = off(one)
                bad = [k for k in order if first.get(k) is not None and abs(first[k]) > 1.0]
                heads = [k for k in order if k in true]
                runs: list[list[str]] = []
                for k in bad:
                    if runs and heads.index(k) == heads.index(runs[-1][-1]) + 1:
                        runs[-1].append(k)
                    else:
                        runs.append([k])
                spans = {"정답": runs, "경고": [[k for k in x["ids"] if k in true] for x in sorted(one.reasons, key=lambda x: x["start"]) if x["kind"] == AR.RISK]}
                got = {"그대로": (first, set())}
                for where, groups in spans.items():
                    for n in (0, 1, 2):
                        now, pinned = one, set()
                        for g in groups:
                            if not g:
                                continue
                            at = {k: float(true[k] + rng.uniform(-SHAKE, SHAKE)) for k in ([], g[:1], [g[0], g[-1]])[n]}
                            ids = order[order.index(g[0]): order.index(g[-1]) + 1]
                            facts["구간"] += 1
                            try:
                                now = RA.run(inp, base, r, opt, ids, at, over=now, engine=eng)
                            except AmpError as e:
                                facts["못 함: " + re.sub(r"'[^']*'|-?[0-9.]+", "…", str(e)).split(". ")[0]] += 1  # 가사는 적지 않는다
                                continue
                            pinned |= set(at)
                        assert now.lyrics.text == st.text
                        ts = [t.start for q in order if (t := now.lyrics.alignment.timing(q)).aligned]
                        facts["순서 뒤집힘"] += sum(y < x - 1e-6 for x, y in zip(ts, ts[1:])) > 0
                        got[f"{where} {n}개"] = (off(now), pinned)
                rows += [{"way": way, "scene": d.name, "voice": i, "lang": v.lines[0][0], "id": n, "off": {q: None if e.get(k) is None else round(e[k], 3) for q, (e, _p) in got.items()}, "pin": [q for q, (_e, p) in got.items() if k in p]} for n, k in enumerate(heads)]
        print(a.split, d.name, len(rows), flush=True)
    assert "asr" not in calls
    out = {"split": a.split, "way": a.way, "shake_s": SHAKE, "facts": dict(facts), "asr_calls": calls.count("asr"), "emission_calls": calls.count("emissions"), "table": []}
    for lang in ("ko", "ja", "en", "전체"):
        G = [r for r in rows if lang in (r["lang"], "전체")]
        for q in G[0]["off"] if G else ():
            for part, R in (("모두", G), ("나머지", [r for r in G if q not in r["pin"]])):
                e = np.array([abs(r["off"][q]) if r["off"][q] is not None else np.inf for r in R])
                f = e[np.isfinite(e)]
                out["table"].append({"lang": lang, "how": q, "part": part, "n": len(e), "miss": int((~np.isfinite(e)).sum()), "in50": int((e <= .05).sum()), "in100": int((e <= .1).sum()), "over1s": int((f > 1).sum()), "p50": round(float(np.median(f)), 3), "p90": round(float(np.quantile(f, .9)), 3), "p95": round(float(np.quantile(f, .95)), 3)})
    text = json.dumps(out, ensure_ascii=False, indent=0)
    if a.out:
        a.out.write_text(text, encoding="utf-8")
    print(json.dumps(out["facts"], ensure_ascii=False))
    for t in out["table"]:
        if t["part"] == "모두" or t["how"][-2:] in ("1개", "2개"):
            print(t["lang"], t["how"], t["part"], f"{t['in100']}/{t['n']}", "1초 초과", t["over1s"], "P90", t["p90"], "P95", t["p95"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
