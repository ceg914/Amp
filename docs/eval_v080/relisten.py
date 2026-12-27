"""'크게 어긋났을 구간만 짧게 잘라 다시'(v0.7.7)가 정렬을 고치는지 앱의 길로 잰다. 정답 가사를 준 정렬(길 E)만 본다.

    python docs/eval_v080/relisten.py <작업> --split dev --models <폴더> [--way C T] [--regression] [--out <파일.json>]

모델은 이 프로세스에서 한 번만 불러온다. 긴 소리의 계산 결과는 evaluate.py run이 장면마다 남긴 것을 다시 쓴다."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE), str(HERE.parent / "eval_v076")]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work", type=Path)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--way", nargs="*", default=["C", "T"])
    ap.add_argument("--regression", action="store_true", help="v0.7.6의 자료")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--better", type=float, help="다시 들은 결과를 쓰는 문턱을 바꿔 본다 (dev에서만)")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    import cases8

    if a.regression:
        sys.modules["cases"] = cases8.OLD
    import evaluate as E
    from score8 import DOUBT_S, doubt

    O = getattr(E, "OLD", E)  # noqa: E741
    C = cases8.OLD if a.regression else cases8
    if not a.regression:
        from evaluate import NEW

        NEW.names(a.work, a.split)
    import torch

    from amp.devtools import voice_lyrics_scores as S
    from amp.engine import worker as WK
    from amp.engine.harmony import voice_input as VI
    from amp.engine.harmony import voice_lyrics as VLY
    from amp.lyrics import engine as LE
    from amp.lyrics import guard as GD
    from amp.lyrics import mms
    from amp.lyrics import pronunciation as PR
    from amp.lyrics.model import LyricsState
    from amp.lyrics.pronunciation import english
    from amp.project import separation_store as SS

    torch.set_num_threads(a.threads)
    if a.better is not None:
        from amp.engine.harmony import align_risk

        align_risk.BETTER = a.better
    PR.enable_kanji()
    PR.enable_english(english.find_installed())
    WK._progress = lambda *_a, **_k: None  # noqa: SLF001
    load, kept = mms.load, {}
    mms.load = lambda d, dev="cpu": kept.setdefault("m", None) or kept.update(m=load(d, dev)) or kept["m"]
    eng = LE.LyricsEngine(lambda cmd, args, *_r: WK.COMMANDS[cmd](args))
    rows = []
    for k in range(len(C.SCENES[a.split])):
        d = O.folder(a.work, a.split, k)
        if not (d / "result.json").exists():
            continue
        vs, res = pickle.loads((d / "voices.pkl").read_bytes()), json.loads((d / "result.json").read_text(encoding="utf-8"))
        region = O.region_of(vs, len(vs[0].wave) / C.SR)
        for way in a.way:
            if way + "0" not in res["drafts"]:
                continue
            s, m = (SS.listing(d / "harmony")[0], {int(x): y for x, y in res["map"].items()}) if way == "C" else (O.truth_store(d, vs, C.SR), {i: f"voice_{i}" for i in range(len(vs))})
            for i, v in enumerate(vs):
                if not v.lines:
                    continue
                opt = VLY.Options("", str(a.models / "lyrics_align"), str(d / "cache"), language="ko", model="turbo", device="cpu")
                inp = replace(VI.resolve(region, f"voice_{i}", s, {"voices": m, "auto": False}), confirmed=True)
                st = PR.sync(GD.set_text(LyricsState(), "\n".join(x[1] for x in v.lines)))
                base = replace(region.voices[i], lyrics=st, notes=())  # 정답 음표를 근거로 쓰지 않게 비운다
                r = region.with_voice(base)
                one = VLY.align(inp, base, r, opt, engine=eng)
                two = VLY.align(inp, replace(base, lyrics=one.lyrics), r, opt, mode="risk", engine=eng)
                sy = list(st.text.syllables)
                gap, ring = doubt(v, C.SR) if a.split[0] == "v" else (0.0, 0.0)
                for x, g in zip(v.sounds, S.pieces([q.text for q in v.sounds], [q.text for q in sy])):
                    err = []
                    for al in (one.lyrics.alignment, two.lyrics.alignment):
                        ts = [al.timing(sy[j].id) for j in g if al.timing(sy[j].id).aligned]
                        err.append([round(ts[0].start - x.start, 4), round(ts[-1].end - x.end, 4)] if ts else None)
                    rows.append({"way": "V" if a.split[0] == "v" else way, "scene": k, "voice": i, "lang": v.lines[0][0], "doubt": ring >= DOUBT_S and ring >= 0.5 * gap, "before": err[0], "after": err[1]})
                order = [t.start for z in sy if (t := two.lyrics.alignment.timing(z.id)).aligned]
                assert order == sorted(order), (k, way, i)
        print(a.split, k, len(rows), flush=True)
    if a.out:
        a.out.write_text(json.dumps(rows), encoding="utf-8")
    from score8 import table

    out = []
    groups = [(w, None) for w in sorted({r["way"] for r in rows})] + ([("V", "주석확인")] if a.split[0] == "v" else [])
    for w, sub in groups:
        for lang in ("ko", "ja", "en", ""):
            G = [r for r in rows if r["way"] == w and (not lang or r["lang"] == lang) and not (sub and r["doubt"])]
            if not G:
                continue
            f = lambda q, c, G=G: np.abs([r[q][c] if r[q] else np.inf for r in G])  # noqa: E731
            num = lambda q, f=f: [f"{int((f(q, 0) <= .1).sum())}/{len(f(q, 0))}", *(int((f(q, 0) > t).sum()) for t in (.25, .5, 1.0)), f"{int((f(q, 1) <= .1).sum())}/{len(f(q, 1))}"]  # noqa: E731
            out.append([w + (sub or ""), lang or "전체", sum(r["before"] != r["after"] for r in G), *(f"{x} → {y}" for x, y in zip(num("before"), num("after")))])
    print(table(["길", "언어", "움직인 조각", "시작 ±100ms", ">250ms", ">500ms", ">1s", "끝 ±100ms"], out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
