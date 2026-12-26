"""국소 보정의 방식·폭·문맥을 개발 10곡에서 견준다 (v0.7.5.2). 추론은 하지 않고 voice_patch_eval dev가 --cache 폴더에 둔 분리 결과만 읽는다.

    PYTHONPATH=. python docs/eval_v0752/settings.py 폴더 [프로세스 수]

깊이: 섞은 자리의 5ms가 섞기 전 두 소리 가운데 작은 쪽보다 얼마나 작은가의 최솟값 (판정기는 -1dB부터 상쇄로 센다)
"""

import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from amp.devtools import voice_patch_cases as PC
from amp.devtools import voice_patch_eval as PE
from amp.engine.harmony import patches as P

D = Path(sys.argv[1]) if len(sys.argv) > 1 else None
SR = 44100


def M(w, fr=4, r=1024):
    return P.Setting(widths=w, frames=fr, reach=r)


C = {}
for fr in (4, 8):
    for w in ((110,), (220,), (441,), (1102,), (441, 220, 110), (1102, 441, 220, 110)):
        C[f"L1 mask {w} f{fr}"] = M(w, fr)
C["L1 mask (441,220,110) f8 r2205"] = M((441, 220, 110), 8, 2205)
C["L1 mask (441,220,110) f8 r512"] = M((441, 220, 110), 8, 512)
C["L1 ar (220,)"] = P.Setting(method="ar", widths=(220,))
C["L1 step"] = P.Setting(method="step", widths=(2,))
for m, n in (("aux", "L2"), ("aux_checked", "L3")):
    for c in (1.0, 2.0, 4.0, 14.9):
        for w, r in ((441, 1024), (1102, 2205), (2205, 4410)):
            C[f"{n} {c}s {w}"] = P.Setting(method=m, widths=(w,), reach=r, context=c)
        C[f"{n} {c}s 441-110"] = P.Setting(method=m, widths=(441, 220, 110), reach=1024, context=c)


def depth(p):
    h = int(round(0.005 * SR))
    lo = 9.0
    for a, b in p.mixes:
        for t in range(max(0, a - p.start - h), min(len(p.y) - h, b - p.start) + 1, 44):
            q = slice(t, t + h)
            u, v, m = (P.db(float(np.square(z[q], dtype=np.float64).mean())) for z in (p.before, p.after, p.y))
            if min(u, v) > -60:
                lo = min(lo, m - min(u, v))
    return lo


def one(a):
    global D
    D, i = a
    c = PC.make("dev", i)
    b = pickle.loads((D / f"dev_{i}.pkl").read_bytes())
    y = np.ascontiguousarray(c.y)
    on = [x["slot"] for x in b.s.slots if x["sounding"]]
    out = {"_s0": [any(P.click(b.s.waves[j], at, SR) >= 3 for j in on) for at in b.s.joints]}
    for n, st in C.items():
        est, ps, log, _ = PE.patched(b, y, st, SR)
        q = PE.inspect(b, est, ps, log, c.stems, y, SR)
        out[n] = dict(
            left=[(i, PC.events("dev", i)[k]) for k, at in enumerate(b.s.joints) if any(P.click(est[j], at, SR) >= 3 for j in on)],
            st={s: sum(x["state"] == s for x in log) for s in ("applied", "held", "failed")},
            holes=len(q["holes"]),
            new=len(q["scan_patch"]),
            out=q["changed_outside"],
            near=q["near_sdr"],
            burst=max(q["burst_db"], default=-99),
            click=max((P.worst_click(est[p.slot], y, p.start, p.end, SR, 64)[1] for p in ps), default=0),
            depth=min(map(depth, ps), default=9),
            w=[x["width"] for x in log if x["state"] == "applied"],
        )
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(int((sys.argv[2:] or [2])[0])) as ex:
        R = list(ex.map(one, [(D, i) for i in range(10)]))
    print("경계", sum(len(r["_s0"]) for r in R), "S0", sum(map(sum, (r["_s0"] for r in R))))
    for n in C:
        q = [r[n] for r in R]
        near = [v for x in q for v in x["near"]]
        ws = [w for x in q for w in x["w"]]
        print(
            f"{n:36s} 남음 {sum(len(x['left']) for x in q):2d} 적용/보류/실패 {[sum(x['st'][s] for x in q) for s in ('applied', 'held', 'failed')]} 상쇄 {sum(x['holes'] for x in q)} 새클릭 {sum(x['new'] for x in q)} 밖 {sum(x['out'] for x in q)} 최대튐 {max(x['click'] for x in q):.2f} 깊이 {min(x['depth'] for x in q):+.2f} 고음 {max(x['burst'] for x in q):+.1f} 근처 {np.mean(near):+.2f}/{np.median(near):+.2f} { ({w: ws.count(w) for w in sorted(set(ws))}) }",
            [y for x in q for y in x["left"]] if sum(len(x["left"]) for x in q) < 4 else "",
        )
