"""정렬 경고의 채점과 근거를 하나씩 뺀 비교 (v0.8.1). 모델을 부르지 않는다. 가사는 적지 않는다.

    python docs/eval_v085/align_warn.py facts <작업> --split vfinal [--tag _v085] --out <근거.json>
    python docs/eval_v085/align_warn.py table <근거.json> …                   음절 단위와 범위 단위
    python docs/eval_v085/align_warn.py ablate --dev <근거.json> … --test <근거.json> …

오경보와 탐지를 두 가지로 센다. '범위'는 v0.8.0의 채점이다: 놓은 자리가 경고 범위의 양 끝 안에 있으면 든 것으로 본다. 경고가 끝나는 때에 시작하는 다음 음절도 여기에 든다.
'음절'은 경고가 실제로 짚은 음절만 센다. 의심 구간을 넘기며 듣고 고치는 화면은 이 음절을 쓴다."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent / "eval_v080"), str(HERE.parent / "eval_v076")]
WHOLE = 0.6
EVIDENCE = ("near", "line", "cool", "star")


def facts(a) -> None:
    import cases8

    sys.modules["cases"] = cases8
    from amp.devtools import voice_lyrics_scores as S
    from amp.engine.harmony import align_risk as AR
    from amp.lyrics import draft as DR

    rows = []
    for d in sorted((a.work / a.split).glob("[0-9]*")):
        f = d / f"result{a.tag}.json"
        if not f.exists():
            continue
        vs = pickle.loads((d / "voices.pkl").read_bytes())
        for key, g in json.loads(f.read_text(encoding="utf-8"))["drafts"].items():
            if key[0] not in a.way or "align" not in g:
                continue
            v, al = vs[int(key[1:])], DR.from_dict(g["align"])
            sy = list(al.lyrics.text.syllables)
            check, times = al.raw.get("check") or {}, al.raw["times"]
            risk = [r for r in al.reasons if r["kind"] == AR.RISK]
            named = {i for r in risk for i in r["ids"]}
            sung = sum(y - x for _l, _t, x, y in v.lines)
            for q, (s, own) in enumerate(zip(v.sounds, S.pieces([s.text for s in v.sounds], [s.text for s in sy]))):
                ts = [(sy[x].id, al.lyrics.alignment.timing(sy[x].id)) for x in own]
                ok = [(i, t) for i, t in ts if t.aligned]
                row = {"split": a.split, "scene": d.name, "voice": key, "q": q, "lang": v.lines[s.line][0], "err": None, "sung": round(sung, 3), "warn_s": round(sum(r["end"] - r["start"] for r in risk), 3)}
                if ok:
                    i, t = ok[0]
                    c, at = check.get(i) or {}, times[i][0]
                    row |= {"err": round(float(t.start - s.start), 3), "named": i in named, "inside": any(r["start"] - 1e-6 <= t.start <= r["end"] + 1e-6 for r in risk), "near": c.get("near"),
                            **{k: abs(c[k] - at) if c.get(k) is not None else None for k in ("line", "cool", "star")}, "asked": sorted(c)}
                rows.append(row)
    a.out.write_text(json.dumps(rows, ensure_ascii=False, indent=0), encoding="utf-8")
    print(a.split, len(rows))


def score(rows, hit) -> dict:
    """hit(행) → 경고했나. 경고가 가사 시간의 60%를 넘은 성부의 탐지는 0으로 센다."""
    ok = [r for r in rows if r["err"] is not None]
    far, near = [r for r in ok if abs(r["err"]) > 1.0], [r for r in ok if abs(r["err"]) <= 0.1]
    return {"탐지": [sum(bool(hit(r)) and r["warn_s"] <= WHOLE * r["sung"] for r in far), len(far)], "오경보": [sum(bool(hit(r)) for r in near), len(near)]}


def matrix(rows, use) -> np.ndarray:
    from amp.engine.harmony import align_risk as AR

    out = []
    for r in rows:
        x = []
        for k in use:
            if k == "near":
                x.append(1.0 - (r["near"] if r["near"] is not None else 0.0))
            else:
                far = r[k] if r[k] is not None else (AR.FAR_S if k in ("cool", "star") else 0.0)
                x.append(float(np.log1p(min(AR.FAR_S, max(0.0, far - AR.STILL_S)) / 0.1)))
        out.append([*x, 1.0])
    return np.array(out)


def fit(rows, use):
    """개발 자료에서 맞춘 로지스틱 회귀. 두 갈래의 무게를 같게 둔다. 0.25~1초의 조각은 어느 쪽도 아니므로 뺀다."""
    from scipy.optimize import minimize

    R = [r for r in rows if r["err"] is not None and r["near"] is not None and (abs(r["err"]) > 1 or abs(r["err"]) <= 0.25)]
    A, y = matrix(R, use), np.array([abs(r["err"]) > 1 for r in R], dtype=float)
    w = np.where(y > 0, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
    return minimize(lambda b: float((w * (np.logaddexp(0, A @ b) - y * (A @ b))).sum() + (b[:-1] ** 2).sum()), np.zeros(A.shape[1]), method="L-BFGS-B").x


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["facts", "table", "ablate"])
    p.add_argument("files", type=Path, nargs="*")
    p.add_argument("--split", default="vfinal")
    p.add_argument("--way", nargs="*", default=["T", "C"])
    p.add_argument("--tag", default="")
    p.add_argument("--dev", type=Path, nargs="*", default=[])
    p.add_argument("--test", type=Path, nargs="*", default=[])
    p.add_argument("--fa", type=float, default=0.05, help="개발 자료의 오경보율을 이만큼에 맞춘 문턱에서 견준다")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.step == "facts":
        a.work = a.files[0]
        facts(a)
        return 0
    read = lambda fs: [r for f in fs for r in json.loads(f.read_text(encoding="utf-8"))]  # noqa: E731
    out: dict = {}
    if a.step == "table":
        for f in a.files:
            rows = read([f])
            for way in sorted({r["voice"][0] for r in rows}):
                R = [r for r in rows if r["voice"][0] == way]
                one = {(r["scene"], r["voice"]): (r["warn_s"], r["sung"]) for r in R}
                out[f"{f.stem} {way}"] = {"범위": score(R, lambda r: r["inside"]), "음절": score(R, lambda r: r["named"]), "경고한 음절": [sum(bool(r.get("named")) for r in R), len(R)],
                                          "경고 시간": [round(sum(x for x, _ in one.values()), 1), round(sum(y for _, y in one.values()), 1)]}
    else:
        dev, tests = read(a.dev), {f.stem: read([f]) for f in a.test}
        for name, use in (("모두", EVIDENCE), *((f"− {k}", tuple(x for x in EVIDENCE if x != k)) for k in EVIDENCE), *((f"{k}만", (k,)) for k in EVIDENCE)):
            b = fit(dev, use)
            s = lambda rows: matrix(rows, use) @ b  # noqa: E731, B023
            good = [r for r in dev if r["err"] is not None and r["near"] is not None and abs(r["err"]) <= 0.1]
            at = float(np.quantile(s(good), 1 - a.fa))
            out[name] = {q: score(R, lambda r: r["near"] is not None and s([r])[0] > at) for q, R in {"개발": dev, **tests}.items()}  # noqa: B023
    text = json.dumps(out, ensure_ascii=False, indent=1)
    if a.out:
        a.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
