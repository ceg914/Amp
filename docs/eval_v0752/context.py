"""T49·T50: 이전 실패를 다시 재고, 조각의 시작 위치가 바뀐 영향과 슬롯을 잇는 규칙의 영향을 나눠 본다 (v0.7.5.2, 명세 3장). 진단용이다.

    python docs/eval_v0752/context.py run --cache <폴더> --jobs 3 --out context.json     조각마다 한 번만 추론해 폴더에 보관하고, 모든 비교를 그 값으로 한다
    python docs/eval_v0752/context.py show context.json

자료는 v0.7.5.1의 최종 14곡과 개발 7곡이다. 이미 본 자료라 진단과 회귀에만 쓴다. 정답으로 맞춘 대응('정답')은 원인을 나눌 때만 쓰고 앱이나 최종 점수에는 쓰지 않는다.

실험 ① 추론한 조각을 고정하고 잇는 규칙만 바꾼다
    조각: S0 격자(30초마다, 겹침 없음) · S3 격자(86홉씩 겹쳐 읽음)
    규칙: 음색(지금까지 이은 음색과의 유사도) · 겹침 확인(v0.7.5.1의 S2) · 정답(조각마다 정답 성부와 가장 맞는 슬롯)
    S0 격자에는 겹친 구간이 없어 '겹침 확인'을 낼 수 없다. 섞는 자리를 찾는 규칙(S3)은 따로 둔다
실험 ② 규칙과 곡의 시간 구간을 고정하고 추론을 시작하는 표본만 바꾼다
    S0의 둘째·셋째 조각이 시작하는 자리 a에서 [a, a+15초)를 보되, 길이가 SPAN인 조각을 a − δ에서 읽는다. δ는 홉의 배수라 프레임이 같은 표본에 놓인다
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from amp.devtools import voice_join_cases as JC
from amp.devtools import voice_join_eval as JE
from amp.devtools import voice_sep_eval as EV
from amp.devtools import voice_sep_score as SC
from amp.engine.harmony import joins as J
from amp.engine.harmony import vespa as V

SR, SPAN, HOP = V.RATE, J.SPAN, V.HOP
SHIFTS = (0, 1, 86, 344, 861, 2584)  # 홉. 0초, 6ms, 0.5초(S3이 한 번 겹치는 양), 2초, 5초, 15초
LOOK = 2584 * HOP  # 견주는 구간의 길이, 15초
NEAR_S = 1.0  # 경계 부근: 앞뒤 1초


class Cache:
    """같은 입력 조각을 두 번 추론하지 않는다. 폴더가 있으면 거기에 둔다."""

    def __init__(self, folder: Path) -> None:
        self.folder, self._net, self.window, self.ran, self.read = folder, None, None, 0, 0
        folder.mkdir(parents=True, exist_ok=True)
        import torch

        self.window = torch.zeros(1)  # separate()가 장치를 물을 때만 쓴다

    def __call__(self, x):
        import torch

        p = self.folder / (hashlib.sha256(x.numpy().tobytes()).hexdigest()[:24] + ".npz")
        if p.exists():
            self.read += 1
            with np.load(p) as z:
                return tuple(torch.from_numpy(z[k]) for k in ("y", "f", "v", "z"))
        with torch.inference_mode():
            out = EV.network()(x)
        self.ran += 1
        tmp = p.with_name(f"{p.stem}.{os.getpid()}.tmp.npz")
        np.savez(tmp, **{k: v.numpy() for k, v in zip("yfvz", out)})
        os.replace(tmp, p)
        return out


def pieces(net, y: np.ndarray, grid: list[tuple[int, int]]) -> list[J.Piece]:
    import torch

    from amp.engine.harmony.vespa_model import _timbre

    out = []
    for s, e in grid:
        w, f, v, z = net(torch.from_numpy(y[s:e].copy()))
        out.append(J.Piece(s, w[:, : e - s].numpy(), f.numpy(), v.t().numpy(), _timbre(v, z).numpy()))
    return out


def truth_perm(p: J.Piece, stems: np.ndarray, lo: int, hi: int) -> list[int]:
    """정답 성부 i에 가장 맞는 슬롯. 남는 슬롯은 번호순으로 뒤에 붙인다. 진단용이다."""
    from scipy.optimize import linear_sum_assignment

    a = slice(lo - p.start, hi - p.start)
    on = [i for i in range(len(stems)) if float(np.square(stems[i][lo:hi], dtype=np.float64).mean()) > 1e-8]
    M = np.array([[max(-30.0, SC.si_sdr(p.y[k][a], stems[i][lo:hi])) if np.square(p.y[k][a], dtype=np.float64).mean() > 1e-12 else -30.0 for k in range(len(p.y))] for i in on])
    got = dict(zip([on[r] for r in linear_sum_assignment(-M)[0]], linear_sum_assignment(-M)[1])) if on else {}
    rest = [k for k in range(len(p.y)) if k not in got.values()]
    return [int(got[i]) if i in got else rest.pop(0) for i in range(len(p.y))]


def timbre_perms(ps: list[J.Piece]) -> list[list[int]]:
    """공식 규칙: 지금까지 이은 음색과의 유사도로 잇는다."""
    from scipy.optimize import linear_sum_assignment

    out, prev = [list(range(5))], ps[0].timbre
    for p in ps[1:]:
        k = linear_sum_assignment(-(prev @ p.timbre.T))[1]
        out.append([int(q) for q in k])
        t = prev + p.timbre[k]
        prev = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    return out


def overlap_perms(ps: list[J.Piece], mix: np.ndarray) -> list[list[int]]:
    st = J.Stitcher(mix, J.Setting(seek=False))
    for p in ps:
        st.add(p)
    return [[int(q) for q in k] for k in st.perms]


def chain(ps, perms, cuts: list[int], n: int, mix: int = 0) -> np.ndarray:
    """정한 자리에서 잇는다. mix가 0이면 그대로 자르고, 아니면 가운데에 두고 상보 창으로 섞는다. 규칙만 견주도록 자리를 모든 규칙에서 같게 둔다."""
    out = np.zeros((5, n), np.float32)
    edges = [0, *cuts, n]
    for p, k, a, b in zip(ps, perms, edges, edges[1:]):
        out[:, a:b] = p.y[k][:, a - p.start: b - p.start]
    if mix:
        g = J.fade(mix)
        for i, c in enumerate(cuts):
            a, z = c - mix // 2, c + mix // 2
            A, B = (q.y[k][:, a - q.start: z - q.start] for q, k in ((ps[i], perms[i]), (ps[i + 1], perms[i + 1])))
            out[:, a:z] = (A * (1 - g) + B * g).astype(np.float32)
    return out


def seconds_in(ivs: list[tuple[float, float]], areas: list[tuple[float, float]], inside: bool = True) -> float:
    """구간들의 길이 가운데 areas 안(또는 밖)의 초. 쌍마다 따로 더한다."""
    got = sum(max(0.0, min(b, d) - max(a, c)) for a, b in ivs for c, d in areas)
    return got if inside else sum(b - a for a, b in ivs) - got


def swap_row(w: np.ndarray, stems, y, old: list[int], new: list[int]) -> dict:
    """뒤바뀜 시간: 전체, 경계에 닿은 구간의 합, S0의 고정 경계 앞뒤 1초, 이 방식의 실제 전환부 앞뒤 1초, 둘 다 아닌 곳."""
    r = SC.score(w, stems, y, SR)
    iv = [(s["start"], s["end"]) for s in r["swaps"]]
    fixed, own = ([(c / SR - NEAR_S, c / SR + NEAR_S) for c in q] for q in (old, new))
    both = []
    for a, b in sorted(fixed + own):
        if both and a <= both[-1][1]:
            both[-1] = (both[-1][0], max(b, both[-1][1]))
        else:
            both.append((a, b))
    touch = [(a, b) for a, b in iv if any(a <= c / SR <= b for c in new)]
    a = SC.aggregate([r])
    return {"total": sum(b - a for a, b in iv), "touch": sum(b - a for a, b in touch), "fixed": seconds_in(iv, fixed), "own": seconds_in(iv, own), "rest": seconds_in(iv, both, False),
            "si_sdr": [x["si_sdr"] if x["si_sdr"] is not None else SC.FLOOR_DB for x in r["voices"]], "missed": a["missed"], "leak": [x["leak_db"] for x in r["voices"] if x["leak_db"] is not None]}


def context_row(p: J.Piece, a: int, stems, refs, y, prev: np.ndarray) -> dict:
    """[a, a+15초)에서 조각 하나. 정답 대응으로 성부를 맞춘 뒤 잰다. prev: 앞 조각까지의 음색 (음색 규칙이 이 조각에서 고르는 대응)."""
    from scipy.optimize import linear_sum_assignment

    b = min(a + LOOK, len(y))
    k = truth_perm(p, stems, a, b)
    w = p.y[k][:, a - p.start: b - p.start]
    h0, h1 = a // HOP, b // HOP
    f = p.f0[k][:, h0 - p.start // HOP: h1 - p.start // HOP]
    t = np.arange(h0, h1) * HOP / SR
    dev, near, voiced = [], 0, 0
    for i in range(len(stems)):
        ref = refs[i]
        g = np.array([ref[int(round(x * 100))] if int(round(x * 100)) < len(ref) else np.nan for x in t], float)
        on = np.isfinite(g) & (g > 0)
        both = on & (f[i] > 0)
        c = np.abs(1200 * np.log2(f[i][both] / g[both])) if both.any() else np.zeros(0)
        dev += c.tolist()
        near += int((c <= 50).sum())
        voiced += int(on.sum())
    s = SC.score(w, [x[a:b] for x in stems], y[a:b], SR)
    q = SC.aggregate([s])
    link = [int(x) for x in linear_sum_assignment(-(prev @ p.timbre.T))[1]]
    return {"active": int(sum((p.f0[j][h0 - p.start // HOP: h1 - p.start // HOP] > 0).mean() >= V.MIN_ACTIVE for j in range(5))), "f0_ok": near, "f0_n": voiced, "f0_far": int(sum(x > 50 for x in dev)),
            "f0_both": len(dev), "si_sdr": [x["si_sdr"] if x["si_sdr"] is not None else SC.FLOOR_DB for x in s["voices"]], "leak": [x["leak_db"] for x in s["voices"] if x["leak_db"] is not None], "swap_s": q["swap_s"], "missed": q["missed"],
            "perm_truth": k, "perm_timbre": link}


def run(split: str, i: int, cache: str) -> dict:
    import torch

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS") or 1))
    t0 = time.perf_counter()
    c, what = JC.make(split, i), JC.events(split, i)
    y, n, stems, net = np.ascontiguousarray(c.y), len(c.y), c.stems, Cache(Path(cache))
    out = {"song": f"{split} {i + 1}", "split": split, "voices": len(stems), "events": what, "methods": {}, "swap": {}, "links": {}, "context": []}
    kept = {}
    for m, st in JE.METHODS.items():  # T49: 앱이 부르는 함수 그대로. 추론만 보관한 값을 읽는다
        s, joins, raw = JE.separate(net, y, SR, st)
        kept[m], out["methods"][m] = s.waves, JE.measure(s, joins, raw, stems, y, what)
        out["methods"][m]["at"] = [int(j["sample"]) for j in joins]
    old = out["methods"]["S0"]["at"]
    for m in kept:
        out["swap"][m] = swap_row(kept[m], stems, y, old, out["methods"][m]["at"])
    g0 = [(s, e) for _r, s, e in __import__("amp.engine.harmony.vespa_model", fromlist=["plan"]).plan(n)]
    g3 = J.windows(n, J.Setting().overlap)
    P0, P3 = pieces(net, y, g0), pieces(net, y, g3)
    mid = [(b[0] + a[1]) // 2 // HOP * HOP for a, b in zip(g3, g3[1:])]
    cut0 = [s for s, _e in g0[1:]]
    own = lambda ps, cuts: [truth_perm(p, stems, a, b) for p, a, b in zip(ps, [0, *cuts], [*cuts, n])]  # noqa: E731
    combos = {("S0", "음색"): (P0, timbre_perms(P0), cut0, 0), ("S0", "정답"): (P0, own(P0, cut0), cut0, 0),
              ("S3", "음색"): (P3, timbre_perms(P3), mid, 1024), ("S3", "겹침 확인"): (P3, overlap_perms(P3, y), mid, 1024), ("S3", "정답"): (P3, own(P3, mid), mid, 1024)}
    for (grid, rule), (ps, perms, cuts, w) in combos.items():
        out["swap"][f"{grid}·{rule}"] = swap_row(chain(ps, perms, cuts, n, w), stems, y, old, cuts)
        out["links"][f"{grid}·{rule}"] = perms
    out["pieces"] = {"S0": g0, "S3": g3, "mid": mid, "frames": [[p.f0.shape[1] for p in ps] for ps in (P0, P3)], "first_frame_s": [[p.start / SR for p in ps] for ps in (P0, P3)],
                     "active": [[((p.f0 > 0).mean(1) >= V.MIN_ACTIVE).tolist() for p in ps] for ps in (P0, P3)], "s0_same": bool(np.array_equal(chain(P0, timbre_perms(P0), cut0, n), kept["S0"]))}
    for k in (1, 2):
        a = cut0[k - 1]
        base = P0[0].timbre if k == 1 else None
        if base is None:
            t = P0[0].timbre + P0[1].timbre[timbre_perms(P0)[1]]
            base = t / np.linalg.norm(t, axis=1, keepdims=True)
        for d in SHIFTS:
            s = a - d * HOP
            p = pieces(net, y, [(s, min(n, s + SPAN))])[0]
            out["context"].append({"at": a, "shift": d, "start": s, **context_row(p, a, stems, c.refs, y, base)})
    out["seconds"], out["ran"], out["read"] = round(time.perf_counter() - t0, 1), net.ran, net.read
    print(out["song"], out["seconds"], "s, 추론", net.ran, "읽음", net.read, flush=True)
    return out


# --- 표 --------------------------------------------------------------------------------------------


def show(doc: dict) -> str:
    out = []
    mean = lambda x: float(np.mean(x)) if len(x) else float("nan")  # noqa: E731
    med = lambda x: float(np.median(x)) if len(x) else float("nan")  # noqa: E731
    for split, label in (("final", "이전 최종 14곡"), ("dev", "이전 개발 7곡")):
        rows = [r for r in doc["songs"] if r["split"] == split]
        if not rows:
            continue
        out += [f"## {label}", "", "### T49 다시 잰 값", "", "| | S0 | S1 | S2 | S3 |", "|---|---|---|---|---|"]
        S = {m: JE.summary([{"methods": r["methods"], "dur": JC.DUR} for r in rows], m) for m in JE.METHODS}
        for name, f in (("클릭이 있는 경계 / 경계", lambda s: f"{s['hit']}/{s['bounds']}"), ("새 상쇄 (5ms)", lambda s: str(s["holes"])), ("뒤바뀜 초", lambda s: f"{s['swap_s']:.1f}"), ("SI-SDR", lambda s: f"{s['si_sdr']:.2f}"),
                        ("누락 / 초과", lambda s: f"{s['missed']} / {s['extra']}"), ("슬롯까지 나눈 클릭 / 슬롯 × 경계", lambda s: f"{s['clicks']}/{s['slot_bounds']}"), ("파일 전체 클릭 (보조)", lambda s: str(s["scan"]))):
            out.append(f"| {name} | " + " | ".join(f(S[m]) for m in JE.METHODS) + " |")
        cols = ["S0", "S1", "S2", "S3", "S0·음색", "S0·정답", "S3·음색", "S3·겹침 확인", "S3·정답"]
        out += ["", "### 뒤바뀜을 어디서 셌는가 (초)", "", "| 조각·규칙 | 전체 | 자기 전환부에 닿은 구간 | S0 고정 경계 ±1초 | 자기 전환부 ±1초 | 나머지 | SI-SDR | 누락 |", "|" + "---|" * 8]
        for c in cols:
            q = [r["swap"][c] for r in rows]
            out.append(f"| {c} | " + " | ".join(f"{sum(x[k] for x in q):.1f}" for k in ("total", "touch", "fixed", "own", "rest")) + f" | {mean([v for x in q for v in x['si_sdr']]):.2f} | {sum(x['missed'] for x in q)} |")
        out += ["| S0·겹침 확인 | 산출 불가 (겹친 구간이 없음) | | | | | | |", "", "### 규칙이 고른 대응", "", "| 곡 | 경계 상황 | S0·음색 | S0·정답 | S3·음색 | S3·겹침 확인 | S3·정답 |", "|" + "---|" * 7]
        rel = lambda perms: " ".join("".join(str(x + 1) for x in p) for p in perms[1:])  # noqa: E731
        for r in rows:
            out.append(f"| {r['song']} | {'·'.join(r['events'])} | " + " | ".join(rel(r["links"][c]) for c in ("S0·음색", "S0·정답", "S3·음색", "S3·겹침 확인", "S3·정답")) + " |")
        out += ["", "### 실험 ② 시작 위치만 바꿈 (경계 뒤 15초, 정답 대응)", "", "| 시작을 당긴 양 | 구간 | 활성 슬롯 합 | 정답 F0 ±50센트 | 50센트 밖 프레임 | SI-SDR | 누설 (중앙) | 구간 안 뒤바뀜 초 | 누락 | 음색 규칙이 정답과 다른 대응 | 0과 견준 SI-SDR 차이 (성부별 표준편차) |", "|" + "---|" * 11]
        base = {(r["song"], x["at"]): x for r in rows for x in r["context"] if x["shift"] == 0}
        for d in SHIFTS:
            q = [(r, x) for r in rows for x in r["context"] if x["shift"] == d]
            diff = [v - w for r, x in q for v, w in zip(x["si_sdr"], base[(r["song"], x["at"])]["si_sdr"])]
            bad = 0
            for r, x in q:  # 앞 조각의 정답 대응과 이 조각의 정답 대응을 이으면 음색 규칙이 골랐어야 할 대응이 나온다
                b = 1 if x["at"] == r["pieces"]["S0"][1][0] else 2
                prev = np.array(r["links"]["S0·정답"][b - 1])
                if b == 2:  # 둘째 조각까지는 음색 규칙으로 이어 둔 슬롯 번호로 본다
                    prev = np.array([list(r["links"]["S0·음색"][1]).index(k) for k in prev])
                bad += sum(x["perm_timbre"][prev[i]] != x["perm_truth"][i] for i in range(r["voices"]))
            out.append(f"| {d * HOP / SR:.3f}초 ({d}홉) | {len(q)} | {sum(x['active'] for _r, x in q)} | {sum(x['f0_ok'] for _r, x in q) / sum(x['f0_n'] for _r, x in q):.3f} | {sum(x['f0_far'] for _r, x in q)}/{sum(x['f0_both'] for _r, x in q)} "
                       f"| {mean([v for _r, x in q for v in x['si_sdr']]):.2f} | {med([v for _r, x in q for v in x['leak']]):.1f} | {sum(x['swap_s'] for _r, x in q):.1f} | {sum(x['missed'] for _r, x in q)} | {bad} | {mean(diff):+.2f} ({np.std(diff):.2f}) |")
        out.append("")
    return "\n".join(out)


def main() -> int:
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("run", "show"))
    p.add_argument("file", nargs="?")
    p.add_argument("--cache")
    p.add_argument("--song", action="append", help="final:0 처럼")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--out")
    ns = p.parse_args()
    if ns.what == "show":
        print(show(json.loads(Path(ns.file).read_text(encoding="utf-8"))))
        return 0
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    todo = [(s.split(":")[0], int(s.split(":")[1])) for s in ns.song] if ns.song else [(s, i) for s in ("final", "dev") for i in JC.names(s)]
    with ProcessPoolExecutor(ns.jobs, mp_context=get_context("spawn")) as ex:
        rows = [f.result() for f in [ex.submit(run, s, i, ns.cache) for s, i in todo]]
    doc = {"digests": JE.DIGEST, "versions": V.versions(), "shifts": SHIFTS, "songs": rows}
    if ns.out:
        Path(ns.out).write_text(json.dumps(doc, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(show(doc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
