"""음소 경계의 가중치를 정한다 (v0.8.4). torch가 있어야 한다. 앱은 정해 둔 숫자(amp/engine/harmony/phone_weights.py)만 읽는다.

    python docs/eval_v085/phone_fit.py cv  <조각 폴더> … [--jitter 0.03]     조각을 넷으로 나눠 셋에서 정하고 남은 하나에서 잰다
    python docs/eval_v085/phone_fit.py fit <조각 폴더> … [--write]           모두 써서 정한 숫자를 적는다

폴더에는 <이름>.wav와 음소 주석이 든 <이름>.json이 있다 (GTSinger, CC BY-NC-SA 4.0, 각자 받는다). 정하는 것은 유형마다 여섯 가지 변화의 무게와 자음의 길이뿐이다.
음절의 시작과 끝을 jitter만큼 흔들어, 앱이 맞춘 시각처럼 조금 어긋난 음절에서도 쓸 수 있게 한다. 여기 쓴 자료의 수치는 독립 검증이 아니다."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]
import numpy as np  # noqa: E402

from amp.engine.harmony import phone_edges as E  # noqa: E402

GROUPS, SORTS, SHIFT = tuple(E.NAMES), ("V", "N", "L", "G", "D", "Z", "T", "S", "K", ":"), 16
ARPA = {"M": "N", "N": "N", "NG": "N", "L": "L", "R": "L", "W": "G", "Y": "G", "B": "D", "D": "D", "G": "D", "JH": "D", "DH": "Z", "V": "Z", "Z": "Z", "ZH": "Z", "K": "T", "T": "T", "P": "T", "CH": "T", "F": "S", "S": "S", "SH": "S", "TH": "S", "HH": "S"}


def sort_of(p: str) -> str:
    """주석의 음소. 영어는 ARPAbet, 나머지는 IPA다."""
    b = p.rstrip("012")
    return (ARPA.get(b, "V")) if b.isupper() and b.isascii() else E.sort_of(p)


def syllables(folder: Path) -> list[dict]:
    import soundfile as sf

    out = []
    for f in sorted(folder.glob("*.json")):
        y, sr = sf.read(f.with_suffix(".wav"))
        x = E.T.to16(y, sr)
        words = [w for w in json.loads(f.read_text(encoding="utf-8")) if w["word"] not in ("<AP>", "<SP>")]
        lo, hi = -E.PAD * 3, len(x) // E.HOP + E.PAD * 3
        F = E.changes(x, lo, hi).astype(np.float32)
        for k, w in enumerate(words):
            if len(w["ph"]) > 1:
                out.append({"clip": f.stem, "word": k, "sorts": [sort_of(p) for p in w["ph"]], "a": w["start_time"], "b": w["end_time"], "truth": list(w["ph_start"][1:]), "F": F, "lo": lo})
    return out


def model():
    import torch

    class Net(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            w = torch.zeros(len(GROUPS), 6)
            w[:, 0] = 1.0
            w[:, 1] = torch.tensor([0.5 if g[1] == "V" and g != "VV" else -0.5 if g[0] == "V" else 0.0 for g in GROUPS])
            self.w = torch.nn.Parameter(w)
            self.mu = torch.nn.Parameter(torch.full((3, len(SORTS)), float(np.log(16.0))))
            self.ls = torch.nn.Parameter(torch.full((3, len(SORTS)), float(np.log(0.6))))

        def prior(self, where, sort, lag):
            c = SORTS.index(sort)
            x, sd = torch.log(lag.float()), self.ls[where, c].exp().clamp(0.15, 2.0)
            return -0.5 * ((x - self.mu[where, c]) / sd) ** 2 - torch.log(sd) - x

        def forward(self, F, sorts):
            """경계마다 자리의 로그 분포. phone_edges.spread와 같은 셈이다."""
            size, n = len(F), len(sorts) - 1
            e = F @ self.w[[GROUPS.index(E.type_of(sorts[q], sorts[q + 1])) for q in range(n)]].T
            t, inf = torch.arange(size), torch.full((size,), E.NEG)
            near, left = t - E.PAD + SHIFT, size - E.PAD - t + SHIFT
            head = torch.where(near >= 1, self.prior(0, sorts[0], near.clamp(min=1)), inf)
            tail = torch.where(left >= 1, self.prior(2, sorts[-1], left.clamp(min=1)), inf) if sorts[-1] != "V" else torch.where(left >= SHIFT // 2, torch.zeros(size), torch.where(left >= 1, torch.full((size,), -8.0), inf))
            lag = torch.arange(2, E.LAG)

            def step(p, sort):
                if sort == "V":
                    return torch.cat([inf[:4], torch.logcumsumexp(p, 0)[:-4]])
                view = torch.nn.functional.pad(p, (E.LAG, 0), value=E.NEG).unfold(0, E.LAG, 1)[:size].flip(1)
                return torch.logsumexp(view[:, 1:E.LAG - 1] + self.prior(1, sort, lag)[None], 1)

            A, B = [head + e[:, 0]], [tail]
            for q in range(1, n):
                A.append(step(A[-1], sorts[q]) + e[:, q])
            for q in range(n - 1, 0, -1):
                B.insert(0, step((B[0] + e[:, q]).flip(0), sorts[q]).flip(0))
            return torch.stack([torch.log_softmax(x + z, 0) for x, z in zip(A, B, strict=True)])

    return Net()


def frames(s: dict, da: float = 0.0, db: float = 0.0) -> tuple[np.ndarray, int]:
    a, b = s["a"] + da, s["b"] + db
    i = round(a / E.STEP) - E.PAD
    j = round(a / E.STEP) + round(max(0.03, min(6.0, b - a)) / E.STEP) + E.PAD
    k = np.clip(np.arange(i, j) - s["lo"], 0, len(s["F"]) - 1)
    return s["F"][k], i


def fit(rows: list[dict], jitter: float, rounds: int = 3, seed: int = 0):
    import torch

    torch.manual_seed(seed)
    net, rng = model(), np.random.default_rng(seed)
    opt = torch.optim.Adam(net.parameters(), lr=0.05)
    for r in range(rounds):
        for g in opt.param_groups:
            g["lr"] = 0.05 * (1 - 0.8 * r / rounds)
        order = rng.permutation(len(rows))
        for i in range(0, len(order), 32):
            loss, n = 0.0, 0
            for j in order[i:i + 32]:
                F, at = frames(rows[j], rng.normal(0, jitter), rng.normal(0, jitter))
                P = net(torch.from_numpy(F), rows[j]["sorts"])
                for q, t in enumerate(rows[j]["truth"]):
                    c = round(t / E.STEP) - at
                    if c + 4 > 0 and c - 3 < P.shape[1]:
                        loss, n = loss - torch.logsumexp(P[q, max(0, c - 3):c + 4], 0).clamp(min=-12), n + 1
            loss = loss / n + 1e-3 * (net.w ** 2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net


def numbers(net) -> tuple[dict, list[dict]]:
    w, mu, sd = net.w.detach().numpy(), net.mu.detach().numpy(), np.clip(np.exp(net.ls.detach().numpy()), 0.15, 2.0)
    return ({g: tuple(round(float(x), 3) for x in w[i]) for i, g in enumerate(GROUPS)},
            [{s: (round(float(mu[k, i]), 3), round(float(sd[k, i]), 3)) for i, s in enumerate(SORTS)} for k in range(3)])


def guess(rows: list[dict], sure: float = 0.0) -> list[dict]:
    """앱의 셈으로 경계마다 (유형, 오차, 점수)."""
    out = []
    for s in rows:
        F, at = frames(s)
        P, t = E.spread(F, s["sorts"]), np.arange(len(F))
        for q, x in enumerate(s["truth"]):
            c = np.concatenate([[0.0], np.cumsum(P[q])])
            m = c[np.minimum(len(t), t + E.NEAR + 1)] - c[np.maximum(0, t - E.NEAR)]
            k = int(m.argmax())
            lo, hi = max(0, k - E.NEAR), min(len(t), k + E.NEAR + 1)
            out.append({"clip": s["clip"], "word": s["word"], "edge": q, "type": E.type_of(s["sorts"][q], s["sorts"][q + 1]), "score": float(m[k]), "off": (at + float((P[q, lo:hi] * t[lo:hi]).sum() / m[k])) * E.STEP - x})
    return out


def line(rows: list[dict], sure: float) -> str:
    e = np.abs([r["off"] for r in rows if r["score"] >= sure])
    return f"낸 {len(e)}/{len(rows)} ({len(e) / len(rows):.2f}) · ±50ms {int((e <= .05).sum())}/{len(e)} ({(e <= .05).mean():.3f}) · ±20ms {int((e <= .02).sum())} · 중앙값 {1000 * np.median(e):.0f}ms · P90 {1000 * np.quantile(e, .9):.0f}ms" if len(e) else f"낸 0/{len(rows)}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["cv", "fit"])
    ap.add_argument("folders", type=Path, nargs="+")
    ap.add_argument("--jitter", type=float, default=0.03)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--out", type=Path, help="cv: 표를 적을 파일")
    ap.add_argument("--rows", type=Path, help="cv: 경계 하나하나를 적을 파일 (저장소에 넣지 않는다)")
    a = ap.parse_args()
    import torch

    torch.set_num_threads(1)
    rows = [s for f in a.folders for s in syllables(f)]
    print(len(rows), "음절", sum(len(s["truth"]) for s in rows), "경계", flush=True)
    if a.step == "fit":
        change, length = numbers(fit(rows, a.jitter))
        text = ('"""음소 경계의 가중치 (v0.8.4). docs/eval_v085/phone_fit.py가 개발 자료에서 정한 숫자다. 손으로 고치지 않는다."""\n\nSHIFT = %d  # 첫소리와 끝소리의 길이를 재는 자리를 이만큼(5ms 단위) 당긴다\n'
                "# 유형 → (소리가 바뀐 크기, 중간 대역, 높은 대역, 주기성, 울리기 시작한 자리, 멎은 자리)의 무게\nCHANGE = {\n%s}\n# 첫소리·가운데·끝소리의 자음 길이: 갈래 → (로그 평균, 로그 표준편차), 5ms 단위\nLENGTH = (\n%s)\n") % (
            SHIFT, "".join(f'    "{g}": {v},\n' for g, v in change.items()), "".join("    {" + ", ".join(f'"{s}": {v}' for s, v in d.items()) + "},\n" for d in length))
        if a.write:
            (HERE.parents[1] / "amp/engine/harmony/phone_weights.py").write_text(text, encoding="utf-8")
        else:
            print(text)
        return 0
    names, rng = sorted({s["clip"] for s in rows}), np.random.default_rng(1)
    fold, got = {c: i % 4 for i, c in enumerate(rng.permutation(names))}, []
    for k in range(4):
        E.W.CHANGE, E.W.LENGTH = numbers(fit([s for s in rows if fold[s["clip"]] != k], a.jitter))
        got += guess([s for s in rows if fold[s["clip"]] == k])
        print("나눔", k + 1, flush=True)
    for sure in (0.0, 0.6, 0.7, 0.8):
        print(f"문턱 {sure}:", line(got, sure))
    for g in GROUPS:
        if x := [r for r in got if r["type"] == g]:
            print(g, line(x, 0.0), "|| 문턱 0.7", line(x, 0.7))
    if a.out:
        def cell(x: list[dict], sure: float) -> dict:
            e = np.abs([r["off"] for r in x if r["score"] >= sure])
            return {"truth": len(x), "given": len(e), "within20": int((e <= .02).sum()), "within50": int((e <= .05).sum()), **({"median_ms": round(1000 * float(np.median(e)), 1), "p90_ms": round(1000 * float(np.quantile(e, .9)), 1)} if len(e) else {})}

        a.out.write_text(json.dumps({"note": "조각을 넷으로 나눈 교차 검증. 주석의 음절과 주석의 음소. 유형을 끄기 전의 값이다", "clips": len(names), "jitter": a.jitter, "floor_db": E.FLOOR_DB,
                                     "sure": {str(s): cell(got, s) for s in (0.0, 0.6, 0.7, 0.8)}, "types_at_0.7": {g: cell([r for r in got if r["type"] == g], 0.7) for g in GROUPS if any(r["type"] == g for r in got)}}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        if a.rows:
            a.rows.write_text(json.dumps({"rows": [{**r, "score": round(r["score"], 3), "off": round(r["off"], 4)} for r in got]}), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
