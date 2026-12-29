"""음소 인식 모델의 음소 정렬과 앱의 방법을 견준다 (v0.8.4). 앱에는 넣지 않았다: phonemes.md의 '견준 모델'.

    python docs/eval_v085/phone_model.py listen <모델 폴더> <둘 폴더> <조각 폴더> …        프레임마다 음소 확률 (20ms)
    python docs/eval_v085/phone_model.py score  <모델 폴더> <둔 폴더> <경계 파일> <조각 폴더> …    경계 파일은 phone_fit.py cv --rows가 쓴 것

모델: facebook/wav2vec2-xlsr-53-espeak-cv-ft (Apache-2.0, IPA 392개). MMS_FA와 구조가 같아 이름만 바꿔 앱의 MMS 코드로 부른다. 음절의 시각은 주석의 것이다."""

from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]
import numpy as np  # noqa: E402

from amp.engine.harmony import phone_edges as E  # noqa: E402

GRID = 0.02
KIN = {"T": ["T", "D"], "D": ["D", "T"], "K": ["T", "D"], ":": ["V"]}


def listen(model: Path, out: Path, folders: list[Path]) -> None:
    import soundfile as sf
    import torch

    from amp.lyrics import mms

    torch.set_num_threads(2)
    sd, new = torch.load(model / "pytorch_model.bin", map_location="cpu", weights_only=True, mmap=True), {}
    for k, v in sd.items():
        k = k.replace("lm_head.", "aux.").replace("wav2vec2.", "", 1)
        if not k.startswith("masked"):
            new["encoder." + k if k.startswith("feature_projection") else "encoder.transformer." + k[8:] if k.startswith("encoder.") else k] = v
    at = "encoder.transformer.pos_conv_embed.conv.weight"
    g, w = new.pop(at + "_g"), new.pop(at + "_v")
    new[at] = w * (g / w.norm(dim=(0, 1), keepdim=True))
    size = new["aux.weight"].shape[0]
    mms.LABELS = tuple(range(size + 1))
    m = mms.build_model()
    m.aux = torch.nn.Linear(1024, size)
    m.load_state_dict(new, strict=True, assign=True)
    m.eval()
    del sd, new, g, w
    gc.collect()
    out.mkdir(parents=True, exist_ok=True)
    for f in (f for d in folders for f in sorted(d.glob("*.json"))):
        if not (o := out / f"{f.stem}.npy").exists():
            y, sr = sf.read(f.with_suffix(".wav"))
            np.save(o, mms.emissions(m, E.T.to16(y, sr).astype(np.float32))[:, :size].astype(np.float16))
            print(f.stem, flush=True)


def path_of(em: np.ndarray, toks: list) -> list[int]:
    """CTC의 가장 그럴듯한 길. toks: 빈칸(None)과 음소가 번갈아 놓인다."""
    n, m = em.shape
    D, back = np.full((n, m), -1e9), np.zeros((n, m), int)
    D[0, :2] = em[0, :2]
    for t in range(1, n):
        for j in range(m):
            c = [(D[t - 1, j], 0)]
            if j:
                c.append((D[t - 1, j - 1], 1))
            if j > 1 and toks[j] is not None and toks[j] != toks[j - 2]:
                c.append((D[t - 1, j - 2], 2))
            v, back[t, j] = max(c)
            D[t, j] = v + em[t, j]
    j, out = m - 1 if D[-1, -1] >= D[-1, -2] else m - 2, [0] * n
    for t in range(n - 1, -1, -1):
        out[t] = j
        j -= back[t, j]
    return out


def score(model: Path, kept: Path, cv: Path, folders: list[Path]) -> None:
    import phone_fit as PF

    groups: dict[str, list[int]] = {}
    for t, i in json.loads((model / "vocab.json").read_text(encoding="utf-8")).items():
        b = "" if t.startswith("<") else t.rstrip("0123456789ɜ.:ː^[")
        if b:
            groups.setdefault(E.sort_of(b[0]), []).append(i)
    ours, rows = {(r["clip"], r["word"], r["edge"]): r for r in json.loads(cv.read_text(encoding="utf-8"))["rows"]}, []
    for f in (f for d in folders for f in sorted(d.glob("*.json"))):
        lp = np.load(kept / f"{f.stem}.npy").astype(np.float32)
        by = {c: np.log(np.exp(lp[:, i]).sum(1) + 1e-8) for c, i in groups.items()}
        for k, w in enumerate(w for w in json.loads(f.read_text(encoding="utf-8")) if w["word"] not in ("<AP>", "<SP>")):
            sorts = [PF.sort_of(p) for p in w["ph"]]
            if len(sorts) < 2:
                continue
            a = max(0, int(w["start_time"] / GRID) - 1)
            b = min(len(lp), max(int(np.ceil(w["end_time"] / GRID)) + 1, a + 2 * len(sorts) + 1))
            toks = [x for s in sorts for x in (None, s)] + [None]
            em = np.stack([lp[a:b, 0] if s is None else np.max([by[c][a:b] for c in KIN.get(s, [s]) if c in by], 0) for s in toks], 1)
            way = np.array(path_of(em, toks))
            peak = [(float(np.mean(t)), float(np.mean(em[t, j]))) if len(t := np.flatnonzero(way == j)) else None for j in range(1, len(toks), 2)]
            for q, truth in enumerate(w["ph_start"][1:]):
                x, y = peak[q], peak[q + 1]
                here = ours[(f.stem, k, q)]
                rows.append({"type": here["type"], "ours": (here["score"], here["off"]), "at": here["off"] + truth, **({"model": (float(np.exp(min(x[1], y[1]))), (a + (x[0] + y[0]) / 2 + 0.5) * GRID - truth), "span": ((a + x[0]) * GRID, (a + y[0] + 1) * GRID)} if x and y else {})})
    n = len(rows)

    def say(name: str, e: list[float]) -> None:
        e = np.abs(e)
        print(f"| {name} | {len(e)}/{n} ({len(e) / n:.0%}) | {(e <= .05).sum()}/{len(e)} ({(e <= .05).mean():.1%}) | {(e <= .02).mean():.0%} |")

    print("| 방법 | 낸 경계 | ±50ms | ±20ms |\n|---|---|---|---|")
    for sure in (0.0, 0.6, 0.9):
        say(f"모델: 이웃한 두 음소 봉우리의 가운데, 확률 {sure} 이상", [r["model"][1] for r in rows if "model" in r and r["model"][0] >= sure])
    for sure in (0.6, 0.7):
        mine = [r for r in rows if r["ours"][0] >= sure and r["type"] not in E.OFF]
        say(f"앱의 방법, 문턱 {sure}", [r["ours"][1] for r in mine])
        say(f"앱의 방법 {sure} + 모델의 두 봉우리 사이에 있을 때만", [r["ours"][1] for r in mine if "span" not in r or r["span"][0] - .03 <= r["at"] <= r["span"][1] + .03])


if __name__ == "__main__":
    if len(sys.argv) < 5:
        raise SystemExit(__doc__)
    if sys.argv[1] == "listen":
        listen(Path(sys.argv[2]), Path(sys.argv[3]), [Path(x) for x in sys.argv[4:]])
    else:
        score(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), [Path(x) for x in sys.argv[5:]])
