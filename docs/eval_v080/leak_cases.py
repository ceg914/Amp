"""성부 간 누설을 일부러 넣은 자료. 실제 분리 결과가 아니다: 성부 파형을 직접 만들어 슬롯에 담는다.

    python docs/eval_v080/leak_cases.py <작업> --part dev|final --audio <실가창 폴더>
    python docs/eval_v080/evaluate.py run <작업> --split xdev|xfinal --models <폴더>
    python docs/eval_v080/leaks.py facts <작업> --split xdev --way T --out <근거.json>

왜 필요한가: 실제로 분리한 회귀 11장면에는 누설로 인식된 줄이 하나도 없었다. 없는 것으로는 재현율을 잴 수 없다.
새는 소리는 상대 파형을 그대로 줄인 것과, 주파수마다 다르게 깎인 것(분리 마스크를 흉내 냄)을 번갈아 쓴다. 문장, 목소리, 조각은 dev와 final이 다르다."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE), str(HERE.parent / "eval_v076")]
import cases8 as C  # noqa: E402

SEED = {"dev": 810_100, "final": 8_100_900}
LEVEL = {"dev": (-10, -16, -22), "final": (-8, -13, -18, -24)}
# 합성 장면: (이름, 언어, 첫 성부의 줄, 둘째). silent = 둘째는 한 줄만 부르고 나머지는 쉰다. (줄…) = 다른 가사. repeat = 같은 가사를 한 줄 늦게. same = 화음, unison = 같은 음
SYNTH = {
    "dev": [("한 성부 침묵 1", "ko", (0, 1, 2, 4), "silent"), ("한 성부 침묵 2", "en", (0, 1, 2, 3), "silent"), ("다른 가사와 누설", "ko", (0, 1, 2), (3, 4, 5)), ("늦게 되풀이", "ko", (4, 5), "repeat"), ("조용한 화음", "ko", (2, 3, 5), "same"), ("같은 음 유니즌", "ko", (1, 4, 0), "unison"),
            ("성부 교환", "ko", (0, 1, 2, 4), "swap")],
    "final": [("한 성부 침묵 1", "ko", (0, 1, 3, 6), "silent"), ("한 성부 침묵 2", "ja", (0, 2, 4, 7), "silent"), ("한 성부 침묵 3", "en", (0, 1, 2, 3), "silent"), ("다른 가사와 누설 1", "ko", (0, 1, 2), (3, 4, 5)), ("다른 가사와 누설 2", "en", (0, 1), (2, 3)), ("늦게 되풀이", "ko", (6, 7), "repeat"),
              ("조용한 화음 1", "ko", (3, 5, 7, 8), "same"), ("조용한 화음 2", "en", (3, 5, 1), "same"), ("같은 음 유니즌 1", "ko", (1, 4, 6), "unison"), ("같은 음 유니즌 2", "en", (2, 0, 3), "unison"), ("성부 교환", "ko", (0, 1, 3, 6), "swap")],
}
REAL = {"dev": 4, "final": 9}  # 실가창 장면의 수. 같은 언어의 조각을 앞에서부터 둘씩


def seep(y: np.ndarray, db: float, rng, mask: bool) -> np.ndarray:
    """샌 소리. mask면 주파수와 시간마다 다르게 깎는다."""
    if mask:
        from scipy.ndimage import gaussian_filter
        from scipy.signal import istft, stft

        _f, _t, z = stft(y, C.SR, nperseg=1024)
        m = gaussian_filter(rng.standard_normal(z.shape), (6, 4))
        y = istft(z * np.clip(0.6 + 0.5 * m / m.std(), 0.05, 1.0), C.SR, nperseg=1024)[1][: len(y)]
    return np.pad(y, (0, 0)) * 10 ** (db / 20)


def _norm(v, n: int) -> None:
    v.wave = np.pad(v.wave, (0, n - len(v.wave)))
    v.wave = 0.35 * v.wave / np.abs(v.wave).max()


def synth(part: str, k: int):
    _name, lang, ids, second = SYNTH[part][k]
    hi, lo = C.SINGER[part]
    seed, rng = [SEED[part], k], np.random.default_rng([SEED[part], k, 5])
    mine = [C.LINES[part][lang][i] for i in ids]
    sing = lambda rows, start, root, who, s=0: C.OLD.perform(rows, start, root, np.random.default_rng([*seed, s]), who)  # noqa: E731
    a = sing(mine, 0.6, 57, hi)
    gains, base = [], 0.0
    if second in ("silent", "swap"):
        b = C._part(sing(mine, 0.6, 50, lo), (len(ids) - 1,))
        # 둘째가 쉬는 줄마다 다른 크기로 샌다
        gains = [(x, y, LEVEL[part][q % len(LEVEL[part])]) for q, (_l, _t, x, y) in enumerate(a.lines[:-1])]
    elif second == "repeat":
        b = sing(mine, 0.6 + (a.lines[0][3] - a.lines[0][2]) + 0.9, 50, lo)
        gains = [(0.0, 1e9, -26)]
    elif second == "same":
        b, base = sing(mine, 0.6, 50, lo), -10.0
    elif second == "unison":
        b, base = sing(mine, 0.6, 57, lo), -5.0
    else:
        b = sing([C.LINES[part][lang][i] for i in second], 0.9, 48, lo, 1)
        gains = [(0.0, 1e9, -16)]
    n = max(len(a.wave), len(b.wave))
    _norm(a, n), _norm(b, n)
    b.wave = b.wave * 10 ** (base / 20)
    ys = [a.wave.copy(), b.wave.copy()]
    for q, (x, y, g) in enumerate(gains):
        i, j = max(0, int((x - 0.05) * C.SR)), min(n, int((y + 0.15) * C.SR) if y < 1e8 else n)
        cut = np.zeros(n)
        cut[i:j] = a.wave[i:j]
        ys[1] += seep(cut, g, rng, q % 2 == 1)
    if second == "swap":
        return [b, a], [ys[1], ys[0]]
    return [a, b], ys


def real(part: str, audio: Path, k: int):
    """실가창 조각 둘. 한 사람이 부르는 동안 다른 성부는 쉰다. 쉬는 쪽에 상대의 소리가 샌다."""
    import real_scene as R

    rows = R.listing(audio, part)
    two = []
    for lang in ("ko", "ja", "en"):
        i = [q for q, r in enumerate(rows) if r["lang"] == lang]
        two += [(lang, i[x], i[x + 1]) for x in range(0, len(i) - 1, 2)][: REAL[part] // 3 + (lang == "ko" and part == "dev")]
    lang, i, j = two[k]
    vs = [R.voice(audio / part / f"{rows[q]['id']}.wav", audio / part / f"{rows[q]['id']}.json", lang) for q in (i, j)]
    at = [0.4, 0.4 + len(vs[0].wave) / C.SR + 0.6]
    n = round((at[1] + len(vs[1].wave) / C.SR + 0.4) * C.SR)
    for v, t in zip(vs, at):
        v.wave = np.concatenate([np.zeros(round(t * C.SR)), v.wave])
        v.wave = np.pad(v.wave, (0, n - len(v.wave)))
        v.lines = [(a, b, x + t, y + t) for a, b, x, y in v.lines]
        v.sounds = [C.Sound(s.text, s.line, s.start + t, s.end + t, s.voiced_start + t, s.voiced_end + t, [(x + t, y + t, m) for x, y, m in s.midi]) for s in v.sounds]
        v.empty = [(w, x + t, y + t) for w, x, y in v.empty]
    rng = np.random.default_rng([SEED[part], 50 + k])
    g = LEVEL[part][k % len(LEVEL[part])]
    return vs, [vs[0].wave + seep(vs[1].wave, g, rng, k % 2 == 0), vs[1].wave + seep(vs[0].wave, g, rng, k % 2 == 1)], f"실가창 {lang} {rows[i]['id']}+{rows[j]['id']} {g}dB"


def store(d: Path, ys) -> None:
    """슬롯 파형을 보관본으로. F0은 새어 든 소리까지 든 그 파형에서 잰다 (evaluate.truth_store와 같은 방법)."""
    import pyworld as pw

    from tests.separation_fixture import make

    y = np.zeros((5, len(ys[0])), np.float32)
    rows = []
    for i, w in enumerate(ys):
        y[i] = w
        f0, t = pw.harvest(w[::2].astype(float), C.SR // 2, f0_floor=60, f0_ceil=600, frame_period=10.0)
        spans = []
        for q in np.flatnonzero(f0 > 0):
            if spans and abs(t[q] - spans[-1][1]) < 0.011 and abs(np.log2(f0[q] / spans[-1][2])) < 0.03:
                spans[-1][1] = t[q] + 0.01
            else:
                spans.append([t[q], t[q] + 0.01, f0[q]])
        rows.append((i, [tuple(x) for x in spans]))
    make(d / "truth", y, C.SR, rows=rows, sounding=range(len(ys)))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("--part", choices=["dev", "final"], default="dev")
    p.add_argument("--audio", type=Path, required=True)
    a = p.parse_args()
    root, meta = a.work / f"x{a.part}", []
    for k in range(len(SYNTH[a.part]) + REAL[a.part]):
        d = root / f"{k:02d}"
        if (d / "truth").exists():
            raise SystemExit(f"{d}에 이미 자료가 있습니다")
        d.mkdir(parents=True, exist_ok=True)
        m = k - len(SYNTH[a.part])
        vs, ys, *name = synth(a.part, k) if m < 0 else real(a.part, a.audio, m)
        store(d, ys)
        (d / "voices.pkl").write_bytes(pickle.dumps(vs))
        meta.append({"name": name[0] if name else SYNTH[a.part][k][0], "lang": vs[0].lines[0][0], "seconds": round(len(ys[0]) / C.SR, 2)})
    (root / "scenes.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(a.part, len(meta), "장면", round(sum(m["seconds"] for m in meta)), "초", [m["name"].split(" ")[0] for m in meta])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
