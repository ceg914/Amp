"""공개 데모 dcs take02가 맞지 않는 까닭 찾기 (v0.7.5.1, 명세 7장). 앱은 이 파일을 쓰지 않는다. 값은 dcs.md에 적었다.

    SONATLAS_VESPA_TRANSCRIBER_DIR=... SONATLAS_VESPA_HEAD_DIR=... python -I docs/eval_v0751/dcs.py <공식 vespa 저장소의 docs 폴더> [--others]

공식 저장소에 실린 파일만 읽는다: 혼합음, 참조 성부, 저자의 분리음, 저자의 분리에서 나온 F0(data.json).
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
NAME = "dcs_tp_quarteta_take02_sat"


def others(docs: str, net) -> None:
    """대조군: 나머지 데모에서 저자의 F0와 같은 높이가 우리 슬롯 어디엔가 있는 시간."""
    from amp.engine.harmony import vespa_model as VM

    print("\n| 데모 | 저자의 F0와 같은 높이가 있는 시간, 성부별 |\n|---|---|")
    for name, q in json.loads((Path(docs) / "data.json").read_text(encoding="utf-8")).items():
        x, sr = sf.read(Path(docs) / "audio" / name / "mixture.mp3", dtype="float32")
        o = VM.separate(net, x, sr)
        p, f = np.array(q["f0"], float), np.asarray(o["f0"], float)
        n = min(p.shape[1], f.shape[1])  # 두 쪽 모두 256표본 간격이고 0초에서 시작한다
        with np.errstate(divide="ignore", invalid="ignore"):
            same = (np.abs(1200 * np.log2(f[None, :, :n] / p[:, None, :n])) < 50).any(1)
        print(f"| {name} | {' / '.join(f'{(s & (g > 0)).sum() / max((g > 0).sum(), 1):.0%}' for s, g in zip(same, p[:, :n]))} |")


def main(docs: str, control: bool = False) -> int:
    import torch

    from amp.devtools import voice_sep_score as SC
    from amp.engine.harmony import vespa_model as VM

    torch.set_num_threads(2)
    d = Path(docs) / "audio" / NAME
    site = json.loads((Path(docs) / "data.json").read_text(encoding="utf-8"))[NAME]
    read = lambda n: sf.read(d / f"{n}.mp3", dtype="float32")  # noqa: E731
    x, sr = read("mixture")
    k = len(site["voices"])
    refs, pub = np.array([read(f"ref_v{i + 1}")[0] for i in range(k)]), np.array([read(f"vespa_v{i + 1}")[0] for i in range(k)])
    r = lambda v: [round(float(a), 1) for a in v]  # noqa: E731
    print("사이트의 SI-SDR", r(site["sisdr"]), "| 저자의 분리음을 우리 채점기로", r([SC.si_sdr(p, q) for p, q in zip(pub, refs)]), "| 표본", len(x), sr)
    print("혼합음과 참조 합의 SI-SDR", r([SC.si_sdr(x, refs.sum(0))]), "| 참조 → 혼합음 게인", r(np.linalg.lstsq(refs.T, x, rcond=None)[0]), "| 저자 분리음의 합과 혼합음", r([SC.si_sdr(pub.sum(0), x)]))
    net = VM.load(os.environ["SONATLAS_VESPA_TRANSCRIBER_DIR"], os.environ["SONATLAS_VESPA_HEAD_DIR"], "cpu")
    if control:
        others(docs, net)
        return 0
    pf = np.array(site["f0"], float)
    pt = np.arange(pf.shape[1]) * site["hop_s"]

    def run(name: str, y: np.ndarray, cut: int = 0) -> None:
        """cut: y의 앞에서 이만큼은 채점하지 않는다 (앞에 붙인 소리). 음수면 원래보다 이만큼 늦게 시작한 것이다."""
        o = VM.separate(net, y.astype(np.float32), sr)
        w, off = np.asarray(o["sources"], float)[:, max(cut, 0):], max(-cut, 0)
        n = min(w.shape[1], len(x) - off)
        m = np.array([[SC.si_sdr(e[:n], q[off: off + n]) for e in w] for q in refs])
        used, best = [], []
        for i in range(k):
            j = max((j for j in range(len(w)) if j not in used), key=lambda j: m[i, j])
            used.append(j)
            best.append(m[i, j])
        f = np.asarray(o["f0"], float)
        t = np.arange(f.shape[1]) * 256 / 44100 - (cut / sr if cut > 0 else 0) + off / sr
        hit = []
        for i in range(k):  # 저자의 성부 i와 같은 높이인 시간이 어느 슬롯에 얼마나 있는가
            p = np.interp(pt, pt, pf[i])
            on = p > 0
            q = np.array([np.where(np.interp(pt, t, np.nan_to_num(g), left=0, right=0) > 0, g[np.clip(np.searchsorted(t, pt), 0, len(t) - 1)], 0) for g in f])
            with np.errstate(divide="ignore", invalid="ignore"):
                s = (np.abs(1200 * np.log2(q / p)) < 50) & on
            hit.append(" ".join(f"{j + 1}번 {s[j].sum() / on.sum():.0%}" for j in np.argsort(-s.sum(1)) if s[j].sum() / on.sum() >= 0.05))
        print(f"| {name} | {r(best)} | {' / '.join(hit)} |")

    print("\n| 입력 | 참조 대비 SI-SDR (슬롯 고정) | 저자의 F0와 같은 높이인 시간 (Soprano / Alto / Tenor) |\n|---|---|---|")
    run("그대로", x)
    for g in (0.25, 0.5, 2.0):
        run(f"크기 {g}배", g * x)
    for s in (0.5, 1, 2, 3):
        run(f"{s}초 뒤에서 시작", x[int(s * sr):], -int(s * sr))
    for s in (1, 4, 8):
        run(f"앞에 무음 {s}초", np.r_[np.zeros(s * sr, np.float32), x], s * sr)
    run("앞에 같은 노래를 한 번 더", np.r_[x, x], len(x))
    run("참조 합 (MP3 혼합음 대신)", refs.sum(0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], *(a == "--others" for a in sys.argv[2:])))
