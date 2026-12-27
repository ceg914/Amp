"""길 A: 혼자 부른 소리를 기존 '메인 보컬' 가사 인식·정렬에 넣는다. 이전 판과 결과가 비트까지 같은지 본다 (단일 보컬 회귀).

    python docs/eval_v076/route_a.py run <소스 폴더> <작업 폴더> <장면/성부 …> --models <폴더> --out <파일> [--split final]
    python docs/eval_v076/route_a.py same <파일 1> <파일 2>

run은 <소스 폴더>의 amp를 쓴다. 이전 판의 소스를 주면 이전 판으로 돈다. 두 판을 같은 스레드 수(OMP_NUM_THREADS)로 돌려야 견줄 수 있다.
파형과 정답 줄은 run을 부르기 전에 evaluate.py build가 만든 것을 읽는다."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
import tempfile
import time
from pathlib import Path


def run(a) -> None:
    sys.path[:0] = [str(a.tree.resolve()), str(Path(__file__).resolve().parent)]
    import numpy as np
    import soundfile as sf

    import amp
    import cases as C  # noqa: F401 - 피클이 찾는다
    from amp.lyrics import engine as LE
    from amp.lyrics import ops
    from amp.lyrics.model import LyricsState

    assert Path(amp.__file__).resolve().is_relative_to(a.tree.resolve()), amp.__file__
    out = {}
    for name in a.voices:
        k, i = (int(x) for x in name.split("/"))
        v = pickle.loads((a.work / a.split / f"{k:02d}" / "voices.pkl").read_bytes())[i]  # noqa: S301 - build가 만든 파일이다
        langs = {x[0] for x in v.lines}
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "solo.wav"
            y = np.asarray(v.wave, np.float32)
            sf.write(wav, np.stack([y, y], 1), C.SR, subtype="FLOAT")  # 앱이 분리한 보컬처럼 두 채널
            req = LE.LyricsRequest(str(wav), hashlib.sha256(y.tobytes()).hexdigest()[:32], None, str(a.models / "whisper"), str(a.models / "lyrics_align"), "cpu", "turbo", langs.pop() if len(langs) == 1 else "auto")
            t = time.monotonic()
            rec, _ = LE.LyricsEngine().recognize(req)
            t1 = time.monotonic()
            st = ops.apply_text(LyricsState(), "\n".join(x[1] for x in v.lines))
            al = LE.LyricsEngine().align(req, st, duration=len(y) / C.SR)
        out[name] = {"segments": [{"text": s.text, "start": s.start, "end": s.end, "logprob": s.avg_logprob, "words": [[w.text, w.start, w.end, w.probability] for w in s.words]} for s in rec.segments],
                     "times": [[s.text, (x := al.state.alignment.timing(s.id)).start, x.end, x.confidence] for s in al.state.text.syllables],
                     "asr_s": round(t1 - t, 1), "align_s": round(time.monotonic() - t1, 1)}
        print(name, f"인식 {out[name]['asr_s']}초, 정렬 {out[name]['align_s']}초", " | ".join(s["text"] for s in out[name]["segments"]), flush=True)
    a.out.write_text(json.dumps({"version": amp.__version__, "voices": out}, ensure_ascii=False, indent=1), encoding="utf-8")


def same(a) -> int:
    x, y = (json.loads(p.read_text(encoding="utf-8")) for p in (a.tree, a.work))
    bad = 0
    for name in x["voices"]:
        p, q = x["voices"][name], y["voices"][name]
        eq = [p[k] == q[k] for k in ("segments", "times")]
        bad += not all(eq)
        print(name, "인식", "같음" if eq[0] else "다름", "· 정렬", "같음" if eq[1] else "다름", f"· 인식 {p['asr_s']} → {q['asr_s']}초")
    print(f"{x['version']} ↔ {y['version']}: 다른 것 {bad}/{len(x['voices'])}")
    return bad


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["run", "same"])
    p.add_argument("tree", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("voices", nargs="*")
    p.add_argument("--models", type=Path)
    p.add_argument("--split", default="final", choices=["dev", "final"])
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    return same(a) if a.step == "same" else run(a) or 0


if __name__ == "__main__":
    raise SystemExit(main())
