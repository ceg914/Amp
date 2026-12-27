"""v0.8.0의 새 자료를 v0.7.6의 평가 길(docs/eval_v076/evaluate.py)로 돌린다. 길의 뜻과 채점은 같고 자료만 다르다.

    python docs/eval_v080/evaluate.py build <작업> --split dev|final|vdev|vfinal|mdev|mfinal [--audio <실가창 폴더>] [--scene …]
    python docs/eval_v080/evaluate.py separate <작업> --split dev                 (V는 분리하지 않는다)
    python docs/eval_v080/evaluate.py run <작업> --split dev --models <폴더> [--way T C] [--budget 076|default] [--tag _x]
        [--recognizer qwen3-asr-0.6b --rec-path <모델 폴더> --rec-python <그 모델의 파이썬>]      다른 인식 모델 (앱과 같은 작업 프로세스)

dev/final = 합성(cases8.py), v… = 실가창 조각 하나, m… = 실가창 두 조각을 더한 것(함께 부른 녹음이 아니다)."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE), str(HERE.parent / "eval_v076")]
import cases8  # noqa: E402

_this = sys.modules[__name__]
sys.modules["cases"] = cases8  # v0.7.6의 코드가 이 이름으로 자료를 찾는다
import evaluate as _me  # noqa: E402,F401 - 이 파일이 먼저 잡히면 아래에서 바꾼다

if not hasattr(_me, "region_of"):
    import importlib.util

    spec = importlib.util.spec_from_file_location("evaluate", HERE.parent / "eval_v076" / "evaluate.py")
    OLD = importlib.util.module_from_spec(spec)
    sys.modules["evaluate"] = OLD
    spec.loader.exec_module(OLD)
else:
    OLD = _me
OLD.NEW = _this  # 다른 도구가 `import evaluate` 하면 v0.7.6의 것이 잡힌다. 이 파일의 것은 evaluate.NEW로 부른다


def names(work: Path, split: str) -> None:
    """실가창 장면의 이름을 자료 표에 넣는다. 가사는 넣지 않는다."""
    f = work / split / "scenes.json"
    if split[0] in "vmx" and f.exists():
        cases8.SCENES[split] = [(x["name"], None, None) for x in json.loads(f.read_text(encoding="utf-8"))]
        cases8.LINES.setdefault(split, {})


def build(a) -> None:
    if a.split in ("dev", "final"):
        return OLD.build(a)
    import numpy as np
    import real_scene as R
    import soundfile as sf

    part = "dev" if a.split.endswith("dev") else "final"
    rows = R.listing(a.audio, part)
    groups = [(i,) for i in range(len(rows))] if a.split[0] == "v" else R.pairs(rows)
    meta = []
    for k, g in enumerate(groups):
        vs = [R.voice(a.audio / part / f"{rows[i]['id']}.wav", a.audio / part / f"{rows[i]['id']}.json", rows[i]["lang"]) for i in g]
        n = max(len(v.wave) for v in vs)
        for v in vs:
            v.wave = np.pad(v.wave, (0, n - len(v.wave)))
        d = OLD.folder(a.work, a.split, k)
        d.mkdir(parents=True, exist_ok=True)
        mix = sum(v.wave for v in vs)
        sf.write(d / "in.wav", np.stack([mix, mix], 1).astype(np.float32), cases8.SR, subtype="FLOAT")
        (d / "voices.pkl").write_bytes(pickle.dumps(vs))
        meta.append({"name": "+".join(rows[i]["id"] for i in g), "lang": rows[g[0]]["lang"], "who": [rows[i]["who"] for i in g], "clips": [rows[i] for i in g], "seconds": round(n / cases8.SR, 2)})
    (a.work / a.split / "scenes.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(a.split, len(meta), "장면", round(sum(m["seconds"] for m in meta)), "초", {q: sum(m["lang"] == q for m in meta) for q in ("ko", "ja", "en")})


def run(a) -> None:
    from amp.engine.harmony import voice_lyrics as VLY
    from amp.lyrics import budget as BG

    more = {"budget": BG.LIKE_076} if a.budget == "076" else {}
    judged = VLY.risky
    VLY.risky = lambda state, got, inp, ev, notes=(): judged(state, got, inp, ev)  # 이 평가의 음표는 정답에서 왔다. 위험 판정에 넣으면 정답을 본 것이 된다
    if a.recognizer:
        from amp.lyrics import recognizers as RC

        c = RC.Choice(a.recognizer, str(a.rec_path), a.rec_python)
        st = RC.check(c)
        if not st.ok:
            raise SystemExit(f"{a.recognizer}: {st.why}")
        more["recognizer"] = c
    if more:
        old = VLY.Options.__init__
        VLY.Options.__init__ = lambda self, *x, **k: old(self, *x, **{**more, **k})
    if a.split[0] in "vx":  # 분리하지 않은 혼자 부른 소리: T의 자리에서만 돈다
        a.way = ["T"]
        real = OLD.slot_map
        from amp.project import separation_store as SS

        listing = SS.listing
        SS.listing = lambda p, *r, **k: listing(p, *r, **k) if "truth" in str(p) else [None]
        OLD.slot_map = lambda s, vs: ({}, []) if s is None else real(s, vs)
        from amp.project import separation_fix as SF

        had = SF.exists
        SF.exists = lambda s: s is not None and had(s)
    OLD.run(a)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["build", "separate", "run"])
    p.add_argument("work", type=Path)
    p.add_argument("--split", default="dev", choices=["dev", "final", "vdev", "vfinal", "mdev", "mfinal", "xdev", "xfinal"])
    p.add_argument("--scene", type=int, nargs="*")
    p.add_argument("--way", nargs="*")
    p.add_argument("--models", type=Path)
    p.add_argument("--audio", type=Path)
    p.add_argument("--tag", default="")
    p.add_argument("--budget", default="default", choices=["076", "default"])
    p.add_argument("--recognizer", default="")
    p.add_argument("--rec-path", type=Path)
    p.add_argument("--rec-python", default="")
    return p


def main() -> int:
    a = parser().parse_args()
    if a.step != "build":
        names(a.work, a.split)
    {"build": build, "separate": lambda a: OLD.separate(a), "run": run}[a.step](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
