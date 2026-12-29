"""v0.8.5의 새 자료를 v0.8.0의 평가 길로 돌린다. 길의 뜻과 채점은 같고 자료만 다르다.

    python docs/eval_v085/evaluate.py build <작업> --split sdev|vndev|mndev|vjdev …      [--gts <GTSinger 폴더>] [--jam <JamendoLyrics 폴더>]
    python docs/eval_v085/evaluate.py separate <작업> --split mndev|sdev                VESPA로 나눈다 (V와 J는 나누지 않는다)
    python docs/eval_v085/evaluate.py run <작업> --split vndev --models <폴더> [--way T C] [--tag _x] [--budget 076|default]

나눔: sdev·sseal 합성(cases85.py), vndev·vnseal·vnsealj 실가창 조각 하나, mndev·mnseal 두 조각을 더한 것, xndev·xnseal mn의 섞은 소리를 나누지 않고 그대로 듣는 것, vjdev·vjseal 반주가 있는 영어 노래 90초에서 htdemucs로 뽑은 보컬.
이름이 seal로 끝나는 나눔은 코드를 고정한 커밋을 `--frozen <커밋>`으로 적어야 만든다. 그 커밋과 지금의 amp/가 다르면 멈춘다."""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np

os.environ["HF_HUB_OFFLINE"] = "1"  # demucs 4.1.0은 가중치가 이미 있어도 허깅페이스부터 찾는다. 평가 도중에는 아무것도 받지 않는다
HERE = Path(__file__).resolve().parent
OLDER = HERE.parent / "eval_v080"
sys.path[:0] = [str(HERE.parents[1]), str(OLDER), str(HERE.parent / "eval_v076")]
if str(HERE) in sys.path:  # evaluate라는 이름은 v0.7.6의 것이다. 이 폴더가 먼저 잡히지 않게 한다
    sys.path.remove(str(HERE))
sys.path.append(str(HERE))
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("evaluate_v080", OLDER / "evaluate.py")
E8 = importlib.util.module_from_spec(_spec)
sys.modules["evaluate_v080"] = E8
_spec.loader.exec_module(E8)
OLD, C8 = E8.OLD, E8.cases8

SPLITS = ("sdev", "sseal", "vndev", "vnseal", "vnsealj", "mndev", "mnseal", "xndev", "xnseal", "vjdev", "vjseal")
PUBLIC = ("dev", "final", "vdev", "vfinal", "mdev", "mfinal")  # v0.8.0까지의 자료. 다시 만들지 않고 돌리기만 한다
PAIRS = 6  # 언어마다 짝지은 장면의 수
CLIP_S = 90.0


def names(work: Path, split: str) -> None:
    f = work / split / "scenes.json"
    if f.exists():
        C8.SCENES[split] = [(x["name"], None, None) for x in json.loads(f.read_text(encoding="utf-8"))]
        C8.LINES.setdefault(split, {})


def frozen(a) -> str:
    """봉인 자료는 앱의 코드가 고정된 뒤에만 연다."""
    if "seal" not in a.split:
        return ""
    if not a.frozen:
        raise SystemExit("봉인 자료입니다. 코드를 고정한 커밋을 --frozen으로 적으세요.")
    root = HERE.parents[1]
    r = subprocess.run(["git", "-C", str(root), "diff", "--quiet", a.frozen, "--", "amp"], check=False)
    if r.returncode:
        raise SystemExit(f"{a.frozen}과 지금의 amp/가 다릅니다. 봉인 자료를 열지 않았습니다.")
    return a.frozen


def pairs(rows: list[dict]) -> list[tuple[int, int]]:
    """같은 언어, 다른 가수(없으면 다른 곡)의 두 조각. 자료의 순서대로 앞에서부터 짝짓는다. 곡 이름은 지문으로만 견준다."""
    out = []
    for lang in ("ko", "ja", "en"):
        k = [i for i, r in enumerate(rows) if r["lang"] == lang]
        got = 0
        while k and got < PAIRS:
            i = k.pop(0)
            j = next((x for x in k if rows[x]["who"] != rows[i]["who"]), None) or next((x for x in k if rows[x]["song"] != rows[i]["song"]), None)
            if j is None:
                continue
            k.remove(j)
            out.append((i, j))
            got += 1
    return out


def gts(folder: Path, part: str) -> list[dict]:
    import hashlib

    import real_scene as R

    keep = R.REST
    song = {x["id"]: hashlib.sha256(x["path"].split("/")[3].strip().lower().encode()).hexdigest()[:12] for v in json.loads((folder / "picked.json").read_text(encoding="utf-8")).values() for x in v}
    rows = R.listing(folder / "audio", part)
    assert keep
    return [{**r, "song": song[r["id"]]} for r in rows]


def jam(folder: Path, x: dict):
    """첫 줄 2초 앞에서 90초. 그 안에서 시작하고 끝난 줄만 정답으로 쓰고, 잘린 줄이 있으면 그 앞에서 소리도 끊는다."""
    import soundfile as sf
    from amp.engine.dsp.separation import separate

    d = folder / x["id"]
    words = [ln.strip() for ln in (d / "words.txt").read_text(encoding="utf-8").split("\n") if ln.strip()]
    times = [(float(r["word_start"]), float(r["word_end"])) for r in csv.DictReader((d / "words.csv").read_text(encoding="utf-8").splitlines())]
    lines = [(float(r["start_time"]), float(r["end_time"]), r["lyrics_line"]) for r in csv.DictReader((d / "lines.csv").read_text(encoding="utf-8").splitlines())]
    assert len(words) == len(times), (x["id"], len(words), len(times))
    zero = max(0.0, lines[0][0] - 2.0)
    stop = zero + CLIP_S
    cut = [a for a, b, _t in lines if a < stop < b]
    if cut:
        stop = min(cut) - 0.05
    y, sr = sf.read(d / "song.mp3", dtype="float32", always_2d=True)
    lo, hi = round(zero * sr), min(len(y), round(stop * sr))
    # 분리는 앞뒤 2초를 더 들려주고 잘라 낸다
    pad = 2 * sr
    v, _acc, _info = separate(y[max(0, lo - pad): hi + pad], sr, "htdemucs", "cpu")
    v = v[lo - max(0, lo - pad):][: hi - lo].mean(axis=1)
    out = C8.Voice()
    at = 0
    for a, b, _t in lines:
        ws = []
        while at < len(times) and times[at][0] < b - 1e-6 and (times[at][0] + times[at][1]) / 2 < b + 0.05:
            if times[at][0] >= a - 0.05:
                ws.append((words[at], *times[at]))
            at += 1
        if a < zero or b > stop or not ws:
            continue
        for w, s, e in ws:
            out.sounds.append(C8.Sound(w, len(out.lines), s - zero, e - zero, s - zero, e - zero, [(s - zero, e - zero, 60)]))
        out.lines.append(("en", " ".join(w for w, _s, _e in ws), ws[0][1] - zero, ws[-1][2] - zero))
    from math import gcd

    from scipy.signal import resample_poly

    g = gcd(sr, C8.SR)
    out.wave = resample_poly(v, C8.SR // g, sr // g)
    out.wave = 0.35 * out.wave / max(1e-6, np.abs(out.wave).max())
    return out


def build(a) -> None:
    import soundfile as sf

    mark, meta, root = frozen(a), [], a.work / a.split
    if a.split[0] == "s":
        import cases85 as C

        part = a.split[1:]
        n = len(C.SCENES[part])
        def make():
            for k in range(n):
                vs, mix = C.scene(part, k)
                yield vs, mix, {"name": C.SCENES[part][k][0], "lang": vs[0].lines[0][0]}
    elif a.split[:2] == "vj":
        rows = json.loads((a.jam / "picked.json").read_text(encoding="utf-8"))[a.split[2:]]

        def make():
            for x in rows:
                v = jam(a.jam, x)
                yield [v], v.wave, {"name": x["id"], "lang": "en", "who": [x["id"]], "songs": [x["id"]], "licence": x["licence"], "overlap": x["overlap"], "polyphonic": x["polyphonic"], "nonlexical": x["nonlexical"]}
    elif a.split[0] == "x":  # mn의 장면마다 두 성부의 가사는 그대로 두고 소리만 섞은 것으로 바꾼다
        base = a.work / ("m" + a.split[1:])
        rows = json.loads((base / "scenes.json").read_text(encoding="utf-8"))

        def make():
            for k, x in enumerate(rows):
                vs = pickle.loads((base / f"{k:02d}" / "voices.pkl").read_bytes())
                mix = sum(v.wave for v in vs)
                for v in vs:
                    v.wave = mix
                yield vs, mix, {q: x[q] for q in ("name", "lang", "who", "songs", "clips")}
    else:
        import real_scene as R

        part = a.split[2:]
        rows = gts(a.gts, part)
        groups = [(i,) for i in range(len(rows))] if a.split[0] == "v" else pairs(rows)

        def make():
            for g in groups:
                vs = [R.voice(a.gts / "audio" / part / f"{rows[i]['id']}.wav", a.gts / "audio" / part / f"{rows[i]['id']}.json", rows[i]["lang"]) for i in g]
                n = max(len(v.wave) for v in vs)
                for v in vs:
                    v.wave = np.pad(v.wave, (0, n - len(v.wave)))
                yield vs, sum(v.wave for v in vs), {"name": "+".join(rows[i]["id"] for i in g), "lang": rows[g[0]]["lang"], "who": [rows[i]["who"] for i in g], "songs": [rows[i]["song"] for i in g], "clips": [rows[i] for i in g]}
    for k, (vs, mix, info) in enumerate(make()):
        d = root / f"{k:02d}"
        d.mkdir(parents=True, exist_ok=True)
        sf.write(d / "in.wav", np.stack([mix, mix], 1).astype(np.float32), C8.SR, subtype="FLOAT")
        (d / "voices.pkl").write_bytes(pickle.dumps(vs))
        meta.append({**info, "seconds": round(len(mix) / C8.SR, 2), "voices": len(vs)})
        print(k, info["name"], meta[-1]["seconds"], [len(v.sounds) for v in vs], flush=True)
    if mark:
        (root / "FROZEN").write_text(mark, encoding="utf-8")
    (root / "scenes.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(a.split, len(meta), "장면", round(sum(m["seconds"] for m in meta)), "초", {q: sum(m["lang"] == q for m in meta) for q in ("ko", "ja", "en")})


def reuse(a) -> None:
    """받아쓰기를 건너뛴다. 같은 성부를 같은 조건으로 두 번 받아쓰지 않기 위한 것이고, 가져온 초안에는 그렇다고 적는다."""
    from dataclasses import replace

    from amp.engine.harmony import voice_input as VI
    from amp.engine.harmony import voice_lyrics as VLY
    from amp.lyrics import draft as DR

    real = VLY.recognize

    def recognize(inp, base, region, opt, **k):
        d = Path(opt.cache_root).parent
        way = "T" if "truth" in Path(inp.separation.folder).parts else "D" if inp.wave == VI.L1 else "C"
        name = f"{d.name}{way}{int(base.voice_id.split('_')[1])}"
        if a.asr == "none":
            return DR.new("asr", region_id=region.region_id, voice_id=base.voice_id, voice_name=base.name, start=inp.start, end=inp.end, input={}, axis={}, info={"skipped": True})
        if name in a.only:
            return real(inp, base, region, opt, **k)
        kept = DR.from_dict(json.loads((d / f"result{'' if a.asr == 'base' else a.asr}.json").read_text(encoding="utf-8"))["drafts"][name[2:]]["asr"])
        return replace(kept, info={**kept.info, "reused_from": a.asr})

    VLY.recognize = recognize


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["build", "separate", "run"])
    p.add_argument("work", type=Path)
    p.add_argument("--split", required=True, choices=SPLITS + PUBLIC)
    p.add_argument("--scene", type=int, nargs="*")
    p.add_argument("--way", nargs="*")
    p.add_argument("--models", type=Path)
    p.add_argument("--gts", type=Path)
    p.add_argument("--jam", type=Path)
    p.add_argument("--frozen", default="")
    p.add_argument("--tag", default="")
    p.add_argument("--budget", default="default", choices=["076", "default", "thin", "gap"], help="thin: 덜 들은 구간 다시 듣기(v0.8.1), gap: v0.8.0의 빈 곳 다시 듣기")
    p.add_argument("--recognizer", default="")
    p.add_argument("--rec-path", type=Path)
    p.add_argument("--rec-python", default="")
    p.add_argument("--asr", default="run", help="run: 받아쓴다. none: 정렬만 한다. <태그>: result<태그>.json의 받아쓰기를 그대로 쓰되 --only에 적은 성부만 다시 받아쓴다")
    p.add_argument("--only", nargs="*", default=[], help="다시 받아쓸 성부. 00C1은 0번 장면의 C, 두 번째 성부")
    p.add_argument("--quick", type=int, default=0, help="이만큼의 스레드로 이 프로세스 안에서 돌린다 (quick.py)")
    a = p.parse_args()
    if a.step == "build":
        if a.split in PUBLIC:
            raise SystemExit("공개 자료는 다시 만들지 않습니다.")
        build(a)
        return 0
    if "seal" in a.split and not (a.work / a.split / "FROZEN").exists():
        raise SystemExit("봉인 자료를 만든 기록이 없습니다.")
    if a.split in SPLITS or a.split[0] in "vm":
        names(a.work, a.split)
    if a.budget in ("thin", "gap"):
        from dataclasses import replace

        from amp.engine.harmony import voice_lyrics as VLY
        from amp.lyrics import budget as BG

        old = VLY.Options.__init__
        VLY.Options.__init__ = lambda self, *x, **k: old(self, *x, **{"budget": replace(BG.DEFAULT, thin=a.budget == "thin"), **k})
    if a.asr != "run" and a.step == "run":
        reuse(a)
    if a.quick and a.step == "run":
        from quick import Runner

        from amp.lyrics import engine as LE

        LE.run_worker = Runner(a.quick)
    {"separate": lambda a: OLD.separate(a), "run": E8.run}[a.step](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
