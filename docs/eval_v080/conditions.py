"""인식 조건을 하나씩만 바꿔 견준다 (v0.7.7). 같은 Whisper turbo를 한 번만 불러오고, 같은 소리의 같은 창은 인코더 출력을 다시 쓴다.

    python docs/eval_v080/conditions.py waves <작업> <폴더> --split dev vdev [--way C]     평가 장면의 성부 파형을 16kHz로 꺼낸다
    python docs/eval_v080/conditions.py run <폴더> --models <폴더> --cond base greedy …      조건마다 <폴더>/<조건>.json
    python docs/eval_v080/conditions.py show <폴더> [--cond …]                               기준과 짝지은 비교

조건을 바꾸지 않은 base는 앱의 기본값과 같은 코드(asr.transcribe)다. 정답은 채점에만 쓴다: 가사를 프롬프트로 넣지 않는다.
여기서는 초안 전체의 글자만 센다. 처음에 고르는 줄은 정렬 점수가 있어야 정해지므로 후보로 남은 조건만 evaluate.py로 다시 잰다."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE), str(HERE.parent / "eval_v076")]
SR = 16000


def level(y: np.ndarray, db: float) -> np.ndarray:
    """소리가 있는 곳의 음량을 맞춘다. 넘치면 봉우리를 0.99로 낮춘다."""
    from amp.lyrics.asr import frame_activity

    on = np.repeat(frame_activity(y), 320)
    if not on.any():
        return y
    z = y * 10 ** (db / 20) / max(1e-9, float(np.sqrt(np.mean(y[: len(on)][on] ** 2))))
    return (z / max(1.0, float(np.abs(z).max()) / 0.99)).astype(np.float32)


def quiet(y: np.ndarray, tail: float = 1.5) -> np.ndarray:
    """앞뒤에 조용한 여백을 붙인다. 시각은 부른 쪽이 되돌린다."""
    return np.pad(y, round(tail * SR)).astype(np.float32)


# 이름: (무엇을 바꿨나, 소리를 바꾸는 법, 옵션, 언어, 한도)
COND = {
    "base": ("앱의 기본값", None, {}, None, {}),
    "level-20": ("입력 레벨을 -20dBFS로", lambda y: level(y, -20.0), {}, None, {}),
    "level-30": ("입력 레벨을 -30dBFS로", lambda y: level(y, -30.0), {}, None, {}),
    "pad": ("앞뒤에 1.5초의 여백", quiet, {}, None, {}),
    "phrase": ("쉼에서 창을 나눔 (여백 0.5초)", None, {"phrase_windows": True}, None, {}),
    "phrase20": ("쉼에서 창을 나눔, 조용한 데를 더 버림 (-20dB)", None, {"phrase_windows": True, "phrase_floor_db": 20.0}, None, {}),
    "auto": ("언어를 자동으로", None, {}, "auto", {}),
    "context": ("앞 창의 글을 다음 창에 넘김", None, {"condition_on_previous_text": True}, None, {}),
    "greedy": ("탐욕 디코딩 (빔 끔)", None, {"beam_size": None}, None, {}),
    "nohall": ("조용한 데의 말을 버리는 규칙을 끔", None, {"hallucination_silence_threshold": None}, None, {}),
    "nogap": ("빈 구간을 다시 듣지 않음", None, {"gap_fill": False}, None, {}),
    "nocut": ("되풀이를 일찍 끊지 않음", None, {}, None, {"cut_loops": False}),
    "retry5": ("다시 디코딩 5번", None, {}, None, {"retries": 5}),
    "retry0": ("다시 디코딩하지 않음", None, {}, None, {"retries": 0}),
    "noslow": ("1초씩만 나아가는 창을 건너뛰지 않음", None, {}, None, {"slow_steps": 0}),
    "encode2": ("단어 시각을 잴 때 인코더를 따로", None, {}, None, {"one_encode": False}),
    "nojoin": ("빈 구간을 모으지 않음", None, {}, None, {"join_gaps": False}),
    "retry3": ("다시 디코딩 3번", None, {}, None, {"retries": 3}),
    "retry4": ("다시 디코딩 4번", None, {}, None, {"retries": 4}),
    "old076": ("v0.7.6의 한도", None, {}, None, {"retries": 5, "slow_steps": 0, "window_s": 1800.0, "total_s": 7200.0, "cut_loops": False, "one_encode": False, "join_gaps": False}),
}


def waves(a) -> None:
    import cases8
    from evaluate import NEW as E
    from amp.engine.worker import _vocals_16k
    from amp.project import separation_store as SS

    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    import tempfile

    from amp.engine.harmony import voice_input as VI
    from amp.engine.harmony import voice_lyrics as VLY
    from amp.project import separation_fix as SF
    from dataclasses import replace

    O = E.OLD  # noqa: E741
    for split in a.split:
        E.names(a.work, split)
        for k in range(len(cases8.SCENES[split])):
            d = O.folder(a.work, split, k)
            if not (d / "voices.pkl").exists():
                continue
            vs = O._voices(d)
            end = len(vs[0].wave) / cases8.SR
            region = O.region_of(vs, end)
            todo = {} if split[0] != "v" and "T" not in (a.way or "T") else {"T": (O.truth_store(d, vs, cases8.SR), {i: f"voice_{i}" for i in range(len(vs))}, VI.S0)}
            if split[0] != "v":
                s0 = SS.listing(d / "harmony")[0]
                m0, _c = O.slot_map(s0, vs)
                todo["C"] = (s0, m0, VI.S0)
                if SF.exists(s0):
                    todo["D"] = (SF.load(s0), m0, VI.L1)
            for way, (s, m, w) in todo.items():
                if split[0] != "v" and a.way and way not in a.way:
                    continue
                for i, v in enumerate(vs):
                    inp = replace(VI.resolve(region, f"voice_{i}", s, {"voices": m, "auto": False}, wave=w), confirmed=True)
                    with tempfile.TemporaryDirectory() as t:
                        y = _vocals_16k(str(VLY._wide(inp).write(Path(t))))  # noqa: SLF001
                    name = f"{split}_{k:02d}_{way}{i}"
                    np.save(a.out / f"{name}.npy", y)
                    langs = {x[0] for x in v.lines}
                    rows.append({"name": name, "split": split, "way": "V" if split[0] == "v" else way, "lang": langs.pop() if len(langs) == 1 else "auto", "lines": v.lines, "seconds": round(len(y) / SR, 2)})
            if "M" in (a.way or ()) and split[0] != "v":  # 나누지 않은 소리 (길 A의 자리)
                y = _vocals_16k(str(d / "in.wav"))
                name = f"{split}_{k:02d}_M"
                np.save(a.out / f"{name}.npy", y)
                langs = {x[0] for v in vs for x in v.lines}
                rows.append({"name": name, "split": split, "way": "나누지 않음", "lang": langs.pop() if len(langs) == 1 else "auto", "lines": [x for v in vs for x in v.lines], "seconds": round(len(y) / SR, 2)})
    old = json.loads((a.out / "waves.json").read_text(encoding="utf-8")) if (a.out / "waves.json").exists() else []
    keep = {r["name"]: r for r in old} | {r["name"]: r for r in rows}
    (a.out / "waves.json").write_text(json.dumps(list(keep.values()), ensure_ascii=False), encoding="utf-8")
    print(len(keep), "파형", round(sum(r["seconds"] for r in keep.values())), "초")


class Bench:
    """모델 하나를 여러 조건이 함께 쓴다. asr이 모델에 끼운 것은 부를 때마다 걷어 낸다."""

    def __init__(self, models: Path, threads: int) -> None:
        import torch
        from amp.engine.threads import Share
        from amp.lyrics import asr

        torch.set_num_threads(threads)
        self.share = Share().__enter__()  # 앱의 작업 프로세스와 함께 돌면 스레드를 나눈다. 등록하지 않으면 상대는 혼자인 줄 알고 코어를 다 쓴다
        self.asr, self.torch, self.root = asr, torch, str(models / "whisper")
        self.model = asr.load_model("turbo", "cpu", self.root, allow_download=False)
        self.forward, self.cache, self.hits = self.model.encoder.forward, {}, 0
        asr.load_model = lambda *_a, **_k: self.fresh()

    def fresh(self):
        self.model.__dict__.pop("decode", None)
        self.model.encoder.forward = self.encode
        return self.model

    def encode(self, x):
        from whisper.model import MultiHeadAttention as Attention

        key = (getattr(Attention, "use_sdpa", None), hashlib.sha1(x.numpy().tobytes()).digest())
        if key not in self.cache:
            if len(self.cache) > 260:  # 창 하나에 7.7MB
                self.cache.pop(next(iter(self.cache)))
            self.cache[key] = self.forward(x)
        else:
            self.hits += 1
        return self.cache[key]

    def __call__(self, y: np.ndarray, lang: str, options: dict, budget: dict) -> dict:
        from amp.lyrics import budget as BG

        t = time.monotonic()
        # 시간 한도에 걸리면 함께 돌린 작업의 수에 따라 결과가 달라진다. 조건을 견줄 때는 끈다
        r = self.asr.transcribe(y, model_name="turbo", language=lang, device="cpu", download_root=self.root, report=lambda *_a: None, options=options or None, allow_download=False,
                                budget=BG.Budget(**{"window_s": 1800.0, "total_s": 7200.0, **budget}), limit=None)
        st = r["stats"]
        return {"language": r["language"], "segments": [{"start": s["start"], "end": s["end"], "text": s["text"], "words": [[w["text"], w["start"], w["end"], w["probability"]] for w in s["words"]]} for s in r["segments"]],
                "decodes": st["decode_calls"], "encoders": st.get("encoder_calls"), "seconds": round(time.monotonic() - t, 1), "retries": st["budget"]["retries_done"], "skips": len(st["budget"]["skips"])}


def run(a) -> None:
    rows = json.loads((a.work / "waves.json").read_text(encoding="utf-8"))
    rows = [r for r in rows if (not a.split or r["split"] in a.split) and (not a.way or r["way"] in a.way) and (not a.lang or r["lang"] in a.lang)]
    bench = Bench(a.models, a.threads)
    for r in rows:  # 파형마다 모든 조건: 인코더 출력을 다시 쓰기 좋다
        y = None
        for c in a.cond:
            _what, change, options, lang, budget = COND[c]
            f = a.work / c / f"{r['name']}.json"
            if f.exists():
                continue
            y = np.load(a.work / f"{r['name']}.npy") if y is None else y
            got = bench(change(y) if change else y, lang or r["lang"], options, budget)
            if c == "pad":
                for s in got["segments"]:
                    s["start"], s["end"] = s["start"] - 1.5, s["end"] - 1.5
                    s["words"] = [[w, x - 1.5, z - 1.5, p] for w, x, z, p in s["words"]]
            f.parent.mkdir(exist_ok=True)
            f.write_text(json.dumps(got, ensure_ascii=False), encoding="utf-8")
        print(r["name"], bench.hits, flush=True)


def words(got: dict) -> list[tuple[str, float, float]]:
    from amp.engine.harmony.voice_lyrics import clean_words

    segs, _d = clean_words([{**s, "words": [{"text": w, "start": x, "end": z, "probability": p} for w, x, z, p in s["words"]]} for s in got["segments"]])
    return [(w["text"].strip(), w["start"], w["end"]) for s in segs for w in s["words"]] + [(s["text"], s["start"], s["end"]) for s in segs if not s["words"]]


def count(a, cond: str) -> dict:
    """{(길, 언어): {줄: [바뀜, 빠짐, 더함, 전체]}, ...}와 가사 없는 자리의 말."""
    import score8
    from score import near

    from amp.devtools import voice_lyrics_scores as S
    from amp.lyrics import pronunciation as PR

    PR.enable_kanji()
    out, loose, secs, n = {}, {}, 0.0, 0
    said: dict[str, str] = {}
    import cases8

    for table in cases8.LINES.values():
        for group in table.values():
            said |= {t: "".join(p[1] for p in parts) for _l, t, parts in group}
    for r in json.loads((a.work / "waves.json").read_text(encoding="utf-8")):
        f = a.work / cond / f"{r['name']}.json"
        if not f.exists() or a.split and r["split"] not in a.split or a.lang and r["lang"] not in a.lang:
            continue
        got = json.loads(f.read_text(encoding="utf-8"))
        secs, n = secs + got["seconds"], n + 1
        lines = r["lines"]
        texts: dict[int, list] = {q: [] for q in range(len(lines))}
        for t, x, z in words(got):
            q, gap = near(lines, (x + z) / 2) if lines else (None, 1e9)
            if q is not None:
                texts[q].append(t)
            if gap > score8.EDGE:
                loose[r["way"]] = loose.get(r["way"], 0) + 1
        for q, (lang, text, _x, _z) in enumerate(lines):
            hyp = ("" if lang == "ja" else " ").join(texts[q])
            rate = S.text_rates(lang, text, hyp, said.get(text) or (score8._reading(text) if lang == "ja" else ""), score8._reading(hyp) if lang == "ja" else "")[score8.MAIN[lang]]  # noqa: SLF001
            out.setdefault((r["way"], lang), {})[r["name"], q] = [rate.sub, rate.gone, rate.extra, rate.total]
    return {"rows": out, "loose": loose, "seconds": secs, "voices": n}


def show(a) -> None:
    import score8

    base = count(a, "base")
    rows, keep = [], []
    for c in a.cond or [c for c in COND if (a.work / c).is_dir()]:
        o = count(a, c)
        for key in sorted(base["rows"]):
            x, y = base["rows"][key], o["rows"].get(key, {})
            ks = sorted(set(x) & set(y))
            if not ks:
                continue
            e, f, n = (np.array([g(k) for k in ks]) for g in (lambda k: sum(x[k][:3]), lambda k: sum(y[k][:3]), lambda k: x[k][3]))
            rng = np.random.default_rng(80)
            pick = rng.integers(0, len(ks), (10000, len(ks)))
            d = (f[pick].sum(1) - e[pick].sum(1)) / n[pick].sum(1)
            lo, hi = np.percentile(d, [2.5, 97.5]) * 100
            s = np.sum([y[k] for k in ks], 0)
            keep.append({"split": a.split, "cond": c, "way": key[0], "lang": key[1], "lines": len(ks), "base_errors": int(e.sum()), "errors": int(f.sum()), "total": int(n.sum()), "sub_del_ins": s[:3].tolist(), "interval_pp": [round(float(lo), 1), round(float(hi), 1)],
                         "words_where_no_lyrics": [base["loose"].get(key[0], 0), o["loose"].get(key[0], 0)]})
            rows.append([c, key[0], key[1], len(ks), f"{e.sum()} → {f.sum()} / {n.sum()}", f"{100 * (f.sum() - e.sum()) / max(1, e.sum()):+.1f}%", f"{lo:+.1f} ~ {hi:+.1f}%p", f"{s[0]}·{s[1]}·{s[2]}", f"{base['loose'].get(key[0], 0)} → {o['loose'].get(key[0], 0)}"])
    print(score8.table(["조건", "길", "언어", "줄", "틀린 수 (기준 → 조건 / 전체)", "변화", "95% 구간", "바뀜·빠짐·더함", "가사 없는 자리의 말"], rows))
    if a.out:  # 자료마다 따로 부르고 같은 파일에 모은다
        old = [r for r in json.loads(a.out.read_text(encoding="utf-8")) if r["split"] != a.split or r["lang"] not in (a.lang or [r["lang"]])] if a.out.exists() else []
        a.out.write_text(json.dumps(old + keep, ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["waves", "run", "show"])
    p.add_argument("work", type=Path)
    p.add_argument("out", type=Path, nargs="?")
    p.add_argument("--split", nargs="*")
    p.add_argument("--way", nargs="*")
    p.add_argument("--lang", nargs="*", help="이 언어로만 부른 성부")
    p.add_argument("--models", type=Path)
    p.add_argument("--cond", nargs="*")
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    {"waves": waves, "run": run, "show": show}[a.step](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
