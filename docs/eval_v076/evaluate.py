"""성부 가사의 평가 (v0.7.6, 명세 8장). 실제 VESPA·Whisper·MMS_FA 가중치를 이 컴퓨터의 CPU로 돌린다. 음원은 cases.py의 합성 노래다.

    python docs/eval_v076/evaluate.py build <작업 폴더> --split dev [--scene 0 1]     음원과 정답
    python docs/eval_v076/evaluate.py separate <작업 폴더> --split dev               VESPA 분리와 경계 보정
    python docs/eval_v076/evaluate.py run <작업 폴더> --split dev --models <폴더>     인식·정렬
    python docs/eval_v076/evaluate.py score <작업 폴더> --split dev --out <파일>       채점

길: A 혼자 부른 합성 원음 → 기존 메인 보컬 인식(단일 보컬 회귀), T 성부마다의 합성 원음(분리하지 않은 상한), C VESPA S0, D 경계 보정본 L1, E 정답 가사를 주고 시간만 맞춘 것.
B(실제 개별 성부 녹음)는 자료가 없어 돌리지 않는다. T는 합성음이므로 B가 아니다.
슬롯과 성부의 짝은 합성 원음과의 상관으로 정한다 (평가용. 앱에서는 사용자가 듣고 고른다).
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]


def folder(work: Path, split: str, k: int) -> Path:
    return work / split / f"{k:02d}"


def pick(a) -> list[int]:
    import cases as C

    n = len(C.SCENES[a.split])
    return a.scene if a.scene else list(range(n))


def build(a) -> None:
    import cases as C
    import soundfile as sf

    for k in pick(a):
        d = folder(a.work, a.split, k)
        d.mkdir(parents=True, exist_ok=True)
        vs, mix = C.scene(a.split, k)
        sf.write(d / "in.wav", np.stack([mix, mix], 1).astype(np.float32), C.SR, subtype="FLOAT")
        (d / "voices.pkl").write_bytes(pickle.dumps(vs))
        print(k, C.SCENES[a.split][k][0], f"{len(mix) / C.SR:.1f}초", f"성부 {len(vs)}", flush=True)


def _voices(d: Path):
    import cases  # noqa: F401 - 피클이 찾는다

    return pickle.loads((d / "voices.pkl").read_bytes())  # noqa: S301 - build가 방금 쓴 파일이다


def separate(a) -> None:
    from amp.devtools.m0tet_check import _input
    from amp.engine.harmony import repair as RP
    from amp.engine.harmony import separate as SP
    from amp.engine.worker_client import run_worker

    import cases as C

    for k in pick(a):
        d = folder(a.work, a.split, k)
        n = len(_voices(d)[0].wave) / C.SR
        t = time.monotonic()
        s = SP.run_separation(_input(d / "in.wav", n, f"{k:02x}"), 0.0, n, d / "harmony", run_worker, os.environ["SONATLAS_VESPA_TRANSCRIBER_DIR"], os.environ["SONATLAS_VESPA_HEAD_DIR"], "cpu")
        fix = "" if RP.can(s) else RP.run(s).text()
        print(k, f"{time.monotonic() - t:.0f}초", [x["slot"] + 1 for x in s.slots if x["sounding"]], fix, flush=True)


def region_of(vs, end: float):
    """정답 음표를 가진 구간. 연결의 채점이 채보 오류와 섞이지 않게 한다."""
    from amp.core.model import Note
    from amp.engine.harmony import state as ST

    out = []
    for i, v in enumerate(vs):
        notes = tuple(Note(f"v{i}s{q}n{j}", a, b, m) for q, s in enumerate(v.sounds) for j, (a, b, m) in enumerate(s.midi))
        out.append(ST.Voice(f"voice_{i}", f"성부 {i + 1}", notes=notes))
    return ST.HarmonyRegion("region_001", "평가", 0.0, end, tuple(out))


def slot_map(s, vs) -> dict[int, str]:
    import itertools

    ys = [s.read(i) for i in range(len(s.slots))]
    n = min(len(ys[0]), len(vs[0].wave))
    score = np.array([[abs(float(np.dot(y[:n], v.wave[:n]))) / (np.linalg.norm(y[:n]) * np.linalg.norm(v.wave[:n]) + 1e-12) for v in vs] for y in ys])
    best = max(itertools.permutations(range(len(ys)), len(vs)), key=lambda p: sum(score[x, i] for i, x in enumerate(p)))
    return {x: f"voice_{i}" for i, x in enumerate(best)}, [round(float(score[x, i]), 3) for i, x in enumerate(best)]


def truth_store(d: Path, vs, sr: int):
    """합성 원음을 슬롯에 담은 보관본. 앱과 같은 길(VoiceInput)로 읽는다."""
    from amp.project import separation_store as SS
    from tests.separation_fixture import make

    root = d / "truth"
    old = SS.listing(root) if root.exists() else []
    if old:
        return old[0]
    y = np.zeros((5, len(vs[0].wave)), np.float32)
    for i, v in enumerate(vs):
        y[i] = v.wave
    import pyworld as pw

    rows = []
    for i, v in enumerate(vs):
        f0, t = pw.harvest(v.wave[::2].astype(float), sr // 2, f0_floor=60, f0_ceil=600, frame_period=10.0)
        spans = []
        for q in np.flatnonzero(f0 > 0):
            if spans and abs(t[q] - spans[-1][1]) < 0.011 and abs(np.log2(f0[q] / spans[-1][2])) < 0.03:
                spans[-1][1] = t[q] + 0.01
            else:
                spans.append([t[q], t[q] + 0.01, f0[q]])
        rows.append((i, [tuple(x) for x in spans]))
    return make(root, y, sr, rows=rows, sounding=range(len(vs)))


def run(a) -> None:
    import contextlib
    import io

    import cases as C
    from amp.engine.harmony import voice_input as VI
    from amp.engine.harmony import voice_lyrics as VLY
    from amp.lyrics import draft as DR
    from amp.lyrics import engine as LE
    from amp.lyrics import guard as GD
    from amp.lyrics import pronunciation as PR
    from amp.lyrics.model import LyricsState
    from amp.lyrics.pronunciation import english
    from amp.project import separation_fix as SF
    from amp.project import separation_store as SS

    PR.enable_kanji()
    if english.find_installed():
        PR.enable_english(english.find_installed())
    eng = LE.LyricsEngine()  # 앱과 같은 작업 프로세스
    for k in pick(a):
        d = folder(a.work, a.split, k)
        vs = _voices(d)
        end = len(vs[0].wave) / C.SR
        s0 = SS.listing(d / "harmony")[0]
        m0, corr = slot_map(s0, vs)
        ways = {"T": (truth_store(d, vs, C.SR), {i: f"voice_{i}" for i in range(len(vs))}, VI.S0), "C": (s0, m0, VI.S0)}
        if SF.exists(s0):
            ways["D"] = (SF.load(s0), m0, VI.L1)
        region = region_of(vs, end)
        out = {"map": {str(x): v for x, v in m0.items()}, "corr": corr, "drafts": {}}
        for way, (s, m, wave) in ways.items():
            if a.way and way not in a.way:
                continue
            for i, v in enumerate(vs):
                langs = {x[0] for x in v.lines}
                opt = VLY.Options(str(a.models / "whisper"), str(a.models / "lyrics_align"), str(d / "cache"), language=langs.pop() if len(langs) == 1 else "auto", model="turbo", device="cpu")
                inp = VI.resolve(region, f"voice_{i}", s, {"voices": m, "auto": False}, wave=wave)
                if inp.hold:  # 앱에서는 사용자가 듣고 확인한다. 여기서는 정답 파형과의 상관(corr)으로 짝을 확인했다
                    out.setdefault("held", {})[f"{way}{i}"] = list(inp.doubts)
                    inp = replace(inp, confirmed=True)
                t = time.monotonic()
                with contextlib.redirect_stdout(io.StringIO()):
                    asr = VLY.recognize(inp, region.voices[i], region, opt, engine=eng)
                t1 = time.monotonic()
                got = {"asr": DR.to_dict(asr), "asr_s": round(t1 - t, 1)}
                if v.lines:
                    st = PR.sync(GD.set_text(LyricsState(), "\n".join(x[1] for x in v.lines)))
                    r = region.with_voice(replace(region.voices[i], lyrics=st))
                    with contextlib.redirect_stdout(io.StringIO()):
                        al = VLY.align(inp, r.voices[i], r, opt, engine=eng)
                    got |= {"align": DR.to_dict(al), "align_s": round(time.monotonic() - t1, 1)}
                out["drafts"][f"{way}{i}"] = got
                print(k, way, i, f"{got['asr_s']}초", "|".join(x.text for x in asr.lyrics.text.lines), flush=True)
        (d / f"result{a.tag}.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["build", "separate", "run", "score"])
    p.add_argument("work", type=Path)
    p.add_argument("--split", default="dev", choices=["dev", "final"])
    p.add_argument("--scene", type=int, nargs="*")
    p.add_argument("--way", nargs="*")
    p.add_argument("--models", type=Path)
    p.add_argument("--tag", default="")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.step == "score":
        from score import score

        score(a)
    else:
        {"build": build, "separate": separate, "run": run}[a.step](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
