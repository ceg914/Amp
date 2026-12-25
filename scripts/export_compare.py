#!/usr/bin/env python3
"""두 버전의 내보내기 결과를 바이트로 견준다 (v0.7.4.3 명세 8.2절). 합성으로 만든 곡과 화음 구간만 쓴다.

    python scripts/export_compare.py --old 0.7.4.2소스폴더 [--jobs 4]

- 기존 비교 6,272건: 정리 끔과 기존 방식(Legacy)의 파일 3,184개와 저장 보고 3,088개
- 새 방식·겹친 입력 2,100건: 프리셋(guided), 보호 구간, 고친 음표끼리 겹친 곡
작성 함수의 출력을 견준다. 지금 버전이 저장 단계에서 막는 파일은 따로 센다 (내용이 같아도 저장되지 않는다).
날짜·프로그램 판·무작위 음절 id만 지우고 해시를 낸다. 구버전은 읽고 실행만 한다.
"""

from __future__ import annotations

import collections
import hashlib
import itertools
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

LEGACY = ("s0", "s1", "s2", "s3", "h0", "h1", "h2")
GUIDED = ("s0", "s1", "s2", "s3", "o0", "o1", "o2", "o3", "o4", "o5", "h0", "h1", "h2")
COUNT: collections.Counter = collections.Counter()

if len(sys.argv) > 1 and sys.argv[1] == "--dump":  # 하위 프로세스: PYTHONPATH로 고른 소스의 amp를 쓴다
    sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
    _R = random.Random(7)
    uuid.uuid4 = lambda: uuid.UUID(int=_R.getrandbits(128), version=4)
    import numpy as np

    from amp.core import protect as PT
    from amp.core.model import AnalysisResult, Note, PitchCurve, Project, Score
    from amp.core.tempo import TempoMap, TempoPoint
    from amp.engine.harmony import state as ST
    from amp.engine.harmony.analysis import AutoVoice, HarmonySettings, NoteInfo, RegionResult
    from amp.export import files as FF
    from amp.export import formats as F
    from amp.export import harmony_export as X
    from amp.export import presets as P
    from amp.export import single as S
    from amp.export import ufdata, ustx
    from amp.export.common import ExportOptions
    from amp.export.synth_prep import SynthPrep
    from amp.lyrics import ops
    from amp.lyrics.model import LyricsState, NoteLink


def norm(b):
    if b[:4] in (b"MThd", b"RIFF"): return b
    t = b.decode("utf-8-sig", "replace")
    t = re.sub(r'"(created|app_version|exported|exported_at|date)": "[^"]*"', r'"\1": ""', t)
    t = re.sub(r"<encoding-date>[^<]*", "<encoding-date>", t)
    t = re.sub(r"SONATLAS (v?\d[\w.]*)", "SONATLAS X", t)
    t = re.sub(r'"version": "0\.\d+[^"]*"', '"version": ""', t)
    return t.encode()
h = lambda b: hashlib.sha256(norm(b)).hexdigest()[:20]

def notes_of(r, n, t=0.4):
    ns = []
    for i in range(n):
        d = float(r.choice([.05, .15, .3, .6, .9])); ns.append(Note(f"n{i}", round(t, 3), round(t + d, 3), int(r.integers(55, 75)) if i % 4 else (ns[-1].pitch if ns else 60)))
        t += d + float(r.choice([0, 0, .06, .2, .5]))
    return ns, t

def curve_of(ns, n, g0=0):
    f = np.full(n, np.nan, np.float32)
    for x in ns:
        a, b = int(x.start * 100) - g0, int(x.end * 100) - g0
        k = np.arange(b - a); f[a:b] = 440 * 2 ** ((x.pitch - 69 + .5 * np.sin(k / 100 * 2 * np.pi * 5.6)) / 12)
    return f

def link(ns, r):
    text, times, links, sc = [], [], [], [n for n in ns if n.end - n.start > .1]
    syl = "가나다라마바사아자차카타파하"; i = 0
    while i < len(sc) - 1:
        n = sc[i]; kind = int(r.integers(0, 5))
        if kind == 0:
            m = (n.start + n.end) / 2 + .02
            text += [syl[len(text) % 14], syl[(len(text) + 1) % 14]]; times += [(n.start, m), (m, n.end)]; links += [[n.id], [n.id]]; i += 1
        elif kind == 1:
            text.append(syl[len(text) % 14]); times.append((n.start, sc[i + 1].end)); links.append([n.id, sc[i + 1].id]); i += 2
        else:
            text.append(syl[len(text) % 14]); times.append((n.start, n.end)); links.append([n.id] if kind != 4 or i % 3 else []); i += 1
    st = ops.apply_text(LyricsState(), " ".join(text)); ids = [s.id for s in st.text.syllables]
    st = ops.set_times(st, dict(zip(ids, times)), source="model")
    return replace(st, alignment=st.alignment.with_links({a: [NoteLink(x, .9, "user", True) for x in b] for a, b in zip(ids, links)}))

def song(k):
    r = np.random.default_rng(k); ns, t = notes_of(r, 50); f = curve_of(ns, int(t * 100) + 50)
    tempo = TempoMap((TempoPoint(.15, 103.), TempoPoint(8.2, 131.5)), beats_per_bar=3 if k == 2 else 4)
    an = AnalysisResult(duration=t + 1, tempo=tempo, notes=tuple(ns), pitch_curve=PitchCurve(0., 100., f, np.where(np.isfinite(f), .9, 0)), created_at="2026-01-01")
    p = Project(analysis=an, score=Score.from_analysis(an))
    for i in (3, 11, 24):  # 사용자가 고친 음표
        n = p.score.get(f"n{i}"); p.score.replace_notes([n.id], [replace(n, end=round(n.end + .013, 3))])
    p.score.replace_notes([], [Note("u1", ns[-1].end + .1, ns[-1].end + .5, 66)])
    p.lyrics = link(list(p.score.notes()), r)
    return p

def region(k):
    r = np.random.default_rng(100 + k); g0 = 1000; vs = []; end = 0
    for j in range(3):
        ns, t = notes_of(r, 14, 10.2 + .1 * j); ns = [replace(n, id=f"v{j}{n.id}", pitch=n.pitch + 5 - 5 * j) for n in ns]; end = max(end, t); vs.append(ns)
    T = int(end * 100) - g0 + 60; out = []
    for j, ns in enumerate(vs):
        f = curve_of(ns, T, g0)
        out.append(AutoVoice(f"a{j}", f"Voice {j+1:02d}", f, np.where(np.isfinite(f), .7, 0).astype(np.float32), np.zeros(T, np.uint8), tuple(ns), {n.id: NoteInfo(.7, ()) for n in ns}))
    res = RegionResult("r1", 10., 10 + T / 100, g0, tuple(out), (), HarmonySettings(), {"model": {"id": "harmonic_v2", "name": "t", "version": "1"}})
    reg = ST.region_from_result("region_001", res)
    v = list(reg.voices)
    n0 = v[0].notes[2]
    v[0] = replace(v[0], notes=tuple(replace(n, end=n.end + .013) if n.id == n0.id else n for n in v[0].notes))
    v = [replace(x, lyrics=link(list(x.notes), r)) if i < 2 else x for i, x in enumerate(v)]
    return replace(reg, voices=tuple(v)), TempoMap((TempoPoint(.15, 103.), TempoPoint(12.2, 131.5))), 10 + T / 100 + 3


rec = lambda f: [h(f.data), f.report.notes, f.report.lyrics, list(f.report.warnings), [t.notes for t in f.tracks], [d.conflicts for d in f.diffs]]
def spans(p, r, ends):
    return tuple(PT.new_span(e - .02, e + .1) for e in ends)
def presets(kind):
    for q in P.builtins(kind):
        s = q.apply(P.program_default(kind)); yield q.id, s.synth if s.prep else None
        if s.prep and s.synth.guided:
            yield q.id + "+grid", replace(s.synth, grid_beats=.25)
            yield q.id + "+flex", replace(s.synth, edit_level="flexible")
            yield q.id + "+splitedit", replace(s.synth, split_edited=True, protect_breath=True)
def overlap(k):
    r = np.random.default_rng(900 + k); ns = []; t = .5
    for i in range(40):
        d = float(r.choice([.1, .3, .6])); ns.append(Note(f"n{i}", round(t, 3), round(t + d, 3), int(r.choice([60, 60, 62, 64]))))
        t += float(r.choice([0, d * .5, d, d + .1])) if i % 7 else d
    f = curve_of(ns, int(t * 100) + 150); tempo = TempoMap.constant(120.0)
    an = AnalysisResult(duration=t + 1, tempo=tempo, notes=tuple(ns), pitch_curve=PitchCurve(0., 100., f, np.where(np.isfinite(f), .9, 0)), created_at="2026-01-01")
    p = Project(analysis=an, score=Score.from_analysis(an))
    for i in (3, 4, 11, 12, 24):
        n = p.score.get(f"n{i}"); p.score.replace_notes([n.id], [replace(n, end=round(n.end + .013, 3))])
    p.lyrics = link(list(p.score.notes()), r); return p


def legacy(PART: str) -> dict:
    out: dict = {}
    preps = {"off": None, "on": SynthPrep(), "grid": SynthPrep(grid_beats=.25), "keep0": SynthPrep(keep_edited=False), "split0": SynthPrep(split_syllables=False, legato_gap_s=.1, min_note_s=.06), "nobar": SynthPrep(grid_beats=.5, align_bars=False)}
    with tempfile.TemporaryDirectory() as d:
        for k in ([int(PART[1])] if PART[0] == 's' else []):
            _R.seed(k)
            p = song(k)
            for rng in (None, (3.1, 11.7)):
                for pitch in ("none", "simple", "detailed"):
                    for tr in (0, -3):
                        base = ExportOptions(pitch=pitch, transpose=tr, range=rng)
                        key = f"s{k}/{rng}/{pitch}/{tr}"
                        for pn, sp in preps.items():
                            o = replace(base, synth=sp)
                            f = os.path.join(d, "x.mid"); rep = F.export_midi(p, f, o); out[f"midi/{key}/{pn}"] = h(open(f, "rb").read()); out[f"midi-rep/{key}/{pn}"] = [rep.notes, rep.lyrics, rep.extended, list(rep.warnings), list(rep.info), list(rep.omitted)]
                            f = os.path.join(d, "x.ufdata"); rep = ufdata.export(p, f, replace(o, )); out[f"ufdata/{key}/{pn}"] = h(open(f, "rb").read()); out[f"ufdata-rep/{key}/{pn}"] = [rep.notes, rep.lyrics, rep.extended, list(rep.warnings), list(rep.info), list(rep.omitted)]
                        f = os.path.join(d, "x.ustx"); rep = ustx.export(p, f, base); out[f"ustx/{key}"] = h(open(f, "rb").read()); out[f"ustx-rep/{key}"] = [rep.notes, rep.lyrics, rep.extended, rep.gaps_closed, list(rep.warnings), list(rep.info), list(rep.omitted)]
                        f = os.path.join(d, "x.json"); rep = F.export_json(p, f, base); out[f"json/{key}"] = h(open(f, "rb").read())
                for tr in (0, 5):
                    o = ExportOptions(transpose=tr, range=rng); key = f"s{k}/{rng}/{tr}"
                    f = os.path.join(d, "x.musicxml"); rep = F.export_musicxml(p, f, o, title="곡"); out[f"xml/{key}"] = h(open(f, "rb").read()); out[f"xml-rep/{key}"] = [rep.notes, rep.lyrics, list(rep.warnings), list(rep.info), list(rep.omitted)]
                    f = os.path.join(d, "x.csv"); rep = F.export_csv(p, f, o)
                    for x in sorted(os.listdir(d)):
                        if x.endswith(".csv"): out[f"csv/{key}/{x}"] = h(open(os.path.join(d, x), "rb").read()); os.remove(os.path.join(d, x))
                for words in (False, True):
                    f = os.path.join(d, "x.lrc"); F.export_lrc(p, f, ExportOptions(range=rng, lrc_words=words), title="곡"); out[f"lrc/s{k}/{rng}/{words}"] = h(open(f, "rb").read())
        for k in ([int(PART[1])] if PART[0] == 'h' else []):
            _R.seed(50 + k)
            reg, tempo, dur = region(k)
            for tl, pitch, (pn, sp) in itertools.product((X.ORIGINAL, X.REGION), ("none", "simple", "detailed"), preps.items()):
                o = X.HarmonyExportOptions(timeline=tl, pitch=pitch, synth=sp, transpose=2 if k == 1 else 0)
                pr = X.prepare(reg, tempo, o, dur, "곡")
                for fmt in ("midi", "ustx", "ufdata", "musicxml", "json", "csv"):
                    if fmt in ("musicxml", "json", "csv") and pn not in ("off", "on"): continue
                    for comb in (True, False):
                        fs = X.build(pr, fmt) if comb else [f for v in pr.voices for f in X.build(pr, fmt, (v,))]
                        for f in fs:
                            out[f"h{k}/{tl}/{pitch}/{pn}/{fmt}/{comb}/{f.path}"] = h(f.data)
                            r = f.report
                            out[f"h{k}-rep/{tl}/{pitch}/{pn}/{fmt}/{comb}/{f.path}"] = [r.notes, r.lyrics, r.extended, list(r.warnings), list(r.info), list(r.omitted)]
    return out


def guided(PART: str) -> dict:
    out: dict = {}
    k = int(PART[1]); _R.seed(k)
    if PART[0] in "so":
        p = song(k) if PART[0] == "s" else overlap(k)
        if PART[0] == "s": p.protect = PT.ProtectState(spans(p, None, [n.end for n in list(p.score.notes())[5::9]]))
        kinds = list(presets(P.SINGLE)) + ([("off", None), ("on", SynthPrep()), ("nobar", SynthPrep(align_bars=False))] if PART[0] == "o" else [])
        for (pid, s), fmt, pitch in itertools.product(kinds, ("midi", "ustx", "ufdata", "musicxml"), ("none", "simple")):
            if fmt == "musicxml" and pitch != "none": continue
            for f in S.build(fmt, p, ExportOptions(pitch=pitch, synth=s), "곡"): out[f"{PART}/{pid}/{fmt}/{pitch}"] = rec(f)
    else:
        reg, tempo, dur = region(k)
        reg = replace(reg, protect=PT.ProtectState(tuple(replace(x, voice_ids=(reg.voices[i % 3].voice_id,)) for i, x in enumerate(spans(None, None, [n.end for n in reg.voices[0].notes[2::4]])))))
        for (pid, s), tl, fmt in itertools.product(list(presets(P.HARMONY)), (X.ORIGINAL, X.REGION), ("midi", "ustx", "ufdata", "musicxml")):
            pr = X.prepare(reg, tempo, X.HarmonyExportOptions(timeline=tl, synth=s), dur, "곡")
            for f in X.build(pr, fmt): out[f"{PART}/{pid}/{tl}/{fmt}"] = rec(f)
    return out


def _count_blocked() -> None:
    """작성기가 만든 파일 가운데 저장 단계에서 막히는 것을 센다 (0.7.4.3부터 있다)."""
    commit, build = FF._commit, X.build

    def see(fs):
        for f in fs:
            b = getattr(f, "blocks", ())
            COUNT["files"] += 1
            COUNT["blocked"] += bool(b)
            COUNT["no_consent"] += bool(b) and not all(x.fixable for x in b)
        return fs

    FF._commit = lambda jobs: (see([f for f, _p in jobs]), commit(jobs))[1]
    X.build = lambda *a, **k: see(build(*a, **k))


def dump(kind: str, part: str, path: str) -> None:
    if kind == "legacy" and hasattr(FF, "_commit"):  # 0.7.4.2까지는 저장 전 검사가 없다
        _count_blocked()
    out = legacy(part) if kind == "legacy" else guided(part)
    Path(path).write_text(json.dumps({"out": out, "count": COUNT}, ensure_ascii=False, sort_keys=True), encoding="utf-8")


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--old", required=True, help="견줄 버전의 소스 폴더 (amp 폴더가 든 곳)")
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    new, old = Path(__file__).resolve().parent.parent, Path(a.old).resolve()
    if not (old / "amp" / "export").is_dir():
        ap.error(f"amp 폴더가 없습니다: {old}")
    with tempfile.TemporaryDirectory() as d:
        jobs = [(t, r, k, x) for k, xs in (("legacy", LEGACY), ("guided", GUIDED)) for x in xs for t, r in (("old", old), ("new", new))]

        def run(j):
            t, root, k, x = j
            subprocess.run([sys.executable, __file__, "--dump", k, x, f"{d}/{t}_{k}_{x}.json"], check=True, cwd=d,
                           env={**os.environ, "PYTHONPATH": str(root), "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"})

        with ThreadPoolExecutor(a.jobs) as ex:
            list(ex.map(run, jobs))
        bad = 0
        for k, xs in (("legacy", LEGACY), ("guided", GUIDED)):
            got = {t: {} for t in ("old", "new")}
            count = collections.Counter()
            for t in got:
                for x in xs:
                    r = json.loads(Path(f"{d}/{t}_{k}_{x}.json").read_text(encoding="utf-8"))
                    got[t].update(r["out"])
                    count.update(r["count"] if t == "new" else {})
            keys = sorted(set(got["old"]) | set(got["new"]))
            diff = [q for q in keys if got["old"].get(q) != got["new"].get(q)]
            bad += len(diff)
            print(f"{'기존 비교' if k == 'legacy' else '새 방식·겹친 입력'}: {len(keys)}건 · 같음 {len(keys) - len(diff)} · 다름 {len(diff)}")
            if count:
                print(f"  파일 {count['files']}개 가운데 저장 단계에서 막히는 것 {count['blocked']}개 (동의로도 저장할 수 없는 것 {count['no_consent']}개)")
            for q in diff[:10]:
                print("  다름", q)
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--dump":
        dump(*sys.argv[2:5])
    else:
        raise SystemExit(main())
