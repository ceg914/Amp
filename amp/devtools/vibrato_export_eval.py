"""USTX 비브라토 복원 시험: 합성 곡선 → USTX → OpenUtau 공식으로 다시 그린 음높이를 원래 곡선과 견준다.

    python -m amp.devtools.vibrato_export_eval [개수]

OpenUtau를 실행하지 않는다. RenderPhrase.BuildNotePitches와 UVibrato.Evaluate의 식을 옮겨 계산한다(직선 피치점만).
폭 비: 다시 그린 음높이를 앱의 비브라토 분석으로 잰 한쪽 진폭 / 넣은 한쪽 진폭. 두 번 들어가면 2에 가까워진다.
분석기는 피치 곡선에서 폭을 조금 작게 재므로 '곡선만'의 값도 1보다 작다."""

from __future__ import annotations

import math
import sys

import numpy as np

from amp.core.model import AnalysisResult, Note, PitchCurve, Project, Score
from amp.core.tempo import TempoMap, TempoPoint
from amp.engine.acoustics import vibrato as VA
from amp.export import ustx
from amp.export.common import ExportOptions
from amp.export.vibrato import Vibrato

FR = 100.0


def openutau_pitch(doc: dict, part: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """음표마다 (초, 반음). OpenUtau가 5틱 간격으로 그리는 음높이."""
    ms = 60000.0 / doc["tempos"][0]["bpm"] / 480
    out = []
    for n in doc["voice_parts"][part]["notes"]:
        v, dur = n["vibrato"], n["duration"]
        x = np.arange(0, dur, 5)
        y = np.zeros(len(x))
        if v["length"] > 0:
            pos, ln = x / dur, v["length"] / 100
            start, nin, nout = 1 - ln, ln * v["in"] / 100, ln * v["out"] / 100
            y = np.sin(2 * np.pi * ((pos - start) / (v["period"] / (dur * ms)) + v["shift"] / 100)) * v["depth"] + v["depth"] / 100 * v["drift"]
            y *= np.where(pos < start, 0, np.where(pos < start + nin, (pos - start) / max(nin, 1e-9), np.where(pos > 1 - nout, (1 - pos) / max(nout, 1e-9), 1)))
        pts = n["pitch"]["data"]
        out.append(((n["position"] + x) * ms / 1000, n["tone"] + np.interp(x * ms, [p["x"] for p in pts], [p["y"] / 10 for p in pts]) + y / 100))
    return out


def measure(t: np.ndarray, semi: np.ndarray) -> list:
    grid = np.arange(t[0], t[-1], 1 / FR)
    return VA.analyze(440 * 2 ** ((np.interp(grid, t, semi) - 69) / 12), None, FR, float(grid[0]))


def cases(n: int, seed: int = 1):
    rng = np.random.default_rng(seed)
    done = 0
    while done < n:
        hz, cents, length = rng.uniform(4.2, 7.5), rng.uniform(20, 110), rng.uniform(0.9, 3.0)
        a = 0.5 + rng.uniform(0, 0.4) * length
        b = 0.5 + length - rng.choice([0, 0, 0.5]) / hz
        if (b - a) * hz < 4:
            continue
        done += 1
        yield hz, cents, length, a, b, rng.uniform(), rng.uniform(-0.3, 0.3), rng.uniform(0.98, 1.02)


def main(n: int = 150) -> int:
    tempo = TempoMap((TempoPoint(0.0, 100.0),), 4, 4)
    t = np.arange(450) / FR
    rows: dict = {}
    for hz, cents, length, a, b, ph, drift, err in cases(n):
        true = 60 + drift * (t - 0.5) + np.where((t >= a) & (t < b), cents / 100 * np.sin(2 * math.pi * (hz * (t - a) + ph)), 0.0)
        inside = (t >= 0.5) & (t < 0.5 + length)
        f0 = np.where(inside, 440 * 2 ** ((true - 69) / 12), np.nan)
        p = Project(analysis=AnalysisResult(duration=4.5, tempo=tempo, notes=(), pitch_curve=PitchCurve(0.0, FR, f0.astype(np.float32), np.where(inside, 0.9, 0).astype(np.float32))),
                    score=Score(tempo, [Note("n", 0.5, 0.5 + length, 60)]))
        v = (Vibrato(a, b, hz * err, cents, 2 * cents, cents, (b - a) * hz, 1.0),)  # 속도는 ±2% 잘못 잰 것으로
        for pitch in ("none", "simple", "detailed"):
            for vib in ("none", "params"):
                doc, _rep = ustx.build(p, ExportOptions(pitch=pitch, vibrato=vib, vibratos=v))
                x, y = openutau_pitch(doc)[0]
                m = (x > 0.55) & (x < 0.45 + length)
                e = 100 * math.sqrt(float(np.mean((y[m] - np.interp(x[m], t, true)) ** 2)))
                ratio = max((s.extent_cents for s in measure(x, y)), default=0.0) / cents
                rows.setdefault((pitch, vib), []).append((e, ratio, len(doc["voice_parts"][0]["notes"][0]["pitch"]["data"])))
    print(f"조건 {n}가지 (속도 4.2~7.5Hz, 한쪽 20~110센트, 위상·기울기 무작위, 속도 오차 ±2%)")
    print(f"{'피치':10}{'비브라토':8}{'차이 RMS 중앙':>14}{'최대':>8}{'폭 비 중앙':>10}{'최대':>8}{'피치점 중앙':>10}")
    worst = 0.0
    for (pitch, vib), v in rows.items():
        a = np.array(v)
        print(f"{pitch:12}{vib:10}{np.median(a[:, 0]):11.1f}센트{a[:, 0].max():8.1f}{np.median(a[:, 1]):12.2f}{a[:, 1].max():10.2f}{np.median(a[:, 2]):12.0f}")
        worst = max(worst, a[:, 1].max())
    print(f"폭 비 최대 {worst:.2f} → 두 번 들어간 곳 {'없음' if worst < 1.3 else '있음'}")
    return 0 if worst < 1.3 else 1


if __name__ == "__main__":
    raise SystemExit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 150))
