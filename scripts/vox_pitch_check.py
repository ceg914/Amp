"""VOX Factory가 생성한 오디오가 UFData 피치 곡선을 따랐는지 숫자로 가린다 (5차 시험 P13~P15).

사용법
    python scripts/vox_pitch_check.py <오디오 파일> [<오디오 파일> ...] [--parts 4]

소리 나는 구간(pYIN이 유성으로 본 첫 프레임 ~ 마지막 프레임)을 같은 길이 parts개로 나눠 구간마다 중앙 음높이(MIDI)를 적는다.
시험 파일의 피치 곡선은 2박마다 C4→E4→G4→C5(첫 구간 기준 0, +4, +7, +12반음)다.
- 곡선을 따름: 구간 음높이가 첫 구간 기준 0, 4, 7, 12반음(±1) → '멜로디'
- 곡선을 무시: 모든 구간이 첫 구간 ±1반음 안 → '한 음'
- 그 밖 → '판정 못 함'
필요한 것: librosa(SONATLAS requirements.txt에 있음). 파일은 읽기만 한다.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

MELODY = (0, 4, 7, 12)
NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def note_name(m: float) -> str:
    r = round(m)
    return f"{NAMES[r % 12]}{r // 12 - 1}"


def part_pitches(y: np.ndarray, sr: int, parts: int = 4) -> tuple[float, float, list[float | None]]:
    """(유성 시작 초, 유성 끝 초, 구간별 중앙 MIDI 음높이)."""
    import librosa

    hop = 256
    f0, voiced, _p = librosa.pyin(y, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C7"), sr=sr,
                                  frame_length=2048, hop_length=hop)
    idx = np.flatnonzero(voiced & np.isfinite(f0))
    if idx.size == 0:
        return 0.0, 0.0, [None] * parts
    a, b = int(idx[0]), int(idx[-1]) + 1
    midi = 69 + 12 * np.log2(f0 / 440.0)
    out: list[float | None] = []
    for k in range(parts):
        lo, hi = a + (b - a) * k // parts, a + (b - a) * (k + 1) // parts
        seg = midi[lo:hi][voiced[lo:hi] & np.isfinite(midi[lo:hi])]
        out.append(float(np.median(seg)) if seg.size else None)
    t = librosa.frames_to_time([a, b], sr=sr, hop_length=hop)
    return float(t[0]), float(t[1]), out


def verdict(ps: list[float | None]) -> str:
    if len(ps) != len(MELODY) or any(p is None for p in ps):
        return "판정 못 함"
    rel = [p - ps[0] for p in ps]
    if all(abs(r - m) <= 1.0 for r, m in zip(rel, MELODY, strict=True)):
        return "멜로디 (피치 곡선을 따름)"
    if all(abs(r) <= 1.0 for r in rel):
        return "한 음 (피치 곡선을 무시)"
    return "판정 못 함"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--parts", type=int, default=len(MELODY))
    args = ap.parse_args(argv)
    import librosa

    failed = 0
    for path in args.files:
        try:
            y, sr = librosa.load(path, sr=22050, mono=True)
        except Exception as e:  # noqa: BLE001 - 형식을 모르는 파일, 없는 파일
            print(f"{path}\n  읽지 못함: {e}")
            failed += 1
            continue
        a, b, ps = part_pitches(y, sr, args.parts)
        shown = ", ".join("없음" if p is None else f"{p:.2f}({note_name(p)})" for p in ps)
        rel = "" if ps[0] is None else ", ".join("-" if p is None else f"{p - ps[0]:+.1f}" for p in ps)
        print(f"{path}\n  소리 구간 {a:.2f}~{b:.2f}초 | 구간별 음높이: {shown}\n  첫 구간 기준: {rel} | 판정: {verdict(ps)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
