"""합성한 노래가 원곡 보컬의 피치 곡선을 따라 불렀는지 숫자로 가린다 (VOX Factory 6차 시험).

사용법
    비교:   python scripts/pitch_follow_compare.py compare <원곡 보컬> <합성 오디오> [<합성 오디오> ...]
                [--offset 초] [--max-lag 8] [--start 초] [--dur 초] [--csv 파일]
    잘라내기: python scripts/pitch_follow_compare.py excerpt <입력 오디오> <출력 wav> --start 0 --dur 30

<원곡 보컬>은 SONATLAS 프로젝트 폴더의 stems/vocals.wav(원본과 같은 시간축)다.
합성 오디오(VOX Factory·OpenUtau에서 내보낸 파일)는 시작 위치가 원곡과 다를 수 있다(SONATLAS UFData는 첫 박을 마디 줄에
맞추느라 음원 0초를 1마디 중간에 둔다). 그래서 --offset을 주지 않으면 ±max-lag초 안에서 두 곡선이 가장 잘 겹치는 지연을 찾는다.
--offset은 '합성 오디오 시각 = 원곡 시각 + offset'이 되는 초다.

두 오디오 모두 pYIN(C2~C7, 10ms 간격)으로 음높이를 잰다. 같은 시각에 둘 다 소리 나는 프레임만 본다.
- 음높이 차이: 합성 − 원곡(반음). 중앙값이 12의 배수 근처면 옥타브 차이로 보고 뺀 뒤 센트 차이를 잰다.
- 잔떨림 상관: 각 곡선에서 0.3초 이동 중앙값을 뺀 나머지(비브라토·꺾기·흔들림)끼리의 상관.
  이동 중앙값은 계단(음 바뀜)과 단조로운 미끄러짐을 그대로 따라가므로 나머지에는 거의 남지 않는다.
  음표 높이만 따라 부르면 잔떨림이 원곡과 따로 놀아 상관이 0 근처, 원곡 곡선을 따라 부르면 높아진다.
판정은 임시 기준이다(합성 신호 시험으로 잡음). 같은 곡을 음표만으로 부른 결과(기준선)와 견줘서 읽는다.
필요한 것: librosa, soundfile(SONATLAS requirements.txt에 있음). 입력 파일은 읽기만 한다.
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass

import numpy as np

SR = 16000
HOP = 160  # 10 ms
FRAME = 1024
DETAIL_WIN_S = 0.3
MIN_RUN = 5  # 잔떨림을 볼 최소 연속 유성 프레임 (50 ms)
FOLLOW_CORR, FOLLOW_CENTS = 0.5, 35.0
NOTES_CORR = 0.25
STILL = 0.01  # 잔떨림 표준편차가 이보다 작으면(1센트) 움직임이 없다고 본다


@dataclass
class Track:
    semi: np.ndarray  # 프레임별 MIDI 음높이, 무성은 nan
    hop_s: float


@dataclass
class Result:
    lag_s: float  # 합성 시각 = 원곡 시각 + lag_s
    lag_auto: bool
    k: int  # 합성 곡선 프레임 지연
    overlap: int  # 둘 다 유성인 프레임 수
    ref_voiced: int
    octave: int
    median_cents: float
    within50: float
    within100: float
    detail_corr: float | None
    detail_frames: int
    ref_detail_cents: float
    syn_detail_cents: float

    def verdict(self) -> str:
        if self.overlap < 100:
            return "판정 못 함 (같이 소리 나는 구간이 1초 미만)"
        if self.detail_corr is None:
            return "판정 못 함 (잔떨림을 볼 구간이 모자람)"
        if self.detail_corr >= FOLLOW_CORR and self.median_cents <= FOLLOW_CENTS:
            return "원곡 피치 곡선을 따라 부름"
        if self.detail_corr < NOTES_CORR:
            return "음표 높이만 따라 부름 (원곡 잔떨림과 상관 낮음)"
        return "중간 (일부만 따라감)"


def load(path: str, start: float = 0.0, dur: float | None = None) -> np.ndarray:
    import librosa

    y, _sr = librosa.load(path, sr=SR, mono=True, offset=start, duration=dur)
    return y


def track(y: np.ndarray) -> Track:
    import librosa

    f0, voiced, _p = librosa.pyin(y, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C7"), sr=SR,
                                  frame_length=FRAME, hop_length=HOP)
    ok = voiced & np.isfinite(f0) & (f0 > 0)
    semi = np.full(f0.shape, np.nan)
    semi[ok] = 69 + 12 * np.log2(f0[ok] / 440.0)
    return Track(semi, HOP / SR)


def _runs(ok: np.ndarray) -> list[tuple[int, int]]:
    """연속 True 구간 [a, b)."""
    d = np.diff(np.concatenate(([0], ok.astype(np.int8), [0])))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True))


def detail(semi: np.ndarray, hop_s: float) -> np.ndarray:
    """유성 구간마다 이동 중앙값을 뺀 나머지. 짧은 구간·무성은 nan."""
    from scipy.ndimage import median_filter

    w = max(3, round(DETAIL_WIN_S / hop_s) | 1)
    out = np.full(semi.shape, np.nan)
    for a, b in _runs(np.isfinite(semi)):
        if b - a < MIN_RUN:
            continue
        seg = semi[a:b]
        out[a:b] = seg - median_filter(seg, size=min(w, (b - a) | 1), mode="nearest")
    return out


def aligned(syn: np.ndarray, k: int, n: int) -> np.ndarray:
    """길이 n 배열: out[i] = syn[i + k] (범위 밖은 nan)."""
    out = np.full(n, np.nan)
    lo, hi = max(0, -k), min(n, len(syn) - k)
    if hi > lo:
        out[lo:hi] = syn[lo + k:hi + k]
    return out


def find_lag(ref: np.ndarray, syn: np.ndarray, ks: range) -> int:
    """ks 가운데 syn[i + k]가 ref[i]와 가장 많이 겹치는 k.

    겹침 = 둘 다 유성이고 옥타브를 접은 차이가 1반음 안인 프레임 수. 같으면 ks 가운데에 가까운 k."""
    mid = (ks[0] + ks[-1]) / 2
    best, best_k = -1, ks[0]
    for k in ks:
        s = aligned(syn, k, len(ref))
        both = np.isfinite(ref) & np.isfinite(s)
        if not both.any():
            continue
        d = (s[both] - ref[both] + 6) % 12 - 6
        score = int(np.count_nonzero(np.abs(d) <= 1.0))
        if score > best or (score == best and abs(k - mid) < abs(best_k - mid)):
            best, best_k = score, k
    return best_k


def compare(ref: Track, syn: Track, ks: range, base_s: float = 0.0) -> Result:
    """ks: 볼 프레임 지연 후보(하나면 지정). base_s: 합성 0프레임 시각 − 원곡 0프레임 시각(초).

    지연(초) = base_s + k × hop: '합성 시각 = 원곡 시각 + 지연'."""
    n = len(ref.semi)
    k = ks[0] if len(ks) == 1 else find_lag(ref.semi, syn.semi, ks)
    s = aligned(syn.semi, k, n)
    both = np.isfinite(ref.semi) & np.isfinite(s)
    d = s[both] - ref.semi[both]
    octave = round(float(np.median(d)) / 12) if d.size else 0
    cents = np.abs(d - 12 * octave) * 100
    rd, sd = detail(ref.semi, ref.hop_s), detail(s, ref.hop_s)
    dd = np.isfinite(rd) & np.isfinite(sd)
    corr = None
    if dd.sum() >= 50 and np.std(rd[dd]) > STILL:
        # 원곡은 움직이는데 합성은 전혀 안 움직이면(평평한 음) 따라 부른 것이 없다: 상관 0
        corr = float(np.corrcoef(rd[dd], sd[dd])[0, 1]) if np.std(sd[dd]) > STILL else 0.0
    return Result(
        lag_s=base_s + k * ref.hop_s, lag_auto=len(ks) > 1, k=k, overlap=int(both.sum()),
        ref_voiced=int(np.isfinite(ref.semi).sum()), octave=octave,
        median_cents=float(np.median(cents)) if cents.size else float("nan"),
        within50=float(np.mean(cents <= 50)) if cents.size else 0.0,
        within100=float(np.mean(cents <= 100)) if cents.size else 0.0,
        detail_corr=corr, detail_frames=int(dd.sum()),
        ref_detail_cents=float(np.std(rd[dd]) * 100) if dd.any() else float("nan"),
        syn_detail_cents=float(np.std(sd[dd]) * 100) if dd.any() else float("nan"),
    )


def report(path: str, r: Result, hop_s: float) -> str:
    sec = r.overlap * hop_s
    lag = f"{r.lag_s:+.2f}초 ({'자동' if r.lag_auto else '지정'})"
    corr = "없음" if r.detail_corr is None else f"{r.detail_corr:.2f}"
    return (f"{path}\n"
            f"  지연 {lag} | 같이 소리 난 구간 {sec:.1f}초 (원곡 유성 {r.ref_voiced * hop_s:.1f}초 중 "
            f"{r.overlap / max(r.ref_voiced, 1):.0%})\n"
            f"  옥타브 차이 {r.octave:+d} | 음높이 차이 중앙값 {r.median_cents:.0f}센트 | 50센트 안 {r.within50:.0%} | "
            f"100센트 안 {r.within100:.0%}\n"
            f"  잔떨림 상관 {corr} ({r.detail_frames}프레임) | 잔떨림 크기 원곡 {r.ref_detail_cents:.0f}센트 · "
            f"합성 {r.syn_detail_cents:.0f}센트\n"
            f"  판정: {r.verdict()}")


def write_csv(path: str, ref: Track, syn: Track, r: Result) -> None:
    s = aligned(syn.semi, r.k, len(ref.semi)) - 12 * r.octave
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "ref_midi", "syn_midi"])
        for i, (a, b) in enumerate(zip(ref.semi, s, strict=True)):
            if np.isfinite(a) or np.isfinite(b):
                w.writerow([f"{i * ref.hop_s:.2f}", f"{a:.3f}" if np.isfinite(a) else "",
                            f"{b:.3f}" if np.isfinite(b) else ""])


def cmd_excerpt(args: argparse.Namespace) -> int:
    import soundfile as sf

    info = sf.info(args.input)
    a = round(args.start * info.samplerate)
    b = a + round(args.dur * info.samplerate)
    y, sr = sf.read(args.input, start=a, stop=min(b, info.frames), always_2d=False)
    sf.write(args.output, y, sr, subtype="PCM_16")
    print(f"{args.output}: {args.input}의 {args.start:.2f}~{args.start + len(y) / sr:.2f}초 ({len(y) / sr:.2f}초, {sr} Hz)")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    try:
        ref = track(load(args.reference, args.start, args.dur))
    except Exception as e:  # noqa: BLE001 - 없는 파일, 형식을 모르는 파일
        print(f"{args.reference}\n  원곡 보컬을 읽지 못함: {e}")
        return 1
    print(f"원곡 보컬 {args.reference}: {args.start:.1f}초부터, 유성 {np.isfinite(ref.semi).sum() * ref.hop_s:.1f}초\n")
    guess = args.offset if args.offset is not None else 0.0
    span = 0.0 if args.offset is not None else args.max_lag
    failed = 0
    for no, path in enumerate(args.synth, 1):
        # 합성 오디오는 원곡 구간보다 guess ± span초 어긋날 수 있으므로 그만큼 앞뒤를 더 읽는다
        st = max(0.0, args.start + guess - span)
        dur = None if args.dur is None else args.dur + (args.start + guess - st) + span
        try:
            syn = track(load(path, st, dur))
        except Exception as e:  # noqa: BLE001
            print(f"{path}\n  읽지 못함: {e}\n")
            failed += 1
            continue
        base = st - args.start
        k0 = round((guess - base) / HOP * SR)
        dk = round(span / HOP * SR)
        r = compare(ref, syn, range(k0 - dk, k0 + dk + 1), base)
        print(report(path, r, ref.hop_s))
        if args.csv:
            out = args.csv if len(args.synth) == 1 else f"{args.csv.rsplit('.', 1)[0]}_{no}.csv"
            write_csv(out, ref, syn, r)
            print(f"  곡선 저장: {out}")
        print()
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare", help="원곡 보컬과 합성 오디오의 피치 곡선 비교")
    c.add_argument("reference")
    c.add_argument("synth", nargs="+")
    c.add_argument("--offset", type=float, default=None, help="합성 시각 = 원곡 시각 + offset (초). 없으면 자동")
    c.add_argument("--max-lag", type=float, default=8.0, help="자동 지연을 찾을 범위 (초)")
    c.add_argument("--start", type=float, default=0.0, help="원곡에서 볼 구간 시작 (초)")
    c.add_argument("--dur", type=float, default=None, help="볼 구간 길이 (초). 없으면 끝까지")
    c.add_argument("--csv", default=None, help="프레임별 두 곡선을 저장할 CSV")
    e = sub.add_parser("excerpt", help="오디오 한 구간을 WAV로 잘라 저장")
    e.add_argument("input")
    e.add_argument("output")
    e.add_argument("--start", type=float, default=0.0)
    e.add_argument("--dur", type=float, required=True)
    args = ap.parse_args(argv)
    return cmd_excerpt(args) if args.cmd == "excerpt" else cmd_compare(args)


if __name__ == "__main__":
    sys.exit(main())
