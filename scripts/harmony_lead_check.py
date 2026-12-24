"""화음이 쌓인 구간에서 리드 보컬을 떼는 방법들을 같은 기준으로 비교한다 (화음 분리 1차 시험).

비교하는 방법
- 입력 그대로: 지금 SONATLAS처럼 보컬 스템에 바로 pYIN.
- 음표 근처 후보: 소리는 나누지 않는다. 다중 피치 후보(amp/engine/dsp/multipitch.py) 가운데 SONATLAS 음표 높이에
  가장 가까운 것(±1.5반음)을 프레임마다 고른다. 피치만 있는 결과다.
- 배음 마스크: 위 곡선을 리드 음높이로 보고, 그 배음 자리(가우스 폭 = max(15Hz, 1.5%))만 남긴 소리를 만든다.
  남은 것은 rest로 저장한다. 리드와 화음의 배음이 겹치는 자리(5도는 3배음↔2배음, 옥타브는 전부)는 리드 쪽으로 간다.
  자음·숨소리처럼 배음이 없는 소리는 빠진다. numpy·librosa만 쓴다.
- 카라오케 모델: 사용자가 고른 Mel-Band RoFormer 체크포인트(리드/백킹 분리용)를 SONATLAS의 RoFormer 코드로 돌려
  출력 스템을 모두 저장한다. 어느 출력이 리드인지는 숫자와 듣기로 가린다. PyTorch가 있어야 한다.

명령 (모두 SONATLAS 프로젝트 폴더를 받는다. 원곡 보컬은 그 안의 stems/vocals.wav, 음표는 analysis/notes.json)
    sections <프로젝트>                      5초 단위로 음표 비율과 '두 소리' 비율을 보이고 독창·화음 구간 후보를 고른다
    fake <프로젝트> <작업 폴더> --start S --dur D [--checkpoint 파일 [--config yaml]]
        독창 구간을 잘라 같은 목소리를 음높이만 옮긴 가짜 화음을 섞는다. 원래 독창이 정답이므로
        음높이 정답률과 SI-SDR을 잰다.
    real <프로젝트> <작업 폴더> --start S --dur D [--checkpoint 파일 [--config yaml]]
        실제 화음 구간에 같은 방법을 돌려 들을 파일을 만들고, 음표 대비 숫자를 '두 소리' 프레임과 한 소리 프레임으로 나눠 낸다.
입력 파일은 읽기만 한다. 결과는 작업 폴더에만 쓴다.

'두 소리' 프레임: 다중 피치가 후보를 둘 찾은 프레임. 화음 말고도 반주가 새어 든 소리나 잔향이 걸릴 수 있다.
음표 대비 숫자의 한계: SONATLAS 음표는 처음에 보컬 스템의 pYIN에서 나왔다. 사용자가 고치지 않은 음표가 화음 쪽을 따라
잡혀 있으면 '입력 그대로'가 유리하게 나온다. 그래서 정답이 있는 fake 시험을 먼저 본다.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import pitch_follow_compare as PF  # 같은 폴더의 스크립트

SR = 44100
FR = 100  # 피치 프레임/초 (pYIN·다중 피치·마스크 STFT 모두 i×10ms 중심)
HOP44 = SR // FR
N_FFT = 4096
NEAR = 1.5  # 음표 근처 후보로 볼 반음 폭
FILL_GAP = 5  # 음표 안에서 이만큼(프레임) 짧은 빈틈은 잇는다
MASK_MIN_HZ, MASK_REL = 15.0, 0.015
MASK_MAX_HZ = 16000.0
WIN_S = 5.0
SOLO_MAX, HARM_MIN = 0.15, 0.3  # 구간 후보: 두 소리 비율 (독창에서도 비브라토·끌어올림 잔여로 몇 % 잡힌다)
INTERVALS = {"up4": (4, "장3도 위"), "down3": (-3, "단3도 아래"), "up7": (7, "5도 위"), "up12": (12, "옥타브 위"),
             "unison": (0, "같은 음(더블)")}
PANS = {"center": "가운데", "wide": "좌우"}
METHOD_LABELS = {"input": "입력 그대로(pYIN)", "near_note": "음표 근처 후보(피치만)", "mask": "배음 마스크"}


@dataclass
class Note:
    start: float
    end: float
    pitch: int
    status: str = "original"


# --- 읽기·쓰기 ----------------------------------------------------------------------


def read_notes(project: Path) -> list[Note]:
    """analysis/notes.json의 사용자 작업본(없으면 자동 분석 원본). 시각은 음원 초."""
    path = Path(project) / "analysis" / "notes.json"
    if not path.is_file():
        raise FileNotFoundError(f"음표 파일이 없다: {path} (SONATLAS 프로젝트 폴더를 줬는지 확인)")
    d = json.loads(path.read_text(encoding="utf-8"))
    src = (d.get("edits") or {}).get("notes") or (d.get("analysis") or {}).get("notes") or []
    out = [Note(float(n["start"]), float(n["end"]), int(n["pitch"]), str(n.get("status", "original"))) for n in src]
    return sorted(out, key=lambda n: (n.start, n.pitch))


def vocals_path(project: Path, given: str | None = None) -> Path:
    return Path(given) if given else Path(project) / "stems" / "vocals.wav"


def read_audio(path: str | Path, start: float = 0.0, dur: float | None = None) -> np.ndarray:
    """(2, n) float32, 44.1kHz."""
    import librosa
    import soundfile as sf

    if not Path(path).is_file():
        raise FileNotFoundError(f"오디오 파일이 없다: {path}")
    try:
        info = sf.info(str(path))
    except RuntimeError as e:  # soundfile.LibsndfileError: 형식을 모르는 파일
        raise ValueError(f"오디오를 읽지 못함: {path}: {e}") from e
    a = round(start * info.samplerate)
    b = info.frames if dur is None else min(info.frames, a + round(dur * info.samplerate))
    y, _ = sf.read(str(path), start=a, stop=b, always_2d=True, dtype="float32")
    y = y.T
    if y.shape[0] == 1:
        y = np.repeat(y, 2, axis=0)
    y = y[:2]
    if info.samplerate != SR:
        y = librosa.resample(y, orig_sr=info.samplerate, target_sr=SR)
    return np.ascontiguousarray(y, dtype=np.float32)


def write_audio(path: Path, y: np.ndarray) -> None:
    import soundfile as sf

    peak = float(np.max(np.abs(y))) if y.size else 0.0
    sf.write(str(path), (y / peak * 0.98 if peak > 0.98 else y).T, SR, subtype="PCM_16")


def mono16(y: np.ndarray) -> np.ndarray:
    import librosa

    return librosa.resample(y.mean(axis=0), orig_sr=SR, target_sr=PF.SR).astype(np.float32)


# --- 피치 -------------------------------------------------------------------------


def note_frames(notes: list[Note], start: float, n: int) -> np.ndarray:
    """프레임별 음표 높이 (start초를 0프레임으로). 음표 밖은 nan."""
    out = np.full(n, np.nan)
    for x in notes:
        a, b = max(0, round((x.start - start) * FR)), min(n, round((x.end - start) * FR))
        if b > a:
            out[a:b] = x.pitch
    return out


def pyin_midi(y: np.ndarray) -> np.ndarray:
    return PF.track(mono16(y)).semi


def candidate_midi(y: np.ndarray) -> np.ndarray:
    """(T, 2) 다중 피치 후보 MIDI. 없는 후보는 nan."""
    from amp.engine.dsp import multipitch as MP

    c = MP.candidates(mono16(y), 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        return 69 + 12 * np.log2(c.f0_hz / 440.0)


def two_voices(cm: np.ndarray) -> np.ndarray:
    return np.isfinite(cm).sum(axis=1) >= 2


def _fit(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full((n, *x.shape[1:]), np.nan)
    m = min(n, len(x))
    out[:m] = x[:m]
    return out


def near_note(cm: np.ndarray, note_midi: np.ndarray) -> np.ndarray:
    """프레임마다 음표 높이에 가장 가까운 후보 (±NEAR 안). 없으면 nan."""
    cm = _fit(cm, len(note_midi))
    d = np.abs(cm - note_midi[:, None])
    d = np.where(np.isfinite(d), d, np.inf)
    k = np.argmin(d, axis=1)
    i = np.arange(len(note_midi))
    return np.where(d[i, k] <= NEAR, cm[i, k], np.nan)


def fill_gaps(midi: np.ndarray, note_midi: np.ndarray, max_gap: int = FILL_GAP) -> np.ndarray:
    """같은 음표 안의 짧은 빈틈을 선형으로 잇는다 (마스크 길잡이용)."""
    out = midi.copy()
    ok = np.isfinite(out)
    i = 0
    n = len(out)
    while i < n:
        if ok[i] or not np.isfinite(note_midi[i]):
            i += 1
            continue
        j = i
        while j < n and not ok[j] and np.isfinite(note_midi[j]):
            j += 1
        if 0 < i and j < n and ok[i - 1] and ok[j] and j - i <= max_gap and note_midi[i - 1] == note_midi[j]:
            out[i:j] = np.linspace(out[i - 1], out[j], j - i + 2)[1:-1]
        i = j
    return out


# --- 배음 마스크 ---------------------------------------------------------------------


def harmonic_mask(y: np.ndarray, guide: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(리드, 나머지), 각각 (2, n). guide: 프레임별 리드 MIDI (nan = 리드 없음)."""
    import librosa

    X = librosa.stft(y, n_fft=N_FFT, hop_length=HOP44)  # (2, F, T)
    T = X.shape[-1]
    g = _fit(guide, T)
    freqs = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)
    use = freqs <= MASK_MAX_HZ
    fu = freqs[use]
    M = np.zeros((len(freqs), T), dtype=np.float32)
    for t in np.flatnonzero(np.isfinite(g)):
        f0 = 440.0 * 2 ** ((g[t] - 69) / 12)
        centers = f0 * np.arange(1, int(MASK_MAX_HZ // f0) + 1)
        sig = np.maximum(MASK_MIN_HZ, MASK_REL * centers)
        w = np.exp(-0.5 * ((fu[:, None] - centers[None, :]) / sig[None, :]) ** 2).max(axis=1)
        M[use, t] = w
    lead = librosa.istft(X * M, hop_length=HOP44, length=y.shape[-1])
    rest = librosa.istft(X * (1 - M), hop_length=HOP44, length=y.shape[-1])
    return lead.astype(np.float32), rest.astype(np.float32)


# --- 카라오케 모델 -------------------------------------------------------------------


_KARAOKE: dict = {}


def load_karaoke(checkpoint: str, config: str | None, device: str = "auto"):
    """(모델, 설정, 장치). 한 번 불러온 모델은 다시 쓴다. 못 불러오면 ValueError."""
    key = (checkpoint, config, device)
    if key in _KARAOKE:
        return _KARAOKE[key]
    try:
        import torch  # noqa: F401
    except ImportError as e:
        raise ValueError("카라오케 모델을 돌리려면 PyTorch가 필요하다 (install_separation.bat)") from e
    from amp.engine.dsp import roformer as R
    from amp.engine.dsp.separation import choose_device

    for f in (checkpoint, config):
        if f and not Path(f).is_file():
            raise ValueError(f"파일이 없다: {f}")
    try:
        model, cfg, _notes = R.load_model(checkpoint, config)
    except R.RoformerError as e:
        raise ValueError(f"카라오케 모델을 불러오지 못함: {e}") from e
    if cfg.sample_rate != R.MODEL_RATE:
        raise ValueError(f"{cfg.sample_rate}Hz 모델은 지원하지 않는다 (44100Hz만)")
    dev, _ = choose_device(device)
    _KARAOKE[key] = (model.to(dev), cfg, dev)
    return _KARAOKE[key]


def run_karaoke(y: np.ndarray, checkpoint: str, config: str | None, device: str = "auto") -> dict[str, np.ndarray]:
    """{출력 이름: (2, n)}. 출력이 하나면 '원본 − 출력'도 넣는다."""
    import torch

    from amp.engine.dsp import roformer as R

    m, cfg, dev = load_karaoke(checkpoint, config, device)
    names = list(cfg.instruments) if cfg.num_stems > 1 else [cfg.target]
    mix = y if cfg.stereo else y.mean(axis=0, keepdims=True)

    def fn(part):
        with torch.inference_mode():
            return m(part[None].to(dev))[0].float().cpu()

    est = R.demix(fn, mix, cfg.chunk_size, cfg.num_overlap)
    out = {name: est[i] for i, name in enumerate(names)}
    if len(names) == 1:
        out[f"minus_{names[0]}"] = mix - est[0]
    return {k: np.repeat(v, 2, axis=0) if v.shape[0] == 1 else v for k, v in out.items()}


# --- 지표 ---------------------------------------------------------------------------


def si_sdr(est: np.ndarray, ref: np.ndarray) -> float:
    """모노로 접은 SI-SDR (dB)."""
    e, r = est.mean(axis=0).astype(np.float64), ref.mean(axis=0).astype(np.float64)
    n = min(len(e), len(r))
    e, r = e[:n] - e[:n].mean(), r[:n] - r[:n].mean()
    a = float(e @ r) / max(float(r @ r), 1e-12)
    noise = e - a * r
    return float(10 * np.log10(max(float((a * r) @ (a * r)), 1e-12) / max(float(noise @ noise), 1e-12)))


def truth_scores(cand: np.ndarray, truth: np.ndarray, interval: int) -> dict:
    """정답(독창) 유성 프레임 가운데: 맞음(±0.5), 화음 쪽(정답+음정 ±0.5), 옥타브(±12 ±0.5), 놓침(무성)."""
    n = len(truth)
    c = _fit(cand, n)
    v = np.isfinite(truth)
    tot = max(int(v.sum()), 1)
    ok = v & np.isfinite(c)
    d = np.where(ok, c - truth, np.nan)
    with np.errstate(invalid="ignore"):
        right = ok & (np.abs(d) <= 0.5)
        harm = ok & (np.abs(d - interval) <= 0.5) if interval != 0 else np.zeros(n, bool)
        octv = ok & (np.abs(np.abs(d) - 12) <= 0.5) & ~harm
    miss = v & ~np.isfinite(c)
    other = ok & ~right & ~harm & ~octv
    return {"맞음": right.sum() / tot, "화음 쪽": harm.sum() / tot if interval else None, "옥타브": octv.sum() / tot,
            "그 밖": other.sum() / tot, "놓침": miss.sum() / tot}


def note_scores(cand: np.ndarray, note_midi: np.ndarray, two: np.ndarray) -> dict:
    """음표 안 프레임을 두 소리/한 소리로 나눠: 음표 위(±1), 크게 벗어남(2.5반음 이상), 무성."""
    n = len(note_midi)
    c, tw = _fit(cand, n), _fit(two.astype(float), n) > 0.5
    inside = np.isfinite(note_midi)
    out = {}
    for key, sel in (("두 소리", inside & tw), ("한 소리", inside & ~tw)):
        tot = int(sel.sum())
        d = np.abs(c - note_midi)
        with np.errstate(invalid="ignore"):
            on = sel & np.isfinite(c) & (d <= 1.0)
            off = sel & np.isfinite(c) & (d >= 2.5)
        out[key] = {"프레임": tot, "음표 위": on.sum() / max(tot, 1), "크게 벗어남": off.sum() / max(tot, 1),
                    "무성": (sel & ~np.isfinite(c)).sum() / max(tot, 1)}
    return out


def pct(x) -> str:
    return "-" if x is None else f"{x:.0%}"


# --- 방법 돌리기 ---------------------------------------------------------------------


def run_methods(y: np.ndarray, note_midi: np.ndarray, out_dir: Path, tag: str, args) -> tuple[dict, np.ndarray]:
    """({방법: (피치 MIDI, 소리 또는 None)}, 두 소리 프레임). 소리는 out_dir에 저장한다."""
    cm = candidate_midi(y)
    nn = near_note(cm, note_midi)
    res: dict[str, tuple[np.ndarray, np.ndarray | None]] = {"input": (pyin_midi(y), y), "near_note": (nn, None)}
    lead, rest = harmonic_mask(y, fill_gaps(nn, note_midi))
    write_audio(out_dir / f"{tag}_mask_lead.wav", lead)
    write_audio(out_dir / f"{tag}_mask_rest.wav", rest)
    res["mask"] = (pyin_midi(lead), lead)
    if args.checkpoint:
        for name, s in run_karaoke(y, args.checkpoint, args.config, args.device).items():
            write_audio(out_dir / f"{tag}_karaoke_{name}.wav", s)
            res[f"karaoke:{name}"] = (pyin_midi(s), s)
    return res, two_voices(_fit(cm, len(note_midi)))


def label(method: str) -> str:
    return METHOD_LABELS.get(method, f"카라오케 모델 출력 '{method.split(':', 1)[1]}'" if ":" in method else method)


# --- 명령 ---------------------------------------------------------------------------


def window_notes(notes: list[Note], start: float, dur: float) -> list[Note]:
    return [x for x in notes if x.end > start and x.start < start + dur]


def status_text(notes: list[Note]) -> str:
    k = {s: sum(1 for x in notes if x.status == s) for s in ("original", "modified", "user")}
    return f"음표 {len(notes)}개 (자동 그대로 {k['original']}, 고침 {k['modified']}, 추가 {k['user']})"


def cmd_sections(args) -> int:
    project = Path(args.project)
    y = read_audio(vocals_path(project, args.vocals))
    notes = read_notes(project)
    cm = candidate_midi(y)
    n = len(cm)
    nm = note_frames(notes, 0.0, n)
    two = two_voices(cm)
    rows = []
    w = round(WIN_S * FR)
    print(f"원곡 보컬 {vocals_path(project, args.vocals)} ({n / FR:.1f}초), {status_text(notes)}\n")
    print("구간(초)      | 음표  | 두 소리 (음표 안 프레임 중)")
    for a in range(0, n - FR, w):  # 1초보다 짧은 끝 구간은 뺀다
        sl = slice(a, min(n, a + w))
        inside = np.isfinite(nm[sl])
        cov = inside.mean() if inside.size else 0.0
        r = float((two[sl] & inside).sum() / max(inside.sum(), 1))
        rows.append((a / FR, min(n, a + w) / FR, cov, r))
        print(f"{a / FR:6.1f}~{min(n, a + w) / FR:6.1f} | {cov:4.0%} | {r:4.0%} {'#' * round(r * 20)}")

    def runs(pred):
        out, cur = [], []
        for row in rows:
            if pred(row):
                cur.append(row)
            elif cur:
                out.append(cur)
                cur = []
        if cur:
            out.append(cur)
        return out

    solo = [r for r in runs(lambda x: x[2] >= 0.5 and x[3] < SOLO_MAX) if r[-1][1] - r[0][0] >= 15]
    solo.sort(key=lambda r: r[0][0] - r[-1][1])
    harm = runs(lambda x: x[2] >= 0.3 and x[3] >= HARM_MIN)
    harm.sort(key=lambda r: -sum(x[3] * (x[1] - x[0]) for x in r))
    print("\n독창 구간 후보 (fake 시험용, 15초 이상):")
    for r in solo[:3]:
        a, b = r[0][0], min(r[-1][1], r[0][0] + 30)
        print(f"  --start {a:.0f} --dur {b - a:.0f}")
    if not solo:
        print(f"  없음 (두 소리 {SOLO_MAX:.0%} 미만이 15초 넘게 이어지는 곳이 없다)")
    print("화음 구간 후보 (real 시험용):")
    for r in harm[:3]:
        a, b = r[0][0], r[-1][1]
        print(f"  --start {a:.0f} --dur {b - a:.0f}  (두 소리 평균 {np.mean([x[3] for x in r]):.0%})")
    if not harm:
        print(f"  없음 (두 소리 {HARM_MIN:.0%} 이상인 5초 구간이 없다)")
    return 0


def pitch_shift(y: np.ndarray, steps: float) -> np.ndarray:
    import librosa

    return np.stack([librosa.effects.pitch_shift(ch, sr=SR, n_steps=steps) for ch in y]).astype(np.float32)


def delay(y: np.ndarray, ms: float) -> np.ndarray:
    k = round(ms * SR / 1000)
    return np.concatenate([np.zeros((y.shape[0], k), np.float32), y[:, :y.shape[1] - k]], axis=1)


def make_harmony(lead: np.ndarray, steps: int, pan: str) -> np.ndarray:
    """같은 목소리를 음높이만 옮긴 화음. 같은 음(더블)은 10센트 올리고 20ms 늦춘다. 좌우는 두 번 부른 것처럼 L/R에 따로."""
    s = steps if steps else 0.1
    h = pitch_shift(lead, s)
    if steps == 0:
        h = delay(h, 20)
    if pan == "center":
        return h
    h2 = delay(pitch_shift(lead, s + 0.08), 24)
    m1, m2 = delay(h, 12).mean(axis=0), h2.mean(axis=0)
    return np.stack([m1 * 1.4, m2 * 1.4]).astype(np.float32)  # 한쪽에만 있으므로 크기를 맞춘다 (≈ +3dB)


def cmd_fake(args) -> int:
    project, out = Path(args.project), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lead = read_audio(vocals_path(project, args.vocals), args.start, args.dur)
    notes = window_notes(read_notes(project), args.start, args.dur)
    n = round(lead.shape[1] / HOP44) + 1
    nm = note_frames(notes, args.start, n)
    truth = _fit(pyin_midi(lead), n)
    two_solo = two_voices(_fit(candidate_midi(lead), n)) & np.isfinite(nm)
    ratio = two_solo.sum() / max(np.isfinite(nm).sum(), 1)
    write_audio(out / "lead_true.wav", lead)
    print(f"정답(독창) {args.start:.1f}~{args.start + lead.shape[1] / SR:.1f}초, {status_text(notes)}, "
          f"독창 구간의 두 소리 프레임 {ratio:.0%}")
    if ratio > SOLO_MAX:
        print(f"  주의: 두 소리가 {SOLO_MAX:.0%}를 넘는다. 이 구간에 이미 화음이 있으면 정답이 깨끗하지 않다.")
    g = 10 ** (args.gain / 20)
    rows, report = [], []
    for key in args.intervals.split(","):
        steps, name = INTERVALS[key]
        for pan in args.pans.split(","):
            tag = f"{key}_{pan}"
            mix = lead + g * make_harmony(lead, steps, pan)
            write_audio(out / f"{tag}_mix.wav", mix)
            res, _two = run_methods(mix, nm, out, tag, args)
            for method, (p, s) in res.items():
                sc = truth_scores(p, truth, steps)
                sdr = None if s is None else si_sdr(s, lead)
                rows.append({"화음": key, "위치": pan, "방법": method, **sc, "SI-SDR": sdr})
                report.append(f"| {name} {args.gain:+.0f}dB | {PANS[pan]} | {label(method)} | {pct(sc['맞음'])} | "
                              f"{pct(sc['화음 쪽'])} | {pct(sc['옥타브'])} | {pct(sc['그 밖'])} | {pct(sc['놓침'])} | "
                              f"{'-' if sdr is None else f'{sdr:.1f}'} |")
    print("\n| 섞은 화음 | 위치 | 방법 | 맞음 | 화음 쪽 | 옥타브 | 그 밖 | 놓침 | SI-SDR(dB) |\n|---|---|---|---|---|---|---|---|---|")
    print("\n".join(report))
    print("\n정답(독창 pYIN)이 유성인 프레임 중 비율. 맞음: ±0.5반음, 화음 쪽: 정답+음정 ±0.5, 옥타브: ±12 ±0.5,\n"
          "그 밖: 다른 높이(두 옥타브 아래 등), 놓침: 무성. SI-SDR: 정답 소리와 비교 (입력 그대로 = 섞은 소리).")
    (out / "fake_results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return 0


def cmd_real(args) -> int:
    project, out = Path(args.project), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    y = read_audio(vocals_path(project, args.vocals), args.start, args.dur)
    notes = window_notes(read_notes(project), args.start, args.dur)
    n = round(y.shape[1] / HOP44) + 1
    nm = note_frames(notes, args.start, n)
    write_audio(out / "real_input.wav", y)
    res, two = run_methods(y, nm, out, "real", args)
    inside = np.isfinite(nm)
    print(f"구간 {args.start:.1f}~{args.start + y.shape[1] / SR:.1f}초, {status_text(notes)}, "
          f"음표 안 두 소리 프레임 {(two & inside).sum() / max(inside.sum(), 1):.0%}")
    print("\n| 방법 | 두 소리: 음표 위 | 크게 벗어남 | 무성 | 한 소리: 음표 위 | 크게 벗어남 | 무성 |\n|---|---|---|---|---|---|---|")
    rows = []
    for method, (p, _s) in res.items():
        sc = note_scores(p, nm, two)
        rows.append({"방법": method, **sc})
        a, b = sc["두 소리"], sc["한 소리"]
        note = " (음표로 고른 것이라 비교 대상 아님)" if method == "near_note" else ""
        print(f"| {label(method)}{note} | {pct(a['음표 위'])} | {pct(a['크게 벗어남'])} | {pct(a['무성'])} | "
              f"{pct(b['음표 위'])} | {pct(b['크게 벗어남'])} | {pct(b['무성'])} |")
    print("\n음표 위: ±1반음, 크게 벗어남: 2.5반음 이상. 두 소리 프레임 수 "
          f"{rows[0]['두 소리']['프레임']}, 한 소리 프레임 수 {rows[0]['한 소리']['프레임']}.")
    print("들을 파일: real_input.wav, real_mask_lead.wav, real_mask_rest.wav" +
          (", real_karaoke_*.wav" if args.checkpoint else ""))
    curves = {m: _fit(p, n) for m, (p, _s) in res.items()}
    with open(out / "real_pitch.csv", "w", encoding="utf-8") as f:
        f.write("time_s,note," + ",".join(curves) + "\n")
        for i in range(n):
            vals = [nm[i], *(c[i] for c in curves.values())]
            f.write(f"{args.start + i / FR:.2f}," + ",".join("" if not np.isfinite(v) else f"{v:.2f}" for v in vals) + "\n")
    (out / "real_results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sections", help="독창·화음 구간 후보")
    s.add_argument("project")
    s.add_argument("--vocals", default=None, help="stems/vocals.wav 대신 쓸 보컬 파일")
    for name in ("fake", "real"):
        p = sub.add_parser(name)
        p.add_argument("project")
        p.add_argument("out_dir")
        p.add_argument("--start", type=float, required=True)
        p.add_argument("--dur", type=float, required=True)
        p.add_argument("--vocals", default=None)
        p.add_argument("--checkpoint", default=None, help="리드/백킹 분리 Mel-Band RoFormer 체크포인트")
        p.add_argument("--config", default=None, help="체크포인트 설정 .yaml")
        p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
        if name == "fake":
            p.add_argument("--intervals", default=",".join(INTERVALS), help="up4,down3,up7,up12,unison 중 쉼표로")
            p.add_argument("--pans", default=",".join(PANS), help="center,wide 중 쉼표로")
            p.add_argument("--gain", type=float, default=-3.0, help="화음 크기 (리드 대비 dB)")
    args = ap.parse_args(argv)
    if args.cmd in ("fake", "real") and args.config and not args.checkpoint:
        ap.error("--config는 --checkpoint와 같이 쓴다")
    warnings.filterwarnings("ignore", message="invalid value encountered in cast", category=RuntimeWarning)
    try:
        if args.cmd == "fake":
            bad = [k for k in args.intervals.split(",") if k not in INTERVALS] + [k for k in args.pans.split(",") if k not in PANS]
            if bad:
                raise ValueError(f"모르는 화음·위치 이름: {', '.join(bad)} (화음 {', '.join(INTERVALS)} / 위치 {', '.join(PANS)})")
        if getattr(args, "checkpoint", None):
            load_karaoke(args.checkpoint, args.config, args.device)  # 오래 걸리는 계산 전에 확인
        return {"sections": cmd_sections, "fake": cmd_fake, "real": cmd_real}[args.cmd](args)
    except (FileNotFoundError, ValueError) as e:
        print(f"멈춤: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
