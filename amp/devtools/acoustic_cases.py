"""v0.7.2 비브라토·호흡 평가 자료 (합성). 앱 실행에는 쓰지 않는다.

- ``dev``: 규칙·문턱값을 정할 때 본 자료. 독립 검증이 아니다.
- ``final``: 규칙을 굳힌 뒤 한 번만 재는 자료. 씨앗·음역·속도·폭·목소리 음색·잡음 종류가 dev와 겹치지 않는다.
  이 파일은 규칙을 만들기 전에 커밋했다. 결과를 보고 규칙을 바꾸면 새 묶음(final2 …)을 만들어야 한다.
- v0.7.0 자료(final_eval_v07)는 이미 결과를 본 자료라 회귀 확인에만 쓴다.

정답 피치 곡선을 함께 돌려주므로 '분석기 오차'(정답 곡선에 분석기를 적용)와 '추출 오차'(모델 곡선)를 나눌 수 있다.
같은 저장소의 합성기로 만든 소리라 실제 노래에서의 정확도를 뜻하지 않는다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import butter, fftconvolve, lfilter, sosfilt

from amp.devtools.synth import SR, VOWELS, backing, formant_voice

FRAME = 100  # 정답 격자 (프레임/초)


@dataclass
class Case:
    name: str
    group: str
    y: np.ndarray
    truth: dict
    tags: dict = field(default_factory=dict)


def db(x: float) -> float:
    return 10 ** (x / 20)


def rms(x) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)) + 1e-20)


def _band(x, lo, hi, order=2):
    if lo and hi:
        return sosfilt(butter(order, [lo, hi], "bandpass", fs=SR, output="sos"), x)
    return sosfilt(butter(order, lo or hi, "highpass" if lo else "lowpass", fs=SR, output="sos"), x)


# --- 목소리 -----------------------------------------------------------------------------------------


def additive_voice(f0: np.ndarray, seed: int, tilt_db: float, formants, breathy_db: float = -30.0, tremolo: np.ndarray | None = None,
                   odd_db: float = 0.0, jitter: float = 0.002) -> np.ndarray:
    """배음을 더해 만든 목소리. formant_voice(펄스열 + 공명기)와 다른 방식이라 배음 구조가 다르다.
    tilt_db: 옥타브당 기울기, odd_db: 짝수 배음을 이만큼 바꿈, tremolo: 크기 변화(배율)."""
    rng = np.random.default_rng(seed)
    n = len(f0)
    slow = np.convolve(rng.standard_normal(n // 64 + 2), np.ones(16) / 4, "same")
    jit = 1 + jitter * np.interp(np.arange(n), np.arange(len(slow)) * 64, slow)
    f = f0 * jit
    ph = 2 * np.pi * np.cumsum(f) / SR
    on = f0 > 0
    fm = float(np.median(f0[on])) if on.any() else 200.0
    out = np.zeros(n)
    for k in range(1, 60):
        fk = f * k
        if fm * k > 9000:
            break
        g = -tilt_db * np.log2(k) + (odd_db if k % 2 == 0 else 0.0)
        env = np.zeros(n)
        for F, B, a in formants:
            env += a / (1 + ((fk - F) / B) ** 2)
        out += np.cos(k * ph + rng.uniform(0, 2 * np.pi)) * db(g) * (0.15 + env) * (fk < 0.45 * SR)
    out *= on
    if tremolo is not None:
        out *= tremolo
    r = rms(out[on]) if on.any() else 1.0
    noise = _band(rng.standard_normal(n), 1500, 7000)
    return (out / r + noise / rms(noise) * db(breathy_db) * on).astype(np.float64)


def _fade(n_on, n, a, b, attack, release):
    t = np.arange(n) / SR
    return np.clip((t - a) / attack, 0, 1) * np.clip((b - t) / release, 0, 1)


def reverb(x: np.ndarray, rt60: float, wet_db: float, seed: int, predelay: float = 0.012) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(rt60 * 1.2 * SR)
    ir = rng.standard_normal(n) * 10 ** (-3 * np.arange(n) / SR / rt60)
    ir = _band(ir, 150, 6500, 1)
    ir /= np.sqrt(np.sum(ir ** 2))
    d = int(predelay * SR)
    wet = fftconvolve(x, ir)[: len(x)]
    wet = np.r_[np.zeros(d), wet[: len(x) - d]]
    return x + wet * db(wet_db) / max(rms(wet) / rms(x), 1e-9)


# --- 분리 뒤 남은 반주 --------------------------------------------------------------------------------


def _hits(dur, times, make):
    out = np.zeros(int(dur * SR))
    for t in times:
        h = make()
        i = int(t * SR)
        m = min(len(h), len(out) - i)
        if m > 0 and i >= 0:
            out[i:i + m] += h[:m]
    return out


def residual(kind: str, dur: float, seed: int, bpm: float) -> np.ndarray:
    """반주 잔여 성분. 크기는 v0.7.0 평가의 backing()과 같은 RMS로 맞춰 'dB'의 뜻이 같다."""
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    t = np.arange(n) / SR
    beat = 60.0 / bpm

    def burst(lo, hi, decay, length, order=3):
        m = int(length * SR)
        return lambda: _band(rng.standard_normal(m), lo, hi, order) * np.exp(-np.arange(m) / SR / decay) * rng.uniform(0.6, 1.0)

    def chord(root, shape, bright):
        x = np.zeros(n)
        for s in shape:
            f = 440 * 2 ** ((root + s - 69) / 12)
            for k in range(1, 25):
                if f * k > 7000:
                    break
                x += np.sin(2 * np.pi * f * k * t + rng.uniform(0, 6.28)) * k ** (-bright)
        return x

    ref = rms(backing(4.0))
    if kind == "backing":
        return backing(dur, bpm=bpm, seed=seed).astype(np.float64)
    if kind == "hats":
        x = _hits(dur, np.arange(0, dur, beat / 2), burst(7000, 15000, 0.03, 0.12))
    elif kind == "drums":
        x = _hits(dur, np.arange(beat, dur, 2 * beat), burst(200, 7000, 0.05, 0.25)) \
            + 0.5 * _hits(dur, np.arange(0, dur, beat / 2), burst(6500, 15000, 0.025, 0.1)) \
            + _hits(dur, np.arange(0, dur, 2 * beat), lambda: np.sin(2 * np.pi * 55 * np.arange(5000) / SR) * np.exp(-np.arange(5000) / 1500) * 2)
    elif kind == "pad":
        x = chord(57, (0, 4, 7, 12), 1.2) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.23 * t + rng.uniform(0, 6)))
    elif kind == "guitar":
        x = np.zeros(n)
        for t0 in np.arange(0, dur, beat):
            sel = t >= t0
            x += sel * np.exp(-np.maximum(t - t0, 0) / 0.35) * (t < t0 + 2 * beat)
        x = x * chord(52, (0, 7, 12, 16, 19), 0.9) / 3
        x += 1.5 * _hits(dur, np.arange(0, dur, beat), burst(1500, 6000, 0.012, 0.06))
    elif kind == "hiss":
        x = _band(rng.standard_normal(n), 300, 12000, 1)
    elif kind == "crash":
        x = _hits(dur, np.arange(rng.uniform(0, 1), dur, 8 * beat), burst(3000, 15000, 0.5, 2.2, 1)) \
            + 0.3 * chord(45, (0, 7, 12), 1.5) / 3
    elif kind == "shaker":  # final에만
        x = _hits(dur, np.arange(0, dur, beat / 4), burst(4500, 11000, 0.022, 0.09, 2)) + 0.4 * chord(50, (0, 3, 7), 1.4) / 3
    elif kind == "riser":  # final에만: 전자음악 효과음
        x = np.zeros(n)
        for t0 in np.arange(rng.uniform(0, 2), dur, 6.0):
            m = min(int(3.0 * SR), n - int(t0 * SR))
            if m > 0:
                r = np.linspace(0, 1, m) ** 2
                x[int(t0 * SR):int(t0 * SR) + m] += _band(rng.standard_normal(m), 800, 9000, 1) * r
        x += 0.3 * chord(48, (0, 4, 7, 11), 1.1) / 4
    elif kind == "organ":  # final에만
        x = chord(60, (0, 3, 7, 10), 0.8) * (1 + 0.3 * np.sin(2 * np.pi * 6.1 * t))
    else:
        raise ValueError(kind)
    return x / rms(x) * ref


def varying(n: int, seed: int, depth_db: float) -> np.ndarray:
    """천천히 변하는 크기 (±depth_db)."""
    rng = np.random.default_rng(seed)
    k = max(4, n // (2 * SR))
    pts = rng.uniform(-depth_db, depth_db, k + 1)
    return 10 ** (np.interp(np.arange(n), np.linspace(0, n, k + 1), pts) / 20)


# --- 비브라토 ----------------------------------------------------------------------------------------

DEV_FORMANTS = ([(700, 130, 1.0), (1150, 160, 0.6), (2600, 220, 0.3)], [(320, 90, 1.0), (2200, 200, 0.4), (3000, 260, 0.3)])
FINAL_FORMANTS = ([(480, 110, 1.0), (1750, 210, 0.5), (2450, 240, 0.35)], [(400, 100, 1.0), (820, 140, 0.8), (2800, 260, 0.25)],
                  [(850, 150, 1.0), (1500, 190, 0.7), (3300, 300, 0.4)])


def _vib_specs(which: str) -> list[dict]:
    out = []
    add = lambda **k: out.append(k)  # noqa: E731
    if which == "dev":
        i = 0
        for rate, ext in ((4.4, 35), (5.2, 60), (5.6, 25), (6.2, 80), (6.9, 45), (7.6, 70), (8.1, 40), (5.0, 110)):
            for base in (52, 62, 71, 79):
                add(kind="vibrato", rate=rate, ext=ext, base=base, cond=("clean", "noise", "residual", "reverb")[(i + i // 4) % 4], voice=("formant", "add0", "add1")[i % 3],
                    dur=2.2)
                i += 1
        for j, base in enumerate((57, 66, 74)):
            add(kind="irregular", rate=5.7, ext=55, base=base, cond="clean", voice=f"add{j % 2}", dur=2.6)
            add(kind="drift", rate=6.1, ext=50, base=base, cond="noise", voice="formant", dur=2.4, drift=(1.5, -1.2, 0.8)[j])
            add(kind="flat", rate=0, ext=0, base=base, cond=("clean", "noise", "reverb")[j], voice=f"add{j % 2}", dur=2.0)
            add(kind="portamento", rate=0, ext=0, base=base, cond="clean", voice="formant", dur=2.0, drift=(3, -4, 2)[j])
            add(kind="trill", rate=(5.0, 6.0, 6.8)[j], ext=(50, 100, 100)[j], base=base, cond="clean", voice=f"add{j % 2}", dur=1.8)
            add(kind="flat", rate=0, ext=0, base=base + 2, cond="residual", voice="formant", dur=2.0)
    elif which == "final":
        i = 0
        for rate, ext in ((4.1, 52), (4.9, 22), (5.4, 73), (5.8, 38), (6.4, 95), (6.7, 58), (7.1, 30), (7.4, 85), (7.9, 55), (8.4, 66)):
            for base in (49, 55, 60, 64, 69, 76, 82):
                add(kind="vibrato", rate=rate, ext=ext, base=base, voice=("v0", "v1", "v2", "formant")[(i + i // 7) % 4],
                    cond=("clean", "noise", "residual", "reverb", "clean", "residual20", "noise25")[(i * 3 + i // 7) % 7], dur=(1.3, 2.1, 3.0)[i % 3])
                i += 1
        for j, base in enumerate((50, 58, 63, 68, 73, 78)):
            add(kind="irregular", rate=(5.1, 6.0, 6.6)[j % 3], ext=(45, 65, 80)[j % 3], base=base, cond=("clean", "noise")[j % 2], voice=f"v{j % 3}", dur=2.8)
            add(kind="drift", rate=(5.5, 6.3, 7.0)[j % 3], ext=(35, 60, 75)[j % 3], base=base, cond=("clean", "reverb")[j % 2], voice=f"v{(j + 1) % 3}", dur=2.3,
                drift=(2.2, -1.7, 1.1, -2.5, 0.9, -0.6)[j])
            add(kind="flat", rate=0, ext=0, base=base, cond=("clean", "noise", "reverb", "residual", "residual20", "noise25")[j], voice=f"v{j % 3}", dur=2.3)
            add(kind="portamento", rate=0, ext=0, base=base, cond=("clean", "reverb", "noise")[j % 3], voice=f"v{(j + 2) % 3}", dur=2.2, drift=(4, -3, 5, -2, 2, -5)[j])
            add(kind="trill", rate=(4.6, 5.5, 6.3)[j % 3], ext=(50, 100)[j % 2], base=base, cond=("clean", "noise")[j % 2], voice=f"v{j % 3}", dur=2.0)
    else:
        raise ValueError(which)
    return out


def vibrato_f0(s: dict, seed: int, n: int, a: float, b: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(f0 표본 배열, 속도(t), 한쪽 진폭(t)). 무음은 0."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / SR
    x = np.clip((t - a) / (b - a), 0, 1)
    rate = np.full(n, float(s["rate"]))
    ext = np.full(n, float(s["ext"]))
    mid = np.full(n, float(s["base"]))
    if s["kind"] == "irregular":
        rate = rate * (1 + 0.10 * np.sin(2 * np.pi * 0.7 * t + rng.uniform(0, 6)) + 0.04 * np.sin(2 * np.pi * 1.9 * t + rng.uniform(0, 6)))
        ext = ext * (1 + 0.25 * np.sin(2 * np.pi * 0.5 * t + rng.uniform(0, 6)))
    if s["kind"] == "drift":
        mid = mid + s["drift"] * (3 * x ** 2 - 2 * x ** 3)
    if s["kind"] == "portamento":
        mid = mid + s["drift"] / (1 + np.exp(-(x - 0.5) * 14))
    ph = 2 * np.pi * np.cumsum(rate) / SR + rng.uniform(0, 6.28)
    if s["kind"] in ("vibrato", "irregular", "drift"):
        onset = np.clip((t - a - 0.12) / 0.15, 0, 1)  # 0.12초 뒤 시작해 0.15초 동안 커진다
        ext = ext * onset
        mid = mid + ext / 100 * np.sin(ph)
    elif s["kind"] == "trill":  # 두 높이(폭 2×ext)를 번갈아: 이음매 12ms
        sq = np.tanh(np.sin(ph) * 6)
        mid = mid + 2 * s["ext"] / 100 * (sq + 1) / 2
    f0 = np.where((t >= a) & (t < b), 440 * 2 ** ((mid - 69) / 12), 0.0)
    return f0, rate, ext


def _voice(kind: str, f0, seed, which, trem=None):
    if kind == "formant":
        y = formant_voice(f0, seed=seed, vowel=VOWELS[seed % len(VOWELS)]).astype(np.float64)
        return y / rms(y[f0 > 0])
    if kind.startswith("add"):
        i = int(kind[3:])
        return additive_voice(f0, seed, (6.0, 9.0)[i], DEV_FORMANTS[i], (-32.0, -26.0)[i], trem)
    i = int(kind[1:])
    return additive_voice(f0, seed, (4.5, 11.0, 7.5)[i], FINAL_FORMANTS[i], (-24.0, -35.0, -29.0)[i], trem, (-6.0, 0.0, 4.0)[i], (0.003, 0.0015, 0.004)[i])


def vibrato_cases(which: str):
    base_seed = {"dev": 7200, "final": 991300}[which]
    for i, s in enumerate(_vib_specs(which)):
        seed = base_seed + 17 * i
        a, b = 0.5, 0.5 + s["dur"]
        dur = b + 0.5
        n = int(dur * SR)
        f0, rate, ext = vibrato_f0(s, seed, n, a, b)
        rng = np.random.default_rng(seed + 5)
        t = np.arange(n) / SR
        trem = None
        if s["kind"] in ("vibrato", "irregular", "drift") and s["voice"] != "formant":  # 실제 비브라토처럼 크기도 함께 흔들림
            trem = 1 + (0.12 if which == "dev" else 0.2) * np.sin(2 * np.pi * np.cumsum(rate) / SR + rng.uniform(0, 6.28))
        y = _voice(s["voice"], f0, seed, which, trem) * _fade(None, n, a, b, 0.04, 0.06) * 0.1
        v = rms(y[(t > a + 0.1) & (t < b - 0.1)])
        cond = s["cond"]
        if cond.startswith("noise"):
            y = y + rng.standard_normal(n) * v * db(-25 if cond == "noise25" else -32)
        elif cond.startswith("residual"):
            kinds = ("pad", "guitar", "drums") if which == "dev" else ("organ", "guitar", "shaker", "backing")
            r = residual(kinds[i % len(kinds)], dur, seed + 9, 97 + i % 40)
            y = y + r / rms(r) * v * db(-20 if cond == "residual20" else -30)
        elif cond == "reverb":
            y = reverb(y, (0.7 if which == "dev" else 1.1), -12, seed + 3)
        y = y / np.max(np.abs(y)) * 0.6
        g = (np.arange(int(dur * FRAME) + 1) * SR // FRAME).clip(0, n - 1)
        truth = {"f0": np.where(f0[g] > 0, f0[g], np.nan), "rate": rate[g], "ext": ext[g], "start": a, "end": b, "vib_start": a + 0.12,
                 "is_vibrato": s["kind"] in ("vibrato", "irregular", "drift")}
        # '충분한 길이와 신호 품질': 1초 이상, 잡음·잔여 성분 -30dB 이하, 잔향 없음 (평가 전에 정한 기준)
        ok = s["dur"] >= 1.0 and cond in ("clean", "noise", "residual")
        yield Case(f"{which}{i:03d} {s['kind']} {s['rate']}Hz ±{s['ext']}c MIDI{s['base']} {cond} {s['voice']}", s["kind"], y.astype(np.float32), truth,
                   {"cond": cond, "voice": s["voice"], "quality_ok": ok, "dur": s["dur"], "base": s["base"]})


# --- 호흡 --------------------------------------------------------------------------------------------


def breath_sound(dur: float, seed: int, which: str) -> np.ndarray:
    """들숨: 넓은 대역 잡음 + 성도 공명 두 개, 비대칭 봉우리 모양. RMS 1."""
    rng = np.random.default_rng(seed)
    m = int(dur * SR)
    w = rng.standard_normal(m + 2000)
    f1, f2 = (rng.uniform(1300, 2100), rng.uniform(3000, 4200)) if which == "dev" else (rng.uniform(900, 2600), rng.uniform(2800, 5200))
    x = 0.5 * _band(w, 500, 9000, 1) + _band(w, f1 * 0.75, f1 * 1.3, 1) + 0.7 * _band(w, f2 * 0.8, f2 * 1.2, 1)
    x = x[2000:]
    pk = rng.uniform(0.45, 0.8)
    u = np.linspace(0, 1, m)
    env = np.clip(np.where(u < pk, np.sin(np.pi / 2 * u / pk), np.cos(np.pi / 2 * (u - pk) / (1 - pk))), 0, 1) ** 1.3
    x = x * env
    return x / rms(x)


def consonant(kind: str, seed: int) -> np.ndarray:
    """무성 자음. RMS 1."""
    rng = np.random.default_rng(seed)
    d = {"s": rng.uniform(0.09, 0.17), "sh": rng.uniform(0.09, 0.16), "h": rng.uniform(0.05, 0.09), "t": rng.uniform(0.035, 0.06), "k": rng.uniform(0.04, 0.07)}[kind]
    m = int(d * SR)
    w = rng.standard_normal(m + 1000)
    x = {"s": lambda: _band(w, 5000, 11000), "sh": lambda: _band(w, 2300, 6500), "h": lambda: _band(w, 500, 4500, 1), "t": lambda: _band(w, 2500, 9000, 1),
         "k": lambda: _band(w, 1200, 4500)}[kind]()[1000:]
    u = np.linspace(0, 1, m)
    env = np.exp(-u * 4) if kind in ("t", "k") else np.sin(np.pi * u) ** 0.5
    x = x * env
    return x / rms(x)


def _breath_specs(which: str) -> list[dict]:
    out = []
    if which == "dev":
        kinds, levels = ("backing", "hats", "drums", "pad", "guitar", "hiss", "crash"), (-22.0, -28.0, -34.0)
        plan = [("none", None)] * 4 + [(k, L) for L in (-40, -30, -20) for k in kinds]
    elif which == "final":
        kinds, levels = ("backing", "hats", "drums", "organ", "guitar", "hiss", "crash", "shaker", "riser"), (-20.0, -25.0, -30.0, -36.0)
        plan = [("none", None)] * 6 + [(k, L) for L in (-40, -30, -20) for k in kinds] + [(k, -30) for k in kinds]
    else:
        raise ValueError(which)
    for i, (k, L) in enumerate(plan):
        out.append({"residual": k, "level": L, "breath_db": levels[i % len(levels)], "reverb": i % 3 == 1, "vary": i % 2 == 1, "no_breath": which == "final" and i % 11 == 5})
    return out


def breath_cases(which: str, specs: list[dict] | None = None, base_seed: int | None = None):
    """specs·base_seed는 다른 조건을 같은 생성기로 만들 때만 (separated_breath_eval). 비워 두면 고정한 자료 그대로."""
    base_seed = {"dev": 5100, "final": 640700}[which] if base_seed is None else base_seed
    for i, s in enumerate(_breath_specs(which) if specs is None else specs):
        seed = base_seed + 31 * i
        rng = np.random.default_rng(seed)
        dur = 20.0
        n = int(dur * SR)
        t = np.arange(n) / SR
        dry = np.zeros(n)
        breaths, cons, phrases = [], [], []
        pos = 3.0  # 앞 3초는 반주만
        base = int(rng.integers(52, 74)) if which == "final" else int(rng.integers(55, 70))
        ph = 0
        while pos < dur - 3.5:
            end = pos + rng.uniform(1.0, 2.0)
            f0 = np.zeros(n)
            u = pos
            notes = []
            while u < end - 0.2:
                d = rng.uniform(0.25, 0.7)
                e = min(end, u + d)
                m = base + int(rng.choice([-5, -3, -2, 0, 0, 2, 3, 5, 7]))
                notes.append((u, e, m))
                sel = (t >= u) & (t < e)
                f0[sel] = 440 * 2 ** ((m + 0.35 * np.sin(2 * np.pi * 5.5 * t[sel]) * (e - u > 0.5) - 69) / 12)
                u = e
            gap_word = len(notes) > 2 and rng.random() < 0.7  # 프레이즈 안에서 음 사이에 무성 자음
            v = _voice("formant" if ph % 2 == 0 else ("add0" if which == "dev" else f"v{ph % 3}"), f0, seed + ph, which) * _fade(None, n, pos, notes[-1][1], 0.03, 0.06)
            if gap_word:
                k = int(rng.integers(1, len(notes)))
                kind = str(rng.choice(["s", "sh", "t", "k", "h"]))
                c = consonant(kind, seed + 100 + ph) * db(rng.uniform(-26, -14))
                i0 = int(notes[k][0] * SR)
                v[i0:i0 + len(c)] *= 0.0
                v[i0:i0 + len(c)] += c[: max(0, min(len(c), n - i0))]
                cons.append((notes[k][0], notes[k][0] + len(c) / SR, kind))
            if rng.random() < 0.6:  # 프레이즈 첫 자음 (쉼 뒤, 음에 붙음)
                kind = str(rng.choice(["s", "sh", "h", "t"]))
                c = consonant(kind, seed + 200 + ph) * db(rng.uniform(-26, -16))
                i0 = int(pos * SR) - len(c)
                v[i0:i0 + len(c)] += c
                cons.append((pos - len(c) / SR, pos, kind))
            if rng.random() < 0.25:  # 프레이즈 끝 자음 (음에 붙고 뒤는 쉼)
                c = consonant("s", seed + 300 + ph) * db(rng.uniform(-28, -20))
                i0 = int((notes[-1][1] - 0.02) * SR)
                v[i0:i0 + len(c)] += c
                cons.append((notes[-1][1] - 0.02, notes[-1][1] - 0.02 + len(c) / SR, "s"))
            dry += v
            phrases.append((pos, notes[-1][1]))
            gap = rng.uniform(0.6, 1.6)
            nxt = notes[-1][1] + gap
            if not s["no_breath"] and rng.random() < 0.75 and nxt < dur - 2.0:
                bd = rng.uniform(0.18, min(0.75, gap - 0.28)) if gap > 0.5 else 0.18
                lead = rng.uniform(0.08, 0.2)  # 숨이 끝나고 노래가 시작할 때까지 (첫 자음 자리 포함)
                be = nxt - lead - (0.17 if rng.random() < 0.5 else 0.0)
                bs = max(notes[-1][1] + 0.08, be - bd)
                if be - bs > 0.15:
                    x = breath_sound(be - bs, seed + 400 + ph, which) * db(s["breath_db"] + rng.uniform(-2, 2))
                    i0 = int(bs * SR)
                    dry[i0:i0 + len(x)] += x
                    breaths.append((bs, bs + len(x) / SR))
            pos = nxt
            ph += 1
        y = dry * db(-12.5)  # 노래 RMS ≈ -12.5dBFS (v0.7.0 평가와 같게)
        if s["reverb"]:
            y = reverb(y, 0.6 if which == "dev" else 0.9, -14, seed + 7)
        if s["residual"] != "none":
            r = residual(s["residual"], dur, seed + 11, float(rng.uniform(84, 140)))
            if s["vary"]:
                r = r * varying(n, seed + 12, 5.0)
            y = y + r * db(s["level"])
        y = y + rng.standard_normal(n) * 1e-4
        # 첫 자음과 겹치는 숨은 정답에서 자음 앞까지로 자른다
        fixed = []
        for a, b in breaths:
            for ca, cb, _k in cons:
                if ca < b and cb > a:
                    b = min(b, ca)
            if b - a > 0.12:
                fixed.append((round(a, 3), round(b, 3)))
        yield Case(f"{which}{i:03d} {s['residual']} {s['level']} 숨{s['breath_db']:.0f}{' 잔향' if s['reverb'] else ''}{' 변화' if s['vary'] else ''}", s["residual"],
                   y.astype(np.float32), {"breaths": fixed, "consonants": cons, "phrases": phrases, "duration": dur},
                   {"level": s["level"], "breath_db": s["breath_db"], "reverb": s["reverb"], "vary": s["vary"], "no_breath": s["no_breath"]})
