"""성부 가사 평가의 합성 자료 (v0.7.6). 직접 쓴 문장을 espeak-ng로 읽히고 pyworld로 음높이와 길이를 악보에 맞춘 합성 노래다.

사람이 부른 노래가 아니다. 여기서 나온 값을 실제 가창의 정확도로 적지 않는다. espeak-ng와 pyworld는 개발용이며 앱과 설치 파일에는 들어가지 않는다.

- 소리 하나(한국어·일본어는 음절, 영어는 낱말)마다 따로 읽혀 자리에 놓으므로 시작·끝의 정답을 안다. 정답은 정렬 모델과 상관없이 만드는 과정에서 나온다
- 읽을 소리는 문장마다 사람이 적었다 (연음·비음화 등). 앱의 발음기로 만들지 않는다
- 자료는 dev와 final로 나눴고 문장이 겹치지 않는다. final은 채점 규칙과 코드를 커밋한 뒤에만 만든다
"""

from __future__ import annotations

import ctypes
import ctypes.util
import functools
import subprocess
from dataclasses import dataclass, field

import numpy as np

SR = 44100
SEED = {"dev": 760_100, "final": 7_600_900}

# 문장: (쓴 글, [(글의 조각, 읽을 소리)]). 조각을 이어 붙이면 띄어쓰기를 뺀 글과 같다
K = lambda text, said: ("ko", text, list(zip([c for c in text if "가" <= c <= "힣"], said.split(), strict=True)))  # noqa: E731
J = lambda text, parts: ("ja", text, [tuple(p.split("/")) if "/" in p else (p, p) for p in parts.split()])  # noqa: E731
E = lambda text: ("en", text, [(w, w) for w in text.replace(",", "").replace(".", "").split()])  # noqa: E731

LINES = {
    "dev": {
        "ko": [K("창밖에 눈이 내리면", "창 바 께 누 니 내 리 면"), K("너의 이름을 적어 본다", "너 에 이 르 믈 저 거 본 다"), K("하얀 종이 위에 남은 말", "하 얀 종 이 위 에 나 믄 말"),
               K("바람이 문을 두드린다", "바 라 미 무 늘 두 드 린 다"), K("작은 불빛이 흔들리고", "자 근 불 삐 치 흔 들 리 고"), K("먼 기차 소리를 듣는다", "먼 기 차 소 리 를 든 는 다")],
        "ja": [J("窓を開けて空を見る", "窓/まど を 開/あ け て 空/そら を 見/み る"), J("小さな声で歌うよ", "小/ちい さ な 声/こえ で 歌/うた う よ"), J("夜の道を歩いてく", "夜/よる の 道/みち を 歩/ある い て く")],
        "en": [E("Open the window and look at the sky"), E("A little light is moving slowly"), E("I write your name on a paper boat")],
    },
    "final": {
        "ko": [K("마른 꽃잎이 책 속에서", "마 른 꼰 니 피 책 쏘 게 서"), K("오래된 여름을 말한다", "오 래 된 여 르 믈 말 한 다"), K("우리는 같이 강을 건넜고", "우 리 는 가 치 강 을 건 넏 꼬"),
               K("노란 우산 하나를 썼다", "노 란 우 산 하 나 를 썯 따"), K("국물이 식어 가는 저녁", "궁 무 리 시 거 가 는 저 녁"), K("골목 끝에 달이 걸린다", "골 목 끄 테 다 리 걸 린 다"),
               K("모래 위에 발자국 둘", "모 래 위 에 발 자 국 둘"), K("파도가 천천히 지운다", "파 도 가 천 천 히 지 운 다")],
        "ja": [J("古い時計が鳴っている", "古/ふる い 時/と 計/けい が 鳴っ/なっ て い る"), J("駅の前で待っていた", "駅/えき の 前/まえ で 待っ/まっ て い た"), J("雨の匂いがする朝", "雨/あめ の 匂/にお い が す る 朝/あさ"),
               J("君と海を見に行こう", "君/きみ と 海/うみ を 見/み に 行/い こう")],
        "en": [E("The river carries yellow leaves"), E("We counted seven quiet stars"), E("My brother paints a wooden door"), E("Tomorrow we will find the road")],
    },
}


# --- espeak-ng -------------------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def _lib():
    path = ctypes.util.find_library("espeak-ng") or "libespeak-ng.so.1"
    lib = ctypes.CDLL(path)
    rate = lib.espeak_Initialize(2, 0, None, 0)  # AUDIO_OUTPUT_SYNCHRONOUS. 소리를 내지 않고 돌려받기만 한다
    if rate <= 0:
        raise RuntimeError("espeak-ng를 시작하지 못했습니다.")
    return lib, rate


@functools.lru_cache(maxsize=4096)
def _speak(text: str, voice: str, pitch: int, speed: int) -> tuple[bytes, int]:
    lib, rate = _lib()
    out = []
    cb_type = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_short), ctypes.c_int, ctypes.c_void_p)

    def got(wav, n, _ev):
        if wav and n > 0:
            out.append(np.ctypeslib.as_array(wav, (n,)).copy())
        return 0

    cb = cb_type(got)
    lib.espeak_SetSynthCallback(cb)
    if lib.espeak_SetVoiceByName(voice.encode()) != 0:
        raise RuntimeError(f"espeak-ng에 목소리가 없습니다: {voice}")
    lib.espeak_SetParameter(1, speed, 0)
    lib.espeak_SetParameter(3, pitch, 0)
    data = text.encode("utf-8") + b"\0"
    lib.espeak_Synth(data, len(data), 0, 1, 0, 1, None, None)  # 문자, 끝까지, UTF-8
    lib.espeak_Synchronize()
    return (np.concatenate(out) if out else np.zeros(0, np.int16)).tobytes(), rate


def speak(text: str, voice: str, pitch: int = 50, speed: int = 150) -> tuple[np.ndarray, int]:
    data, rate = _speak(text, voice, pitch, speed)
    y = np.frombuffer(data, np.int16).astype(np.float64) / 32768
    on = np.flatnonzero(np.abs(y) > 0.003)
    return (y[on[0]: on[-1] + 1] if len(on) else y), rate


def version() -> str:
    return subprocess.run(["espeak-ng", "--version"], capture_output=True, text=True, check=False).stdout.strip().split("  ")[0]


# --- 노래로 바꾸기 --------------------------------------------------------------------------------


@dataclass
class Sound:
    """놓은 소리 하나의 정답."""

    text: str
    line: int
    start: float
    end: float
    voiced_start: float
    voiced_end: float
    midi: list[tuple[float, float, int]]  # 음표 (시작, 끝, 높이). 둘 이상이면 멜리스마


@dataclass
class Voice:
    sounds: list[Sound] = field(default_factory=list)
    lines: list[tuple[str, str, float, float]] = field(default_factory=list)  # (언어, 글, 시작, 끝)
    empty: list[tuple[str, float, float]] = field(default_factory=list)  # 가사 없이 소리만 있는 자리 (종류, 시작, 끝)
    wave: np.ndarray | None = None


def sing(text: str, voice: str, notes: list[tuple[float, float, int]], vibrato: float = 0.0) -> tuple[np.ndarray, float, float]:
    """소리 하나를 읽혀 음표 길이로 늘이고 높이를 맞춘다. (파형, 유성 시작, 유성 끝) 시각은 파형의 0초부터.

    자음은 그대로 두고 유성 가운데만 늘인다. 노래에서도 길어지는 것은 모음이다."""
    import pyworld as pw

    y, rate = speak(text, voice)
    f0, t = pw.harvest(y, rate, f0_floor=60, f0_ceil=500, frame_period=5.0)
    sp, ap = pw.cheaptrick(y, f0, t, rate), pw.d4c(y, f0, t, rate)
    v = np.flatnonzero(f0 > 0)
    if len(v) < 4:
        return y, 0.0, len(y) / rate
    a, b, n = int(v[0]), int(v[-1]) + 1, len(f0)
    want = int(round((notes[-1][1] - notes[0][0]) / 0.005))
    room = max(8, want - a - (n - b))
    lo, hi = a + int(0.35 * (b - a)), a + int(0.7 * (b - a))
    keep = (b - a) - (hi - lo)
    mid = np.linspace(lo, max(lo, hi - 1), max(1, room - keep)) if room > keep else np.array([], float)
    src = np.concatenate([np.arange(0, lo), mid, np.arange(hi, n)]) if room > keep else np.concatenate([np.arange(0, a), np.linspace(a, b - 1, room), np.arange(b, n)])
    i = np.clip(np.round(src).astype(int), 0, n - 1)
    at = notes[0][0] + np.arange(len(i)) * 0.005
    hz = np.zeros(len(i))
    for x, z, m in notes:
        hz[(at >= x - 1e-9) & (at < z)] = 440 * 2 ** ((m - 69) / 12)
    hz[at >= notes[-1][1]] = 440 * 2 ** ((notes[-1][2] - 69) / 12)
    k = np.ones(9) / 9
    hz = np.exp(np.convolve(np.pad(np.log(hz), 4, mode="edge"), k, mode="valid"))
    if vibrato:
        hz *= 2 ** (vibrato * np.sin(2 * np.pi * 5.5 * np.arange(len(i)) * 0.005) * np.clip((np.arange(len(i)) * 0.005 - 0.25) / 0.2, 0, 1) / 1200)
    hz[f0[i] <= 0] = 0
    out = pw.synthesize(hz, np.ascontiguousarray(sp[i]), np.ascontiguousarray(ap[i]), rate, 5.0)
    on = np.flatnonzero(hz > 0)
    return _resample(out, rate), on[0] * 0.005, (on[-1] + 1) * 0.005


def _resample(y: np.ndarray, rate: int) -> np.ndarray:
    from math import gcd

    from scipy.signal import resample_poly

    g = gcd(rate, SR)
    return resample_poly(y, SR // g, rate // g)


def hum(notes: list[tuple[float, float, int]], rng) -> np.ndarray:
    """입을 다문 허밍. 낮은 배음만 있다."""
    n = int(round((notes[-1][1] - notes[0][0]) * SR))
    t = np.arange(n) / SR + notes[0][0]
    hz = np.zeros(n)
    for x, z, m in notes:
        hz[(t >= x - 1e-9) & (t < z)] = 440 * 2 ** ((m - 69) / 12)
    hz[hz == 0] = 440 * 2 ** ((notes[-1][2] - 69) / 12)
    ph = 2 * np.pi * np.cumsum(hz) / SR
    y = sum(np.sin(k * ph) * 10 ** (-(9 * (k - 1)) / 20) for k in range(1, 7))
    return 0.3 * y * np.clip(np.minimum(np.arange(n), np.arange(n)[::-1]) / (0.03 * SR), 0, 1)


VOICES = {"ko": "ko", "ja": "ja", "en": "en-us"}


def perform(lines: list[tuple], start: float, root: int, rng, variant: str = "", beat: float = 0.36, gap: float = 0.7, melisma: float = 0.12) -> Voice:
    """줄들을 차례로 부른다. 소리마다 음표 하나, 가끔 음표 두 개에 걸친다. 같은 rng 씨앗이면 리듬과 선율의 모양이 같다."""
    out, t = Voice(), start
    pieces = []
    for k, (lang, text, parts) in enumerate(lines):
        first = t
        for q, (chunk, said) in enumerate(parts):
            d = beat * float(rng.choice([1.0, 1.0, 1.5, 2.0], p=[0.45, 0.25, 0.2, 0.1])) * (1.3 if lang == "en" else 1.0) * (2.0 if q == len(parts) - 1 else 1.0)
            step, turn, up = int(rng.choice([0, 2, 4, 5, 7, 9])), rng.random(), int(rng.choice([-2, 2]))
            notes = [(t, t + d, root + step)]
            if d > 0.5 and turn < melisma:
                notes = [(t, t + d / 2, root + step), (t + d / 2, t + d, root + step + up)]
            w, va, vb = sing(said, VOICES[lang] + variant, notes, 25.0 if d > 0.6 else 0.0)
            end = min(t + len(w) / SR, t + d + 0.08)
            w = w[: int((end - t) * SR)]
            w = w * np.clip(np.arange(len(w))[::-1] / (0.01 * SR), 0, 1)
            pieces.append((t, w))
            out.sounds.append(Sound(chunk, k, t, end, t + va, min(end, t + vb), notes))
            t += d
        out.lines.append((lang, text, first, t))
        t += gap
    out.wave = _lay(pieces, t + 0.5)
    return out


def _lay(pieces, seconds: float) -> np.ndarray:
    n = int(seconds * SR)
    y = np.zeros(n)
    for at, w in pieces:
        i = int(round(at * SR))
        y[i: i + len(w)] += w[: max(0, n - i)]
    return y


def wordless(kind: str, like: Voice, root: int, rng, variant: str = "") -> Voice:
    """가사 없는 성부. hum: 줄마다 긴 허밍, ah: 줄마다 긴 '아' 두 번, breath: 줄 앞의 숨."""
    out, pieces = Voice(), []
    for _lang, _text, a, b in like.lines:
        m = (a + b) / 2
        if kind == "hum":
            w = hum([(a, m, root + 4), (m, b, root + 5)], rng)
            pieces.append((a, w))
        else:
            for x, y, p in ((a, m - 0.1, root + 4), (m, b, root + 7)):
                pieces.append((x, sing("아", "ko" + variant, [(x, y, p)], 25.0)[0]))
        out.empty.append((kind, a, b))
    out.wave = _lay(pieces, len(like.wave) / SR)
    return out


def room(y: np.ndarray, rng, seconds: float = 0.35, wet: float = 0.12) -> np.ndarray:
    from scipy.signal import fftconvolve

    n = int(seconds * SR)
    h = rng.standard_normal(n) * np.exp(-6.9 * np.arange(n) / n)
    h /= np.sqrt(np.sum(h ** 2))
    return y + wet * fftconvolve(y, h)[: len(y)]


# --- 장면 -----------------------------------------------------------------------------------------
# (이름, 첫 성부의 줄, 둘째 성부). 줄은 (언어, 번호들). 둘째: "same" 같은 가사를 함께, 줄 = 다른 가사를 엇갈려, hum/ah = 가사 없음, None = 혼자

SCENES = {
    "dev": [("한국어 같은 가사", [("ko", (0, 1, 2))], "same"), ("한국어 다른 가사", [("ko", (3, 4))], [("ko", (5, 0))]), ("한국어와 허밍", [("ko", (1, 3))], "hum"),
            ("한국어 혼자", [("ko", (4, 5))], None), ("일본어 같은 가사", [("ja", (0, 1, 2))], "same"), ("영어 다른 가사", [("en", (0, 1))], [("en", (2, 0))]),
            ("한국어 30초 경계", [("ko", (0, 1, 2, 3, 4, 5, 0))], [("ko", (3, 4, 5, 0, 1, 2, 3))])],
    "final": [("한국어 같은 가사", [("ko", (0, 1, 2, 3))], "same"), ("한국어 다른 가사", [("ko", (4, 5, 6))], [("ko", (7, 0, 2))]), ("한국어와 허밍", [("ko", (3, 6, 7))], "hum"),
              ("한국어 혼자", [("ko", (1, 2, 5))], None), ("일본어 같은 가사", [("ja", (0, 1, 2))], "same"), ("일본어 다른 가사", [("ja", (3, 0))], [("ja", (1, 2))]),
              ("영어 같은 가사", [("en", (0, 1, 2))], "same"), ("영어 다른 가사", [("en", (2, 3))], [("en", (1, 0))]), ("영어와 모음 코러스", [("en", (0, 3))], "ah"),
              ("한국어와 영어 혼합", [("ko", (0,)), ("en", (1,)), ("ko", (6,))], None), ("한국어 30초 경계", [("ko", (0, 1, 2, 3, 4, 5, 6, 7))], [("ko", (4, 5, 6, 7, 0, 1, 2, 3))])],
}


def _pick(split: str, spec) -> list[tuple]:
    return [LINES[split][lang][i] for lang, ids in spec for i in ids]


def scene(split: str, k: int) -> tuple[list[Voice], np.ndarray]:
    """(성부들, 섞은 소리). 성부의 파형은 길이가 같고, 더하고 울림을 넣으면 섞은 소리다."""
    _name, first, second = SCENES[split][k]
    seed = [SEED[split], k]
    a = perform(_pick(split, first), 0.6, 57, np.random.default_rng(seed), "+f2")
    vs = [a]
    if second == "same":
        vs.append(perform(_pick(split, first), 0.6, 57 - 7, np.random.default_rng(seed), "+m3"))
    elif second in ("hum", "ah"):
        vs.append(wordless(second, a, 45, np.random.default_rng([*seed, 1]), "+m3"))
    elif second:
        vs.append(perform(_pick(split, second), 1.05, 45, np.random.default_rng([*seed, 1]), "+m3"))
    n = max(len(v.wave) for v in vs)
    rng = np.random.default_rng([*seed, 9])
    for v in vs:
        y = room(np.pad(v.wave, (0, n - len(v.wave))), rng)
        v.wave = 0.35 * y / np.abs(y).max()
    return vs, sum(v.wave for v in vs)
