"""비브라토 분석 결과를 파일 형식의 항목과 단위로 옮긴다 (v0.7.4.2). Qt 비의존.

분석값과 형식의 값은 정의가 다르다.
- 분석: 속도는 Hz, 폭은 한쪽 진폭(센트)과 봉우리 간 폭(센트)을 따로 잰다
- USTX(OpenUtau UVibrato, 소스로 확인): period는 주기(ms), depth는 한쪽 진폭(센트, sin에 곱함), length는 음표 길이의 %이며 언제나 음표 끝에 붙는다
- UFData 1: 비브라토 항목이 없다. 피치 곡선에 든 흔들림만 갈 수 있다
- MIDI: 비브라토 항목이 없다. 피치 벤드로만 적는다

같은 비브라토를 곡선과 파라미터에 두 번 넣지 않는다: 파라미터로 적은 구간은 곡선에서 흔들림을 덜어 낸다."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from amp.core import result_meta as RM
from amp.export.changes import Change

NONE, PARAMS = "none", "params"
MIN_CYCLES = 1.5  # 음표 하나에 이보다 적게 걸치면 그 음표의 비브라토로 적지 않는다
PERIOD_MS, DEPTH_CENTS = (5.0, 500.0), (5.0, 200.0)  # OpenUtau가 받는 범위 (벗어나면 그쪽에서 잘린다)
FADE = 10.0  # % — OpenUtau 새 비브라토의 기본 in·out
BEND_STEP_S = 0.01  # MIDI: 비브라토 구간의 벤드 간격 (6Hz 한 주기에 약 17점). 다른 곳은 50ms 그대로
DEFINITIONS = {"rate_hz": "초당 주기 수", "period_ms": "한 주기의 길이 (1000 / rate_hz)", "extent_cents": "중심에서 한쪽 봉우리까지 (한쪽 진폭)",
               "extent_pp_cents": "위 봉우리에서 아래 봉우리까지", "regularity": "1 - 반주기 길이의 변동계수", "status": "completed 또는 uncertain. uncertain은 파일의 비브라토로 적지 않는다",
               "measured_from": "waveform = 소리에서 다시 잼, curve = 피치 모델 곡선으로 잼"}


@dataclass(frozen=True)
class Vibrato:
    """분석한 비브라토 한 곳. 시각은 내보낼 시간축(초)."""

    start: float
    end: float
    rate_hz: float
    extent_cents: float  # 한쪽 진폭
    extent_pp_cents: float = 0.0  # 봉우리 간 폭
    max_extent_cents: float = 0.0
    cycles: float = 0.0
    regularity: float = 0.0
    status: str = "completed"
    reason: str = ""
    measured_from: str = "curve"
    pitch_model: str = ""
    analysis_version: str = ""

    @property
    def usable(self) -> bool:
        return self.status == "completed" and self.rate_hz > 0 and self.extent_cents > 0 and self.end > self.start

    def record(self) -> dict:
        r = lambda x, n: round(float(x), n)  # noqa: E731
        return {"start": r(self.start, 3), "end": r(self.end, 3), "duration": r(self.end - self.start, 3), "rate_hz": r(self.rate_hz, 3),
                "period_ms": r(1000 / self.rate_hz, 1) if self.rate_hz > 0 else None, "extent_cents": r(self.extent_cents, 1),
                "extent_pp_cents": r(self.extent_pp_cents, 1), "max_extent_cents": r(self.max_extent_cents, 1), "cycles": r(self.cycles, 1),
                "regularity": r(self.regularity, 3), "status": self.status, "reason": self.reason, "measured_from": self.measured_from,
                "pitch_model": self.pitch_model, "analysis_version": self.analysis_version}


def from_segments(segments: Iterable, *, offset: float = 0.0, model: str = "", version: str = "") -> tuple[Vibrato, ...]:
    """VibratoSegment 목록 → 내보내기용. offset: 출력 시각 = 곡 시각 - offset."""
    f = float  # 분석값에는 numpy 수가 섞여 있다 (YAML이 적지 못한다)
    return tuple(Vibrato(f(s.start) - offset, f(s.end) - offset, f(s.rate_hz), f(s.extent_cents), f(s.extent_pp_cents), f(s.max_extent_cents), f(s.cycles),
                         f(s.regularity), s.status, s.reason, s.measured_from, model, version) for s in sorted(segments, key=lambda s: s.start))


def from_acoustics(res) -> tuple[Vibrato, ...]:
    """음향 분석 결과(메인 보컬). 결과가 없거나, 실패했거나, 분석한 소리가 그 뒤 바뀌었으면(오래됨) 빈 목록."""
    if res is None:
        return ()
    m = res.meta.get("vibrato")
    if m is not None and m.status not in (RM.COMPLETED, RM.UNCERTAIN):
        return ()
    return from_segments(res.vibrato, model=str(res.pitch_source("vibrato").get("model_id") or ""), version=m.analysis_version if m is not None else "")


def in_range(vibs: Iterable[Vibrato], span: tuple[float, float] | None) -> list[Vibrato]:
    return [v for v in vibs if span is None or (v.end > span[0] and v.start < span[1])]


# --- 음표에 맞추기 -----------------------------------------------------------------------------


@dataclass(frozen=True)
class OnNote:
    """음표 하나에 걸친 비브라토. start·end는 그 음표 안에서 실제로 흔들린 구간."""

    vib: Vibrato
    start: float
    end: float

    @property
    def cycles(self) -> float:
        return (self.end - self.start) * self.vib.rate_hz


def on_notes(notes: Sequence, vibs: Iterable[Vibrato]) -> dict[str, list[OnNote]]:
    """음표 id → 그 음표에서 흔들린 구간 (한 음표에 주기 MIN_CYCLES개 이상, 시간순). 확실한 것만."""
    good = [v for v in vibs if v.usable]
    out: dict[str, list[OnNote]] = {}
    for n in notes:
        for v in good:
            x = OnNote(v, max(v.start, n.start), min(v.end, n.end))
            if x.end > x.start and x.cycles >= MIN_CYCLES - 1e-6:
                out.setdefault(n.id, []).append(x)
    return out


def phase(x: OnNote, curve, start: float) -> float:
    """start에서 시작하는 sin(2π·속도·t + 위상)의 위상(0~1)을 곡선에 맞춘다. 곡선이 없거나 모자라면 0."""
    got = _window(curve, start, x.end)
    if got is None or len(got[0]) < 8:
        return 0.0
    t, c = got
    t = t - start
    w = 2 * math.pi * x.vib.rate_hz
    a = np.column_stack([np.ones_like(t), t, t * t, np.sin(w * t), np.cos(w * t)])
    k = np.linalg.lstsq(a, c, rcond=None)[0]
    return (math.atan2(k[4], k[3]) / (2 * math.pi)) % 1.0


def _window(curve, a: float, b: float):
    """(시각, 센트) — 유성 프레임만."""
    if curve is None:
        return None
    i0 = max(0, math.ceil((a - curve.start_time) * curve.frame_rate - 1e-9))
    i1 = min(len(curve.f0_hz), math.ceil((b - curve.start_time) * curve.frame_rate - 1e-9))
    if i1 <= i0:
        return None
    f = np.asarray(curve.f0_hz[i0:i1], dtype=float)
    ok = np.isfinite(f) & (f > 0)
    t = curve.start_time + np.arange(i0, i1) / curve.frame_rate
    return t[ok], 1200 * np.log2(f[ok] / 440.0)


def _fade_out(x: OnNote, note_end: float) -> float:
    """out %. 음표 끝보다 먼저 멎었으면 멎은 때부터 줄어들게."""
    return min(90.0, max(FADE, 100.0 * (note_end - x.end) / (note_end - x.start)))


def still(t: np.ndarray, y: np.ndarray, x: OnNote, note_end: float, fades: bool = True) -> np.ndarray:
    """y(t)에서 x 구간의 흔들림을 덜어 낸 값 (센트). 구간 밖은 그대로다.

    음표의 비브라토는 앞뒤에서 서서히 커지고 줄어든다. 곡선에는 그 나머지(1 - 크기)만큼 남겨 둘을 더하면 원래 폭이 되게 한다.
    fades=False: 나머지도 남기지 않는다 (점을 몇 개만 두는 '단순화한 피치'에서는 나머지 봉우리 하나가 긴 직선을 기울인다).

    먼저 진폭이 서서히 바뀌는 사인을 빼고(속도는 ±12%에서 맞춤), 남은 것은 한 주기 폭으로 고르게 한다. 음이 옮겨 가는 느린 흐름은 남는다."""
    t, y = np.asarray(t, dtype=float), np.asarray(y, dtype=float)
    m = (t >= x.start - 1e-9) & (t <= x.end + 1e-9)
    if m.sum() < 8:
        return y
    s, v = t[m] - x.start, y[m]
    period = 1.0 / x.vib.rate_hz
    best = None
    for k in np.linspace(0.88, 1.12, 13):
        w = 2 * math.pi * x.vib.rate_hz * k
        sn, cs = np.sin(w * s), np.cos(w * s)
        a = np.column_stack([np.ones_like(s), s, s * s, sn, cs, s * sn, s * cs])
        c = np.linalg.lstsq(a, v, rcond=None)[0]
        err = float(((v - a @ c) ** 2).sum())
        if best is None or err < best[0]:
            best = (err, a[:, 3:] @ c[3:])
    rest = v - best[1]
    d = np.abs(s[:, None] - s[None, :]) / period
    k = np.clip(1.0 - d, 0.0, None)
    flat = (k @ rest) / k.sum(axis=1)
    span = note_end - x.start
    w = np.ones(len(s)) if not fades else np.clip(np.minimum(s / (FADE / 100 * span), (note_end - t[m]) / (_fade_out(x, note_end) / 100 * span)), 0.0, 1.0)
    out = y.copy()
    out[m] = v * (1 - w) + flat * w
    return out


# --- USTX ----------------------------------------------------------------------------------


def for_ustx(note, xs: Sequence[OnNote], curve) -> tuple[dict, str] | str:
    """(이 음표의 UVibrato 값, 범위를 넘어 잘린 값의 설명). 적을 수 없으면 이유.

    OpenUtau의 비브라토는 음표에 하나이고 음표 끝까지 간다. 끝나기 한 주기보다 전에 멎은 비브라토는 적을 수 없다."""
    x = max(xs, key=lambda x: x.end)
    v = x.vib
    tail = note.end - x.end
    if tail > 1.0 / v.rate_hz + 1e-6:
        return "음표가 끝나기 전에 멎음"
    span = note.end - x.start
    clamp = lambda a, r: min(r[1], max(r[0], a))  # noqa: E731
    cut = [f"{name} {a:.0f}{unit}를 {clamp(a, r):.0f}{unit}로 줄임" if a > r[1] else f"{name} {a:.0f}{unit}를 {clamp(a, r):.0f}{unit}로 늘림"
           for name, unit, a, r in (("주기", "ms", 1000.0 / v.rate_hz, PERIOD_MS), ("깊이", "센트", v.extent_cents, DEPTH_CENTS)) if not r[0] <= a <= r[1]]
    return {"length": round(100.0 * span / (note.end - note.start), 2), "period": round(clamp(1000.0 / v.rate_hz, PERIOD_MS), 2),
            "depth": round(clamp(v.extent_cents, DEPTH_CENTS), 2), "in": FADE, "out": round(_fade_out(x, note.end), 2),
            "shift": round(100.0 * phase(x, curve, x.start), 2), "drift": 0, "vol_link": 0}, f"OpenUtau 범위를 넘어 {', '.join(cut)}" if cut else ""


def change(x: OnNote, note_id: str, written: bool, why: str = "") -> Change:
    text = f"{x.vib.rate_hz:.1f}Hz, 한쪽 ±{x.vib.extent_cents:.0f}센트"
    return Change("vibrato" if written else "vibrato_skipped", x.start, x.end, (note_id,), text + (f" — {why}" if why else ""))


def tell(rep, vibs: Sequence[Vibrato], written: int, skipped: dict[str, int], how: str) -> None:
    """보고에 적는 한 묶음."""
    unsure = sum(1 for v in vibs if not v.usable)
    if not vibs:
        rep.warnings.append("비브라토 분석 결과가 없어 넣지 않았습니다. '정밀 분석'의 음향 분석을 먼저 실행하세요.")
        return
    rep.info.append(f"비브라토: 분석한 {len(vibs)}곳 중 음표 {written}개에 {how}" + (f", 불확실한 {unsure}곳은 넣지 않음" if unsure else ""))
    for why, n in skipped.items():
        rep.info.append(f"비브라토 {n}곳은 적지 못함: {why}")


# --- MIDI ----------------------------------------------------------------------------------


def sine(x: OnNote, curve, t: np.ndarray) -> np.ndarray:
    """측정한 속도·한쪽 진폭의 사인(반음). 앞뒤 FADE%는 서서히."""
    span = max(1e-6, x.end - x.start)
    u = (t - x.start) / span
    env = np.clip(np.minimum(u, 1 - u) / (FADE / 100.0), 0.0, 1.0)
    return np.sin(2 * math.pi * (x.vib.rate_hz * (t - x.start) + phase(x, curve, x.start))) * env * x.vib.extent_cents / 100.0


# --- 표 -----------------------------------------------------------------------------------

COLUMNS = ("start_s", "end_s", "duration_s", "rate_hz", "period_ms", "extent_cents", "extent_pp_cents", "max_extent_cents", "cycles", "regularity",
           "status", "reason", "measured_from", "pitch_model", "analysis_version")


def row(v: Vibrato) -> list:
    d = v.record()
    return [d["start"], d["end"], d["duration"], d["rate_hz"], "" if d["period_ms"] is None else d["period_ms"], *(d[k] for k in COLUMNS[5:])]


def notes_of(v: Vibrato, notes: Sequence) -> list[str]:
    return [n.id for n in notes if n.end > v.start + 1e-6 and n.start < v.end - 1e-6]
