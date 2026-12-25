"""선택 구간 화음 분석 (v0.7.4). 작업 프로세스에서 실행한다. numpy·scipy만 쓴다.

순서: 앞뒤 문맥(기본 1초)을 붙인 구간 → 프레임별 다중 피치 후보 → 성부 추적(tracking.py) → 성부별 음표 → 구간 밖 잘라 내기.
- 무음 기준은 곡 전체에서 잰다 (구간만 보면 조용한 잡음을 소리로 본다)
- 음표는 문맥까지 포함해 만든 뒤 자른다. 구간 경계에 걸린 음표에는 문맥에서 본 원래 시작·끝을 적는다
- 문맥에만 있는 성부는 결과에 넣지 않는다
- 재발음 경계는 그 성부의 배음만 골라 잰 음량이 떨어졌다가 돌아온 곳만 쓴다. 다른 성부와 겹치지 않는 배음이 모자라면
  섞인 소리의 음량으로 재고 '경계 불확실'로 표시한다
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field, fields, replace

import numpy as np

from amp.core.model import Note, PitchCurve
from amp.engine.dsp.multipitch import HOP, PITCH_SR, candidates, level_reference, stft_mag
from amp.engine.harmony import backends as BK
from amp.engine.harmony import paths as PA
from amp.engine.harmony import tracking as TR
from amp.engine.notes import detect_notes

VERSION = "1"  # 구간 분석 코드 (캐시 키에 들어간다)
NOTES_ALGORITHM = "v4"  # 음표 규칙은 단일 보컬의 detect_notes를 그대로 쓴다
FR = 100.0
PAD_S = 1.0
MIN_REGION_S = 0.3
VOICING_SCORE = "voicing"
SCORE_LABELS = {"": "규칙 점수", VOICING_SCORE: "유성 확률"}
SCORE_NOTES = {"": "0~1, 배음 크기로 만든 값이며 확률이 아님", VOICING_SCORE: "0~1, 모델이 소리가 있다고 본 정도이며 음높이가 맞을 확률이 아님"}
MAX_REGION_S = 300.0
MIN_VOICE_S = 0.15  # 구간 안에서 이보다 짧은 성부는 성부로 만들지 않고 검토 목록에만 남긴다
VOICE_NAMES = "Voice {:02d}"
DIP_DB = 6.0  # 재발음: 성부 음량이 앞뒤보다 이만큼 떨어졌다가 돌아옴
DIP_HALF = 14  # 앞뒤로 비교하는 프레임
SPLIT_STRENGTH = 4.0
BIG_LEAP = 12  # 반음

# 검토 이유 → (설명, 등급: 2 = 불확실, 1 = 검토 필요, 0 = 참고)
REASONS = {
    "low_score": ("점수가 낮음", 2),
    "crossing": ("성부 교차 근처", 1),
    "unison": ("다른 성부와 같은 높이(유니즌)", 1),
    "unison_gap": ("다른 성부와 같은 음을 부르고 있을 수 있음", 2),
    "octave": ("한 옥타브 위 성부가 가려졌을 수 있음", 2),
    "ambiguous": ("어느 성부의 음인지 애매함", 2),
    "short": ("아주 짧은 음", 1),
    "leap": ("한 옥타브가 넘는 도약", 1),
    "boundary": ("시작 경계의 근거가 약함", 1),
    "clipped": ("구간 경계에서 잘림", 0),
    "unassigned": ("성부에 넣지 못한 음", 2),
    "count_change": ("성부 수가 갑자기 바뀜", 1),
    "count_short": ("지정한 성부 수보다 적게 찾음", 2),  # 계산이 아니라 결과를 보고 붙인다 (cautions.region_items)
}


@dataclass(frozen=True)
class HarmonySettings:
    backend: str = BK.DEFAULT
    expected_voices: int | None = None  # None = 자동
    max_voices: int = 4
    sensitivity: str = "normal"  # low / normal / high
    strength: str = "normal"  # weak / normal / strong
    fmin: float = 70.0
    fmax: float = 1100.0

    def normalized(self) -> "HarmonySettings":
        """백엔드가 지원하지 않는 설정은 기본값으로 돌린다 (쓰지 않은 값이 결과·캐시 키에 남지 않게)."""
        b = BK.get(self.backend)
        d = HarmonySettings()
        mv = int(min(b.max_voices, max(1, self.max_voices)))
        ev = None if self.expected_voices is None else int(min(b.max_voices, max(1, self.expected_voices)))
        return replace(self, max_voices=max(mv, ev or 1), expected_voices=ev if "expected_voices" in b.settings else None,
                       sensitivity=self.sensitivity if "sensitivity" in b.settings else d.sensitivity,
                       strength=self.strength if "strength" in b.settings else d.strength)

    def validate(self, models=()) -> None:
        """models: 폴더와 패키지를 확인한 외부 모델의 id. 비우면 내장 방식만 통과한다."""
        b = BK.get(self.backend)
        if not b.ready(models):
            raise ValueError(f"{b.name}은(는) 지금 실행할 수 없습니다: {b.note}")
        if self.sensitivity not in TR.MIN_STEM or self.strength not in TR.GAP_FRAMES:
            raise ValueError("민감도 또는 추적 강도 값이 올바르지 않습니다.")
        if not 40.0 <= self.fmin < self.fmax <= 2000.0:
            raise ValueError("음역이 올바르지 않습니다.")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> "HarmonySettings":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (d or {}).items() if k in names})


@dataclass(frozen=True)
class NoteInfo:
    """음표마다 붙는 분석 정보. 점수는 규칙 점수이며 확률이 아니다. score_kind가 'voicing'이면 모델이 낸 유성 확률의 평균이다 (v0.7.4.4)."""

    score: float | None = None
    reasons: tuple[str, ...] = ()
    clipped: str = ""  # '' / start / end / both: 구간 경계에서 잘린 쪽
    est_start: float | None = None  # 문맥에서 본 원래 시작 (잘렸을 때만)
    est_end: float | None = None
    boundary: str = "rest"  # 시작 경계의 근거: rest(쉬었다 시작) / pitch(높이가 바뀜) / level(성부 음량이 떨어짐) / mixture(섞인 소리)
    score_kind: str = ""  # '' = 규칙 점수, 'voicing' = 모델의 유성 확률

    def to_dict(self) -> dict:
        d = asdict(self)
        d["reasons"] = list(self.reasons)
        if not self.score_kind:
            del d["score_kind"]  # 내장 방식의 저장 내용은 0.7.4.3과 같다
        return d

    @classmethod
    def from_dict(cls, d: dict | None) -> "NoteInfo":
        d = d or {}
        return cls(d.get("score"), tuple(r for r in d.get("reasons") or () if r in REASONS), str(d.get("clipped") or ""),
                   d.get("est_start"), d.get("est_end"), str(d.get("boundary") or "rest"), VOICING_SCORE if d.get("score_kind") == VOICING_SCORE else "")

    def score_text(self) -> str:
        """화면에 적는 점수. 점수가 없으면 ''."""
        return "" if self.score is None else f"{SCORE_LABELS[self.score_kind]} {self.score:.2f}"


@dataclass(frozen=True, eq=False)
class AutoVoice:
    """자동 분석이 만든 성부 하나 (바꾸지 않는다). 배열은 구간 프레임 격자."""

    voice_id: str
    name: str
    f0_hz: np.ndarray
    confidence: np.ndarray
    flags: np.ndarray
    notes: tuple[Note, ...]
    info: dict  # {음표 id: NoteInfo}

    def activity(self) -> np.ndarray:
        return np.isfinite(self.f0_hz)


@dataclass(frozen=True, eq=False)
class RegionResult:
    """한 번의 구간 분석 결과 (바꾸지 않는다)."""

    result_id: str
    start: float
    end: float
    start_frame: int
    voices: tuple[AutoVoice, ...]
    items: tuple[dict, ...] = ()  # 음표에 붙지 않는 검토 항목: {kind, start, end, voice_ids, text}
    settings: HarmonySettings = HarmonySettings()
    meta: dict = field(default_factory=dict)  # 모델·버전·입력 해시·장치·처리 시간·메모리 (실행한 쪽이 채운다)
    frame_rate: float = FR
    raw: dict | None = None  # 모델이 준 원시 배열 (시각 포함). 내장 방식에는 없다 (v0.7.4.3)
    links: dict | None = None  # 성부 연결 검사 (harmony.links, v0.7.4.5): {version, items, failed?}. None이면 검사하지 않은 결과. 결과 파일이 아니라 작업본에 저장한다

    @property
    def frames(self) -> int:
        return len(self.voices[0].f0_hz) if self.voices else int(round((self.end - self.start) * self.frame_rate)) + 1

    def times(self) -> np.ndarray:
        return (self.start_frame + np.arange(self.frames)) / self.frame_rate

    def voice(self, vid: str) -> AutoVoice | None:
        return next((v for v in self.voices if v.voice_id == vid), None)


def _new(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


# --- 재발음 근거 --------------------------------------------------------------------------


def voice_dips(mag: np.ndarray, F: np.ndarray, n_harm: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """성부별 음량 하락 깊이 dB (V, T)와 그 값을 성부만의 배음으로 쟀는지 (V, T). mag: 짧은 창(64ms) 크기 스펙트럼.

    깊이 = 배음마다 '앞뒤 0.14초 최댓값 중 작은 쪽 − 지금 값'을 재서 그 중앙값과, 배음을 합친 음량의 같은 값 중 작은 쪽. 끊어 부르면 배음이 함께 줄지만,
    두 목소리의 맥놀이는 배음마다 때가 달라 중앙값이 작다.
    다른 성부의 배음과 40Hz 안으로 겹치는 배음은 뺀다. 남는 배음이 셋보다 적으면 모든 배음을 쓰고 False로 적는다."""
    from scipy.ndimage import maximum_filter1d

    V, T = F.shape
    nb = mag.shape[0]
    df = PITCH_SR / (2 * (nb - 1))
    out = np.zeros((V, T))
    own = np.zeros((V, T), bool)
    w = DIP_HALF
    for v in range(V):
        on = np.isfinite(F[v])
        for s, e in TR._runs(on):
            f, fr = F[v][s:e], np.arange(s, e)
            if e - s < 6:
                continue
            L = np.full((n_harm, e - s), np.nan)
            clean = np.zeros((n_harm, e - s), bool)
            for h in range(1, n_harm + 1):
                i = np.round(f * h / df).astype(int)
                ok = i < nb - 1
                i = np.clip(i, 1, nb - 2)
                L[h - 1] = np.where(ok, 20 * np.log10(np.maximum(np.maximum(mag[i - 1, fr], mag[i, fr]), mag[i + 1, fr]).astype(float) + 1e-9), np.nan)
                c = ok.copy()
                for o in range(V):
                    if o != v:
                        g = F[o][fr]
                        with np.errstate(invalid="ignore"):
                            k = np.maximum(1, np.round(f * h / g))
                            c &= ~(np.isfinite(g) & (np.abs(k * g - f * h) < 40.0))
                clean[h - 1] = c
            x = np.where(np.isfinite(L), L, -200.0)
            before = maximum_filter1d(x, size=w + 1, axis=1, origin=w // 2, mode="nearest")
            after = maximum_filter1d(x, size=w + 1, axis=1, origin=-(w // 2), mode="nearest")
            peak = np.minimum(before, after)
            D = peak - x
            strong = peak > peak.max(axis=0) - 30.0  # 거의 들리지 않는 배음은 세지 않는다
            enough = (clean & strong).sum(axis=0) >= 3
            use = np.where(enough, clean & strong, strong)
            med = np.nanmedian(np.where(use, D, np.nan), axis=0)
            total = 10 * np.log10(np.maximum((np.where(use, 10 ** (x / 10), 0.0)).sum(axis=0), 1e-20))[None, :]
            drop = np.minimum(maximum_filter1d(total, size=w + 1, axis=1, origin=w // 2, mode="nearest"),
                              maximum_filter1d(total, size=w + 1, axis=1, origin=-(w // 2), mode="nearest")) - total
            out[v, s:e] = np.minimum(med, drop[0])  # 비브라토는 배음 자리가 흔들려 중앙값만 커지므로 합친 음량도 함께 본다
            own[v, s:e] = enough
    return np.nan_to_num(out), own


def rearticulations(dip: np.ndarray, f0: np.ndarray) -> list[tuple[int, float]]:
    """성부 음량이 앞뒤보다 DIP_DB 넘게 떨어졌다가 돌아온 곳: [(가장 작은 프레임, 깊이 dB)]."""
    out: list[tuple[int, float]] = []
    T = len(dip)
    for s, e in TR._runs(dip >= DIP_DB):
        t = s + int(np.argmax(dip[s:e]))
        a, b = max(0, t - DIP_HALF), min(T, t + DIP_HALF + 1)
        if t - a < 5 or b - t < 6 or not np.isfinite(f0[a:b]).mean() > 0.6:
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            c = np.abs(1200 * np.log2(np.nanmedian(f0[a:t]) / np.nanmedian(f0[t + 1:b])))
        if not c <= 80:  # 높이가 바뀌는 곳은 높이 변화가 경계다
            continue
        if out and t - out[-1][0] < 8:
            if dip[t] > out[-1][1]:
                out[-1] = (t, float(dip[t]))
        else:
            out.append((t, float(dip[t])))
    return out


# --- 음표 ---------------------------------------------------------------------------------


def note_params(settings: HarmonySettings):
    """단일 보컬과 같은 음표 규칙. 음역은 백엔드 범위로, 접근음 병합은 끈다 (성부별 온셋이 없어 근거가 부족하다)."""
    from amp.engine.settings import AnalysisSettings

    lo = 69 + 12 * np.log2(settings.fmin / 440.0)
    hi = 69 + 12 * np.log2(settings.fmax / 440.0)
    return replace(AnalysisSettings().note_params(), pitch_low=int(np.floor(lo)), pitch_high=int(np.ceil(hi)),
                   merge_approach=False, no_vocal_ranges=())


def voice_notes(f0: np.ndarray, conf: np.ndarray, flags: np.ndarray, dips, own: np.ndarray, start_frame: int,
                settings: HarmonySettings) -> list[tuple[Note, NoteInfo]]:
    """한 성부의 곡선 → (음표, 분석 정보). 시각은 곡 기준 초."""
    T = len(f0)
    curve = PitchCurve(start_frame / FR, FR, f0.astype(np.float32), np.where(np.isfinite(f0), 1.0, 0.0).astype(np.float32))
    onset = np.zeros(T)
    for t, d in dips:
        onset[t] = SPLIT_STRENGTH + d / 10.0
    params = replace(note_params(settings), split_strength=SPLIT_STRENGTH)
    notes = sorted(detect_notes(curve, onset, params), key=lambda n: n.start)
    out = []
    prev = None
    for n in notes:
        a = int(np.clip(round(n.start * FR) - start_frame, 0, T - 1))
        b = int(np.clip(round(n.end * FR) - start_frame, a + 1, T))
        c, fl = conf[a:b], flags[a:b]
        on = np.isfinite(f0[a:b])
        score = float(np.mean(c[on])) if on.any() else 0.0
        reasons = []
        frac = lambda bit: float(np.mean((fl[on] & bit) > 0)) if on.any() else 0.0  # noqa: E731
        if frac(TR.LOW_SCORE) > 0.5:
            reasons.append("low_score")
        if frac(TR.UNISON) > 0.3:
            reasons.append("unison")
        if frac(TR.CROSSING) > 0.2:
            reasons.append("crossing")
        if frac(TR.AMBIGUOUS) > 0.3:
            reasons.append("ambiguous")
        if frac(TR.OCTAVE) > 0.4:
            reasons.append("octave")
        if n.end - n.start < 0.09:
            reasons.append("short")
        near = [d for t, d in dips if abs(t - a) <= 3]
        if prev is None or n.start - prev.end > 0.03:
            boundary = "rest"
        elif near:
            boundary = "level" if own[max(0, a - 5):a + 6].mean() >= 0.5 else "mixture"
        else:
            boundary = "pitch"
        if boundary == "mixture":
            reasons.append("boundary")
        if prev is not None and n.start - prev.end < 0.5 and abs(n.pitch - prev.pitch) > BIG_LEAP:
            reasons.append("leap")
        out.append((n.with_(confidence=round(score, 3), origin_ids=()), NoteInfo(round(score, 3), tuple(reasons), boundary=boundary)))
        prev = n
    return out


def clip_notes(pairs, start: float, end: float, ctx_start: float, ctx_end: float) -> list[tuple[Note, NoteInfo]]:
    """구간 밖을 자른다. 걸친 음표는 문맥에서 본 원래 경계를 남긴다 (문맥 끝까지 이어지면 원래 경계를 모른다)."""
    out = []
    for n, i in pairs:
        a, b = max(n.start, start), min(n.end, end)
        if b - a < 0.03:
            continue
        cs, ce = n.start < start - 1e-6, n.end > end + 1e-6
        if cs or ce:
            i = replace(i, clipped="both" if cs and ce else "start" if cs else "end",
                        est_start=round(n.start, 3) if cs and n.start > ctx_start + 0.05 else None,
                        est_end=round(n.end, 3) if ce and n.end < ctx_end - 0.05 else None,
                        reasons=(*(r for r in i.reasons if r != "short"), "clipped"))
        out.append((n.with_(start=a, end=b), i))
    return out


# --- 구간 분석 ----------------------------------------------------------------------------


def _track(y16, mag, settings: HarmonySettings, level_ref, progress, is_cancelled) -> TR.Tracked:
    if settings.backend == "harmonic_v1":  # v0.7.0 추적 그대로 (비교용)
        from amp.engine import voices as V

        k = min(3, settings.expected_voices or settings.max_voices)
        c = candidates(y16, k, settings.fmin, settings.fmax, progress, is_cancelled, level_ref=level_ref)
        vs, unc, _un = V.track_voices(c, k)
        F = np.array([v.f0_hz for v in vs]).reshape(len(vs), c.n)
        P = np.array([v.confidence for v in vs]).reshape(len(vs), c.n)
        flags = np.where(unc[None, :] & np.isfinite(F), TR.AMBIGUOUS, 0).astype(np.uint8)
        return TR.Tracked(F, P, flags, [], [], {"estimated_voices": len(vs)})
    k = min(6, settings.max_voices + 1)
    c = candidates(y16, k, settings.fmin, settings.fmax, progress, is_cancelled, limit=6,
                   rel_salience=TR.REL_SALIENCE[settings.sensitivity], level_ref=level_ref, rel_harmonic=TR.REL_HARMONIC)
    return TR.track(c, TR.TrackParams(settings.max_voices, settings.expected_voices, settings.sensitivity, settings.strength), mag)


def analyze_segment(y16: np.ndarray, first_frame: int, start: float, end: float, settings: HarmonySettings,
                    level_ref: float | None = None, progress=None, is_cancelled=None) -> RegionResult:
    """y16: first_frame부터 시작하는 문맥 포함 16kHz 소리. start·end: 분석할 구간 (곡 기준 초)."""
    settings.validate()
    settings = settings.normalized()
    report = progress or (lambda f, m: None)
    mag = stft_mag(y16)
    tr = _track(y16, mag, settings, level_ref, lambda f, m: report(0.05 + 0.75 * f, m), is_cancelled)
    events, line = [], None
    if settings.backend == "harmonic_v3":  # v2의 결과에서 성부만 다시 잇는다 (v0.7.4.3)
        report(0.81, "성부가 만나는 자리를 비교하는 중")
        events = PA.compare(tr, y16, is_cancelled)
        tr, line = PA.apply(tr, events)
    if is_cancelled and is_cancelled():
        from amp.core.errors import AnalysisCancelled

        raise AnalysisCancelled("화음 분석을 취소했습니다.")
    report(0.85, "성부별 음표를 만드는 중")
    V, T = tr.f0_hz.shape
    g0 = int(np.ceil(start * FR - 1e-6))
    g1 = int(np.floor(end * FR + 1e-6)) + 1
    a, b = max(0, g0 - first_frame), min(T, g1 - first_frame)
    dips, own = voice_dips(stft_mag(y16, 1024)[:, :T], tr.f0_hz) if V else (np.zeros((0, T)), np.zeros((0, T), bool))
    ctx0, ctx1 = first_frame / FR, (first_frame + T - 1) / FR
    voices, items = [], []
    for v in range(V):
        f0, conf, flags = tr.f0_hz[v], tr.confidence[v], tr.flags[v]
        pairs = voice_notes(f0, conf, flags, rearticulations(dips[v], f0), own[v], first_frame, settings)
        pairs = clip_notes(pairs, start, end, ctx0, ctx1)
        inside = np.isfinite(f0[a:b])
        if inside.sum() < MIN_VOICE_S * FR or not pairs:
            if inside.any():
                fr = np.flatnonzero(inside)
                items.append({"kind": "unassigned", "start": (g0 + fr[0]) / FR, "end": (g0 + fr[-1] + 1) / FR, "voice_ids": [],
                              "pitch": float(np.nanmedian(69 + 12 * np.log2(f0[a:b][inside] / 440.0)))})
            continue
        voices.append((float(np.nanmedian(f0[a:b])), v, pairs))
    voices.sort(key=lambda x: -x[0])
    out = []
    id_of = {}
    for n, (_m, v, pairs) in enumerate(voices, 1):
        vid = _new("v")
        id_of[v] = vid
        out.append(AutoVoice(vid, VOICE_NAMES.format(n), tr.f0_hz[v][a:b].astype(np.float32),
                             tr.confidence[v][a:b].astype(np.float32), tr.flags[v][a:b].astype(np.uint8),
                             tuple(p[0] for p in pairs), {p[0].id: p[1] for p in pairs}))
    for s, e, cents, score in tr.unassigned:
        if e >= a and s < b and min(e, b - 1) - max(s, a) >= 8:
            items.append({"kind": "unassigned", "start": (first_frame + max(s, a)) / FR, "end": (first_frame + min(e, b - 1) + 1) / FR,
                          "voice_ids": [], "pitch": round(cents / 100.0, 2), "score": round(score, 3)})
    items += _flag_items(tr, id_of, a, b, first_frame)
    items += _count_changes(tr.f0_hz[:, a:b], g0)
    if line is not None:
        items += PA.items(events, line, id_of, a, b, first_frame, FR)
    items.sort(key=lambda x: (x["start"], x["kind"]))
    info = {**tr.info, "algorithm": {"tracking": TR.VERSION, "analysis": VERSION, "notes": NOTES_ALGORITHM},
            "context": [round(ctx0, 3), round(ctx1, 3)]}
    report(1.0, "화음 분석 완료")
    return RegionResult(_new("r"), float(start), float(end), g0, tuple(out), tuple(items), settings, {"info": info})


def _flag_items(tr: TR.Tracked, id_of: dict, a: int, b: int, first: int) -> list[dict]:
    """음표가 없는 곳의 표시(유니즌으로 비었을 수 있음)와 옥타브 의심 구간."""
    out = []
    for v, vid in id_of.items():
        for bit, kind, need in ((TR.UNISON_GAP, "unison_gap", 8), (TR.OCTAVE, "octave", 20)):
            for s, e in TR._runs((tr.flags[v][a:b] & bit) > 0):
                if e - s >= need:
                    out.append({"kind": kind, "start": (first + a + s) / FR, "end": (first + a + e) / FR, "voice_ids": [vid]})
    return out


def _count_changes(F: np.ndarray, g0: int) -> list[dict]:
    """0.3초보다 짧게 성부 수가 바뀌었다가 돌아오는 곳 (진짜 성부 추가·이탈보다 검출 오류일 때가 많다)."""
    if F.size == 0:
        return []
    n = np.isfinite(F).sum(axis=0)
    d = np.flatnonzero(np.diff(n)) + 1
    edges = np.r_[0, d, len(n)]
    out = []
    for i in range(1, len(edges) - 2):
        s, e = int(edges[i]), int(edges[i + 1])
        before, now, after = n[s - 1], n[s], n[e]
        if 8 <= e - s < 30 and before == after and now != before and before > 0 and now > 0:
            out.append({"kind": "count_change", "start": (g0 + s) / FR, "end": (g0 + e) / FR, "voice_ids": [],
                        "counts": [int(before), int(now)]})
    return out


def check_region(start: float, end: float, duration: float) -> tuple[float, float]:
    """구간을 곡 안으로 맞춘다. 너무 짧거나 길면 ValueError (화면에 그대로 보여 줄 문장)."""
    a, b = sorted((float(start), float(end)))
    a, b = max(0.0, a), min(float(duration), b)
    if b - a < MIN_REGION_S - 1e-6:
        raise ValueError(f"구간이 너무 짧습니다. {MIN_REGION_S:g}초 이상 선택하세요.")
    if b - a > MAX_REGION_S + 1e-6:
        raise ValueError(f"구간이 너무 깁니다. {MAX_REGION_S / 60:g}분 이하로 나눠 분석하세요.")
    return a, b


def _read_range(total: int, sr: int, a: float, b: float) -> tuple[int, int, int]:
    """[a, b]초를 분석할 때 읽는 첫 격자 프레임과 원본 샘플 범위 [i0, i1)."""
    f0 = max(0, int(np.floor((a - PAD_S) * FR)))
    f1 = int(np.ceil((b + PAD_S) * FR))
    return f0, int(round(f0 / FR * sr)), min(total, int(round(f1 / FR * sr)) + 1)


def window_info(total: int, sr: int, shape: tuple, start: float, end: float) -> dict:
    """결과에 남기는 입력 범위 (v0.7.4.3): 원본 샘플 기준 반열린 구간, 앞뒤 문맥까지 읽은 범위, 채널과 분석 샘플레이트."""
    from amp.engine.dsp.pitch import PITCH_SR

    a, b = check_region(start, end, total / sr)
    _f, i0, i1 = _read_range(total, sr, a, b)
    return {"sample_rate": int(sr), "selection": [int(round(a * sr)), min(total, int(round(b * sr)))], "read": [i0, i1], "padding": [0, 0],
            "channels": int(shape[1]) if len(shape) > 1 else 1, "downmix": "mean", "analysis_rate": int(PITCH_SR)}


def analyze_array(y: np.ndarray, sr: int, settings: HarmonySettings = HarmonySettings(), start: float | None = None,
                  end: float | None = None, progress=None, is_cancelled=None) -> RegionResult:
    """곡 전체 모노 소리에서 [start, end] 구간을 분석한다. 구간을 비우면 전체."""
    from amp.engine.dsp.pitch import to_pitch_sr

    y = np.asarray(y, dtype=np.float32)
    dur = len(y) / sr
    a, b = check_region(0.0 if start is None else start, dur if end is None else end, dur)
    ref = level_reference(y, sr)
    f0, i0, i1 = _read_range(len(y), sr, a, b)
    seg = to_pitch_sr(y[i0:i1], sr)
    return analyze_segment(seg, f0, a, b, settings, ref, progress, is_cancelled)
