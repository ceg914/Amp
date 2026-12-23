"""음향 분석 실행·저장 (v0.7.0 Phase 3). Qt 비의존.

입력: 분석 소스(보컬 등)의 pYIN 프레임(보컬 분석과 같은 캐시) + 프레임 음향 지표(작업 프로세스) + 화면 쪽에서 넘긴
음표·가사 음절 시작·멜리스마 구간(분석 시점의 스냅샷).
결과 파일 (analysis/): vibrato.json · breath.json · phonation.json · boundaries.json · acoustic_features.npz.
모두 공통 머리말(meta)을 두고, 소스가 바뀌면 stale로 표시한다(지우지 않음). 호흡·프레이즈 사용자 수정(overrides)은
다시 분석해도 남긴다. 음표·가사·피치 곡선은 바꾸지 않는다.

v0.7.2
- 목적별 피치 소스(pitch_policy): 비브라토·발성 경계·피치 이동마다 다른 피치 결과를 쓸 수 있다. 저장한 모델 결과를 다시 쓰고
  (pitch_runs), 분리·가사 인식은 다시 하지 않는다. only를 주면 그 분석과 딸린 분석만 다시 하고 나머지는 그대로 둔다
- 고른 모델을 쓸 수 없으면 pYIN으로 하고 이유를 머리말(status_reason)과 dependencies에 적는다
- 비브라토는 파형 측정(v2), 호흡은 대역별 잡음 바닥(v2)이 기본. 호흡 v1은 고를 수 있다
- 저장하기 전에 분석 방법·모델·입력이 달라졌으면 이전 파일을 analysis/history/에 남긴다 (지우지 않음)
- 호흡 확정·제외는 시간 구간으로 다시 잇는다 (번호는 검출 순서라 다시 분석하면 다른 숨을 가리킨다)
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from amp.core import result_meta as RM
from amp.engine import pitch_policy as PP
from amp.engine.acoustics import breath as B
from amp.engine.acoustics import breath2 as B2
from amp.engine.acoustics import onsets as O
from amp.engine.acoustics import phonation as P
from amp.engine.acoustics import vibrato as VB

FILES = {"vibrato": "vibrato.json", "breath": "breath.json", "phonation": "phonation.json",
         "boundaries": "boundaries.json"}
FEATURES_NPZ = "acoustic_features.npz"
HISTORY_DIR = "history"
BREATH_VERSIONS = {"2": "v2 대역별 잡음 바닥 (반주가 남은 보컬에도)", "1": "v1 전체 음량 기준 (v0.7.1까지)"}
PURPOSE_OF = {"vibrato": "vibrato", "phonation": "pitch_change", "boundaries": "onsets"}
SCHEMAS = {k: f"sonatlas.{k}" for k in FILES}
SCHEMA_VERSION = 2  # 2: 비브라토 measured_from 등, 호흡 근거·다른 소리·짝 없는 표시 (1은 그대로 읽는다)


@dataclass
class Snapshot:
    """분석 시점의 음표·가사 (화면 스레드에서 만들어 넘긴다)."""

    notes: list = field(default_factory=list)
    syllable_starts: list | None = None
    melisma: list = field(default_factory=list)  # (시작, 끝, 음절 id)
    voice_overlaps: list = field(default_factory=list)  # (시작, 끝) 다중 보컬 결과에서 두 성부가 함께 소리 낸 구간


@dataclass
class AcousticResult:
    vibrato: list
    vibrato_summary: dict
    frame_classes: list  # [(분류, 시작초, 끝초)] 이어진 구간
    breaths: list
    phrases: list
    breath_summary: dict
    events: list
    note_metrics: list
    phrase_metrics: list
    boundaries: list
    meta: dict = field(default_factory=dict)  # 종류 → ResultMeta
    overrides: dict = field(default_factory=dict)
    syllable_starts: list | None = None
    sounds: list = field(default_factory=list)  # 숨이 아닌 소리 (무성 자음·잡음 후보·모름, 호흡 v2)
    breath_unmatched: list = field(default_factory=list)  # 짝을 못 찾은 사용자 제외 표시
    breath_version: str = "1"

    def pitch_source(self, kind: str) -> dict:
        """이 결과가 쓴 피치 (model_id, pitch_run_id, 요청한 모델과 다르면 이유)."""
        m = self.meta.get(kind)
        return dict((m.dependencies or {}).get("pitch") or {}) if m is not None else {}


def _class_runs(cls, fr):
    out = []
    if len(cls) == 0:
        return out
    start = 0
    for i in range(1, len(cls) + 1):
        if i == len(cls) or cls[i] != cls[start]:
            out.append((str(cls[start]), round(start / fr, 3), round(i / fr, 3)))
            start = i
    return out


def analyze(f0_hz, feat: dict, snap: Snapshot, frame_rate: float = 100.0, overrides: dict | None = None,
            vib_settings: VB.VibratoSettings | None = None, breath_settings: B.BreathSettings | None = None, *,
            vibrato: list | None = None, breath: tuple | None = None, onset_f0=None, event_f0=None):
    """계산만 (저장하지 않음). 시험·화면 미리 보기에서도 쓴다.

    vibrato(구간 목록)·breath((프레임 분류, 숨 목록))를 주면 그것을 쓰고, 없으면 f0와 지표로 v1 방식 계산을 한다.
    onset_f0·event_f0: 발성 경계·피치 이동에 쓸 곡선 (없으면 f0)."""
    f0 = np.asarray(f0_hz, dtype=np.float64)
    voiced = np.isfinite(f0)
    onsets = sorted(n.start for n in snap.notes)
    vib = VB.analyze_curve(f0, frame_rate, 0.0, vib_settings, onsets or None) if vibrato is None else vibrato
    if snap.voice_overlaps:
        VB.mark_overlaps(vib, snap.voice_overlaps)
    cls, breaths = B.classify(feat, voiced, frame_rate, breath_settings) if breath is None else breath
    ef = f0 if event_f0 is None else np.asarray(event_f0, dtype=np.float64)
    of = f0 if onset_f0 is None else np.asarray(onset_f0, dtype=np.float64)
    plist = B.phrases(cls, breaths, frame_rate, breath_settings, snap.syllable_starts)
    ov = dict(overrides or {})
    if ov:
        breaths, plist = B.apply_overrides(breaths, plist, ov)
    events = P.detect_events(ef, frame_rate, snap.notes, vib, snap.melisma)
    nm = P.span_metrics(feat, f0, [(n.start, n.end, n.id) for n in sorted(snap.notes, key=lambda n: n.start)], frame_rate)
    pm = P.span_metrics(feat, f0, [(p.start, p.end, p.phrase_id) for p in plist], frame_rate)
    bnd = O.analyze(snap.notes, of, feat["rms_db"], frame_rate) if snap.notes else []
    return AcousticResult(vib, VB.summary(vib), _class_runs(cls, frame_rate), breaths, plist,
                          B.summary(cls, breaths, plist, frame_rate), events, nm, pm, bnd, overrides=ov,
                          syllable_starts=list(snap.syllable_starts) if snap.syllable_starts is not None else None)


def breath_from_detail(d: dict, feat: dict, frame_rate: float = 100.0) -> tuple[np.ndarray, list, list]:
    """호흡 v2 작업 결과 → (프레임 분류, 숨 목록, 숨이 아닌 소리)."""
    n = len(feat["rms_db"])
    cls = np.full(n, "unknown", dtype=object)
    for a, b in d["quiet"]:
        cls[a:b] = "silence"
    for a, b in d["vocal"]:
        cls[a:b] = "voiced"
    breaths, sounds = [], []
    for e in d["events"]:
        a, b = round(e["start"] * frame_rate), round(e["end"] * frame_rate)
        cls[a:b] = e["kind"]
        sl = slice(a, max(a + 1, b))
        e = {**e, "level_db": round(float(np.percentile(feat["rms_db"][sl], 90)), 2)}  # v1과 같은 기준: 전체 대역 RMS의 90% 값 (표시용, 판정과 무관)
        if e["kind"] == "breath_candidate":
            breaths.append(B.Breath(f"b{len(breaths) + 1}", e["start"], e["end"], e["level_db"], float(np.median(feat["flatness"][sl])),
                                    float(np.median(feat["hf_ratio"][sl])), e["score"], "candidate", e["snr_db"], list(e["reasons"])))
        else:
            sounds.append(e)
    return cls, breaths, sounds


def _purpose_curves(req, store_dir, policy: PP.PitchPolicy, purposes, runner, report, token, base, base_info) -> dict:
    """목적 → (f0, 출처 dict). 모델마다 한 번만 읽거나 계산한다. 못 쓰면 pYIN으로 하고 이유를 적는다."""
    from dataclasses import replace as _replace

    from amp.engine import pitch_runs as PR

    n = len(base)
    pyin_key = PR.run_key("pyin", req.inp, PR.settings_for("pyin", req.fmin, req.fmax, None), None)
    pyin_dep = {"model_id": "pyin", "model_version": str(base_info.get("librosa", ""))[:16], "pitch_run_id": pyin_key,
                "confidence_kind": PR.CONFIDENCE_KINDS["pyin"], "frame_interval_ms": 10}
    got: dict[str, tuple] = {"pyin": (base, pyin_dep)}
    models = [m for m in policy.models(purposes) if m != "pyin"]
    for i, mid in enumerate(models):
        sub = lambda f, m, i=i: report((i + f) / max(1, len(models)), m)  # noqa: E731
        if mid == PP.COMPOSITE:
            from amp.compare import adaptive as AD

            run_ = AD.composite_run(PR.PitchRunStore(store_dir), req.inp, policy, base)
            why = "" if run_ is not None else "구간별로 고른 모델이 없습니다"
        else:
            out = PR.run_models(_replace(req, models=(mid,)), runner, sub, token)
            if out.cancelled:
                from amp.core.errors import AnalysisCancelled

                raise AnalysisCancelled
            run_ = out.runs[0] if out.runs else None
            why = out.failed.get(mid, "")
        extra = {"regions_hash": RM.settings_hash({"r": [r.to_dict() for r in policy.regions]})} if mid == PP.COMPOSITE else {}
        if run_ is None:
            got[mid] = (base, {**pyin_dep, "requested_model": mid, "fallback_reason": why or "결과를 만들지 못했습니다", **extra})
            continue
        f, v, _c = run_.window(0, n)  # 100fps 같은 격자. 무성·범위 밖은 비워 둔다 (이어 붙이지 않음)
        got[mid] = (np.where(v, f, np.nan).astype(np.float64),
                    {"model_id": mid, "model_version": run_.meta.model_version, "pitch_run_id": run_.run_id,
                     "confidence_kind": run_.confidence_kind, "frame_interval_ms": round(1000.0 / run_.frame_rate, 3),
                     "device": str(run_.info.get("device", "")), "end_offset_frames": int(run_.end_frame - n), **extra})
    return {p: got.get(policy.model_for(p), got["pyin"]) for p in purposes}


def run(inp, analysis_dir: str | Path, runner, snap: Snapshot, cache_root: str | None = None, progress=None,
        token=None, numba_cache_dir: str | None = None, policy: PP.PitchPolicy | None = None, device: str = "auto",
        breath_version: str = "2", only: tuple | None = None) -> AcousticResult:
    """only: 다시 할 분석 ("vibrato", "breath", "onsets", "pitch_change"). None이면 전부. 이전 결과가 같은 소리의 것일 때만 부분 실행."""
    from amp.engine import pitch_runs as PR

    report = progress or (lambda f, m: None)
    d = Path(analysis_dir)
    policy = policy or PP.load(d)
    req = PR.PitchRunRequest(inp, str(d), ("pyin",), device=device, cache_root=cache_root, numba_cache_dir=numba_cache_dir)
    old = load(d)
    if old is not None and any(m.status == RM.STALE or m.source_audio_hash != inp.source_sha256 or m.input_hash != inp.input_hash
                               for m in old.meta.values()):
        only = None
    if old is None or len(old.meta) < len(FILES):
        only = None
    todo = {"vibrato", "breath", "onsets", "pitch_change"} if only is None else set(only)
    if "vibrato" in todo:
        todo.add("pitch_change")  # 피치 이동 사건이 비브라토 구간을 뺀다
    with tempfile.TemporaryDirectory(prefix="sonatlas-ac-") as scratch:
        sc = Path(scratch)
        f0, _conf, _v, pinfo = PR._pyin(req, runner, lambda f, m: report(0.3 * f, m), token, sc)  # noqa: SLF001
        curves = _purpose_curves(req, d, policy, tuple(p for p in ("vibrato", "onsets", "pitch_change") if p in todo), runner,
                                 lambda f, m: report(0.3 + 0.3 * f, m), token, np.asarray(f0, dtype=np.float64), pinfo)
        np.savez_compressed(sc / "f0.npz", f0_hz=f0)
        jobs = []
        if "vibrato" in todo:
            np.savez_compressed(sc / "vib.npz", f0_hz=curves["vibrato"][0].astype(np.float32))
            jobs.append({"kind": "vibrato", "id": "vibrato", "f0_npz": str(sc / "vib.npz"), "onsets": sorted(n.start for n in snap.notes)})
        if "breath" in todo and breath_version == "2":
            jobs.append({"kind": "breath", "id": "breath", "f0_npz": str(sc / "f0.npz")})
        feat = None if only is None else _load_features(d, len(f0))
        out = sc / "feat"
        out.mkdir()
        runner("acoustic_features", {"input": inp.path, "f0_npz": str(sc / "f0.npz"), "out_dir": str(out), "jobs": jobs,
                                     "features": feat is None},
               lambda f, m: report(0.6 + 0.25 * f, m), token, numba_cache_dir)
        if feat is None:
            with np.load(out / "features.npz", allow_pickle=False) as z:
                feat = {k: z[k].astype(np.float64) for k in z.files}
        detail = json.loads((out / "detail.json").read_text(encoding="utf-8")) if jobs else {}
    report(0.88, "비브라토·호흡·발성·경계 정리 중")
    vib = [VB.VibratoSegment(**s) for s in detail["vibrato"]] if "vibrato" in detail else (old.vibrato if old is not None and "vibrato" not in todo else None)
    sounds, br = [], None
    if "breath" not in todo:
        br, sounds, breath_version = (classes_array(old.frame_classes), _auto_breaths(old)), old.sounds, old.breath_version
    elif "breath" in detail:
        cls, found, sounds = breath_from_detail(detail["breath"], feat)
        br = (cls, found)
    else:
        br = B.classify(feat, np.isfinite(np.asarray(f0, dtype=np.float64)))
    ov, unmatched = dict(old.overrides) if old is not None else {}, []
    if old is not None:  # 사용자 확정·제외를 시간으로 다시 잇는다
        status, restored, unmatched = B.rematch(br[1], B.user_marks(old.breaths, ov, old.breath_unmatched))
        ov.pop("breath_status", None)
        if status:
            ov["breath_status"] = status
        br = (br[0], sorted(br[1] + restored, key=lambda b: b.start))
    get = lambda p: curves[p][0] if p in curves else None  # noqa: E731
    res = analyze(f0, feat, snap, 100.0, ov, vibrato=vib, breath=br, onset_f0=get("onsets"), event_f0=get("pitch_change"))
    res.sounds, res.breath_unmatched, res.breath_version = sounds, unmatched, breath_version
    metas = {}
    for kind in FILES:
        purpose = PURPOSE_OF.get(kind)
        if (purpose or "breath") not in todo:
            metas[kind] = old.meta[kind]
            if kind == "boundaries":
                res.boundaries = old.boundaries
            continue
        f_, dep = curves[purpose] if purpose else (None, {"model_id": "pyin"})
        if purpose is None:  # 호흡의 노래 판정은 pYIN 유성 + 크기
            dep = {"model_id": "pyin", "pitch_run_id": PR.run_key("pyin", inp, PR.settings_for("pyin", req.fmin, req.fmax, None), None),
                   "model_version": str(pinfo.get("librosa", ""))[:16]}
        settings = {"vibrato": VB.VibratoSettings().to_dict(),
                    "breath": B2.Breath2Settings().to_dict() if breath_version == "2" else B.BreathSettings().to_dict()}.get(kind, {})
        reason, status = "", RM.COMPLETED
        if kind == "boundaries" and not snap.notes:
            reason, status = "음표가 없어 경계를 재지 않았습니다.", RM.UNCERTAIN
        elif dep.get("fallback_reason"):
            label = PR.MODEL_LABELS.get(dep["requested_model"], dep["requested_model"])
            reason = f"{label}을(를) 쓰지 못해 pYIN으로 분석했습니다: {dep['fallback_reason']}"
        deps = {"pitch": dep}
        if kind == "phonation":
            deps["vibrato"] = {"analysis_version": VB.ANALYSIS_VERSION}
        metas[kind] = RM.make_meta(SCHEMAS[kind], SCHEMA_VERSION, inp.source_sha256, input_kind=inp.kind,
                                   input_id=inp.input_id, input_hash=inp.input_hash, model_id=f"{dep['model_id']}+dsp",
                                   model_version=str(dep.get("model_version", "")),
                                   analysis_version={"vibrato": VB.ANALYSIS_VERSION, "breath": breath_version,
                                                     "phonation": P.ANALYSIS_VERSION,
                                                     "boundaries": O.ANALYSIS_VERSION}[kind],
                                   analysis_settings=settings, status=status, status_reason=reason, dependencies=deps)
    res.meta = metas
    archive(d, metas)
    save(d, res, feat if only is None else None)
    report(1.0, "음향 분석 완료")
    return res


def _auto_breaths(res: AcousticResult) -> list:
    """저장한 결과에서 자동으로 찾은 숨만 (상태를 후보로 되돌림). u = 직접 더한 것, m = 확정해서 되살린 것."""
    from dataclasses import asdict

    return [B.Breath(**{**asdict(b), "status": "candidate"}) for b in res.breaths if b.breath_id[:1] not in ("u", "m")]


def _load_features(d: Path, n: int) -> dict | None:
    try:
        with np.load(d / FEATURES_NPZ, allow_pickle=False) as z:
            feat = {k: z[k].astype(np.float64) for k in z.files}
        return feat if abs(len(feat["rms_db"]) - n) <= 3 else None
    except (OSError, ValueError, KeyError):
        return None


def _identity(meta: dict | None) -> tuple:
    m = RM.meta_from_dict(meta)
    return () if m is None else (m.model_id, m.model_version, m.analysis_version, m.settings_hash, m.source_audio_hash, m.input_hash)


def archive(analysis_dir: str | Path, metas: dict) -> list[Path]:
    """새 결과로 바꾸기 전에, 분석 방법·모델·입력이 달라지는 파일을 history/에 복사해 둔다. 지우지 않는다."""
    import shutil

    d = Path(analysis_dir)
    out = []
    for kind, name in FILES.items():
        p = d / name
        try:
            j = json.loads(p.read_text(encoding="utf-8"))
        except FileNotFoundError:
            continue
        except (OSError, ValueError):
            j = {}
        new = metas.get(kind)
        if new is not None and _identity(j.get("meta")) == _identity(new.to_dict()):
            continue
        stamp = str((j.get("meta") or {}).get("created_at") or "unknown").replace(":", "").replace("+0000", "Z")[:20]
        h = d / HISTORY_DIR
        h.mkdir(exist_ok=True)
        dst, k = h / f"{kind}-{stamp}.json", 2
        while dst.exists():
            dst, k = h / f"{kind}-{stamp}-{k}.json", k + 1
        shutil.copy2(p, dst)
        out.append(dst)
    return out


def save(analysis_dir: str | Path, res: AcousticResult, feat: dict | None = None) -> None:
    from amp.core.fileio import atomic_write_json

    d = Path(analysis_dir)
    d.mkdir(parents=True, exist_ok=True)
    if feat is not None:
        fd, tmp = tempfile.mkstemp(prefix=".tmp-", suffix=".npz", dir=d)
        import os

        os.close(fd)
        try:
            with open(tmp, "wb") as f:
                np.savez_compressed(f, **{k: np.asarray(v, dtype=np.float32) for k, v in feat.items()})
            os.replace(tmp, d / FEATURES_NPZ)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
    m = lambda k: res.meta[k].to_dict() if k in res.meta else None  # noqa: E731
    head = lambda k: {"schema": SCHEMAS[k], "schema_version": SCHEMA_VERSION, "meta": m(k)}  # noqa: E731
    atomic_write_json(d / FILES["vibrato"], {**head("vibrato"), "summary": res.vibrato_summary,
                                             "segments": [s.to_dict() for s in res.vibrato],
                                             "extent_definition": "extent_cents = 한쪽 진폭, extent_pp_cents = 봉우리 간 폭. "
                                                                  "measured_from: waveform = 원본 파형, curve = 피치 모델 곡선"})
    atomic_write_json(d / FILES["breath"], {**head("breath"), "summary": res.breath_summary,
                                            "frame_classes": res.frame_classes,
                                            "breaths": [b.to_dict() for b in res.breaths],
                                            "phrases": [p.to_dict() for p in res.phrases], "overrides": res.overrides,
                                            "other_sounds": res.sounds, "breath_unmatched": res.breath_unmatched,
                                            "breath_version": res.breath_version,
                                            "score_note": "score는 규칙 점수이며 확률이 아닙니다.",
                                            "syllable_starts": res.syllable_starts})
    atomic_write_json(d / FILES["phonation"], {**head("phonation"), "events": [e.to_dict() for e in res.events],
                                               "note_metrics": [x.to_dict() for x in res.note_metrics],
                                               "phrase_metrics": [x.to_dict() for x in res.phrase_metrics],
                                               "note": "분리 과정에서 음색·배음이 바뀔 수 있습니다. 이 지표만으로 흉성·두성·"
                                                       "믹스보이스·성대 상태를 정하지 않습니다."})
    atomic_write_json(d / FILES["boundaries"], {**head("boundaries"), "notes": [b.to_dict() for b in res.boundaries],
                                                "applied": False,
                                                "note": "음표·가사에 자동으로 적용하지 않습니다 (교정 제안으로만)."})


def load(analysis_dir: str | Path) -> AcousticResult | None:
    d = Path(analysis_dir)
    try:
        raw = {k: json.loads((d / name).read_text(encoding="utf-8")) for k, name in FILES.items()}
    except (OSError, ValueError):
        return None
    if any(raw[k].get("schema") != SCHEMAS[k] or int(raw[k].get("schema_version", 0)) > SCHEMA_VERSION for k in FILES):
        return None
    try:
        vib = [VB.VibratoSegment(**{k: v for k, v in s.items() if k != "duration"}) for s in raw["vibrato"]["segments"]]
        br = raw["breath"]
        breaths = [B.Breath(**b) for b in br["breaths"]]
        plist = [B.Phrase(**{k: v for k, v in p.items() if k != "duration"}) for p in br["phrases"]]
        events = [P.PitchEvent(**{k: v for k, v in e.items() if k != "duration"}) for e in raw["phonation"]["events"]]
        nm = [P.SpanMetrics(**x) for x in raw["phonation"]["note_metrics"]]
        pm = [P.SpanMetrics(**x) for x in raw["phonation"]["phrase_metrics"]]
        bnd = [O.NoteBoundary(**b) for b in raw["boundaries"]["notes"]]
    except (TypeError, KeyError):
        return None
    metas = {k: RM.meta_from_dict(raw[k].get("meta")) for k in FILES}
    return AcousticResult(vib, raw["vibrato"].get("summary", {}), [tuple(x) for x in br.get("frame_classes", [])],
                          breaths, plist, br.get("summary", {}), events, nm, pm, bnd,
                          {k: v for k, v in metas.items() if v is not None}, dict(br.get("overrides") or {}),
                          br.get("syllable_starts"), list(br.get("other_sounds") or []), list(br.get("breath_unmatched") or []),
                          str(br.get("breath_version") or "1"))


def classes_array(runs_, frame_rate: float = 100.0) -> np.ndarray:
    n = int(round(max((e for _c, _s, e in runs_), default=0.0) * frame_rate))
    out = np.full(n, "unknown", dtype=object)
    for c, s, e in runs_:
        out[int(round(s * frame_rate)):int(round(e * frame_rate))] = c
    return out


def save_overrides(analysis_dir: str | Path, overrides: dict) -> AcousticResult | None:
    """호흡·프레이즈 사용자 수정만 바꿔 저장 (비브라토·발성·경계 결과는 그대로). 수정을 반영한 결과를 돌려준다.
    자동 호흡 후보는 상태를 되돌린 뒤 수정을 다시 적용하고, 프레이즈는 그 호흡 상태로 다시 나눈다(직접 정한 프레이즈가 있으면 그것)."""
    from dataclasses import asdict

    res = load(analysis_dir)
    if res is None:
        return None
    st = overrides.get("breath_status") or {}
    keep = [B.Breath(**{**asdict(b), "status": "candidate"}) for b in res.breaths if b.breath_id.startswith("m") and b.breath_id in st]
    auto = sorted(_auto_breaths(res) + keep, key=lambda b: b.start)
    cls = classes_array(res.frame_classes)
    breaths, _ = B.apply_overrides(auto, [], {k: v for k, v in overrides.items() if k != "phrases"})
    plist = B.phrases(cls, breaths, 100.0, None, res.syllable_starts)
    if overrides.get("phrases"):
        _b, plist = B.apply_overrides([], plist, {"phrases": overrides["phrases"]})
    res.breaths, res.phrases, res.overrides = breaths, plist, dict(overrides)
    res.breath_summary = B.summary(cls, breaths, plist)
    save(analysis_dir, res)
    return res


def mark_stale(analysis_dir: str | Path, current_source_id: str, source_sha256: str) -> list[str]:
    """분석 소스가 바뀌었으면 각 파일 머리말을 stale로 (결과는 지우지 않음)."""
    from amp.core.fileio import atomic_write_json

    d = Path(analysis_dir)
    changed = []
    for k, name in FILES.items():
        p = d / name
        try:
            j = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        m = RM.meta_from_dict(j.get("meta"))
        if m is None:
            continue
        m2 = RM.mark_stale_if_changed(m, source_sha256, current_source_id)
        if m2 is not m:
            j["meta"] = m2.to_dict()
            atomic_write_json(p, j)
            changed.append(k)
    return changed
