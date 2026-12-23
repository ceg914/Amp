"""피치 결과 교차 검증 (v0.7.2 Feature D). Qt 비의존, 결과를 바꾸지 않는다.

같은 소리를 분석한 두 개 이상의 피치 결과를 견줘 '서로 다른 구간'을 찾는다. 모델끼리 다르다는 뜻이지 어느 쪽이 틀렸다는
뜻이 아니다. 신뢰도는 모델마다 뜻이 달라 평균 내지 않는다.

- only_one 한 모델만 유성 · voicing 유성 판정 불일치 (모델 셋 이상일 때)
- pitch 둘 이상 유성인데 50센트 넘게 차이 · octave 옥타브(1200±150센트) 차이
- spike 한 모델만 60ms 이하로 200센트 넘게 튐 · transition 음이 바뀌는 시점이 40ms 넘게 다름
- vibrato 같은 비브라토의 폭이 10센트·25% 넘게 다름 (모델 곡선으로 잰 값끼리)
이웃한 프레임은 구간 하나로 묶는다 (0.12초 안).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from amp.engine.pitch_runs import MODEL_LABELS, PitchRun

KINDS = {"octave": "옥타브 차이 의심", "pitch": "음높이 차이", "only_one": "한 모델만 유성", "voicing": "유성 판정 불일치",
         "spike": "순간 튐", "transition": "음 이동 시점 차이", "vibrato": "비브라토 폭 차이"}
ORDER = tuple(KINDS)
PITCH_CENTS = 50.0
OCTAVE_TOL = 150.0
MIN_S = {"octave": 0.05, "pitch": 0.08, "only_one": 0.10, "voicing": 0.10, "spike": 0.01}
JOIN_S = 0.12
SPIKE_CENTS = 200.0
SPIKE_MAX_S = 0.06
TRANSITION_S = 0.04
VIB_CENTS, VIB_RATIO = 10.0, 0.25


@dataclass
class Region:
    start: float
    end: float
    kinds: tuple
    run_ids: tuple
    labels: tuple
    frames: int = 0
    comparable: int = 0  # 두 모델 이상이 유성인 프레임
    median_cents: float | None = None  # 프레임마다 가장 높은 모델 − 가장 낮은 모델
    p95_cents: float | None = None
    voicing_mismatch: float = 0.0  # 유성 판정이 갈린 프레임 비율
    voiced_models: tuple = ()  # 이 구간 대부분에서 유성인 모델
    note_ids: tuple = ()
    related: tuple = ()  # 영향을 받는 분석 (비브라토·발성 경계 등)
    detail: tuple = ()
    recommendation: dict | None = field(default=None)

    @property
    def region_id(self) -> str:
        return f"{self.kinds[0]}:{round(self.start, 1)}"

    @property
    def label(self) -> str:
        return " · ".join(KINDS[k] for k in self.kinds)

    def reason(self) -> str:
        parts = [f"모델: {', '.join(self.labels)}"]
        if self.comparable:
            parts.append(f"비교한 유성 프레임 {self.comparable}개, 차이 중앙 {self.median_cents:.0f} · 95% {self.p95_cents:.0f}센트")
        if self.voicing_mismatch > 0:
            parts.append(f"유성 판정이 갈린 프레임 {100 * self.voicing_mismatch:.0f}%"
                         + (f" (주로 유성: {', '.join(self.voiced_models)})" if self.voiced_models else ""))
        parts += list(self.detail)
        if self.related:
            parts.append("관련 분석: " + ", ".join(self.related))
        return " / ".join(parts)

    def to_dict(self) -> dict:
        return asdict(self)


def _cents(f):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 6900.0 + 1200.0 * np.log2(np.asarray(f, dtype=np.float64) / 440.0)


def _runs(mask, join=0):
    m = np.asarray(mask, dtype=bool)
    d = np.diff(np.r_[0, m.astype(np.int8), 0])
    out = []
    for a, b in zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()):
        if out and a - out[-1][1] <= join:
            out[-1][1] = b
        else:
            out.append([a, b])
    return out


def _spikes(c: np.ndarray, others: np.ndarray, fr: float) -> np.ndarray:
    """c가 둘레 중앙값에서 200센트 넘게, 60ms 이하로 튀고 다른 모델은 둘레에 머무는 프레임."""
    from scipy.ndimage import median_filter

    v = np.isfinite(c)
    out = np.zeros(len(c), dtype=bool)
    if v.sum() < 5:
        return out
    fill = np.interp(np.arange(len(c)), np.flatnonzero(v), c[v])
    med = median_filter(fill, size=int(0.21 * fr) | 1, mode="nearest")
    off = v & (np.abs(c - med) > SPIKE_CENTS)
    for a, b in _runs(off):
        if (b - a) / fr <= SPIKE_MAX_S:
            o = others[:, a:b]
            near = np.abs(o - med[a:b]) < 100.0
            if near.any():
                out[a:b] = True
    return out


def _cross_time(c, t0, t1, p0, p1, fr) -> float | None:
    """[t0, t1] 안에서 두 음 높이의 가운데를 마지막으로 지나는 시각."""
    a, b = max(0, int(t0 * fr)), min(len(c), int(t1 * fr) + 1)
    x = c[a:b]
    ok = np.isfinite(x)
    if ok.sum() < 5:
        return None
    s = np.sign(p1 - p0) * (x - 50.0 * (p0 + p1))
    idx = np.flatnonzero(ok[:-1] & ok[1:] & (s[:-1] <= 0) & (s[1:] > 0))
    if not len(idx):
        return None
    i = int(idx[-1])
    return (a + i + float(-s[i] / max(s[i + 1] - s[i], 1e-9))) / fr


def find(runs: list[PitchRun], notes=(), vibrato: dict | None = None, frame_rate: float = 100.0) -> list[Region]:
    """runs: 견줄 결과 (둘 이상, 같은 소리). vibrato: run_id → 비브라토 구간 목록."""
    runs = [r for r in runs if r.n]
    if len(runs) < 2:
        return []
    fr = frame_rate
    g0, g1 = max(r.start_frame for r in runs), min(r.end_frame for r in runs)
    if g1 - g0 < 5:
        return []
    F, V = [], []
    for r in runs:
        f, v, _c = r.window(g0, g1)
        F.append(np.where(v, _cents(f), np.nan))
        V.append(np.asarray(v, dtype=bool))
    F, V = np.stack(F), np.stack(V)
    M, n = F.shape
    cnt = V.sum(0)
    lo = np.min(np.where(V, F, np.inf), 0)
    hi = np.max(np.where(V, F, -np.inf), 0)
    diff = np.where(cnt >= 2, hi - lo, np.nan)
    octv = np.zeros(n, dtype=bool)
    for i in range(M):
        for j in range(i + 1, M):
            with np.errstate(invalid="ignore"):
                octv |= np.abs(np.abs(F[i] - F[j]) - 1200.0) <= OCTAVE_TOL
    with np.errstate(invalid="ignore"):
        masks = {"octave": octv, "pitch": (diff > PITCH_CENTS) & ~octv, "only_one": cnt == 1, "voicing": (cnt > 1) & (cnt < M)}
    masks["spike"] = np.any([_spikes(F[i], np.delete(F, i, 0), fr) for i in range(M)], axis=0)
    spans = []  # (kind, a, b, 설명)
    for k, m in masks.items():
        for a, b in _runs(m, join=2):
            if (b - a) / fr + 1e-9 >= MIN_S[k]:
                spans.append((k, a, b, ""))
    labels = [r.label for r in runs]
    ordered = sorted(notes, key=lambda x: x.start)
    for p, q in zip(ordered, ordered[1:]):
        if q.start - p.end > 0.05 or abs(q.pitch - p.pitch) < 2:
            continue
        ts = [_cross_time(F[i], q.start - 0.15 - g0 / fr, q.start + 0.15 - g0 / fr, p.pitch, q.pitch, fr) for i in range(M)]
        got = [(t, labels[i]) for i, t in enumerate(ts) if t is not None]
        if len(got) >= 2 and max(got)[0] - min(got)[0] >= TRANSITION_S:
            a, b = min(got)[0], max(got)[0]
            spans.append(("transition", int(a * fr), int(b * fr) + 1, f"음 이동: {min(got)[1]} {(a + g0 / fr):.3f}s, {max(got)[1]} {(b + g0 / fr):.3f}s"))
    for a, b, text in _vibrato_diffs(runs, vibrato or {}):
        spans.append(("vibrato", max(0, int(a * fr) - g0), min(n, int(b * fr) - g0), text))
    spans = [s for s in spans if s[2] > s[1]]
    spans.sort(key=lambda s: s[1])
    groups = []
    for s in spans:
        # 비브라토 차이는 길어서 다른 항목을 모두 삼키므로 따로 둔다
        g = next((g for g in reversed(groups[-6:]) if (g["vib"] == (s[0] == "vibrato")) and s[1] - g["b"] <= JOIN_S * fr), None)
        if g is None:
            groups.append({"a": s[1], "b": s[2], "vib": s[0] == "vibrato", "items": [s]})
        else:
            g["b"] = max(g["b"], s[2])
            g["items"].append(s)
    out = []
    for g in groups:
        a, b = g["a"], g["b"]
        d = diff[a:b]
        d = d[np.isfinite(d)]
        vv = V[:, a:b].mean(1)
        mism = float(np.mean((cnt[a:b] > 0) & (cnt[a:b] < M)))
        kinds = tuple(k for k in ORDER if any(i[0] == k for i in g["items"]))
        t0, t1 = (g0 + a) / fr, (g0 + b) / fr
        nids = tuple(x.id for x in ordered if min(x.end, t1) - max(x.start, t0) > 0.02)
        rel = []
        if any(s.status == "completed" and min(s.end, t1) > max(s.start, t0) for segs in (vibrato or {}).values() for s in segs):
            rel.append("비브라토")
        if any(abs(x.start - t) < 0.1 or t0 < x.start < t1 for x in ordered for t in (t0, t1)):
            rel.append("발성 경계")
        if nids:
            rel.append(f"음표 {len(nids)}개")
        out.append(Region(round(t0, 3), round(t1, 3), kinds, tuple(r.run_id for r in runs), tuple(labels), b - a, len(d),
                          round(float(np.median(d)), 1) if len(d) else None, round(float(np.percentile(d, 95)), 1) if len(d) else None,
                          round(mism, 3), tuple(labels[i] for i in range(M) if vv[i] > 0.5) if mism > 0 else (), nids, tuple(rel),
                          tuple(dict.fromkeys(i[3] for i in g["items"] if i[3]))))
    return out


def _vibrato_diffs(runs, vibrato):
    """같은 자리의 비브라토를 모델 곡선으로 잰 폭이 크게 다른 구간."""
    lab = {r.run_id: r.label for r in runs}
    ids = [r.run_id for r in runs if r.run_id in vibrato]
    if len(ids) < 2:
        return
    ext = lambda s: s.curve_extent_cents if s.curve_extent_cents is not None else s.extent_cents  # noqa: E731
    for s in vibrato[ids[0]]:
        if s.status != "completed":
            continue
        got = [(ids[0], ext(s))]
        for i in ids[1:]:
            o = max(vibrato[i], key=lambda x: min(x.end, s.end) - max(x.start, s.start), default=None)
            if o is not None and o.status == "completed" and min(o.end, s.end) - max(o.start, s.start) > 0.5 * (s.end - s.start):
                got.append((i, ext(o)))
        vals = [v for _i, v in got]
        if len(vals) >= 2 and max(vals) - min(vals) > max(VIB_CENTS, VIB_RATIO * max(vals)):
            wave = f", 파형 {s.extent_cents:.0f}" if s.measured_from == "waveform" else ""
            yield s.start, s.end, "비브라토 폭(한쪽 센트): " + ", ".join(f"{lab[i]} {v:.0f}" for i, v in got) + wave


def review_items(regions: list[Region]) -> list:
    """'오류 검토' 탭에 넣을 항목 (읽기 전용)."""
    from amp.compare import review as R

    sev = {"octave": "high", "pitch": "medium", "only_one": "low", "voicing": "low", "spike": "medium", "transition": "low", "vibrato": "low"}
    out = []
    for g in regions:
        k = g.kinds[0]
        out.append(R._item(f"pitch_{k}", "pitch", g.start, g.end, g.label + " — " + g.reason(), sev[k],  # noqa: SLF001
                           basis=(g.kinds, sorted(MODEL_LABELS.get(i.split("-")[0], i) for i in g.run_ids), g.median_cents, round(g.end, 1))))
    return out


# --- 실행·저장 -----------------------------------------------------------------------------------

SCHEMA = "sonatlas.pitch_check"
SCHEMA_VERSION = 1
ANALYSIS_VERSION = "1"
FILE_NAME = "pitch_check.json"
VIB_DIR = "vibrato_models"


@dataclass
class CheckResult:
    regions: list
    run_ids: list
    vibrato: dict = field(default_factory=dict)  # run_id → 비브라토 구간 (모델마다 같은 분석기)
    meta: object = None

    def stats(self) -> dict:
        by = {}
        for r in self.regions:
            by[r.kinds[0]] = by.get(r.kinds[0], 0) + 1
        return {"regions": len(self.regions), "seconds": round(sum(r.end - r.start for r in self.regions), 2), "by_kind": by}


def usable_runs(store, inp=None) -> list[PitchRun]:
    """견줄 수 있는 결과: 곡 전체, 오래되지 않은 것, 모델마다 가장 최근 하나 (합성 곡선 제외)."""
    from amp.core import result_meta as RM

    by = {}
    for r in store.runs():
        if r.meta.analysis_range is not None or r.meta.status == RM.STALE or r.model_id not in MODEL_LABELS or r.model_id == "composite":
            continue
        if inp is not None and (r.meta.input_hash != inp.input_hash or r.meta.source_audio_hash != inp.source_sha256):
            continue
        by[r.model_id] = r
    return sorted(by.values(), key=lambda r: list(MODEL_LABELS).index(r.model_id))


def _vib_path(d, run_id):
    from pathlib import Path

    return Path(d) / VIB_DIR / f"{run_id}.json"


def load_vibrato(analysis_dir, run_id: str, onsets=None) -> list | None:
    """이 피치 결과로 잰 비브라토 (저장해 둔 것). 분석 버전이나 음표 시작이 달라졌으면 None."""
    import json

    from amp.core.result_meta import settings_hash
    from amp.engine.acoustics import vibrato as VB

    try:
        j = json.loads(_vib_path(analysis_dir, run_id).read_text(encoding="utf-8"))
        if j.get("analysis_version") != VB.ANALYSIS_VERSION or (onsets is not None and j.get("onsets_hash") != settings_hash({"o": onsets})):
            return None
        return [VB.VibratoSegment(**{k: v for k, v in s.items() if k != "duration"}) for s in j["segments"]]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def run(inp, analysis_dir, runner, notes=(), progress=None, token=None, numba_cache_dir=None, cache_root=None) -> CheckResult:
    """저장된 피치 결과들을 견준다. 피치 모델은 다시 실행하지 않는다 (pYIN 결과가 없으면 캐시에서 등록만 한다)."""
    import json
    import tempfile
    from pathlib import Path

    from amp.compare import adaptive as AD
    from amp.core import result_meta as RM
    from amp.core.errors import AnalysisError
    from amp.core.fileio import atomic_write_json
    from amp.engine import pitch_runs as PR
    from amp.engine.acoustics import vibrato as VB

    report = progress or (lambda f, m: None)
    d = Path(analysis_dir)
    store = PR.PitchRunStore(d)
    runs = usable_runs(store, inp)
    if not any(r.model_id == "pyin" for r in runs):
        PR.run_models(PR.PitchRunRequest(inp, str(d), ("pyin",), cache_root=cache_root, numba_cache_dir=numba_cache_dir), runner,
                      lambda f, m: report(0.3 * f, m), token)
        runs = usable_runs(store, inp)
    if len(runs) < 2:
        raise AnalysisError("견줄 피치 결과가 하나뿐입니다. '피치 모델'에서 FCPE나 CREPE로 곡 전체를 먼저 분석하세요.")
    n = min(r.end_frame for r in runs)
    curves = np.stack([np.where(v, f, np.nan) for f, v, _c in (r.window(0, n) for r in runs)]).astype(np.float32)
    onsets = sorted(float(x.start) for x in notes)
    vib = {r.run_id: load_vibrato(d, r.run_id, onsets) for r in runs}

    def work(jobs, lo, hi):
        out = Path(sc) / f"out{lo}"
        out.mkdir()
        runner("acoustic_features", {"input": inp.path, "out_dir": str(out), "features": False, "jobs": jobs},
               lambda f, m: report(lo + (hi - lo) * f, m), token, numba_cache_dir)
        return json.loads((out / "detail.json").read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory(prefix="sonatlas-pc-") as sc:
        jobs = []
        for i, r in enumerate(runs):
            if vib[r.run_id] is None:
                p = Path(sc) / f"v{i}.npz"
                np.savez_compressed(p, f0_hz=curves[i])
                jobs.append({"kind": "vibrato", "id": r.run_id, "f0_npz": str(p), "onsets": onsets})
        if jobs:
            got = work(jobs, 0.3, 0.6)
            for rid, segs in got.items():
                vib[rid] = [VB.VibratoSegment(**s) for s in segs]
                _vib_path(d, rid).parent.mkdir(parents=True, exist_ok=True)
                atomic_write_json(_vib_path(d, rid), {"schema": "sonatlas.vibrato_model", "schema_version": 1, "pitch_run_id": rid,
                                                      "analysis_version": VB.ANALYSIS_VERSION, "onsets_hash": RM.settings_hash({"o": onsets}),
                                                      "segments": segs})
        regions = find(runs, notes, vib)
        if regions:
            p = Path(sc) / "all.npz"
            np.savez_compressed(p, f0_hz=curves)
            ev = work([{"kind": "evidence", "id": "e", "f0_npz": str(p), "regions": [[r.start, r.end] for r in regions]}], 0.6, 0.95)["e"]
            ids, mids, labels = [r.run_id for r in runs], [r.model_id for r in runs], [r.label for r in runs]
            for g, e in zip(regions, ev):
                rec = AD.recommend(e, ids, mids, labels, g.kinds)
                g.recommendation = rec or {"run_id": "", "model_id": "", "label": "", "reasons": [AD.no_recommendation_reason(e)], "experimental": True}
                g.recommendation["evidence"] = dict(zip(ids, e))
    meta = RM.make_meta(SCHEMA, SCHEMA_VERSION, inp.source_sha256, input_kind=inp.kind, input_id=inp.input_id, input_hash=inp.input_hash,
                        model_id="+".join(r.model_id for r in runs), analysis_version=ANALYSIS_VERSION,
                        analysis_settings={"pitch_cents": PITCH_CENTS, "octave_tol": OCTAVE_TOL, "join_s": JOIN_S, "min_s": MIN_S},
                        dependencies={"pitch_runs": [r.run_id for r in runs]})
    res = CheckResult(regions, [r.run_id for r in runs], vib, meta)
    atomic_write_json(d / FILE_NAME, {"schema": SCHEMA, "schema_version": SCHEMA_VERSION, "meta": meta.to_dict(), "run_ids": res.run_ids,
                                      "stats": res.stats(), "regions": [r.to_dict() for r in regions],
                                      "note": "모델 사이의 차이이며 정확도가 아닙니다. 추천은 실험 기능이고 자동으로 쓰지 않습니다."})
    report(1.0, "교차 검증 완료")
    return res


def load(analysis_dir) -> CheckResult | None:
    import json
    from pathlib import Path

    from amp.core import result_meta as RM

    d = Path(analysis_dir)
    try:
        j = json.loads((d / FILE_NAME).read_text(encoding="utf-8"))
        if j.get("schema") != SCHEMA or int(j.get("schema_version", 0)) > SCHEMA_VERSION:
            return None
        regs = [Region(**{k: tuple(v) if isinstance(v, list) else v for k, v in r.items()}) for r in j["regions"]]
        ids = list(j["run_ids"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    vib = {i: v for i, v in ((i, load_vibrato(d, i)) for i in ids) if v is not None}
    return CheckResult(regs, ids, vib, RM.meta_from_dict(j.get("meta")))
