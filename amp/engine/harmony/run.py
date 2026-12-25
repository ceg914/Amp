"""구간 화음 분석 실행 (v0.7.4): 작업 프로세스 호출, 캐시, 취소. Qt 비의존.

- 분석 입력은 이미 있는 보컬(분리 결과·Hybrid·가져온 보컬·원본)이다. 여기서 보컬을 다시 분리하지 않는다
- 캐시 키: 입력 소리 해시, 구간, 백엔드와 그 코드 버전, 설정. 같은 조건이면 계산하지 않고 꺼내 쓴다
- 취소하거나 실패하면 캐시에도 프로젝트에도 아무것도 남지 않는다
- 성부 연결 검사(links, v0.7.4.5)는 분석과 따로 버전을 매겨 따로 캐시한다. 분석의 캐시 키와 저장된 결과는 0.7.4.4와 같고, 예전 결과에도 검사만 다시 붙인다
- M0TET(v0.7.4.4)은 확인해 둔 공식 가중치 하나만 실행하므로 그 해시가 캐시 키에 들어간다. 폴더 경로와 장치는 키에 넣지 않는다
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import replace
from pathlib import Path

from amp.core.errors import AnalysisCancelled
from amp.core.result_meta import now_iso
from amp.engine.cache import AnalysisCache
from amp.engine.dsp import multipitch as MP
from amp.engine.harmony import analysis as HA
from amp.engine.harmony import backends as BK
from amp.engine.harmony import links as LK
from amp.engine.harmony import m0tet as M
from amp.engine.harmony import paths as PA
from amp.engine.harmony import tracking as TR

STAGE = "harmony"
LINK_STAGE = "harmony_links"
LINKS = "links.json"


def versions(backend: str) -> dict:
    if backend == "m0tet":
        return {"backend": backend, "weights": M.WEIGHTS_SHA256[:16], "code": M.CODE_COMMIT[:12], "port": M.PORT_VERSION, "adapter": M.ADAPTER_VERSION,
                "decoder": f"viterbi/{M.VOICING}/{M.SEGMENT_HOPS}", "notes": HA.NOTES_ALGORITHM}
    v = {"backend": backend, "candidates": MP.CODE_VERSION, "tracking": TR.VERSION, "analysis": HA.VERSION, "notes": HA.NOTES_ALGORITHM}
    return {**v, "paths": PA.VERSION} if backend == "harmonic_v3" else v  # 다른 방식의 캐시 키는 0.7.4.2와 같다


def cache_params(start: float, end: float, settings: HA.HarmonySettings) -> dict:
    return {"range": [round(start, 4), round(end, 4)], "settings": settings.normalized().to_dict(), "versions": versions(settings.backend)}


def _read(folder: Path) -> HA.RegionResult:
    from amp.project import harmony_io

    return harmony_io.result_from_bytes((folder / "result.npz").read_bytes(), json.loads((folder / "result.json").read_text(encoding="utf-8")))


def _link_params(result: HA.RegionResult) -> dict:
    return {"result": result.result_id, "range": [round(result.start, 4), round(result.end, 4)], "links": LK.VERSION}


def with_links(inp, result: HA.RegionResult, runner, cache_dir: str | Path, progress=None, token=None, numba_cache_dir: str | None = None,
               fresh: Path | None = None) -> HA.RegionResult:
    """결과에 성부 연결 경고를 붙인다. fresh: 방금 분석한 작업 폴더(연결 검사도 끝나 있다). 없으면 캐시에서 찾고, 거기에도 없으면 검사만 실행한다."""
    from amp.project import harmony_io

    if len(result.voices) < 2:
        return LK.attach(result, [])
    cache, params = AnalysisCache(cache_dir), _link_params(result)
    data = None
    if fresh is not None and (fresh / LINKS).is_file():
        data = (fresh / LINKS).read_bytes()
    else:
        d = cache.lookup(inp.input_hash, LINK_STAGE, params)
        if d is not None:
            try:
                return LK.attach(result, json.loads((d / LINKS).read_text(encoding="utf-8")))
            except Exception:  # noqa: BLE001 - 캐시가 깨졌으면 지우고 다시 검사한다
                cache.remove(inp.input_hash, LINK_STAGE, params)
        with tempfile.TemporaryDirectory(prefix="sonatlas-links-") as scratch:
            for name, x in zip(("result.npz", "result.json"), harmony_io.result_to_bytes(result)):
                (Path(scratch) / name).write_bytes(x)
            runner("harmony_links", {"input": inp.path, "dir": scratch}, progress or (lambda f, m: None), token, numba_cache_dir)
            data = (Path(scratch) / LINKS).read_bytes()
    found = json.loads(data.decode("utf-8"))
    with cache.writer(inp.input_hash, LINK_STAGE, params) as w:
        (w / LINKS).write_bytes(data)
    return LK.attach(result, found)


def _try_links(inp, result: HA.RegionResult, *args) -> HA.RegionResult:
    """연결 검사가 실패해도 분석 결과는 쓴다. 경고가 없는 것과 헷갈리지 않게 실패했다고 적는다 (cautions.of_result가 보여 준다)."""
    try:
        return with_links(inp, result, *args)
    except AnalysisCancelled:
        raise
    except Exception as e:  # noqa: BLE001
        return LK.attach(result, [], str(e)[:200] or type(e).__name__)


def run_region(inp, start: float, end: float, settings: HA.HarmonySettings, runner, cache_dir: str | Path, progress=None, token=None,
               numba_cache_dir: str | None = None, force: bool = False, m0tet_dir: str = "", device: str = "auto") -> HA.RegionResult:
    """inp는 pitch_runs.PitchInput. 결과의 meta에 모델·버전·입력·장치·시간·메모리를 적는다. m0tet_dir·device는 M0TET에서만 쓴다."""
    report = progress or (lambda f, m: None)
    settings.validate(("m0tet",))
    settings = settings.normalized()
    start, end = HA.check_region(start, end, inp.duration)
    cache = AnalysisCache(cache_dir)
    params = cache_params(start, end, settings)
    result, reused = None, False
    d = None if force else cache.lookup(inp.input_hash, STAGE, params)
    if d is not None:
        try:
            result, reused = _read(d), True
        except Exception:  # noqa: BLE001 - 캐시가 깨졌으면 지우고 다시 계산한다
            cache.remove(inp.input_hash, STAGE, params)
    if result is not None:
        result = _try_links(inp, result, runner, cache_dir, lambda f, m: report(0.95 * f, m), token, numba_cache_dir)
    else:
        args = {"input": inp.path, "start": start, "end": end, "settings": settings.to_dict()}
        if settings.backend == "m0tet":
            args.update(model_dir=M.require(m0tet_dir).path, device=device)  # 없거나 깨졌으면 여기서 알린다. 내려받지 않는다
        with tempfile.TemporaryDirectory(prefix="sonatlas-harmony-") as scratch:
            runner("harmony_region", {**args, "out_dir": scratch},
                   lambda f, m: report(0.95 * f, m), token, numba_cache_dir)
            result = _read(Path(scratch))
            with cache.writer(inp.input_hash, STAGE, params) as w:
                for name in ("result.npz", "result.json"):
                    (w / name).write_bytes((Path(scratch) / name).read_bytes())
            result = _try_links(inp, result, runner, cache_dir, None, token, numba_cache_dir, Path(scratch))
    b = BK.get(settings.backend)
    meta = {**result.meta, "model": {"id": b.backend_id, "name": b.name, "version": b.version}, "versions_code": versions(settings.backend),
            "input": {"kind": inp.kind, "id": inp.input_id, "hash": inp.input_hash, "label": inp.label},
            "source_sha256": inp.source_sha256, "created": now_iso(), "reused": reused}
    report(1.0, f"성부 {len(result.voices)}개")
    return replace(result, meta=meta)
