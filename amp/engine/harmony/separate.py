"""선택 구간의 성부 음원 분리 (v0.7.5). Qt·PyTorch 비의존.

- 입력은 이미 있는 보컬이다. 보컬을 다시 분리하지 않고 가사 인식·정렬도 실행하지 않는다
- 시간: 원본 샘플의 반열린 구간 [start, end). 앞뒤 문맥을 함께 읽고 결과에서는 정확히 잘라 낸다. 길이를 맞추려고 무음을 붙이지 않는다
- 모델의 슬롯 번호를 그대로 쓴다. 음높이순으로 바꾸거나 가수·성부 이름을 정하지 않는다
- 결과는 separation_store에 보관한다. 화음 작업본·음표·가사는 바꾸지 않는다. 실패하거나 취소하면 아무것도 남지 않는다
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
from collections.abc import Callable
from pathlib import Path

import numpy as np

from amp.core.errors import AmpError, AnalysisCancelled
from amp.core.result_meta import now_iso
from amp.engine.harmony import analysis as HA
from amp.engine.harmony import joins as J
from amp.engine.harmony import m0tet as M
from amp.engine.harmony import vespa as V
from amp.project import separation_store as ST

ENGINE_VERSION = "1"  # 자르기·기록이 바뀌면 올린다
WORKER = "worker.json"
LINK, JOIN, SHORT_JOIN = "link", "join", "short_join"
JOIN_FILE = "joins.npz"  # 겹쳐 이은 자리마다 섞기 전 두 조각의 같은 시간


def setting_for(method: str, start: float, end: float) -> J.Setting | None:
    """그 방식의 설정. 30초 조각 하나로 끝나는 구간은 이을 자리가 없어 두 방식이 같은 계산이다."""
    return J.Setting() if method == J.OVERLAP and end - start > M.CHUNK_S else None


def method_of(s) -> str:
    """보관한 결과를 만든 방식."""
    return str((s.meta["key"].get("join") or {}).get("id") or J.OFFICIAL)


def key_of(input_hash: str, start: float, end: float, setting: J.Setting | None = None) -> dict:
    """이 값이 같으면 다시 계산하지 않는다. 음량·솔로·가사·장치는 들어가지 않는다. 공식 방식의 키는 v0.7.5와 같아 예전 결과를 그대로 쓴다."""
    key = {"input": input_hash, "range": [round(start, 4), round(end, 4)], "versions": V.versions(), "engine": ENGINE_VERSION}
    return key if setting is None else {**key, "join": setting.record()}


def size_bytes(seconds: float, sample_rate: int, method: str = J.OFFICIAL) -> int:
    """보관에 필요한 크기. 슬롯 다섯 개와 분리에 쓴 보컬의 32비트 모노. 겹쳐 이으면 겹친 구간의 원래 조각 둘을 더한다."""
    st, extra = setting_for(method, 0.0, seconds), 0
    if st is not None:
        w = J.windows(int(round(seconds * V.RATE)), st.overlap)
        extra = sum(a[1] - b[0] for a, b in zip(w, w[1:])) * V.SLOTS * 2 * 4
    return (V.SLOTS + 1) * 4 * int(round(seconds * sample_rate)) + extra + (1 << 20)


# --- 작업 프로세스 쪽 --------------------------------------------------------------------------


def _bad(why: str) -> M.ModelError:
    return M.ModelError("bad_output", f"모델이 잘못된 결과를 냈습니다: {why}. 저장하지 않았습니다.")


def build(out: dict, w: M.Window, y: np.ndarray, sr: int) -> tuple[np.ndarray, HA.RegionResult, dict]:
    """모델 출력을 검사하고 고른 구간만 자른다 → (파형 (5, end−start), F0 결과, 슬롯·의심 구간 기록)."""
    from amp.engine.harmony import links as LK

    src = np.asarray(out["sources"])
    if src.shape != (V.SLOTS, w.read_end - w.read_start):
        raise _bad(f"파형 크기 {src.shape}가 입력 {w.read_end - w.read_start}샘플과 다릅니다")
    if not np.isfinite(src).all():
        raise _bad("파형에 숫자가 아닌 값이 있습니다")
    try:
        r = M.to_result(out, w, HA.HarmonySettings(backend="m0tet", max_voices=V.SLOTS),
                        joins=[j["sample"] / sr for j in out["joins"]] if any("overlap" in j for j in out["joins"]) else None)
    except M.BadOutput as e:
        raise _bad(str(e)) from e
    cut = src[:, w.start - w.read_start: w.end - w.read_start].astype(np.float32)
    of = {x["voice_id"]: x["slot"] for x in r.meta["slots"] if x["voice_id"]}
    t = w.song_time(out["times"])
    inside = (t >= w.start / sr) & (t < w.end / sr)
    level = lambda x: round(10 * math.log10(float(np.mean(np.square(x, dtype=np.float64))) + 1e-20), 1)  # noqa: E731
    mix = y[w.start:w.end]
    slots = [{"slot": x["slot"], "voiced_s": x["voiced_s"], "active": bool((out["f0"][x["slot"]][inside] > 0).mean() >= V.MIN_ACTIVE) if inside.any() else False,
              "sounding": bool(x["used"] or x["reason"].startswith("음표")), "reason": x["reason"], "mean_voicing": x["mean_voicing"],
              "peak": round(float(np.abs(cut[x["slot"]]).max()), 6), "rms_db": level(cut[x["slot"]])} for x in r.meta["slots"]]
    doubts = [{"kind": LINK, "start": i["start"], "end": i["end"], "slots": sorted(of[v] for v in i["voice_ids"]), "text": i["text"]} for i in LK.find_items(r, y, sr)]
    clock = lambda s: f"{int(s // 60):02d}:{s % 60:05.2f}"  # noqa: E731
    for j in out["joins"]:
        at = (w.read_start + j["sample"]) / sr
        if not w.start / sr <= at < w.end / sr:
            continue
        moved = [k for k, p in enumerate(j["perm"]) if p != k]
        if "overlap" in j:
            doubts.append(_blended(j, at, moved, clock))
            continue
        text = f"{clock(at)}은 30초마다 나눠 분리한 조각을 이은 자리라 딱 소리가 날 수 있습니다."  # 최종 평가에서 이음매 20곳 가운데 16곳
        if moved:
            text += " 모델이 낸 슬롯 순서가 달라 음색으로 다시 이었으니 앞뒤가 같은 성부인지도 들어 보세요"
        doubts.append({"kind": JOIN, "start": at - 0.05, "end": at + 0.05, "slots": moved, "text": text})
        if j["short"]:
            doubts.append({"kind": SHORT_JOIN, "start": at, "end": w.end / sr, "slots": [], "text": f"{clock(at)} 뒤의 조각이 0.2초보다 짧습니다. 앞 1초를 함께 읽어 이었으니 끝부분을 들어 보세요"})
    record = {"slots": slots, "doubts": sorted(doubts, key=lambda d: d["start"]), "joins": out["joins"], "slot_perms": np.asarray(out["slot_perms"]).tolist(),
              "residual_db": round(level(mix - cut.sum(0)) - level(mix), 1), "input_rms_db": level(mix)}
    r.meta["model"] = {"id": "vespa_f0", "name": "성부 분리 모델의 내부 F0", "version": V.PORT_VERSION}
    return cut, r, record


def _blended(j: dict, at: float, moved: list[int], clock) -> dict:
    """겹쳐 이은 자리 하나의 검토 항목."""
    unsure = j["unsure"]
    text = f"{clock(at)}은 30초마다 나눠 분리한 조각을 겹쳐 이은 자리입니다."
    if unsure:
        text += f" 겹친 구간만 보면 슬롯 {'·'.join(str(k + 1) for k in unsure)}이 같은 성부로 이어지는지 뚜렷하지 않습니다. 음색으로 이은 대응을 그대로 두었으니 앞뒤를 들어 보세요"
    elif moved:
        text += " 모델이 낸 슬롯 순서가 달라 다시 이었으니 앞뒤가 같은 성부인지 들어 보세요"
    return {"kind": JOIN, "start": at - 0.05, "end": at + 0.05, "slots": sorted({*moved, *unsure}), "text": text}


def write_joins(folder: Path, raw: list[dict]) -> dict:
    """섞기 전 두 조각의 겹친 구간(44.1kHz)을 남긴다. 나중에 이음매를 다시 볼 때 쓰는 근거이고 재생·내보내기에는 쓰지 않는다."""
    import io

    buf = io.BytesIO()
    np.savez(buf, at=np.array([[r["start"], r["end"]] for r in raw]), **{f"{k}_{i}": r[k] for i, r in enumerate(raw) for k in ("before", "after")})
    data = buf.getvalue()
    with open(folder / JOIN_FILE, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    return {"file": JOIN_FILE, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def write(folder: Path, cut: np.ndarray, r: HA.RegionResult, sr: int, mix: np.ndarray) -> tuple[list[dict], dict]:
    """슬롯 파형과 분리에 쓴 보컬(같은 구간), F0 결과를 쓴다 → (슬롯별 파일 기록, 보컬 사본의 기록). 파형은 다시 읽어 같은 값인지 본다. 개별 정규화나 자르기를 하지 않는다."""
    import io

    import soundfile as sf

    from amp.project import harmony_io

    def put(name: str, data: bytes) -> Path:
        with open(folder / name, "wb") as f:  # 디스크가 차면 여기서 OSError가 난다 (soundfile로 바로 쓰면 이유를 알 수 없다)
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        return folder / name

    files = []
    for name, x in [*((f"slot_{i + 1}.wav", c) for i, c in enumerate(cut)), ("mix.wav", mix.astype(np.float32))]:
        buf = io.BytesIO()
        sf.write(buf, x, sr, format="WAV", subtype="FLOAT")
        data = buf.getvalue()
        p = put(name, data)
        if not np.array_equal(sf.read(p, dtype="float32")[0], x):
            raise OSError(5, "쓴 파형을 다시 읽은 값이 다릅니다", str(p))
        files.append({"file": p.name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    for name, data in zip(("result.npz", "result.json"), harmony_io.result_to_bytes(r)):
        put(name, data)
    return files[:-1], files[-1]


# --- 부르는 쪽 -------------------------------------------------------------------------------


def run_separation(inp, start: float, end: float, harmony: str | Path, runner, transcriber_dir: str, head_dir: str, device: str = "auto", region_id: str = "",
                   progress=None, token=None, numba_cache_dir: str | None = None, force: bool = False, wanted: Callable[[], bool] = lambda: True, method: str = J.OFFICIAL) -> ST.Separation:
    """구간 하나를 분리해 보관한다. 같은 조건의 결과가 있으면 그것을 돌려준다 (모델이 없어도 된다).
    wanted: 목록에 올리기 직전에 묻는다. 그사이 프로젝트를 바꿨거나 구간을 지웠으면 False이고, 결과를 버린다.
    method: 30초 경계를 잇는 방식. 앱은 언제나 joins.OFFICIAL이다. joins.OVERLAP은 최종 평가에서 채택하지 않아 평가·점검 도구만 쓴다 (docs/eval_v0751/final.md)."""
    report = progress or (lambda f, m: None)
    start, end = HA.check_region(start, end, inp.duration)
    harmony = Path(harmony)
    st = setting_for(method, start, end)
    k = key_of(inp.input_hash, start, end, st)
    old = None if force else ST.find(harmony, k)
    if old is not None:
        report(1.0, "보관해 둔 분리 결과를 씁니다")
        return old
    t, h = V.require(transcriber_dir, head_dir)

    def run(*args):
        try:
            runner(*args)
        except AmpError as e:
            if getattr(e, "code", "") == "disk_full":
                raise M.ModelError("sep_disk", "디스크 공간이 모자라 분리 결과를 쓰지 못했습니다. 만들던 파일은 지웠습니다.") from e
            raise

    tmp = ST.begin(harmony)
    try:
        need, free = size_bytes(end - start, 48000, method), shutil.disk_usage(tmp).free
        if free < need * 1.1:
            raise M.ModelError("sep_disk", f"디스크 공간이 모자랍니다. 분리 결과에 약 {need / 1e6:.0f}MB가 필요하고 {free / 1e6:.0f}MB가 남아 있습니다.")
        run("harmony_separate", {"input": inp.path, "start": start, "end": end, "transcriber_dir": t, "head_dir": h, "device": device, "out_dir": str(tmp),
                                   **({"join": st.record()} if st else {})},
               lambda f, m: report(0.97 * f, m), token, numba_cache_dir)
        with open(tmp / WORKER, encoding="utf-8") as f:
            got = json.load(f)
        os.unlink(tmp / WORKER)
        meta = {"schema": ST.SCHEMA, "created": now_iso(), "region_id": region_id, "start": start, "end": end, "key": k,
                "input": {"kind": inp.kind, "id": inp.input_id, "hash": inp.input_hash, "label": inp.label}, "source_sha256": inp.source_sha256, "model": V.record(), **got}
        if token is not None:
            token.raise_if_cancelled()
        if not wanted():
            raise AnalysisCancelled("프로젝트나 구간이 바뀌어 분리 결과를 저장하지 않았습니다.")
        s = ST.publish(tmp, meta, harmony)
        report(1.0, f"소리가 있는 슬롯 {sum(x['sounding'] for x in s.slots)}개")
        return s
    except BaseException:
        ST.discard(tmp)
        raise


def suggest(s: ST.Separation, voices: list[tuple[str, int, np.ndarray]]) -> dict[int, str]:
    """슬롯과 편집 성부의 대응 제안 {슬롯: 성부 id}. voices: (성부 id, 첫 프레임, 10ms 격자의 Hz). 구간 전체에서 같은 음으로 겹치는 시간이 가장 긴 일대일 대응이다."""
    from amp.engine.harmony.match import match_voices

    r = s.result()
    of = {x["voice_id"]: x["slot"] for x in r.meta["slots"] if x["voice_id"]}
    if not r.voices or not voices:
        return {}
    n = r.frames
    B = np.full((len(voices), n), np.nan)
    for i, (_v, f, x) in enumerate(voices):
        a, b = max(f, r.start_frame), min(f + len(x), r.start_frame + n)
        if b > a:
            B[i, a - r.start_frame: b - r.start_frame] = x[a - f: b - f]
    return {of[r.voices[p.a].voice_id]: voices[p.b][0] for p in match_voices(np.array([v.f0_hz for v in r.voices]), B)}
