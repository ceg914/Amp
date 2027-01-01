"""분석 작업 프로세스.

GUI가 ``python -m amp.engine.worker <명령> --args-file <JSON 파일>`` 로 실행한다 (``--args-json <JSON>`` 도 받는다).
보컬 분리(PyTorch)·피치 추출(pYIN)·BPM 추정(librosa)은 계산 중 GIL을 오래 잡거나(측정: pYIN 30초 처리 중
다른 스레드가 최대 0.78초 멈춤) Qt와 DLL 충돌을 일으킬 수 있어 GUI 프로세스 밖에서 돌린다.

표준 출력으로는 한 줄에 하나씩 JSON 이벤트만 보낸다 (라이브러리 출력은 표준 오류로 돌린다).
    {"event": "progress", "fraction": 0.4, "message": "..."}
    {"event": "result", ..., "resources": {"peak_rss_mb": ..., "gpu_peak_mb": ...}}
    {"event": "error", "code": "...", "message": "...", "detail": "..."}

명령
    probe      PyTorch·Demucs·CUDA 설치 상태
    check_model {"checkpoint", "config"} → RoFormer 모델 파일 구조 확인 (분리하지 않음)
    separate   {"input", "out_dir", "model", "device", "model_files", "cpu_fallback"} → out_dir/vocals.wav, instrumental.wav, info.json
               (model_files: RoFormer 체크포인트·설정 경로, cpu_fallback=False면 GPU 메모리 부족 때 oom_gpu 오류)
    pitch      {"input", "out_dir", "fmin", "fmax"} → out_dir/pitch.npz, meta.json
    tempo      {"input", "out_dir"} → out_dir/tempo.json
    asr        {"input", "out_dir", "model", "language", "device", "download_root", "no_vocal_ranges"}
               → out_dir/asr.json (Whisper 가사 인식)
    emissions  {"input", "out_dir", "device", "model_dir"} → out_dir/emissions.npz (MMS 정렬 모델 출력·보컬 크기)
    ctc_align  {"emissions", "units", "anchors", "no_vocal_ranges"} → 음절별 시간 (numpy만 사용)
"""

from __future__ import annotations

import argparse
import contextlib
import errno
import json
import os
import sys
import threading
import traceback

_PROTO = sys.stdout


_EMIT_LOCK = threading.Lock()


def emit(event: str, **data) -> None:
    line = json.dumps({"event": event, **data}, ensure_ascii=True) + "\n"
    with _EMIT_LOCK:  # 가사 인식은 경과 시간 알림을 다른 스레드에서도 보낸다 (줄이 섞이지 않게)
        _PROTO.write(line)
        _PROTO.flush()


def _progress(fraction: float, message: str = "") -> None:
    emit("progress", fraction=round(float(fraction), 4), message=message)


def _load(path: str):
    from amp.audio.decoder import load_audio

    return load_audio(path)


def _write_wav(path: str, data, sr: int) -> None:
    import numpy as np
    import soundfile as sf

    # 정수 PCM으로 쓸 때 ±1을 넘는 값이 뒤집히지 않도록 자른다
    sf.write(path, np.clip(data, -1.0, 1.0), sr, format="WAV", subtype="PCM_24")


def _versions() -> dict:
    out = {}
    for mod in ("numpy", "librosa", "torch", "demucs", "soundfile"):
        m = sys.modules.get(mod)
        if m is not None:
            out[mod] = getattr(m, "__version__", "")
    return out


def cmd_separate(args: dict) -> dict:
    from amp.engine.dsp.separation import separate

    audio = _load(args["input"])
    _progress(0.02, "오디오 디코딩 완료")
    extras: dict = {}
    vocals, instrumental, info = separate(audio.samples, audio.sample_rate, args.get("model", "htdemucs"),
                                          args.get("device", "auto"), _progress, args.get("model_files"),
                                          bool(args.get("cpu_fallback", True)), extras=extras,
                                          keep=tuple(args.get("extras") or ("bass",)),
                                          label=str(args.get("label") or "보컬 분리"),
                                          **({} if args.get("allow_download", True) else {"allow_download": False}))
    out = args["out_dir"]
    _write_wav(os.path.join(out, "vocals.wav"), vocals, audio.sample_rate)
    _write_wav(os.path.join(out, "instrumental.wav"), instrumental, audio.sample_rate)
    for name, x in extras.items():  # 악기 소리: 기본은 베이스만 (v0.6.3), 악기 탭은 드럼·기타 등도 (v0.6.4)
        _write_wav(os.path.join(out, f"{name}.wav"), x, audio.sample_rate)
    info.update(frames=audio.frames, sample_rate=audio.sample_rate, output_channels=int(vocals.shape[1]),
                versions=_versions())
    with open(os.path.join(out, "info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False)
    return info


def cmd_pitch(args: dict) -> dict:
    from amp.engine.dsp.pitch import FMAX_HZ, FMIN_HZ, PitchFrames, ReuseSource, to_pitch_sr, track_pitch

    audio = _load(args["input"])
    reuse = []
    for r in args.get("reuse") or ():  # v0.6 Hybrid: 바뀌지 않은 청크는 이전 결과를 옮긴다 (입력 신호가 같을 때만)
        try:
            ra = _load(r["audio"])
            if ra.sample_rate != audio.sample_rate or ra.frames != audio.frames:
                continue
            old = PitchFrames.load(r["pitch"])
            reuse.append(ReuseSource(to_pitch_sr(ra.mono(), ra.sample_rate), old.f0_hz, old.voiced_prob,
                                     str(r.get("label", ""))))
            del ra
        except Exception as e:  # noqa: BLE001 - 이전 결과를 못 읽으면 그 청크를 새로 계산하면 된다
            print(f"이전 피치 결과를 쓰지 못함: {e}", file=sys.stderr)
    stats: dict = {}
    skip = int(args.get("skip", 0))  # v0.7.5: 구간만 담긴 분리 파형을 곡의 프레임 격자에 맞추려고 빼는 앞의 10ms 미만
    frames = track_pitch(audio.mono()[skip:], audio.sample_rate, _progress,
                         fmin=float(args.get("fmin", FMIN_HZ)), fmax=float(args.get("fmax", FMAX_HZ)),
                         reuse=reuse, stats=stats)
    frames.save(os.path.join(args["out_dir"], "pitch.npz"))
    meta = {"tracker": "pyin", "frames": int(frames.f0_hz.shape[0]), "frame_rate": frames.frame_rate,
            "fmin": float(args.get("fmin", FMIN_HZ)), "fmax": float(args.get("fmax", FMAX_HZ)), "versions": _versions(),
            "chunks": {"computed": int(stats.get("computed", 0)), "reused": int(stats.get("reused", 0))}}
    with open(os.path.join(args["out_dir"], "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f)
    return meta


def cmd_pitch_region(args: dict) -> dict:
    """v0.6.1: 한 구간만 좁은 음역·완화한 유성 판정으로 다시 추적한다 (여러 소리가 겹친 구간)."""
    import numpy as np

    from amp.engine.dsp.pitch import track_region

    audio = _load(args["input"])
    _progress(0.1, "구간 피치 다시 찾는 중")
    stats: dict = {}
    f0, prob, g0 = track_region(audio.mono(), audio.sample_rate, float(args["start"]), float(args["end"]),
                                float(args["fmin"]), float(args["fmax"]), stats=stats)
    np.savez_compressed(os.path.join(args["out_dir"], "region.npz"), f0_hz=f0, voiced_prob=prob, g0=np.int64(g0))
    meta = {"frames": int(len(f0)), "g0": int(g0), "voiced": float(np.isfinite(f0).mean()) if len(f0) else 0.0,
            "subharmonic_frames": int(stats.get("subharmonic_frames", 0)), "versions": _versions()}
    with open(os.path.join(args["out_dir"], "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f)
    _progress(1.0, "구간 피치 완료")
    return meta


def cmd_pitch_model(args: dict) -> dict:
    """v0.7.0: 외부 단성 피치 모델(CREPE·FCPE)로 피치를 찾는다. start·end를 주면 그 구간만(앞뒤 pad초 문맥 포함).
    결과 프레임은 pYIN과 같은 100fps 격자이고, start_frame은 곡 전체 기준 첫 프레임 번호다."""
    import numpy as np

    from amp.engine.dsp import pitch_models as PM
    from amp.engine.dsp.pitch import to_pitch_sr

    audio = _load(args["input"])
    _progress(0.01, "오디오 디코딩 완료")
    y = to_pitch_sr(audio.mono(), audio.sample_rate)
    del audio
    n_all = 1 + len(y) // PM.HOP
    start, end = args.get("start"), args.get("end")
    g0, g1 = 0, n_all
    seg = y
    off = 0
    if start is not None and end is not None:
        pad = float(args.get("pad", 1.0))
        g0 = max(0, int(np.floor(float(start) * PM.FRAME_RATE)))
        g1 = min(n_all, int(np.ceil(float(end) * PM.FRAME_RATE)) + 1)
        if g1 <= g0:
            raise ValueError("구간이 비어 있습니다.")
        off = max(0, g0 - int(round(pad * PM.FRAME_RATE)))  # 문맥 시작 프레임 (샘플 = 프레임 × 홉: 격자가 맞는다)
        last = min(n_all, g1 + int(round(pad * PM.FRAME_RATE)))
        seg = y[off * PM.HOP: (last - 1) * PM.HOP + 1]
    r = PM.run(str(args["model"]), seg, str(args.get("device", "auto")), float(args.get("fmin", 55.0)),
               float(args.get("fmax", 1400.0)), args.get("threshold"), _progress)
    a, b = g0 - off, g1 - off
    np.savez_compressed(os.path.join(args["out_dir"], "pitch_model.npz"), f0_hz=r["f0_hz"][a:b],
                        confidence=r["confidence"][a:b], voiced=r["voiced"][a:b], start_frame=np.int64(g0))
    info = {**r["info"], "start_frame": int(g0), "frames": int(b - a), "total_frames": int(n_all),
            "range": [float(start), float(end)] if start is not None and end is not None else None,
            "context_frames": [int(g0 - off), int(min(n_all, g1 + int(round(float(args.get("pad", 1.0)) * PM.FRAME_RATE))) - g1)]
            if start is not None and end is not None else [0, 0], "versions": _versions()}
    with open(os.path.join(args["out_dir"], "info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False)
    return info


def cmd_multipitch(args: dict) -> dict:
    """v0.7.0: 다중 피치 후보 (프레임마다 여러 목소리의 f0 후보). start·end·fmin·fmax를 주면 그 구간·음역만."""
    import numpy as np

    from amp.engine.dsp import multipitch as MP
    from amp.engine.dsp.pitch import to_pitch_sr

    audio = _load(args["input"])
    _progress(0.01, "오디오 디코딩 완료")
    y = to_pitch_sr(audio.mono(), audio.sample_rate)
    del audio
    n_all = 1 + len(y) // MP.HOP
    start, end = args.get("start"), args.get("end")
    g0, g1, off, seg = 0, n_all, 0, y
    if start is not None and end is not None:
        g0 = max(0, int(np.floor(float(start) * 100)))
        g1 = min(n_all, int(np.ceil(float(end) * 100)) + 1)
        if g1 <= g0:
            raise ValueError("구간이 비어 있습니다.")
        off = max(0, g0 - 30)  # 앞뒤 0.3초 (창 128ms의 두 배 넘게)
        last = min(n_all, g1 + 30)
        seg = y[off * MP.HOP: (last - 1) * MP.HOP + 1]
    t0 = __import__("time").perf_counter()
    c = MP.candidates(seg, int(args.get("max_voices", 2)), float(args.get("fmin", MP.FMIN)),
                      float(args.get("fmax", MP.FMAX)), _progress)
    a, b = g0 - off, g1 - off
    out = MP.Candidates(c.f0_hz[a:b], c.salience[a:b], c.evidence[a:b], c.odd_even[a:b], c.frame_db[a:b], g0)
    out.save(os.path.join(args["out_dir"], "multipitch.npz"))
    info = {"frames": int(b - a), "start_frame": int(g0), "total_frames": int(n_all),
            "max_voices": int(args.get("max_voices", 2)), "fmin": float(args.get("fmin", MP.FMIN)),
            "fmax": float(args.get("fmax", MP.FMAX)), "code_version": MP.CODE_VERSION,
            "elapsed_s": round(__import__("time").perf_counter() - t0, 3), "versions": _versions()}
    with open(os.path.join(args["out_dir"], "info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False)
    return info


def _need_torch() -> None:
    """M0TET에 쓸 PyTorch가 있는지. 없거나 낮으면 이유를 나눠 알린다."""
    from importlib import metadata

    from amp.core.install_hints import located
    from amp.engine.harmony.m0tet import ModelError, torch_issue

    try:
        have = metadata.version("torch")
    except metadata.PackageNotFoundError:
        have = ""
    why = torch_issue(have)
    if why:
        raise ModelError("missing_torch" if not have else "torch_version", f"{why} {located('separation')}을 실행하면 설치합니다.")


def cmd_harmony_region(args: dict) -> dict:
    """v0.7.4: 선택 구간 화음 분석. args: input, start, end, settings, out_dir (M0TET이면 model_dir, device도).
    결과는 out_dir/result.npz·result.json."""
    import time

    from amp.engine.harmony import analysis as HA
    from amp.project import harmony_io

    settings = HA.HarmonySettings.from_dict(args.get("settings"))
    m0tet = settings.backend == "m0tet"
    settings.validate(("m0tet",) if args.get("model_dir") else ())  # 실행할 수 없는 백엔드면 소리를 읽기 전에 알린다
    if m0tet:
        _need_torch()
    audio = _load(args["input"])
    _progress(0.05, "오디오 디코딩 완료")
    y, sr = audio.mono(), audio.sample_rate
    window = HA.window_info(len(y), sr, audio.samples.shape, float(args["start"]), float(args["end"]))
    del audio
    t0 = time.perf_counter()
    report = lambda f, m: _progress(0.05 + 0.93 * f, m)  # noqa: E731
    device = "cpu"
    if m0tet:
        from amp.engine.harmony import m0tet_model as MM

        r = MM.analyze_array(y, sr, settings, float(args["start"]), float(args["end"]), args["model_dir"], device=str(args.get("device") or "auto"), progress=report)
        device = r.meta["model_run"].pop("device")
        window.update(read=r.meta["window"]["read"], analysis_rate=MM.RATE)
    else:
        r = HA.analyze_array(y, sr, settings, float(args["start"]), float(args["end"]), report)
    elapsed = round(time.perf_counter() - t0, 3)
    r.meta.update(elapsed_s=elapsed, device=device, precision="float32", versions=_versions(), resources=_resources(), window=window)
    npz, js = harmony_io.result_to_bytes(r)
    for name, data in (("result.npz", npz), ("result.json", js)):
        with open(os.path.join(args["out_dir"], name), "wb") as f:
            f.write(data)
    _progress(0.98, "성부 연결을 확인하는 중")
    try:
        _write_links(r, y, sr, args["out_dir"])
    except Exception:  # noqa: BLE001 - 분석은 끝났다. 부른 쪽이 검사만 다시 해 보고, 그래도 안 되면 실패했다고 적는다
        traceback.print_exc()
    return {"voices": len(r.voices), "notes": sum(len(v.notes) for v in r.voices), "elapsed_s": elapsed}


def _write_links(result, y, sr: int, folder: str) -> int:
    from amp.engine.harmony import links as LK

    found = LK.find_items(result, y, sr)
    with open(os.path.join(folder, "links.json"), "w", encoding="utf-8") as f:
        json.dump(found, f, ensure_ascii=False)
    return len(found)


def cmd_harmony_links(args: dict) -> dict:
    """v0.7.4.5: 저장된 화음 결과의 성부 연결만 검사한다. args: input, dir(result.npz·result.json이 있는 폴더). 결과는 dir/links.json."""
    from pathlib import Path

    from amp.project import harmony_io

    d = Path(args["dir"])
    r = harmony_io.result_from_bytes((d / "result.npz").read_bytes(), json.loads((d / "result.json").read_text(encoding="utf-8")))
    _progress(0.1, "성부 연결을 확인하는 중")
    audio = _load(args["input"])
    return {"links": _write_links(r, audio.mono(), audio.sample_rate, args["dir"])}


def cmd_harmony_separate(args: dict) -> dict:
    """v0.7.5: 선택 구간의 성부 음원 분리. args: input, start, end, transcriber_dir, head_dir, device, out_dir.
    결과는 out_dir의 slot_1~5.wav, mix.wav, result.npz·json, worker.json. 부른 쪽이 확인하고 목록에 올린다.
    v0.7.5.1: join이 있으면 30초 경계를 겹쳐 잇는다 (joins.Setting의 record)."""
    import time
    from pathlib import Path

    from amp.engine.harmony import joins as J
    from amp.engine.harmony import m0tet as M
    from amp.engine.harmony import separate as SP

    _need_torch()
    from amp.engine.harmony import vespa_model as VM

    st = J.setting_of(args["join"]) if args.get("join") else None

    audio = _load(args["input"])
    _progress(0.05, "오디오 디코딩 완료")
    y, sr, channels = audio.mono(), audio.sample_rate, int(audio.samples.shape[1])
    del audio
    w = M.model_window(len(y), sr, float(args["start"]), float(args["end"]), st.overlap / J.V.RATE if st else 0.0)
    t0 = time.perf_counter()
    out, info = VM.run(args["transcriber_dir"], args["head_dir"], y[w.read_start:w.read_end], sr, str(args.get("device") or "auto"),
                       lambda f, m: _progress(0.05 + 0.8 * f, m), st)
    _progress(0.86, "성부 연결을 확인하는 중")
    cut, r, record = SP.build(out, w, y, sr)
    _progress(0.93, "성부 음원을 쓰는 중")
    t1 = time.perf_counter()
    files, mix = SP.write(Path(args["out_dir"]), cut, r, sr, y[w.start:w.end])
    for x, f in zip(record["slots"], files):
        x.update(f)
    if out.get("raw_joins"):
        record["join_file"] = SP.write_joins(Path(args["out_dir"]), out["raw_joins"])
    got = {"mix": mix, "sample_rate": sr, "frames": int(cut.shape[1]), "window": {**w.to_dict(), "channels": channels}, "device": info["device"], "precision": "float32",
           "versions": _versions(), "resources": _resources(),
           "timing": {"load_s": info["load_s"], "infer_s": info["infer_s"], "write_s": round(time.perf_counter() - t1, 3), "total_s": round(time.perf_counter() - t0, 3)}, **record}
    with open(os.path.join(args["out_dir"], SP.WORKER), "w", encoding="utf-8") as f:
        json.dump(got, f, ensure_ascii=False, allow_nan=False)
    _progress(1.0, "성부 음원 분리 완료")
    return {"frames": got["frames"], "sounding": sum(x["sounding"] for x in record["slots"])}


def cmd_acoustic_features(args: dict) -> dict:
    """v0.7.0: 프레임 음향 지표 (RMS·스펙트럼 중심·평탄도·고역 비율·HNR·H1-H2). f0는 args["f0_npz"]의 f0_hz.

    v0.7.2: args["jobs"]를 주면 소리가 필요한 분석도 함께 한다 → detail.json.
    {"kind": "vibrato", "id", "f0_npz", "onsets"} 비브라토(파형 측정) · {"kind": "breath", "id", "f0_npz"} 호흡 v2 ·
    {"kind": "evidence", "id", "f0_npz", "regions"} 피치 모델 불일치 구간의 파형 근거"""
    import numpy as np

    from amp.engine.acoustics.features import VERSION, frame_features
    from amp.engine.dsp.pitch import to_pitch_sr

    def curve(path):
        with np.load(path, allow_pickle=False) as z:
            return z["f0_hz"].astype(np.float64)

    audio = _load(args["input"])
    mono, sr = audio.mono(), audio.sample_rate
    del audio
    y = to_pitch_sr(mono, sr)
    jobs = list(args.get("jobs") or [])
    info = {"version": VERSION, "versions": _versions()}
    if args.get("features", True):
        _progress(0.1, "음향 지표 계산 중")
        feat = frame_features(y, curve(args["f0_npz"]) if args.get("f0_npz") else None)
        np.savez_compressed(os.path.join(args["out_dir"], "features.npz"), **feat)
        info["frames"] = int(len(feat["rms_db"]))
    detail = {}
    for i, j in enumerate(jobs):
        _progress(0.4 + 0.55 * i / len(jobs), {"vibrato": "비브라토를 파형에서 재는 중", "breath": "호흡 찾는 중",
                                              "evidence": "피치 후보를 파형과 견주는 중"}[j["kind"]])
        f0 = curve(j["f0_npz"])
        if j["kind"] == "vibrato":
            from amp.engine.acoustics import vibrato as VB

            detail[j["id"]] = [{k: v for k, v in s.to_dict().items() if k != "duration"} for s in VB.analyze(f0, y, onsets=j.get("onsets") or None)]
        elif j["kind"] == "evidence":  # v0.7.2 교차 검증: f0_hz는 (모델, 프레임)
            from amp.compare import adaptive as AD

            detail[j["id"]] = AD.evidence(y, f0, [tuple(r) for r in j["regions"]])
        else:
            from amp.engine.acoustics import breath2 as B2

            detail[j["id"]] = B2.detect(mono, sr, f0).to_dict()
    if jobs:
        with open(os.path.join(args["out_dir"], "detail.json"), "w", encoding="utf-8") as f:
            json.dump(detail, f, ensure_ascii=False)
    with open(os.path.join(args["out_dir"], "info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f)
    _progress(1.0, "음향 지표 완료")
    return info


def cmd_tempo(args: dict) -> dict:
    from amp.engine.dsp.tempo import estimate_tempo

    audio = _load(args["input"])
    _progress(0.3, "BPM 추정 중")
    result = estimate_tempo(audio.mono(), audio.sample_rate)
    result["versions"] = _versions()
    with open(os.path.join(args["out_dir"], "tempo.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)
    _progress(1.0, "BPM 추정 완료")
    return result


def _vocals_16k(path: str):
    import numpy as np
    from scipy.signal import resample_poly

    audio = _load(path)
    y = audio.mono().astype(np.float32)
    if audio.sample_rate != 16000:
        from math import gcd

        g = gcd(int(audio.sample_rate), 16000)
        y = resample_poly(y, 16000 // g, int(audio.sample_rate) // g).astype(np.float32)
    return y


def _frame_rms_db(y, hop: int = 320):
    import numpy as np

    n = max(1, len(y) // hop)
    seg = np.asarray(y[: n * hop], dtype=np.float64).reshape(n, hop)
    return 20 * np.log10(np.sqrt(np.mean(seg ** 2, axis=1)) + 1e-9)


def _ranges_mask(ranges, n: int, dt: float):
    import numpy as np

    m = np.zeros(n, dtype=bool)
    for a, b in ranges or ():
        m[max(0, int(float(a) / dt)): min(n, int(float(b) / dt) + 1)] = True
    return m


def cmd_asr(args: dict) -> dict:
    import numpy as np

    from amp.lyrics import asr
    from amp.lyrics.ctc import activity_mask

    y = _vocals_16k(args["input"])
    _progress(0.01, "보컬 불러옴")
    ranges = args.get("no_vocal_ranges") or ()
    blocked = _ranges_mask(ranges, len(y) // 320, 0.02)
    y_in = y.copy()
    for a, b in ranges:  # 보컬 없는 구간은 소리를 지워 넣는다 (반주가 섞인 전주에서 가사를 지어내지 않게)
        y_in[int(float(a) * 16000): int(float(b) * 16000)] = 0.0
    region = args.get("region")  # v0.7.0 선택 구간만 다시 인식: 그 구간(앞뒤 0.5초 여유)만 잘라 넣고 시각을 되돌린다
    offset = 0.0
    if region:
        a0 = max(0.0, float(region[0]) - asr.REGION_PAD_S)
        b0 = min(len(y_in) / 16000.0, float(region[1]) + asr.REGION_PAD_S)
        y_in = y_in[int(a0 * 16000): int(b0 * 16000)]
        offset = a0
    opts = dict(args.get("options") or {})
    if region:
        opts["gap_fill"] = False
    more = {} if args.get("allow_download", True) else {"allow_download": False}
    if args.get("budget"):  # v0.7.6.1 성부 가사: 시간과 되풀이의 한도. 메인 보컬은 주지 않으므로 예전과 같다
        from amp.lyrics.budget import Budget

        more |= {"budget": Budget(**args["budget"]), "limit": lambda s: emit("limit", seconds=round(float(s), 1))}
    other = args.get("recognizer")  # v0.8.0: 사용자가 고른 다른 모델. 주지 않으면 예전과 같다
    if other and other["key"] == "qwen3-asr-0.6b":
        from amp.lyrics import qwen_asr

        result = qwen_asr.transcribe(y_in, path=other["path"], language=args.get("language", "auto"), device=args.get("device", "auto"), report=_progress, **{k: v for k, v in more.items() if k != "allow_download"},
                                     **({"longest": float(opts["longest"])} if opts.get("longest") else {}))
    else:
        if other:
            more["local"] = other["path"]
        result = asr.transcribe(y_in, model_name=args.get("model", "auto"), language=args.get("language", "auto"),
                                device=args.get("device", "auto"), download_root=args["download_root"], report=_progress,
                                options=opts or None, **more)
    if region:
        result["segments"] = asr.shift_segments(result["segments"], offset, float(region[0]), float(region[1]))
        result["region"] = [float(region[0]), float(region[1])]
    db = _frame_rms_db(y)
    act = activity_mask(db, floor_db=20.0)
    ref = float(np.percentile(db, 95)) if len(db) else 0.0
    for seg in result["segments"]:  # 환각 검사 근거: 그 구간에 실제로 보컬이 있는가
        a, b = int(seg["start"] / 0.02), max(int(seg["start"] / 0.02) + 1, int(seg["end"] / 0.02))
        seg["activity"] = float(np.mean(act[a:b])) if a < len(act) else 0.0
        seg["level_db"] = float(np.median(db[a:b]) - ref) if a < len(db) else -120.0
        seg["in_no_vocal"] = float(np.mean(blocked[a:b])) if a < len(blocked) else 0.0
    result["versions"] = _versions()
    result.setdefault("stats", {}).update(_resources())  # 최대 RAM·GPU 메모리 (진단·실행 기록용)
    with open(os.path.join(args["out_dir"], "asr.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)
    return {"segments": len(result["segments"]), "language": result["language"], "device": result["device"],
            "model": result["model"]}


def cmd_emissions(args: dict) -> dict:
    import numpy as np

    from amp.lyrics import mms
    from amp.engine.dsp.separation import choose_device

    y = _vocals_16k(args["input"])
    _progress(0.01, "보컬 불러옴")
    model_dir = args["model_dir"]
    actual, note = choose_device(args.get("device", "auto"))  # torch가 없으면 ImportError → 내려받기 전에 멈춘다
    if not mms.is_downloaded(model_dir):
        if not args.get("allow_download", True):  # v0.7.6 성부 가사: 물어보지 않고 받지 않는다
            from amp.lyrics.asr import AsrError

            if os.path.exists(mms.model_path(model_dir)):
                raise AsrError("model_damaged", "가사 정렬 모델(MMS_FA) 파일의 크기가 공식 파일과 다릅니다. 받다가 끊겼을 수 있습니다. 파일은 그대로 두었습니다.")
            raise AsrError("model_missing", "가사 정렬 모델(MMS_FA)이 이 컴퓨터에 없습니다. 내려받지 않았습니다. '모델 관리'에서 상태를 보세요.")
        mms.download(model_dir, lambda f, m: _progress(0.02 + 0.3 * f, m))
    import time

    from amp.lyrics.asr import is_oom

    t0, model = time.monotonic(), None
    try:
        model = mms.load(model_dir, actual)
    except Exception as e:  # noqa: BLE001
        if not (actual == "cuda" and is_oom(e)):
            raise
    if model is None:  # v0.9.9: 올리는 도중에 모자라면 'internal' 오류로 끝났다. 계산하다 모자란 때와 같게 한다
        import torch

        torch.cuda.empty_cache()
        actual, note = "cpu", "GPU 메모리가 부족해 CPU로 다시 계산했습니다."
        model = mms.load(model_dir, actual)
    load_s = time.monotonic() - t0
    t1 = time.monotonic()
    if actual == "cpu":
        from amp.engine import threads as TH

        TH.attach(*(m for n, m in model.named_modules() if type(m).__name__ == "_Layer"))
    clips = args.get("clips")  # v0.7.7: 이 구간들만 짧게 잘라 다시 계산해 앞의 결과(base)에 끼운다
    if clips:
        with np.load(args["base"], allow_pickle=False) as z:
            whole = z["logp"].astype(np.float32)
        run = lambda x, dev, tell: mms.splice(model, x, whole, clips, dev, tell)  # noqa: E731
    else:
        run = lambda x, dev, tell: mms.emissions(model, x, dev, tell)  # noqa: E731
    try:
        lp = run(y, actual, lambda f, m: _progress(0.35 + 0.63 * f, m))
    except Exception as e:  # noqa: BLE001
        if actual == "cuda" and "out of memory" in str(e).lower():
            import torch

            torch.cuda.empty_cache()
            model = model.to("cpu")
            actual, note = "cpu", "GPU 메모리가 부족해 CPU로 다시 계산했습니다."
            lp = run(y, "cpu", lambda f, m: _progress(0.35 + 0.63 * f, m))
        else:
            raise
    rms_db = _frame_rms_db(y)[: len(lp)]
    if len(rms_db) < len(lp):
        rms_db = np.pad(rms_db, (0, len(lp) - len(rms_db)), constant_values=-120.0)
    np.savez_compressed(os.path.join(args["out_dir"], "emissions.npz"), logp=lp.astype(np.float16),
                        rms_db=rms_db.astype(np.float32), frame_s=np.float64(mms.HOP / mms.SAMPLE_RATE))
    info = {"model": mms.MODEL_NAME, "license": mms.LICENSE, "device": actual, "note": note or "",
            "frames": int(len(lp)), "versions": _versions(),
            "stats": {"load_s": round(load_s, 2), "emissions_s": round(time.monotonic() - t1, 2),
                      "audio_s": round(len(y) / 16000.0, 2), **_resources()}}
    with open(os.path.join(args["out_dir"], "info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False)
    _progress(1.0, "정렬 모델 계산 완료")
    return info


def cmd_ctc_align(args: dict) -> dict:
    import numpy as np

    from amp.lyrics import ctc, mms

    with np.load(args["emissions"], allow_pickle=False) as z:
        logp = z["logp"].astype(np.float32)
        rms_db = z["rms_db"].astype(np.float64)
        dt = float(z["frame_s"])
    if args.get("alike"):  # 실험(v0.8.8): 사용자가 켰을 때만
        logp = ctc.alike(logp, [[mms.LABEL_INDEX[c] for c in g] for g in ctc.ALIKE])
    act = ctc.activity_mask(rms_db)
    act &= ~_ranges_mask(args.get("no_vocal_ranges"), len(act), dt)
    units = [ctc.Unit(u["id"], tuple(mms.LABEL_INDEX[c] for c in u.get("reading", "") if c in mms.LABEL_INDEX),
                      int(u.get("line", 0))) for u in args["units"]]
    anchors = {int(i): (float(a), float(b)) for i, a, b in args.get("anchors") or ()}
    soft = {int(i) for i in args.get("soft_anchors") or ()}
    _progress(0.1, f"음절 {len(units)}개 정렬 중")
    if args.get("windows"):  # v0.7.6: 묶음마다 정해 준 때 안에서만 찾는다 [[첫 음절, 끝 음절(미포함), 시작 초, 끝 초], …]
        (results, warnings), released = ctc.align_windows(logp, units, args["windows"], dt=dt, star=mms.STAR, blank=mms.BLANK, active=act), []
    else:
        results, warnings, released = ctc.align(logp, units, dt=dt, star=mms.STAR, blank=mms.BLANK, anchors=anchors,
                                                active=act, soft=soft)
    more = {}
    if args.get("check") and results:  # v0.7.6.1: 조건을 바꿔 다시 놓아 본 시각. 결과는 고치지 않는다
        _progress(0.6, "정렬을 다른 조건으로 확인하는 중")
        more["check"] = ctc.cross_check(logp, units, results, dt=dt, star=mms.STAR, blank=mms.BLANK, active=act, anchors={i: x for i, x in anchors.items() if units[i].syllable_id not in {r.syllable_id for r in results}}, spans=args.get("windows"))
    _progress(1.0, "정렬 완료")
    return {**more, "results": [{"id": r.syllable_id, "start": r.start, "end": r.end, "confidence": r.confidence,
                         "start_source": r.start_source, "end_source": r.end_source, "detected_end": r.detected_end}
                        for r in results], "warnings": warnings,
            "released": [units[i].syllable_id for i in released]}


def cmd_check_model(args: dict) -> dict:
    """RoFormer 모델 파일 확인: 텐서만 읽어 구조를 맞춰 보고 요약을 돌려준다 (분리는 하지 않음)."""
    from amp.engine.dsp import roformer
    from amp.engine.dsp.separation import SeparationError

    _progress(0.1, "모델 파일 읽는 중")
    try:
        model, cfg, notes = roformer.load_model(args["checkpoint"], args.get("config") or None)
    except roformer.RoformerError as e:
        raise SeparationError(e.code, str(e)) from e
    _progress(0.9, "확인 완료")
    return {"params": int(sum(p.numel() for p in model.parameters())), "notes": notes,
            "config": {k: v for k, v in cfg.to_dict().items() if k in (
                "dim", "depth", "num_bands", "num_stems", "stereo", "sample_rate", "stft_n_fft", "stft_hop_length",
                "chunk_size", "num_overlap", "target")},
            "identity": roformer.file_identity(args["checkpoint"])}


def cmd_dereverb(args: dict) -> dict:
    """보컬 리버브 제거 (실험): input의 보컬에서 울림을 지워 out에 24비트 WAV로 쓴다. input은 읽기만 한다."""
    import importlib.util

    from amp.core.install_hints import script
    from amp.engine.dsp import roformer
    from amp.engine.dsp.separation import SeparationError

    if importlib.util.find_spec("torch") is None:
        raise SeparationError("missing_dependency", f"PyTorch가 설치되어 있지 않습니다. {script('separation')}을 실행하세요.")
    from amp.engine.dsp.dereverb import clean

    audio = _load(args["input"])
    _progress(0.01, "보컬 읽음")
    try:
        y, info = clean(audio.samples, audio.sample_rate, args["checkpoint"], str(args.get("config") or ""), args.get("device", "auto"),
                        _progress, bool(args.get("cpu_fallback", True)), bool(args.get("tidy", True)),
                        [tuple(r) for r in args.get("no_vocal") or ()])
    except roformer.RoformerError as e:
        raise SeparationError(e.code, str(e)) from e
    _write_wav(args["out"], y, audio.sample_rate)
    info.update(frames=audio.frames, sample_rate=audio.sample_rate, versions=_versions())
    return info


def cmd_probe(args: dict) -> dict:
    from amp.engine.dsp.separation import probe

    return probe()


COMMANDS = {"separate": cmd_separate, "pitch": cmd_pitch, "pitch_region": cmd_pitch_region,
            "pitch_model": cmd_pitch_model, "multipitch": cmd_multipitch, "harmony_region": cmd_harmony_region, "harmony_links": cmd_harmony_links,
            "harmony_separate": cmd_harmony_separate,
            "acoustic_features": cmd_acoustic_features, "tempo": cmd_tempo, "probe": cmd_probe,
            "check_model": cmd_check_model, "dereverb": cmd_dereverb, "asr": cmd_asr,
            "emissions": cmd_emissions, "ctc_align": cmd_ctc_align}


def main(argv: list[str] | None = None) -> int:
    global _PROTO
    parser = argparse.ArgumentParser(prog="amp.engine.worker")
    parser.add_argument("command", choices=sorted(COMMANDS))
    parser.add_argument("--args-json", default="{}")
    # 인자가 길면(가사 정렬: 음절 수백 개) Windows 명령줄 한도(32,767자)를 넘으므로 GUI는 파일로 넘긴다
    parser.add_argument("--args-file", default=None)
    ns = parser.parse_args(argv)
    _PROTO = sys.stdout
    sys.stdout = sys.stderr  # 라이브러리가 print해도 프로토콜 줄을 망치지 않게
    try:
        if ns.args_file:
            with open(ns.args_file, encoding="utf-8") as f:
                args = json.load(f)
        else:
            args = json.loads(ns.args_json)
        from amp.engine.threads import Share

        with Share() if ns.command in ("asr", "emissions") else contextlib.nullcontext():
            result = COMMANDS[ns.command](args)
    except Exception as e:  # noqa: BLE001 - 모든 오류를 코드와 함께 부모에게 알린다
        code, message = _classify(e)
        emit("error", code=code, message=message, detail=traceback.format_exc()[-4000:])
        return 1
    result = dict(result)
    result["resources"] = _resources()
    emit("result", **result)
    return 0


def _peak_rss_mb() -> float | None:
    """이 프로세스의 최대 상주 메모리(MB). 얻지 못하면 None."""
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class _PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

            k32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
            pmc = _PMC()
            pmc.cb = ctypes.sizeof(_PMC)
            if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                return None
            return round(pmc.PeakWorkingSetSize / 2**20, 1)
        if os.path.exists("/proc/self/status"):
            # Linux: ru_maxrss는 exec 전 부모 프로세스의 최대치를 물려받는다(GUI·검증 도구의 메모리가 섞임).
            # VmHWM은 지금 주소 공간만의 최대치다.
            with open("/proc/self/status", encoding="ascii", errors="replace") as f:
                for line in f:
                    if line.startswith("VmHWM:"):
                        return round(int(line.split()[1]) / 1024, 1)  # kB
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # macOS: 바이트
        return round(peak / (2**20 if sys.platform == "darwin" else 1024), 1)
    except Exception:  # noqa: BLE001 - 측정 실패가 분석 실패가 되면 안 된다
        return None


def _resources() -> dict:
    from amp.engine import threads as TH

    out: dict = {"peak_rss_mb": _peak_rss_mb(), **TH.record()}
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            if torch.cuda.is_available() and torch.cuda.is_initialized():
                out["gpu_peak_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
                out["gpu_reserved_mb"] = round(torch.cuda.max_memory_reserved() / 2**20, 1)
                out["gpu_name"] = torch.cuda.get_device_name(0)
        except Exception:  # noqa: BLE001
            pass
    return out


def _classify(e: Exception) -> tuple[str, str]:
    from amp.core.errors import AudioLoadError
    from amp.engine.dsp.pitch_models import PitchModelError
    from amp.engine.dsp.separation import SeparationError
    from amp.engine.harmony.m0tet import ModelError
    from amp.lyrics.asr import AsrError

    if isinstance(e, (SeparationError, AsrError, PitchModelError, ModelError)):
        return e.code, str(e)
    if isinstance(e, KeyboardInterrupt):
        return "cancelled", "취소되었습니다."
    if isinstance(e, AudioLoadError):
        return "decode", str(e)
    if isinstance(e, ImportError):
        return "missing_dependency", f"필요한 라이브러리를 불러오지 못했습니다 ({getattr(e, 'name', '') or e})."
    if isinstance(e, MemoryError):
        return "oom", "메모리가 부족해 분석을 마치지 못했습니다."
    if isinstance(e, OSError) and (e.errno == errno.ENOSPC or getattr(e, "winerror", None) in (39, 112)):
        return "disk_full", f"디스크 공간이 부족해 결과를 쓰지 못했습니다: {e.filename or ''}"
    if isinstance(e, PermissionError):
        return "permission", f"파일에 쓸 권한이 없습니다 (읽기 전용 폴더일 수 있습니다): {e.filename or ''}"
    return "internal", f"{type(e).__name__}: {e}"


if __name__ == "__main__":
    sys.exit(main())
