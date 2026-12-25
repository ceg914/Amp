"""시험용 분리 결과: 손으로 만든 파형을 실제와 같은 길로 보관소에 올린다. 모델은 돌리지 않는다."""

import numpy as np

from amp.engine.harmony import analysis as HA
from amp.engine.harmony import separate as SP
from amp.engine.harmony import vespa as V
from amp.project import separation_store as ST


def f0_result(rows, start, end):
    """[(슬롯, [(시작, 끝, Hz)])] → 모델 내부 F0 결과."""
    from amp.core.model import Note

    g0, g1 = int(np.ceil(start * 100 - 1e-6)), int(np.floor(end * 100 + 1e-6)) + 1
    voices, slots = [], []
    for slot, spans in rows:
        f, ns = np.full(g1 - g0, np.nan, np.float32), []
        for a, b, hz in spans:
            f[max(0, round(a * 100) - g0):max(0, round(b * 100) - g0)] = hz
            ns.append(Note(f"f0s{slot}n{len(ns)}", a, b, int(round(69 + 12 * np.log2(hz / 440)))))
        v = HA.AutoVoice(f"f0v{slot}", f"Voice {len(voices) + 1:02d}", f, np.where(np.isfinite(f), 0.9, 0).astype(np.float32), np.zeros(g1 - g0, np.uint8), tuple(ns), {})
        voices.append(v)
        slots.append({"slot": slot, "voice_id": v.voice_id})
    return HA.RegionResult(f"f0r{start}", start, end, g0, tuple(voices), meta={"model": {"id": "vespa_f0", "name": "성부 분리 모델의 내부 F0"}, "slots": slots})


def make(harmony, waves=None, sr=44100, offset=0, frames=44100, rows=None, sounding=None, doubts=(), input_id="stems:x", input_kind="vocals", region_id="region_001"):
    rng = np.random.default_rng(3)
    y = np.asarray(waves, np.float32) if waves is not None else (0.1 * rng.standard_normal((V.SLOTS, frames))).astype(np.float32)
    n = y.shape[1]
    start, end = offset / sr, (offset + n) / sr
    tmp = ST.begin(harmony)
    files, mix = SP.write(tmp, y, f0_result(rows or [(0, [(start + 0.1, start + 0.5, 220.0)])], start, end), sr, y.sum(0))
    slots = [{"slot": i, "voiced_s": round(float(n / sr), 2), "active": True, "sounding": bool(np.any(y[i])) if sounding is None else i in sounding, "reason": "",
              "mean_voicing": 0.9, "peak": float(np.abs(y[i]).max()), "rms_db": -20.0, **f} for i, f in enumerate(files)]
    meta = {"schema": ST.SCHEMA, "created": f"2026-01-01T00:00:{len(ST.listing(harmony)):02d}+00:00", "region_id": region_id, "start": start, "end": end,
            "key": SP.key_of("h" * 64, start, end), "input": {"kind": input_kind, "id": input_id, "hash": "h" * 64, "label": "보컬 (시험)"}, "source_sha256": "s" * 64,
            "model": V.record(), "mix": mix, "sample_rate": sr, "frames": n, "window": {"selection": [offset, offset + n]}, "device": "cpu", "timing": {}, "resources": {},
            "slots": slots, "doubts": list(doubts), "joins": [], "slot_perms": [], "residual_db": -30.0, "input_rms_db": -20.0}
    return ST.publish(tmp, meta, harmony)
