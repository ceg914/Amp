"""30초 경계를 잇는 방식의 비교 (v0.7.5.1, 명세 3·4장). 규칙은 docs/eval_v0751/rules.md에 먼저 적었다. 앱은 이 파일을 쓰지 않는다.

    python -m amp.devtools.voice_join_eval causes --out 원인.json              v0.7.5 최종 자료의 이음매 20곳을 나눠 본다
    python -m amp.devtools.voice_join_eval same   --jobs 3 --out 같음.json     30초 이하 61개가 두 방식에서 비트까지 같은지
    python -m amp.devtools.voice_join_eval dev    --jobs 3 --out 개발.json     방식과 채점기를 맞출 때
    python -m amp.devtools.voice_join_eval final  --jobs 3 --out 최종.json     코드·채점기를 커밋한 뒤 한 번
    python -m amp.devtools.voice_join_eval show   결과.json

    S0 공식 방식 · S1 겹쳐 읽고 음색으로만 잇기 · S2 S1에 겹친 구간으로 확인하기 · S3 S2에서 두 조각이 가장 비슷한 자리를 찾아 잇기 (후보. 최종 평가에서 채택하지 않아 앱은 S0만 쓴다)
    채보: A harmonic_v2 · B M0TET linear · C 모델 내부 F0(S0) · D0 분리(S0) 뒤 다시 채보 · D3 분리(S3) 뒤 다시 채보 · E 정답 파형 다시 채보

- 기존 클릭 판정기(voice_sep_score.click)는 고치지 않고 그대로 부른다. 파일 전체를 훑는 판정은 따로 센다
- 네 방식은 같은 네트워크 출력을 나눠 쓴다. 같은 조각을 두 번 계산하지 않을 뿐이고 앱이 부르는 함수는 같다
- 합성 자료다. 실제 노래의 음질이나 정확도로 쓰지 않는다
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from amp.devtools import voice_join_cases as JC
from amp.devtools import voice_sep_cases as CS
from amp.devtools import voice_sep_eval as EV
from amp.devtools import voice_sep_score as SC
from amp.engine.harmony import joins as J

SR = CS.SR
METHODS = {"S0": None, "S1": J.Setting(evidence=False, seek=False), "S2": J.Setting(seek=False), "S3": J.Setting()}
NOTES = {"A": "harmonic_v2", "B": "m0tet", "C": "vespa_f0", "D0": "vespa_revoice", "D3": "vespa_revoice", "E": "stem_revoice"}
DIGEST = {"dev": "ab37002d30f91bbb", "final": "4700068ae89f46c8"}  # rules.md
LIMIT = {"click_rate": 0.10, "si_sdr_drop": 0.2, "note_drop": 0.01}


class Memo:
    """같은 조각을 다시 계산하지 않는다. 한 곡이 끝나면 버린다."""

    def __init__(self, net) -> None:
        self.net, self.window, self.kept = net, net.window, {}

    def __call__(self, x):
        k = hashlib.sha256(x.numpy().tobytes()).hexdigest()
        if k not in self.kept:
            self.kept[k] = self.net(x)
        return self.kept[k]


def separate(net, y: np.ndarray, sr: int, setting):
    """앱의 작업 프로세스와 같은 순서 → (EV.Separated, joins, 섞기 전 겹친 구간)."""
    from amp.engine.harmony import m0tet as M
    from amp.engine.harmony import separate as SP
    from amp.engine.harmony import vespa_model as VM

    y = np.ascontiguousarray(np.asarray(y, np.float32))
    w = M.model_window(len(y), sr, 0.0, len(y) / sr, setting.overlap / J.V.RATE if setting else 0.0)
    t0 = time.perf_counter()
    out = VM.separate(net, y[w.read_start:w.read_end], sr, setting=setting)
    cut, r, rec = SP.build(out, w, y, sr)
    return EV.Separated(cut, r, rec["slots"], [int(j["sample"]) for j in rec["joins"]], round(time.perf_counter() - t0, 3)), rec["joins"], out.get("raw_joins", [])


# --- 재기 ------------------------------------------------------------------------------------------


def spikes(x: np.ndarray, mix: np.ndarray, sr: int = SR) -> list[int]:
    """보조 판정: 파일 전체에서 앞뒤 75ms의 99.5백분위보다 CLICK_RATIO배 이상 튀는 표본. 혼합음도 같은 자리에서 튀면 뺀다. 50ms마다 하나까지."""
    n = sr // 20
    d = np.abs(np.diff(np.asarray(x, np.float64)))
    out = []
    for b in range(1, len(d) // n - 1):
        z = d[b * n: (b + 1) * n]
        i = int(z.argmax())
        if SC.db(z[i] ** 2) >= SC.CLICK_DB and z[i] >= SC.CLICK_RATIO * np.percentile(d[(b - 1) * n: (b + 2) * n], 99.5) and SC.click(x, b * n + i + 1, sr) >= SC.CLICK_RATIO > SC.click(mix, b * n + i + 1, sr):
            out.append(b * n + i + 1)
    return out


def wrong_links(est: np.ndarray, refs: np.ndarray, at: list[int], sr: int = SR) -> tuple[list[dict], int]:
    """경계마다 앞 2초와 뒤 2초에서 정답에 가장 맞는 슬롯이 다른 곳, 볼 수 있던 수 (rules.md)."""
    w, out, n = 2 * sr, [], 0
    for s in at:
        A, B = slice(max(0, s - w), s), slice(s, s + w)
        for r, ref in enumerate(refs):
            if not all((SC._frames(ref[z], sr) > 1e-6).sum() * SC.FRAME_S > 0.5 for z in (A, B)):
                continue
            a, b = ([SC.si_sdr(e[z], ref[z]) for e in est] for z in (A, B))
            if max(a) >= 0 and max(b) >= 0:
                n += 1
                if int(np.argmax(a)) != int(np.argmax(b)):
                    out.append({"at": int(s), "ref": r, "before": int(np.argmax(a)), "after": int(np.argmax(b))})
    return out, n


def shift(est: np.ndarray, mix: np.ndarray, at: list[int], sr: int = SR, reach: int = 8) -> int:
    """경계 앞뒤 0.5초에서 슬롯의 합과 혼합음이 가장 비슷한 어긋남 가운데 가장 큰 값(표본). 밀리거나 되풀이됐으면 0이 아니다."""
    total, worst, n = est.sum(0), 0, sr // 2
    for s in at:
        for a in (s - n, s):
            if a - reach < 0 or a + n + reach > len(mix) or float(np.square(mix[a:a + n], dtype=np.float64).sum()) < 1e-6:
                continue
            c = [float(np.dot(total[a:a + n].astype(np.float64), mix[a + k: a + n + k])) for k in range(-reach, reach + 1)]
            worst = max(worst, abs(int(np.argmax(c)) - reach))
    return worst


def holes(joins: list[dict], raw: list[dict], est: np.ndarray, sr: int = SR) -> list[dict]:
    """섞은 자리에서 두 조각은 소리가 나는데 섞은 소리가 둘 가운데 작은 쪽보다 1dB 넘게 작은 5ms (새 무음·상쇄)."""
    h, out = sr // 200, []
    for j, r in zip(joins, raw):
        for t in range(j["from"], j["to"] - h + 1, h):
            q = slice(t - j["overlap"][0], t - j["overlap"][0] + h)
            for k in range(len(est)):
                a, b, m = (SC.db(float(np.square(v, dtype=np.float64).mean())) for v in (r["before"][k][q], r["after"][k][q], est[k][t:t + h]))
                if min(a, b) > -60 and m < min(a, b) - 1:
                    out.append({"at": t, "slot": k, "db": round(m - min(a, b), 1)})
    return out


def measure(s: EV.Separated, joins: list[dict], raw: list[dict], stems, y: np.ndarray, what: list[str], sr: int = SR) -> dict:
    """한 곡, 한 방식. 경계마다 섞기 시작·가운데·끝을 보고, 예전에 끊던 30초 자리도 본다. 새 상쇄는 섞기 전 조각과 표본이 맞는 44.1kHz에서만 센다."""
    span = J.SPAN * sr / J.V.RATE
    old = [round(k * span) for k in range(1, 1 + int((len(y) - 1) // span))]
    groups = [[j["from"], j["sample"], j["to"]] if "from" in j else [j["sample"]] for j in joins]
    at = [int(j["sample"]) for j in joins]
    row = SC.score(s.waves, stems, y, sr, sorted({k for g in groups for k in g} | set(old)))
    hit = {k["at"] for k in row["clicks"]}
    bad, seen = wrong_links(s.waves, stems, at, sr)
    on = [x["slot"] for x in s.slots if x["sounding"]]
    scan = {k: spikes(s.waves[k], y, sr) for k in on}
    near = lambda p: any(abs(p - g) <= sr // 10 for q in groups for g in q)  # noqa: E731
    bounds = [{"at": a, "t": round(a / sr, 3), "event": what[i] if i < len(what) else "", "clicked": sorted({k["slot"] for k in row["clicks"] if k["at"] in {*g, *old[i:i + 1]}}),
               "ratio": max((k["ratio"] for k in row["clicks"] if k["at"] in {*g, *old[i:i + 1]}), default=0.0), "perm": joins[i]["perm"], "by": joins[i].get("by"),
               "unsure": joins[i].get("unsure", []), "wrong": [b for b in bad if b["at"] == a]} for i, (a, g) in enumerate(zip(at, groups))]
    return {"sound": row, "bounds": bounds, "clicks": len(row["clicks"]), "slot_bounds": len(at) * len(on), "old_hit": len(hit & set(old)), "wrong": len(bad), "wrong_n": seen, "flagged": len(on),
            "scan": sum(len(v) for v in scan.values()), "scan_near": sum(near(p) for v in scan.values() for p in v), "holes": holes(joins, raw, s.waves) if sr == J.V.RATE else [],
            "shift": shift(s.waves, y, at, sr), "length": [int(s.waves.shape[1]), len(y)], "frames": int(s.result.frames), "seconds": s.seconds}


def methods_of(name: str, stems, y: np.ndarray, what: list[str], sr: int = SR) -> tuple[dict, dict]:
    """곡 하나를 네 방식으로 분리하고 잰다 → (기록, {방식: 분리 결과})."""
    net, kept, out = Memo(EV.network()), {}, {"name": name, "voices": len(stems), "events": what, "dur": len(y) / sr, "methods": {}, "notes": {}, "stem_scan": sum(len(spikes(x, y, sr)) for x in stems)}
    for m, st in METHODS.items():
        s, joins, raw = separate(net, y, sr, st)
        kept[m], out["methods"][m] = s, measure(s, joins, raw, stems, y, what, sr)
    out["s1_is_s2"] = bool(np.array_equal(kept["S1"].waves, kept["S2"].waves))
    return out, kept


def run_song(split: str, i: int, columns: tuple) -> dict:
    """곡 하나를 네 방식으로 분리하고 채점한다. columns가 있으면 채보도 한다."""
    import torch

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS") or 1))
    c, what = (JC.make(split, i), JC.events(split, i)) if split in JC.SEED else (CS.make("30초 경계", "final", i), [])
    out, kept = methods_of(c.name, c.stems, c.y, what)
    out["song"] = i
    for col in columns:
        k = NOTES[col]
        if k == "vespa_f0":
            r = kept["S0"].result
        elif k == "vespa_revoice":
            s = kept["S3" if col == "D3" else "S0"]
            on = [x["slot"] for x in s.slots if x["sounding"]]
            r = EV.revoice(s.waves[on], SR, [f"slot{q + 1}" for q in on], len(c.y) / SR)
        else:
            r = EV.analyze(k, c.y, SR, c.stems, c.max_voices)
        out["notes"][col] = EV.notes_of(r, c)
    return out


def run_same(kind: str, v: int) -> dict:
    """30초 이하 사례에서 겹쳐 잇기를 골라도 공식 방식과 비트까지 같은가."""
    from amp.engine.harmony import separate as SP

    c = CS.make(kind, "final", v)
    net = Memo(EV.network())
    a, ja, _ = separate(net, c.y, SR, None)
    b, jb, _ = separate(net, c.y, SR, METHODS["S3"])
    notes = lambda r: [(np.nan_to_num(v.f0_hz).tobytes(), v.confidence.tobytes(), [(n.start, n.end, n.pitch) for n in v.notes]) for v in r.voices]  # noqa: E731  음표 id는 만들 때마다 다르다
    return {"case": c.name, "dur": len(c.y) / SR, "waves": bool(np.array_equal(a.waves, b.waves)), "notes": notes(a.result) == notes(b.result), "joins": len(ja) + len(jb),
            "same": bool(np.array_equal(a.waves, b.waves) and notes(a.result) == notes(b.result) and not ja and not jb), "setting": SP.setting_for(J.OVERLAP, 0.0, len(c.y) / SR) is not None}


# --- 원인 ------------------------------------------------------------------------------------------


def _peak(x: np.ndarray, at: int, sr: int, reach: int = 0) -> float:
    return max(SC.click(x, at + k, sr) for k in range(-reach, reach + 1))


def causes(v: int) -> dict:
    """v0.7.5 최종 자료의 64초 사례 하나. 소리가 있는 슬롯 × 경계마다 원시 실수, 저장한 WAV, 재생 버퍼, 원본 발음, 슬롯 연결을 나눠 잰다."""
    import io

    import soundfile as sf

    from amp.app.separation_listen import place

    c = CS.make("30초 경계", "final", v)
    net = Memo(EV.network())
    s, joins, _ = separate(net, c.y, SR, None)
    n, njoins, nraw = separate(net, c.y, SR, METHODS["S3"])
    row = SC.score(s.waves, c.stems, c.y, SR, s.joints)
    ref_of = {x["slot"]: x["ref"] for x in row["voices"] if x["slot"] is not None}
    sounding = sorted({j for j in range(5) if any(k["slot"] == j for k in row["clicks"])} | {j for j in range(5) if SC.db(float(np.square(s.waves[j], dtype=np.float64).mean())) >= SC.ABS_DB
                                                                                     and SC.db(float(np.square(s.waves[j], dtype=np.float64).mean()), float(np.square(c.y, dtype=np.float64).mean())) >= SC.SOUND_DB})
    bad, _ = wrong_links(s.waves, c.stems, s.joints)
    x48 = {k: to_rate(s.waves[k], 48000) for k in sounding}
    rows = []

    def saved(x, sub):
        b = io.BytesIO()
        sf.write(b, x, SR, format="WAV", subtype=sub)
        b.seek(0)
        return sf.read(b, dtype="float32")[0]

    files = {sub: {k: saved(s.waves[k], sub) for k in sounding} for sub in ("FLOAT", "PCM_24", "PCM_16")}
    playing = {r: {k: place(s.waves[k], SR, 0, int(len(c.y) * r / SR), r) for k in sounding} for r in (SR, 48000)}
    for i, at in enumerate(s.joints):
        a48 = int(round(at * 48000 / SR))
        for k in sounding:
            x, ref = s.waves[k], ref_of.get(k)
            h = SR // 100
            lv = lambda q: SC.db(float(np.square(q, dtype=np.float64).mean()))  # noqa: E731
            sp = np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(x[at - SR // 20: at + SR // 20], 256)[::64].astype(np.float64) * np.hanning(256)))[:, 47:]  # 8kHz 위
            hf = (sp**2).sum(1)
            other = [SC.click(np.r_[x[at - SR // 20: at], s.waves[q][at: at + SR // 20]], SR // 20, SR) for q in range(5)]
            rows.append({"case": c.name, "at": int(at), "t": round(at / SR, 3), "slot": k, "ref": ref, "raw": round(SC.click(x, at, SR), 2), "mix": round(SC.click(c.y, at, SR), 2),
                         "clicked": any(q["slot"] == k and q["at"] == at for q in row["clicks"]),
                         "stem": None if ref is None else round(SC.click(c.stems[ref], at, SR), 2), **{f"wav_{t.lower()}": round(SC.click(files[t][k], at, SR), 2) for t in files},
                         "wav_equal": bool(np.array_equal(files["FLOAT"][k], x)), "sr48": round(_peak(x48[k], a48, 48000, 3), 2),
                         "play": round(SC.click(playing[SR][k], at, SR), 2), "play48": round(_peak(playing[48000][k], a48, 48000, 3), 2),
                         "moved": joins[i]["perm"][k] != k, "wrong_link": any(b["at"] == at and k in (b["before"], b["after"]) for b in bad), "best_other_link": round(min(other), 2),
                         "rms_jump_db": round(lv(x[at: at + h]) - lv(x[at - h: at]), 1), "stem_rms_jump_db": None if ref is None else round(lv(c.stems[ref][at: at + h]) - lv(c.stems[ref][at - h: at]), 1),
                         "hf_db": round(SC.db(float(hf.max()), float(np.median(hf))), 1), "step": round(float(abs(x[at] - x[at - 1])), 5),
                         "s3_same_place": round(SC.click(n.waves[k], at, SR), 2),
                         "s2_joins": [round(max(SC.click(n.waves[k], p, SR) for p in (j["from"], j["sample"], j["to"])), 2) for j in njoins][i: i + 1]})
    # 판정기 대조: 정답 성부의 발음 시작과 타악기 소리
    on = [(SC.click(c.stems[q], int(round(t * SR)) + d, SR), SC.click(c.y, int(round(t * SR)) + d, SR)) for q, ns in enumerate(c.notes) for t in (float(x[0]) for x in ns) for d in range(-4, 5)]
    n_on = sum(len(ns) for ns in c.notes)
    hits = {j // 9 for j, (a, b) in enumerate(on) if a >= SC.CLICK_RATIO > b}
    return {"case": c.name, "rows": rows, "onsets": n_on, "onsets_hit": len(hits), "stem_scan": sum(len(spikes(x, c.y)) for x in c.stems), "s0_scan": sum(len(spikes(s.waves[k], c.y)) for k in sounding),
            "s3_scan": sum(len(spikes(n.waves[k], c.y)) for k in sounding), "holes": holes(njoins, nraw, n.waves), "wrong": bad}


def to_rate(x: np.ndarray, sr: int) -> np.ndarray:
    """앱이 44.1kHz 결과를 입력 샘플레이트로 바꿀 때 쓰는 함수."""
    import torch

    from amp.engine.harmony.m0tet_model import resample

    return resample(torch.from_numpy(np.asarray(x, np.float32)), J.V.RATE, sr).numpy()


def percussion() -> dict:
    """타악기처럼 갑자기 시작하는 소리에서 판정기가 어떻게 나오는가. 성부와 혼합음에 같은 소리가 있으므로 혼합음 조건이 거른다."""
    rng = np.random.default_rng(0)
    t = np.arange(SR * 4) / SR
    out = {"alone": 0, "with_mix": 0, "n": 0}
    for k in range(40):
        y = 0.1 * np.sin(2 * np.pi * float(rng.uniform(150, 500)) * t)
        at = int(rng.integers(SR, 3 * SR))
        n = SR // 10
        y[at:at + n] += rng.normal(0, 0.15, n) * np.exp(-np.arange(n) / (0.01 * SR))
        a = _peak(y, at + 1, SR, 3)
        mix = y + 0.1 * np.sin(2 * np.pi * 311 * t)
        out["n"] += 1
        out["alone"] += a >= SC.CLICK_RATIO
        out["with_mix"] += a >= SC.CLICK_RATIO > _peak(mix, at + 1, SR, 3)
    return {k: int(v) for k, v in out.items()}


# --- 표와 판정 -------------------------------------------------------------------------------------


def summary(rows: list[dict], m: str) -> dict:
    q = [r["methods"][m] for r in rows]
    a = SC.aggregate([x["sound"] for x in q])
    b = [x for r in q for x in r["bounds"]]
    minutes = sum(r["dur"] for r in rows) / 60
    hit = sum(bool(x["clicked"]) for x in b)
    return {"bounds": len(b), "hit": hit, "rate": hit / len(b) if b else float("nan"), "clicks": sum(x["clicks"] for x in q), "slot_bounds": sum(x["slot_bounds"] for x in q), "per_min": hit / minutes,
            "si_sdr": a["si_sdr_all"], "si_sdr_song": float(np.mean([SC.aggregate([x["sound"]])["si_sdr_all"] for x in q])), "missed": a["missed"], "extra": a["extra"], "flagged": sum(x["flagged"] for x in q),
            "swaps": a["swaps"], "swap_s": a["swap_s"], "leak": a["leak_db"], "drop": a["drop"], "wrong": sum(x["wrong"] for x in q), "wrong_n": sum(x["wrong_n"] for x in q), "scan": sum(x["scan"] for x in q),
            "scan_near": sum(x["scan_near"] for x in q), "holes": sum(len(x["holes"]) for x in q), "shift": max(x["shift"] for x in q), "length_ok": all(x["length"][0] == x["length"][1] for x in q),
            "seconds": sum(x["seconds"] for x in q), "unsure": sum(bool(x["unsure"]) for x in b)}


ROWS = (("경계", "bounds", 0), ("클릭이 있는 경계", "hit", 0), ("경계당 비율", "rate", 3), ("분당 클릭 경계", "per_min", 2), ("슬롯까지 나눈 클릭", "clicks", 0), ("슬롯 × 경계", "slot_bounds", 0),
        ("전체 훑기 (보조)", "scan", 0), ("그 가운데 경계 0.1초 안", "scan_near", 0), ("SI-SDR, 성부 평균 (누락 포함)", "si_sdr", 2), ("SI-SDR, 곡 평균", "si_sdr_song", 2), ("누락 성부", "missed", 0), ("초과 성부", "extra", 0),
        ("뒤바뀜", "swaps", 0), ("뒤바뀜 초", "swap_s", 1), ("쉬는 동안 누설 (중앙, dB)", "leak", 1), ("발성 누락 비율", "drop", 3), ("경계에서 잘못 이어진 성부", "wrong", 0), ("볼 수 있던 성부", "wrong_n", 0),
        ("새 무음·상쇄 (5ms)", "holes", 0), ("시간축 어긋남 (표본)", "shift", 0), ("검토로 남긴 경계", "unsure", 0))


def method_table(rows: list[dict]) -> str:
    s = {m: summary(rows, m) for m in METHODS}
    f = lambda v, d: "-" if v != v else f"{v:.{d}f}"  # noqa: E731
    return "\n".join(["| | " + " | ".join(METHODS) + " |", "|" + "---|" * (len(METHODS) + 1), *(f"| {n} | " + " | ".join(f(float(s[m][k]), d) for m in METHODS) + " |" for n, k, d in ROWS)])


def event_table(rows: list[dict]) -> str:
    out = ["| 상황 | 경계 | 클릭 S0 → S3 | 잘못 이어진 성부 S0 → S3 | 검토로 남김 |", "|---|---|---|---|---|"]
    for e in JC.EVENTS:
        g = {m: [b for r in rows for b in r["methods"][m]["bounds"] if b["event"] == e] for m in ("S0", "S3")}
        if g["S0"]:
            out.append(f"| {e} | {len(g['S0'])} | {sum(bool(b['clicked']) for b in g['S0'])} → {sum(bool(b['clicked']) for b in g['S3'])} | {sum(len(b['wrong']) for b in g['S0'])} → {sum(len(b['wrong']) for b in g['S3'])} | {sum(bool(b['unsure']) for b in g['S3'])} |")
    return "\n".join(out)


def song_table(rows: list[dict]) -> str:
    out = ["| 곡 | 성부 | 경계 상황 | 클릭 S0 → S3 | SI-SDR S0 → S3 | 가장 나빠진 성부 | 누락·초과 S0 → S3 | 뒤바뀜 초 S0 → S3 | 누설 dB S0 → S3 |", "|" + "---|" * 9]
    for r in rows:
        a, b = (SC.aggregate([r["methods"][m]["sound"]]) for m in ("S0", "S3"))
        v = {m: {x["ref"]: SC.FLOOR_DB if x["si_sdr"] is None else x["si_sdr"] for x in r["methods"][m]["sound"]["voices"]} for m in ("S0", "S3")}
        k = min(v["S0"], key=lambda q: v["S3"].get(q, SC.FLOOR_DB) - v["S0"][q])
        c = {m: sum(bool(x["clicked"]) for x in r["methods"][m]["bounds"]) for m in ("S0", "S3")}
        out.append(f"| {r['name']} | {r['voices']} | {'·'.join(r['events'])} | {c['S0']} → {c['S3']} | {a['si_sdr_all']:.2f} → {b['si_sdr_all']:.2f} | 성부 {k + 1}: {v['S0'][k]:.1f} → {v['S3'].get(k, SC.FLOOR_DB):.1f} "
                   f"| {a['missed']}·{a['extra']} → {b['missed']}·{b['extra']} | {a['swap_s']:.1f} → {b['swap_s']:.1f} | {a['leak_db']:.1f} → {b['leak_db']:.1f} |")
    return "\n".join(out)


def judge(rows: list[dict]) -> list[tuple[str, str, bool]]:
    """명세 3.3의 기준. (항목, 값, 넘었는가)."""
    a, b = summary(rows, "S0"), summary(rows, "S3")
    out = [("경계 수 40곳 이상", str(b["bounds"]), b["bounds"] >= 40), ("클릭 경계 10% 이하", f"{b['hit']}/{b['bounds']} ({b['rate'] * 100:.1f}%)", b["rate"] <= LIMIT["click_rate"]),
           ("분당 클릭이 S0보다 적음", f"{a['per_min']:.2f} → {b['per_min']:.2f}", b["per_min"] < a["per_min"]),
           ("시간축 오차 0, 길이 같음", f"{b['shift']}표본, {'같음' if b['length_ok'] else '다름'}", b["shift"] == 0 and b["length_ok"]), ("새 무음·상쇄 0", str(b["holes"]), b["holes"] == 0),
           ("SI-SDR 하락 0.2dB 이내", f"{a['si_sdr']:.2f} → {b['si_sdr']:.2f}", b["si_sdr"] >= a["si_sdr"] - LIMIT["si_sdr_drop"]),
           ("뒤바뀜 시간이 늘지 않음", f"{a['swap_s']:.1f} → {b['swap_s']:.1f}초", b["swap_s"] <= a["swap_s"]), ("누락 성부가 늘지 않음", f"{a['missed']} → {b['missed']}", b["missed"] <= a["missed"])]
    if rows and "D3" in rows[0]["notes"]:
        f = dict((n, g) for n, g, _d in EV.METRICS)["음표 시작·끝 F1"]
        x, y = (f(EV.total([r["notes"][k] for r in rows])) for k in ("D0", "D3"))
        out.append(("음표 시작·끝 F1 하락 0.01 이내", f"{x:.3f} → {y:.3f}", y >= x - LIMIT["note_drop"]))
    return out


def note_table(rows: list[dict]) -> str:
    cols = [c for c in NOTES if c in rows[0]["notes"]]
    names = {"A": "harmonic_v2", "B": "M0TET linear", "C": "모델 내부 F0 (S0)", "D0": "분리(S0) → 다시 채보", "D3": "분리(S3) → 다시 채보", "E": "정답 파형 → 다시 채보"}
    out = ["| 열 | " + " | ".join(m[0] for m in EV.METRICS) + " |", "|" + "---|" * (len(EV.METRICS) + 1)]
    for c in cols:
        t = EV.total([r["notes"][c] for r in rows])
        out.append(f"| {c} {names[c]} | " + " | ".join(EV.cell(f(t), d) for _n, f, d in EV.METRICS) + " |")
    for a, b in (("D0", "D3"), ("A", "D3"), ("D3", "E")):
        if a in cols and b in cols:
            out += ["", f"**{b} − {a}** (곡을 다시 뽑은 95% 구간)", "", "| 지표 | 차이 | 95% 구간 | 오름/같음/내림 (곡) | 판정 |", "|---|---|---|---|---|"]
            for n, d, x, lo, hi, up, same, down in EV.compare([r["notes"][a] for r in rows], [r["notes"][b] for r in rows]):
                out.append(f"| {n} | - | | | |" if x is None else f"| {n} | {x:+.{d}f} | {lo:+.{d}f} ~ {hi:+.{d}f} | {up}/{same}/{down} | {EV.verdict(n, lo, hi, len(rows), b == 'E')} |")
    return "\n".join(out)


def bound_table(rows: list[dict]) -> str:
    out = ["| 곡 | 상황 | S0 위치(초) | S0 클릭 슬롯 (배수) | S3 위치(초) | S3 클릭 슬롯 (배수) | S3 검토 슬롯 |", "|" + "---|" * 7]
    show = lambda b: (f"{'·'.join(str(k + 1) for k in b['clicked'])} ({b['ratio']:.1f})" if b["clicked"] else "없음")  # noqa: E731
    for r in rows:
        for a, b in zip(r["methods"]["S0"]["bounds"], r["methods"]["S3"]["bounds"]):
            out.append(f"| {r['name']} | {a['event']} | {a['t']:.3f} | {show(a)} | {b['t']:.3f} | {show(b)} | {'·'.join(str(k + 1) for k in b['unsure']) or '-'} |")
    return "\n".join(out)


def cause_table(docs: list[dict]) -> str:
    cell = lambda v: "-" if v is None else f"{v:.1f}"  # noqa: E731
    out = ["| 사례 | 위치(초) | 슬롯 | 원시 | 32비트 WAV | 24비트 | 16비트 | 48kHz 변환 | 재생 버퍼 44.1/48k | 정답 성부 | 혼합음 | 잘못 이음 | S3 같은 자리 | S3 새 이음매 | 판정 |", "|" + "---|" * 15]
    for d in docs:
        for r in d["rows"]:
            why = ("발음 시작" if r["stem"] is not None and r["stem"] >= SC.CLICK_RATIO else "조각이 바뀌며 슬롯까지 바뀜" if r["wrong_link"] else "조각이 바뀌며 마스크가 끊김") if r["clicked"] else "클릭 아님"
            out.append(f"| {r['case']} | {r['t']:.3f} | {r['slot'] + 1} | {cell(r['raw'])} | {cell(r['wav_float'])} | {cell(r['wav_pcm_24'])} | {cell(r['wav_pcm_16'])} | {cell(r['sr48'])} | {cell(r['play'])} / {cell(r['play48'])} "
                       f"| {cell(r['stem'])} | {cell(r['mix'])} | {'예' if r['wrong_link'] else '아니요'} | {cell(r['s3_same_place'])} | {cell(r['s2_joins'][0]) if r['s2_joins'] else '-'} | {why} |")
    return "\n".join(out)


def report(doc: dict) -> str:
    if doc["what"] == "causes":
        rs = [r for d in doc["cases"] for r in d["rows"]]
        return "\n".join([f"슬롯 × 경계 {len(rs)}곳, 클릭 {sum(r['clicked'] for r in rs)}곳. 값은 앞뒤 50ms의 99.5백분위에 대한 배수이고 3 이상이면 클릭이다.", "", cause_table(doc["cases"]), "",
                          f"- 정답 성부의 발음 시작 {sum(d['onsets'] for d in doc['cases'])}곳 가운데 판정기가 클릭으로 본 곳: {sum(d['onsets_hit'] for d in doc['cases'])}",
                          f"- 타악기처럼 시작하는 소리 {doc['percussion']['n']}개: 성부만 보면 {doc['percussion']['alone']}, 혼합음 조건까지 보면 {doc['percussion']['with_mix']}",
                          f"- 파일 전체 훑기(보조): 정답 성부 {sum(d['stem_scan'] for d in doc['cases'])}, S0 {sum(d['s0_scan'] for d in doc['cases'])}, S3 {sum(d['s3_scan'] for d in doc['cases'])}"])
    if doc["what"] == "same":
        return f"30초 이하 {len(doc['cases'])}개 가운데 두 방식의 파형·F0·음표가 비트까지 같은 것: {sum(c['same'] for c in doc['cases'])}"
    rows = doc["cases"]
    out = [f"### {doc['what']} · {len(rows)}곡 · 커밋 {doc['commit']} · 자료 {doc['cases_digest']}", "", method_table(rows), "", f"정답 성부에 보조 판정기를 돌린 수: {sum(r['stem_scan'] for r in rows)}. S1과 S2의 파형이 같은 곡: {sum(r['s1_is_s2'] for r in rows)}/{len(rows)}", ""]
    if any(r["events"] for r in rows):
        out += [event_table(rows), ""]
    out += [song_table(rows), "", "| 기준 | 값 | |", "|---|---|---|", *(f"| {n} | {v} | {'넘음' if ok else '미달'} |" for n, v, ok in judge(rows)), ""]
    if rows[0]["notes"]:
        out += [note_table(rows), ""]
    return "\n".join([*out, bound_table(rows)])


def main(argv=None) -> int:
    import argparse
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    from amp.devtools.harmony_real_eval import _commit
    from amp.engine.worker import _versions

    p = argparse.ArgumentParser(description="30초 경계를 잇는 방식의 합성 비교")
    p.add_argument("what", choices=("causes", "same", "old", *JC.SEED, "show"))
    p.add_argument("file", nargs="?")
    p.add_argument("--song", type=int, action="append")
    p.add_argument("--no-notes", action="store_true", help="채보 열을 내지 않는다")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--out")
    ns = p.parse_args(argv)
    if ns.what == "show":
        print(report(json.loads(Path(ns.file).read_text(encoding="utf-8"))))
        return 0
    if ns.jobs > 1:
        os.environ["OMP_NUM_THREADS"] = "1"
    why = []
    digest = ""
    if ns.what in JC.SEED:
        with ProcessPoolExecutor(ns.jobs, mp_context=get_context("spawn")) as ex:
            digest = JC.digest(ns.what, ex.map)
    if ns.what == "final":  # 한 번만 돌린다. 일부만 돌리거나 앞의 결과를 덮지 않는다
        why += ["--out이 필요합니다."] if not ns.out else ["결과 파일이 이미 있습니다."] if Path(ns.out).exists() else []
        why += ["final은 모든 곡을 모든 열로 돌립니다."] if ns.song or ns.no_notes else []
        why += [f"자료 식별값이 {digest}입니다."] if digest != DIGEST["final"] else []
        why += [f"{c} 열을 돌릴 수 없습니다: {w}" for c, w in EV.ready(list(dict.fromkeys(NOTES.values())))[1].items()]
    if why:
        print("시작하지 않았습니다.", *why)
        return 2
    with ProcessPoolExecutor(ns.jobs, mp_context=get_context("spawn")) as ex:
        if ns.what == "causes":
            got = [ex.submit(causes, v) for v in range(CS.count("30초 경계", "final"))]
        elif ns.what == "same":
            got = [ex.submit(run_same, *x) for x in CS.names("final") if x[0] != "30초 경계"]
        else:
            songs = ns.song or (JC.names(ns.what) if ns.what in JC.SEED else range(CS.count("30초 경계", "final")))
            got = [ex.submit(run_song, ns.what, i, () if ns.no_notes else tuple(NOTES)) for i in songs]
        rows = [f.result() for f in got]
    here = Path(__file__).parent
    sha = lambda q: hashlib.sha256(q.read_bytes().replace(b"\r\n", b"\n")).hexdigest()  # noqa: E731
    doc = {"what": ns.what, "commit": _commit(), "cases_digest": digest, "libraries": _versions(), "vespa": J.V.versions(), "setting": J.Setting().record(),
           "files_sha256": {**{n: sha(here / n) for n in ("voice_join_eval.py", "voice_join_cases.py", "voice_sep_score.py", "voice_sep_eval.py", "voice_sep_cases.py")},
                            **{n: sha(here.parent / "engine" / "harmony" / n) for n in ("joins.py", "vespa_model.py", "separate.py")}}, "cases": rows}
    if ns.what == "causes":
        doc["percussion"] = percussion()
    if ns.out:
        Path(ns.out).write_text(json.dumps(doc, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(report(doc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
