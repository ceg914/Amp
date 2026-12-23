"""검증 자료 (v0.7.0 명세 19). Qt 비의존.

사용자가 10~30초 구간을 골라, 직접 확인하고 고친 결과(피치·성부·발성 경계·비브라토·호흡·가사 음절 시간)를 '정답'으로
묶어 저장한다. 나중에 다시 분석한 결과와 비교해 숫자를 낸다.

- 자료 종류를 반드시 적는다: 합성 / 개발용 실제 곡 / 독립 검증 / 주관적 청취 평가.
  개발(규칙 조정)에 쓴 자료는 독립 검증으로 쓰지 않는다: 독립 검증 자료로 잰 값에 개발 표시를 남기면 비교 결과에 경고를 단다
- 프로젝트 폴더 validation/ 안에만 둔다. 모델 학습 자료로 쓰거나 밖으로 보내지 않는다 (그런 기능이 없다)
- 저장한 자료는 사용자가 지우라고 할 때만 지운다
"""

from __future__ import annotations

import json
import math
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SCHEMA = "sonatlas.validation"
SCHEMA_VERSION = 1
DIR_NAME = "validation"
CATEGORIES = {"synthetic": "합성 데이터", "dev_real": "개발용 실제 곡", "independent": "독립 검증", "listening": "주관적 청취 평가"}
ITEMS = {"pitch": "피치 후보 확정", "voices": "성부 연결 확정", "boundaries": "발성 경계 확정", "vibrato": "비브라토 구간 확정",
         "breaths": "호흡 구간 확정", "syllables": "가사 및 음절 시간 확정"}
MIN_S, MAX_S = 10.0, 30.0
POLICY = "이 프로젝트 안에만 보관합니다. 모델 학습 자료로 쓰거나 외부로 보내지 않습니다."


class ValidationError(ValueError):
    pass


@dataclass
class ValidationSet:
    set_id: str
    category: str
    start: float
    end: float
    items: dict  # 종류 → 확정한 자료
    created: str = ""
    note: str = ""
    source: dict = field(default_factory=dict)  # 원본 해시·분석 입력
    used_for_development: bool = False  # 이 자료를 보고 규칙을 고친 적이 있음 (그러면 독립 검증이 아니다)
    policy: str = POLICY
    edited: list = field(default_factory=list)  # v0.7.2: 사용자가 표에서 직접 고친 항목

    def to_json(self) -> dict:
        return {"schema": SCHEMA, "schema_version": SCHEMA_VERSION, **asdict(self)}

    @property
    def label(self) -> str:
        return f"{CATEGORIES.get(self.category, self.category)} {self.start:.1f}~{self.end:.1f}초 ({', '.join(ITEMS[k] for k in self.items)})"


def _f(x, nd=4):
    if x is None:
        return None
    v = float(x)
    return round(v, nd) if math.isfinite(v) else None


def _within(a, b, s, e) -> bool:
    return b >= s and a <= e


def snapshot(start: float, end: float, category: str, chosen, *, pitch_curve=None, voices=None, acoustics=None,
             lyrics=None, note: str = "", source: dict | None = None) -> ValidationSet:
    """지금 결과(사용자가 확인·수정한 상태)를 구간만 잘라 검증 자료로."""
    if category not in CATEGORIES:
        raise ValidationError(f"알 수 없는 자료 종류: {category}")
    dur = end - start
    if not (MIN_S - 1e-6 <= dur <= MAX_S + 1e-6):
        raise ValidationError(f"구간은 {MIN_S:.0f}~{MAX_S:.0f}초여야 합니다 (지금 {dur:.1f}초).")
    chosen = [k for k in chosen if k in ITEMS]
    if not chosen:
        raise ValidationError("확정할 항목을 하나 이상 고르세요.")
    items: dict = {}
    missing = []
    for k in chosen:
        if k == "pitch" and pitch_curve is not None:
            n = len(pitch_curve.f0_hz)
            ts = pitch_curve.start_time + np.arange(n) / pitch_curve.frame_rate
            m = (ts >= start) & (ts <= end)
            items[k] = {"frame_rate": pitch_curve.frame_rate, "times": [round(float(t), 4) for t in ts[m]],
                        "f0_hz": [_f(v, 3) for v in np.asarray(pitch_curve.f0_hz)[m]]}
        elif k == "voices" and voices is not None:
            out = []
            for v in voices.voices:
                ts = (voices.start_frame + np.arange(len(v.f0_hz))) / voices.frame_rate
                m = (ts >= start) & (ts <= end)
                out.append({"voice_id": v.voice_track_id, "name": v.display_name, "role": v.role,
                            "times": [round(float(t), 4) for t in ts[m]], "f0_hz": [_f(x, 3) for x in np.asarray(v.f0_hz)[m]]})
            items[k] = out
        elif k == "boundaries" and acoustics is not None:
            items[k] = [b.to_dict() for b in acoustics.boundaries if _within(b.note_start, b.note_end, start, end)]
        elif k == "vibrato" and acoustics is not None:
            items[k] = [{"start": _f(s.start), "end": _f(s.end), "rate_hz": _f(s.rate_hz, 3), "extent_cents": _f(s.extent_cents, 2),
                         "extent_pp_cents": _f(s.extent_pp_cents, 2)}
                        for s in acoustics.vibrato if s.status == "completed" and _within(s.start, s.end, start, end)]
        elif k == "breaths" and acoustics is not None:
            items[k] = [{"start": _f(b.start), "end": _f(b.end)} for b in acoustics.breaths
                        if b.status != "rejected" and _within(b.start, b.end, start, end)]
        elif k == "syllables" and lyrics is not None and not lyrics.text.is_empty:
            rows = []
            for s in lyrics.text.syllables:
                t = lyrics.alignment.timing(s.id)
                if t.aligned and _within(t.start, t.end, start, end):
                    rows.append({"syllable_id": s.id, "text": s.text, "start": _f(t.start), "end": _f(t.end)})
            items[k] = rows
        else:
            missing.append(ITEMS[k])
    if missing:
        raise ValidationError("결과가 없어 확정할 수 없는 항목: " + ", ".join(missing))
    return ValidationSet(uuid.uuid4().hex[:12], category, round(start, 3), round(end, 3), items,
                         datetime.now(timezone.utc).isoformat(timespec="seconds"), note, dict(source or {}))


# --- 정답 고치기 (v0.7.2) -----------------------------------------------------------------
# 분석 결과를 그대로 정답으로 저장하면 그 분석을 그 분석으로 채점하게 된다. 표에서 직접 잰 값으로 고칠 수 있게 한다.

EDIT_FIELDS = {"vibrato": ("start", "end", "rate_hz", "extent_cents"), "breaths": ("start", "end"),
               "boundaries": ("note_id", "note_start", "note_end", "acoustic_onset", "voiced_onset", "stable_pitch_onset", "voiced_end"),
               "syllables": ("syllable_id", "text", "start", "end")}
FIELD_LABELS = {"start": "시작(초)", "end": "끝(초)", "rate_hz": "속도(Hz)", "extent_cents": "폭 한쪽(센트)", "note_id": "음표",
                "note_start": "음표 시작", "note_end": "음표 끝", "acoustic_onset": "소리 시작", "voiced_onset": "유성 시작",
                "stable_pitch_onset": "목표 음높이 도달", "voiced_end": "유성 끝", "syllable_id": "음절", "text": "글자", "hz": "Hz"}
KEY_FIELDS = ("note_id", "note_start", "note_end", "syllable_id", "text")  # 고칠 수 없는 칸
CAN_ADD = ("vibrato", "breaths")
PITCH_OPS = {"unvoiced": "무성으로", "up": "한 옥타브 위로", "down": "한 옥타브 아래로", "hz": "고정 Hz로"}


def edit_rows(vs: ValidationSet, kind: str, rows: list[dict]) -> ValidationSet:
    """정답 표를 고친 새 자료. 칸의 값이 숫자가 아니거나 끝이 시작보다 빠르면 ValidationError."""
    from dataclasses import replace

    if kind not in EDIT_FIELDS or kind not in vs.items:
        raise ValidationError(f"고칠 수 없는 항목: {ITEMS.get(kind, kind)}")
    before = {r.get(EDIT_FIELDS[kind][0]): r for r in vs.items[kind]} if kind in ("boundaries", "syllables") else {}
    out = []
    for i, r in enumerate(rows, 1):
        new = {}
        for f in EDIT_FIELDS[kind]:
            v = r.get(f)
            if f in ("note_id", "syllable_id", "text"):
                new[f] = v
                continue
            try:
                new[f] = None if v in (None, "") else round(float(v), 4)
            except (TypeError, ValueError):
                raise ValidationError(f"{i}번째 줄 '{FIELD_LABELS[f]}'이(가) 숫자가 아닙니다: {v}") from None
        if kind != "boundaries":
            if new["start"] is None or new["end"] is None or new["end"] <= new["start"]:
                raise ValidationError(f"{i}번째 줄: 시작과 끝을 확인하세요.")
        if kind == "vibrato" and not (new["rate_hz"] and new["rate_hz"] > 0 and new["extent_cents"] and new["extent_cents"] > 0):
            raise ValidationError(f"{i}번째 줄: 속도와 폭은 0보다 커야 합니다.")
        if kind == "vibrato":
            new["extent_pp_cents"] = round(2 * new["extent_cents"], 2)
        out.append({**before.get(new[EDIT_FIELDS[kind][0]], {}), **new} if before else new)
    if kind != "boundaries":
        out.sort(key=lambda r: r["start"])
    return replace(vs, items={**vs.items, kind: out}, edited=sorted({*vs.edited, kind}))


def edit_pitch(vs: ValidationSet, start: float, end: float, op: str, hz: float | None = None) -> ValidationSet:
    """정답 피치의 한 구간을 고친다: 무성으로 · 옥타브 위아래 · 고정 Hz."""
    from dataclasses import replace

    if "pitch" not in vs.items:
        raise ValidationError("이 자료에는 피치 정답이 없습니다.")
    if op not in PITCH_OPS or end <= start or (op == "hz" and not (hz and 30.0 <= hz <= 2000.0)):
        raise ValidationError("구간과 고칠 방법(고정 Hz는 30~2000)을 확인하세요.")
    p = vs.items["pitch"]
    fn = {"unvoiced": lambda v: None, "up": lambda v: None if v is None else round(v * 2, 3),
          "down": lambda v: None if v is None else round(v / 2, 3), "hz": lambda v: round(float(hz), 3)}[op]
    f0 = [fn(v) if start <= t < end else v for t, v in zip(p["times"], p["f0_hz"])]
    return replace(vs, items={**vs.items, "pitch": {**p, "f0_hz": f0}}, edited=sorted({*vs.edited, "pitch"}))


def folder(project_root: str | Path) -> Path:
    return Path(project_root) / DIR_NAME


def save(project_root: str | Path, vs: ValidationSet) -> Path:
    from amp.core.fileio import atomic_write_json

    d = folder(project_root)
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{vs.set_id}.json"
    atomic_write_json(p, vs.to_json())
    return p


def load_all(project_root: str | Path) -> list[ValidationSet]:
    out = []
    d = folder(project_root)
    if not d.is_dir():
        return out
    for p in sorted(d.glob("*.json")):
        try:
            j = json.loads(p.read_text(encoding="utf-8"))
            if j.get("schema") != SCHEMA:
                continue
            out.append(ValidationSet(j["set_id"], j["category"], float(j["start"]), float(j["end"]), dict(j["items"]),
                                     j.get("created", ""), j.get("note", ""), dict(j.get("source") or {}),
                                     bool(j.get("used_for_development", False)), j.get("policy", POLICY), list(j.get("edited") or [])))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return out


def delete(project_root: str | Path, set_id: str) -> bool:
    """사용자가 확인한 뒤에만 부른다."""
    p = folder(project_root) / f"{set_id}.json"
    if p.is_file():
        p.unlink()
        return True
    return False


# --- 비교 ----------------------------------------------------------------------------

def _cents(a, b):
    return 1200.0 * np.log2(np.asarray(a, float) / np.asarray(b, float))


def compare_pitch(ref: dict, curve) -> dict:
    t = np.asarray(ref["times"], float)
    f_ref = np.array([np.nan if v is None else v for v in ref["f0_hz"]], float)
    if curve is None or not len(t):
        return {"available": False}
    ts = curve.start_time + np.arange(len(curve.f0_hz)) / curve.frame_rate
    f_est = np.interp(t, ts, np.nan_to_num(np.asarray(curve.f0_hz, float), nan=0.0), left=0.0, right=0.0)
    rv, ev = f_ref > 0, f_est > 0
    both = rv & ev
    err = np.abs(_cents(f_est[both], f_ref[both])) if both.any() else np.array([])
    return {"available": True, "frames": int(len(t)), "ref_voiced": int(rv.sum()),
            "voicing_recall": _f(both.sum() / max(1, rv.sum()), 3), "voicing_false_alarm": _f((ev & ~rv).sum() / max(1, (~rv).sum()), 3),
            "raw_pitch_accuracy_50c": _f((err <= 50).sum() / max(1, rv.sum()), 3), "median_cents_error": _f(np.median(err), 1)
            if len(err) else None}


def _match(ref: list, est: list, key: str = "start", tol: float = 0.15) -> list[tuple[dict, object]]:
    pairs, used = [], set()
    for r in ref:
        best = None
        for i, e in enumerate(est):
            if i in used:
                continue
            d = abs(getattr(e, key) - r[key]) if not isinstance(e, dict) else abs(e[key] - r[key])
            if d <= tol and (best is None or d < best[0]):
                best = (d, i)
        if best is not None:
            used.add(best[1])
            pairs.append((r, est[best[1]]))
    return pairs


def _span_scores(ref: list, est: list, minutes: float) -> dict:
    """구간 검출 점수 (v0.7.2). est: 검증 구간 안의 결과. 겹친 구간끼리 1:1로 짝짓는다."""
    cand = sorted(((min(r["end"], e.end) - max(r["start"], e.start), i, k) for i, r in enumerate(ref) for k, e in enumerate(est)
                   if min(r["end"], e.end) > max(r["start"], e.start)), reverse=True)
    ui, uk, pairs = set(), set(), []
    for ov, i, k in cand:
        if i not in ui and k not in uk:
            ui.add(i)
            uk.add(k)
            pairs.append((ref[i], est[k], ov))
    r, p = len(pairs) / max(1, len(ref)), len(pairs) / max(1, len(est))
    union = [max(a["end"], b.end) - min(a["start"], b.start) for a, b, _ in pairs]
    return {"f1": _f(2 * p * r / max(1e-9, p + r), 3), "false_per_min": _f((len(est) - len(pairs)) / max(1e-6, minutes), 2),
            "overlap_median": _f(np.median([o / u for (_a, _b, o), u in zip(pairs, union)]), 3) if pairs else None,
            "start_error_ms": _f(np.median([abs(b.start - a["start"]) for a, b, _ in pairs]) * 1000, 1) if pairs else None,
            "end_error_ms": _f(np.median([abs(b.end - a["end"]) for a, b, _ in pairs]) * 1000, 1) if pairs else None}


def compare(vs: ValidationSet, *, pitch_curve=None, acoustics=None, lyrics=None) -> dict:
    """검증 자료와 지금 결과 비교. 개발용 자료면 결과에 '독립 검증 아님'을 붙인다."""
    out: dict = {"set_id": vs.set_id, "category": vs.category, "region": [vs.start, vs.end],
                 "independent": vs.category == "independent" and not vs.used_for_development}
    if vs.category != "independent" or vs.used_for_development:
        out["warning"] = "독립 검증 자료가 아닙니다 (개발·합성·주관 평가 자료). 정확도 주장에 쓰지 마세요."
    it = vs.items
    out["edited_by_user"] = list(vs.edited)
    same = [ITEMS[k] for k in it if k in EDIT_FIELDS and k not in vs.edited]
    if same:
        out["note"] = "직접 고치지 않은 항목(" + ", ".join(same) + ")은 저장할 때의 분석 결과와 비교한 값입니다. 정확도가 아닙니다."
    minutes = (vs.end - vs.start) / 60.0
    if "pitch" in it:
        out["pitch"] = compare_pitch(it["pitch"], pitch_curve)
    if "vibrato" in it and acoustics is not None:
        est = [s for s in acoustics.vibrato if s.status == "completed"]
        pairs = _match(it["vibrato"], est, tol=0.3)
        out["vibrato"] = {"ref": len(it["vibrato"]), "matched": len(pairs),
                          "rate_error_hz": _f(np.median([abs(e.rate_hz - r["rate_hz"]) for r, e in pairs]), 3) if pairs else None,
                          "extent_error_cents": _f(np.median([abs(e.extent_cents - r["extent_cents"]) for r, e in pairs]), 1)
                          if pairs else None}
        out["vibrato"].update(_span_scores(it["vibrato"], [s for s in est if _within(s.start, s.end, vs.start, vs.end)], minutes))
    if "breaths" in it and acoustics is not None:
        est = [b for b in acoustics.breaths if b.status != "rejected"]
        pairs = _match(it["breaths"], est, tol=0.15)
        n_est = sum(1 for b in est if _within(b.start, b.end, vs.start, vs.end))
        out["breaths"] = {"ref": len(it["breaths"]), "detected": n_est, "matched": len(pairs),
                          "recall": _f(len(pairs) / max(1, len(it["breaths"])), 3), "precision": _f(len(pairs) / max(1, n_est), 3)}
        out["breaths"].update(_span_scores(it["breaths"], [b for b in est if _within(b.start, b.end, vs.start, vs.end)], minutes))
    if "boundaries" in it and acoustics is not None:
        by_id = {b.note_id: b for b in acoustics.boundaries}
        errs = {}
        for fld in ("acoustic_onset", "voiced_onset", "stable_pitch_onset", "voiced_end"):
            d = [abs(getattr(by_id[r["note_id"]], fld) - r[fld]) for r in it["boundaries"]
                 if r.get(fld) is not None and r["note_id"] in by_id and getattr(by_id[r["note_id"]], fld) is not None]
            errs[fld] = _f(np.median(d) * 1000, 1) if d else None
        out["boundaries_median_error_ms"] = errs
    if "syllables" in it and lyrics is not None:
        d = []
        for r in it["syllables"]:
            t = lyrics.alignment.timing(r["syllable_id"])
            if t.aligned:
                d.append(abs(t.start - r["start"]))
        out["syllables"] = {"ref": len(it["syllables"]), "aligned": len(d),
                            "median_start_error_ms": _f(np.median(d) * 1000, 1) if d else None}
    return out
