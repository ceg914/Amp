"""'이 성부 다시 채보' (v0.7.5): 분리한 파형 하나를 기존 단일 보컬 피치 분석·음표 검출로 채보하고, 고른 성부에만 반영한다. Qt 비의존.

- 결과는 성부가 하나인 RegionResult다. 분리 결과 폴더에 따로 보관하고, 사용자가 반영을 고르기 전에는 작업본을 바꾸지 않는다
- 반영은 edits.apply_result를 쓰지 않는다. 그 함수는 구간 전체의 새 결과를 받는 것이라, 성부가 하나뿐인 결과를 넣으면 다른 성부의 음표를 지운다.
  여기서는 고른 성부만 바꾸고 나머지 성부는 같은 객체로 남긴다. 작업본의 바탕(active_result)도 그대로 둔다
- 반영한 결과는 구간의 takes에 넣는다. 0.7.5는 results에 넣었고, 그래서 0.7.4~0.7.4.5가 이것을 구간 전체의 결과로 보고 다른 성부를 지울 수 있었다
- 새 음표를 넣지 못하는 자리(지킨 음표·확정 구간·직접 지운 자리)에서는 있던 자동 음표도 지우지 않는다
"""

from __future__ import annotations

import dataclasses
import json
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from amp.core.errors import EditError
from amp.core.ids import new_id
from amp.core.model import Note
from amp.core.result_meta import now_iso
from amp.engine.harmony import analysis as HA
from amp.engine.harmony import edits as E
from amp.engine.harmony import state as ST
from amp.lyrics import linking

VERSION = "1"
MODEL_ID, MODEL_NAME = ST.TAKE_MODEL, "분리 파형 재분석 (pYIN)"
F0_NAME = "성부 분리 모델의 내부 F0"
SPAN_TOL_S = 0.05  # 새 음표가 확정한 호흡·쉼표를 이보다 많이 덮으면 넣지 않는다

MODE_LABELS = {E.SEPARATE: "따로 보관 (작업본은 그대로)", E.AUTO_ONLY: "자동 음표만 교체 (새 음표와 겹치는 자동 음표만)", E.PROTECT: "편집을 보호하며 이 성부에 반영 (빈 자리에도 넣음)"}


def is_voice_result(result: HA.RegionResult) -> bool:
    """성부 하나를 다시 채보한 결과이거나, 그럴 수 있는 결과인가. 구간 전체에 반영하면 안 된다."""
    return ST.scope_of(result) != ST.WHOLE


# --- 채보 -------------------------------------------------------------------------------------


def lead(offset: int, sample_rate: int) -> tuple[int, int]:
    """(건너뛸 샘플 수, 첫 프레임 번호). 피치 분석의 10ms 프레임이 곡의 프레임 격자에 놓이도록 앞의 10ms 미만을 빼고 분석한다. 어긋남은 반 샘플 이내다."""
    first = int(np.ceil(offset / sample_rate * HA.FR - 1e-6))
    return max(0, int(round(first * sample_rate / HA.FR)) - offset), first


def build(frames, first: int, start: float, end: float, params) -> HA.AutoVoice:
    """피치 프레임(첫 프레임 = 곡의 first번째 10ms) → 구간 [start, end)의 성부 하나. 음표는 단일 보컬과 같은 코드로 찾는다."""
    from amp.engine.notes import detect_notes
    from amp.engine.pitch_post import articulation_envelope, build_curve

    curve = build_curve(frames.f0_hz, frames.voiced_prob, frames.rms, frames.frame_rate, first / HA.FR, rms_fine=frames.rms_fine)
    artic = articulation_envelope(frames.onset, frames.rms, frames.frame_rate, rms_fine=frames.rms_fine, voiced_prob=frames.voiced_prob, f0_hz=frames.f0_hz)
    notes, info = [], {}
    for n in detect_notes(curve, artic, params):
        a, b = max(n.start, start), min(n.end, end)
        if b - a < 0.03:
            continue
        cs, ce = a <= start + 0.015, b >= end - 0.015  # 문맥 없이 구간만 분석하므로 경계에 닿은 음표는 잘렸을 수 있다
        clip = "both" if cs and ce else "start" if cs else "end" if ce else ""
        notes.append(n.with_(start=a, end=b))
        info[n.id] = HA.NoteInfo(None, ("clipped",) if clip else (), clip)
    g0, g1 = int(np.ceil(start * HA.FR - 1e-6)), int(np.floor(end * HA.FR + 1e-6)) + 1
    f, c = np.full(g1 - g0, np.nan, np.float32), np.zeros(g1 - g0, np.float32)
    ST.paste(f, g0, curve.f0_hz, first)
    ST.paste(c, g0, curve.confidence, first)
    return HA.AutoVoice(HA._new("v"), HA.VOICE_NAMES.format(1), f, c, np.zeros(g1 - g0, np.uint8), tuple(notes), info)


def analyze(y: np.ndarray, sample_rate: int, offset: int, params) -> HA.AutoVoice:
    """이 프로세스에서 바로 채보한다 (평가용). 앱은 run()으로 작업 프로세스에서 한다."""
    from amp.engine.dsp.pitch import track_pitch

    skip, first = lead(offset, sample_rate)
    return build(track_pitch(y[skip:], sample_rate), first, offset / sample_rate, (offset + len(y)) / sample_rate, params)


def params_key(params) -> dict:
    from amp.engine.transcription import NOTES_VERSION, PITCH_VERSION

    return json.loads(json.dumps({"revoice": VERSION, "pitch": PITCH_VERSION, "notes": NOTES_VERSION, "params": dataclasses.asdict(params)}))


def run(s, slot: int, params, runner, progress=None, token=None, numba_cache_dir: str | None = None, force: bool = False) -> HA.RegionResult:
    """보관한 분리 결과의 슬롯 하나를 채보해 그 폴더에 따로 남긴다. 같은 설정의 결과가 있으면 다시 계산하지 않는다."""
    from amp.engine.dsp.pitch import PitchFrames
    from amp.project import separation_store as SS

    report = progress or (lambda f, m: None)
    key = {**params_key(params), "slot_sha256": s.slots[slot]["sha256"]}
    old = None if force else SS.load_take(s, slot, key)
    if old is not None:
        report(1.0, "보관해 둔 채보 결과를 씁니다")
        return old
    s.read(slot)  # 저장할 때와 다른 파일이면 여기서 알린다
    skip, first = lead(s.offset, s.sample_rate)
    with tempfile.TemporaryDirectory(prefix="sonatlas-revoice-") as d:
        runner("pitch", {"input": str(s.wave_file(slot, Path(d))), "skip": skip, "out_dir": d}, lambda f, m: report(0.95 * f, m), token, numba_cache_dir)
        frames = PitchFrames.load(Path(d) / "pitch.npz")
        pmeta = json.loads((Path(d) / "meta.json").read_text(encoding="utf-8"))
    v = build(frames, first, s.start, s.end, params)
    inp = s.meta["input"]
    meta = {"model": {"id": MODEL_ID, "name": MODEL_NAME, "version": VERSION}, "versions_code": key, "separation": {"id": s.sid, "slot": slot},
            "input": {"kind": "separated", "id": f"{s.sid}:{slot}", "hash": s.slots[slot]["sha256"], "label": f"{s.wave_label} 슬롯 {slot + 1} ({inp.get('label', '')})"},
            "libraries": pmeta.get("versions", {}), "created": now_iso(), "device": "cpu"}
    r = HA.RegionResult(HA._new("r"), s.start, s.end, int(np.ceil(s.start * HA.FR - 1e-6)), (replace(v, name=f"슬롯 {slot + 1}"),), (), HA.HarmonySettings(), meta)
    if token is not None:
        token.raise_if_cancelled()
    SS.save_take(s, slot, key, r)
    report(1.0, f"음표 {len(v.notes)}개")
    return r


# --- 반영 -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class VoicePlan(E.ApplyPlan):
    """성부 하나에만 반영하는 계획. region은 반영한 뒤의 구간이다."""

    voice_id: str = ""
    name: str = ""
    guarded: int = 0  # 확정한 호흡·쉼표 자리라 넣지 않은 새 음표
    outside: int = 0  # 화음 구간 밖이거나, 겹치는 자동 음표가 없어 넣지 않은 새 음표
    retained: int = 0  # 새 음표를 넣지 못해 그대로 둔 자동 음표
    words: int = 0  # 연결이 새 음표로 옮겨지는 음절
    blocked: str = ""

    def counts(self) -> dict[str, int]:
        return {"유지": self.kept, "추가": self.added - self.replaced, "교체": self.replaced, "제외": self.deleted + self.guarded + self.outside,
                "충돌": self.dropped, "지움": self.vanished}

    def text(self) -> str:
        if self.blocked:
            return self.blocked
        if self.mode == E.SEPARATE:
            return "다시 채보한 결과는 분리 결과와 함께 따로 보관되어 있습니다. 작업본은 바뀌지 않습니다."
        t = [f"'{self.name}'에서 음표 {self.removed}개를 지우고 {self.added}개를 넣습니다. {self.kept}개는 그대로 둡니다. 다른 성부와 구간 밖은 바뀌지 않습니다."]
        for n, why in ((self.dropped, "직접 고치거나 확정한 음표와 겹쳐"), (self.deleted, "직접 지운 음표 자리라"), (self.guarded, "확정한 호흡·쉼표 자리라"),
                       (self.outside, "바꿀 자동 음표가 없거나 화음 구간 밖이라" if self.mode == E.AUTO_ONLY else "화음 구간 밖이라")):
            if n:
                t.append(f"새 음표 {n}개는 {why} 넣지 않습니다.")
        if self.retained:
            t.append(f"그 자리의 자동 음표 {self.retained}개는 지우지 않고 둡니다.")
        if self.vanished:
            t.append(f"지우는 음표 {self.vanished}개는 대신할 새 음표가 없습니다.")
        if self.words:
            t.append(f"음절 {self.words}개의 연결을 겹치는 새 음표로 옮깁니다. 가사와 발음은 바꾸지 않습니다.")
        return "\n".join(t)


def _held_by_lyrics(v: ST.Voice) -> set[str]:
    """사용자가 가사 연결을 확정했거나 멜리스마를 정한 음표."""
    al = v.lyrics.alignment
    return {lk.note_id for links in al.links.values() for lk in links if lk.confirmed} | {n for d in al.melisma.values() for n in d.note_ids}


def _core(old: Note, added: list[Note]) -> Note:
    """가사 연결을 옮길 때 쓰는 시각. 가장자리만 살짝 겹치는 이웃 음표에 음절이 함께 붙지 않게, 그 겹침을 뺀다."""
    over = [n for n in added if E._ov(old, n) > E.EPS]
    main = [n for n in over if E._ov(old, n) >= 0.3 * min(old.duration, n.duration)]
    if not main or len(main) == len(over):
        return old
    a = max([old.start, *(n.end for n in over if n not in main and n.start < main[0].start)])
    b = min([old.end, *(n.start for n in over if n not in main and n.start > main[-1].start)])
    return old.with_(start=a, end=b) if b - a > E.EPS else old


def plan(region: ST.HarmonyRegion, vid: str, result: HA.RegionResult, mode: str) -> VoicePlan:
    """result(성부 하나)를 작업본 성부 vid에만 반영하는 계획. 작업본은 바꾸지 않는다."""
    if mode not in MODE_LABELS:
        raise ValueError(f"알 수 없는 반영 방식: {mode}")
    if len(result.voices) != 1:
        raise EditError("성부 하나를 다시 채보한 결과가 아닙니다.")
    v = next((x for x in region.voices if x.voice_id == vid), None)
    if v is None:
        raise EditError("반영할 성부가 작업본에 없습니다.")
    if mode == E.SEPARATE:
        return VoicePlan(region, mode, voice_id=vid, name=v.name)
    if v.locked:
        return VoicePlan(region, mode, voice_id=vid, name=v.name, locked=(v.name,), blocked=f"'{v.name}' 성부가 잠겨 있어 반영하지 않습니다. 잠금을 풀고 다시 하세요.")
    t0, t1 = max(result.start, region.start), min(result.end, region.end)
    if t1 - t0 < 0.03:
        raise EditError("다시 채보한 구간이 이 화음 구간과 겹치지 않습니다.")
    av = result.voices[0]
    inside = lambda n: n.start >= t0 - E.EPS and n.end <= t1 + E.EPS  # noqa: E731
    overall = lambda n: n.end > t0 and n.start < t1  # noqa: E731
    spans = [s for s in region.protect.confirmed() if s.applies_to(vid)]
    into = lambda n, s: min(n.end, s.end) - max(n.start, s.start)  # noqa: E731
    sung = _held_by_lyrics(v)
    keep = {n.id for n in v.notes if not inside(n) or n.id in sung or region.is_protected(v, n) or any(into(n, s) > E.EPS for s in spans)}
    kept = [n for n in v.notes if n.id in keep]
    auto = [n for n in v.notes if n.id not in keep]

    gone_by_user = ST.deleted_notes(region)
    erased = [n for w, n in gone_by_user if w == vid]
    own = {n.id for n in region.auto_notes(v)} | {n.id for n in av.notes}
    moved_away = [n for w in region.voices if w.voice_id != vid for n in w.notes if own & set(n.origin_ids)]  # 이 성부에서 다른 성부로 옮긴 음표. 원래 자리에 또 넣지 않는다
    taken = {n.id for w in region.voices for n in w.notes}
    c = dict(dropped=0, deleted=0, guarded=0, outside=0)
    fresh: list[Note] = []
    refused: list[Note] = []
    for n in av.notes:
        n = ST.working_note(n) if n.id not in taken else ST.working_note(n).with_(id=new_id())
        if not inside(n):
            c["outside"] += 1
            continue
        if any(E._ov(n, k) > E.OVERLAP_LIMIT * n.duration for k in kept) or any(E.same_note(n, m) for m in moved_away):
            why = "dropped"
        elif any(E._ov(n, g) > 0.5 * n.duration and abs(n.pitch - g.pitch) <= 1 for g in erased):
            why = "deleted"
        elif any(into(n, s) > min(SPAN_TOL_S, 0.5 * s.duration) for s in spans):
            why = "guarded"
        else:
            fresh.append(n)
            continue
        c[why] += 1
        refused.append(n)
    retained: list[Note] = [a for a in auto if any(E._ov(a, n) > E.EPS for n in refused)]
    while True:  # 지우지 않기로 한 자동 음표가 늘면 그것과 겹치는 새 음표도 넣지 못한다. 더 바뀌지 않을 때까지 본다
        bad = [n for n in fresh if any(E._ov(n, a) > E.OVERLAP_LIMIT * min(n.duration, a.duration) for a in retained)]
        if not bad:
            break
        c["dropped"] += len(bad)
        fresh = [n for n in fresh if n not in bad]
        retained += [a for a in auto if a not in retained and any(E._ov(a, n) > E.EPS for n in bad)]
    free = [a for a in auto if a not in retained]
    if mode == E.AUTO_ONLY:
        removed = [a for a in free if any(E._ov(a, n) > E.OVERLAP_LIMIT * min(a.duration, n.duration) for n in fresh)]
        added = [n for n in fresh if any(E._ov(n, a) > E.OVERLAP_LIMIT * min(n.duration, a.duration) for a in removed)]
        c["outside"] += len(fresh) - len(added)
    else:
        removed, added = free, fresh
    if not removed and not added:
        return VoicePlan(region, mode, voice_id=vid, name=v.name, kept=sum(1 for n in v.notes if overall(n)), retained=len(retained), **c,
                         blocked="이 방식으로 바꿀 음표가 없습니다. 지킨 음표와 확정 구간은 그대로입니다.")

    rid = {n.id for n in removed}
    stay = [n for n in v.notes if n.id not in rid]
    lyrics = linking.reconcile(v.lyrics, [_core(n, added) for n in removed], added)
    words = sum(1 for sid, links in v.lyrics.alignment.links.items() if any(lk.note_id in rid for lk in links))
    f, conf = E._arrays(region, v)
    span = np.zeros(region.frames, bool)
    ST.paste(span, region.start_frame, np.ones(result.frames, bool), result.start_frame)
    if mode == E.AUTO_ONLY:
        span &= E._covered(region, [*removed, *added])
    span &= ~E._covered(region, stay)
    nf, nc = np.full(region.frames, np.nan, np.float32), np.zeros(region.frames, np.float32)
    ST.paste(nf, region.start_frame, av.f0_hz, result.start_frame)
    ST.paste(nc, region.start_frame, av.confidence, result.start_frame)
    src = ((result.result_id, av.voice_id),) + tuple(s for s in v.sources if s[0] != result.result_id)
    nv = replace(v, notes=tuple(sorted([*stay, *added], key=lambda n: (n.start, n.pitch, n.id))), lyrics=lyrics, sources=src)
    new = region.with_take(result, vid)  # 구간 전체의 결과 목록(results)에는 넣지 않는다 (v0.7.5.1)
    new = new.with_voice(E._with_curve(new, nv, np.where(span, nf, f), np.where(span, nc, conf)))
    # 지운 자동 음표의 표시가 없던 예전 작업본은 여기서 옮겨 적는다. 출처가 늘면 나중에 가릴 수 없다 (edits.apply_result와 같다)
    new = new.with_marks({ST.GONE + n.id: ST.EXCLUDED for _w, n in gone_by_user} | {i: None for i in rid})
    return VoicePlan(new, mode, removed=len(removed), added=len(added), kept=sum(1 for n in stay if overall(n)),
                     replaced=sum(1 for n in added if any(E._ov(n, x) > 0 for x in removed)), vanished=sum(1 for x in removed if not any(E._ov(n, x) > 0 for n in added)),
                     voice_id=vid, name=v.name, retained=len(retained), words=words, **c)


# --- 비교 -------------------------------------------------------------------------------------


def describe(name: str, start_frame: int, f0_hz: np.ndarray, notes, g0: int, n: int) -> dict:
    """한 성부의 요약과 구간 격자에 놓은 궤적."""
    f = np.full(n, np.nan)
    ST.paste(f, g0, np.asarray(f0_hz, float), start_frame)
    t0, t1 = g0 / HA.FR, (g0 + n - 1) / HA.FR
    ns = [x for x in notes if x.end > t0 and x.start < t1]
    return {"name": name, "f0": f, "notes": ns, "count": len(ns), "voiced_s": float(np.isfinite(f).sum()) / HA.FR}


def agree(a: dict, b: dict) -> dict:
    """두 궤적·음표가 얼마나 같은가. 어느 쪽이 맞는지는 정하지 않는다."""
    from amp.engine.harmony import compare as CMP

    x, y = a["f0"], b["f0"]
    both = np.isfinite(x) & np.isfinite(y)
    near = np.abs(1200 * np.log2(x[both] / y[both])) <= 50 if both.any() else np.zeros(0, bool)
    pairs, _oa, _ob = CMP._match_notes(a["notes"], b["notes"])
    return {"both_s": float(both.sum()) / HA.FR, "same_pitch": float(near.mean()) if len(near) else None, "same_notes": len(pairs)}


def moved_only(region: ST.HarmonyRegion, vid: str, start: float, end: float, f0: HA.AutoVoice | None, first: int) -> int:
    """[start, end]초에서 다른 성부로부터 옮겨 온 음표 가운데 이 슬롯의 파형(모델 내부 F0)과 높이가 맞지 않는 것의 수.
    음표 교환은 저장한 분리 WAV를 바꾸지 않으므로, 이 음표들은 '음표만 교환됨'이다."""
    v = region.voices[region.index(vid)]
    mine = {n.id for n in region.auto_notes(v)}
    others = {n.id for w in region.voices if w.voice_id != vid for n in region.auto_notes(w)} - mine
    out = 0
    for n in v.notes:
        ids = {n.id, *n.origin_ids}
        if n.end <= start or n.start >= end or not ids & others or ids & mine:
            continue
        if f0 is not None:
            a, b = max(0, int(round(n.start * HA.FR)) - first), int(round(n.end * HA.FR)) - first
            x = np.asarray(f0.f0_hz[a:b], float)
            x = x[np.isfinite(x)]
            if len(x) and 2 * np.count_nonzero(np.abs(69 + 12 * np.log2(x / 440) - n.pitch) <= 1) >= max(1, b - a):
                continue  # 이 슬롯의 소리도 그 높이다. 음표를 옮겨 소리와 맞춘 것이다
        out += 1
    return out
