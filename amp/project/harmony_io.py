"""analysis/harmony/ 읽기·쓰기 (v0.7.4 화음 구간). Qt 비의존.

    analysis/harmony/
    ├── manifest.json                      구간 목록. 마지막에 쓴다
    ├── protect_recovery.json              v0.7.4.3: 보호 구간 복구 자료 (protect_recovery.py)
    ├── voice_lyrics/                      v0.7.6: 성부 가사 초안과 원문·잠금 기록의 사본 (voice_lyrics.py)
    ├── voice_results/                     v0.7.5.1: 성부 하나에 반영한 재채보 결과 (voice_results.py). region.json의 results에는 적지 않는다
    └── region_001/
        ├── region.json                    작업본: 성부·음표·가사·검토 표시·고친 피치 궤적 (.bak 한 세대)
        └── results/<결과 id>.npz, .json    구간 전체의 자동 분석 결과. 한 번 쓰면 고치지 않는다 (json이 완료 표시)

- 사용자가 고치는 내용은 모두 region.json 한 파일에 담는다. 성부·편집·검토를 파일 여러 개로 나누면 저장 도중 멈췄을 때 서로 맞지 않는
  상태가 남을 수 있어 나누지 않았다
- 자동 저장(복구 파일)도 같은 내용을 같은 상대 경로로 담는다
- 읽지 못한 구간·결과는 경고만 남기고 건너뛴다. 파일을 지우지 않고, 목록에도 그대로 남겨 다시 저장해도 사라지지 않게 한다
"""

from __future__ import annotations

import io
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from amp.core import protect as PT
from amp.core.errors import ProjectFormatError
from amp.core.fileio import atomic_write_bytes, long_path
from amp.core.model import PitchCurve
from amp.engine.harmony import links as LK
from amp.engine.harmony.analysis import (
    AutoVoice,
    HarmonySettings,
    NoteInfo,
    RegionResult,
)
from amp.engine.harmony.state import (
    MARKS,
    HarmonyRegion,
    HarmonyState,
    Voice,
    auto_voice_curve,
)
from amp.lyrics import io as lyrics_io
from amp.lyrics.model import LyricsState
from amp.project import protect_recovery as PR
from amp.project import schema
from amp.project import take_recovery as TR
from amp.project import voice_lyrics as VL
from amp.project import voice_results as VR
from amp.storage import serialization as ser

MANIFEST = "manifest.json"
RAW = "raw_"  # npz에서 모델 원시 배열의 이름 앞에 붙는다 (구버전은 읽지 않고 지나친다)


def _clean(x):
    """JSON에 못 쓰는 값(NaN·무한대·numpy 수)을 바꾼다."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def _dump(obj) -> bytes:
    return json.dumps(_clean(obj), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _note(n, **extra) -> dict:
    return {**ser.note_to_dict(n), "name": n.name, **extra}


# --- 자동 결과 -----------------------------------------------------------------------------


def result_to_bytes(r: RegionResult) -> tuple[bytes, bytes]:
    """(npz, json). 결과는 바뀌지 않으므로 한 번 만든 내용을 다시 쓴다 (자동 저장 때마다 압축하지 않게)."""
    cached = r.__dict__.get("_bytes")
    if cached is not None:
        return cached
    buf = io.BytesIO()
    T = r.frames
    stack = lambda name, dtype: (np.stack([getattr(v, name) for v in r.voices]) if r.voices else np.zeros((0, T))).astype(dtype)  # noqa: E731
    np.savez_compressed(buf, f0_hz=stack("f0_hz", np.float32), confidence=stack("confidence", np.float32), flags=stack("flags", np.uint8),
                        start_frame=np.int64(r.start_frame), frame_rate=np.float64(r.frame_rate), **{RAW + k: v for k, v in (r.raw or {}).items()})
    body = {"result_id": r.result_id, "start": r.start, "end": r.end, "start_frame": r.start_frame, "frame_rate": r.frame_rate,
            "settings": r.settings.to_dict(), "meta": r.meta, "items": list(r.items),
            "voices": [{"voice_id": v.voice_id, "name": v.name,
                        "notes": [_note(n, info=v.info[n.id].to_dict() if n.id in v.info else None) for n in v.notes]} for v in r.voices]}
    out = buf.getvalue(), _dump(schema.stamp(schema.HARMONY_RESULT, body))
    object.__setattr__(r, "_bytes", out)
    return out


def result_from_bytes(npz: bytes, js: dict) -> RegionResult:
    d, _ = schema.migrate(schema.HARMONY_RESULT, js)
    with np.load(io.BytesIO(npz), allow_pickle=False) as z:
        f0, conf, flags = z["f0_hz"], z["confidence"], z["flags"]
        raw = {k[len(RAW):]: z[k] for k in z.files if k.startswith(RAW)}
    vs = d["voices"]
    if not (len(f0) == len(conf) == len(flags) == len(vs)) or f0.shape != conf.shape or f0.shape != flags.shape:
        raise ProjectFormatError("화음 분석 결과의 성부 수나 프레임 수가 서로 다릅니다.")
    voices = []
    for i, v in enumerate(vs):
        notes, info = [], {}
        for n in v.get("notes", ()):
            note = ser.note_from_dict(n)
            notes.append(note)
            if n.get("info") is not None:
                info[note.id] = NoteInfo.from_dict(n["info"])
        voices.append(AutoVoice(str(v["voice_id"]), str(v.get("name", "")), f0[i], conf[i], flags[i], tuple(notes), info))
    return RegionResult(str(d["result_id"]), float(d["start"]), float(d["end"]), int(d["start_frame"]), tuple(voices),
                        tuple(dict(x) for x in d.get("items", ())), HarmonySettings.from_dict(d.get("settings")), dict(d.get("meta") or {}),
                        float(d.get("frame_rate", 100.0)), raw or None)


# --- 작업본 --------------------------------------------------------------------------------


def _curve_to_dict(c: PitchCurve) -> dict:
    num = lambda x, nd: [round(float(v), nd) if math.isfinite(v) else None for v in x]  # noqa: E731
    return {"start_time": c.start_time, "frame_rate": c.frame_rate, "f0_hz": num(c.f0_hz, 2), "confidence": num(c.confidence, 3)}


def _curve_from(d: dict) -> PitchCurve:
    arr = lambda k, fill: np.array([fill if v is None else v for v in d[k]], dtype=np.float32)  # noqa: E731
    return PitchCurve(float(d["start_time"]), float(d["frame_rate"]), arr("f0_hz", np.nan), arr("confidence", 0.0))


def region_to_dict(r: HarmonyRegion, mark: int | None = None, lyrics_mark: bool = False, phones_mark: bool = False) -> dict:
    """mark: 보호 구간 기록에 함께 적을 세대 (v0.7.4.3). 주면 비어 있어도 적는다. lyrics_mark: 성부 가사 기록의 표시를 적는다 (v0.7.6). phones_mark: 음소 시각의 표시 (v0.8.0)."""
    voices = []
    known = set()
    for v in r.voices:
        known |= {n.id for n in v.notes}
        d = {"voice_id": v.voice_id, "name": v.name, "color": v.color, "locked": v.locked, "visible": v.visible, "solo": v.solo,
             "mute": v.mute, "gain_db": v.gain_db, "sources": [{"result_id": a, "voice_id": b} for a, b in v.sources],
             "notes": [_note(n, status=r.note_status(v, n), state=r.note_state(v, n)) for n in sorted(v.notes, key=lambda n: (n.start, n.pitch, n.id))]}
        if v.curve is not None and (v.curve_edited or not v.sources or r.whole(v.sources[0][0]) is None):  # 재채보 결과는 구버전이 찾지 못하므로 궤적을 적는다
            d["curve"] = _curve_to_dict(v.curve)
        if not v.lyrics.is_empty or v.lyrics.pron_dictionary or v.lyrics.guard:
            d["lyrics"] = schema.stamp(schema.LYRICS, lyrics_io.lyrics_to_dict(v.lyrics))
            d["alignment"] = schema.stamp(schema.ALIGNMENT, lyrics_io.alignment_to_dict(v.lyrics))
        voices.append(d)
    marks = {k: m for k, m in r.marks.items() if k in known or ":" in k}
    body = {"region_id": r.region_id, "name": r.name, "start": r.start, "end": r.end, "voices": voices,
            "results": [x.result_id for x in r.results] + list(r.missing), "active_result": r.active_result, "marks": marks}
    if len(r.protect) or mark is not None:  # v0.7.4.2. 형식 번호를 올리지 않아 0.7.4·0.7.4.1도 이 구간을 연다 (보호 구간만 모른다)
        body["protect"] = PT.to_dict(r.protect) if mark is None else {**PT.to_dict(r.protect), "generation": mark}
    links = {x.result_id: x.links for x in r.results if x.links is not None}
    if links:  # v0.7.4.5: 성부 연결 검사. 자동 결과 파일은 고치지 않으므로 여기에 둔다. 구버전은 이 칸을 모르고 지우지만, 사용자의 결정(marks)은 지키므로 다시 검사하면 이어진다
        body["links"] = links
    if lyrics_mark or any(v.lyrics.guard for v in r.voices):  # 구버전은 이 칸을 버린다. 없으면 사본과 견준다
        body[VL.MARK] = 1
    if phones_mark or any(v.lyrics.guard.phones for v in r.voices):  # v0.8.0. 0.7.6은 이 표시를 버린다
        body[VL.PHONE_MARK] = 1
    return schema.stamp(schema.HARMONY_REGION, body)


Reader = Callable[[str], bytes]  # 상대 경로 → 내용. 없으면 FileNotFoundError·KeyError


def _load_json(read: Reader, name: str) -> dict:
    try:
        return json.loads(read(name).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        try:  # 직전 백업
            return json.loads(read(name + ".bak").decode("utf-8"))
        except (OSError, KeyError, UnicodeDecodeError, json.JSONDecodeError):
            raise ProjectFormatError(f"{name}이(가) 손상되었습니다: {e}") from e


def _links_from(d, result: RegionResult) -> dict | None:
    """저장된 연결 검사. 모양이 다르거나 없는 성부를 가리키면 검사하지 않은 것으로 본다 (다시 검사하면 된다)."""
    if not isinstance(d, dict) or not isinstance(d.get("items"), list):
        return None
    ids = {v.voice_id for v in result.voices}
    try:
        for it in d["items"]:
            k = it["link"]
            ok = it["kind"] in ("crossing", "ambiguous") and len(it["voice_ids"]) == 2 and set(it["voice_ids"]) <= ids and k["state"] in LK.STATE_NAMES and k["cause"] in LK.CAUSES
            if not ok or not all(math.isfinite(float(x)) for x in (it["start"], it["end"], k["at"], k["margin"])) or not k["print"]:
                return None
    except (KeyError, TypeError, ValueError):
        return None
    return d


def voices_from(d: dict, results: Iterable[RegionResult], warnings: list[str]) -> tuple[Voice, ...]:
    """작업본의 성부. results: 궤적을 적지 않은 성부의 자동 궤적을 찾을 결과."""
    by_id = {r.result_id: r for r in results}
    voices, seen = [], set()
    for v in d["voices"]:
        notes = tuple(ser.note_from_dict(n) for n in v.get("notes", ()))
        dup = {n.id for n in notes} & seen
        if dup or len({n.id for n in notes}) != len(notes):
            raise ProjectFormatError("화음 구간의 음표 id가 겹칩니다.")
        seen |= {n.id for n in notes}
        sources = tuple((str(s["result_id"]), str(s["voice_id"])) for s in v.get("sources", ()))
        curve = _curve_from(v["curve"]) if v.get("curve") else None
        edited = curve is not None
        if curve is None and sources and sources[0][0] in by_id:
            curve = auto_voice_curve(by_id[sources[0][0]], sources[0][1])
        lyrics = LyricsState()
        if v.get("lyrics"):
            ld, _ = schema.migrate(schema.LYRICS, v["lyrics"])
            ad = schema.migrate(schema.ALIGNMENT, v["alignment"])[0] if v.get("alignment") else None
            lyrics = lyrics_io.state_from_dicts(ld, ad, warnings)
        voices.append(Voice(str(v["voice_id"]), str(v.get("name") or v["voice_id"]), str(v.get("color") or ""), notes, curve, lyrics,
                            sources, edited, bool(v.get("locked")), bool(v.get("visible", True)), bool(v.get("solo")), bool(v.get("mute")),
                            float(v.get("gain_db") or 0.0)))
    return tuple(voices)


def region_from(read: Reader, rid: str, warnings: list[str]) -> HarmonyRegion:
    d, _ = schema.migrate(schema.HARMONY_REGION, _load_json(read, f"{rid}/region.json"))
    results, missing = [], []
    links = d.get("links") if isinstance(d.get("links"), dict) else {}
    for x in d.get("results", ()):
        base = f"{rid}/results/{x}"
        try:
            r = result_from_bytes(read(base + ".npz"), json.loads(read(base + ".json").decode("utf-8")))
            results.append(replace(r, links=_links_from(links.get(str(x)), r)))
        except Exception as e:  # noqa: BLE001 - 자동 결과 하나가 깨져도 사용자 작업본은 연다
            missing.append(str(x))
            warnings.append(f"화음 분석 결과 {rid}/{x}을(를) 읽지 못했습니다 (음표·가사 작업본은 그대로 엽니다): {type(e).__name__}")
    marks = {str(k): str(m) for k, m in (d.get("marks") or {}).items() if m in MARKS}
    kept = d.get("protect") if isinstance(d.get("protect"), dict) else None
    gen = kept.get("generation") if kept is not None else None
    return HarmonyRegion(str(d["region_id"]), str(d.get("name") or rid), float(d["start"]), float(d["end"]), voices_from(d, results, warnings), tuple(results),
                         str(d.get("active_result") or ""), marks, tuple(missing), PT.from_dict(kept or {}, warnings),
                         (kept is not None, gen if isinstance(gen, int) else None), PR.Lost.from_dict(d.get("protect_lost")), lyrics_marked=VL.MARK in d, phones_marked=VL.PHONE_MARK in d)


# --- 전체 ----------------------------------------------------------------------------------


def manifest_to_dict(state: HarmonyState) -> dict:
    regs = [{"region_id": r.region_id, "name": r.name, "start": r.start, "end": r.end, "voices": len(r.voices),
             "notes": sum(len(v.notes) for v in r.voices), "results": len(r.results)} for r in state.regions]
    return schema.stamp(schema.HARMONY, {"active": state.active, "next_number": state.next_number, "regions": regs + [dict(x) for x in state.unread]})


def to_members(state: HarmonyState, marks: dict[str, int] | None = None, autosave: bool = False, lyrics: Iterable[str] = (), phones: Iterable[str] = ()) -> list[tuple[str, bytes]]:
    """(analysis/harmony 기준 상대 경로, 내용) 목록. 쓰는 순서대로: 결과 → 작업본 → 목록.

    marks: 구간 → 보호 구간 기록에 적을 세대. autosave: 복구 파일에는 복구 자료를 따로 두지 않으므로 아직 정하지 않은 것까지 함께 담는다.
    lyrics·phones: 성부 가사 기록·음소 시각의 표시를 적을 구간. 자동 저장은 그때 화면에 있던 그대로이므로 기록을 단 구간이면 모두 적는다."""
    out, lyrics, phones = [], set(lyrics), set(phones)
    marks = marks or {}
    for r in state.regions:
        for x in r.results:
            npz, js = result_to_bytes(x)
            out += [(f"{r.region_id}/results/{x.result_id}.npz", npz), (f"{r.region_id}/results/{x.result_id}.json", js)]
        d = region_to_dict(r, PR.AUTOSAVE if autosave and (r.lost is None or len(r.protect)) else marks.get(r.region_id),
                           r.region_id in lyrics or autosave and r.lyrics_marked, r.region_id in phones or autosave and r.phones_marked)
        if autosave and r.lost is not None:
            d["protect_lost"] = r.lost.to_dict()
        out.append((f"{r.region_id}/region.json", _dump(d)))
    if autosave:  # 폴더에 저장할 때는 save가 차례를 지켜 쓴다
        takes, index = VR.members(state)
        out += takes + ([index] if index is not None else [])
    out.append((MANIFEST, _dump(manifest_to_dict(state))))
    return out


def from_reader(read: Reader, warnings: list[str], folder_ids: list[str] | None = None, takes: Iterable[str] = (), writer: str = "") -> HarmonyState | None:
    """없으면 None. folder_ids는 폴더에 실제로 있는 구간 (목록 파일이 깨졌을 때와 다음 번호를 정할 때 쓴다).

    takes: voice_results/에 실제로 있는 파일. writer: 이 내용을 마지막으로 저장한 버전."""
    entries: list[dict] = []
    active, nxt = "", 1
    folder_ids = sorted(folder_ids or [])
    try:
        m, _ = schema.migrate(schema.HARMONY, _load_json(read, MANIFEST))
        entries = [dict(x) for x in m.get("regions", ()) if isinstance(x, dict) and x.get("region_id")]
        active, nxt = str(m.get("active") or ""), int(m.get("next_number") or 1)
    except (FileNotFoundError, KeyError):
        if not folder_ids:
            return None
        warnings.append("화음 구간 목록이 없어 폴더에 있는 구간을 모두 엽니다.")
        entries = [{"region_id": x} for x in folder_ids]
    except Exception as e:  # noqa: BLE001
        warnings.append(f"화음 구간 목록을 읽지 못해 폴더에 있는 구간을 모두 엽니다: {e}")
        entries = [{"region_id": x} for x in folder_ids]
    regions, unread = [], []
    shelf, words, phones = VR.read(read, takes, warnings), VL.read(read, warnings), VL.read(read, warnings, VL.PHONES)
    for x in entries:
        rid = str(x["region_id"])
        try:
            r = region_from(read, rid, warnings)
            regions.append(TR.look(VR.attach(VL.attach_phones(VL.attach(r, r.lyrics_marked, words, warnings), phones, warnings), shelf, warnings), read, writer))
        except Exception as e:  # noqa: BLE001 - 구간 하나가 깨져도 나머지는 연다
            unread.append(x)
            warnings.append(f"화음 구간 {x.get('name') or rid}을(를) 읽지 못했습니다 (파일은 그대로 둡니다): {e}")
    nums = [int(x.rsplit("_", 1)[1]) for x in [str(e["region_id"]) for e in entries] + folder_ids if x.rsplit("_", 1)[-1].isdigit()]
    if active not in {r.region_id for r in regions}:
        active = regions[0].region_id if regions else ""
    return HarmonyState(tuple(sorted(regions, key=lambda r: (r.start, r.region_id))), active, max([nxt] + [n + 1 for n in nums]), tuple(unread))


# --- 프로젝트 폴더 ---------------------------------------------------------------------------


def region_folders(root: Path) -> list[str]:
    return sorted(p.name for p in root.glob("region_*") if p.is_dir()) if root.exists() else []


def next_number(root: Path) -> int:
    return max([int(x.rsplit("_", 1)[1]) + 1 for x in region_folders(root) if x.rsplit("_", 1)[-1].isdigit()] + [1])


def save(root: Path, state: HarmonyState, plan: PR.Plan | None = None, backup: Path | None = None) -> None:
    """plan: 이번 저장의 보호 구간 세대 (protect_recovery.plan). 복구 자료는 작업본과 목록을 다 쓴 뒤에 쓴다.

    backup: 0.7.5가 results에 섞어 둔 재채보 결과를 옮길 때 사본을 둘 폴더. 없으면 옛 파일을 치우지 않는다."""
    before, words, phones = VR.previous(root), VL.read_folder(root), VL.read_folder(root, index=VL.PHONES)
    move = VR.start(root, state, backup)
    VR.put(root, state)
    for rel, data in to_members(state, plan.marks if plan is not None else None, lyrics=VL.tracked(state, words), phones=VL.tracked_phones(state, phones)):
        path = root / rel
        if "/results/" in rel:
            if (root / rel).with_suffix(".json").exists() and path.exists():
                continue  # 자동 결과는 고치지 않는다
            atomic_write_bytes(path, data)
            continue
        try:
            with open(long_path(path), "rb") as f:
                if f.read() == data:
                    continue  # 바뀐 것이 없으면 백업도 밀어내지 않는다
        except OSError:
            pass
        atomic_write_bytes(path, data, backup=True)
    VR.finish(root, state, move, before)
    VL.write(root, state, words, phones)
    if plan is not None:
        PR.write(root, plan)


def load(root: Path, warnings: list[str], writer: str = "") -> HarmonyState | None:
    if not root.exists():
        return None

    def read(rel: str) -> bytes:
        with open(long_path(root / rel), "rb") as f:
            return f.read()

    return from_reader(read, warnings, region_folders(root), VR.names_in(root), writer)


def disk_files(root: Path) -> dict[str, Path]:
    """저장 충돌 확인용: 사용자가 고치는 파일 (표시 이름 → 경로)."""
    out = {}
    if root.exists():
        for p in [root / MANIFEST, root / PR.FILE, root / VR.INDEX, root / VL.INDEX, root / VL.PHONES, *root.glob("region_*/region.json")]:
            if p.exists():
                out["harmony/" + p.relative_to(root).as_posix()] = p
    return out
