"""기능 점검 (v0.7.2, v0.7.4에 화음 추가): 이 컴퓨터에서 분석 기능이 실제로 끝까지 도는지 짧은 합성 소리로 확인한다 (windows_check.py --run).

- 임시 폴더에 만든 시험 프로젝트에서만 돈다. 사용자 프로젝트는 --project로 고른 폴더의 '복사본'만 열어 본다
- 작업 프로세스는 앱과 같다 (amp.engine.worker). 외부 모델이 없으면 실패가 아니라 '건너뜀'과 이유를 적는다
- 모델 가중치를 내려받지 않는다: 받아 둔 것이 있을 때만 쓴다
- 여기 숫자는 동작 확인용이다. 정확도 평가가 아니다 (평가는 docs의 eval 폴더)
- Wine에서 돌리면 결과에 Wine이라고 적는다. 실제 Windows 결과로 세지 않는다
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

PASS, FAIL, SKIP, NOT_RUN = "통과", "실패", "건너뜀", "미실행"
MEL = ((0.5, 1.4, 64), (1.5, 2.6, 67), (3.4, 4.4, 69), (4.5, 5.6, 67))
BREATH = (2.85, 3.3)
DUR = 6.5
RATE, EXT = 5.5, 45.0


def is_wine() -> bool:
    if os.name != "nt":
        return False
    try:
        import ctypes

        return hasattr(ctypes.WinDLL("ntdll"), "wine_get_version")
    except Exception:  # noqa: BLE001
        return False


def environment(probe: dict | None = None, lite: bool = False) -> dict:
    """어떤 설치 형태인지. 새로 설치했는지 덮어 설치했는지는 알 수 없어 --note로 적게 한다."""
    root = Path(__file__).resolve().parents[2]
    setup = (root.parent / "runtime").is_dir() and (root.parent / "lib").is_dir()
    pr = probe or {}
    ai = "CUDA" if pr.get("cuda_available") else "CPU" if pr.get("torch") else "없음 (기본 설치)"
    return {"install": "Setup.exe로 설치" if setup else "Python 소스", "ai_addon": ai, "lite": bool(lite), "wine": is_wine(),
            "system": "Wine (실제 Windows 아님)" if is_wine() else {"nt": "Windows"}.get(os.name, sys.platform)}


def test_audio(residual: bool = False) -> tuple[np.ndarray, int]:
    from amp.devtools.synth import SR, breath_noise, sung

    y = sung(list(MEL), DUR, vibrato_cents=EXT) + breath_noise(DUR, [BREATH], level_db=-32)
    y = y + np.random.default_rng(0).standard_normal(len(y)).astype(np.float32) * 1e-4
    if residual:
        from amp.devtools import acoustic_cases as C

        r = C.residual("backing", DUR, 4, 120.0)[: len(y)]
        y[: len(r)] += (r * C.rms(y[int(0.5 * SR):int(2.6 * SR)]) / C.rms(r) * 10 ** (-30 / 20)).astype(np.float32)
    return y, SR


class Checks:
    def __init__(self, log=print) -> None:
        self.rows: list[dict] = []
        self.log = log

    def add(self, name: str, status: str, detail: str = "", **data) -> None:
        self.rows.append({"name": name, "status": status, "detail": detail, **data})
        self.log(f"[{status}] {name}" + (f": {detail}" if detail else ""))

    def run(self, name: str, fn):
        """fn() → (통과 여부, 설명, 자료). 예외는 실패로 적고 다음 점검을 계속한다."""
        t0 = time.monotonic()
        try:
            ok, detail, data = fn()
        except Exception as e:  # noqa: BLE001
            self.add(name, FAIL, f"{type(e).__name__}: {e}", seconds=round(time.monotonic() - t0, 1))
            return None
        self.add(name, PASS if ok else FAIL, detail, seconds=round(time.monotonic() - t0, 1), **data)
        return data

    def counts(self) -> dict:
        return {s: sum(1 for r in self.rows if r["status"] == s) for s in (PASS, FAIL, SKIP, NOT_RUN)}


def _write(path: Path, y: np.ndarray, sr: int) -> None:
    import soundfile as sf

    sf.write(path, np.stack([y, y], 1), sr)


def run_all(statuses, *, model_files: dict | None = None, separate: bool = False, play: bool = True, project: str | None = None,
            device: str = "auto", log=print, runner=None, m0tet_dir: str = "") -> list[dict]:
    """statuses: model_registry.scan 결과. 임시 폴더는 끝나면 지운다 (이 함수가 만든 것만)."""
    from amp.core.model import Note
    from amp.engine import pitch_runs as PR
    from amp.engine.acoustics import run as AR
    from amp.engine.model_store import file_sha256
    from amp.engine.worker_client import run_worker
    from amp.project import workspace as W

    runner = runner or run_worker
    by = {s.model_id: s for s in statuses}
    c = Checks(log)
    # Windows에서는 백신 등이 파일을 잡고 있으면 지우기가 실패한다. 그래도 점검 결과는 남겨야 한다
    with tempfile.TemporaryDirectory(prefix="SONATLAS 점검 ", ignore_cleanup_errors=True) as tmp:
        d = Path(tmp)
        y, sr = test_audio()
        src = d / "시험 노래.wav"
        _write(src, y, sr)
        state: dict = {}

        def make_project():
            folder = W.create_project(src, d / "프로젝트", "점검 프로젝트", audio_info={"duration": DUR, "sample_rate": sr, "channels": 2})
            again, _rep = W.open_folder(folder.root)
            project_, report = again.load_project()
            state["folder"] = folder
            ok = again.meta.id == folder.meta.id and again.meta.original.sha256 == file_sha256(src)
            return ok, "한글·띄어쓰기가 든 폴더에 만들고 다시 열었습니다", {"warnings": list(report.warnings)}

        c.run("프로젝트 만들기·다시 열기", make_project)
        if "folder" not in state:
            return c.rows
        adir, cache = state["folder"].paths.analysis, state["folder"].paths.cache
        inp = PR.PitchInput(str(src), "original", "", file_sha256(src), state["folder"].meta.original.sha256, DUR, "점검")
        truth = np.full(int(DUR * 100) + 1, np.nan)
        for a, b, m in MEL:
            truth[int(a * 100) + 5:int(b * 100) - 5] = 440.0 * 2 ** ((m - 69) / 12)

        def pitch(mid):
            out = PR.run_models(PR.PitchRunRequest(inp, str(adir), (mid,), device=device, cache_root=str(cache)), runner)
            if not out.runs:
                raise RuntimeError(out.failed.get(mid, "결과 없음"))
            r = out.runs[0]
            n = min(r.n, len(truth))
            ok = np.isfinite(truth[:n])
            v = r.voiced[:n] & ok
            med = float(np.median(1200 * np.log2(r.f0_hz[:n][v] / truth[:n][v]))) if v.any() else float("nan")
            dev = str(r.info.get("device") or "cpu")
            why = "; ".join(dict.fromkeys(str(x) for x in (r.info.get("device_reason"), *(r.info.get("warnings") or [])) if x))
            text = f"장치 {dev}, 유성 {100 * v.sum() / ok.sum():.0f}%, 중앙 오차 {med:+.0f}센트" + (f" · {why}" if why else "")
            return v.sum() > 0.9 * ok.sum() and abs(med) < 20, text, {"device": dev, "device_note": why}

        c.run("피치 pYIN", lambda: pitch("pyin"))
        extra = []
        for mid in ("fcpe", "crepe_full", "crepe_tiny"):
            st = by.get(mid)
            if st is None or not st.usable:
                c.add(f"피치 {PR.MODEL_LABELS[mid]}", SKIP, st.reason if st is not None and st.reason else "설치되지 않음")
            elif c.run(f"피치 {PR.MODEL_LABELS[mid]}", lambda mid=mid: pitch(mid)) is not None:
                extra.append(mid)

        snap = AR.Snapshot([Note(f"n{i}", a, b, m) for i, (a, b, m) in enumerate(MEL)])

        def acoustics():
            res = AR.run(inp, adir, runner, snap, str(cache), device=device)
            state["res"] = res
            ext = [s.extent_cents for s in res.vibrato]
            br = [b for b in res.breaths if min(b.end, BREATH[1]) > max(b.start, BREATH[0])]
            ok = len(ext) >= 3 and all(abs(e - EXT) < 10 for e in ext) and len(res.breaths) == len(br) == 1
            return ok, f"비브라토 {len(ext)}구간 폭 {', '.join(f'{e:.0f}' for e in ext)}센트 (넣은 값 {EXT:.0f}), 숨 {len(br)}/1, 다른 곳 {len(res.breaths) - len(br)}", {}

        c.run("비브라토·호흡 분석", acoustics)

        def residual():
            y2, _ = test_audio(residual=True)
            p = d / "반주 잔여.wav"
            _write(p, y2, sr)
            i2 = PR.PitchInput(str(p), "original", "", file_sha256(p), file_sha256(p), DUR, "점검")
            res = AR.run(i2, d / "analysis2", runner, snap, str(cache), device=device)
            br = [b for b in res.breaths if min(b.end, BREATH[1]) > max(b.start, BREATH[0])]
            return len(br) == 1 and len(res.breaths) == 1, f"−30dB 반주 잔여 속 숨 {len(br)}/1, 다른 곳 {len(res.breaths) - len(br)}", {}

        c.run("반주가 남은 소리의 호흡", residual)

        if extra:
            def cross():
                from amp.compare import pitch_check as K

                res = K.run(inp, adir, runner, snap.notes, cache_root=str(cache))
                return K.load(adir) is not None, f"결과 {len(res.run_ids)}개를 견줘 다른 구간 {len(res.regions)}곳", {}

            c.run("피치 교차 검증", cross)
        else:
            broken = [r["name"] for r in c.rows if r["status"] == FAIL and r["name"].startswith("피치 ")]
            why = f"{', '.join(n[3:] for n in broken)} 분석이 실패해" if broken else "외부 피치 모델이 없어"
            c.add("피치 교차 검증", SKIP, f"{why} 견줄 결과가 모자랍니다")

        def reopen():
            from amp.engine import pitch_policy as PP

            PP.save(adir, PP.PitchPolicy().with_source("onsets", "pyin"))
            folder, _rep = W.open_folder(state["folder"].root)
            _p, report = folder.load_project()
            back = AR.load(folder.paths.analysis)
            ok = back is not None and [b.to_dict() for b in back.breaths] == [b.to_dict() for b in state["res"].breaths]
            return ok and PP.load(adir).mode == "manual", "분석 결과와 피치 선택이 다시 열어도 같습니다", {"warnings": list(report.warnings)}

        if state.get("res") is not None:
            c.run("분석 저장·다시 열기", reopen)
        _harmony(c, d, runner, by.get("m0tet"), m0tet_dir, device)
        _separation(c, by, model_files or {}, separate, device, d, src, runner)
        if project:
            c.run("사용자 프로젝트 복사본 열기", lambda: _copy_open(Path(project), d))
        else:
            c.add("사용자 프로젝트 복사본 열기", NOT_RUN, "--project <폴더>로 고르면 임시 폴더에 복사해서 열어 봅니다")
        if play:
            c.run("소리 재생", lambda: _playback(y, sr))
        else:
            c.add("소리 재생", NOT_RUN, "--no-play")
    return c.rows


def _harmony(c: Checks, d: Path, runner, m0tet=None, m0tet_dir: str = "", device: str = "auto") -> None:
    """v0.7.4 화음 구간: 두 음높이를 겹친 합성 소리로 분석·저장·편집·내보내기가 끝까지 도는지. 정확도 평가가 아니다."""
    from dataclasses import replace

    from amp.devtools.synth import SR, sung
    from amp.engine import pitch_runs as PR
    from amp.engine.harmony import run as HR
    from amp.engine.harmony import state as ST
    from amp.engine.harmony.analysis import HarmonySettings
    from amp.engine.model_store import file_sha256
    from amp.project import workspace as W

    rows = [[(1.0, 1.9, 72), (2.0, 3.2, 74)], [(1.0, 1.9, 64), (2.0, 3.2, 67)]]
    y = 0.5 * sum(sung(r, 5.0, vibrato_cents=20) for r in rows)
    src = d / "두 목소리.wav"
    _write(src, y, SR)
    sha = file_sha256(src)
    state: dict = {}

    def analyze():
        folder = W.create_project(src, d / "프로젝트", "화음 점검", audio_info={"duration": 5.0, "sample_rate": SR, "channels": 2})
        inp = PR.PitchInput(str(src), "original", "", sha, folder.meta.original.sha256, 5.0, "점검")
        r = HR.run_region(inp, 0.8, 3.6, HarmonySettings(expected_voices=2), runner, folder.paths.cache)
        state.update(folder=folder, result=r, inp=inp)
        got = sorted(n.pitch for v in r.voices for n in v.notes)
        inside = all(r.start <= n.start and n.end <= r.end for v in r.voices for n in v.notes)
        rs = r.meta.get("resources") or {}
        return got == [64, 67, 72, 74] and inside, f"성부 {len(r.voices)}개, 음표 {len(got)}개, 장치 CPU, {r.meta.get('elapsed_s') or 0:.1f}초", {"resources": rs}

    def store():
        folder, r = state["folder"], state["result"]
        region = ST.region_from_result("region_001", r)
        v = region.voices[0]
        region = region.with_voice(replace(v, name="윗소리 하나", notes=(v.notes[0].with_(pitch=v.notes[0].pitch + 1), *v.notes[1:])))
        project, _rep = folder.load_project()
        project.harmony = ST.HarmonyState().with_region(region)
        folder.save(project)
        again, _r = W.open_folder(folder.root)
        back, report = again.load_project()
        got = back.harmony.region("region_001")
        state["region"] = got
        same = [(x.name, x.notes) for x in got.voices] == [(x.name, x.notes) for x in region.voices]
        kept = [n.pitch for n in got.results[0].voices[0].notes] == [n.pitch for n in r.voices[0].notes]
        return same and kept, "고친 음표와 자동 결과를 따로 저장하고 다시 읽었습니다", {"warnings": list(report.warnings)}

    def export():
        from amp.core.tempo import TempoMap
        from amp.export import harmony_export as X

        region = state["region"]
        p = X.prepare(region, TempoMap.constant(120.0), X.HarmonyExportOptions(), 5.0, "화음 점검")
        files = X.build_package(p, tuple(X.LABELS))
        out = X.write_package(files, d / "내보내기 폴더", region.region_id)
        disk = all((out / f.path).read_bytes() == f.data for f in files)
        midi = next(f for f in files if f.path == "multitrack.mid")
        want = [[(n.start, n.pitch) for n in v.notes] for v in region.voices]
        near = all(len(t.notes) == len(w) and all(abs(a[0] - b[0]) < 0.002 and a[2] == b[1] for a, b in zip(t.notes, w)) for t, w in zip(midi.tracks, want))
        return disk and near and len(midi.tracks) == 2 and file_sha256(src) == sha, f"형식 {len(X.LABELS)}가지, 파일 {len(files)}개, MIDI를 다시 읽어 음표가 같음", {}

    if c.run("화음 구간 분석 (2성부)", analyze) is None:
        return
    if c.run("화음 저장·다시 열기", store) is not None:
        c.run("화음 성부 내보내기", export)
        c.run("합성 프로그램용 내보내기 (음절마다 음표)", lambda: _synth_export(state["region"], d))
        c.run("호흡·고친 음표 보호 (0.7.4.2)", lambda: _protected_export(state["region"], d))
    c.run("내보내기 프리셋과 프로젝트 설정 (0.7.4.2)", lambda: _export_settings(state["folder"]))
    c.run("비브라토 내보내기 (0.7.4.2)", _vibrato_export)
    c.run("겹친 고친 음표의 저장 차단 (0.7.4.3)", lambda: _blocked_export(d))
    if "region" in state:
        c.run("화음 보호 구간 복구 (0.7.4.3)", lambda: _recovery(state["folder"], state["region"]))
        c.run("교차 경로 비교와 결과 비교 (0.7.4.3, 실험)", lambda: _paths_compare(state["folder"], state["result"], src, sha, runner))
    if "folder" in state:
        c.run("성부 연결 경고와 구간 교환 (0.7.4.5)", lambda: _links(state["folder"], d, runner))
    _m0tet(c, state, m0tet, m0tet_dir, device, runner)


def _links(folder, d: Path, runner):
    """v0.7.4.5: 두 성부가 여러 번 만나는 합성 소리로 경고를 만들고, 첫 경고에서 교환해 저장했다가 다시 연다. 경고가 맞는지는 보지 않는다."""
    from amp.devtools import harmony_link_eval as L
    from amp.engine import pitch_runs as PR
    from amp.engine.harmony import edits as ED
    from amp.engine.harmony import links as LK
    from amp.engine.harmony import review as RV
    from amp.engine.harmony import run as HR
    from amp.engine.harmony import state as ST
    from amp.engine.harmony.analysis import HarmonySettings
    from amp.engine.model_store import file_sha256
    from amp.project import workspace as W

    case = L.make("이웃음 만남", "dev", 2)
    src, dur = d / "두 성부 만남.wav", len(case.y) / L.SR
    _write(src, case.y, L.SR)
    sha = file_sha256(src)
    r = HR.run_region(PR.PitchInput(str(src), "original", "", sha, sha, dur, "점검"), 0.0, dur, HarmonySettings(expected_voices=2), runner, folder.paths.cache)
    region = ST.region_from_result("region_links", r)
    rows = RV.link_rows(region)
    if not LK.checked(r) or not rows:
        return False, "연결 검사가 끝나지 않았거나 경고가 없습니다", {}
    x = rows[0]
    plan = ED.plan_swap(region, x.a, x.b, x.at, dur)
    after = plan.region.with_marks({x.key: ST.EXCLUDED})
    project, _rep = folder.load_project()
    project.harmony = (project.harmony or ST.HarmonyState()).with_region(after)
    folder.save(project)
    back = W.open_folder(folder.root)[0].load_project()[0].harmony.region("region_links")
    again = {y.key: y.decision for y in RV.link_rows(back)}
    same = [v.notes for v in back.voices] == [v.notes for v in after.voices]
    raw = [v.notes for v in back.results[0].voices] == [v.notes for v in r.voices]
    undo = ED.plan_swap(back, x.a, x.b, x.at, dur).region
    pitches = lambda g: [[(round(n.start, 3), round(n.end, 3), n.pitch) for n in v.notes] for v in g.voices]  # noqa: E731
    ok = plan.changed and same and raw and len(again) == len(rows) and again.get(x.key) == RV.SWAPPED and pitches(undo) == pitches(region)
    return ok, f"경고 {len(rows)}개, 음표 {len(plan.moved)}개 교환, 다시 열어 결정과 자동 결과가 그대로, 다시 교환하면 처음과 같음", {}


def _m0tet(c: Checks, state: dict, status, folder: str, device: str, runner) -> None:
    """v0.7.4.4: 받아 둔 M0TET linear 폴더가 있을 때만 앱과 같은 길로 실제 추론을 한 번 한다. 내려받지 않고 다른 방식으로 대신하지 않는다."""
    from amp.engine.harmony import run as HR
    from amp.engine.harmony.analysis import HarmonySettings
    from amp.project import harmony_io

    name = "화음 M0TET"
    if not folder:
        c.add(name, NOT_RUN, "받아 둔 폴더를 지정하지 않았습니다 (모델 관리 또는 --m0tet <폴더>). 가중치는 비상업(CC BY-NC 4.0)이며 앱이 내려받지 않습니다")
        return
    if status is None or not status.usable:
        c.add(name, SKIP, (status.reason if status is not None else "") or "모델 상태를 알 수 없습니다")
        return
    if "folder" not in state:
        c.add(name, SKIP, "화음 구간 분석 점검이 끝나지 않아 시험 소리가 없습니다")
        return

    def go():
        inp, cache = state["inp"], state["folder"].paths.cache
        run = lambda: HR.run_region(inp, 0.8, 3.6, HarmonySettings(backend="m0tet", expected_voices=2), runner, cache, m0tet_dir=folder, device=device)  # noqa: E731
        r, again = run(), run()
        npz, js = harmony_io.result_to_bytes(r)
        back = harmony_io.result_from_bytes(npz, json.loads(js))
        kept = [v.notes for v in back.voices] == [v.notes for v in r.voices] and all(np.array_equal(back.raw[k], r.raw[k]) for k in ("times", "f0", "voicing"))
        got = [n.pitch for v in r.voices for n in v.notes]
        m, rs = r.meta.get("model_run") or {}, r.meta.get("resources") or {}
        text = (f"장치 {str(r.meta.get('device')).upper()}, 불러오기 {m.get('load_s') or 0:.1f}초, 추론 {m.get('infer_s') or 0:.1f}초, 성부 {len(r.voices)}개, "
                f"음표 {len(got)}개. 저장 형식으로 다시 읽어 같음")
        return len(r.voices) == 2 and {64, 67, 72, 74} <= set(got) and kept and bool(again.meta.get("reused")), text, {"resources": rs, "model_run": m}

    c.run(name, go)


def _synth_export(region, d: Path):
    """v0.7.4.1: 한 음표에 음절 둘을 붙이고 단일 보컬·성부별 UFData와 MIDI를 만들어 다시 읽는다. 받는 프로그램에서 연 것이 아니다."""
    from dataclasses import replace

    from amp.core.model import AnalysisResult, Project, Score
    from amp.core.tempo import TempoMap
    from amp.export import formats as F
    from amp.export import harmony_export as X
    from amp.export import ufdata as UF
    from amp.export.common import ExportOptions, TickMap
    from amp.export.synth_prep import SynthPrep
    from amp.lyrics import ops
    from amp.lyrics.model import LyricsState, NoteLink

    tempo, v = TempoMap.constant(120.0), region.voices[0]
    a, b = v.notes[0], v.notes[1]
    cut = a.start + 0.3 * (a.end - a.start)
    st = ops.apply_text(LyricsState(), "다에 가")
    ids = [s.id for s in st.text.syllables]
    st = ops.set_times(st, {ids[0]: (a.start, cut), ids[1]: (cut, a.end), ids[2]: (b.start, b.end)}, source="model")
    links = {ids[0]: [NoteLink(a.id, 0.9, "user", True)], ids[1]: [NoteLink(a.id, 0.9, "user", True)], ids[2]: [NoteLink(b.id, 0.9, "user", True)]}
    v = replace(v, lyrics=replace(st, alignment=st.alignment.with_links(links)))
    prep = SynthPrep(legato_gap_s=0.0)
    single = Project(analysis=AnalysisResult(5.0, tempo, tuple(v.notes)), score=Score(tempo, list(v.notes)), lyrics=v.lyrics)
    out = d / "합성용 내보내기"
    out.mkdir()
    o = ExportOptions(synth=prep)
    UF.export(single, str(out / "보컬.ufdata"), o)
    F.export_midi(single, str(out / "보컬.mid"), o)
    one = json.loads((out / "보컬.ufdata").read_text(encoding="utf-8"))["project"]["tracks"][0]["notes"]
    midi = X.read_midi((out / "보컬.mid").read_bytes(), TickMap([(0.0, 120.0)], 4))[0].notes
    got = {}
    for tl in (X.ORIGINAL, X.REGION):
        p = X.prepare(region.with_voice(v), tempo, X.HarmonyExportOptions(voices=(v.voice_id,), timeline=tl, synth=prep), 5.0, "점검")
        got[tl] = [(n[0] + p.axis.offset, n[2], n[3]) for n in X.build(p, "ufdata")[0].tracks[0].notes]
    want = [(a.start, "다"), (cut, "에"), (b.start, "가")]
    ok = [n["lyric"] for n in one] == ["다", "에", "가"] and [n[3] for n in midi] == ["다", "에", "가"]
    ok &= all(abs(g[0] - t) < 0.002 and g[2] == s for x in got.values() for g, (t, s) in zip(x, want, strict=True))
    return ok, "단일 보컬과 성부 모두 음절 시각에서 나뉨 (파일을 다시 읽은 결과이며 VOX Factory에서 연 것은 아님)", {}


def _protected_export(region, d: Path):
    """v0.7.4.2: 확정한 호흡을 사이에 두고 빈틈을 메우게 한 뒤, 저장한 파일을 다시 읽어 침범과 고친 음표를 센다."""
    from dataclasses import replace

    from amp.core import protect as PT
    from amp.core.errors import ExportBlockedError
    from amp.core.model import AnalysisResult, Project, Score
    from amp.core.tempo import TempoMap
    from amp.export import single as S
    from amp.export.common import ExportOptions
    from amp.export.files import write_single
    from amp.export.synth_prep import GUIDED, LENGTH, SynthPrep

    tempo = TempoMap.constant(120.0)
    a, b = region.voices[0].notes[:2]
    a, b = a.with_(id="a", origin_ids=("a",)), b.with_(id="b", origin_ids=("b",), start=a.end + 0.25)
    e = b.with_(id="e", origin_ids=("b",), start=b.end + 0.1, end=b.end + 0.6)  # 자동 음표 b를 사용자가 옮긴 것
    span = PT.Span("s", a.end + 0.05, a.end + 0.2, PT.BREATH, PT.CONFIRMED)
    p = Project(analysis=AnalysisResult(5.0, tempo, (a, b)), score=Score(tempo, [a, b, e]), protect=PT.ProtectState((span,)))
    prep = SynthPrep(method=GUIDED, link=LENGTH, legato_gap_s=0.5, other_gap_s=0.5, min_note_s=0.0, align_bars=False)
    out = d / "보호 내보내기"
    out.mkdir()
    bad, n = [], 0
    for k, ext in (("midi", ".mid"), ("ufdata", ".ufdata"), ("ustx", ".ustx")):
        guided, legacy = (S.build(k, p, ExportOptions(synth=s)) for s in (prep, SynthPrep(legato_gap_s=0.5, align_bars=False)))
        try:
            write_single(guided, str(out / f"보컬{ext}"))
        except ExportBlockedError as e:  # v0.7.4.3: 확정한 보호 구간을 덮는 파일은 저장하지 않는다
            bad.append(f"{k}(저장 차단: {e})")
            continue
        same = (out / f"보컬{ext}").read_bytes() == guided[0].data
        x = guided[0].diffs[0]
        n += x.preserved.get(PT.BREATH, 0)
        if not same or x.invaded or x.edited_changed or (k != "ustx" and not legacy[0].diffs[0].invaded):
            bad.append(k)
    return not bad and n == 3, "3형식에서 확정 호흡 침범 0곳, 고친 음표 변경 0개. 같은 설정의 기존 방식은 침범하고, 그 사실을 알려 줌" + (f" · 다른 형식 {bad}" if bad else ""), {}


def _blocked_export(d: Path):
    """v0.7.4.3: 고친 두 음표가 겹치면 어느 쪽도 몰래 줄이지 않고 저장을 막는다. 원래 있던 파일은 그대로다."""
    from amp.core.errors import ExportBlockedError
    from amp.core.model import AnalysisResult, Note, Project, Score
    from amp.core.tempo import TempoMap
    from amp.export import guard as G
    from amp.export import single as S
    from amp.export.common import ExportOptions
    from amp.export.files import write_single

    tempo = TempoMap.constant(120.0)
    p = Project(analysis=AnalysisResult(4.0, tempo, ()), score=Score(tempo, [Note("a", 1.0, 2.0, 67), Note("b", 1.8, 2.6, 67)]))
    bad = []
    for k, ext in (("midi", ".mid"), ("ufdata", ".ufdata"), ("ustx", ".ustx")):
        path = d / f"막힘{ext}"
        path.write_bytes(b"old")
        files = S.build(k, p, ExportOptions())
        try:
            write_single(files, str(path))
            bad.append(f"{k}: 막지 않음")
        except ExportBlockedError:
            pass
        if path.read_bytes() != b"old":
            bad.append(f"{k}: 기존 파일이 바뀜")
        write_single(files, str(path), G.consent(files))  # 보여 준 곳을 줄이는 데 동의하면 그 파일이 저장된다
        if path.read_bytes() != files[0].data:
            bad.append(f"{k}: 동의한 내용과 다름")
    return not bad, "3형식에서 동의 전에는 저장하지 않고 기존 파일을 지켰고, 동의한 뒤에는 보여 준 그대로 저장" + (f" · {bad}" if bad else ""), {}


def _recovery(folder, region):
    """v0.7.4.3: 0.7.4.1이 저장하며 보호 구간을 뺀 파일을 흉내 내고(실제 구버전을 돌린 것이 아니다) 복구 자료에서 되돌린다."""
    from dataclasses import replace

    from amp.core import protect as PT
    from amp.engine.harmony import state as ST
    from amp.project import protect_recovery as PR
    from amp.project import workspace as W

    spans = PT.ProtectState((PT.new_span(region.start + 0.02, region.start + 0.1, PT.BREATH, (region.voices[0].voice_id,)),))
    project, _r = folder.load_project()
    project.harmony = ST.HarmonyState().with_region(replace(region, protect=spans))
    folder.save(project)
    path = folder.paths.harmony / region.region_id / "region.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data.pop("protect")
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    again, _r = W.open_folder(folder.root)
    p, _r = again.load_project()
    r = p.harmony.region(region.region_id)
    if r.lost is None or len(r.protect):
        return False, "사라진 보호 구간을 알아차리지 못했습니다", {}
    items = PR.check(r, again.meta.original.sha256)
    back = PR.restore(r, again.meta.original.sha256, [i.span.span_id for i in items if i.ok])
    return back.protect == spans and back.voices == r.voices, f"빠진 보호 구간 {len(items)}개를 찾아 되돌렸고 음표는 그대로 (구버전 저장은 파일로 흉내 냄)", {}


def _paths_compare(folder, base, src: Path, sha: str, runner):
    """v0.7.4.3: 같은 구간을 harmonic_v3(실험)로 분석해 harmonic_v2 결과와 견준다. 정확도를 재지 않는다."""
    from dataclasses import replace

    from amp.engine import pitch_runs as PR
    from amp.engine.harmony import compare as CMP
    from amp.engine.harmony import run as HR

    inp = PR.PitchInput(str(src), "original", "", sha, folder.meta.original.sha256, 5.0, "점검")
    r = HR.run_region(inp, base.start, base.end, replace(base.settings, backend="harmonic_v3"), runner, folder.paths.cache)
    c = CMP.compare(CMP.side_of_result(base), CMP.side_of_result(r))
    order = [x["start"] for x in c["review"]]
    return c["same_input"] and len(r.voices) == len(base.voices) and order == sorted(order), f"성부 {len(r.voices)}개, 확인할 차이 {len(c['review'])}곳, 처리 {r.meta['elapsed_s']:.1f}초", {}


def _export_settings(folder):
    from amp.export import presets as P

    before = {p: p.read_bytes() for p in folder.root.rglob("*.json") if p.name != "export_settings.json"}
    want = next(p for p in P.builtins(P.SINGLE) if p.id == P.NATURAL)
    s = P.replace(P.program_default(P.SINGLE), preset=want.id, **want.values)
    path = folder.paths.export_settings_json
    P.save_project(path, P.ProjectSettings(single=s))
    got = P.load_project(path)
    ps = [p for k in (P.SINGLE, P.HARMONY) for p in P.builtins(k)]
    round_trip = all(P.preset_from_dict(json.loads(json.dumps(P.preset_to_dict(p)))).values == p.values for p in ps)
    kept = all(p.read_bytes() == b for p, b in before.items())
    return got.single == s and round_trip and kept, f"프리셋 {len(ps)}개를 적고 다시 읽음, 프로젝트 설정을 저장해도 다른 파일 {len(before)}개는 그대로", {}


def _vibrato_export():
    import contextlib
    import io

    from amp.devtools import vibrato_export_eval as V

    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        code = V.main(24)
    return code == 0, text.getvalue().strip().splitlines()[-1] + " (OpenUtau 식으로 다시 계산한 값이며 OpenUtau에서 연 것은 아님)", {}


def _separation(c: Checks, by: dict, files: dict, separate: bool, device: str, d: Path, src: Path, runner) -> None:
    st = by.get("mel_roformer")
    name = "RoFormer 분리 (로컬 모델 파일)"
    ckpt = files.get("checkpoint") or ""
    if not ckpt or st is None or not st.usable:
        c.add(name, SKIP, (st.reason if st is not None else "") or "앱에서 고른 모델 파일이 없습니다")
        return
    if not separate:
        c.add(name, NOT_RUN, "--separate를 붙이면 6.5초 합성 소리를 분리합니다 (모델 파일은 읽기만 함)")
        return

    def go():
        out = d / "분리"
        out.mkdir()
        info = runner("separate", {"input": str(src), "out_dir": str(out), "model": "mel_roformer", "device": device,
                                   "model_files": {k: v for k, v in files.items() if v}, "extras": []})
        ok = (out / "vocals.wav").is_file() and (out / "instrumental.wav").is_file()
        warn = "; ".join(str(x) for x in (info.get("warnings") or []))
        return ok, f"장치 {info.get('device', '?')}" + (f" · {warn}" if warn else ""), {"device": info.get("device"), "resources": info.get("resources")}

    c.run(name, go)


def _copy_open(root: Path, d: Path):
    """원래 폴더는 읽기만 한다. 큰 캐시는 빼고 복사한 뒤 복사본을 연다."""
    from amp.project import workspace as W

    if not (root / "project.json").is_file():
        raise FileNotFoundError(f"SONATLAS 프로젝트 폴더가 아닙니다: {root}")
    dst = d / "복사본"
    shutil.copytree(root, dst, ignore=shutil.ignore_patterns("cache", ".lock*", "*.lock"))
    folder, rep = W.open_folder(dst)
    project, report = folder.load_project()
    n = len(list(project.score.notes()))
    warns = [*rep.warnings, *report.warnings]
    return True, f"음표 {n}개, 알림 {len(warns)}개", {"warnings": warns, "migrated": [*rep.migrated, *report.migrated]}


def _playback(y: np.ndarray, sr: int):
    from PySide6.QtCore import QCoreApplication

    from amp.app.player import AudioPlayer
    from amp.audio.data import AudioData

    if not AudioPlayer.output_available():
        raise RuntimeError("소리 출력 장치가 없습니다")
    app = QCoreApplication.instance()
    p = AudioPlayer()
    errors: list[str] = []
    p.errorOccurred.connect(errors.append)
    try:
        p.set_audio(AudioData(np.stack([y, y], 1).astype(np.float32) * 0.3, sr))
        p.seek(0.5)
        p.play()
        t0, pos = time.monotonic(), []
        while time.monotonic() - t0 < 2.0:
            app.processEvents()
            pos.append(p.position())
            time.sleep(0.01)
    finally:
        p.shutdown()
    moved = pos[-1] - pos[0]
    return 1.2 < moved < 2.6 and not errors, f"2초 동안 {moved:.2f}초 진행" + (f", 오류 {errors}" if errors else "") + " (소리는 직접 들어 확인)", {}
