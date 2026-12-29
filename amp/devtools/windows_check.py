"""Windows 점검 도구 (v0.7.0, v0.7.2 기능 점검, v0.7.4 화음, v0.7.4.2 내보내기). 사용자 PC(Windows + NVIDIA)에서 실행해 결과 파일을 보내 받는다.

    python scripts/windows_check.py            # 모델 등록 정보·GPU·프로필 확인, 결과 파일 쓰기
    python scripts/windows_check.py --hash     # RoFormer 체크포인트 해시도 계산 (큰 파일이면 수십 초)
    python scripts/windows_check.py --run      # 기능 점검: 피치·비브라토·호흡·교차 검증·화음 분석·화음 내보내기·호흡 보호·프리셋·비브라토 내보내기·저장·재생을 합성 소리로 실제로 돌림
    python scripts/windows_check.py --run --m0tet "D:\\모델\\linear"   # 받아 둔 M0TET으로 실제 추론도 한 번
    python scripts/windows_check.py --m0tet-check   # M0TET 실기기 점검: CPU·CUDA 10·30·60초, 메모리, 경계·취소·손상·메모리 부족 (m0tet_check.py)
    python scripts/windows_check.py --lyrics-check   # 성부별 가사 실기기 점검: 인식·시간 맞추기의 시간·메모리, 취소, 모델 없음 (voice_lyrics_check.py, v0.7.6)
    python scripts/windows_check.py --diagnose       # 위의 점검과 설치 환경 점검(경로·저장 실패·손상 모델·오프라인·장치 전환)을 한 번에. 보고서 하나 (v0.8.0)
    python scripts/windows_check.py --snapshot 앞.json --project <폴더>   # 업그레이드 전후로 설정·모델·프로젝트가 그대로인지 (install_check.py)
    python scripts/windows_check.py --separation-check   # 성부 음원 분리 실기기 점검: 위와 같고, 연속 실행, WAV 다시 읽기, 30초 경계의 두 이음 방식까지 (voice_sep_check.py, v0.7.5.1)
    python scripts/windows_check.py --run --separate --project "D:\\노래\\프로젝트"   # 로컬 RoFormer 분리, 프로젝트 복사본 열기

하는 일:
- 운영체제·Python·패키지 버전
- 모델 등록 정보(설치 여부·파일 위치·크기·해시·라이선스·상태). 앱이 저장한 RoFormer 경로를 읽기만 한다
- torch·CUDA 확인은 별도 프로세스에서 (이 도구에 CUDA 컨텍스트가 생기지 않게)
- Lite·Standard·Advanced에서 켤 수 있는 기능과 꺼진 이유
- 결과를 sonatlas_windows_check_<시각>.json / .txt로 이 폴더에 쓴다

모델 파일을 내려받거나 바꾸지 않는다. 프로젝트 파일을 읽지 않는다 (--project로 고른 폴더만 임시 폴더에 복사해 연다).
결과 파일에는 절대 경로와 사용자 이름을 적지 않는다 (v0.7.4.5부터, m0tet_check.scrub). 모델은 파일 이름만 남는다.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from amp.devtools.gpu_check import _PROBE, _no_window, cli_app, nvidia_smi


def _probe() -> dict:
    try:
        r = subprocess.run([sys.executable, "-c", _PROBE], capture_output=True, text=True, timeout=180,
                           encoding="utf-8", errors="replace", **_no_window())
        return json.loads(r.stdout.strip().splitlines()[-1]) if r.stdout.strip() else {"error": r.stderr[-500:]}
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


def _stored_model_files() -> dict:
    try:
        from PySide6.QtCore import QSettings

        from amp.app.main_window import MODEL_FILES_KEY

        v = QSettings().value(MODEL_FILES_KEY)
        return {k: str(v.get(k) or "") for k in ("checkpoint", "config")} if isinstance(v, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def _stored_m0tet_dir() -> str:
    """모델 관리에서 고른 M0TET 폴더. 읽기만 한다."""
    try:
        from PySide6.QtCore import QSettings

        from amp.app.session import M0TET_DIR

        return str(QSettings().value(M0TET_DIR, "") or "")
    except Exception:  # noqa: BLE001
        return ""


def _stored_vespa_dirs() -> dict[str, str]:
    """모델 관리에서 고른 성부 분리의 두 폴더. 읽기만 한다."""
    try:
        from PySide6.QtCore import QSettings

        from amp.app.session import VESPA_DIRS

        return {part: str(QSettings().value(key, "") or "") for part, key in VESPA_DIRS.items()}
    except Exception:  # noqa: BLE001
        return {"transcriber": "", "head": ""}


def collect(hash_files: bool = False, probe: bool = True, m0tet_dir: str | None = None, vespa_dirs: dict | None = None) -> dict:
    from amp import VERSION_LABEL
    from amp.app.lite import lite_mode
    from amp.engine import model_registry as R
    from amp.engine import profiles as P

    try:
        from amp.app.session import app_data_dir

        models_dir, reg_path = app_data_dir("models"), app_data_dir(R.FILE_NAME)
    except Exception:  # noqa: BLE001
        models_dir, reg_path = "", ""
    ctx = R.RegistryContext(models_dir=models_dir, roformer_files=_stored_model_files(), lite=lite_mode(),
                            m0tet_dir=_stored_m0tet_dir() if m0tet_dir is None else m0tet_dir,
                            vespa_dirs=vespa_dirs or _stored_vespa_dirs(), hash_cache=R.load_hash_cache(reg_path) if reg_path else {})
    statuses = R.scan(ctx, hash_files=hash_files)
    if reg_path:
        try:
            R.save(reg_path, statuses, ctx)
        except OSError:
            pass
    rep = {"tool": "windows_check", "sonatlas": VERSION_LABEL, "created": datetime.now().isoformat(timespec="seconds"),
           "os": platform.platform(), "python": sys.version.split()[0], "lite_mode": ctx.lite,
           "models": [s.to_dict() for s in statuses],
           "profiles": {p: {fid: {"enabled": fs.enabled, "reason": fs.reason, "models": list(fs.models)}
                            for fid, fs in P.resolve(p, statuses, ctx.lite).items()} for p in P.PROFILES}}
    from amp.engine.harmony import backends as BK

    ready = tuple(s.model_id for s in statuses if s.usable)
    rep["harmony_backends"] = [{"id": b.backend_id, "name": b.name, "state": b.state, "ready": b.ready(ready),
                                "state_label": BK.STATE_LABELS[BK.USABLE if b.ready(ready) else b.state], "devices": list(b.devices),
                                "code_license": b.code_license, "weights_license": b.weights_license, "note": b.note} for b in BK.BACKENDS.values()]
    if probe:
        rep["torch_probe"] = _probe()
        rep["nvidia_smi"] = nvidia_smi()
    from amp.devtools.feature_check import environment

    rep["environment"] = environment(rep.get("torch_probe"), ctx.lite)
    return rep


def run_features(rep: dict, *, separate: bool = False, play: bool = True, project: str | None = None, device: str = "auto",
                 m0tet_dir: str | None = None) -> list[dict]:
    """기능 점검 (feature_check). 결과를 rep["features"]에 넣는다."""
    from amp.devtools import feature_check as F
    from amp.engine import model_registry as R

    from dataclasses import fields

    names = {f.name for f in fields(R.ModelStatus)}
    statuses = [R.ModelStatus(**{k: v for k, v in m.items() if k in names}) for m in rep["models"]]
    rep["features"] = F.run_all(statuses, model_files=_stored_model_files(), separate=separate, play=play, project=project, device=device,
                                m0tet_dir=_stored_m0tet_dir() if m0tet_dir is None else m0tet_dir)
    return rep["features"]


def text_report(rep: dict) -> str:
    from amp.engine import model_registry as R

    lines = [f"SONATLAS {rep['sonatlas']} Windows 점검 ({rep['created']})", f"운영체제: {rep['os']}",
             f"Python: {rep['python']} · 가벼운 모드: {'예' if rep['lite_mode'] else '아니요'}"]
    env = rep.get("environment") or {}
    if env:
        lines.append(f"설치 형태: {env['install']} · AI 추가 기능: {env['ai_addon']} · 시스템: {env['system']}")
    if rep.get("note"):
        lines.append(f"메모: {rep['note']}")
    lines.append("")
    if rep.get("diagnose"):
        lines += [tally(rep), ""]
    if rep.get("features") is not None:
        lines.append("기능 점검 (짧은 합성 소리로 동작만 확인, 정확도 평가 아님)")
        lines += [f"- [{r['status']}] {r['name']}" + (f": {r['detail']}" if r["detail"] else "")
                  + (f" ({r['seconds']}초)" if r.get("seconds") is not None else "") for r in rep["features"]]
        lines.append("")
    else:
        lines += ["기능 점검: 미실행 (--run을 붙이면 실제로 돌려 봅니다)", ""]
    if rep.get("m0tet_check"):
        from amp.devtools.m0tet_check import text as m0tet_text

        lines += [m0tet_text(rep["m0tet_check"]), ""]
    if rep.get("separation_check"):
        from amp.devtools.voice_sep_check import text as separation_text

        lines += [separation_text(rep["separation_check"]), ""]
    if rep.get("lyrics_check"):
        from amp.devtools.voice_lyrics_check import text as lyrics_text

        lines += [lyrics_text(rep["lyrics_check"]), ""]
    if rep.get("install_check"):
        from amp.devtools.install_check import text as install_text

        lines += [install_text(rep["install_check"]), ""]
    pr = rep.get("torch_probe") or {}
    if pr:
        if pr.get("cuda_available"):
            lines.append(f"GPU: {pr.get('gpu_name')} · 남은 메모리 {pr.get('gpu_free_mb')}/{pr.get('gpu_total_mb')}MB · "
                         f"torch {pr.get('torch')} (CUDA {pr.get('torch_cuda')})")
        elif pr.get("torch"):
            lines.append(f"GPU: PyTorch가 CUDA를 쓰지 못함 · torch {pr.get('torch')} (CUDA {pr.get('torch_cuda')})")
        else:
            lines.append(f"GPU: 확인 못 함 ({pr.get('torch_error') or pr.get('error') or 'PyTorch 없음'})")
    lines += ["", "모델"]
    for m in rep["models"]:
        size = f"{m['size_bytes'] / 2**20:.0f}MB" if m.get("size_bytes") else "-"
        lines.append(f"- {m['name']}: {R.STATE_LABELS.get(m['state'], m['state'])} · {m.get('version') or '-'} · {size}"
                     + (f" · {m['reason']}" if m.get("reason") else ""))
        if m.get("path"):
            lines.append(f"    위치: {m['path']}")
        if m.get("checkpoint_sha256"):
            lines.append(f"    sha256: {m['checkpoint_sha256']}")
    if rep.get("harmony_backends"):
        lines += ["", "화음 분석 방식"]
        lines += [f"- {b['name']}: {b['state_label']} · 장치 {'/'.join(b['devices']).upper()} · 코드 {b['code_license']} · 가중치 {b['weights_license'] or '없음'}"
                  for b in rep["harmony_backends"]]
    for p, feats in rep["profiles"].items():
        on = [f for f, s in feats.items() if s["enabled"]]
        lines += ["", f"{p} 프로필: 켤 수 있음 {len(on)}/{len(feats)}"]
        for f, s in feats.items():
            if not s["enabled"]:
                lines.append(f"  꺼짐 {f}: {s['reason']}")
    return "\n".join(lines) + "\n"


def tally(rep: dict) -> str:
    """점검마다 실제·모의·미실행을 나눠 센다. 모의를 실제에 더하지 않는다."""
    from amp.devtools.m0tet_check import FAIL, MOCK, NOT_RUN, OK, REAL

    deep = {"성부 음원 분리": "separation_check", "M0TET": "m0tet_check", "성부별 가사": "lyrics_check", "설치 환경": "install_check"}
    env = next((rep[k]["env"] for k in deep.values() if rep.get(k)), {})
    where = "실제 Windows" if env.get("real_windows") else "Wine (실제 Windows 아님)" if env.get("wine") else "Windows 아님"
    lines = [f"한 번에 진단: {where} · GPU {env.get('gpu') or '없음'} · 드라이버 {env.get('driver') or '-'}", "점검 | 실제: 통과 / 실패 / 미실행 | 모의: 통과 / 실패 | 시간표: 잼 / 실패 / 미실행"]
    if rep.get("features") is not None:
        n = lambda *s: sum(r["status"] in s for r in rep["features"])  # noqa: E731
        lines.append(f"기능 | {n('통과')} / {n('실패')} / {len(rep['features']) - n('통과', '실패')} | - | -")
    for name, key in deep.items():
        if not rep.get(key):
            lines.append(f"{name} | 미실행 | 미실행 | 미실행")
            continue
        n = lambda how, st, cs=rep[key]["checks"]: sum(c["how"] == how and c["status"] == st for c in cs)  # noqa: E731
        rows = rep[key]["rows"]
        late, bad = sum(bool(r.get("not_run")) for r in rows), sum(bool(r.get("error")) for r in rows)
        lines.append(f"{name} | {n(REAL, OK)} / {n(REAL, FAIL)} / {n(REAL, NOT_RUN)} | {n(MOCK, OK)} / {n(MOCK, FAIL)} | {len(rows) - late - bad} / {bad} / {late}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SONATLAS Windows 점검")
    ap.add_argument("--hash", action="store_true", help="RoFormer 체크포인트 해시 계산")
    ap.add_argument("--no-probe", action="store_true", help="torch·CUDA 확인을 건너뜀")
    ap.add_argument("--out", default=".", help="결과 파일을 쓸 폴더")
    ap.add_argument("--run", action="store_true", help="기능 점검도 실행 (합성 소리, 임시 프로젝트)")
    ap.add_argument("--separate", action="store_true", help="--run에 로컬 RoFormer 분리도 넣음 (CPU면 오래 걸림)")
    ap.add_argument("--no-play", action="store_true", help="--run에서 소리를 내지 않음")
    ap.add_argument("--project", default=None, help="이 프로젝트 폴더의 복사본을 열어 봄 (원래 폴더는 읽기만 함)")
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--m0tet", default=None, help="받아 둔 M0TET linear 폴더 (쓰지 않으면 모델 관리에서 고른 폴더). 내려받지 않음")
    ap.add_argument("--m0tet-check", action="store_true", help="M0TET 실기기 점검 (시간·메모리·경계·취소·오류). 몇 분 걸림")
    ap.add_argument("--separation-check", action="store_true", help="성부 음원 분리 실기기 점검 (시간·메모리·경계·연속 실행·취소·오류). 몇 분 걸림")
    ap.add_argument("--lyrics-check", action="store_true", help="성부별 가사 실기기 점검 (인식·시간 맞추기의 시간·메모리, 취소, 모델 없음). 몇 분 걸림")
    ap.add_argument("--diagnose", action="store_true", help="기능·분리·가사·설치 환경 점검을 한 번에. 10~30분 걸림")
    ap.add_argument("--snapshot", default="", metavar="파일", help="업그레이드하기 전에 설정·모델·프로젝트의 지문을 이 파일에 적음 (--project로 고른 폴더만)")
    ap.add_argument("--compare", default="", metavar="파일", help="업그레이드한 뒤 그 지문과 견줌")
    ap.add_argument("--lyrics-models", default="", help="whisper와 mms 폴더가 든 곳 (쓰지 않으면 앱이 받아 둔 곳). 내려받지 않음")
    ap.add_argument("--whisper-model", default="turbo", help="--lyrics-check에서 쓸 Whisper 모델 (받아 둔 것만)")
    ap.add_argument("--vespa-transcriber", default=None, help="받아 둔 PQ-STFT 폴더 (쓰지 않으면 모델 관리에서 고른 폴더). 내려받지 않음")
    ap.add_argument("--vespa-head", default=None, help="받아 둔 분리 헤드 폴더 (쓰지 않으면 모델 관리에서 고른 폴더). 내려받지 않음")
    ap.add_argument("--seconds", type=int, nargs="+", default=None, help="잴 구간 길이. 쓰지 않으면 --m0tet-check는 10 30 60, --separation-check는 10 30 60 120, --lyrics-check는 10 30 60")
    ap.add_argument("--repeat", type=int, default=3, help="--m0tet-check·--separation-check의 반복 횟수 (3 이상 권함)")
    ap.add_argument("--note", default="", help="메모 (예: 0.7.1 위에 덮어 설치)")
    ns = ap.parse_args(argv)
    with cli_app():  # 앱과 같은 설정·모델 폴더를 읽기 위해
        return _run(ns)


def _run(ns) -> int:
    if ns.snapshot or ns.compare:
        from amp.devtools import install_check as IC

        chosen = [ns.project] if ns.project else []
        if ns.snapshot:
            print(IC.save_snapshot(ns.snapshot, chosen))
            return 0
        lines, same = IC.compare(json.loads(Path(ns.compare).read_text(encoding="utf-8")), IC.snapshot(chosen))
        print("\n".join([*lines, "지켜졌습니다." if same else "달라진 것이 있습니다."]))
        return int(not same)
    if ns.diagnose:
        ns.run = ns.separation_check = ns.lyrics_check = True
        ns.m0tet_check = ns.m0tet_check or bool(_stored_m0tet_dir() if ns.m0tet is None else ns.m0tet)
        ns.seconds = ns.seconds or [10, 30]
    stored = _stored_vespa_dirs()
    vespa = {"transcriber": stored["transcriber"] if ns.vespa_transcriber is None else ns.vespa_transcriber, "head": stored["head"] if ns.vespa_head is None else ns.vespa_head}
    rep = collect(hash_files=ns.hash, probe=not ns.no_probe, m0tet_dir=ns.m0tet, vespa_dirs=vespa)
    rep["note"], rep["diagnose"] = ns.note, ns.diagnose
    if ns.run:
        run_features(rep, separate=ns.separate, play=not ns.no_play, project=ns.project, device=ns.device, m0tet_dir=ns.m0tet)
    if ns.m0tet_check:
        from amp.devtools import m0tet_check as MC

        rep["m0tet_check"] = MC.run_all(_stored_m0tet_dir() if ns.m0tet is None else ns.m0tet, ns.device, ns.seconds or MC.SECONDS, ns.repeat, _stored_model_files().get("checkpoint", ""))
    if ns.separation_check:
        from amp.devtools import voice_sep_check as VC

        rep["separation_check"] = VC.run_all(vespa["transcriber"], vespa["head"], ns.device, ns.seconds or VC.SECONDS, ns.repeat, _stored_m0tet_dir() if ns.m0tet is None else ns.m0tet, _stored_model_files())
    if ns.lyrics_check:
        from amp.devtools import voice_lyrics_check as LC

        rep["lyrics_check"] = LC.run_all(ns.lyrics_models, ns.device, ns.seconds or LC.SECONDS, ns.repeat, ns.whisper_model)
    if ns.diagnose:
        from amp.devtools import install_check as IC

        rep["install_check"] = IC.run_all(ns.lyrics_models, ns.device, ns.whisper_model)
    from amp.devtools.m0tet_check import scrub

    rep = scrub(rep)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(ns.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"sonatlas_windows_check_{stamp}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2),
                                                              encoding="utf-8")
    text = text_report(rep)
    (out / f"sonatlas_windows_check_{stamp}.txt").write_text(text, encoding="utf-8-sig")
    print(text)
    print(f"결과 파일: {out / f'sonatlas_windows_check_{stamp}.txt'}")
    deep = [rep[k] for k in ("m0tet_check", "separation_check", "lyrics_check", "install_check") if rep.get(k)]
    bad = [r for r in [*(rep.get("features") or []), *(c for d in deep for c in d["checks"])] if r["status"] == "실패"]
    return 1 if bad or any(r.get("error") for d in deep for r in d["rows"]) else 0


if __name__ == "__main__":
    sys.exit(main())
