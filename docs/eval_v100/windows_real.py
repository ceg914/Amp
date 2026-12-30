"""실제 Windows에서 받은 결과 묶음(sonatlas_windows_결과_*.zip)에서 저장소에 남길 것만 뽑는다 (v0.9.9). 다시 재지 않는다.

    python docs/eval_v100/windows_real.py <묶음.zip> [<묶음.zip> …]        results/windows_real.json을 다시 쓴다

- 정해 둔 항목만 옮긴다: 숫자, 점검의 이름과 상태, 흉내 낸 오류인지, 실패한 까닭, 장치를 바꾼 시간, 장치 이름. 자유로운 글, 로그, 파일 이름, 경로는 옮기지 않는다
- 다 쓴 뒤에 폴더 경로나 전자우편이 남았는지 다시 찾아보고, 있으면 쓰지 않는다
- Wine에서 만든 묶음은 받지 않는다"""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
OUT = HERE / "results" / "windows_real.json"
CHECKS = ("features", "m0tet_check", "separation_check", "lyrics_check", "install_check")
SONG = ("minutes", "notes", "create_ms", "import_stems_s", "play_start_ms", "seek_ms", "loop", "edits_restored", "save", "autosave_ms")
SOAK = ("asked_min", "done_min", "actions", "windows_10min", "seek_ms", "notes_unchanged", "rss_mb", "threads", "handles", "children_max")
JOB = ("device", "seconds", "job", "not_run", "first_s", "again_s", "cache_hit_s", "two_s", "used_device", "ram_peak_mb", "vram_allocated_mb", "vram_reserved_mb")


def pick(d: dict, keys) -> dict:
    return {k: d[k] for k in keys if k in d}


def one(path: Path) -> dict:
    with zipfile.ZipFile(path) as z:
        rep, dia, lr = (json.loads(z.read(n)) if n in z.namelist() else {} for n in ("요약.json", "진단.json", "긴 음원.json"))
        kill = json.loads(z.read("강제 종료와 복구.json")) if "강제 종료와 복구.json" in z.namelist() else None
    s = rep["system"]
    if s["system"] != "Windows" or s["wine"]:
        raise SystemExit(f"실제 Windows의 묶음이 아님: {s['system']}, Wine {s['wine']}")
    rows = [(k, c) for k in CHECKS for c in (dia.get(k) if isinstance(dia.get(k), list) else (dia.get(k) or {}).get("checks", ()))]
    return {
        "version": rep["version"], "plan": rep["plan"], "started": rep["started"], "minutes": rep["minutes"], "python": dia.get("python"),
        "system": pick(s, ("system", "release", "build", "cpus", "wine", "install", "device")) | {"gpu": pick(s["gpu"] or {}, ("name", "driver", "total_mb", "torch", "cuda"))},
        "steps": [pick(r, ("name", "code", "seconds", "why")) for r in rep["steps"]],
        "checks": {st: [{"part": k, "name": c["name"], **({"detail": c.get("detail", "")} if st == "실패" or (k == "install_check" and "CUDA" in c["name"]) else {}), **({"how": "모의"} if c.get("how") == "모의" else {})} for k, c in rows if c["status"] == st] for st in dict.fromkeys(c["status"] for _k, c in rows)},
        "lyrics_time": [pick(r, JOB) for r in (dia.get("lyrics_check") or {}).get("rows", ())],
        "songs": [pick(x, SONG) | {k: v for k, v in x.items() if k.startswith("ui_")} | {"cancel_ms": [c["cancel_ms"] for k in ("cancel", "cancel_again") for c in x.get(k, ())],
                  "peak_mb": x["close"]["peak_mb"], "after_close_mb": x["close"]["rss_mb"], "files_held": x["close"]["files_held"]} for x in lr.get("songs", ())],
        "reopen": pick(lr.get("reopen") or {}, ("times", "ui", "files_held", "rss_mb", "threads", "children", "handles")) | {"open_ms": [r["open_ms"] for r in (lr.get("reopen") or {}).get("rows", ())]},
        "soak": pick(lr.get("soak") or {}, SOAK) | {"cancel_ms": [c["cancel_ms"] for c in (lr.get("soak") or {}).get("cancel", ())], "slow": len((lr.get("soak") or {}).get("slow", ()))},
        "long_run": {"failed": len(lr.get("failed", ())), "app_errors": len(lr.get("app_errors", ())), "sound_device": bool(lr.get("play"))}, "kill": kill,
    }


def main(argv: list[str]) -> int:
    from amp.devtools.windows_all import leftovers

    runs = sorted((one(Path(a)) for a in argv), key=lambda r: r["started"])
    t = json.dumps({"schema": 1, "env": "실제 Windows. 저장소 주인의 컴퓨터에서 돌리고 직접 전한 묶음", "runs": runs}, ensure_ascii=False, indent=1) + "\n"
    if why := leftovers(t, []) + [x for x in ("~\\", "AppData", "Desktop") if x in t]:
        raise SystemExit(f"쓰지 않음. 남은 것: {why}")
    OUT.write_text(t, encoding="utf-8")
    print(OUT.name, len(t), [(r["plan"], r["system"]["device"], {k: len(v) for k, v in r["checks"].items()}) for r in runs])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
