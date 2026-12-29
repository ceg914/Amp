"""출시 판정을 근거에서 다시 계산한다 (v0.9.9, T156). 판정문을 손으로 쓰지 않는다.

    python docs/eval_v100/verdict.py                    results/evidence.json을 읽어 네 판정과 그 까닭을 보인다
    python docs/eval_v100/verdict.py --write            results/verdict.json에도 적는다

evidence.json의 한 줄은 {"id", "what", "env", "status", "detail", "source"}다. status는 통과, 실패, 부분, 미실행 가운데 하나고 env는 어디서 돌렸는지다.
- 조건마다 어떤 환경의 근거를 받는지 정해 둔다. 실제 Windows를 바라는 조건에 Wine이나 모의 결과를 넣어도 채워지지 않는다
- 근거가 없거나 미실행이면 '미확인'이다. 미확인은 충족이 아니다
- 네 판정은 서로 따로 낸다"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVIDENCE, OUT = HERE / "results" / "evidence.json", HERE / "results" / "verdict.json"
LINUX, WINE, WINDOWS, CUDA, MOCK, REVIEW = "리눅스", "Wine", "실제 Windows", "실제 CUDA", "모의", "검토"
ENVS, STATUSES = (LINUX, WINE, WINDOWS, CUDA, MOCK, REVIEW), ("통과", "부분", "실패", "미실행")
YES, NO, UNKNOWN = "충족", "미충족", "미확인"

# 판정 → [(조건, 근거 id들, 받는 환경)]. 근거가 모두 그 환경에서 통과해야 충족이다
RULES: dict[str, list[tuple[str, tuple[str, ...], tuple[str, ...]]]] = {
    "시험용 빌드": [
        ("격리한 곳에서 설치하고 실행됨", ("install_fresh", "app_flows"), (WINE, WINDOWS)),
        ("배포물에 사용자 자료, 음원, 가중치, 비밀값이 없음", ("package_scan",), (LINUX, WINDOWS)),
        ("전체 시험 실패 0", ("full_tests",), (LINUX, WINDOWS)),
    ],
    "안정판 후보": [
        ("핵심 작업 다섯 가지를 모두 끝냄", ("core_tasks",), (LINUX, WINDOWS)),
        ("데이터 유실 0건", ("crash_save", "crash_autosave", "disk_full", "old_versions"), (LINUX, WINDOWS)),
        ("승인 없이 바꾼 것 0건", ("words_unchanged", "late_results"), (LINUX, WINDOWS)),
        ("치명적 회귀 0건", ("full_tests", "exports_same", "analysis_same"), (LINUX, WINDOWS)),
        ("실제 지원 Windows에서 설치와 복구", ("windows_install", "windows_recovery"), (WINDOWS,)),
        ("장시간 시험", ("songs_long", "reopen_30", "soak_60"), (LINUX, WINDOWS)),
        ("배포물 검사", ("package_scan", "package_reopen"), (LINUX, WINDOWS)),
    ],
    "v1.0.0 로컬 빌드": [
        ("안정판 후보 조건을 모두 채움", ("@안정판 후보",), ()),
        ("배포 자원의 이용 조건 확인", ("licenses",), (REVIEW,)),
    ],
    "저장소 공개": [
        ("과거 이력에 남은 위험이 없음", ("history_clean",), (LINUX, REVIEW)),
        ("지금 파일과 배포물에 금지 자료가 없음", ("package_scan", "tree_scan"), (LINUX,)),
        ("공개 저장소의 이용 조건 확인", ("licenses", "repo_license"), (REVIEW,)),
    ],
}
NAMES = {"시험용 빌드": ("만든다", "만들지 않는다"), "안정판 후보": ("해당한다", "해당하지 않는다"), "v1.0.0 로컬 빌드": ("만든다", "만들지 않는다"), "저장소 공개": ("공개해도 된다", "공개를 미룬다")}


def one(evidence: dict[str, dict], key: str, envs: tuple[str, ...]) -> tuple[str, str]:
    r = evidence.get(key)
    if r is None or r["status"] == "미실행":
        return UNKNOWN, f"{key}: {'근거 없음' if r is None else '미실행. ' + r.get('detail', '')}"
    if r["env"] not in envs:
        return UNKNOWN, f"{key}: {r['env']} 결과라 이 조건을 채우지 못함 ({r['status']})"
    return (YES if r["status"] == "통과" else NO), f"{key}: {r['env']} {r['status']}. {r.get('detail', '')}"


def judge(rows: list[dict]) -> dict:
    """근거 → 판정. 같은 id가 둘이면(환경이 다르면) 조건이 받는 환경의 것을 쓴다."""
    for r in rows:
        if r["status"] not in STATUSES or r["env"] not in ENVS:
            raise ValueError(f"모르는 상태나 환경: {r}")
    out: dict = {}
    for verdict, rules in RULES.items():
        conds = []
        for name, keys, envs in rules:
            got = []
            for k in keys:
                if k.startswith("@"):
                    prior = out[k[1:]]
                    got.append((YES if prior["ok"] else NO, f"{k[1:]}: {prior['text']}"))
                    continue
                mine = [r for r in rows if r["id"] == k]
                mine.sort(key=lambda r: (r["env"] not in envs, r["status"] == "통과"))  # 받는 환경의 것 먼저, 그 안에서는 나쁜 것 먼저
                got.append(one({k: mine[0]} if mine else {}, k, envs))
            state = NO if any(g[0] == NO for g in got) else UNKNOWN if any(g[0] == UNKNOWN for g in got) else YES
            conds.append({"condition": name, "state": state, "why": [g[1].strip() for g in got]})
        ok = all(c["state"] == YES for c in conds)
        out[verdict] = {"ok": ok, "text": NAMES[verdict][0 if ok else 1], "conditions": conds}
    return out


def text(got: dict) -> str:
    out = []
    for name, v in got.items():
        out.append(f"\n{name}: {v['text']}")
        for c in v["conditions"]:
            out += [f"  [{c['state']}] {c['condition']}", *(f"      {w}" for w in c["why"])]
    return "\n".join(out).strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--evidence", type=Path, default=EVIDENCE)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    doc = json.loads(a.evidence.read_text(encoding="utf-8"))
    got = judge(doc["rows"])
    print(f"{doc['version']} ({doc['commit'][:12]})\n" + text(got))
    if a.write:
        OUT.write_text(json.dumps({"version": doc["version"], "commit": doc["commit"], "verdicts": got}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
