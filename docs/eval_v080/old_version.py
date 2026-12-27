"""0.7.5에서 만들고 다시 저장하지 않은 프로젝트를 구버전에서 저장할 때 음표가 사라지는 것을 복제본에서 재현하고, 원본 보존 사본과 '저장해서 옮기기'가 막는지 본다 (T89).

    git archive <커밋> amp tests | tar -x -C <폴더>          구버전은 설치 파일이 아니라 그 커밋의 코드다
    python docs/eval_v080/old_version.py --maker <0.7.5 폴더> --old 0.7.4=<폴더> … --old 0.7.4.5=<폴더>

소리·음표·가사는 손으로 만든 것이고 임시 폴더에서만 쓴다. 사용자 파일은 쓰지 않고 모델도 돌리지 않는다. 어긋난 것이 있으면 0이 아닌 값으로 끝난다."""

from __future__ import annotations

import argparse
import importlib.util
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
_s = importlib.util.spec_from_file_location("roundtrip_v0751", ROOT / "docs/eval_v0751/roundtrip.py")
R = importlib.util.module_from_spec(_s)
_s.loader.exec_module(R)

from amp.project import keep_copy as KC  # noqa: E402


def one(maker: str, version: str, old: str, tmp: Path) -> tuple[list[list], list[str]]:
    bad: list[str] = []
    ok = lambda name, good, why="": bad.append(f"{version}: {name} {why}") if not good else None  # noqa: E731
    a = R.run(maker, "make", "", tmp)
    base = a["content"]
    (tmp / "보관").mkdir()
    kept = KC.make(a["root"], tmp / "보관", "원본 보존 사본")
    rows = []
    for m in ("protect", "replace"):
        p = R.copy(a["root"], tmp, f"hurt_{m}")
        x = R.run(old, "apply", p, tmp, f"{R.TAKE}:{m}")
        hurt = sum(map(len, R.lost(base, x["content"])[1:]))
        ok(f"{m}: 유실 재현", hurt > 0)
        ok(f"{m}: 구버전이 저장한 뒤 사본", KC.check(kept.folder) == [])
        q = R.copy(str(kept.folder), tmp, f"kept_{m}")
        back = R.run(str(ROOT), "look", q, tmp)["content"]
        ok(f"{m}: 사본을 이 버전에서 열었을 때", back["voices"] == base["voices"], str(R.lost(base, back)))
        R.run(str(ROOT), "resave", q, tmp)
        y = R.run(old, "apply", q, tmp, f"{R.TAKE}:{m}")
        after = sum(map(len, R.lost(base, y["content"])))
        ok(f"{m}: 저장해 옮긴 뒤 구버전", not y["found"] and after == 0, f"{y['found']} {after}")
        rows.append([version, R.MODE_NAME[m], R.counts(base), R.counts(x["content"]), hurt, "그대로" if back["voices"] == base["voices"] else "다름", R.counts(y["content"]), after])
    return rows, bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maker", required=True)
    ap.add_argument("--old", action="append", required=True, metavar="버전=폴더")
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()

    def go(x: str):
        v, d = x.split("=", 1)
        with tempfile.TemporaryDirectory(prefix="old-version-") as t:
            return one(str(Path(a.maker).resolve()), v, str(Path(d).resolve()), Path(t))

    with ThreadPoolExecutor(a.jobs) as ex:
        got = list(ex.map(go, a.old))
    print("| 구버전 | 반영 방식 | 0.7.5가 만든 음표 | 구버전이 저장한 뒤 | 다른 성부에서 사라진 음표 | 보존 사본을 이 버전에서 열면 | 이 버전에서 한 번 저장하고 구버전에서 저장한 뒤 | 사라진 음표 |\n|---|---|---|---|---|---|---|---|")
    for rows, _b in got:
        for r in rows:
            print("| " + " | ".join(map(str, r)) + " |")
    bad = [b for _r, bs in got for b in bs]
    print("\n어긋난 것: " + ("없음" if not bad else "\n" + "\n".join(bad)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
