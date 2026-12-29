"""저장하는 도중에 프로그램이 강제로 끝나면 프로젝트가 어떻게 남는가 (v0.8.5, T128).

    QT_QPA_PLATFORM=offscreen python docs/eval_v085/crash_save.py --trials 60

음소와 가사를 넣은 프로젝트를 만들고 복사본마다 앱을 띄운다. 앱은 세 음절의 시각과 메모의 번호를 함께 바꾸며 쉬지 않고 저장하고, 여기서 아무 때나 SIGKILL로 끝낸다.
그다음 앱의 코드로 다시 열어 본다. 온전하면 k번째나 k+1번째 저장의 값이 통째로 있어야 한다 (k는 끝났다고 알린 마지막 저장).
전원이 꺼지는 것이나 디스크의 쓰기 순서가 바뀌는 것은 흉내 내지 못한다."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
_s = importlib.util.spec_from_file_location("sonatlas_roundtrip85", HERE.with_name("roundtrip85.py"))
R85 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(R85)
O = R85.R.O


def opened(root: str, tmp: Path):
    app, w, said = O.B._window(tmp)
    O.B._open(app, w, root)
    h = w.harmony
    h.set_active(True)
    h.select_voice(h.current().voices[0].voice_id)
    return w, h, said


def free(h) -> list[str]:
    ly = h.doc.lyrics
    return [s.id for s in ly.text.syllables if ly.alignment.timing(s.id).aligned and s.id not in ly.guard.locks][:3]


def child(root: str, tmp: Path) -> None:
    from amp.lyrics import ops

    w, h, _said = opened(root, tmp)
    ids = free(h)
    was = {i: h.doc.lyrics.alignment.timing(i) for i in ids}
    k = 0
    print(f"READY {len(ids)}", flush=True)
    while True:
        k += 1
        h.doc.push_lyrics(ops.set_times(h.doc.lyrics, {i: (t.start, round(t.end - 0.0001 * (k % 200), 4)) for i, t in was.items()}), "시각")
        assert w.save()
        print(f"SAVED {k}", flush=True)


def look(root: str, tmp: Path) -> dict:
    w, h, said = opened(root, tmp)
    c = R85.content(h)
    ids = free(h)
    return {"voices": c["voices"], "ends": [h.doc.lyrics.alignment.timing(i).end for i in ids], "said": [x for x in said if x]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trials", type=int, default=60)
    ap.add_argument("--seed", type=int, default=85)
    ap.add_argument("--step")
    ap.add_argument("--root", default="")
    ap.add_argument("--tmp", default="")
    a = ap.parse_args()
    if a.step == "child":
        child(a.root, Path(a.tmp))
    if a.step == "look":
        print("RESULT " + json.dumps(look(a.root, Path(a.tmp)), ensure_ascii=False), flush=True)
        os._exit(0)
    rnd, got, bad, left, ks = random.Random(a.seed), Counter(), [], Counter(), []
    me = [sys.executable, str(HERE)]
    env = os.environ | {"PYTHONPATH": str(ROOT)}
    with tempfile.TemporaryDirectory(prefix="crash-save-") as d:
        O.__file__ = str(HERE.with_name("roundtrip85.py"))
        made = O.run(str(ROOT), "make", "", Path(d))["root"]

        def see(root, tmp):
            p = subprocess.run([*me, "--step", "look", "--root", root, "--tmp", str(tmp)], env=env, capture_output=True, text=True, timeout=120)
            line = next((x for x in p.stdout.splitlines() if x.startswith("RESULT ")), "")
            return json.loads(line[7:]) if line else None

        base = see(made, Path(d) / "t0")
        for n in range(a.trials):
            root, tmp = str(Path(d) / f"복사 {n}"), Path(d) / f"t{n + 1}"
            shutil.copytree(made, root)
            p = subprocess.Popen([*me, "--step", "child", "--root", root, "--tmp", str(tmp)], env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            while not p.stdout.readline().startswith("READY"):
                assert p.poll() is None, "앱이 뜨지 않음"
            time.sleep(rnd.uniform(0.02, 0.9))
            p.send_signal(signal.SIGKILL)
            rest = p.stdout.read()
            p.wait()
            k = max([int(x.split()[1]) for x in rest.splitlines() if x.startswith("SAVED ")], default=0)
            ks.append(k)
            half = [x.name for x in Path(root).rglob("*") if x.is_file() and (".tmp" in x.name or x.name.endswith("~"))]
            left[bool(half)] += 1
            y = see(root, tmp / "again")
            if y is None:
                bad.append(f"{n}: 다시 열리지 않음 (저장 {k})")
                continue
            want = [[round(e - 0.0001 * (q % 200), 4) if q else e for e in base["ends"]] for q in (k, k + 1)]
            which = next((i for i, x in enumerate(want) if [round(e, 4) for e in y["ends"]] == [round(e, 4) for e in x]), None)
            keep = lambda v: {q: v[q] for q in v if q != "times"}  # noqa: E731 - 시각은 위에서 따로 봤다
            same = [keep(v) for v in y["voices"]] == [keep(v) for v in base["voices"]]
            got[("k번째", "k+1번째")[which] if which is not None else "섞이거나 다름"] += 1
            if which is None or not same:
                bad.append(f"{n}: 저장 {k}, 끝 시각 {y['ends']}, 바란 값 {want}, 나머지 같음 {same}, 알림 {y['said'][:2]}")
            shutil.rmtree(root, ignore_errors=True)
            shutil.rmtree(tmp, ignore_errors=True)
    print(f"강제 종료 {a.trials}번. 다시 열림 {sum(got.values())}/{a.trials}. 남은 값: {dict(got)}. 임시 파일이 남은 때 {left[True]}번. 끝나기 전에 마친 저장 {min(ks)}~{max(ks)}번")
    print("\n".join(["어긋난 것:", *bad]) if bad else "어긋난 것 없음")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
