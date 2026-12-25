"""성부 음원 분리와 다시 채보의 평가 (v0.7.5, 명세 6장). 규칙은 docs/eval_v075/rules.md에 먼저 적었다. 앱은 이 파일을 쓰지 않는다.

    python -m amp.devtools.voice_sep_eval dev   --jobs 3 --out 결과.json      채점기와 앱 연결을 볼 때
    python -m amp.devtools.voice_sep_eval final --jobs 3 --out 결과.json      코드·설정·채점기를 커밋한 뒤 한 번
    python -m amp.devtools.voice_sep_eval show 결과.json                      저장해 둔 결과를 표로

    A harmonic_v2     기본 방식
    B m0tet           기존 M0TET linear
    C vespa_f0        분리 모델이 안에서 쓴 PQ-STFT 채보기의 F0. 음표 규칙은 B와 같다
    D vespa_revoice   분리한 파형 → pYIN → 단일 보컬의 음표 검출 (앱의 '이 성부 다시 채보')
    E stem_revoice    정답 파형 → D와 같은 pYIN·음표 검출

- C와 D의 차이에는 피치를 찾는 방법이 바뀐 효과도 들어 있다. C는 D의 정답이 아니다. E − D가 분리하면서 잃은 몫이다
- 어느 열에도 정답 성부 수를 알려 주지 않는다. D는 앱이 '소리가 있다'고 본 슬롯만 채보한다. 정답과의 짝짓기는 채점할 때만 한다
- 가중치 폴더는 환경 변수로 알려 준다: SONATLAS_M0TET_DIR(B), SONATLAS_VESPA_TRANSCRIBER_DIR·SONATLAS_VESPA_HEAD_DIR(C·D). 없는 열은 '미실행'으로 남긴다. 내려받지 않는다
- 합성 자료다. 실제 노래의 음질이나 정확도로 쓰지 않는다
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from amp.devtools import harmony_link_eval as LE
from amp.devtools import harmony_track_eval as TE
from amp.devtools import voice_sep_cases as CS
from amp.devtools import voice_sep_score as SC
from amp.engine.harmony import analysis as HA

T_ENV, H_ENV, B_ENV = "SONATLAS_VESPA_TRANSCRIBER_DIR", "SONATLAS_VESPA_HEAD_DIR", "SONATLAS_M0TET_DIR"
COLUMNS = {"A": "harmonic_v2", "B": "m0tet", "C": "vespa_f0", "D": "vespa_revoice", "E": "stem_revoice"}
NEW = ("vespa_f0", "vespa_revoice", "stem_revoice")
KEEP = ("tp", "fp", "fn", "acc_n", "acc_d", "switches", "voices_ref", "voices_est", "n_ref", "n_est", "on_tp", "off_tp", "dur")


# --- 경로 ------------------------------------------------------------------------------------------


@dataclass
class Separated:
    """한 소리를 분리한 것. 앱이 저장하는 것과 같은 값이다."""

    waves: np.ndarray  # (5, L)
    result: HA.RegionResult  # 모델 내부 F0
    slots: list[dict]
    joints: list[int]  # 30초 이음매의 표본 번호
    seconds: float


@lru_cache(maxsize=1)
def network():
    from amp.engine.harmony import vespa as V
    from amp.engine.harmony import vespa_model as VM

    return VM.load(*V.require(os.environ.get(T_ENV, ""), os.environ.get(H_ENV, "")))


_KEPT: dict[str, Separated] = {}


def separate(y: np.ndarray, sr: int) -> Separated:
    """소리 전체를 분리한다. 앱의 작업 프로세스와 같은 함수를 이 프로세스에서 부른다. 바로 앞의 결과는 다시 쓴다 (C와 D가 같은 추론을 본다)."""
    from amp.engine.harmony import m0tet as M
    from amp.engine.harmony import separate as SP
    from amp.engine.harmony import vespa_model as VM

    y = np.ascontiguousarray(np.asarray(y, np.float32))
    key = f"{sr}:{hashlib.sha256(y.tobytes()).hexdigest()}"
    if key not in _KEPT:
        net = network()
        w = M.model_window(len(y), sr, 0.0, len(y) / sr)
        t0 = time.perf_counter()
        out = VM.separate(net, y[w.read_start:w.read_end], sr)
        cut, r, rec = SP.build(out, w, y, sr)
        _KEPT.clear()
        _KEPT[key] = Separated(cut, r, rec["slots"], [int(j["sample"]) for j in rec["joins"]], round(time.perf_counter() - t0, 3))
    return _KEPT[key]


def params():
    """앱의 기본 음표 설정."""
    from amp.engine.settings import AnalysisSettings

    return AnalysisSettings().note_params()


def revoice(waves, sr: int, names, end: float) -> HA.RegionResult:
    """파형마다 따로 채보해 한 결과로 모은다."""
    from amp.engine.harmony import revoice as RV

    voices = tuple(replace(RV.analyze(np.asarray(x, np.float32), sr, 0, params()), voice_id=n, name=n) for n, x in zip(names, waves))
    return HA.RegionResult(HA._new("r"), 0.0, end, 0, voices, (), HA.HarmonySettings(), {})


def analyze(column: str, y: np.ndarray, sr: int, stems=None, max_voices: int = 5) -> HA.RegionResult:
    """열 하나. 성부 수는 알려 주지 않는다. C·D·E가 아니면 harmony_combine의 열이다."""
    column = COLUMNS.get(column, column)
    end = len(y) / sr
    if column == "vespa_f0":
        return separate(y, sr).result
    if column == "vespa_revoice":
        s = separate(y, sr)
        on = [x["slot"] for x in s.slots if x["sounding"]]
        return revoice(s.waves[on], sr, [f"slot{i + 1}" for i in on], end)
    if column == "stem_revoice":
        if stems is None:
            raise ValueError("정답 파형이 없어 이 열을 낼 수 없습니다.")
        return revoice(stems, sr, [f"stem{i + 1}" for i in range(len(stems))], end)
    from amp.devtools import harmony_combine as X

    return X.analyze(column, y, sr, max_voices)


def ready(columns) -> tuple[list[str], dict[str, str]]:
    """(실행할 수 있는 열, {실행할 수 없는 열: 까닭})."""
    from amp.engine.harmony import m0tet as M
    from amp.engine.harmony import vespa as V

    skipped = {}
    for c in columns:
        try:
            if c.startswith("m0tet"):
                M.require(os.environ.get(B_ENV, ""))
            elif c in ("vespa_f0", "vespa_revoice"):
                V.require(os.environ.get(T_ENV, ""), os.environ.get(H_ENV, ""))
        except M.ModelError as e:
            skipped[c] = str(e)
    return [c for c in columns if c not in skipped], skipped


def version_of(column: str) -> dict:
    from amp.engine.harmony import revoice as RV
    from amp.engine.harmony import vespa as V

    return ({} if column == "stem_revoice" else {"vespa": V.versions()}) | ({} if column == "vespa_f0" else RV.params_key(params()))


# --- 채점 ------------------------------------------------------------------------------------------


def notes_of(r: HA.RegionResult, c) -> dict:
    """한 열의 개수. 세는 법은 v0.7.4.5의 두 채점기 그대로다."""
    s = TE.score(TE.as_out(r), c)
    T = max((len(x) for x in (*c.refs, *(v.f0_hz for v in r.voices))), default=0)
    ev = LE.score(c.refs, [v.f0_hz for v in r.voices], [], T)
    return {k: s[k] for k in KEEP} | {"win_n": s["win"]["cross"][0], "win_d": s["win"]["cross"][1], "pair_swaps": ev["truth"], "count_ok": int(s["voices_ref"] == s["voices_est"]), "cases": 1}


def sounds_of(c, sr: int) -> dict:
    s = separate(c.y, sr)
    row = SC.score(s.waves, c.stems if c.stems is not None else [], c.y, sr, s.joints)
    return row | {"flagged": sum(x["sounding"] for x in s.slots), "seconds": s.seconds}


def run_case(kind: str, split: str, variant: int, columns) -> dict:
    c = CS.make(kind, split, variant)
    out = {"case": c.name, "kind": kind, "voices": len(c.refs), "columns": {}, "seconds": {}}
    if "vespa_f0" in columns or "vespa_revoice" in columns:
        out["sound"] = sounds_of(c, CS.SR)
    for col in columns:
        t0 = time.perf_counter()
        out["columns"][col] = notes_of(analyze(col, c.y, CS.SR, c.stems, c.max_voices), c)
        out["seconds"][col] = round(time.perf_counter() - t0, 3)
    return out


# --- 표 --------------------------------------------------------------------------------------------


def _r(a, b):
    return a / b if b else float("nan")


# 이름, 값(합계 → 수), 소수 자리. 비율은 사례 평균이 아니라 개수를 모두 더해 나눈다
METRICS = (
    ("피치 F1", lambda s: _r(2 * s["tp"], 2 * s["tp"] + s["fp"] + s["fn"]), 3),
    ("성부 배정", lambda s: _r(s["acc_n"], s["acc_d"]), 3),
    ("교차 구간 배정", lambda s: _r(s["win_n"], s["win_d"]), 3),
    ("음표 시작 F1", lambda s: _r(2 * s["on_tp"], s["n_est"] + s["n_ref"]), 3),
    ("음표 시작·끝 F1", lambda s: _r(2 * s["off_tp"], s["n_est"] + s["n_ref"]), 3),
    ("성부 쌍 뒤바뀜", lambda s: s["pair_swaps"], 0),
    ("프레임 뒤바뀜", lambda s: s["switches"], 0),
    ("성부 수 맞음", lambda s: _r(s["count_ok"], s["cases"]), 3),
)
DIGEST = {"dev": "30be8a4bad8ad037", "final": "7544d4504c452eb4"}  # rules.md 4절
MIN_CASES = 5  # 값을 낼 수 있는 표본이 이보다 적으면 판정에 적는다
BETTER = {"성부 쌍 뒤바뀜": -1, "프레임 뒤바뀜": -1}


def total(rows: list[dict]) -> dict:
    return {k: sum(r[k] for r in rows) for k in rows[0]} if rows else {}


def cell(v: float, d: int) -> str:
    return "-" if v != v else f"{v:.{d}f}"


def compare(a: list[dict], b: list[dict], rounds: int = 2000) -> list[tuple]:
    """같은 표본의 b − a: (이름, 자리, 차이, 아래, 위, 오름, 같음, 내림). 표본(곡 또는 사례)을 다시 뽑아 95% 구간을 낸다."""
    rng = np.random.default_rng(0)
    keys = list(a[0])
    A, B = (np.array([[r[k] for k in keys] for r in x], float) for x in (a, b))
    draws = [rng.integers(0, len(a), len(a)) for _ in range(rounds)]
    out = []
    with np.errstate(invalid="ignore"):
        sums = [(dict(zip(keys, A[i].sum(0))), dict(zip(keys, B[i].sum(0)))) for i in draws]
    for name, f, d in METRICS:
        x, y = f(total(a)), f(total(b))
        if x != x or y != y:
            out.append((name, d, None, None, None, 0, 0, 0))
            continue
        lo, hi = np.nanpercentile([f(q) - f(p) for p, q in sums], [2.5, 97.5])
        each = [f(q) - f(p) for p, q in zip(a, b) if f(p) == f(p) and f(q) == f(q)]
        out.append((name, d, y - x, float(lo), float(hi), sum(e > 1e-9 for e in each), sum(abs(e) <= 1e-9 for e in each), sum(e < -1e-9 for e in each)))
    return out


def verdict(name: str, lo: float, hi: float, n: int, loss: bool = False) -> str:
    """loss: 정답 파형으로 잰 상한(E)과의 차이. 개선이 아니라 분리하면서 잃은 몫이다."""
    lo, hi = sorted((BETTER.get(name, 1) * lo, BETTER.get(name, 1) * hi))
    word = ("손실 확인" if loss else "나아짐") if lo > 0 else ("D가 더 높음" if loss else "나빠짐") if hi < 0 else "차이를 확인하지 못함"
    return word + (f" (사례 {n}개로 적음)" if n < MIN_CASES else "")


def column_table(rows: list[dict], columns, groups: list[tuple[str, list[dict]]]) -> str:
    head = "| 묶음 | 열 | " + " | ".join(m[0] for m in METRICS) + " |"
    lines = [head, "|" + "---|" * (len(METRICS) + 2)]
    letter = {v: k for k, v in COLUMNS.items()}
    for name, rs in groups:
        for c in columns:
            t = total([r["columns"][c] for r in rs])
            lines.append(f"| {name} | {letter.get(c, '')} {c} | " + " | ".join(cell(f(t), d) for _n, f, d in METRICS) + " |")
    return "\n".join(lines)


def groups_of(rows: list[dict]) -> list[tuple[str, list[dict]]]:
    return [("**전체**", rows)] + [(k, [r for r in rows if r["kind"] == k]) for k in dict.fromkeys(r["kind"] for r in rows)]


def report(doc: dict) -> str:
    rows, columns = doc["cases"], doc["columns"]
    out = [f"### 합성 자료 {doc['split']} · 사례 {len(rows)}개 · 성부 수 자동", ""]
    out += [f"- {c}: 미실행. {why}" for c, why in doc["skipped"].items()]
    if any("sound" in r for r in rows):
        groups = [(n, [r["sound"] for r in rs]) for n, rs in groups_of(rows)]
        out += ["", "#### 분리한 파형", "", SC.table(groups), ""]
        lo, hi = SC.interval([[r["sound"]] for r in rows if r["voices"]])
        out += [f"개선량의 95% 구간 (사례를 다시 뽑음): {lo:+.1f} ~ {hi:+.1f}dB", ""]
        sizes = sorted({r["voices"] for r in rows if r["voices"]})
        out += [SC.table([(f"정답 {n}성부", [r["sound"] for r in rows if r["voices"] == n]) for n in sizes]), ""]
        quiet = [r for r in rows if r["voices"] <= 1]
        out += ["가짜 성부 (독창·무음에서 앱이 '소리가 있다'고 본 슬롯 수): " + ", ".join(f"{r['case']} {r['sound']['flagged']}" for r in quiet), "",
                "표의 '초과'는 파형의 크기로 센 것이고, 앱의 '소리가 있는 슬롯'은 모델이 유성으로 본 시간으로 정한다. 무음처럼 모두 작은 소리에서는 두 값이 다르다.", ""]
    out += ["#### 채보", "", column_table(rows, columns, groups_of(rows)), ""]
    letter = {v: k for k, v in COLUMNS.items()}
    for a, b in (("harmonic_v2", "vespa_revoice"), ("m0tet", "vespa_revoice"), ("vespa_f0", "vespa_revoice"), ("vespa_revoice", "stem_revoice"), ("m0tet", "vespa_f0"), ("harmonic_v2", "vespa_f0")):
        if a in columns and b in columns:
            loss = b == "stem_revoice"
            out += [f"**{letter[b]} − {letter[a]}** ({b} − {a})" + (" — 정답 파형을 채보한 상한과의 차이. '성부 수 맞음'은 E가 정답 파형 수만큼 채보하므로 비교 대상이 아니다" if loss else ""), "", "| 지표 | 차이 | 95% 구간 | 오름/같음/내림 (사례) | 판정 |", "|---|---|---|---|---|"]
            for n, d, x, lo, hi, up, same, down in compare([r["columns"][a] for r in rows], [r["columns"][b] for r in rows]):
                out.append(f"| {n} | 산출 불가 | | | |" if x is None else f"| {n} | {x:+.{d}f} | {lo:+.{d}f} ~ {hi:+.{d}f} | {up}/{same}/{down} | {verdict(n, lo, hi, up + same + down, loss)} |")
            out.append("")
    return "\n".join(out)


def provenance(split: str, columns, digest: str) -> dict:
    """무엇으로 쟀는지: 코드 커밋, 자료 식별값, 채점기 파일의 해시, 가중치·라이브러리 버전."""
    from amp.devtools.harmony_real_eval import _commit
    from amp.engine.harmony import vespa as V
    from amp.engine.worker import _versions

    here = Path(__file__).parent
    sha = lambda p: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()  # noqa: E731
    return {"split": split, "commit": _commit(), "cases_digest": digest, "libraries": _versions(), "vespa": V.versions() if "vespa_f0" in columns or "vespa_revoice" in columns else None,
            "note_params": asdict(params()),
            "files_sha256": {n: sha(here / n) for n in ("voice_sep_score.py", "voice_sep_cases.py", "voice_sep_eval.py", "harmony_track_eval.py", "harmony_link_eval.py", "harmony_eval.py")}}


def main(argv=None) -> int:
    import argparse
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context

    p = argparse.ArgumentParser(description="성부 음원 분리와 다시 채보의 합성 평가")
    p.add_argument("split", choices=(*CS.SEED, "show"))
    p.add_argument("file", nargs="?", help="show일 때 읽을 결과")
    p.add_argument("--column", action="append", help="A~E 또는 열 이름. 기본은 모두")
    p.add_argument("--kind", action="append")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--out", help="결과(JSON). 도는 동안에는 끝난 사례를 같은 이름의 .part에 한 줄씩 쌓는다")
    ns = p.parse_args(argv)
    if ns.split == "show":
        print(report(json.loads(Path(ns.file).read_text(encoding="utf-8"))))
        return 0
    if ns.jobs > 1:
        os.environ["OMP_NUM_THREADS"] = "1"  # 프로세스마다 여러 스레드를 쓰면 서로 밀려 느려진다
    columns, skipped = ready([COLUMNS.get(c, c) for c in ns.column or COLUMNS])
    why = [f"{c}: {w}" for c, w in skipped.items()]
    if ns.split == "final":  # 한 번만 돌리는 자료다. 빠진 열, 일부 사례, 달라진 자료로 시작하지 않고 앞의 결과를 덮지 않는다
        why += ["--out이 필요합니다."] if not ns.out else ["결과 파일이 이미 있습니다."] if Path(ns.out).exists() else []
        why += ["final은 모든 사례를 함께 돌립니다."] if ns.kind else []
    digest = CS.digest(ns.split) if not why or ns.split != "final" else ""
    if ns.split == "final" and digest and digest != DIGEST["final"]:
        why.append(f"자료 식별값이 {digest}입니다.")
    if ns.split == "final" and why:
        print("final을 시작하지 않았습니다.", *why)
        return 2
    todo = sorted(CS.names(ns.split, ns.kind), key=lambda x: x[0] != "30초 경계")  # 긴 것부터
    with ProcessPoolExecutor(ns.jobs, mp_context=get_context("spawn")) as ex:
        got = {t: ex.submit(run_case, t[0], ns.split, t[1], columns) for t in todo}
        part = Path(ns.out + ".part") if ns.out else None
        if part:
            part.write_text("", encoding="utf-8")
        for f in as_completed(got.values()):
            if part:
                with open(part, "a", encoding="utf-8") as h:
                    h.write(json.dumps(f.result(), ensure_ascii=False) + "\n")
        rows = [got[t].result() for t in CS.names(ns.split, ns.kind)]
    doc = {**provenance(ns.split, columns, digest), "columns": columns, "skipped": skipped, "cases": rows}
    if part:
        part.unlink()
        Path(ns.out).write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    print(report(doc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
