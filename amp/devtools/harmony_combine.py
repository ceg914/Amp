"""M0TET 결과에 규칙을 하나씩 더해 보는 실험 (v0.7.4.5, 명세 4장). 평가 도구에서만 쓴다. 앱의 분석 방식 목록에는 없다.

    A harmonic_v2                기본 방식
    B harmonic_v3                v2 + 만남에서 두 경로를 견줘 잇기 (paths.py)
    C m0tet                      M0TET 원본
    D m0tet+octave               C + 옥타브 후처리
    E m0tet+paths                C의 피치 후보에 B의 연결 규칙만
    F m0tet+paths+octave         E + 같은 옥타브 후처리

- C와 E, C와 D, E와 F는 요소 하나만 다르다. 모델은 한 번만 실행하고, 후처리는 언제나 C의 결과를 받아 새 결과를 만든다 (받은 결과와 raw는 바꾸지 않는다)
- 규칙의 점수와 M0TET의 유성 확률을 더하거나 평균 내지 않는다. 유성 확률은 후처리한 결과에도 그대로 남는다
- M0TET의 음색 벡터는 슬롯마다 구간 전체를 평균한 값 하나뿐이라 만남 앞뒤를 견주는 데 쓸 수 없다. 쓰지 않는다
- 가중치는 비상업 조건(CC BY-NC 4.0)이고 저장소에 없다. 폴더는 SONATLAS_M0TET_DIR로 알려 준다. 없으면 C~F만 실행할 수 없다

옥타브 후처리가 보는 것
harmony_track_eval의 '옥타브 오탐'은 '두 추정 성부가 한 옥타브(또는 두 옥타브) 벌어진 프레임' 가운데 '위 성부가 어느 정답과도 50센트 안에 있지 않은 프레임'의 비율이다. M0TET에서 그런 프레임은
옥타브 위의 음을 지어낸 것이라기보다, 위 성부가 200~400센트 떨어진 제 음 대신 아래 성부의 2배음에 붙은 자리였다 (개발 자료). 한 옥타브라는 사실은 진짜 옥타브 화음에서도 같으므로 근거가 못 된다.
아래 셋이 모두 맞을 때만 그 구간에서 위 성부를 무성으로 바꾼다. 다른 음을 대신 채우지 않는다.
1. 위 성부가 아래 성부의 떨림까지 그대로 따라간다 (간격의 흔들림 STICK_CENTS 이하. 두 사람이 부르면 저마다 떨린다)
2. 짝수 배음이 이웃한 홀수 배음보다 뚜렷이 크지 않다 (EVEN_DB 이하. 위에 사람이 있으면 짝수 배음에 그 소리가 얹힌다)
3. 그 구간에 뛰어서 들어왔다 (JUMP_CENTS 이상, 또는 쉬다가 들어옴)
한계: 모음의 포먼트가 2·4·6배음을 키우는 높이에서는 혼자 부르는 소리도 2번을 통과하지 못해 오탐이 그대로 남는다 (합성 '아' 소리로 F3·G3·G4). 진짜 옥타브를 지우는 쪽보다 낫다고 보고 넓히지 않았다.
문턱은 개발용 합성 자료(harmony_track_eval dev 41개, harmony_link_eval dev 45개)에서 정했다.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from dataclasses import replace

import numpy as np

from amp.engine.harmony import analysis as HA
from amp.engine.harmony import m0tet as M
from amp.engine.harmony import paths as PA
from amp.engine.harmony import tracking as TR

VERSION = "1"
COLUMNS = {"A": "harmonic_v2", "B": "harmonic_v3", "C": "m0tet", "D": "m0tet+octave", "E": "m0tet+paths", "F": "m0tet+paths+octave"}
LETTER = {v: k for k, v in COLUMNS.items()}
FR = 100
OCTAVE_CENTS, MIN_RUN = 50.0, 5
STICK_CENTS, EVEN_DB, JUMP_CENTS = 6.0, 2.0, 60.0
SETTINGS = {"octave_cents": OCTAVE_CENTS, "min_run": MIN_RUN, "stick_cents": STICK_CENTS, "even_db": EVEN_DB, "jump_cents": JUMP_CENTS}


def even_rise(y16: np.ndarray, frames: np.ndarray, f0: np.ndarray, n: int = 2048, pad: int = 8192) -> float:
    """아래 성부 f0의 2·4·6배음이 양옆 홀수 배음의 평균보다 얼마나 큰가 (dB, 프레임 평균)."""
    rows = []
    for t in frames:
        a = int(t * 160 - n // 2)
        x = np.zeros(n)
        s, e = max(0, a), min(len(y16), a + n)
        if e > s:
            x[s - a:e - a] = y16[s:e]
        X = np.abs(np.fft.rfft(x * np.hanning(n), pad))
        h = [int(k * f0[t] * pad / 16000) for k in range(1, 8)]
        rows.append([20 * np.log10(X[max(0, b - 6):b + 7].max() + 1e-6) if b + 7 < len(X) else np.nan for b in h])
    p = np.nanmean(np.array(rows), axis=0)
    return float(np.nanmean([p[k] - (p[k - 1] + p[k + 1]) / 2 for k in (1, 3, 5)]))


def phantom_octaves(F: np.ndarray, y16: np.ndarray) -> list[dict]:
    """위 성부가 아래 성부의 2배음에 붙은 구간: [{voice, under, start, end, stick, even}] (프레임)."""
    C = TR._cents(np.asarray(F, dtype=np.float64))
    out = []
    for j in range(len(C)):
        for q in range(len(C)):
            if j == q:
                continue
            with np.errstate(invalid="ignore"):
                d = C[j] - C[q] - 1200
                on = np.abs(d) <= OCTAVE_CENTS
            for s, e in TR._runs(on):
                if e - s < MIN_RUN:
                    continue
                stick = float(np.std(d[s:e]))
                came = s == 0 or not np.isfinite(C[j][s - 1]) or abs(C[j][s] - C[j][s - 1]) >= JUMP_CENTS
                if stick > STICK_CENTS or not came:
                    continue
                even = even_rise(y16, np.linspace(s, e - 1, min(8, e - s)).astype(int), np.asarray(F[q]))
                if even <= EVEN_DB:
                    out.append({"voice": j, "under": q, "start": int(s), "end": int(e), "stick": round(stick, 2), "even": round(even, 2)})
    return out


def rebuild(result: HA.RegionResult, F: np.ndarray, P: np.ndarray, items: list[dict], meta: dict) -> HA.RegionResult:
    """성부 피치를 바꾼 새 결과. 음표는 M0TET 결과를 만들 때와 같은 함수·설정으로 다시 만든다. 성부 번호·id와 원시 출력은 그대로 물려받는다."""
    g0, n = result.start_frame, result.frames
    voices = []
    for v, f, p in zip(result.voices, F, P, strict=True):
        f, p = np.asarray(f, dtype=np.float64), np.where(np.isfinite(f), p, 0.0)
        pairs = HA.clip_notes(HA.voice_notes(f, p, np.zeros(n, np.uint8), [], np.zeros(n), g0, result.settings), result.start, result.end, g0 / FR, (g0 + n - 1) / FR)
        voices.append(replace(v, f0_hz=f.astype(np.float32), confidence=p.astype(np.float32), notes=tuple(x[0] for x in pairs),
                              info={x[0].id: replace(x[1], score_kind=HA.VOICING_SCORE) for x in pairs}))
    kept = [i for i in result.items if i["kind"] != "count_change"]
    new = sorted([*kept, *items, *HA._count_changes(np.array([v.f0_hz for v in voices]).reshape(len(voices), n), g0)], key=lambda i: (i["start"], i["kind"]))
    return replace(result, result_id=HA._new("r"), voices=tuple(voices), items=tuple(new), meta={**result.meta, "combine": meta}, links=None)


def origin(column: str) -> dict:
    """이 결과가 어디서 왔고 무엇을 더했는가."""
    if column not in LETTER:
        raise ValueError(f"모르는 열: {column}")
    base, *steps = column.split("+")
    out = {"version": VERSION, "column": LETTER[column], "source": base, "steps": steps}
    if base == "m0tet":
        out |= {"weights": M.WEIGHTS_SHA256[:16], "code": M.CODE_COMMIT[:12], "weights_license": "CC BY-NC 4.0"}
    if "paths" in steps:
        out["paths"] = PA.VERSION
    if "octave" in steps:
        out["octave"] = dict(SETTINGS)
    return out


def apply(result: HA.RegionResult, column: str, y16: np.ndarray) -> HA.RegionResult:
    """C의 결과에 column의 단계를 순서대로 더한다. 단계가 없으면 받은 결과 그대로다."""
    info = origin(column)
    if not info["steps"] or not result.voices:
        return result
    F = np.array([v.f0_hz for v in result.voices], dtype=np.float64)
    P = np.array([v.confidence for v in result.voices], dtype=np.float64)
    items: list[dict] = []
    if "paths" in info["steps"] and len(F) > 1:
        tr = TR.Tracked(F, P, np.zeros(F.shape, np.uint8), [], [], {})
        events = PA.compare(tr, y16)
        tr, line = PA.apply(tr, events)
        F, P = tr.f0_hz, tr.confidence
        items = PA.items(events, line, {i: v.voice_id for i, v in enumerate(result.voices)}, 0, F.shape[1], result.start_frame, FR)
        info["swapped"] = sum(e.swap for e in events)
    if "octave" in info["steps"]:
        F = F.copy()
        gone = phantom_octaves(F, y16)
        for x in gone:
            F[x["voice"], x["start"]:x["end"]] = np.nan
        info["octave_removed"] = gone
    return rebuild(result, F, P, items, info)


_KEPT: OrderedDict[tuple, HA.RegionResult] = OrderedDict()  # 같은 소리에서 C를 다시 추론하지 않게. 후처리한 결과는 넣지 않는다


def analyze(column: str, y: np.ndarray, sr: int, max_voices: int = 5, expected: int | None = None) -> HA.RegionResult:
    """소리 전체를 column으로 분석한다. A·B는 M0TET 없이 실행된다."""
    from amp.devtools.m0tet_local import analyze_array

    column = COLUMNS.get(column, column)
    base = origin(column)["source"]
    settings = HA.HarmonySettings(backend=base, max_voices=max_voices, expected_voices=expected)
    if base != "m0tet":
        return analyze_array(y, sr, settings)
    from amp.engine.dsp.pitch import to_pitch_sr

    key = (hashlib.sha256(np.ascontiguousarray(y).tobytes()).hexdigest(), sr, max_voices, expected)
    if key not in _KEPT:
        _KEPT[key] = analyze_array(y, sr, settings)
        while len(_KEPT) > 2:
            _KEPT.popitem(last=False)
    r = _KEPT[key]
    return apply(r, column, to_pitch_sr(np.asarray(y[int(round(r.start_frame * sr / FR)):], dtype=np.float32), sr))


# --- A~F 비교표 -------------------------------------------------------------------------------

def _r(a: float, b: float) -> float:
    return a / b if b else float("nan")


# 이름, 값(합계 dict → 수), 소수 자리. 비율은 사례 평균이 아니라 개수를 모두 더해 나눈다
METRICS = (
    ("피치 F1", lambda s: _r(2 * s["tp"], 2 * s["tp"] + s["fp"] + s["fn"]), 3),
    ("음표 시작·끝 F1", lambda s: _r(2 * s["off_tp"], s["n_est"] + s["n_ref"]), 3),
    ("성부 배정", lambda s: _r(s["acc_n"], s["acc_d"]), 3),
    ("성부 쌍 뒤바뀜", lambda s: s["truth"], 0),
    ("프레임 뒤바뀜", lambda s: s["switches"], 0),
    ("옥타브 오탐", lambda s: _r(s["oct_fp"], s["oct_est"]), 3),
    ("오탐 프레임", lambda s: s["oct_fp"], 0),
    ("옥타브 누락", lambda s: _r(s["oct_miss"], s["oct_ref"]), 3),
    ("누락 프레임", lambda s: s["oct_miss"], 0),
    ("교차 구간 배정", lambda s: _r(s["win_n"], s["win_d"]), 3),
)
F1_KEPT = 0.005  # F1의 95% 구간 아래끝이 −0.005 이상이면 '유지'

STEPS = (("A", "B"), ("A", "C"), ("C", "D"), ("C", "E"), ("E", "F"))  # 요소 하나씩


def _sum(rows: list[dict]) -> dict:
    out: dict = {}
    for r in rows:
        for k, v in r.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out[k] = out.get(k, 0) + v
    return out


def _judge(b: str, x: dict) -> list[str]:
    """미리 적은 기준(docs/eval_v0745/rules.md)으로 단계 하나를 판정한다. x: 지표 → (차이, 아래끝, 위끝)."""
    kept = lambda k: "유지" if x[k][1] >= -F1_KEPT else "떨어짐" if x[k][2] < -F1_KEPT else "유지한다고 말할 수 없음"  # noqa: E731
    f1 = {k: kept(k) for k in ("피치 F1", "음표 시작·끝 F1")}
    if b in "DF":
        less = x["옥타브 오탐"][2] < 0
        lost = x["누락 프레임"][0]
        ok = less and lost <= 0 and set(f1.values()) == {"유지"}
        return [f"옥타브 오탐 {'감소' if less else '감소를 확인하지 못함'}", f"정답 옥타브 {'희생 없음' if lost <= 0 else f'{lost:.0f}프레임을 더 놓침'}", *(f"{k} {v}" for k, v in f1.items()),
                f"**{'채택 가능' if ok else '채택하지 않음'}**"]
    if b in "BE":
        up, less = x["교차 구간 배정"][1] > 0, x["성부 쌍 뒤바뀜"][2] < 0
        return [f"교차 구간 배정 {'상승' if up else '상승을 확인하지 못함'}", f"성부 쌍 뒤바뀜 {'감소' if less else '감소를 확인하지 못함'}", *(f"{k} {v}" for k, v in f1.items())]
    return []


def compare(rows: list[dict], rounds: int = 2000) -> str:
    """열마다 한 줄, 그 아래 요소 하나씩의 차이와 사례를 다시 뽑은 95% 구간. rows: {"case", "column", METRICS가 쓰는 개수}."""
    by: dict[str, dict] = {}
    for r in rows:
        by.setdefault(LETTER[r["column"]], {})[r["case"]] = r
    show = lambda v, d: "산출 불가" if v != v else f"{v:.{d}f}"  # noqa: E731
    lines = ["| 열 | 방식 | 사례 | " + " | ".join(m[0] for m in METRICS) + " |", "|" + "---|" * (len(METRICS) + 3)]
    for k in sorted(by):
        s = _sum(list(by[k].values()))
        lines.append(f"| {k} | {COLUMNS[k]} | {len(by[k])} | " + " | ".join(show(f(s), d) for _n, f, d in METRICS) + " |")
    lines += ["", "| 차이 | " + " | ".join(m[0] for m in METRICS) + " |", "|" + "---|" * (len(METRICS) + 1)]
    rng, said = np.random.default_rng(0), []
    for a, b in STEPS:
        if a not in by or b not in by:
            continue
        names = [n for n in by[a] if n in by[b]]
        draws = [rng.integers(0, len(names), len(names)) for _ in range(rounds)]
        cells, got = [], {}
        A, B = [by[a][n] for n in names], [by[b][n] for n in names]
        for name, f, d in METRICS:
            keys = sorted({k for r in A for k in r if isinstance(r[k], (int, float)) and not isinstance(r[k], bool)})
            Ma, Mb = (np.array([[r[k] for k in keys] for r in X], dtype=float) for X in (A, B))
            value = lambda M: f(dict(zip(keys, M.sum(axis=0), strict=True)))  # noqa: B023, E731
            boot = np.array([value(Mb[i]) - value(Ma[i]) for i in draws])
            lo, hi = np.nanpercentile(boot, [2.5, 97.5]) if np.isfinite(boot).any() else (np.nan, np.nan)
            got[name] = (value(Mb) - value(Ma), lo, hi)
            cells.append(f"{got[name][0]:+.{d}f} ({lo:+.{d}f} ~ {hi:+.{d}f})")
        lines.append(f"| {b}−{a} | " + " | ".join(cells) + " |")
        if _judge(b, got):
            said.append(f"- {b}−{a}: " + ", ".join(_judge(b, got)))
    return "\n".join([*lines, "", *said])


def provenance(columns: list[str]) -> dict:
    """결과 파일에 함께 적을 것: 코드 커밋, 열마다 출처·후처리 버전·설정·가중치, 분석 코드 버전."""
    from amp.devtools.harmony_real_eval import _commit
    from amp.engine.harmony import links as LK
    from amp.engine.harmony.run import versions

    return {"commit": _commit(), "columns": [origin(c) for c in columns], "versions": {c: versions(origin(c)["source"]) for c in columns}, "links": LK.VERSION}
