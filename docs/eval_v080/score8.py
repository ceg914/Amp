"""v0.8.0 채점: evaluate.py run의 결과를 줄·조각 단위로 세고 표로 낸다. 모델을 부르지 않는다. 규칙은 rules.md.

    python docs/eval_v080/score8.py <작업> --split dev [--tag _x] [--out <파일.json>]
    python docs/eval_v080/score8.py compare <A.json> <B.json>          같은 줄끼리 짝지은 되뽑기 (1만 번)

v0.7.6의 score.py가 내는 표(음표 연결, 멜리스마, 재발음)는 --old로 함께 낸다. 여기서는 빠졌던 것을 더한다:
삽입·삭제·치환, 처음에 고르지 않은 맞는 줄, 누락률, 정렬 P95, 위험 경고의 탐지율·오경보율·길이. 가사와 인식한 글자는 파일에 적지 않는다."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE), str(HERE.parent / "eval_v076")]

EDGE, RIGHT = 0.3, 0.30
LIMITS = (0.1, 0.25, 0.5, 1.0)
WHOLE = 0.6
MAIN = {"en": "WER 정규화", "ja": "CER 읽기", "ko": "CER 정규화"}
DOUBT_S = 1.0  # 주석의 빈틈에서 이만큼 넘게 노래가 들리고 빈틈의 절반이 넘으면 그 조각의 시각 주석을 의심한다


def _load(work: Path, split: str, tag: str, old: bool):
    import cases8

    sys.modules["cases"] = cases8
    import evaluate as E

    if old:  # v0.7.6의 자료(회귀)
        sys.modules["cases"] = cases8.OLD
        C = cases8.OLD
    else:
        C = cases8
        if (work / split / "scenes.json").exists():
            C.SCENES[split] = [(x["name"], None, None) for x in json.loads((work / split / "scenes.json").read_text(encoding="utf-8"))]
    for k in range(len(C.SCENES[split])):
        d = work / split / f"{k:02d}"
        f = d / f"result{tag}.json"
        if f.exists():
            yield k, C.SCENES[split][k][0], pickle.loads((d / "voices.pkl").read_bytes()), json.loads(f.read_text(encoding="utf-8")), C
    del E


def doubt(v, sr: int) -> tuple[float, float]:
    """주석이 부르지 않는다고 한 0.3초 넘는 빈틈의 길이와, 그 안에서 크게 울리는 유성음의 길이 (초). 정렬 결과는 보지 않는다."""
    from amp.engine.harmony import phone_timing as PT

    x = PT.to16(v.wave, sr)
    ac, db = PT.voicing(x, 0, len(x) // PT.HOP)
    at = sorted((s.start, s.end) for s in v.sounds)
    ring = gap = 0.0
    for (_a, b), (c, _d) in zip(at, at[1:]):
        if c - b > 0.3:
            q = slice(int((b + 0.05) * PT.SR / PT.HOP), int((c - 0.05) * PT.SR / PT.HOP))
            n = c - b - 0.1
            gap, ring = gap + n, ring + n * float(((ac[q] > 0.85) & (db[q] > -35)).mean())
    return round(gap, 2), round(ring, 2)


def _marks(d: Path) -> dict:
    """등록 도구가 적은 정답의 표시 (register.py). 없으면 빈 것."""
    f = d / "marks.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"texture": "", "voices": {}}


def _said(C, split: str, work: Path) -> dict[str, str]:
    f = work / split / "said.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    return {t: "".join(p[1] for p in parts) for rows in C.LINES.get(split, {}).values() for _l, t, parts in rows}


def _reading(text: str) -> str:
    from amp.lyrics import ops
    from amp.lyrics import pronunciation as PR

    t = ops.make_text(text, "ja") if text else None
    pr = PR.generate(t) if t is not None else {}
    return "".join(pr[s.id].text or "" for s in t.syllables) if t is not None else ""


def as_076(asr):
    """같은 초안에 v0.7.6의 규칙을 적용한다: 낮은 정렬 점수와 자막 문구는 언제나 뺐고, 깨진 글자의 까닭은 없었다."""
    from dataclasses import replace

    from amp.engine.harmony import line_check as LC
    from amp.engine.harmony import voice_evidence as VE

    return replace(asr, reasons=tuple({**r, "level": VE.HOLD} if r["kind"] in (LC.WEAK, LC.PHRASE) else r for r in asr.reasons if r["kind"] != LC.BROKEN))


def score(work: Path, split: str, tag: str = "", old: bool = False, rule076: bool = False) -> dict:
    from amp.devtools import voice_lyrics_scores as S
    from amp.engine.harmony import align_risk as AR
    from amp.engine.harmony import lyric_plan as LP
    from amp.engine.harmony import voice_lyrics as VLY
    from amp.lyrics import draft as DR
    from amp.lyrics import pronunciation as PR
    from evaluate import region_of
    from score import near, words_of

    PR.enable_kanji()
    lines, sounds, empty, drafts, secs, voices = [], [], [], [], [], []
    unsure = {"lines": 0, "sounds": 0}
    for k, name, vs, res, C in _load(work, split, tag, old):
        said_of, marked, end = _said(C, split, work), _marks(work / split / f"{k:02d}"), len(vs[0].wave) / C.SR
        region = region_of(vs, end)
        for key, got in res["drafts"].items():
            way, i = ("V" if split[0] == "v" else "B" if split.startswith("real") and key[0] == "T" else key[0]), int(key[1:])
            v = vs[i]
            mark = marked["voices"].get(str(i)) or {"lines": {}, "sounds": {}}
            asr = as_076(DR.from_dict(got["asr"])) if rule076 else DR.from_dict(got["asr"])
            plan, ws = LP.make(asr, region), words_of(asr)
            rows: dict[int, list] = defaultdict(list)
            loose = [0, 0]
            for t, a, b, ln in ws:
                q, gap = near(v.lines, (a + b) / 2) if v.lines else (None, 1e9)
                on = ln in plan.defaults
                if q is not None:
                    rows[q].append((t.strip(), on))
                if gap > EDGE:
                    loose[0] += 1
                    loose[1] += on
            quiet = end - sum(min(end, b + EDGE) - max(0.0, x - EDGE) for _l, _t, x, b in v.lines)
            kinds = {"hum": "허밍", "ah": "모음 코러스", "breath": "숨소리"}
            empty.append({"way": way, "scene": k, "voice": i, "what": "가사 성부의 쉼" if v.lines else kinds.get(v.empty[0][0], "쉼"), "words": loose[0], "default": loose[1], "seconds": round(quiet, 2)})
            for q, (lang, text, _a, _b) in enumerate(v.lines):
                if "불확실" in mark["lines"].get(str(q), ()):
                    unsure["lines"] += 1
                    continue
                sep = "" if lang == "ja" else " "
                row = {"way": way, "scene": k, "voice": i, "line": q, "lang": lang}
                for part, hyp in (("all", sep.join(t for t, _on in rows[q])), ("default", sep.join(t for t, on in rows[q] if on))):
                    sr = said_of.get(text) or (_reading(text) if lang == "ja" else "")
                    for m, r in S.text_rates(lang, text, hyp, sr, _reading(hyp) if lang == "ja" else "").items():
                        row.setdefault(part, {})[m] = [r.sub, r.gone, r.extra, r.total]
                r = row["all"][MAIN[lang]]
                row["cer"] = round(sum(r[:3]) / max(1, r[3]), 3)
                lines.append(row)
            if len(langs := {x[0] for x in v.lines}) == 1 and not any("불확실" in x for x in mark["lines"].values()):  # 성부 전체를 이어 견준다. 시각을 쓰지 않으므로 구절 시각만 내는 모델에도 공평하다
                lang, m = *langs, MAIN[next(iter(langs))]
                sep = "" if lang == "ja" else " "
                sr = "".join(said_of.get(t) or _reading(t) for _l, t, _a, _b in v.lines) if lang == "ja" else ""
                row = {"way": way, "scene": k, "voice": i, "lang": lang}
                for part, hyp in (("all", sep.join(t.strip() for t, *_r in ws)), ("default", sep.join(t.strip() for t, _a, _b, ln in ws if ln in plan.defaults))):
                    r = S.text_rates(lang, sep.join(x[1] for x in v.lines), hyp, sr, _reading(hyp) if lang == "ja" else "")[m]
                    row[part] = [r.sub, r.gone, r.extra, r.total]
                voices.append(row)
            for ln in asr.lyrics.text.lines:  # 초안의 줄마다: 맞는가, 처음에 골랐는가
                its = [x for x in asr.items if x["word_id"] in {w.id for w in ln.words}]
                if not its:
                    continue
                a, b = its[0]["line_start"], its[0]["line_end"]
                if any("불확실" in mark["lines"].get(str(n), ()) and min(y, b) > max(x, a) for n, (_l, _t, x, y) in enumerate(v.lines)):
                    continue
                over = [(l, t) for l, t, x, y in v.lines if min(y, b) - max(x, a) > 0.3 * min(y - x, b - a)]
                cer = None
                if over:
                    lang = over[0][0]
                    ref = (" " if lang == "en" else "").join(t for _l, t in over)
                    if lang == "en":
                        R, H = S.words(ref), S.words(ln.text)
                    elif lang == "ja":
                        R, H = S.kana("".join(said_of.get(t) or _reading(t) for _l, t in over)), S.kana(_reading(ln.text))
                    else:
                        R, H = S.norm(ref), S.norm(ln.text)
                    cer = round(sum(S.edits(R, H)) / max(1, len(R)), 3)
                drafts.append({"way": way, "scene": k, "voice": i, "cer": cer, "default": ln.id in plan.defaults,
                               "why": sorted({r["kind"] for r in asr.reasons if r["level"] == "hold" and r.get("text") and min(b, r["end"]) - max(a, r["start"]) > 0.5 * min(b - a, r["end"] - r["start"])})})
            secs.append([way, got["asr_s"], got.get("align_s", 0.0), end])
            if "align" not in got:
                continue
            al = DR.from_dict(got["align"])
            st, sy = al.lyrics, list(al.lyrics.text.syllables)
            groups = S.pieces([s.text for s in v.sounds], [s.text for s in sy])
            ways = [way]
            if way == "V":  # 주석을 믿기 어려운 조각을 뺀 표를 하나 더 낸다. 전체 표도 그대로 둔다
                gap, ring = doubt(v, C.SR)
                if ring >= DOUBT_S and ring >= 0.5 * gap:
                    unsure.setdefault("doubted", []).append(k)
                else:
                    ways.append("V주석확인")
            warn = [(r["start"], r["end"]) for r in al.reasons if r["kind"] == AR.RISK]
            sung = sum(b - a for _l, _t, a, b in v.lines)
            length = _length(warn, [(a, b) for _l, _t, a, b in v.lines])
            for q, (s, g) in enumerate(zip(v.sounds, groups)):
                m = mark["sounds"].get(str(q), [])
                if "불확실" in m:
                    unsure["sounds"] += 1
                    continue
                ts = [st.alignment.timing(sy[x].id) for x in g]
                ok = [t for t in ts if t.aligned]
                row = {"way": way, "scene": k, "voice": i, "q": q, "lang": v.lines[s.line][0], "start": float(ok[0].start - s.start) if ok else None, "end": float(ok[-1].end - (s.voiced_end if mark["sounds"] or marked["voices"] else s.end)) if ok and "끝불확실" not in m else None}
                if marked["voices"]:
                    row |= {"texture": marked["texture"], "marks": [x for x in m if x != "끝불확실"]}
                if ok:  # 잘못 놓은 시각이 경고 안에 있는가. 사용자가 보는 것은 놓인 자리다
                    row["warned"] = any(a - 1e-6 <= ok[0].start <= b + 1e-6 for a, b in warn)
                sounds += [row | {"way": w} for w in ways]
            sounds += [{"way": w, "scene": k, "voice": i, "q": None, "sung": round(sung, 2), "warn_s": round(length, 2)} for w in ways]
    del VLY
    return {"split": split, "tag": tag, "lines": lines, "sounds": sounds, "empty": empty, "drafts": drafts, "secs": secs, "voices": voices, "uncertain": unsure}


def _length(spans, inside) -> float:
    """겹친 구간을 합친 길이 (가사가 있는 시간 안에서만)."""
    m = 0.0
    for a, b in inside:
        cut = sorted((max(a, x), min(b, y)) for x, y in spans if min(b, y) > max(a, x))
        at = a
        for x, y in cut:
            x = max(x, at)
            if y > x:
                m, at = m + y - x, y
    return m


def table(head, rows) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join("" if x is None else str(x) for x in r) + " |" for r in rows)])


def pct(a, b) -> str:
    return f"{100 * a / b:.1f}% ({a}/{b})" if b else "해당 없음"


def summary(o: dict) -> dict:
    """표에 쓰는 수. 분자와 분모를 함께 둔다."""
    out: dict = {"text": {}, "empty": {}, "drafts": {}, "time": {}, "warn": {}}
    keys = sorted({(r["way"], r["lang"]) for r in o["lines"]})
    for way, lang in keys:
        rs = [r for r in o["lines"] if (r["way"], r["lang"]) == (way, lang)]
        for m in rs[0]["all"]:
            s, d = np.sum([r["all"][m] for r in rs], 0).tolist(), np.sum([r["default"][m] for r in rs], 0).tolist()
            out["text"][f"{way} · {lang} · {m}"] = {"sub": s[0], "del": s[1], "ins": s[2], "total": s[3], "errors": sum(s[:3]), "errors_default": sum(d[:3])}
        out["text"][f"{way} · {lang} · 줄"] = {"lines": len(rs), "missed": sum(r["cer"] > RIGHT for r in rs)}
    for way, lang in sorted({(r["way"], r["lang"]) for r in o.get("voices", ())}):
        rs = [r for r in o["voices"] if (r["way"], r["lang"]) == (way, lang)]
        a, d = np.sum([r["all"] for r in rs], 0).tolist(), np.sum([r["default"] for r in rs], 0).tolist()
        out.setdefault("whole", {})[f"{way} · {lang}"] = {"voices": len(rs), "sub": a[0], "del": a[1], "ins": a[2], "total": a[3], "errors": sum(a[:3]), "errors_default": sum(d[:3])}
    for way in sorted({r["way"] for r in o["empty"]}):
        for what in sorted({r["what"] for r in o["empty"] if r["way"] == way}):
            rs = [r for r in o["empty"] if (r["way"], r["what"]) == (way, what)]
            out["empty"][f"{way} · {what}"] = {"words": sum(r["words"] for r in rs), "default": sum(r["default"] for r in rs), "seconds": round(sum(r["seconds"] for r in rs), 1)}
        rs = [r for r in o["drafts"] if r["way"] == way]
        good = [r for r in rs if r["cer"] is not None and r["cer"] <= RIGHT]
        poor = [r for r in rs if r not in good]
        out["drafts"][way] = {"lines": len(rs), "right": len(good), "right_held": sum(not r["default"] for r in good), "wrong": len(poor), "wrong_default": sum(r["default"] for r in poor)}
    for way in sorted({r["way"] for r in o["sounds"]}):
        for lang in sorted({r["lang"] for r in o["sounds"] if r["way"] == way and r["q"] is not None}):
            rs = [r for r in o["sounds"] if r["way"] == way and r["q"] is not None and r["lang"] == lang]
            for side in ("start", "end"):
                if side == "end":  # 끝만 불확실하다고 표시한 음절은 끝의 분모에서 뺀다
                    rs = [r for r in rs if r["end"] is not None or r["start"] is None]
                e = np.abs([r[side] for r in rs if r[side] is not None])
                out["time"][f"{way} · {lang} · {side}"] = {"n": len(rs), "missing": len(rs) - len(e), **({"median_ms": round(1000 * float(np.median(e))), "p90_ms": round(1000 * float(np.percentile(e, 90))), "p95_ms": round(1000 * float(np.percentile(e, 95))),
                                                           "in50": int((e <= 0.05).sum()), "in100": int((e <= 0.1).sum())} if len(e) else {})}
        out["warn"][way] = warn(o, way)
    return out


def warn(o: dict, way: str, lang: str | None = None) -> dict:
    tot = {(r["scene"], r["voice"]): r for r in o["sounds"] if r["way"] == way and r["q"] is None}
    whole = {q for q, r in tot.items() if r["sung"] and r["warn_s"] / r["sung"] > WHOLE}
    rs = [r for r in o["sounds"] if r["way"] == way and r["q"] is not None and r["start"] is not None and (lang is None or r["lang"] == lang)]
    out = {"sung_s": round(sum(r["sung"] for r in tot.values()), 1), "warn_s": round(sum(r["warn_s"] for r in tot.values()), 1), "whole_voices": len(whole), "voices": len(tot)}
    for x in LIMITS:
        off = [r for r in rs if abs(r["start"]) > x]
        fine = [r for r in rs if abs(r["start"]) <= x]
        out[f"{1000 * x:.0f}ms"] = {"found": sum(r["warned"] and (r["scene"], r["voice"]) not in whole for r in off), "off": len(off), "false": sum(r["warned"] for r in fine), "fine": len(fine)}
    return out


def show(o: dict) -> str:
    s = summary(o)
    parts = [f"### {o['split']}{o['tag']}",
             table(["길 · 언어 · 재는 것", "초안 전체", "바뀜·빠짐·더함", "처음에 고르는 줄만"], [[q, pct(x["errors"], x["total"]), f"{x['sub']}·{x['del']}·{x['ins']}", pct(x["errors_default"], x["total"])] for q, x in s["text"].items() if "total" in x]),
             table(["성부 전체를 이어 셈 · 언어", "성부", "초안 전체", "바뀜·빠짐·더함", "처음에 고르는 줄만"], [[q, x["voices"], pct(x["errors"], x["total"]), f"{x['sub']}·{x['del']}·{x['ins']}", pct(x["errors_default"], x["total"])] for q, x in s.get("whole", {}).items()]),
             "맞는 줄이 없는 정답 줄 (누락): " + ", ".join(f"{q[:-4]} {pct(x['missed'], x['lines'])}" for q, x in s["text"].items() if "lines" in x),
             table(["길 · 가사 없는 자리", "초안의 말", "처음에 고르는 말", "시간(초)"], [[q, x["words"], x["default"], x["seconds"]] for q, x in s["empty"].items()]),
             table(["길", "초안의 줄", "맞는 줄", "그 가운데 빼 둔 줄", "틀린 줄", "그 가운데 처음에 고르는 줄"], [[q, x["lines"], x["right"], x["right_held"], x["wrong"], x["wrong_default"]] for q, x in s["drafts"].items()]),
             table(["정렬 (정답 가사)", "조각", "못 찾음", "중앙값(ms)", "P90", "P95", "±50ms", "±100ms"], [[q, x["n"], x["missing"], x.get("median_ms"), x.get("p90_ms"), x.get("p95_ms"), f"{x.get('in50', 0)}/{x['n']}", f"{x.get('in100', 0)}/{x['n']}"] for q, x in s["time"].items()]),
             table(["길", "기준", "탐지", "오경보", "경고 길이", "장면 전체 경고"], [[q, f"{m:.0f}ms", pct(x[f"{m:.0f}ms"]["found"], x[f"{m:.0f}ms"]["off"]), pct(x[f"{m:.0f}ms"]["false"], x[f"{m:.0f}ms"]["fine"]), f"{x['warn_s']}/{x['sung_s']}초", f"{x['whole_voices']}/{x['voices']}"]
                                                                                   for q, x in s["warn"].items() for m in (1000 * v for v in LIMITS)]) if o["sounds"] else ""]
    return "\n\n".join(p for p in parts if p) + "\n"


def compare(a: dict, b: dict, way: str, lang: str, part: str = "all", rounds: int = 10000, whole: bool = False) -> dict | None:
    """같은 줄의 오류 수를 짝지어 뺀 값(b − a)의 되뽑기 95% 구간. 줄 단위로 뽑는다. whole이면 성부를 통째로 이어 센 것을 성부 단위로 뽑는다."""
    if whole:
        pick = lambda o: {(r["scene"], r["voice"]): r[part] for r in o["voices"] if (r["way"], r["lang"]) == (way, lang)}  # noqa: E731
    else:
        pick = lambda o: {(r["scene"], r["voice"], r["line"]): r[part][MAIN[lang]] for r in o["lines"] if (r["way"], r["lang"]) == (way, lang)}  # noqa: E731
    x, y = pick(a), pick(b)
    keys = sorted(set(x) & set(y))
    if not keys:
        return None
    ea, eb, n = (np.array([f(k) for k in keys]) for f in (lambda k: sum(x[k][:3]), lambda k: sum(y[k][:3]), lambda k: x[k][3]))
    rng = np.random.default_rng(80)
    pickn = rng.integers(0, len(keys), (rounds, len(keys)))
    d = (eb[pickn].sum(1) - ea[pickn].sum(1)) / n[pickn].sum(1)
    return {"lines": len(keys), "total": int(n.sum()), "a": int(ea.sum()), "b": int(eb.sum()), "change": round(100 * (eb.sum() - ea.sum()) / max(1, ea.sum()), 1), "ci": [round(100 * float(q), 1) for q in np.percentile(d, [2.5, 97.5])]}


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "compare":
        a, b = (json.loads(Path(x).read_text(encoding="utf-8")) for x in sys.argv[2:4])
        rows = []
        for way, lang in sorted({(r["way"], r["lang"]) for r in a["lines"]}):
            for part, whole in (("all", False), ("default", False), ("all", True), ("default", True)):
                if c := compare(a, b, way, lang, part, whole=whole):
                    rows.append([way, lang, {"all": "초안 전체", "default": "처음에 고르는 줄"}[part] + (" (성부를 이어 셈)" if whole else ""), c["lines"], f"{c['a']} → {c['b']} / {c['total']}", f"{c['change']:+.1f}%", f"{c['ci'][0]:+.1f} ~ {c['ci'][1]:+.1f}%p"])
        print(table(["길", "언어", "무엇", "줄이나 성부", "틀린 수 / 전체", "변화", "95% 구간"], rows))
        return 0
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("--split", default="dev")
    p.add_argument("--tag", default="")
    p.add_argument("--regression", action="store_true", help="v0.7.6의 자료")
    p.add_argument("--rule076", action="store_true", help="같은 초안에 v0.7.6의 규칙을 적용해 견준다")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    o = score(a.work, a.split, a.tag, a.regression, a.rule076)
    if a.out:
        a.out.write_text(json.dumps(o, ensure_ascii=False), encoding="utf-8")
    print(show(o))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
