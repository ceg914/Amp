"""evaluate.py run의 결과를 채점한다. 모델을 부르지 않는다. 규칙은 rules.md, 세는 방법은 amp/devtools/voice_lyrics_scores.py에 있다."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import replace

import numpy as np

EDGE = 0.3  # 가사 줄에서 이만큼 넘게 벗어난 말은 가사 없는 자리의 말로 센다
WAYS = {"A": "A 혼자·기존 인식", "T": "T 합성 원음", "C": "C VESPA S0", "D": "D 경계 보정본 L1"}


def words_of(d) -> list[tuple[str, float, float, str]]:
    """(글자, 시작, 끝, 줄 id). 단어 시각이 없으면 줄의 시각을 쓴다."""
    line = {w.id: ln.id for ln in d.lyrics.text.lines for w in ln.words}
    return [(i["text"], i["start"] if i["start"] is not None else i["line_start"], i["end"] if i["end"] is not None else i["line_end"], line[i["word_id"]]) for i in d.items]


def near(lines, t: float) -> tuple[int, float]:
    gaps = [max(a - t, t - b, 0.0) for _l, _t, a, b in lines]
    k = int(np.argmin(gaps))
    return k, gaps[k]


def text_scores(v, ws) -> tuple[dict, int]:
    """({(언어, 이름): Rate}, 가사 없는 자리의 말). 말은 가장 가까운 줄에 넣어 견주므로 버려지는 것이 없다."""
    from amp.devtools import voice_lyrics_scores as S
    from amp.lyrics import ops
    from amp.lyrics import pronunciation as PR

    if not v.lines:
        return {}, len(ws)
    rows, loose = defaultdict(list), 0
    for t, a, b, _l in ws:
        k, gap = near(v.lines, (a + b) / 2)
        rows[k].append(t.strip())
        loose += gap > EDGE
    out: dict = {}
    for k, (lang, text, _a, _b) in enumerate(v.lines):
        hyp = " ".join(rows[k])
        said = heard = ""
        if lang == "ja":
            said = "".join(p[1] for p in SAID[text])
            hyp = "".join(rows[k])  # 일본어 단어 사이의 공백은 적지 않는다
            t = ops.make_text(hyp, "ja") if hyp else None
            pr = PR.generate(t) if t is not None else {}
            heard = "".join(pr[s.id].text or "" for s in t.syllables) if t is not None else ""
        for name, r in S.text_rates(lang, text, hyp, said, heard).items():
            out[lang, name] = out.get((lang, name), S.Rate()) + r
    return out, loose


SAID: dict[str, list] = {}


def score(a) -> None:
    import cases as C
    from amp.devtools import voice_lyrics_scores as S
    from amp.engine.harmony import lyric_plan as LP
    from amp.engine.harmony import voice_input as VI
    from amp.engine.harmony import voice_lyrics as VLY
    from amp.lyrics import draft as DR
    from amp.lyrics import pronunciation as PR
    from amp.project import separation_fix as SF
    from amp.project import separation_store as SS
    from evaluate import _voices, folder, pick, region_of, truth_store

    PR.enable_kanji()
    for rows in C.LINES[a.split].values():
        for _l, t, parts in rows:
            SAID[t] = parts
    rates, picked = defaultdict(lambda: S.Rate()), defaultdict(lambda: S.Rate())
    false = defaultdict(lambda: [0, 0, 0.0])  # 초안의 말, 처음에 고르는 말, 가사 없는 시간
    held = defaultdict(lambda: [0, 0])  # 가사가 있는 줄 가운데 처음에 고르지 않은 것, 전체
    starts, ends, before, after = (defaultdict(lambda: S.Times()) for _ in range(4))
    links, mel, again, cuts = defaultdict(lambda: S.Links()), defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0, 0, 0])
    secs, listing, kinds = defaultdict(lambda: [0.0, 0.0, 0]), [], defaultdict(int)
    for k in pick(a):
        d = folder(a.work, a.split, k)
        f = d / f"result{a.tag}.json"
        if not f.exists():
            continue
        vs, res = _voices(d), json.loads(f.read_text(encoding="utf-8"))
        end = len(vs[0].wave) / C.SR
        region = region_of(vs, end)
        s0 = SS.listing(d / "harmony")[0]
        maps = {"C": (s0, {int(x): y for x, y in res["map"].items()}, VI.S0), "T": (truth_store(d, vs, C.SR), {i: f"voice_{i}" for i in range(len(vs))}, VI.S0)}
        if SF.exists(s0):
            maps["D"] = (SF.load(s0), maps["C"][1], VI.L1)
        for key, got in res["drafts"].items():
            way, i = key[0], int(key[1:])
            v = vs[i]
            asr = DR.from_dict(got["asr"])
            plan = LP.make(asr, region)
            ws = words_of(asr)
            chosen = [w for w in ws if w[3] in plan.defaults]
            r1, loose = text_scores(v, ws)
            r2, loose2 = text_scores(v, chosen)
            for q, r in r1.items():
                rates[(way, *q)] += r
            for q, r in r2.items():
                picked[(way, *q)] += r
            quiet = end - sum(min(end, b + EDGE) - max(0.0, x - EDGE) for _l, _t, x, b in v.lines)
            what = "가사 성부의 쉼" if v.lines else {"hum": "허밍 성부", "ah": "모음 코러스 성부", "breath": "숨소리 성부"}[v.empty[0][0]]
            false[way, what][0] += loose
            false[way, what][1] += loose2
            false[way, what][2] += quiet
            for row in plan.rows:
                if v.lines and near(v.lines, (row.start + row.end) / 2)[1] <= EDGE:
                    held[way][0] += not row.default
                    held[way][1] += 1
            for r in asr.reasons:
                kinds[way, "가사 성부" if v.lines else "가사 없는 성부", r["kind"], r["level"]] += 1
            secs[way][0] += got["asr_s"]
            secs[way][1] += got.get("align_s", 0.0)
            secs[way][2] += 1
            listing.append([C.SCENES[a.split][k][0], WAYS[way], i + 1, " / ".join(x[1] for x in v.lines) or "(가사 없음)", " / ".join(ln.text for ln in asr.lyrics.text.lines) or "(없음)"])
            if "align" not in got:
                continue
            al = DR.from_dict(got["align"])
            st = al.lyrics
            sy = list(st.text.syllables)
            groups = S.pieces([s.text for s in v.sounds], [s.text for s in sy])
            langs = [v.lines[s.line][0] for s in v.sounds]
            for s, g, lang in zip(v.sounds, groups, langs):
                ts = [st.alignment.timing(sy[q].id) for q in g]
                ok = [t for t in ts if t.aligned]
                if not ok:
                    starts[way, lang].missing += 1
                    ends[way, lang].missing += 1
                else:
                    starts[way, lang].errors.append(ok[0].start - s.start)
                    ends[way, lang].errors.append(ok[-1].end - s.end)
            clean = replace(st, alignment=replace(st.alignment, timings={}, links={}))
            r = region.with_voice(replace(region.voices[i], lyrics=clean))
            p = LP.make(al, r)
            done = LP.apply(p, r, [x.key for x in p.rows if x.selectable]).voices[i]
            true = {(q, n.id) for q, s in enumerate(v.sounds) for n in region.voices[i].notes if n.id.startswith(f"v{i}s{q}n")}
            who = {sy[x].id: q for q, g in enumerate(groups) for x in g}
            said = {(who[sid], kk.note_id) for sid, ks in done.lyrics.alignment.links.items() for kk in ks}
            for lang in set(langs):
                one = {q for q, x in enumerate(langs) if x == lang}
                links[way, lang] += S.Links.of({x for x in true if x[0] in one}, {x for x in said if x[0] in one})
            for q, s in enumerate(v.sounds):
                if len(s.midi) > 1:
                    mel[way][0] += {n for x, n in said if x == q} == {n for x, n in true if x == q}
                    mel[way][1] += 1
                if q and v.sounds[q - 1].line == s.line and v.sounds[q - 1].midi[-1][2] == s.midi[0][2]:
                    again[way][0] += all({n for x, n in said if x == y} == {n for x, n in true if x == y} for y in (q - 1, q))
                    again[way][1] += 1
            # 경계 검토: 정렬한 시각을 고쳐 정답에 가까워지는가
            s, m, wave = maps[way]
            inp = replace(VI.resolve(region, f"voice_{i}", s, {"voices": m, "auto": False}, wave=wave), confirmed=True)  # 짝은 run에서 정답 파형과의 상관으로 확인했다
            r = region.with_voice(replace(region.voices[i], lyrics=done.lyrics))
            b = VLY.check_bounds(inp, r.voices[i], r)
            new = {x["id"]: x["new"] for x in b.items if not x["conflict"]}
            for s1, g in zip(v.sounds, groups):
                ts = [(sy[q].id, st.alignment.timing(sy[q].id)) for q in g if st.alignment.timing(sy[q].id).aligned]
                if ts:
                    x, y = ts[0], ts[-1]
                    before["시작"].errors.append(x[1].start - s1.start)
                    before["끝"].errors.append(y[1].end - s1.end)
                    after["시작"].errors.append(new.get(x[0], [x[1].start])[0] - s1.start)
                    after["끝"].errors.append(new.get(y[0], [0, y[1].end])[1] - s1.end)
            _restarts(v, i, inp, region, cuts[way], VLY)
    out = {"split": a.split, "text": {" · ".join(q): r.text() for q, r in sorted(rates.items())}, "text_default": {" · ".join(q): r.text() for q, r in sorted(picked.items())},
           "false_words": {" · ".join(q): {"초안의 말": x[0], "처음에 고르는 말": x[1], "가사 없는 시간(분)": round(x[2] / 60, 2), "분당(초안)": round(60 * x[0] / x[2], 2) if x[2] else None} for q, x in sorted(false.items())},
           "held_lines": {q: f"{x[0]}/{x[1]}" for q, x in sorted(held.items())}, "start": {" · ".join(q): t.row() for q, t in sorted(starts.items())}, "end": {" · ".join(q): t.row() for q, t in sorted(ends.items())},
           "links": {" · ".join(q): x.row() for q, x in sorted(links.items())}, "melisma": {q: f"{x[0]}/{x[1]}" for q, x in sorted(mel.items())}, "same_pitch": {q: f"{x[0]}/{x[1]}" for q, x in sorted(again.items())},
           "bounds": {q: {"정렬한 그대로": before[q].row(), "제안대로": after[q].row()} for q in ("시작", "끝")},
           "restarts": {q: {"찾음": f"{x[0]}/{x[1]}", "잘못 짚음": x[2], "여러 박인 조각 안": x[3]} for q, x in sorted(cuts.items())},
           "reasons": {" · ".join(q): n for q, n in sorted(kinds.items())}, "seconds": {q: {"인식": round(x[0] / x[2], 1), "정렬": round(x[1] / x[2], 1)} for q, x in sorted(secs.items()) if x[2]}, "lines": listing}
    text = show(out)
    if a.out:
        a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        a.out.with_suffix(".md").write_text(text, encoding="utf-8")
    print(text)


def units(line, text: str) -> int:
    """조각 하나가 품은 박(일본어) 또는 모음 묶음(영어)의 수. 둘 이상이면 그 안에서 실제로 다시 소리 낸다."""
    if line[0] == "ja":
        return sum(1 for c in next(b for a, b in SAID[line[1]] if a == text) if c not in "ゃゅょ")
    return len(re.findall("[aeiouy]+", text.lower().rstrip("e"))) if line[0] == "en" else 1


def _restarts(v, i, inp, region, box, VLY) -> None:
    """같은 높이로 이어 부른 두 음절을 음표 하나로 합쳐 두고, 다시 소리 낸 자리를 짚는지 본다. 합치지 않은 음표에서 짚은 것은 잘못이다."""
    from amp.engine.harmony import voice_evidence as VE

    ev = VLY.evidence(inp)
    q = 0
    while q < len(v.sounds):
        e = q
        while e + 1 < len(v.sounds) and v.sounds[e + 1].line == v.sounds[e].line and len(v.sounds[e].midi) == len(v.sounds[e + 1].midi) == 1 and v.sounds[e + 1].midi[0][2] == v.sounds[e].midi[0][2]:
            e += 1
        true = [s.midi[0][0] for s in v.sounds[q + 1: e + 1]]
        got = [t for t, _w in VE.restarts(ev, v.sounds[q].midi[0][0], v.sounds[e].midi[-1][1])]
        used = set()
        for t in true:
            j = next((j for j, x in enumerate(got) if j not in used and abs(x - t) <= 0.1), None)
            if j is not None:
                used.add(j)
                box[0] += 1
            box[1] += 1
        for j, t in enumerate(got):
            if j not in used:
                at = next((x for x in v.sounds[q: e + 1] if x.start - 0.1 <= t < x.end + 0.05), None)
                box[3 if at is not None and units(v.lines[at.line], at.text) > 1 else 2] += 1
        q = e + 1


def table(head: list[str], rows: list[list]) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(str(x) for x in r) + " |" for r in rows)])


def show(o: dict) -> str:
    dic = lambda name, d: table([name, *dict.fromkeys(k for r in d.values() for k in r)], [[q, *(r.get(k, "") for k in dict.fromkeys(k for x in d.values() for k in x))] for q, r in d.items()])  # noqa: E731
    parts = [f"# 성부 가사 평가 ({o['split']})\n\n합성 노래의 결과다. 사람이 부른 노래의 정확도가 아니다. 길의 뜻은 evaluate.py 머리말에 있다.",
             "## 글자 (전체 초안)\n\n" + table(["길 · 언어 · 재는 것", "초안 전체", "처음에 고르는 줄만"], [[q, r, o["text_default"].get(q, "")] for q, r in o["text"].items()]),
             "## 가사 없는 자리의 말\n\n" + dic("길 · 자리", o["false_words"]), "가사가 있는 줄 가운데 처음에 고르지 않은 줄: " + ", ".join(f"{q} {x}" for q, x in o["held_lines"].items()),
             "## 시간 (정답 가사를 준 정렬, 길 E)\n\n시작\n\n" + dic("소리 · 언어", o["start"]) + "\n\n끝\n\n" + dic("소리 · 언어", o["end"]),
             "## 음표 연결 (정답 음표에)\n\n" + dic("소리 · 언어", o["links"]) + "\n\n음표 둘에 걸친 음절이 정확한 수: " + ", ".join(f"{q} {x}" for q, x in o["melisma"].items()) + "\n\n같은 높이로 이어진 두 음절이 모두 정확한 수: " + ", ".join(f"{q} {x}" for q, x in o["same_pitch"].items()),
             "## 경계 검토\n\n" + table(["자리", "값", *o["bounds"]["시작"]["정렬한 그대로"]], [[q, k, *r.values()] for q, x in o["bounds"].items() for k, r in x.items()]) + "\n\n재발음 자리\n\n" + dic("소리", o["restarts"]),
             "## 의심의 까닭\n\n" + table(["길 · 성부 · 까닭 · 단계", "수"], [[q, n] for q, n in o["reasons"].items()]), "## 걸린 시간 (초, 성부 하나, CPU)\n\n" + dic("길", o["seconds"]),
             "## 줄마다\n\n" + table(["장면", "길", "성부", "정답", "인식"], o["lines"])]
    return "\n\n".join(parts) + "\n"
