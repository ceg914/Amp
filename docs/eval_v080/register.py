"""실제 녹음을 등록해 성부 가사를 재는 도구 (v0.7.6.2). v0.7.6의 도구(docs/eval_v076/real.py)에 정답의 종류를 더했다.

    python docs/eval_v080/register.py init <폴더>                      빈 songs.json, 예시, 표 양식
    python docs/eval_v080/register.py check <폴더>/songs.json          권한, 파일, 시각, 분할, 겹침을 검사
    python docs/eval_v080/register.py run <폴더>/songs.json <작업 폴더> --split final --models <폴더> --out 결과.json

자료는 등록한 컴퓨터에만 둔다. 내려받지도 보내지도 않는다. 형식은 real_vocal.md에 있다. v0.7.6의 songs.json(version 1)도 읽는다.
따로 녹음한 성부는 B, 합창에서 분리한 파형은 C, 경계 보정본은 D로 적는다. 합성 자료의 표와 섞지 않는다."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE), str(HERE.parent / "eval_v076")]

TEXTURE = ("독창", "동음", "화음", "다른 가사")
MARKS = ("긴모음", "재발음", "불확실", "끝불확실")
EMPTY = {"허밍": "hum", "모음": "ah", "숨": "breath", "쉼": "rest", "반주": "rest"}
LANGS = ("ko", "ja", "en")
EXAMPLE = {"version": 2, "songs": [{"song": "곡01", "split": "dev", "original": "녹음01", "permission": "", "in_training": "unknown", "texture": "화음", "mix": "곡01/합창.wav", "start": 0.0, "end": 30.0,
                                    "voices": [{"name": "위 성부", "singer": "가수01", "stem": "곡01/위.wav", "offset": 0.0, "language": "ko", "lines": "곡01/위_줄.csv", "syllables": "곡01/위_음절.csv", "empty": "곡01/위_빈곳.csv"},
                                               {"name": "섞인 말", "singer": "가수02", "stem": "곡01/아래.wav", "offset": 0.0, "language": "mix", "lines": "곡01/아래_줄.csv", "syllables": "", "empty": ""},
                                               {"name": "허밍", "singer": "가수03", "stem": "곡01/허밍.wav", "offset": 0.0, "language": "", "lines": "", "syllables": "", "empty": ""}]}]}
SHEETS = {"줄_예시.csv": "시작,끝,가사,읽기,언어,표시\n1.20,4.80,직접 쓴 시험 문장,,ko,\n5.10,7.00,잘 들리지 않는 줄,,ko,불확실\n",
          "음절_예시.csv": "시작,끝,글자,음높이,발성 끝,표시\n1.20,1.55,직,62,1.52,\n1.55,2.10,접,64 65,2.02,긴모음\n2.10,2.40,쓴,65,,끝불확실\n",
          "빈곳_예시.csv": "시작,끝,종류\n8.00,9.50,숨\n10.00,14.00,허밍\n"}


def base():
    """v0.7.6의 도구. 읽기와 길이 맞추기, 시각 검사는 그 코드를 그대로 쓴다."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("eval_v076_real", HERE.parent / "eval_v076" / "real.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def runner():
    """v0.8.0의 evaluate.py. base()가 부르는 v0.7.6의 도구가 자기 폴더를 찾는 길의 맨 앞에 넣으므로, 이 폴더를 다시 앞에 두고 부른다."""
    sys.path.insert(0, str(HERE))
    from evaluate import NEW

    return NEW


def init(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "songs.json").exists():
        raise SystemExit("이미 songs.json이 있습니다. 덮어쓰지 않았습니다.")
    (folder / "songs.json").write_text(json.dumps({"version": 2, "songs": []}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (folder / "songs_예시.json").write_text(json.dumps(EXAMPLE, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for name, text in SHEETS.items():
        (folder / name).write_text(text, encoding="utf-8-sig")
    (folder / ".gitignore").write_text("*\n", encoding="utf-8")  # 저장소 안에 만들어도 음원과 가사가 올라가지 않게


def cell(r: list[str], k: int) -> str:
    return r[k] if len(r) > k else ""


def marks_of(text: str) -> set[str]:
    got = set(text.split())
    if bad := got - set(MARKS):
        raise ValueError(f"모르는 표시 '{sorted(bad)[0]}'. 쓸 수 있는 것: {', '.join(MARKS)}")
    return got


def voice_of(R, v: dict, root: Path, start: float, end: float):
    """(정답, 읽기, 표시). 표시 = {"lines": {줄 번호: [...]}, "sounds": {조각 번호: [...]}}"""
    lang = v.get("language") or ""
    x, said = R.voice_of({**v, "language": LANGS[0] if lang == "mix" else lang}, root, start, end)
    note = {"lines": {}, "sounds": {}}
    for k, r in enumerate(R.rows(root / v["lines"]) if v.get("lines") else []):
        one = cell(r, 4) or ("" if lang == "mix" else lang)
        if one not in LANGS:
            raise ValueError(f"{r[0]}초 줄의 언어가 ko·ja·en이 아닙니다")
        x.lines[k] = (one, *x.lines[k][1:])
        if m := marks_of(cell(r, 5)):
            note["lines"][str(k)] = sorted(m)
    for k, r in enumerate(R.rows(root / v["syllables"]) if v.get("syllables") else []):
        s = x.sounds[k]
        if cell(r, 4):
            s.voiced_end = float(r[4]) - start
            if not s.start < s.voiced_end <= s.end + 0.01:
                raise ValueError(f"{r[0]}초 음절의 '발성 끝'이 음절 밖입니다")
        m = marks_of(cell(r, 5))
        if s.line is not None and "불확실" in note["lines"].get(str(s.line), ()):
            m |= {"불확실"}
        if m:
            note["sounds"][str(k)] = sorted(m)
    if v.get("empty"):
        x.empty = []
        for r in R.rows(root / v["empty"]):
            if r[2] not in EMPTY:
                raise ValueError(f"빈 곳의 종류 '{r[2]}'를 모릅니다. 쓸 수 있는 것: {', '.join(EMPTY)}")
            a, b = float(r[0]) - start, float(r[1]) - start
            if any(min(b, y) - max(a, z) > 0.05 for _l, _t, z, y in x.lines):
                raise ValueError(f"{r[0]}초의 빈 곳이 가사가 있는 줄과 겹칩니다")
            x.empty.append((EMPTY[r[2]], a, b))
    return x, said, note


def check(reg: dict, root: Path) -> list[tuple[str, str, str]]:
    R = base()
    out = []
    plain = {"songs": [{**s, "voices": [{**v, "language": "ko" if v.get("language") == "mix" else v.get("language", "")} for v in s.get("voices") or []]} for s in reg.get("songs", [])]}
    out += R.check(plain, root)
    where: dict[tuple[str, str], set] = {}
    for s in reg.get("songs", []):
        w = str(s.get("song") or "(이름 없음)")
        if reg.get("version", 1) >= 2 and s.get("texture") not in TEXTURE:
            out.append(("오류", w, "texture는 " + "·".join(TEXTURE) + " 가운데 하나여야 합니다"))
        try:
            where.setdefault(("같은 합창 파일이", hashlib.sha256((root / s["mix"]).read_bytes()).hexdigest()), set()).add(s.get("split"))
        except (OSError, KeyError):
            pass
        for v in s.get("voices") or []:
            here = f"{w} · {v.get('name') or '(이름 없음)'}"
            if v.get("singer"):
                where.setdefault((f"가수 '{v['singer']}'의 녹음이", v["singer"]), set()).add(s.get("split"))
            elif reg.get("version", 1) >= 2:
                out.append(("주의", here, "singer(부른 사람의 이름표)가 비었습니다. dev와 final에 같은 사람이 있는지 알 수 없습니다"))
            try:
                x, said, note = voice_of(R, v, root, float(s["start"]), float(s["end"]))
            except ValueError as e:
                out.append(("오류", here, str(e)))
                continue
            except Exception:  # noqa: BLE001 - 읽지 못한 파일은 위의 검사가 이미 적었다
                continue
            if v.get("language") == "mix" and any(lang == "ja" and not said.get(t, [("", "")])[0][1] for lang, t, _a, _b in x.lines):
                out.append(("주의", here, "일본어 줄에 읽기가 없습니다. 읽기 오류율은 뜻이 없습니다"))
            if x.sounds and not any(q.voiced_end != q.end for q in x.sounds):
                out.append(("주의", here, "'발성 끝'이 하나도 없습니다. 끝 시각은 음절 칸의 끝으로 잽니다"))
            n = sum("불확실" in m for m in note["sounds"].values()) + sum("불확실" in m for m in note["lines"].values())
            if n:
                out.append(("주의", here, f"불확실로 표시한 정답 {n}개는 채점에서 빼고 수만 적습니다"))
    for (what, _key), sp in where.items():
        if {"dev", "final"} <= sp:
            out.append(("오류", "분할", f"{what} dev와 final에 모두 있습니다"))
    return list(dict.fromkeys(out))


def build(reg: dict, root: Path, work: Path, split: str) -> str:
    """등록한 곡을 채점기가 읽는 폴더로 옮긴다. 가사와 음원은 이 작업 폴더에만 남는다."""
    import cases8 as C
    import soundfile as sf
    from amp.devtools import harmony_real_eval as RE

    R, name, scenes, said = base(), f"real_{split}", [], {}
    for k, s in enumerate(x for x in reg["songs"] if x["split"] == split):
        d = work / name / f"{k:02d}"
        d.mkdir(parents=True, exist_ok=True)
        a, b = float(s["start"]), float(s["end"])
        cut = RE.aligned({"stem": s["mix"], "offset": 0.0}, root, C.SR, a, b)
        vs, notes = [], {}
        for i, v in enumerate(s["voices"]):
            x, more, note = voice_of(R, v, root, a, b)
            x.wave = RE.aligned(v, root, C.SR, a, b)
            vs.append(x)
            notes[str(i)] = {**note, "language": v.get("language") or ""}
            said |= {t: "".join(p[1] for p in parts) for t, parts in more.items()}
        sf.write(d / "in.wav", np.stack([cut, cut], 1).astype(np.float32), C.SR, subtype="FLOAT")
        (d / "voices.pkl").write_bytes(pickle.dumps(vs))
        (d / "marks.json").write_text(json.dumps({"texture": s.get("texture", ""), "voices": notes}, ensure_ascii=False), encoding="utf-8")
        scenes.append({"name": s["song"], "seconds": round(b - a, 2), "texture": s.get("texture", "")})
    (work / name).mkdir(parents=True, exist_ok=True)
    (work / name / "scenes.json").write_text(json.dumps(scenes, ensure_ascii=False, indent=1), encoding="utf-8")
    (work / name / "said.json").write_text(json.dumps(said, ensure_ascii=False), encoding="utf-8")
    C.SCENES[name] = [(x["name"], [], None) for x in scenes]
    C.LINES[name] = {"all": [(None, t, [(t, y)]) for t, y in said.items()]}
    return name


def report(o: dict) -> str:
    import score8

    head = ["등록한 녹음의 결과다. B는 따로 녹음한 성부, C는 합창에서 분리한 파형, D는 경계 보정본이다. 합성 자료의 표와 합치지 않는다.",
            "불확실로 표시해 뺀 정답: 줄 " + str(o["uncertain"]["lines"]) + "개, 음절 " + str(o["uncertain"]["sounds"]) + "개"]
    kinds = Counter((r["way"], m) for r in o["sounds"] if r["q"] is not None and r["start"] is not None and abs(r["start"]) <= 0.1 for m in [r.get("texture") or "분류 없음", *r.get("marks", [])])
    total = Counter((r["way"], m) for r in o["sounds"] if r["q"] is not None for m in [r.get("texture") or "분류 없음", *r.get("marks", [])])
    body = score8.show(o)
    if total:
        body += "\n" + score8.table(["길", "분류", "시작 ±100ms"], [[w, m, score8.pct(kinds[w, m], n)] for (w, m), n in sorted(total.items())]) + "\n"
    return "\n\n".join([*head, body])


def options(E, work: Path, name: str, way: list[str] | None, models: Path | None):  # noqa: N803
    """evaluate.py가 스스로 정한 처음 값에 이 등록의 것만 얹는다. 거기에 칸이 늘어도 빠지지 않는다."""
    ns = E.parser().parse_args(["run", str(work)])
    vars(ns).update(split=name, way=way, models=models, out=None)
    return ns


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["init", "check", "run"])
    p.add_argument("path", type=Path)
    p.add_argument("work", type=Path, nargs="?")
    p.add_argument("--split", default="dev", choices=["dev", "final"])
    p.add_argument("--models", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--way", nargs="*", help="T(따로 녹음한 성부, 결과에서는 B)·C(분리)·D(경계 보정본). 쓰지 않으면 모두")
    a = p.parse_args()
    if a.step == "init":
        init(a.path)
        return 0
    reg, root = json.loads(a.path.read_text(encoding="utf-8-sig")), a.path.parent
    found = check(reg, root)
    for level, where, why in found:
        print(f"[{level}] {where}: {why}")
    bad = any(x[0] == "오류" for x in found)
    if bad or a.step == "check":
        print("등록에 오류가 있습니다." if bad else "등록에 오류가 없습니다.")
        return int(bad)
    if not any(s["split"] == a.split for s in reg["songs"]):
        raise SystemExit(f"{a.split}으로 등록한 곡이 없습니다.")
    E = runner()  # noqa: N806 - 자료 모듈을 바꿔 끼운다
    name = build(reg, root, a.work, a.split)
    ns = options(E, a.work, name, a.way, a.models)
    E.OLD.separate(ns)
    E.run(ns)
    base().words_only(a.work / name)
    import score8

    o = score8.score(a.work, name)
    if a.out:
        a.out.write_text(json.dumps(o, ensure_ascii=False), encoding="utf-8")
    print(report(o))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
