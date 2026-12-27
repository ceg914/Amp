"""실제 녹음으로 성부 가사를 재는 도구 (v0.7.6, 길 B·C·D·E). 자료는 사용자 컴퓨터에만 둔다. 내려받지도 보내지도 않는다.

    python docs/eval_v076/real.py init <폴더>                    빈 songs.json과 CSV 예시
    python docs/eval_v076/real.py check <폴더>/songs.json        권한, 파일, 시각, 분할을 검사
    python docs/eval_v076/real.py run <폴더>/songs.json <작업 폴더> --split final --models <폴더> --out 결과.json

등록 형식과 읽는 법은 real_vocal.md에 있다. 채점은 합성 자료와 같은 코드(evaluate.py, score.py)를 고치지 않고 부른다.
결과의 T 줄은 따로 녹음한 성부, 곧 길 B다. 합성 자료의 점수와 한 표에 섞지 않는다."""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]
LANGS = ("ko", "ja", "en")
EXAMPLE = {"version": 1, "songs": [{"song": "곡01", "split": "dev", "original": "녹음01", "permission": "", "in_training": "unknown", "mix": "곡01/합창.wav", "start": 0.0, "end": 30.0,
                                    "voices": [{"name": "위 성부", "stem": "곡01/위.wav", "offset": 0.0, "language": "ko", "lines": "곡01/위_줄.csv", "syllables": "곡01/위_음절.csv"},
                                               {"name": "허밍", "stem": "곡01/허밍.wav", "offset": 0.0, "language": "", "lines": "", "syllables": ""}]}]}


def init(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "songs.json").exists():
        raise SystemExit("이미 songs.json이 있습니다. 덮어쓰지 않았습니다.")
    (folder / "songs.json").write_text(json.dumps({"version": 1, "songs": []}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (folder / "songs_예시.json").write_text(json.dumps(EXAMPLE, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (folder / "줄_예시.csv").write_text("시작,끝,가사,읽기\n1.20,4.80,직접 쓴 시험 문장,\n", encoding="utf-8-sig")
    (folder / "음절_예시.csv").write_text("시작,끝,글자,음높이\n1.20,1.55,직,62\n1.55,2.10,접,64 65\n", encoding="utf-8-sig")
    (folder / ".gitignore").write_text("*\n", encoding="utf-8")  # 저장소 안에 만들어도 음원과 가사가 올라가지 않게


def rows(path: Path) -> list[list[str]]:
    """CSV의 자료 줄. 첫 칸이 수가 아니면 제목 줄로 본다."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        got = [[c.strip() for c in r] for r in csv.reader(f) if any(c.strip() for c in r)]
    if got:
        try:
            float(got[0][0])
        except ValueError:
            got = got[1:]
    return got


def voice_of(v: dict, root: Path, start: float, end: float):
    """등록한 성부 → 채점기가 읽는 정답. 시각은 mix의 초를 구간의 0초부터로 옮긴다. 음절 표가 없으면 글자만 잰다."""
    import cases as C
    from amp.devtools import voice_lyrics_scores as S

    lines = [(v["language"], r[2], float(r[0]) - start, float(r[1]) - start) for r in rows(root / v["lines"])] if v.get("lines") else []
    said = {r[2]: [(r[2], r[3] if len(r) > 3 else "")] for r in rows(root / v["lines"])} if v.get("lines") else {}
    out = C.Voice(lines=lines, empty=[] if lines else [("hum", 0.0, end - start)])
    if lines and v.get("syllables"):
        left = [S.norm(x[1]) for x in lines]
        k = 0
        for a, b, text, *hz in rows(root / v["syllables"]):
            t = S.norm(text)
            while k < len(left) and not left[k]:
                k += 1
            if k == len(left) or not left[k].startswith(t):
                raise ValueError(f"음절 '{text}'({a}초)이 줄의 글자와 이어지지 않습니다")
            left[k] = left[k][len(t):]
            a, b = float(a) - start, float(b) - start
            ps = [int(x) for x in (hz[0].split() if hz else [])] or [60]
            cut = np.linspace(a, b, len(ps) + 1)
            out.sounds.append(C.Sound(text, k, a, b, a, b, [(float(cut[j]), float(cut[j + 1]), p) for j, p in enumerate(ps)]))
        if any(left):
            raise ValueError("음절 표가 줄의 글자를 다 채우지 않습니다")
    return out, said


def check(reg: dict, root: Path) -> list[tuple[str, str, str]]:
    """[(오류|주의, 자리, 까닭)]. 오류가 있으면 run이 실행하지 않는다."""
    from amp.devtools import harmony_real_eval as RE

    out: list[tuple[str, str, str]] = []
    split_of: dict[str, set] = {}
    names = [s.get("song") for s in reg.get("songs", [])]
    for s in reg.get("songs", []):
        w = str(s.get("song") or "(이름 없음)")
        bad = lambda why, w=w: out.append(("오류", w, why))  # noqa: E731
        if not s.get("song") or names.count(s["song"]) > 1:
            bad("song(이름표)이 비었거나 겹칩니다")
        if s.get("split") not in ("dev", "final"):
            bad("split은 dev나 final이어야 합니다")
        if not str(s.get("permission") or "").strip():
            bad("permission(쓸 권한의 근거)이 비었습니다. 권한을 확인한 자료만 등록하세요")
        if not s.get("original"):
            bad("original(원본 녹음의 이름표)이 비었습니다")
        split_of.setdefault(str(s.get("original")), set()).add(s.get("split"))
        if s.get("in_training", "unknown") != "no":
            out.append(("주의", w, "모델 훈련에 쓰인 녹음" + ("입니다" if s.get("in_training") == "yes" else "인지 알 수 없습니다")))
        start, end = float(s.get("start") or 0.0), float(s.get("end") or 0.0)
        try:
            mix, sr = RE._mono(root / s["mix"])
        except Exception as e:  # noqa: BLE001 - 읽지 못한 까닭을 그대로 알린다
            bad(f"mix를 읽지 못했습니다 ({type(e).__name__})")
            continue
        if not 0 <= start < end <= len(mix) / sr + 0.01:
            bad(f"구간 {start}~{end}초가 mix의 길이({len(mix) / sr:.2f}초)를 벗어납니다")
            continue
        if not 1 <= len(s.get("voices") or []) <= 5:
            bad("성부는 하나에서 다섯까지입니다")
            continue
        for v in s["voices"]:
            here = f"{w} · {v.get('name') or '(이름 없음)'}"
            try:
                stem = RE.aligned(v, root, sr, start, end)
                late, sure = RE.fine_lag(mix[int(round(start * sr)):int(round(end * sr))], stem, sr)
                if abs(late) > 0.005 * sr and sure > 1.5:
                    out.append(("오류", here, f"stem이 mix보다 {1000 * late / sr:.0f}ms 늦습니다. offset을 고치세요"))
                if v.get("lines") and v.get("language") not in LANGS:
                    out.append(("오류", here, "language는 ko·ja·en 가운데 하나여야 합니다"))
                    continue
                x, said = voice_of(v, root, start, end)
                if any(not (-0.01 <= a < b <= end - start + 0.01) for *_t, a, b in [*x.lines, *((q.start, q.end) for q in x.sounds)]):
                    out.append(("오류", here, "시각이 구간을 벗어나거나 거꾸로입니다"))
                if v.get("language") == "ja" and not all(p[0][1] for p in said.values()):
                    out.append(("주의", here, "일본어 줄에 읽기가 없습니다. 읽기 오류율은 뜻이 없습니다"))
                if x.lines and not x.sounds:
                    out.append(("주의", here, "음절 표가 없습니다. 글자만 재고 시각과 연결은 재지 않습니다"))
            except Exception as e:  # noqa: BLE001
                out.append(("오류", here, f"{e}" if isinstance(e, ValueError) else f"파일을 읽지 못했습니다 ({type(e).__name__})"))
    out += [("오류", o, "같은 원본 녹음이 dev와 final에 모두 있습니다") for o, sp in split_of.items() if len(sp) > 1]
    return out


def build(reg: dict, root: Path, work: Path, split: str) -> str:
    """등록한 곡을 evaluate.py가 읽는 폴더로 옮긴다. 돌려주는 값은 그 폴더의 이름."""
    import cases as C
    import soundfile as sf

    from amp.devtools import harmony_real_eval as RE

    name, scenes, said = f"real_{split}", [], {}
    for k, s in enumerate(x for x in reg["songs"] if x["split"] == split):
        d = work / name / f"{k:02d}"
        d.mkdir(parents=True, exist_ok=True)
        a, b = float(s["start"]), float(s["end"])
        mix, sr = RE._mono(root / s["mix"])
        cut = RE.aligned({"stem": s["mix"], "offset": 0.0}, root, C.SR, a, b) if sr != C.SR else mix[int(round(a * sr)):int(round(b * sr))]
        vs = []
        for v in s["voices"]:
            x, more = voice_of(v, root, a, b)
            x.wave = RE.aligned(v, root, C.SR, a, b)
            vs.append(x)
            said |= more
        sf.write(d / "in.wav", np.stack([cut, cut], 1).astype(np.float32), C.SR, subtype="FLOAT")
        (d / "voices.pkl").write_bytes(pickle.dumps(vs))
        scenes.append((s["song"], [], None))
    C.SCENES[name] = scenes
    C.LINES[name] = {"all": [(None, t, parts) for t, parts in said.items()]}
    return name


def words_only(folder: Path) -> None:
    """음절 표가 없는 성부는 정답 시각이 없다. 정렬 결과를 채점에서 뺀다 (글자는 그대로 잰다)."""
    for f in sorted(folder.glob("*/result.json")):
        vs = pickle.loads((f.parent / "voices.pkl").read_bytes())  # noqa: S301 - build가 방금 쓴 파일이다
        res = json.loads(f.read_text(encoding="utf-8"))
        for key, got in res["drafts"].items():
            if not vs[int(key[1:])].sounds:
                got.pop("align", None)
        f.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["init", "check", "run"])
    p.add_argument("path", type=Path)
    p.add_argument("work", type=Path, nargs="?")
    p.add_argument("--split", default="dev", choices=["dev", "final"])
    p.add_argument("--models", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--way", nargs="*", help="T(따로 녹음한 성부)·C(분리)·D(경계 보정본). 쓰지 않으면 모두")
    a = p.parse_args()
    if a.step == "init":
        init(a.path)
        return 0
    reg, root = json.loads(a.path.read_text(encoding="utf-8-sig")), a.path.parent
    found = check(reg, root)
    for level, where, why in found:
        print(f"[{level}] {where}: {why}")
    if any(x[0] == "오류" for x in found) or a.step == "check":
        print("등록에 오류가 있습니다." if any(x[0] == "오류" for x in found) else "등록에 오류가 없습니다.")
        return int(any(x[0] == "오류" for x in found))
    import evaluate as E
    import score as SC

    name = build(reg, root, a.work, a.split)
    ns = SimpleNamespace(work=a.work, split=name, scene=None, way=a.way, models=a.models, tag="", out=a.out)
    E.separate(ns)
    E.run(ns)
    words_only(a.work / name)
    show = SC.show
    SC.show = lambda o: show(o).replace("합성 노래의 결과다. 사람이 부른 노래의 정확도가 아니다.", "등록한 녹음의 결과다. T는 따로 녹음한 성부(길 B)다.")
    SC.score(ns)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
