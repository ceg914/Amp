"""한국어의 1초 넘는 오차를 곡과 이어진 구간으로 묶고 까닭을 근거와 함께 적는다 (v0.8.8). 모델을 부르지 않는다. 가사는 적지 않는다.

    python docs/eval_v085/errors.py <작업> --split vnseal --out <구간.json>
    python docs/eval_v100/ko_errors.py <ko_align.py dump의 폴더> <작업>/vnseal <구간.json> --split vnseal --out <파일.json>

갈래와 근거:

- 주석 의심, 첫 진입 실패, 반복 구절 이동, 다른 성부 혼입, 후반 누적 밀림, 일정한 시간 오프셋: `docs/eval_v085/errors.py`의 규칙. 겹칠 수 있다
- 발음 대응 실패: 같은 소리에 글자의 소리만 바꿔 넣었더니(``닮은 소리``, ``발음대로``) 구간의 절반 넘는 음절이 정답 1초 안으로 돌아온 구간이다
- 귀: 가사를 모르고 받아쓴 Whisper의 시각이 앱과 주석 가운데 어느 쪽에 가까운가

사람이 듣고 확인한 것은 없다. 정답을 고치지 않고 원래 점수를 그대로 둔다. '의심 구간을 뺀 점수'는 기계가 고른 것이라 검토를 마친 표본의 점수가 아니며, 참고로만 따로 적는다."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
SOUNDS = ("닮은 소리", "발음대로")


def twice(voices: list[dict]) -> dict:
    """정답이 겹쳤는가. voices: [{"song", "text", "starts": [(시작, 끝)…], "wave": 해시}]. 같은 소리, 같은 곡의 같은 가사, 한 때에 놓인 음절 둘, 뒤집힌 순서를 센다."""
    c = Counter(v["wave"] for v in voices)
    t = Counter((v["song"], v["text"]) for v in voices)
    same = back = 0
    for v in voices:
        for (a0, a1), (b0, _b1) in zip(v["starts"], v["starts"][1:]):
            same += b0 == a0
            back += b0 < a0
    return {"voices": len(voices), "같은 소리를 두 번 씀": sum(x - 1 for x in c.values()), "같은 곡의 같은 가사": sum(x - 1 for x in t.values()), "시작이 같은 이웃 음절": same, "순서가 뒤집힌 이웃 음절": back}


def across(a: list[dict], b: list[dict]) -> dict:
    """고를 때 쓴 자료(a)와 견줄 때 쓴 자료(b)에 함께 든 소리와 곡."""
    k = lambda v, n: {x[n] for x in v}  # noqa: E731
    return {"같은 소리": len(k(a, "wave") & k(b, "wave")), "같은 곡": len(k(a, "song") & k(b, "song")) if all(x["song"] for x in a) else None}  # 곡의 기록이 없으면 셀 수 없다


def voices_of(folder: Path) -> list[dict]:
    sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent / "eval_v080"), str(HERE.parent / "eval_v076")]
    import cases8

    sys.modules.setdefault("cases", cases8)
    scenes, out = json.loads((folder / "scenes.json").read_text(encoding="utf-8")), []
    for d in sorted(x for x in folder.glob("[0-9]*") if (x / "voices.pkl").exists()):
        for i, v in enumerate(pickle.loads((d / "voices.pkl").read_bytes())):
            if v.lines and v.lines[0][0] == "ko":
                out.append({"song": (scenes[int(d.name)].get("songs") or [""])[min(i, len(scenes[int(d.name)].get("songs") or [""]) - 1)], "text": hashlib.sha256("\n".join(x[1] for x in v.lines).encode()).hexdigest(),
                            "starts": [(s.start, s.end) for s in v.sounds], "wave": hashlib.sha256(v.wave.tobytes()).hexdigest()})
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", type=Path)
    p.add_argument("scenes", type=Path)
    p.add_argument("runs", type=Path)
    p.add_argument("--split", required=True)
    p.add_argument("--tuned", type=Path, action="append", default=[], help="고를 때 쓴 자료의 폴더. 겹치는 곡이 있는지 본다")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    import ko_align as K

    rows = {(r["scene"], r["voice"]): r for r in pickle.loads((a.inputs / f"{a.split}.pkl").read_bytes()) if r["lang"] == "ko"}
    songs = json.loads((a.scenes / "scenes.json").read_text(encoding="utf-8"))
    names: dict[str, int] = {}
    placed = {(k, w): K.place(r, w, K.WAYS[w]) for k, r in rows.items() for w in SOUNDS}
    out, doubt = [], set()
    for r in json.loads(a.runs.read_text(encoding="utf-8"))["rows"]:
        if r["lang"] != "ko":
            continue
        key = (f"{r['scene']:02d}", r["voice"])
        row = rows[key]
        ids = list(row["true"])[r["first"]:r["last"] + 1]
        back = {w: sum(abs(placed[key, w][k][0] - row["true"][k][0]) <= 1.0 for k in ids if k in placed[key, w]) for w in SOUNDS}
        why = [x for x in r["why"] if x != "그 밖"] + (["발음 대응 실패"] if max(back.values()) * 2 > len(ids) else [])
        song = (songs[r["scene"]].get("songs") or ["?"])[0]
        if "주석 의심" in why:
            doubt |= {(key, k) for k in ids}
        out.append({"song": names.setdefault(song, len(names) + 1), "scene": r["scene"], "first": r["first"], "last": r["last"], "count": len(ids), "of": r["of"], "median_s": r["median_s"], "span_s": r["span_s"], "why": why or ["밝히지 못함"],
                    "ear": r["ear"], "ear_n": r["ear_n"], "back_within_1s": back})
    by_song: dict[int, list] = defaultdict(lambda: [0, 0])
    for r in out:
        by_song[r["song"]][0] += 1
        by_song[r["song"]][1] += r["count"]
    E = {k: abs(row["app"][q][0] - t[0]) if q in row["app"] else None for (k0, row) in rows.items() for q, t in row["true"].items() for k in [(k0, q)]}
    score = lambda ks: {"n": len(ks), "in100": sum(E[k] is not None and E[k] <= .1 for k in ks), "over1s": sum(E[k] is not None and E[k] > 1 for k in ks), "missing": sum(E[k] is None for k in ks)}  # noqa: E731
    v = voices_of(a.scenes)
    res = {"split": a.split, "opened_before": True, "heard_by_a_person": 0, "over1s": sum(r["count"] for r in out), "ranges": len(out), "songs": len(names),
           "why": {w: [sum(w in r["why"] for r in out), sum(r["count"] for r in out if w in r["why"])] for w in sorted({w for r in out for w in r["why"]})},
           "ear": {str(e): [sum(r["ear"] == e for r in out), sum(r["count"] for r in out if r["ear"] == e)] for e in {r["ear"] for r in out}},
           "by_song": {str(k): x for k, x in sorted(by_song.items(), key=lambda x: -x[1][1])},
           "score_original": score(list(E)), "score_reviewed": None, "score_reviewed_why": "사람이 듣고 확인한 표본이 없다", "score_without_doubted_runs": {**score([k for k in E if k not in doubt]), "note": "기계가 고른 의심 구간을 뺀 참고값. 정확도로 쓰지 않는다"},
           "truth_twice": twice(v), "shared_with_tuning": {str(t.name): across(voices_of(t), v) for t in a.tuned}, "rows": out}
    a.out.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: x for k, x in res.items() if k != "rows"}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
