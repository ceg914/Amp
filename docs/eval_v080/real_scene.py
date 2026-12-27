"""실가창 조각(GTSinger, CC BY-NC-SA 4.0)을 평가 장면으로 바꾼다. 음원과 가사는 작업 폴더에만 두고 저장소에 넣지 않는다.

V = 한 사람이 부른 조각 하나. M = 다른 두 사람의 조각 둘을 더한 것(함께 부른 녹음이 아니다). 정답의 시각은 자료의 주석이다."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cases8 as C  # noqa: E402

LANG = {"KO": "ko", "JA": "ja", "EN": "en"}
REST = ("<AP>", "<SP>")
LONG = {"ko": 8, "ja": 8, "en": 5}  # 줄 하나의 최소 조각 수. 숨 자리에서만 나눈다


def voice(wav: Path, notes: Path, lang: str) -> C.Voice:
    import soundfile as sf
    from math import gcd
    from scipy.signal import resample_poly

    y, sr = sf.read(wav)
    y = y.mean(axis=1) if y.ndim > 1 else y
    g = gcd(sr, C.SR)
    y = resample_poly(y, C.SR // g, sr // g)
    v, row = C.Voice(), []

    def close():
        if row:
            t = (" " if lang == "en" else "").join(w["word"] for w in row)
            v.lines.append((lang, t, row[0]["start_time"], row[-1]["end_time"]))
            row.clear()

    for w in json.loads(notes.read_text(encoding="utf-8")):
        if w["word"] in REST:
            if len(row) >= LONG[lang]:
                close()
            if w["end_time"] - w["start_time"] > 0.25:
                v.empty.append(("breath" if w["word"] == "<AP>" else "rest", w["start_time"], w["end_time"]))
            continue
        row.append(w)
        midi = [(a, b, int(m)) for a, b, m in zip(w["note_start"], w["note_end"], w["note"]) if m > 0] or [(w["start_time"], w["end_time"], 60)]
        v.sounds.append(C.Sound(w["word"], len(v.lines), w["start_time"], w["end_time"], w["start_time"], w["end_time"], midi))
    close()
    v.wave = 0.35 * y / np.abs(y).max()
    return v


def listing(audio: Path, split: str) -> list[dict]:
    """겹치는 가사를 뺀 조각들. picked.json의 순서 그대로다."""
    rows = json.loads((audio.parent / "picked.json").read_text(encoding="utf-8"))[split]
    out, seen = [], set()
    for x in rows:
        w = [q["word"] for q in json.loads((audio / split / f"{x['id']}.json").read_text(encoding="utf-8")) if q["word"] not in REST]
        key = re.sub(r"\W", "", "".join(w)).casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append({"id": x["id"], "lang": LANG[x["who"][:2]], "who": x["who"], "sha256": hashlib.sha256((audio / split / f"{x['id']}.wav").read_bytes()).hexdigest(), "pieces": len(w), "text_sha256": hashlib.sha256(key.encode()).hexdigest()})
    return out


def pairs(rows: list[dict]) -> list[tuple[int, int]]:
    """같은 언어, 다른 사람끼리. 다른 사람이 없으면(개발 자료) 같은 사람의 다른 곡이다. 자료의 순서대로 짝짓는다."""
    out = []
    for lang in ("ko", "ja", "en"):
        k = [i for i, r in enumerate(rows) if r["lang"] == lang]
        who = sorted({rows[i]["who"] for i in k})
        a, b = ([i for i in k if rows[i]["who"] == who[0]], [i for i in k if rows[i]["who"] == who[1]]) if len(who) > 1 else (k[::2], k[1::2])
        out += list(zip(a, b))[:4]
    return out
