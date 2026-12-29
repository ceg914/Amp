"""평가 자료의 겹침 검사 (T125, v0.8.5). 지어낸 자료로 검사기가 겹침을 놓치지 않는지, 저장소에 남긴 명세에 봉인 자료의 겹침이 없는지 본다."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "docs" / "eval_v085" / "inputs.py"
RECORD = ROOT / "docs" / "eval_v085" / "results" / "sources.json"
pytestmark = pytest.mark.skipif(not TOOL.exists(), reason="평가 도구가 없는 소스")


def clip(folder: Path, split: str, key: str, song: str, who: str, words: str, sound: bytes) -> dict:
    d = folder / "audio" / split
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{key}.json").write_text(json.dumps([{"word": w} for w in words]), encoding="utf-8")
    (d / f"{key}.wav").write_bytes(sound)
    (d / f"{key}.TextGrid").write_bytes(b"g" + sound)
    return {"id": key, "who": who, "path": f"a/b/c/{song}/x"}


@pytest.fixture
def made(tmp_path):
    old, new, jam = (tmp_path / n for n in ("old", "new", "jam"))
    P = {"dev": [clip(old, "dev", "d0", "노래하나", "K1", "가나다라마바사아자차카타파하", b"1")], "final": [clip(old, "final", "f0", "노래둘", "K2", "하파타카차자아사바마라다나가", b"2")]}
    (old / "picked.json").write_text(json.dumps(P), encoding="utf-8")
    N = {"dev": [clip(new, "dev", "n0", "노래셋", "K1", "고노도로모보소오조초코토포호", b"3")],
         "seal": [clip(new, "seal", "s0", "노래넷", "K3", "구누두루무부수우주추쿠투푸후", b"4"),
                  clip(new, "seal", "s1", "노래다섯", "K2", "앞의말은다르지만가나다라마바사아자차카타파하", b"2")],  # 가사 조각은 dev와, 소리는 final과 같다
         "sealj": [clip(new, "sealj", "j0", " 노래하나", "K4", "그느드르므브스으즈츠크트프흐", b"6")]}  # 곡 이름이 dev와 같다
    (new / "picked.json").write_text(json.dumps(N), encoding="utf-8")
    J = {}
    for s in ("dev", "seal"):
        (jam / s).mkdir(parents=True)
        (jam / s / "words.txt").write_text({"dev": "blue pancakes walk", "seal": "nine quiet zebras hum"}[s], encoding="utf-8")
        J[s] = [{"id": s, "who": s, "file": s, "licence": "지어냄", "sha256 song.mp3": s, "sha256 words.csv": s, "sha256 words.txt": s}]
    (jam / "picked.json").write_text(json.dumps(J), encoding="utf-8")
    out = tmp_path / "sources.json"
    subprocess.run([sys.executable, str(TOOL), "sources", "--gts", str(new), "--old-gts", str(old), "--jam", str(jam), "--out", str(out)], check=True, capture_output=True, timeout=120)
    return json.loads(out.read_text(encoding="utf-8"))


def test_t125_shared_songs_sounds_singers_and_words_are_found(made):
    o = made["overlap"]
    assert o["V-dev·N-seal"] == {"곡": 0, "가수": 0, "소리": 0, "가사가 이어서 겹치는 조각": 1, "가장 긴 겹침(글자)": 14}
    assert o["V-final·N-seal"] == {"곡": 0, "가수": 1, "소리": 1, "가사가 이어서 겹치는 조각": 0, "가장 긴 겹침(글자)": 0}
    assert o["V-dev·N-sealJ"]["곡"] == 1 and not any(o["N-dev·N-seal"].values()) and not any(o["J-dev·J-seal"].values())


def test_t125_the_record_holds_no_names_or_words(made):
    text = json.dumps(made, ensure_ascii=False)
    assert "노래" not in text and "가나다" not in text and "zebras" not in text
    assert made["sets"]["N-seal"]["clips"] == 2 and made["sets"]["N-seal"]["singers"] == 2


def test_t125_the_sealed_sets_share_no_song_sound_or_words_with_what_was_tuned_on():
    o = json.loads(RECORD.read_text(encoding="utf-8"))["overlap"]
    seals = ("N-seal", "N-sealJ", "J-seal")
    seen = {k: v for k, v in o.items() if any(s in k.split("·") for s in seals)}
    assert len(seen) >= 12
    for k, v in seen.items():
        assert (v["곡"], v["소리"]) == (0, 0), k
        # 영어 12글자는 흔한 말 서너 낱말이다. 같은 노래라면 수십 글자가 이어서 같다. 가장 긴 것이 18글자였다
        assert v["가장 긴 겹침(글자)"] <= 18 and ("J-" in k or v["가사가 이어서 겹치는 조각"] == 0), k
