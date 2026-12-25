"""실제 보컬 평가 도구 (v0.7.4.5, T22): 등록·검사·채점 경로. 여기 소리는 합성음이다. 실제 보컬의 성능을 말해 주지 않는다."""

import csv
import json

import numpy as np
import pytest
import soundfile as sf

from amp.devtools import harmony_eval as H
from amp.devtools import harmony_link_eval as L
from amp.devtools import harmony_real_eval as R
from amp.devtools import harmony_track_eval as TE
from amp.devtools.synth import SR, sung

UP, LOW = ((0.3, 1.2, 72), (1.3, 2.2, 74), (2.6, 3.8, 71)), ((0.3, 1.2, 64), (1.3, 2.2, 62), (2.6, 3.8, 67))


def make(root, song="곡01", split="dev", original="녹음01", sr=SR, shift=0.0, f0=True, notes=True, **more):
    d = root / song
    d.mkdir(parents=True, exist_ok=True)
    parts, voices = [], []
    for name, mel in (("위", UP), ("아래", LOW)):
        y = sung(list(mel), 4.0, vibrato_cents=20 if name == "위" else 5)
        parts.append(y)
        n = int(shift * SR)
        sf.write(d / f"{name}.wav", np.concatenate([np.zeros(n, np.float32), y])[: len(y)] if n else y, SR)
        v = {"name": name, "stem": f"{song}/{name}.wav", "offset": 0.0}
        if f0:
            with open(d / f"{name}_f0.csv", "w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f)
                w.writerow(["시간", "Hz"])
                for t in np.arange(0, 4.0, 0.01):
                    p = next((p for s, e, p in mel if s <= t < e), None)
                    w.writerow([f"{t:.2f}", 0 if p is None else 440 * 2 ** ((p - 69) / 12)])
            v |= {"f0": f"{song}/{name}_f0.csv", "f0_source": "manual"}
        if notes:
            (d / f"{name}_n.csv").write_text("시작,끝,음\n" + "".join(f"{s},{e},{p}\n" for s, e, p in mel), encoding="utf-8")
            v |= {"notes": f"{song}/{name}_n.csv", "notes_source": "manual"}
        voices.append(v)
    y = sum(parts)
    if sr != SR:
        n = int(len(y) / SR * sr)
        y = np.interp(np.arange(n) / sr, np.arange(len(y)) / SR, y)
    sf.write(d / "합창.wav", 0.6 * y / np.abs(y).max(), sr)
    return {"song": song, "split": split, "original": original, "permission": "시험용 합성음", "in_training": "no",
            "excerpts": [{"id": "1", "mix": f"{song}/합창.wav", "start": 0.0, "end": 4.0, "voices": voices}], **more}


def errors(reg, root):
    return [x["text"] for x in R.check(reg, root) if x["level"] == "error"]


def test_init_writes_an_empty_registry_and_run_says_unverifiable(tmp_path, capsys):
    p = R.init(tmp_path / "자료 폴더")
    assert R.load(p) == R.EMPTY and (p.parent / ".gitignore").read_text() == "*\n"
    with pytest.raises(FileExistsError):
        R.init(p.parent)
    assert R.main(["run", str(p)]) == 2 and "검증 불가" in capsys.readouterr().out
    ex = R.load(p.parent / "songs_예시.json")
    assert any("permission" in t for t in errors(ex, tmp_path))  # 예시를 그대로 실행할 수는 없다


def test_check_finds_missing_permission_split_leak_and_shifted_stem(tmp_path):
    good = make(tmp_path)
    assert errors({"version": 1, "songs": [good]}, tmp_path) == []
    assert any("권한" in t for t in errors({"version": 1, "songs": [{**good, "permission": " "}]}, tmp_path))
    twin = make(tmp_path, "곡02", "final", "녹음01")
    got = errors({"version": 1, "songs": [good, twin]}, tmp_path)
    assert any("같은 원본 녹음" in t for t in got) and any("내용이 같은" in t for t in got)
    late = make(tmp_path, "곡03", original="녹음03", shift=0.12)
    assert any("120ms 늦습니다" in t for t in errors({"version": 1, "songs": [late]}, tmp_path))
    fixed = json.loads(json.dumps(late))
    for v in fixed["excerpts"][0]["voices"]:
        v["offset"], v["f0"], v["notes"] = -0.12, "", ""
    fixed["excerpts"][0]["end"] = 3.85
    assert errors({"version": 1, "songs": [fixed]}, tmp_path) == []


def test_check_reports_length_rate_and_unreadable_annotation(tmp_path):
    s = make(tmp_path)
    x = s["excerpts"][0]
    assert any("벗어납니다" in t for t in errors({"version": 1, "songs": [{**s, "excerpts": [{**x, "end": 9.0}]}]}, tmp_path))
    low = make(tmp_path, "낮은", original="낮은", sr=8000)
    assert any("8000Hz" in t for t in errors({"version": 1, "songs": [low]}, tmp_path))
    (tmp_path / "곡01" / "위_f0.csv").write_text("0.0,440\n0.5,가나\n", encoding="utf-8")
    (tmp_path / "곡01" / "아래_n.csv").write_text("2.0,1.0,60\n", encoding="utf-8")
    got = errors({"version": 1, "songs": [s]}, tmp_path)
    assert any("2번째 줄" in t for t in got) and any("끝이 시작보다" in t for t in got)


def test_run_scores_both_columns_on_the_same_input_without_paths(tmp_path, capsys):
    songs = [make(tmp_path), make(tmp_path, "곡02", original="녹음02", sr=48000, notes=False)]
    reg = tmp_path / "songs.json"
    reg.write_text(json.dumps({"version": 1, "songs": songs}, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "결과.json"
    assert R.main(["run", str(reg), "--out", str(out)]) == 0
    text, d = capsys.readouterr().out, json.loads(out.read_text(encoding="utf-8"))
    assert [(r["song"], r["column"]) for r in d["cases"]] == [(s, c) for s in ("곡01", "곡02") for c in R.COLUMNS]
    assert "n_ref" in d["cases"][0] and "n_ref" not in d["cases"][2] and d["cases"][2]["sample_rate"] == 48000 and d["cases"][2]["dur"] == 4.0
    assert str(tmp_path) not in out.read_text(encoding="utf-8") + text and len(d["registry_sha256"]) == 64 and set(d["versions"]) == set(R.COLUMNS)
    assert "기본 방식 변경: 이 결과와 별도로 정한다" in text and "곡 2개로 적음" in text and all(r["tp"] > 300 for r in d["cases"])
    assert R.main(["run", str(reg), "--split", "final"]) == 2  # final에 자료가 없으면 dev로 대신하지 않는다


def test_reference_from_stem_when_no_annotation(tmp_path):
    s = make(tmp_path, f0=False, notes=False)
    c = R.case_of(s, s["excerpts"][0], tmp_path)
    assert c.info["f0"] == ["derived"] and c.info["notes"] == [] and abs(1200 * np.log2(np.nanmedian(c.refs[0][40:110]) / 523.25)) < 40


def test_swap_in_the_middle_is_penalized_by_the_fixed_assignment():
    """구간 전체에서 대응을 고정하므로 중간에 바뀐 뒤는 모두 감점된다 (명세 3장)."""
    T = 800
    a, b = np.full(T, 440.0), np.full(T, 330.0)
    c = TE.Case("고정", "dev", np.zeros(int(T / 100 * TE.SR), np.float32), [a, b], [[], []])
    z = [np.zeros(T, int)] * 2
    same = TE.score(TE.Out([a, b], z, [[], []]), c)
    cut = 500
    swapped = [np.r_[a[:cut], b[cut:]], np.r_[b[:cut], a[cut:]]]
    got = TE.score(TE.Out(swapped, z, [[], []]), c)
    assert same["acc_n"] == same["acc_d"] == 2 * T
    assert got["acc_n"] == 2 * cut and got["tp"] == same["tp"]  # 피치만 보면 만점이다
    assert L.score([a, b], swapped, [], T)["truth"] == 1
    assert H.aggregate([{**got}])["voice_accuracy"] == round(cut / T, 3)


def test_songs_are_the_sample_not_frames():
    """한 곡을 백 구간으로 잘라도 표본은 하나다."""
    row = {"win_n": 5, "win_d": 10, "truth": 2, "tp": 80, "fp": 10, "fn": 10, "acc_n": 50, "acc_d": 100}
    a = [{"song": "x", **row} for _ in range(100)]
    b = [{"song": "x", **row, "win_n": 9, "truth": 0} for _ in range(100)]
    p = R.paired(a, b)
    assert p["교차 구간 배정"]["low"] == p["교차 구간 배정"]["high"] and p["교차 구간 배정"]["up"] == 1 and p["음표 시작·끝 F1"] is None
    v = dict(R.judge(p, 1))
    assert "곡 1개로 적음" in v["교차 구간 배정 상승"] and v["음표 시작·끝 F1 유지"].startswith("판정 불가") and v["전체 피치 F1 유지"].startswith("유지")
    mixed = R.paired([{"song": s, **row} for s in "abcdef"], [{"song": s, **row, "truth": 2 + d} for s, d in zip("abcdef", (3, -2, 1, -1, 2, -2))])
    assert dict(R.judge(mixed, 6))["성부 쌍 뒤바뀜 감소"] == "차이를 확인하지 못함"
