"""T59·T54의 준비: 사용자가 녹음을 넣었을 때 쓸 명령(harmony_real_eval --fix)이 도는가. 손으로 만든 파형이며 실제 보컬의 결과가 아니다."""

import json
from types import SimpleNamespace as NS

import numpy as np

from amp.devtools import harmony_real_eval as R
from amp.devtools import voice_patch_eval as PE
from amp.devtools import voice_sep_eval as SE
from tests.test_harmony_real_eval import make
from tests.test_voice_patch_eval import SR, song  # noqa: F401
from tests.test_voice_sep_eval import given  # noqa: F401


def test_a_long_excerpt_is_judged_like_the_synthetic_songs(song, monkeypatch):  # noqa: F811
    b, y, stems = song
    calls = []
    monkeypatch.setattr(SE, "network", lambda: None)
    monkeypatch.setattr(PE, "base_of", lambda *a: calls.append(1) or b)
    c = NS(name="곡01 · 1", y=y, info={"sr": SR, "stems": list(stems)})
    r = R.fix_case({"song": "곡01"}, c)
    assert r["methods"]["S0"]["bounds"][0]["clicked"] and not r["methods"]["L1"]["bounds"][0]["clicked"] and r["methods"]["L1"]["changed_outside"] == 0
    assert len(calls) == 1 and R.fixed(c)[0] is b and len(calls) == 1  # 한 구간을 한 번만 분리한다
    text = R.fix_report([r])
    assert "경계 1곳" in text and "잠정 결과" in text and "| 시간 경계 40곳 이상 | 1 | 미달 |" in text and "이어지는 경계" not in text and "nan" not in text
    assert json.loads(json.dumps(r, ensure_ascii=False))["song"] == "곡01"
    assert R.fix_case({"song": "곡01"}, NS(name="", y=y, info={"sr": SR, "stems": None})) is None and "미실행" in R.fix_report([])


def test_the_column_and_the_table_reach_the_command_line(tmp_path, monkeypatch, capsys):
    reg = {"version": 1, "songs": [make(tmp_path, "곡01")]}
    p, out = tmp_path / "songs.json", tmp_path / "결과.json"
    p.write_text(json.dumps(reg, ensure_ascii=False), encoding="utf-8")
    given(monkeypatch)["stems"] = R.case_of(reg["songs"][0], reg["songs"][0]["excerpts"][0], tmp_path).info["stems"]
    monkeypatch.setattr(SE, "network", lambda: None)
    monkeypatch.setattr(SE, "ready", lambda cols: ([c for c in cols if c != "m0tet"], {}))
    monkeypatch.setattr(PE, "base_of", lambda net, y, sr, ctx: PE.Base(SE.separate(y, sr), [], np.zeros((5, 1)), np.zeros(1), {}, {}))
    assert R.main(["run", str(p), "--separation", "--fix", "--out", str(out)]) == 0
    text, doc = capsys.readouterr().out, json.loads(out.read_text(encoding="utf-8"))
    rows = {r["column"]: {k: v for k, v in r.items() if k != "column"} for r in doc["cases"]}
    assert rows[R.FIXED] == rows["vespa_revoice"] and doc["fixes"] == [] and "미실행: 30초가 넘고" in text  # 경계가 없으면 S0와 같다
