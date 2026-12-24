"""0.7.4.1과 같은 옵션으로 만든 내보내기의 해시 목록. 기준 파일(tests/data/legacy_exports_0741.json)은 0.7.4.1 코드로 이 스크립트를 돌려 만들었다.

기준을 다시 만들 때: 0.7.4.1 소스 트리를 PYTHONPATH에 두고 `python tests/legacy_exports.py 출력.json`. 새 코드로 덮어쓰면 뜻이 없다.
"""

import hashlib
import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

from amp.export import formats as F
from amp.export import harmony_export as X
from amp.export import ufdata, ustx
from amp.export.common import ExportOptions
from amp.export.synth_prep import SynthPrep

PREPS = {"off": None, "on": SynthPrep(), "grid": SynthPrep(grid_beats=0.25), "keep0": SynthPrep(keep_edited=False),
         "nosplit": SynthPrep(split_syllables=False, legato_gap_s=0.1, min_note_s=0.06, align_bars=False)}


def hashes() -> dict[str, str]:
    from tests.export_songs import normalized, region, song

    out = {}
    h = lambda b: hashlib.sha256(normalized(b)).hexdigest()[:16]  # noqa: E731
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        p = song(0)
        for name, sp in PREPS.items():
            for pitch in ("none", "detailed"):
                o = ExportOptions(pitch=pitch, synth=sp, transpose=-2 if name == "grid" else 0)
                F.export_midi(p, str(d / "a.mid"), o)
                ufdata.export(p, str(d / "a.ufdata"), o)
                out[f"midi/{name}/{pitch}"] = h((d / "a.mid").read_bytes())
                out[f"ufdata/{name}/{pitch}"] = h((d / "a.ufdata").read_bytes())
        for pitch in ("none", "simple", "detailed"):
            o = ExportOptions(pitch=pitch, range=(3.1, 11.7) if pitch == "simple" else None)
            ustx.export(p, str(d / "a.ustx"), o)
            F.export_json(p, str(d / "a.json"), o)
            out[f"ustx/{pitch}"] = h((d / "a.ustx").read_bytes())
            out[f"json/{pitch}"] = h((d / "a.json").read_bytes())
        F.export_musicxml(p, str(d / "a.musicxml"), ExportOptions(), title="곡")
        F.export_csv(p, str(d / "a.csv"), ExportOptions())
        F.export_lrc(p, str(d / "a.lrc"), ExportOptions(lrc_words=True), title="곡")
        for f in ("a.musicxml", "a.csv", "a-syllables.csv", "a.lrc"):
            out[f] = h((d / f).read_bytes())
    reg, tempo, dur = region(0)
    for name in ("off", "on", "grid"):
        for tl in (X.ORIGINAL, X.REGION):
            pr = X.prepare(reg, tempo, X.HarmonyExportOptions(timeline=tl, pitch="detailed", synth=PREPS[name]), dur, "곡")
            for fmt in ("midi", "ustx", "ufdata") + (("musicxml", "json", "csv") if name == "off" else ()):
                for f in X.build(pr, fmt) + X.build(replace(pr, title="곡 1"), fmt, pr.voices[:1]):
                    out[f"harmony/{name}/{tl}/{f.path}"] = h(f.data)
    return out


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    Path(sys.argv[1]).write_text(json.dumps(hashes(), indent=1, sort_keys=True) + "\n", encoding="utf-8")
