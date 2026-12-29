"""메인 보컬의 분석이 앞 판과 같은지 값으로 견준다 (v0.9.9, T154). 두 판의 코드를 각각 다른 프로세스에서 돌린다.

    python docs/eval_v100/same_analysis.py <앞 판의 소스 폴더> [--audio 음원…] --out docs/eval_v100/results/same_analysis.json

합성 노래와 --audio로 준 음원에서 (1) 분리한 파일 가져오기 (2) 분리 없이 분석 (3) 가져온 분리 결과로 분석을 하고, 소리 표본, 피치 곡선, 음표, 템포의 지문을 견준다.
결과에는 음원의 이름과 경로를 적지 않는다."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def child(src: str, songs: list[str], work: Path) -> None:
    sys.path.insert(0, src)
    import numpy as np
    import soundfile as sf

    import amp
    from amp.audio.decoder import load_audio
    from amp.engine import stem_import, stems
    from amp.engine.settings import AnalysisSettings
    from amp.engine.transcription import TranscriptionPipeline, TranscriptionRequest

    assert Path(amp.__file__).is_relative_to(src)
    h = lambda *a: hashlib.sha256(b"".join(np.ascontiguousarray(x).tobytes() for x in a)).hexdigest()[:16]  # noqa: E731
    rows = []
    for k, path in enumerate(songs):
        audio, row = load_audio(path), {"seconds": 0.0}
        row["seconds"] = round(audio.duration, 1)
        d = work / f"s{k}"
        d.mkdir()
        voice, both = str(d / "v.wav"), (None, str(d / "i.wav"))[k % 2]  # 짝수 번째는 보컬만, 홀수 번째는 반주까지. 시작을 300표본 늦춘다
        late = np.concatenate([np.zeros((300, audio.channels), np.float32), audio.samples])[:len(audio.samples)]
        sf.write(voice, late * 0.7, audio.sample_rate, subtype="PCM_24")
        if both:
            sf.write(both, late * 0.3, audio.sample_rate, subtype="PCM_24")
        v, i, rep = stem_import.prepare(audio, voice, both)
        row["import"] = [h(v.samples), h(i.samples), rep.lag_ms, rep.residual_db, rep.correlation]
        sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        man = stem_import.write_stems(d / "stems", v, i, sha, rep, voice, both)
        row["stems"] = [h(a.samples) for a in stems.load(d / "stems", man).values()]
        for kind, sep in (("분리 없이", "none"), ("가져온 결과", "htdemucs")):
            req = TranscriptionRequest(audio=audio, source_path=path, source_sha256=sha, settings=AnalysisSettings(separation=sep, use_cache=False), stems_dir=str(d / "stems") if sep != "none" else None)
            out = TranscriptionPipeline().run(req)
            r, c = out.result, out.result.pitch_curve
            row[kind] = {"notes": len(r.notes), "notes_sha": hashlib.sha256(repr([(n.start, n.end, n.pitch, n.velocity) for n in r.notes]).encode()).hexdigest()[:16], "f0": h(c.f0_hz, c.confidence),
                         "tempo": repr(r.tempo)[:200], "presence": (r.models["separation"].params or {}).get("presence")}
        rows.append(row)
    print("RESULT " + json.dumps({"version": amp.__version__, "rows": rows}, ensure_ascii=False), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("old")
    ap.add_argument("--audio", nargs="*", default=[])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--work", type=Path)
    a = ap.parse_args()
    if a.child:
        child(a.old, a.audio, a.work)
        return 0
    with tempfile.TemporaryDirectory(prefix="같은지 ") as tmp:
        sys.path.insert(0, str(ROOT))
        from amp.devtools.long_run import write_song

        songs, got = [str(write_song(Path(tmp), 0.5)[0]), *a.audio], []
        for n, src in enumerate((str(Path(a.old).resolve()), str(ROOT))):
            w = Path(tmp) / f"w{n}"
            w.mkdir()
            p = subprocess.run([sys.executable, __file__, src, "--child", "--work", str(w), "--audio", *songs], env=os.environ | {"PYTHONPATH": src}, capture_output=True, text=True, check=False)
            line = next((x for x in p.stdout.splitlines() if x.startswith("RESULT ")), None)
            if line is None:
                print(p.stderr[-1500:])
                return 2
            got.append(json.loads(line[7:]))
    old, new = got
    bad = [f"{k}번 {key}" for k, (x, y) in enumerate(zip(old["rows"], new["rows"])) for key in x if x[key] != y[key]]
    rep = {"old": old["version"], "new": new["version"], "songs": len(songs), "compared": sum(len(r) - 1 for r in new["rows"]), "different": bad, "rows": new["rows"]}
    if a.out:
        a.out.write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{old['version']} → {new['version']}: 곡 {len(songs)}개, 견준 것 {rep['compared']}개, 다른 것 {len(bad)}개", *bad, sep="\n")
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
