"""T55·T60: 실제 가중치로 분리한 결과의 30초 경계를 앱의 길로 고친다 (v0.7.5.2). 개발 자료의 첫 곡 앞 34초이고 클릭이 나는 것을 아는 자리다. 독립 평가가 아니다.

test_vespa_model.py와 같은 환경 변수에 두 폴더를 지정할 때만 돈다."""

import os

import numpy as np
import pytest
import soundfile as sf

from amp.devtools import voice_patch_cases as PC
from amp.devtools import voice_patch_eval as PE
from amp.engine import worker_client
from amp.engine.harmony import patches as P
from amp.engine.harmony import repair as RP
from amp.engine.harmony import separate as SP
from amp.engine.pitch_runs import PitchInput
from amp.export import separated_export as X
from amp.project import separation_fix as SF
from amp.project import separation_store as SS

T, H = (os.environ.get(f"SONATLAS_VESPA_{k}_DIR", "") for k in ("TRANSCRIBER", "HEAD"))
SR = 44100


@pytest.mark.skipif(not (T and H), reason="SONATLAS_VESPA_TRANSCRIBER_DIR와 SONATLAS_VESPA_HEAD_DIR에 폴더를 지정하면 실제 가중치로 돌린다")
def test_a_real_click_is_removed_without_running_the_model_again(tmp_path, monkeypatch):
    from amp.devtools import voice_sep_eval as SE

    y = np.ascontiguousarray(PC.make("dev", 0).y[: 34 * SR]).astype(np.float32)
    wav = tmp_path / "보컬.wav"
    sf.write(wav, y, SR, subtype="FLOAT")
    inp = PitchInput(str(wav), "vocals", "stems:x", "h", "0" * 64, len(y) / SR, "보컬")
    s = SP.run_separation(inp, 0.0, 34.0, tmp_path / "harmony", worker_client.run_worker, T, H, "cpu", numba_cache_dir=str(tmp_path / "numba"))
    was = {f.name: f.read_bytes() for f in s.folder.iterdir()}
    at, = RP.bounds_of(s)
    assert at == 1_323_008 and any(P.click(s.read(i), at, SR) >= 3 for i in range(5))
    monkeypatch.setattr(worker_client, "_run_once", lambda *a, **k: pytest.fail("모델을 다시 불렀다"))
    out = RP.run(s)
    f = SF.load(SS.load(s.folder))
    assert out.count(P.APPLIED) >= 1 and {n: (s.folder / n).read_bytes() for n in was} == was
    for i in range(5):
        a, b = s.read(i), f.read(i)
        k = np.flatnonzero(a != b)
        assert P.click(b, at, SR) < 3 and (not len(k) or at - 1024 <= k[0] and k[-1] < at + 1024)
    doc = X.export(f, X.items(f.slots, [], {}, True), tmp_path / "wav")
    assert all(np.array_equal(sf.read(tmp_path / "wav" / q["file"], dtype="float32")[0], f.read(q["slot"] - 1)) for q in doc["files"])
    # 평가 도구가 만든 후보와 같은 소리인가
    monkeypatch.undo()
    base = PE.base_of(SE.network(), y, SR, ())
    est, ps, _log, _t = PE.patched(base, y, next(iter(PE.CANDIDATES.values())), SR)
    assert [(p.slot, p.at, p.start, p.end) for p in ps] == [(p["slot"], p["at"], p["from"], p["to"]) for p in f.patches]
    assert max(np.abs(est[i] - f.read(i)).max() for i in range(5)) < 1e-5
