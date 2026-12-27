"""실제 Whisper·MMS_FA 가중치로 성부 하나를 끝까지 (v0.7.6: T63~T65의 실제 모델 부분).

보관한 분리 파형 → 인식 초안 → 저장 → 다시 열기 → 작업본에 넣기 → 정답 가사로 바꿔 시간만 맞추기 → 저장·다시 열기. 가중치와 음원이 없으면 건너뛴다. 내려받지 않는다.

    SONATLAS_LYRICS_MODELS  whisper/와 lyrics_align/이 든 폴더
    SONATLAS_LYRICS_SCENE   docs/eval_v076/evaluate.py build·separate로 만든 장면 하나 (예: <작업 폴더>/dev/03)

음원은 합성 노래다. 통과했다는 것은 길이 이어진다는 뜻이고 사람 노래의 정확도가 아니다."""

import os
import pickle
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from amp.engine.harmony import lyric_plan as LP
from amp.engine.harmony import state as ST
from amp.engine.harmony import voice_input as VI
from amp.engine.harmony import voice_lyrics as VLY
from amp.engine.worker_client import run_worker
from amp.lyrics import engine as LE
from amp.lyrics import guard as GD
from amp.lyrics.model import LyricsState
from amp.project import harmony_io as HIO
from amp.project import separation_store as SS
from amp.project import voice_lyrics as VS

MODELS, SCENE = (Path(os.environ[k]) if os.environ.get(k) else None for k in ("SONATLAS_LYRICS_MODELS", "SONATLAS_LYRICS_SCENE"))
pytestmark = pytest.mark.skipif(MODELS is None or SCENE is None or not (SCENE / "voices.pkl").is_file(), reason="Whisper·MMS_FA 가중치와 합성 장면이 필요합니다")


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    eval_dir = Path(__file__).resolve().parents[1] / "docs" / "eval_v076"
    sys.path.insert(0, str(eval_dir))
    try:
        import evaluate as EV

        vs = pickle.loads((SCENE / "voices.pkl").read_bytes())  # noqa: S301 - evaluate.py build가 만든 파일이다
        root = tmp_path_factory.mktemp("real")
        shutil.copytree(SCENE / "harmony", root / "harmony")
        s = SS.listing(root / "harmony")[0]
        region = EV.region_of(vs, len(vs[0].wave) / s.sample_rate)
        mapping, _corr = EV.slot_map(s, vs)
    finally:
        sys.path.remove(str(eval_dir))
    return root, vs, s, region, mapping


class Counting:
    def __init__(self):
        self.calls = []

    def __call__(self, command, args, *rest):
        self.calls.append(command)
        assert command == "ctc_align" or args["allow_download"] is False
        return run_worker(command, args, *rest)


def test_real_models_from_stored_slot_to_reopened_project(world):
    root, vs, s, region, mapping = world
    harmony, v = root / "harmony", region.voices[0]
    files = {p: p.stat().st_mtime_ns for p in MODELS.rglob("*") if p.is_file()}
    slots = {p.name: p.read_bytes() for p in s.folder.glob("*.wav")}
    lang = vs[0].lines[0][0]
    opt = VLY.Options(str(MODELS / "whisper"), str(MODELS / "lyrics_align"), str(root / "cache"), language=lang, model="turbo", device="cpu")
    inp = VI.resolve(region, v.voice_id, s, {"voices": mapping, "auto": False})
    inp = replace(inp, confirmed=True)  # 짝은 정답 파형과의 상관으로 정했다
    r = Counting()
    d = VS.put(harmony, VLY.recognize(inp, v, region, opt, engine=LE.LyricsEngine(r)))
    assert r.calls.count("asr") == 1 and "emissions" in r.calls
    assert not d.lyrics.text.is_empty and d.input["sha256"] == s.slots[inp.slot]["sha256"] and d.info["recognizer"] == "whisper-turbo"
    lines = d.lyrics.text.lines
    assert all(inp.start <= it["line_start"] < it["line_end"] <= inp.end + 0.5 for it in d.items)

    state = ST.HarmonyState((region,), region.region_id)
    HIO.save(harmony, state)
    warnings = []
    region = HIO.load(harmony, warnings).region(region.region_id)
    assert not warnings
    d = VS.listing(harmony, region.region_id)[0]
    plan = LP.make(d, region)
    new = LP.apply(plan, region, [x.key for x in plan.rows if x.selectable])
    assert len(new.voice(v.voice_id).lyrics.text.lines) == len(lines) and new.voice(v.voice_id).notes == region.voice(v.voice_id).notes

    truth = "\n".join(x[1] for x in vs[0].lines)  # 틀린 글자를 사용자가 고쳤다
    typed = GD.set_text(LyricsState(), truth)
    new = new.with_voice(replace(new.voice(v.voice_id), lyrics=typed))
    r = Counting()
    a = VS.put(harmony, VLY.align(inp, new.voice(v.voice_id), new, opt, engine=LE.LyricsEngine(r)))
    assert "asr" not in r.calls and [x.id for x in a.lyrics.text.syllables] == [x.id for x in typed.text.syllables]
    plan = LP.make(a, new)
    done = LP.apply(plan, new, [x.key for x in plan.rows if x.selectable])
    HIO.save(harmony, ST.HarmonyState((done,), done.region_id))
    back = HIO.load(harmony, warnings).region(done.region_id).voice(v.voice_id).lyrics
    assert not warnings and back.text.text == typed.text.text and back.guard.raw == typed.guard.raw
    got = [back.alignment.timing(x.id).start for x in back.text.syllables if back.alignment.timing(x.id).aligned]
    assert got == sorted(got) and len(got) >= 0.8 * len(back.text.syllables)
    first = [ln[2] for ln in vs[0].lines]  # 줄의 첫 소리는 정답 근처다. 시간축을 두 번 바꾸면 여기서 어긋난다
    near = [min(abs(t - x) for t in got) for x in first]
    assert float(np.median(near)) < 0.3, near

    r = Counting()
    VLY.align(inp, new.voice(v.voice_id), new, opt, engine=LE.LyricsEngine(r))
    assert "emissions" not in r.calls and "asr" not in r.calls  # 같은 소리는 모델을 다시 돌리지 않는다
    assert {p: p.stat().st_mtime_ns for p in MODELS.rglob("*") if p.is_file()} == files  # 아무것도 내려받지 않았다
    assert {p.name: p.read_bytes() for p in s.folder.glob("*.wav")} == slots


def test_real_whisper_gives_the_same_result_when_the_encoder_is_reused(world):
    """같은 창의 인코더 출력을 다시 써도 글자·시각·확률이 비트까지 같다. 확신 문턱을 올려 반드시 온도를 바꿔 다시 디코딩하게 한다."""
    torch = pytest.importorskip("torch")
    from amp.engine.harmony import voice_evidence as VE
    from amp.lyrics import asr

    _root, vs, s, region, mapping = world
    inp = replace(VI.resolve(region, region.voices[0].voice_id, s, {"voices": mapping, "auto": False}), confirmed=True)
    y16 = VE._to16(inp.read(), inp.axis.sample_rate)[: 6 * 16000]
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        model = asr.load_model("large-v3-turbo", "cpu", str(MODELS / "whisper"), allow_download=False)

        def run():
            torch.manual_seed(0)
            return model.transcribe(y16, language=vs[0].lines[0][0], temperature=(0.0, 0.2), logprob_threshold=10.0, sample_len=16, word_timestamps=True, fp16=False,
                                    condition_on_previous_text=False)
        plain, stats, calls = run(), {}, []
        decode = model.decode
        model.decode = lambda *a, **k: (calls.append(1), decode(*a, **k))[1]
        asr._encode_once(model, stats)
        reused = run()
    finally:
        torch.set_num_threads(old)
    assert reused == plain and plain["segments"]
    assert len(calls) >= 2 and stats["encoder_calls"] < len(calls) + 1  # 디코딩 두 번과 단어 시각 한 번에 인코더 두 번
