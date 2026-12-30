"""인식 모델 어댑터 (v0.8.0, T98·T99의 계약). 여기의 모델은 무작위 값이거나 흉내다. 실제 추론의 근거로 세지 않는다 (docs/eval_v080/recognizers.md)."""

import json
import struct
import sys
from dataclasses import replace

import numpy as np
import pytest

from amp.lyrics import budget as BG
from amp.lyrics import engine as LE
from amp.lyrics import recognizers as RC
from amp.lyrics.asr import AsrError, phrase_clips

DIMS = {"n_mels": 80, "n_audio_ctx": 1500, "n_audio_state": 32, "n_audio_head": 2, "n_audio_layer": 2, "n_vocab": 51865, "n_text_ctx": 448, "n_text_state": 32, "n_text_head": 2, "n_text_layer": 2}


def save(path, table: dict) -> None:
    """safetensors 파일을 손으로 쓴다: {이름: numpy float32}."""
    head, at, body = {}, 0, []
    for k, v in table.items():
        b = np.ascontiguousarray(v, np.float32).tobytes()
        head[k] = {"dtype": "F32", "shape": list(v.shape), "data_offsets": [at, at + len(b)]}
        at += len(b)
        body.append(b)
    h = json.dumps(head).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(body))


def hf_config(d=DIMS) -> dict:
    return {"model_type": "whisper", "num_mel_bins": d["n_mels"], "max_source_positions": d["n_audio_ctx"], "d_model": d["n_audio_state"], "encoder_attention_heads": d["n_audio_head"], "encoder_layers": d["n_audio_layer"],
            "vocab_size": d["n_vocab"], "max_target_positions": d["n_text_ctx"], "decoder_attention_heads": d["n_text_head"], "decoder_layers": d["n_text_layer"]}


@pytest.fixture
def tiny(tmp_path):
    """무작위 값의 작은 Whisper를 transformers 형식의 폴더로 적은 것. (원래 모델, 폴더)"""
    torch = pytest.importorskip("torch")
    whisper = pytest.importorskip("whisper")
    from whisper.model import ModelDimensions

    torch.manual_seed(1)
    m = whisper.model.Whisper(ModelDimensions(**DIMS))
    torch.nn.init.normal_(m.decoder.positional_embedding, std=0.02)  # Whisper는 이 값을 채우지 않고 만든다. 그 메모리에 NaN이 있으면 같은 모델끼리도 다르다고 나온다
    assert all(torch.isfinite(p).all() for p in m.parameters())
    state = {k: v.detach().numpy() for k, v in m.state_dict().items() if "alignment" not in k and "mask" not in k}
    d = tmp_path / "노래 모델"
    d.mkdir()
    names = RC.hf_names(DIMS)
    assert set(names.values()) == set(state)  # 이름표가 whisper의 값과 하나도 빠짐없이 맞는다
    save(d / "model.safetensors", {old: state[new] for old, new in names.items()} | {"proj_out.weight": state["decoder.token_embedding.weight"]})
    (d / "config.json").write_text(json.dumps(hf_config()), encoding="utf-8")
    return m, d


def test_folder_of_a_fine_tuned_whisper_gives_the_same_numbers_as_the_original(tiny):
    import torch

    from amp.lyrics import whisper_local

    m, d = tiny
    st = RC.check(RC.Choice(RC.WHISPER_LOCAL, str(d)))
    assert st.ok and st.dims == DIMS and st.fingerprint
    n = whisper_local.load(str(d), "cpu").eval()
    mel, tok = torch.randn(1, 80, 3000), torch.tensor([[50258, 50264, 50359]])
    with torch.no_grad():
        assert torch.equal(m.eval()(mel, tok), n(mel, tok))
    assert n.alignment_heads.to_dense().sum() == 2  # 뒤쪽 절반
    (d / "generation_config.json").write_text(json.dumps({"alignment_heads": [[0, 1]]}), encoding="utf-8")
    assert whisper_local.load(str(d), "cpu").alignment_heads.to_dense().nonzero().tolist() == [[0, 1]]


def test_openai_file_is_read_and_other_files_are_refused(tiny, tmp_path):
    import torch

    from amp.lyrics import whisper_local

    m, _d = tiny
    p = tmp_path / "a.pt"
    torch.save({"dims": DIMS, "model_state_dict": {k: v for k, v in m.state_dict().items() if "alignment" not in k}}, p)
    assert torch.equal(whisper_local.load(str(p), "cpu").decoder.token_embedding.weight, m.decoder.token_embedding.weight)
    torch.save({"weights": 1}, p)
    with pytest.raises(AsrError) as e:
        whisper_local.load(str(p), "cpu")
    assert e.value.code == "model_damaged"


@pytest.mark.parametrize(("change", "state", "word"), [
    (lambda d: (d / "config.json").unlink(), RC.MISSING, "config.json"),
    (lambda d: (d / "config.json").write_text("{", encoding="utf-8"), RC.BROKEN, "읽지 못했습니다"),
    (lambda d: (d / "config.json").write_text(json.dumps(hf_config() | {"model_type": "wav2vec2"}), encoding="utf-8"), RC.BROKEN, "wav2vec2"),
    (lambda d: (d / "config.json").write_text(json.dumps(hf_config() | {"decoder_layers": 3}), encoding="utf-8"), RC.BROKEN, "없는 값"),
    (lambda d: (d / "config.json").write_text(json.dumps(hf_config() | {"decoder_layers": 1}), encoding="utf-8"), RC.BROKEN, "Whisper에 없는 값"),
    (lambda d: (d / "model.safetensors").write_bytes((d / "model.safetensors").read_bytes()[:-1000]), RC.BROKEN, "끊겼을"),
    (lambda d: ((d / "model.safetensors").unlink(), (d / "model.safetensors.index.json").write_text("{}")), RC.MISSING, "조각")])
def test_a_folder_that_cannot_run_says_why(tiny, change, state, word):
    _m, d = tiny
    change(d)
    st = RC.check(RC.Choice(RC.WHISPER_LOCAL, str(d)))
    assert st.state == state and word in st.why, st
    with pytest.raises(AsrError) as e:
        RC.ready(RC.Choice(RC.WHISPER_LOCAL, str(d)))
    assert "바꿔 실행하지 않았습니다" in str(e.value)


@pytest.fixture
def qwen(tmp_path):
    d = tmp_path / "qwen"
    d.mkdir()
    for f in RC.QWEN_FILES:
        (d / f).write_text("{}", encoding="utf-8")
    (d / "config.json").write_text(json.dumps({"model_type": "qwen3_asr", "support_languages": ["Korean", "Japanese", "English"]}), encoding="utf-8")
    save(d / "model.safetensors", {k: np.zeros((2, 2)) for k in RC.QWEN_SHAPE})
    return d


def test_qwen_needs_its_files_and_its_own_python(qwen):
    c = RC.Choice(RC.QWEN3, str(qwen))
    assert RC.check(c).state == RC.NO_ENV and "python" in RC.check(c).why
    c = replace(c, python=sys.executable)
    assert RC.check(c, lambda *_a: ["transformers"]).why == "그 환경에 없는 패키지: transformers"
    assert RC.check(c, lambda *_a: []).ok
    assert "amp" not in RC.missing_modules(sys.executable, ("json",)) and RC.missing_modules(sys.executable, ("json", "없는모듈")) == ["없는모듈"]
    (qwen / "vocab.json").unlink()
    assert RC.check(c, lambda *_a: []).state == RC.MISSING
    assert RC.check(RC.Choice(RC.QWEN3)).state == RC.NOT_SET


# --- 요청에서 결과까지 ---------------------------------------------------------------------------


def request(tmp_path, **k):
    import soundfile as sf

    sf.write(tmp_path / "v.wav", np.zeros(16000 * 4), 16000)
    return LE.LyricsRequest(str(tmp_path / "v.wav"), "보컬 1", str(tmp_path / "cache"), str(tmp_path / "w"), str(tmp_path / "m"), "cpu", "turbo", "ko", budget=BG.DEFAULT, **k)


def fake(answer, calls):
    def runner(command, args, progress, token, numba, **k):
        calls.append((command, args, k))
        (LE.Path(args["out_dir"]) / "asr.json").write_text(json.dumps(answer), encoding="utf-8")
        return {}

    return LE.LyricsEngine(runner)


GOOD = {"model": RC.QWEN3, "model_version": "0.6B", "language": "ko", "device": "cpu", "segments": [{"start": 0.5, "end": 3.0, "text": "시험 가사", "words": [], "avg_logprob": None}], "stats": {"audio_s": 4.0, "budget": {}}}


def test_the_chosen_model_runs_in_its_own_python_and_is_kept_apart(tmp_path, qwen, monkeypatch):
    monkeypatch.setattr(RC, "missing_modules", lambda *_a: [])
    calls = []
    eng = fake(GOOD, calls)
    req = request(tmp_path, recognizer=RC.Choice(RC.QWEN3, str(qwen), sys.executable))
    rec, reused = eng.recognize(req)
    assert not reused and rec.model == RC.QWEN3 and rec.segments[0].words == () and "단어 시각과 확신 값을 내지 않습니다" in rec.warnings[0]
    assert calls[0][2] == {"python": sys.executable} and calls[0][1]["recognizer"] == {"key": RC.QWEN3, "path": str(qwen)}
    assert eng.recognize(req)[1]  # 같은 파일이면 다시 쓴다
    eng.recognize(replace(req, recognizer=None))  # 기본 Whisper의 결과와 섞이지 않는다
    assert len(calls) == 2 and "recognizer" not in calls[1][1] and calls[1][2] == {}
    save(qwen / "model.safetensors", {k: np.ones((2, 2)) for k in RC.QWEN_SHAPE})
    assert not eng.recognize(req)[1]  # 가중치가 바뀌면 다시 한다


def test_the_default_model_leaves_the_request_as_it_was(tmp_path):
    calls = []
    fake(GOOD, calls).recognize(request(tmp_path, recognizer=RC.Choice(RC.WHISPER)))
    assert set(calls[0][1]) == {"input", "out_dir", "model", "language", "device", "download_root", "no_vocal_ranges", "budget", "limit_s"} and calls[0][2] == {}


@pytest.mark.parametrize("change", [
    lambda r: r.pop("segments"), lambda r: r["segments"][0].pop("start"), lambda r: r["segments"][0].update(end=0.1), lambda r: r["segments"][0].update(end=99.0), lambda r: r["segments"][0].update(start=float("nan")),
    lambda r: r["segments"][0].update(words=[{"text": "시험", "start": 0.5, "end": 1.0, "probability": 0.9}]),  # 시각을 내지 않는 모델의 단어 시각은 지어낸 것이다
    lambda r: r["segments"].append({"start": 0.0, "end": 0.2, "text": "앞", "words": []}) or r["segments"].insert(0, {"start": 3.5, "end": 3.9, "text": "뒤", "words": []})])
def test_a_result_that_does_not_hold_together_is_not_made_into_a_draft(change):
    r = json.loads(json.dumps(GOOD))
    change(r)
    with pytest.raises(AsrError) as e:
        RC.validate(r, 4.0, RC.SPECS[RC.QWEN3])
    assert e.value.code == "bad_output"


def test_every_model_says_what_it_can_and_cannot_do():
    for s in RC.SPECS.values():
        got = dict(s.rows())
        assert all(got[k] for k in ("지원 언어", "시각 단위", "확신 값", "취소", "메모리", "노래로 학습", "가중치 이용 조건", "출처"))
    assert not RC.SPECS[RC.WHISPER].experimental and all(s.experimental for k, s in RC.SPECS.items() if k != RC.WHISPER)


def test_language_tag_of_qwen_is_read():
    from amp.lyrics.qwen_asr import parse

    assert parse("language Korean<asr_text> 가나 ", "auto") == ("ko", "가나") and parse("가나", "ko") == ("ko", "가나") and parse("language None<asr_text>", "auto") == ("", "")


# --- 쉼에서 창 나누기 (v0.7.7) --------------------------------------------------------------------


def test_windows_are_cut_at_rests_and_cover_every_sound():
    on = np.zeros(4500, bool)  # 90초
    for a, b in ((1, 9), (9.2, 17), (18.5, 26), (27, 34), (36, 52), (52.4, 60), (75, 80)):
        on[round(a * 50): round(b * 50)] = True
    clips = phrase_clips(on)
    assert all(b - a <= 29.0 for a, b in clips) and all(x[1] <= y[0] for x, y in zip(clips, clips[1:]))
    t = np.arange(4500) / 50
    assert all(any(a <= x < b for a, b in clips) for x in t[on])  # 소리가 있는 때는 하나도 빠지지 않는다
    edges = [b for _a, b in clips[:-1]]
    assert all(not on[round(e * 50) - 5: round(e * 50) + 5].any() for e in edges)  # 창의 끝은 모두 쉼 안이다
    long = np.ones(50 * 40, bool)
    assert phrase_clips(long) == [(0.0, 40.0)] and phrase_clips(np.zeros(100, bool)) == []


def test_qwen_names_the_package_that_is_missing(monkeypatch):
    """고른 환경에 패키지가 없으면 이름을 말하고 멈춘다. 앱의 환경에는 이 패키지들이 없다."""
    pytest.importorskip("torch")
    from amp.lyrics import qwen_asr as Q

    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(AsrError) as e:
        Q.transcribe(np.zeros(16000, np.float32), path="없음", language="ko", device="cpu", report=lambda *a: None)
    assert e.value.code == "missing_dependency" and "transformers 패키지가 없습니다" in str(e.value)


@pytest.mark.parametrize("lang", ["ko", "ja", "en"])
def test_t120_every_language_is_compared_under_the_same_conditions(tmp_path, qwen, monkeypatch, lang):
    """언어마다 바뀌는 것은 언어 칸 하나다. 있는 가사를 인식 모델에 넘기는 칸은 없다. 모델을 바꾼 결과는 따로 보관하고 표에서 어느 모델인지 알 수 있다 (T120)."""
    monkeypatch.setattr(RC, "missing_modules", lambda *_a: [])
    calls = []
    eng = fake({**GOOD, "language": lang}, calls)
    base = replace(request(tmp_path), language=lang)
    eng.recognize(base)
    plain = {k: v for k, v in calls[0][1].items() if k not in ("input", "out_dir", "language", "download_root")}
    other = []
    (tmp_path / "x").mkdir()
    fake({**GOOD, "language": "ko"}, other).recognize(replace(request(tmp_path / "x"), language="ko"))
    assert calls[0][1]["language"] == lang and plain == {k: other[0][1][k] for k in plain}
    assert not any("lyric" in k or "prompt" in k or "text" in k for k in calls[0][1])
    rec, reused = eng.recognize(replace(base, recognizer=RC.Choice(RC.QWEN3, str(qwen), sys.executable)))
    assert not reused and rec.model == RC.QWEN3 and len(calls) == 2
    assert eng.recognize(base)[1] and len(calls) == 2  # 앞의 결과는 그대로 남아 있어 나란히 견준다
