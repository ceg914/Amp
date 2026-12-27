"""Qwen3-ASR-0.6B를 실행한다 (v0.8.0, 실험). 따로 만든 Python 환경의 작업 프로세스에서만 불러온다.

공식 패키지(qwen_asr 0.0.6, Apache-2.0)의 모델 코드를 그대로 부르고, 앞뒤만 여기서 한다.
- 이 모델은 시각을 내지 않는다. 소리를 쉼에서 나눠 하나씩 들려주고, 그 구간의 시각을 줄의 시각으로 쓴다. 단어 시각은 만들지 않는다
- 공식 시각 모델(Qwen3-ForcedAligner)은 쓰지 않는다. 음절 시각은 앱의 MMS_FA가 찾는다
- 정해진 폴더에서만 읽고 네트워크를 쓰지 않는다"""

from __future__ import annotations

import sys
import time
import types

import numpy as np

from amp.lyrics.asr import AsrError, frame_activity, is_oom, phrase_clips

SR = 16000
LONGEST_S = 14.0  # 한 번에 들려줄 가장 긴 길이. 짧을수록 줄의 시각이 자세하지만 문맥이 줄어든다 (docs/eval_v080/recognizers.md)
TOKENS_PER_S, TOKENS_MIN = 14, 32  # 노래 1초에 나올 수 있는 토큰의 넉넉한 위 끝. 되풀이에 빠져도 여기서 끝난다
NAMES = {"ko": "Korean", "ja": "Japanese", "en": "English"}
TAG = "<asr_text>"


def _package():
    """qwen_asr의 모델 코드만. 패키지를 그대로 부르면 쓰지 않는 정렬기의 의존성(nagisa, soynlp)까지 찾는다."""
    import importlib.util

    spec = importlib.util.find_spec("qwen_asr") if "qwen_asr" not in sys.modules else None
    if spec is not None:
        pkg = types.ModuleType("qwen_asr")
        pkg.__path__ = list(spec.submodule_search_locations or ())
        pkg.__spec__ = spec
        sys.modules["qwen_asr"] = pkg
    from qwen_asr.core.transformers_backend import Qwen3ASRConfig, Qwen3ASRForConditionalGeneration, Qwen3ASRProcessor

    return Qwen3ASRConfig, Qwen3ASRForConditionalGeneration, Qwen3ASRProcessor


def parse(raw: str, language: str) -> tuple[str, str]:
    """(언어, 글). 언어를 정하지 않으면 모델이 'language Korean<asr_text>글'처럼 언어를 먼저 적는다."""
    s = raw.strip()
    if language != "auto":
        return language, s
    if TAG not in s:
        return "", s
    head, text = s.split(TAG, 1)
    name = head.lower().replace("language", "").strip().split("\n")[0].strip()
    return next((k for k, v in NAMES.items() if v.lower() == name), "" if name in ("", "none") else name[:20]), text.strip()


def transcribe(y16: np.ndarray, *, path: str, language: str, device: str, report, budget=None, limit=None, longest: float = LONGEST_S) -> dict:
    try:
        import torch
        import transformers

        Config, Model, Processor = _package()
    except ImportError as e:
        raise AsrError("missing_dependency", f"고른 Python 환경에 {e.name} 패키지가 없습니다. Qwen3-ASR은 torch, transformers 4.57.6, qwen_asr가 있는 환경에서 돕니다.") from e
    from transformers import StoppingCriteria, StoppingCriteriaList

    from amp.engine import threads as TH
    from amp.engine.dsp.separation import choose_device
    from amp.lyrics import budget as BG

    actual, note = choose_device(device)
    if device == "cuda" and actual != "cuda":
        raise AsrError("no_cuda", "GPU(CUDA)를 쓸 수 없습니다. CPU로 바꿔 실행하지 않았습니다.")
    budget = budget or BG.DEFAULT
    (limit or (lambda _s: None))(budget.load_s)
    report(0.1, f"인식 모델(Qwen3-ASR) 불러오는 중 ({actual.upper()})")
    t0 = time.monotonic()
    try:
        kind = torch.float32 if actual == "cpu" else torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        model = Model.from_pretrained(path, config=Config.from_pretrained(path, local_files_only=True), dtype=kind, local_files_only=True).to(actual).eval()
        proc = Processor.from_pretrained(path, fix_mistral_regex=True, local_files_only=True)
        if actual == "cpu":
            TH.attach(*(m for n, m in model.named_modules() if type(m).__name__ in ("Qwen3ASRAudioEncoderLayer", "Qwen3ASRThinkerTextDecoderLayer")))
        load_s, dur = time.monotonic() - t0, len(y16) / SR
        clips = phrase_clips(frame_activity(y16, floor_db=35.0), longest=longest)
        meter = BG.Meter(budget, dur, tell=limit or (lambda _s: None))
        segs, langs, cut, unfinished = [], {}, 0, []

        class Watch(StoppingCriteria):
            def __init__(self, n: int) -> None:
                self.n = n
                self.loop = self.late = False

            def __call__(self, ids, _scores, **_k):
                row = ids[0, self.n:].tolist()
                self.late = meter.left <= 0
                self.loop = len(row) >= 48 and len(row) % 16 == 0 and BG.looping(row)
                return torch.full((ids.shape[0],), self.late or self.loop, dtype=torch.bool, device=ids.device)

        for k, (a, b) in enumerate(clips):
            if meter.left <= 0:
                unfinished.append([a, b, BG.TOTAL])
                continue
            report(0.15 + 0.8 * k / max(1, len(clips)), f"가사 인식 중 ({actual.upper()}, Qwen3-ASR) {a:.0f}/{dur:.0f}초")
            t = time.monotonic()
            prompt = proc.apply_chat_template([{"role": "system", "content": ""}, {"role": "user", "content": [{"type": "audio", "audio": ""}]}], add_generation_prompt=True, tokenize=False)
            if language != "auto":
                prompt += f"language {NAMES[language]}{TAG}"
            x = proc(text=[prompt], audio=[np.asarray(y16[round(a * SR): round(b * SR)], np.float32)], return_tensors="pt", padding=True).to(actual)
            x = {q: v.to(kind) if torch.is_tensor(v) and v.is_floating_point() else v for q, v in x.items()}
            n = x["input_ids"].shape[1]
            w = Watch(n)
            with torch.inference_mode():
                out = model.generate(**x, max_new_tokens=int(TOKENS_MIN + TOKENS_PER_S * (b - a)), do_sample=False, stopping_criteria=StoppingCriteriaList([w]))
            ids = (out.sequences if hasattr(out, "sequences") else out)[0, n:]
            if meter.unit is None:  # 30초를 들었다면 걸렸을 시간으로 한도를 정한다
                meter.unit = (time.monotonic() - t) * max(1.0, BG.WINDOW_S / max(0.5, b - a))
                meter.tell(max(0.0, meter.left) + max(BG.GRACE_MIN, BG.GRACE_X * meter.unit))
            if w.late:
                unfinished.append([a, b, BG.TOTAL])
                continue
            text = proc.batch_decode([ids], skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
            if w.loop:
                cut += 1
                text = text[: max(0, len(text) // 4)]
            lang, text = parse(text, language)
            langs[lang] = langs.get(lang, 0.0) + (b - a)
            segs.append({"start": a, "end": b, "text": text, "words": [], "avg_logprob": None, "no_speech_prob": None, "compression_ratio": None, "looped": w.loop})
    except (RuntimeError, MemoryError) as e:
        if is_oom(e) or isinstance(e, MemoryError):
            raise AsrError("oom_gpu" if actual == "cuda" else "oom", "Qwen3-ASR을 돌릴 메모리가 부족합니다. 다른 모델이나 장치로 바꿔 실행하지 않았습니다.") from e
        raise
    report(1.0, "가사 인식 완료")
    stats = {"load_s": round(load_s, 2), "transcribe_s": round(meter.elapsed, 2), "audio_s": round(dur, 2), "clips": len(clips), "loops_cut": cut, "torch": torch.__version__, "transformers": transformers.__version__,
             "budget": {"unfinished": unfinished, "timed": bool(unfinished), "elapsed_s": round(meter.elapsed, 2), "total_limit_s": round(meter.total, 1)}}
    return {"model": "qwen3-asr-0.6b", "model_version": "0.6B", "language": max(langs, key=langs.get) if langs else (language if language != "auto" else ""), "language_probability": None, "device": actual, "note": note or "", "segments": segs, "gaps": [], "options": {"longest": longest}, "stats": stats}
