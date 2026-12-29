"""자동 가사 인식 (OpenAI Whisper, 작업 프로세스 안에서만 import).

- 입력: 분리된 보컬 (16kHz 모노로 바꿔 넣는다). '보컬 없는 구간'은 0으로 지워 넣는다.
- 언어: 자동이면 보컬이 가장 많은 30초 창에서 언어를 고른다(전주가 긴 곡에서 첫 30초로 고르면 틀리기 쉽다).
- 환각 줄이기: 앞 문장을 다음 문장의 힌트로 쓰지 않고(condition_on_previous_text=False),
  긴 무음은 건너뛰며(hallucination_silence_threshold), 단어 시각을 받는다(word_timestamps).
- Whisper는 노래를 '말소리 아님'(no_speech 0.8~0.95)으로 보는 일이 많아, 기본 무음 판정을 쓰면 30초 창이
  통째로 빠진다(개발 중 실제 곡에서 확인). 그래서 무음 판정으로 창을 건너뛰지 않고(no_speech_threshold=None),
  대신 분리 보컬의 실제 음량과 '보컬 없는 구간'으로 환각 여부를 따로 검사한다(``amp.lyrics.review``).
- GPU 메모리가 부족하면 CPU로 다시 돌리고 그 사실을 결과에 남긴다.

Whisper 코드·가중치 라이선스: MIT.
"""

from __future__ import annotations

from amp.core.install_hints import script as install_script
import logging
import os
from typing import Callable

import numpy as np

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
LOCAL = "local"  # 사용자가 고른 Whisper 계열 모델 (v0.8.0)
# 이름 → (설명, 대략 크기 MB, 권장 GPU 메모리 GB)
MODELS = {
    "tiny": ("가장 빠름, 정확도 낮음", 75, 1),
    "base": ("빠름", 145, 1),
    "small": ("빠름, 노래에서 빠지는 구간이 많음", 465, 2),
    "medium": ("느림 (GPU 약 3GB)", 1460, 3),
    "turbo": ("기본값 (large-v3-turbo, GPU 약 3GB)", 1550, 3),
    "large-v3": ("가장 정확, 가장 느림 (GPU 약 5GB, CPU로는 수십 분)", 2950, 5),
}
LANGUAGES = {"auto": "자동 감지", "ko": "한국어", "en": "영어", "ja": "일본어"}


class AsrError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


AUTO_LARGE_FREE_GB = 5.5  # 자동일 때 GPU 여유 메모리가 이만큼 있으면 large-v3


def resolve_model(name: str, device: str, gpu_free_bytes: int | None = None) -> str:
    """자동: GPU 여유 메모리가 넉넉하면 large-v3, 아니면 turbo (CPU도 turbo).

    실제 곡 60초 구간(분리 보컬, 빔 5)에서 글자 오류율 turbo 0.088→large-v3 0.044(02번), 0.098→0.081(05번).
    CPU에서는 large-v3가 2배 넘게 느려 turbo를 쓴다. small은 CER 0.47에 30초 넘는 구간을 빠뜨려 기본으로 쓰지 않는다."""
    if name in ("", "auto"):
        if device == "cuda" and gpu_free_bytes is not None and gpu_free_bytes >= AUTO_LARGE_FREE_GB * 2**30:
            return "large-v3"
        return "turbo"
    if name not in MODELS:
        raise AsrError("internal", f"알 수 없는 인식 모델입니다: {name}")
    return name


def model_downloaded(name: str, root: str) -> bool:
    try:
        import whisper
    except ImportError:
        return False
    url = whisper._MODELS.get(name)  # noqa: SLF001 - 공개 상수가 없다
    return bool(url) and os.path.isfile(os.path.join(root, os.path.basename(url)))


def _patch_progress(report: Callable[[float, str], None], label: Callable[[float, float], str], on_update=None):
    """whisper가 쓰는 tqdm을 진행률 보고로 바꾼다 (작업 프로세스 안에서만). on_update(n, total)로 진행 위치도 알린다."""
    import tqdm

    class _Bar:
        def __init__(self, *a, total=None, **k):
            self.total = float(total or 0)
            self.n = 0.0

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def update(self, n=1):
            self.n += n
            if on_update is not None:
                on_update(self.n, self.total)
            if self.total > 0:
                report(min(1.0, self.n / self.total), label(self.n, self.total))

        def close(self):
            pass

    old = tqdm.tqdm
    tqdm.tqdm = _Bar
    return lambda: setattr(tqdm, "tqdm", old)


def busiest_window(y: np.ndarray, sr: int = SAMPLE_RATE, win_s: float = 30.0) -> tuple[int, int]:
    """보컬 에너지가 가장 큰 win_s초 창 (언어 감지용)."""
    hop = sr // 2
    if len(y) <= win_s * sr:
        return 0, len(y)
    frames = np.add.reduceat(y.astype(np.float64) ** 2, np.arange(0, len(y), hop))
    k = int(win_s * sr // hop)
    cs = np.convolve(frames, np.ones(k), mode="valid")
    i = int(np.argmax(cs))
    return i * hop, min(len(y), i * hop + int(win_s * sr))


TUNABLE = ("hallucination_silence_threshold", "condition_on_previous_text", "no_speech_threshold", "beam_size")
# beam_size 5: 실제 두 곡(CPU, turbo)에서 CER 0.239→0.200, 0.116→0.108, WER 0.436→0.396, 0.247→0.217 (시간 약 1.5배)
DEFAULT_OPTIONS = {"hallucination_silence_threshold": 2.0, "condition_on_previous_text": False,
                   "no_speech_threshold": None, "beam_size": 5}
# 빈 구간 다시 듣기: 보컬은 들리는데 1차 인식에 쓸 만한 글자가 없는 구간(3초 이상)만 다른 디코딩으로 한 번 더 인식한다.
# 05번 곡에서 환각("한글자막 by …")이 삼킨 첫 줄을 되찾았다. 다시 들은 결과도 의심 문구면 받지 않는다.
GAP_MIN_S = 3.0
GAP_JOIN_S = 0.5
GAP_PAD_S = 0.3
GAP_MAX_TOTAL_S = 150.0
# GPU에 올릴 때 대략 필요한 메모리(GB): 16비트 가중치 + 추론 작업 공간. 가중치 크기에서 잡은 여유값이다(실측 아님)
GPU_NEED_GB = {"tiny": 0.6, "base": 0.8, "small": 1.5, "medium": 3.0, "turbo": 3.0, "large-v3": 5.0}
# CPU로 넘기면 곡 하나에 수십 분 걸릴 수 있어 자동으로 넘기지 않는 모델
HEAVY_MODELS = ("medium", "large-v3")
HEARTBEAT_S = 5.0


def frame_activity(y16: np.ndarray, hop: int = 320, floor_db: float = 20.0) -> np.ndarray:
    """20ms 프레임마다 보컬이 들리는가 (곡 안 상위 음량보다 floor_db 이상 작지 않음)."""
    from amp.lyrics.ctc import activity_mask

    n = len(y16) // hop
    if n == 0:
        return np.zeros(0, dtype=bool)
    db = 20 * np.log10(np.sqrt(np.mean(np.asarray(y16[: n * hop], np.float64).reshape(n, hop) ** 2, axis=1)) + 1e-9)
    return activity_mask(db, floor_db=floor_db, dilate_frames=0)


def segment_suspect(seg: dict) -> bool:
    """다시 듣기 판단용: 글자가 없거나, 흔한 환각 문구·반복·확신 낮음·비정상 속도인 구간."""
    from amp.lyrics import review

    text = str(seg.get("text", ""))
    if not review._norm(text):  # noqa: SLF001
        return True
    reasons = review.review_segment(text, float(seg["start"]), float(seg["end"]), avg_logprob=seg.get("avg_logprob"),
                                    compression_ratio=seg.get("compression_ratio"))
    return any(r in (review.R_PHRASE, review.R_REPETITIVE, review.R_LOW_CONF, review.R_RATE) for r in reasons)


def find_gaps(active: np.ndarray, segments: list[dict], dt: float = 0.02) -> list[tuple[float, float]]:
    """보컬은 들리는데 믿을 만한 인식 결과가 없는 구간 (GAP_MIN_S 이상, 짧은 끊김은 이어 붙임)."""
    n = len(active)
    covered = np.zeros(n, dtype=bool)
    for seg in segments:
        if not segment_suspect(seg):
            covered[max(0, int(seg["start"] / dt)): min(n, int(seg["end"] / dt) + 1)] = True
    need = np.asarray(active, dtype=bool) & ~covered
    join = max(1, int(GAP_JOIN_S / dt))
    gaps: list[tuple[float, float]] = []
    i = 0
    while i < n:
        if not need[i]:
            i += 1
            continue
        j = i
        while j < n and (need[j] or need[j:j + join].any()):
            j += 1
        if (j - i) * dt >= GAP_MIN_S:
            gaps.append((round(max(0.0, i * dt - GAP_PAD_S), 3), round(min(n * dt, j * dt + GAP_PAD_S), 3)))
        i = j
    chosen, total = [], 0.0
    for a, b in sorted(gaps, key=lambda g: g[1] - g[0], reverse=True):  # 너무 많으면 긴 구간부터
        if total + (b - a) <= GAP_MAX_TOTAL_S:
            chosen.append((a, b))
            total += b - a
    return sorted(chosen)


PHRASE_MAX_S = 28.0  # 창 하나에 넣을 가장 긴 길이. 30초보다 짧아야 창 하나로 끝난다
PHRASE_REST_S = 0.35  # 이보다 짧은 쉼에서는 나누지 않는다 (낱말 가운데일 수 있다)


def phrase_clips(active: np.ndarray, dt: float = 0.02, longest: float = PHRASE_MAX_S, pad: float = 0.5, rest: float = PHRASE_REST_S) -> list[tuple[float, float]]:
    """소리가 이어지는 덩어리를 쉼에서 끊어 창으로 묶는다 (v0.7.7, 선택 항목). 30초마다 기계적으로 끊으면 낱말 가운데가 잘릴 수 있다.

    창과 창은 겹치지 않는다. 쉼 없이 longest보다 긴 덩어리는 나누지 않고 그대로 준다 (whisper가 안에서 창을 옮긴다)."""
    n = len(active)
    on = np.flatnonzero(np.diff(np.concatenate([[0], np.asarray(active, int), [0]])))
    spans: list[list[int]] = []
    for a, b in on.reshape(-1, 2):
        if spans and (a - spans[-1][1]) * dt < rest:
            spans[-1][1] = int(b)
        else:
            spans.append([int(a), int(b)])
    spans = [x for x in spans if (x[1] - x[0]) * dt >= 0.1]
    out: list[list[int]] = []
    i = 0
    while i < len(spans):
        j = i
        while j + 1 < len(spans) and (spans[j + 1][1] - spans[i][0]) * dt + 2 * pad <= longest:
            j += 1
        if j + 1 < len(spans) and j > i:  # 남은 것이 있으면 창의 뒤쪽 절반에서 가장 긴 쉼을 고른다
            late = [k for k in range(i, j + 1) if (spans[k][1] - spans[i][0]) * dt >= longest / 2] or [j]
            j = max(late, key=lambda k: (spans[k + 1][0] - spans[k][1], k))
        out.append([spans[i][0], spans[j][1]])
        i = j + 1
    p, clips = round(pad / dt), []
    for k, (a, b) in enumerate(out):
        lo = max(0, a - p) if k == 0 else max(a - p, (out[k - 1][1] + a) // 2)
        hi = min(n, b + p) if k + 1 == len(out) else min(b + p, (b + out[k + 1][0]) // 2)
        clips.append((round(lo * dt, 3), round(hi * dt, 3)))
    return clips


REGION_PAD_S = 0.5


def shift_segments(segments: list[dict], offset: float, a: float, b: float) -> list[dict]:
    """잘라 넣은 구간의 인식 결과 시각을 원래 곡 시각으로 되돌리고, 선택 구간 [a, b]와 겹치지 않는 결과는 버린다."""
    out = []
    for s in segments:
        s2 = dict(s, start=float(s["start"]) + offset, end=float(s["end"]) + offset,
                  words=[dict(w, start=float(w["start"]) + offset, end=float(w["end"]) + offset)
                         for w in s.get("words") or ()])
        if s2["end"] > a and s2["start"] < b:
            out.append(s2)
    return out


def merge_second_pass(first: list[dict], second: list[dict]) -> list[dict]:
    """다시 들은 결과를 1차 결과에 넣는다. 의심스러운 결과는 받지 않고, 받은 결과와 겹치는 1차 의심 구간은 뺀다."""

    def overlap(a: dict, b: dict) -> float:
        return max(0.0, min(a["end"], b["end"]) - max(a["start"], b["start"]))

    accepted = [s for s in second if not segment_suspect(s)]
    out = [s for s in first if not (segment_suspect(s) and any(overlap(s, a) > 0 for a in accepted))]
    for a in accepted:
        good = [s for s in out if not segment_suspect(s)]
        if any(overlap(a, s) > 0.3 * max(a["end"] - a["start"], 1e-3) for s in good):
            continue
        out.append(dict(a, second_pass=True))
    return sorted(out, key=lambda s: s["start"])


def _segments(out: dict) -> list[dict]:
    segs = []
    for s in out.get("segments") or ():
        words = [{"text": w.get("word", ""), "start": float(w["start"]), "end": float(w["end"]),
                  "probability": float(w.get("probability", 0.0))} for w in s.get("words") or ()]
        segs.append({"start": float(s["start"]), "end": float(s["end"]), "text": str(s.get("text", "")).strip(),
                     "avg_logprob": float(s.get("avg_logprob", 0.0)), "no_speech_prob": float(s.get("no_speech_prob", 0.0)),
                     "compression_ratio": float(s.get("compression_ratio", 0.0)),
                     "temperature": float(s.get("temperature", 0.0) or 0.0), "words": words})
    return segs


def is_oom(e: BaseException) -> bool:
    return type(e).__name__ == "OutOfMemoryError" or "out of memory" in str(e).lower()


def half_heavy_layers(model):
    """Linear·Conv1d·Embedding 가중치만 16비트로 바꾼다. Whisper의 이 층들은 계산할 때 가중치를 입력 dtype으로 맞추고,
    LayerNorm은 32비트로 계산하므로 32비트로 남긴다. large-v3 기준 GPU 가중치가 약 6.2GB → 3.1GB가 된다."""
    from torch import nn

    for m in model.modules():
        if isinstance(m, (nn.Linear, nn.Conv1d, nn.Embedding)):
            m.half()
    return model


def set_precision(model, device: str):
    """CPU면 모두 32비트. GPU면 Linear·Conv1d·Embedding만 16비트, 나머지(LayerNorm·위치 임베딩 등)는 32비트.

    이전 방식(32비트 모델 → 무거운 층만 16비트)과 같은 dtype 배치다.
    """
    from torch import nn

    if device != "cuda":
        return model.float()
    heavy = (nn.Linear, nn.Conv1d, nn.Embedding)
    for m in model.modules():
        if isinstance(m, heavy):
            m.half()
            continue
        for key, t in list(m._parameters.items()):  # noqa: SLF001 - 이 모듈이 직접 가진 것만
            if t is not None and t.is_floating_point():
                m._parameters[key] = nn.Parameter(t.float(), requires_grad=t.requires_grad)  # noqa: SLF001
        for key, t in list(m._buffers.items()):  # noqa: SLF001
            if t is not None and t.is_floating_point():
                m._buffers[key] = t.float()  # noqa: SLF001
    return model


def build_from_checkpoint(ckpt: dict, name: str, device: str):
    """체크포인트 값을 빈 모델에 바로 끼운다 (무작위 초기화·32비트 사본 없음).

    whisper의 Whisper(dims)는 32비트로 무작위 초기화한 모델을 먼저 만들고 값을 덮어써서, large-v3를 불러오는 동안
    RAM을 9GB 가까이 썼다(사용자 Windows PC 측정 8.8GB, 로딩 128초). 인코더·디코더를 meta 장치에 껍데기로 만들고
    체크포인트 텐서를 그대로 연결한다. 체크포인트에 없는 디코더 마스크는 원래 코드와 같은 식으로 다시 만든다.
    """
    import numpy as np
    import torch
    import whisper
    from torch import nn
    from whisper.model import AudioEncoder, ModelDimensions, TextDecoder, Whisper

    dims = ModelDimensions(**ckpt["dims"])
    model = Whisper.__new__(Whisper)
    nn.Module.__init__(model)
    model.dims = dims
    with torch.device("meta"):
        model.encoder = AudioEncoder(dims.n_mels, dims.n_audio_ctx, dims.n_audio_state, dims.n_audio_head,
                                     dims.n_audio_layer)
        model.decoder = TextDecoder(dims.n_vocab, dims.n_text_ctx, dims.n_text_state, dims.n_text_head,
                                    dims.n_text_layer)
    model.load_state_dict(ckpt["model_state_dict"], strict=True, assign=True)
    n = dims.n_text_ctx
    model.decoder.register_buffer("mask", torch.empty(n, n).fill_(-np.inf).triu_(1), persistent=False)
    left = [k for k, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
    if left:
        raise RuntimeError(f"체크포인트에 없는 값: {left[:5]}")
    set_precision(model, device)
    if name in whisper._ALIGNMENT_HEADS:  # noqa: SLF001
        model.set_alignment_heads(whisper._ALIGNMENT_HEADS[name])  # noqa: SLF001
    else:  # 공식 모델이 아니면 whisper의 기본값: 디코더 뒤쪽 절반의 모든 헤드
        heads = torch.zeros(dims.n_text_layer, dims.n_text_head, dtype=torch.bool)
        heads[dims.n_text_layer // 2:] = True
        model.register_buffer("alignment_heads", heads.to_sparse(), persistent=False)
    return model


def local_checkpoint(name: str, root: str) -> str:
    """내려받지 않고 쓸 수 있는 가중치 파일. 없으면 model_missing, 내용이 공식 해시와 다르면 model_damaged.
    whisper의 내려받기 함수는 해시가 다르면 알리지 않고 다시 받으므로 여기서 먼저 본다."""
    import hashlib

    import whisper

    url = whisper._MODELS[name]  # noqa: SLF001
    path = os.path.join(root, os.path.basename(url))
    if not os.path.isfile(path):
        raise AsrError("model_missing", f"인식 모델({name})이 이 컴퓨터에 없습니다. 내려받지 않았습니다. '모델 관리'에서 상태를 보세요.")
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    if h.hexdigest() != url.split("/")[-2]:
        raise AsrError("model_damaged", f"인식 모델({name}) 파일이 공식 파일과 다릅니다. 받다가 끊겼거나 바뀌었을 수 있습니다. 파일은 그대로 두었습니다: {os.path.basename(path)}")
    return path


def load_model(name: str, device: str, download_root: str, allow_download: bool = True):
    """whisper.load_model 대신 쓴다.

    - 원래 함수는 16비트 체크포인트를 GPU에 둔 채 32비트 모델을 GPU로 하나 더 옮겨 large-v3에서 순간 약 9.3GB가 필요했다
      (8GB GPU에서 메모리 부족 → CPU로 넘어가 멈춘 듯 보임, 사용자 보고). 그래서 GPU에는 무거운 층만 16비트로 올린다.
    - 체크포인트는 메모리 매핑으로 읽고 빈 모델에 바로 끼운다(build_from_checkpoint). 안 되면(whisper 내부가 바뀐 경우 등)
      예전 방식으로 만든다.
    """
    import torch
    import whisper
    from whisper.model import ModelDimensions, Whisper

    path = whisper._download(whisper._MODELS[name], download_root, False) if allow_download else local_checkpoint(name, download_root)  # noqa: SLF001 - 공개 함수가 없다
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        model = build_from_checkpoint(ckpt, name, device)
        del ckpt
        return model.to(device)
    except Exception as e:  # noqa: BLE001 - 빠른 경로가 안 되면 예전 경로
        if is_oom(e):
            raise
        log.warning("Whisper 빠른 불러오기 실패, 예전 방식으로 불러옵니다: %s", e)
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = Whisper(ModelDimensions(**ckpt["dims"]))
    model.load_state_dict(ckpt["model_state_dict"])
    del ckpt
    model.set_alignment_heads(whisper._ALIGNMENT_HEADS[name])  # noqa: SLF001
    if device == "cuda":
        half_heavy_layers(model)
    return model.to(device)


def _gpu_free_bytes() -> int | None:
    try:
        import torch

        free, _total = torch.cuda.mem_get_info()
        return int(free)
    except Exception:  # noqa: BLE001
        return None


def _oom_model_error(name: str, free: int | None = None) -> "AsrError":
    have = f"GPU 여유 메모리가 {free / 2**30:.1f}GB라 " if free is not None else "GPU 메모리가 부족해 "
    return AsrError("oom_model",
                    f"{have}{name} 모델(약 {GPU_NEED_GB.get(name, 0):.0f}GB 필요)을 GPU로 돌릴 수 없습니다. "
                    "가사 탭에서 모델을 turbo로 바꿔 다시 실행하세요. "
                    "CPU로 돌리면 곡 하나에 수십 분 걸릴 수 있어 자동으로 넘기지 않았습니다.")


class _Progress:
    """마지막 진행률을 기억했다가, 오래 걸리는 구간에서도 몇 초마다 경과 시간을 다시 알린다(멈춘 것처럼 보이지 않게)."""

    def __init__(self, report: Callable[[float, str], None]) -> None:
        import threading
        import time

        self._report = report
        self._lock = threading.Lock()
        self._time = time.monotonic
        self.t0 = self._time()
        self.fraction, self.message = 0.0, ""

    def __call__(self, fraction: float, message: str) -> None:
        with self._lock:
            self.fraction, self.message = fraction, message
        self._report(fraction, message)

    def beat(self) -> None:
        with self._lock:
            f, m = self.fraction, self.message
        self._report(f, f"{m} · {int(self._time() - self.t0)}초 경과")


def transcribe(y16: np.ndarray, *, model_name: str, language: str, device: str, download_root: str,
               report: Callable[[float, str], None], options: dict | None = None, allow_download: bool = True, budget=None, limit=None, local: str = "") -> dict:
    """allow_download=False: 모델이 없거나 깨졌으면 받지 않고 model_missing·model_damaged로 멈춘다 (v0.7.6 성부 가사).
    budget: 시간과 되풀이의 한도 (amp.lyrics.budget, v0.7.6.1). 없으면 예전과 같다. limit(초): 부른 쪽에 '지금부터 이만큼 안에 끝난다'고 알린다.
    local: 사용자가 고른 Whisper 계열 모델의 폴더나 .pt (v0.8.0). 있으면 model_name 대신 이것만 쓰고, 안 되면 다른 모델로 넘어가지 않는다."""
    import threading

    try:
        import torch
        import whisper
    except ImportError as e:
        raise AsrError("missing_dependency",
                       f"가사 인식 라이브러리가 설치되어 있지 않습니다 ({e.name}). {install_script('lyrics')}을 실행하세요.") from e
    from amp.engine.dsp.separation import choose_device

    prog = _Progress(report)
    stop = threading.Event()

    def heartbeat() -> None:
        while not stop.wait(HEARTBEAT_S):
            prog.beat()

    threading.Thread(target=heartbeat, daemon=True).start()
    try:
        return _transcribe(y16, prog, torch, whisper, choose_device, model_name=model_name, language=language,
                           device=device, download_root=download_root, options=options, allow_download=allow_download,
                           **({} if budget is None else {"budget": budget, "limit": limit}), **({"local": local} if local else {}))
    finally:
        stop.set()


CPU_SLOW_NOTE = ("GPU(CUDA)를 쓸 수 없어 CPU로 인식합니다. GPU보다 여러 배 느립니다 "
                 "(개발 환경 4코어 CPU에서 4분 36초 곡이 turbo로 약 6분 30초).")


def _cuda(torch, fn: str, *args, default=None):
    """torch.cuda 통계 함수를 안전하게 부른다 (CUDA가 없거나 시험용 대역이면 default)."""
    try:
        return getattr(torch.cuda, fn)(*args)
    except Exception:  # noqa: BLE001
        return default


def _transcribe(y16, report, torch, whisper, choose_device, *, model_name, language, device, download_root, options, allow_download=True, budget=None, limit=None, local=""):
    """모델 고르기 → 불러오기 → 언어 감지 → 인식 → 빈 구간 다시 듣기. 단계별 시간·메모리를 stats에 남긴다.

    GPU 메모리가 모자랄 때: 사용자가 large-v3·medium을 직접 골랐으면 CPU로 넘기지 않고 멈춘다(수십 분 걸려 멈춘 듯 보임).
    '자동'이 large-v3를 골랐다가 모자라면 같은 GPU에서 turbo로 바꾼다. 가벼운 모델은 CPU로 넘기고 알린다.
    """
    actual, note = choose_device(device)
    auto = model_name in ("", "auto") and not local
    free = _gpu_free_bytes() if actual == "cuda" else None
    name = LOCAL if local else resolve_model(model_name, actual, free)
    notes = [note] if note else []
    if actual == "cpu" and device in ("auto", "cuda") and not note:
        notes.append(CPU_SLOW_NOTE)
    stats: dict = {"requested_model": model_name or "auto", "requested_device": device, "fallbacks": []}
    if actual == "cuda":
        stats["gpu_name"] = _cuda(torch, "get_device_name", 0, default="")
        info = _cuda(torch, "mem_get_info", default=None)
        if info:
            stats["gpu_free_before_bytes"], stats["gpu_total_bytes"] = int(info[0]), int(info[1])
    stats["torch"] = getattr(torch, "__version__", "")
    stats["cuda"] = getattr(getattr(torch, "version", None), "cuda", None)
    if local:
        stats["local_model"] = True
    elif allow_download:
        os.makedirs(download_root, exist_ok=True)
    elif auto and not model_downloaded(name, download_root):  # 자동이면 이미 있는 모델을 쓴다
        have = next((m for m in ("turbo", "large-v3") if model_downloaded(m, download_root)), None)
        if have:
            name = have
            notes.append(f"이 컴퓨터에 있는 {have} 모델로 인식합니다.")
    if actual == "cuda" and free is not None and free < GPU_NEED_GB.get(name, 0) * 2**30:
        if auto and name == "large-v3" and free >= GPU_NEED_GB["turbo"] * 2**30:
            name = "turbo"
        elif name in HEAVY_MODELS:
            raise _oom_model_error(name, free)
        else:
            actual = "cpu"
            notes.append(f"GPU 여유 메모리({free / 2**30:.1f}GB)가 부족해 CPU로 인식합니다.")
            report(0.0, notes[-1])
    for n in notes:
        report(0.0, n)

    while True:
        try:
            out = _run_model(y16, report, torch, whisper, name, actual, language, download_root, options, stats, allow_download, **({} if budget is None else {"budget": budget, "limit": limit}), **({"local": local} if local else {}))
            break
        except Exception as e:  # noqa: BLE001
            if not (actual == "cuda" and is_oom(e)):
                raise
            _cuda(torch, "empty_cache")
            stats["fallbacks"].append(f"{name}@cuda: out of memory ({stats.get('stage', '')})")
            if auto and name == "large-v3":
                name = "turbo"
                notes.append("GPU 메모리가 모자라 large-v3 대신 turbo로 인식했습니다 (모델 '자동').")
                report(0.15, notes[-1])
                continue
            if local:
                raise AsrError("oom_gpu", "고른 모델을 GPU에 올릴 메모리가 부족합니다. 장치를 CPU로 바꿔 다시 실행하세요. 다른 모델이나 장치로 바꿔 실행하지 않았습니다.") from e
            if name in HEAVY_MODELS:
                raise _oom_model_error(name) from e
            actual = "cpu"
            notes.append("GPU 메모리가 부족해 CPU로 인식합니다 (시간이 더 걸립니다)."
                         if stats.get("stage") == "load" else "GPU 메모리가 부족해 CPU로 다시 인식했습니다 (시간이 더 걸립니다).")
            report(0.18, notes[-1])
    segments, gaps, lang, lang_prob, opts = out
    report(1.0, "가사 인식 완료")
    stats.pop("stage", None)
    return {"model": name, "model_version": getattr(whisper, "__version__", ""), "language": lang,
            "language_probability": lang_prob, "device": actual, "note": " ".join(notes), "segments": segments,
            "gaps": [list(g) for g in gaps], "options": {k: v for k, v in opts.items()}, "stats": stats}


def _encode_once(model, stats: dict, both: bool = False) -> None:
    """같은 30초 창은 인코더를 한 번만 돌린다 (v0.7.6).

    Whisper는 확신이 낮으면 온도를 올려 다시 디코딩할 때마다(최대 6번) 같은 창을 처음부터 인코딩한다. CPU에서는 시간 대부분이 인코더다.
    입력과 계산 방식이 모두 같을 때만 앞의 출력을 다시 쓰므로 결과는 비트까지 같다. 단어 시각을 잴 때 Whisper는 SDPA를 끄는데,
    그러면 인코더 출력도 끝자리가 달라지므로 그때는 따로 계산한다. both면 그때도 디코딩에 쓴 출력을 다시 쓴다 (v0.7.6.1 성부 가사에서만)."""
    import torch

    enc = getattr(model, "encoder", None)
    if enc is None or not hasattr(enc, "forward"):
        return
    try:
        from whisper.model import MultiHeadAttention as Attention
    except ImportError:
        Attention = None
    forward, last = enc.forward, {}
    stats.setdefault("encoder_calls", 0)

    def once(x):
        way = None if both else getattr(Attention, "use_sdpa", None)
        old = last.get(way)
        if old is not None and old[0].shape == x.shape and old[0].dtype == x.dtype and torch.equal(old[0], x):
            return old[1]
        stats["encoder_calls"] += 1
        out = forward(x)
        last[way] = (x.detach().clone(), out)
        return out

    enc.forward = once


def _install_budget(model, whisper, torch, meter, language: str):
    """whisper에 한도를 끼운다 (v0.7.6.1). 온도 자리에 넣을 Ladder를 돌려준다. 디코딩 결과의 확신 값은 고치지 않는다.

    - 토큰마다 시간을 본다 (logit filter). 인코더 한 번은 도중에 끊지 못한다
    - 건너뛸 창과 처리하지 못한 창에는 글자 없는 결과를 준다. whisper가 끝까지 돌아 앞에서 끝난 줄이 남는다"""
    import sys
    import time

    from whisper import decoding as W
    from whisper.tokenizer import get_tokenizer

    from amp.lyrics import budget as BG

    begin = get_tokenizer(model.is_multilingual, num_languages=model.num_languages, language=language, task="transcribe").timestamp_begin

    class Watch:
        def __init__(self, tokenizer, first: int, loops: bool) -> None:
            self.tokenizer, self.first, self.loops, self.n = tokenizer, first, loops, 0

        def apply(self, _logits, tokens) -> None:
            meter.check()
            self.n += 1
            if self.loops and self.n >= 48 and self.n % 16 == 0:
                rows = [[x for x in r if x < begin] for r in tokens[:, self.first:].tolist()]
                if all(BG.looping(r) and W.compression_ratio(self.tokenizer.decode(r)) > BG.LOOP_RATIO for r in rows):
                    raise BG.Stop(BG.LOOP)

    class Task(W.DecodingTask):
        def __init__(self, *a, **k) -> None:
            super().__init__(*a, **k)
            self.logit_filters.append(Watch(self.tokenizer, self.sample_begin, meter.b.cut_loops and not meter.last_try()))

    def blank(options, jump: float):
        ts = begin + round(jump / 0.02)
        return W.DecodingResult(audio_features=torch.empty(0), language=language, tokens=[begin, ts, ts] if jump > 0 else [], text="", avg_logprob=0.0, no_speech_prob=0.0, temperature=options.temperature, compression_ratio=1.0)

    def where() -> tuple[float, float]:
        """whisper.transcribe가 지금 듣는 창 (초)."""
        f = sys._getframe(1)
        while f is not None and "seek_clip_end" not in f.f_locals:
            f = f.f_back
        if f is None:
            raise RuntimeError("whisper의 구조가 달라 인식 위치를 알 수 없습니다.")
        v = f.f_locals
        return v["seek"] / 100.0, min(v["seek"] + 3000, v["content_frames"], v["seek_clip_end"]) / 100.0

    ladder = BG.Ladder(meter, where)

    def decode(segment, options, **kw):
        w = meter.log[-1]
        if ladder.replay is not None:
            r, ladder.replay = ladder.replay, None
            return r
        if meter.jump is not None:
            return blank(options, 0.0 if meter.jump >= w.end - w.start - 0.02 else meter.jump)
        t = time.monotonic()
        try:
            r = Task(model, options).run(segment.unsqueeze(0))[0]
        except BG.Stop as e:
            meter.tried(None, options.temperature, time.monotonic() - t, e.why)
            if e.why == BG.LOOP:  # 다음 온도로 간다. 마지막 시도는 끊지 않으므로 이 결과가 쓰이는 일은 없다
                return W.DecodingResult(audio_features=torch.empty(0), language=language, tokens=[], text="", avg_logprob=-99.0, temperature=options.temperature, compression_ratio=99.0)
            best = meter.best
            meter.cut(e.why)
            return best if best is not None else blank(options, 0.0)
        meter.tried(r, options.temperature, time.monotonic() - t)
        return r

    model.decode = decode
    return ladder


def _run_model(y16, report, torch, whisper, name, actual, language, download_root, options, stats, allow_download=True, budget=None, limit=None, local=""):
    import time

    if allow_download and not local and not model_downloaded(name, download_root):
        report(0.0, f"인식 모델({name}) 내려받는 중")
    restore = _patch_progress(lambda f, m: report(0.02 + 0.13 * f, m),
                              lambda n, t: f"인식 모델({name}) 내려받는 중 {n / 2**20:.0f}/{t / 2**20:.0f}MB")
    stats["stage"] = "load"
    try:
        report(0.15, f"인식 모델({name}) 불러오는 중 ({actual.upper()})")
        if actual == "cuda":
            _cuda(torch, "reset_peak_memory_stats")
        t0 = time.monotonic()
        if limit is not None:
            limit(budget.load_s)
        try:
            if local:
                from amp.lyrics import whisper_local

                model = whisper_local.load(local, actual)
            else:
                model = load_model(name, actual, download_root, **({} if allow_download else {"allow_download": False}))
        except Exception as e:  # noqa: BLE001
            if isinstance(e, (OSError, RuntimeError)) and not local and not is_oom(e) and not model_downloaded(name, download_root):
                raise AsrError("model_download", f"인식 모델({name})을 내려받지 못했습니다: {e}") from e
            raise
        stats["load_s"] = round(time.monotonic() - t0, 2)
        if actual == "cuda":
            stats["gpu_peak_load_bytes"] = _cuda(torch, "max_memory_allocated", default=None)
            stats["gpu_reserved_load_bytes"] = _cuda(torch, "max_memory_reserved", default=None)
            stats["model_device"] = str(next(iter(model.parameters())).device) if hasattr(model, "parameters") else "cuda"
    finally:
        restore()

    stats["stage"] = "transcribe"
    t1 = time.monotonic()
    lang_prob = None
    if language in ("", "auto"):
        a, b = busiest_window(y16)
        mel = whisper.log_mel_spectrogram(whisper.pad_or_trim(torch.from_numpy(y16[a:b].astype(np.float32))),
                                          model.dims.n_mels).to(model.device)
        _, probs = model.detect_language(mel)
        language = max(probs, key=probs.get)
        lang_prob = float(probs[language])
        report(0.17, f"언어 감지: {language} ({lang_prob:.2f})")

    opts = dict(DEFAULT_OPTIONS)
    opts.update({k: v for k, v in (options or {}).items() if k in TUNABLE})  # 평가용 조정

    # 진단용: 구간(30초 창)마다 걸린 시간과 디코딩 호출 수(온도를 올려 다시 디코딩한 횟수 포함)를 남긴다.
    # 사용자 PC에서 같은 60초를 두 번 돌렸을 때 large-v3 인식이 18.7초와 281초로 달랐고, 시간 대부분이 마지막 7초 창에서 걸렸다.
    stats.setdefault("windows", [])
    stats.setdefault("decode_calls", 0)
    meter = ladder = None
    if budget is not None:
        from amp.lyrics import budget as BG

        meter = BG.Meter(budget, len(y16) / 16000.0, tell=limit or (lambda seconds: None))
        ladder = _install_budget(model, whisper, torch, meter, language)
    if hasattr(model, "decode"):
        decode = model.decode

        def counted(*a, **k):
            stats["decode_calls"] += 1
            return decode(*a, **k)

        model.decode = counted
    _encode_once(model, stats, budget is not None and budget.one_encode)
    if actual == "cpu" and hasattr(model, "encoder") and hasattr(model, "decoder"):  # 함께 도는 작업이 있으면 스레드를 나눈다. 혼자면 그대로다
        from amp.engine import threads as TH

        TH.attach(*model.encoder.blocks, model.decoder.blocks[0])

    def run(m, fp16: bool, clip=None, override: dict | None = None, span=(0.18, 0.85), label="가사 인식 중"):
        a, b = span
        report(a, f"{label} ({actual.upper()}, {name})")
        mark = {"t": time.monotonic(), "n": 0.0, "calls": stats["decode_calls"]}

        def on_update(n, total):
            now = time.monotonic()
            stats["windows"].append([label, round(mark["n"] / 100, 1), round(n / 100, 1), round(now - mark["t"], 2),
                                     stats["decode_calls"] - mark["calls"]])
            mark.update(t=now, n=n, calls=stats["decode_calls"])

        restore2 = _patch_progress(lambda f, msg: report(a + (b - a) * f, msg),
                                   lambda n, t: f"{label} ({actual.upper()}, {name}) {n / 100:.0f}/{t / 100:.0f}초", on_update)
        try:
            o = dict(opts)
            for k, v in (override or {}).items():
                if v is None:
                    o.pop(k, None)
                else:
                    o[k] = v
            extra = {"clip_timestamps": [x for g in clip for x in g]} if clip else {}
            return m.transcribe(
                y16.astype(np.float32), language=language, task="transcribe", verbose=False,
                temperature=ladder if ladder is not None else (0.0, 0.2, 0.4, 0.6, 0.8, 1.0), compression_ratio_threshold=2.4,
                logprob_threshold=-1.0, word_timestamps=True, fp16=fp16, **o, **extra,
            )
        finally:
            restore2()

    # 다시 디코딩할 때(온도 > 0) 쓰는 표본 추출을 고정해, 같은 입력이면 같은 결과가 나오게 한다
    torch.manual_seed(0)
    np.random.seed(0)
    try:
        clips = phrase_clips(frame_activity(y16, floor_db=float((options or {}).get("phrase_floor_db", 35.0)))) if (options or {}).get("phrase_windows") else None
        if clips is not None:
            stats["phrase_windows"] = [list(c) for c in clips]
        out = run(model, actual == "cuda", clip=clips or None)
        segments = _segments(out)
        gaps: list[tuple[float, float]] = []
        again = budget is not None and budget.thin and (options or {}).get("gap_fill", True)
        if again:  # v0.8.1 성부 가사: 한 줄로 뭉개진 되풀이와 짧은 줄도 짧은 창으로 다시 듣는다
            from amp.lyrics import recheck

            active = frame_activity(y16)
            meter.again = True
            alt, spots = {"beam_size": None} if opts.get("beam_size") else {"beam_size": 5}, recheck.places(active, [s for s in segments if not segment_suspect(s)])
            for turn in range(2):
                clips = recheck.windows(active, spots) if spots and not meter.stopped else []
                if not clips:
                    break
                out2 = run(model, actual == "cuda", clip=clips, override=alt, span=(0.85 + 0.07 * turn, 0.92 + 0.06 * turn), label=f"덜 들은 구간 {len(clips)}곳 다시 듣는 중")
                segments, n = recheck.choose(segments, _segments(out2), active, segment_suspect)
                gaps, stats["rechecked"] = gaps + clips, stats.get("rechecked", 0) + n
                spots = recheck.rest(active, [s for s in segments if not segment_suspect(s)])
        elif (options or {}).get("gap_fill", True):
            gaps = find_gaps(frame_activity(y16), segments)
            if meter is not None:
                meter.again = True
                if budget.join_gaps:
                    gaps = BG.join(gaps)
                if meter.stopped:  # 시간을 다 썼다. 다시 듣지 않는다
                    gaps = []
            if gaps:  # 1차와 다른 디코딩(빔 ↔ 탐욕)으로 그 구간만 다시 인식
                alt = {"beam_size": None} if opts.get("beam_size") else {"beam_size": 5}
                out2 = run(model, actual == "cuda", clip=gaps, override=alt, span=(0.85, 0.98),
                           label=f"빈 구간 {len(gaps)}곳 다시 듣는 중")
                segments = merge_second_pass(segments, _segments(out2))
    finally:
        if actual == "cuda":
            stats["gpu_peak_bytes"] = _cuda(torch, "max_memory_allocated", default=None)
            stats["gpu_reserved_peak_bytes"] = _cuda(torch, "max_memory_reserved", default=None)
        del model
    stats["transcribe_s"] = round(time.monotonic() - t1, 2)
    stats["audio_s"] = round(len(y16) / 16000.0, 2)
    stats["fallback_segments"] = sum(1 for sg in segments if sg.get("temperature", 0.0) > 0)
    if stats["windows"]:
        stats["slowest_window"] = max(stats["windows"], key=lambda w: w[3])
    stats["device"] = actual
    stats["model"] = name
    if meter is not None:
        from amp.lyrics import recheck

        stats["budget"] = meter.record()
        stats["sparse"] = recheck.left(frame_activity(y16), [s for s in segments if not segment_suspect(s)])
    return segments, gaps, language, lang_prob, opts
