"""가사 인식 모델의 공통 어댑터 (v0.8.0). 무엇을 받고 무엇을 내는지를 한 모양으로 맞춘다. torch·Qt를 불러오지 않는다.

- 기본은 지금까지의 Whisper다. 다른 모델은 사용자가 고르고 폴더를 정해야 돈다. 내려받지 않는다
- 폴더의 파일을 먼저 확인한다(``check``). 빠지거나 깨졌으면 실행하지 않고 까닭을 말한다. 다른 모델로 대신하지 않는다
- 결과는 작업 프로세스가 적은 asr.json이다. ``validate`` 가 시각과 글자를 확인한 뒤에만 초안으로 만든다
- 단어 시각이나 확신 값이 없는 모델은 없다고 적는다. 0이나 1로 채우지 않는다

음절 시각은 어느 모델을 쓰든 MMS_FA가 따로 찾는다. 구절 시각만 내는 모델도 초안 검토와 저장까지 같은 길로 간다."""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass, replace
from pathlib import Path

from amp.lyrics.asr import AsrError

WORD, PHRASE = "word", "phrase"  # 모델이 내는 시각의 단위
WHISPER, WHISPER_LOCAL, QWEN3 = "whisper", "whisper-local", "qwen3-asr-0.6b"
READY, NOT_SET, MISSING, BROKEN, NO_ENV = "ready", "not_set", "missing", "broken", "no_env"
STATE_TEXT = {READY: "실행할 수 있음", NOT_SET: "폴더를 정하지 않음", MISSING: "파일이 없음", BROKEN: "파일이 맞지 않음", NO_ENV: "실행 환경이 없음"}


@dataclass(frozen=True)
class Spec:
    """모델 하나의 능력과 조건. 값은 배포처가 밝힌 것이고, 이 저장소에서 잰 것은 measured에 근거 문서를 적는다."""

    key: str
    name: str
    languages: tuple[str, ...]
    time_unit: str
    confidence: bool
    cancel: str
    memory: str
    code_license: str
    weights_license: str
    source: str
    singing: str  # 노래로 학습했는가
    version: str = ""
    experimental: bool = True
    own_env: bool = False  # 따로 만든 Python 환경에서 돈다 (앱의 환경과 패키지 판이 부딪친다)
    modules: tuple[str, ...] = ()
    measured: str = ""

    def rows(self) -> list[tuple[str, str]]:
        """화면과 보고서에 보이는 항목."""
        return [("지원 언어", ", ".join({"ko": "한국어", "ja": "일본어", "en": "영어"}[x] for x in self.languages)), ("시각 단위", {WORD: "단어", PHRASE: "구절 (쉼에서 나눈 덩어리). 단어 시각 없음"}[self.time_unit]),
                ("확신 값", "단어마다 있음" if self.confidence else "없음"), ("취소", self.cancel), ("메모리", self.memory), ("노래로 학습", self.singing), ("코드 이용 조건", self.code_license), ("가중치 이용 조건", self.weights_license),
                ("출처", self.source), *([("실행 환경", "따로 만든 Python 환경이 필요합니다")] if self.own_env else [])]


SPECS: dict[str, Spec] = {s.key: s for s in (
    Spec(WHISPER, "Whisper (기본)", ("ko", "ja", "en"), WORD, True, "토큰마다 확인. 모델 호출이 멈추면 프로세스를 끝냄", "turbo는 CPU에서 RAM 약 5.1GB (잰 값)", "MIT", "MIT", "openai-whisper 패키지", "아니오 (말소리 위주)",
         version="turbo · large-v3", experimental=False, modules=("whisper", "torch"), measured="docs/eval_v080/timing.md"),
    Spec(WHISPER_LOCAL, "내 컴퓨터의 Whisper 계열 모델", ("ko", "ja", "en"), WORD, True, "Whisper와 같음", "가중치 크기에 따라 다름", "MIT", "모델을 받은 곳의 조건을 확인하세요", "직접 고른 폴더나 .pt 파일. 노래로 미세 조정한 모델을 여기에 넣습니다", "모델에 따라 다름",
         modules=("whisper", "torch")),
    Spec(QWEN3, "Qwen3-ASR-0.6B (실험)", ("ko", "ja", "en"), PHRASE, False, "토큰마다 확인. 모델 호출이 멈추면 프로세스를 끝냄", "가중치 1.9GB. CPU에서는 32비트로 풀어 약 두 배", "Apache-2.0", "Apache-2.0", "Qwen/Qwen3-ASR-0.6B (Hugging Face)",
         "배포처가 노래도 다룬다고 밝힌 일반 모델. 노래 전용은 아님", version="0.6B", own_env=True, modules=("torch", "transformers", "qwen_asr"), measured="docs/eval_v080/recognizers.md"),
)}


@dataclass(frozen=True)
class Choice:
    """요청에 넣는 값. 기본 Whisper면 요청에 넣지 않는다 (작업 인자와 보관본의 열쇠가 예전과 같다)."""

    key: str
    path: str = ""  # 모델 폴더나 파일
    python: str = ""  # own_env일 때 그 환경의 python 실행 파일
    fingerprint: str = ""  # check가 적은 파일의 지문. 파일이 바뀌면 보관본을 다시 쓰지 않는다

    @property
    def spec(self) -> Spec:
        return SPECS[self.key]


@dataclass(frozen=True)
class Status:
    state: str
    why: str = ""
    fingerprint: str = ""
    dims: dict | None = None

    @property
    def ok(self) -> bool:
        return self.state == READY

    @property
    def text(self) -> str:
        return STATE_TEXT[self.state] + (f": {self.why}" if self.why else "")


# --- 파일 확인 --------------------------------------------------------------------------------

QWEN_FILES = ("config.json", "model.safetensors", "merges.txt", "vocab.json", "tokenizer_config.json", "preprocessor_config.json", "chat_template.json")
QWEN_SHAPE = {"thinker.audio_tower.layers.0.self_attn.q_proj.weight": 2, "thinker.model.embed_tokens.weight": 2}
HF_NEED = ("d_model", "encoder_layers", "decoder_layers", "encoder_attention_heads", "decoder_attention_heads", "num_mel_bins", "vocab_size")


def header(path: Path) -> dict:
    """safetensors의 머리. 텐서를 읽지 않고, 파일의 길이가 머리에 적힌 것과 맞는지만 본다."""
    with open(path, "rb") as f:
        size = path.stat().st_size
        n = struct.unpack("<Q", f.read(8))[0]
        if not 2 <= n <= min(size - 8, 100_000_000):
            raise ValueError("머리의 길이가 이상합니다")
        head = json.loads(f.read(n))
    head.pop("__metadata__", None)
    end = max((v["data_offsets"][1] for v in head.values()), default=0)
    if 8 + n + end != size:
        raise ValueError(f"파일이 {size:,}바이트인데 {8 + n + end:,}바이트여야 합니다. 받다가 끊겼을 수 있습니다")
    return head


def _print_of(path: Path, files) -> str:
    import hashlib

    h = hashlib.sha256()
    for f in files:
        p = path / f if path.is_dir() else path
        with open(p, "rb") as fh:
            h.update(f"{f}:{p.stat().st_size}:".encode())
            h.update(fh.read(1 << 20))
            if p.stat().st_size > 1 << 21:
                fh.seek(-(1 << 20), 2)
                h.update(fh.read(1 << 20))
    return h.hexdigest()[:24]


def check(c: Choice, probe=None) -> Status:
    """실행하기 전에 파일과 환경을 본다. 모델을 불러오지 않는다. probe(python, modules) → 빠진 모듈 (시험에서 바꾼다)."""
    if c.key == WHISPER:
        return Status(READY)
    if not c.path:
        return Status(NOT_SET, "모델 폴더를 먼저 고르세요")
    p = Path(c.path)
    if not p.exists():
        return Status(MISSING, "고른 자리에 아무것도 없습니다")
    try:
        got = _check_qwen(p) if c.key == QWEN3 else _check_whisper(p)
    except (OSError, ValueError, KeyError, TypeError, struct.error) as e:
        return Status(BROKEN, str(e) if isinstance(e, ValueError) and not isinstance(e, json.JSONDecodeError) else f"파일을 읽지 못했습니다 ({type(e).__name__})")
    if got.ok and c.spec.own_env:
        if not c.python:
            return Status(NO_ENV, "이 모델은 따로 만든 Python 환경이 필요합니다. 그 환경의 python 실행 파일을 고르세요")
        if not Path(c.python).is_file():
            return Status(NO_ENV, "고른 python 실행 파일이 없습니다")
        if gone := (probe or missing_modules)(c.python, c.spec.modules):
            return Status(NO_ENV, "그 환경에 없는 패키지: " + ", ".join(gone))
    return got


def missing_modules(python: str, modules: tuple[str, ...]) -> list[str]:
    """그 Python에서 찾을 수 없는 모듈. 불러오지 않고 찾기만 한다."""
    import os
    import subprocess

    code = "import importlib.util as u, sys; print(','.join(m for m in sys.argv[1:] if u.find_spec(m) is None))"
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    try:
        r = subprocess.run([python, "-I", "-c", code, *modules], capture_output=True, text=True, timeout=60, creationflags=flags)
    except (OSError, subprocess.SubprocessError):
        return ["(python을 실행하지 못함)"]
    return [x for x in r.stdout.strip().split(",") if x] if r.returncode == 0 else ["(python을 실행하지 못함)"]


def _check_qwen(p: Path) -> Status:
    if not p.is_dir():
        return Status(BROKEN, "폴더를 고르세요")
    if gone := [f for f in QWEN_FILES if not (p / f).is_file()]:
        return Status(MISSING, ", ".join(gone))
    cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
    if cfg.get("model_type") != "qwen3_asr":
        return Status(BROKEN, f"Qwen3-ASR의 설정 파일이 아닙니다 (model_type: {cfg.get('model_type')})")
    said = {str(x).lower() for x in cfg.get("support_languages") or ()}
    if not {"korean", "japanese", "english"} <= said:
        return Status(BROKEN, "한국어·일본어·영어를 모두 다루는 판이 아닙니다")
    head = header(p / "model.safetensors")
    for k, dims in QWEN_SHAPE.items():
        if k not in head or len(head[k]["shape"]) != dims:
            return Status(BROKEN, f"가중치에 있어야 할 값이 없습니다 ({k})")
    return Status(READY, fingerprint=_print_of(p, QWEN_FILES))


def _check_whisper(p: Path) -> Status:
    """openai-whisper의 .pt 하나, 또는 transformers 형식의 폴더 (config.json + model.safetensors)."""
    if p.is_file():
        if p.suffix != ".pt":
            return Status(BROKEN, "Whisper의 .pt 파일이나 모델 폴더를 고르세요")
        return Status(READY, fingerprint=_print_of(p, (p.name,)))  # 안의 크기는 불러올 때 본다 (torch가 있어야 읽을 수 있다)
    if gone := [f for f in ("config.json", "model.safetensors") if not (p / f).is_file()]:
        return Status(MISSING, ", ".join(gone) + (". 여러 조각으로 나뉜 가중치는 하나로 합쳐야 합니다" if (p / "model.safetensors.index.json").exists() else ""))
    cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
    if cfg.get("model_type") != "whisper":
        return Status(BROKEN, f"Whisper 계열의 설정 파일이 아닙니다 (model_type: {cfg.get('model_type')})")
    if gone := [k for k in HF_NEED if k not in cfg]:
        return Status(BROKEN, "설정에 없는 값: " + ", ".join(gone))
    dims = dims_of(cfg)
    head, need = header(p / "model.safetensors"), hf_names(dims)
    have = set(head) - {"proj_out.weight", "model.encoder.embed_positions.weight"}
    if left := sorted(set(need) - {"model.encoder.embed_positions.weight"} - have):
        return Status(BROKEN, f"가중치에 없는 값 {len(left)}개 (예: {left[0]})")
    if more := sorted(have - set(need)):
        return Status(BROKEN, f"Whisper에 없는 값 {len(more)}개 (예: {more[0]}). LoRA처럼 덧붙인 가중치는 본체와 합친 뒤에 고르세요")
    if head["model.decoder.embed_tokens.weight"]["shape"] != [dims["n_vocab"], dims["n_text_state"]]:
        return Status(BROKEN, "낱말 표의 크기가 설정과 다릅니다")
    if dims["n_vocab"] not in (51865, 51866):
        return Status(BROKEN, "여러 언어를 다루는 Whisper가 아닙니다 (영어 전용이거나 낱말 표를 바꾼 모델)")
    return Status(READY, fingerprint=_print_of(p, ("config.json", "model.safetensors")), dims=dims)


def dims_of(cfg: dict) -> dict:
    """transformers의 설정 → openai-whisper의 ModelDimensions."""
    return {"n_mels": cfg["num_mel_bins"], "n_audio_ctx": cfg.get("max_source_positions", 1500), "n_audio_state": cfg["d_model"], "n_audio_head": cfg["encoder_attention_heads"], "n_audio_layer": cfg["encoder_layers"],
            "n_vocab": cfg["vocab_size"], "n_text_ctx": cfg.get("max_target_positions", 448), "n_text_state": cfg["d_model"], "n_text_head": cfg["decoder_attention_heads"], "n_text_layer": cfg["decoder_layers"]}


_BLOCK = {"self_attn.q_proj": "attn.query", "self_attn.k_proj": "attn.key", "self_attn.v_proj": "attn.value", "self_attn.out_proj": "attn.out", "self_attn_layer_norm": "attn_ln", "fc1": "mlp.0", "fc2": "mlp.2", "final_layer_norm": "mlp_ln"}
_CROSS = {f"encoder_attn.{a}": f"cross_attn.{b}" for a, b in (("q_proj", "query"), ("k_proj", "key"), ("v_proj", "value"), ("out_proj", "out"))} | {"encoder_attn_layer_norm": "cross_attn_ln"}


def hf_names(dims: dict) -> dict[str, str]:
    """transformers의 이름 → openai-whisper의 이름."""
    out = {"model.encoder.embed_positions.weight": "encoder.positional_embedding", "model.decoder.embed_positions.weight": "decoder.positional_embedding", "model.decoder.embed_tokens.weight": "decoder.token_embedding.weight"}
    for x in ("weight", "bias"):
        out |= {f"model.encoder.conv1.{x}": f"encoder.conv1.{x}", f"model.encoder.conv2.{x}": f"encoder.conv2.{x}", f"model.encoder.layer_norm.{x}": f"encoder.ln_post.{x}", f"model.decoder.layer_norm.{x}": f"decoder.ln.{x}"}
    for side, n, table in (("encoder", dims["n_audio_layer"], _BLOCK), ("decoder", dims["n_text_layer"], _BLOCK | _CROSS)):
        for k in range(n):
            for a, b in table.items():
                for x in ("weight", "bias"):
                    if x == "bias" and a.endswith("k_proj"):
                        continue
                    out[f"model.{side}.layers.{k}.{a}.{x}"] = f"{side}.blocks.{k}.{b}.{x}"
    return out


# --- 결과 확인 --------------------------------------------------------------------------------


def validate(raw: dict, duration: float, spec: Spec) -> list[str]:
    """작업 프로세스가 적은 결과를 확인한다. 초안으로 쓸 수 없으면 AsrError, 고쳐 쓴 것이 있으면 알릴 글을 돌려준다."""
    notes: list[str] = []
    segs = raw.get("segments")
    if not isinstance(segs, list) or not isinstance(raw.get("language"), str):
        raise AsrError("bad_output", f"{spec.name}의 결과 모양이 다릅니다. 초안으로 만들지 않았습니다.")
    last, keep = 0.0, []
    for s in segs:
        try:
            a, b, text = float(s["start"]), float(s["end"]), s["text"]
            words = [(w["text"], float(w["start"]), float(w["end"]), w.get("probability")) for w in s.get("words") or ()]
        except (KeyError, TypeError, ValueError):
            raise AsrError("bad_output", f"{spec.name}의 결과에 시각이나 글자가 빠져 있습니다. 초안으로 만들지 않았습니다.") from None
        if not isinstance(text, str) or not all(map(math.isfinite, (a, b, *(x for w in words for x in w[1:3])))) or b < a or a < -0.05 or b > duration + 1.0 or any(y < x for _t, x, y, _p in words):
            raise AsrError("bad_output", f"{spec.name}의 결과에 쓸 수 없는 시각이 있습니다 ({a:.2f}~{b:.2f}초). 초안으로 만들지 않았습니다.")
        if a < last - 0.5:
            raise AsrError("bad_output", f"{spec.name}의 구간이 시간 순서가 아닙니다. 초안으로 만들지 않았습니다.")
        if any(p is not None and not 0.0 <= float(p) <= 1.0 for *_x, p in words):
            raise AsrError("bad_output", f"{spec.name}의 확신 값이 0~1을 벗어납니다. 초안으로 만들지 않았습니다.")
        if spec.time_unit == PHRASE and words:
            raise AsrError("bad_output", f"{spec.name}은 단어 시각을 내지 않는 모델인데 결과에 단어 시각이 있습니다. 지어낸 시각일 수 있어 쓰지 않았습니다.")
        last = max(last, a)
        if text.strip():
            keep.append(s)
    if len(keep) != len(segs):
        notes.append(f"글자가 없는 구간 {len(segs) - len(keep)}개는 뺐습니다.")
    raw["segments"] = keep
    if spec.time_unit == PHRASE and keep:
        notes.append(f"{spec.name}은 단어 시각과 확신 값을 내지 않습니다. 줄의 시각은 쉼에서 나눈 구간의 시각입니다.")
    return notes


def ready(c: Choice, probe=None) -> Choice:
    """확인을 마친 선택. 쓸 수 없으면 까닭과 함께 멈춘다."""
    st = check(c, probe)
    if not st.ok:
        raise AsrError({NOT_SET: "model_missing", MISSING: "model_missing", BROKEN: "model_damaged", NO_ENV: "missing_dependency"}[st.state], f"{c.spec.name}: {st.text}. 다른 모델로 바꿔 실행하지 않았습니다.")
    return replace(c, fingerprint=st.fingerprint)
