"""사용자가 고른 Whisper 계열 모델을 불러온다 (v0.8.0). 노래로 미세 조정한 모델은 대개 transformers 형식의 폴더로 나온다.

값의 이름만 openai-whisper의 것으로 바꾸고 값은 고치지 않는다. 빠지거나 남는 값이 있으면 불러오지 않는다. 내려받지 않는다."""

from __future__ import annotations

import json
from pathlib import Path

from amp.lyrics import recognizers as RC
from amp.lyrics.asr import LOCAL, AsrError, build_from_checkpoint

NEED = ("n_mels", "n_audio_ctx", "n_audio_state", "n_audio_head", "n_audio_layer", "n_vocab", "n_text_ctx", "n_text_state", "n_text_head", "n_text_layer")


def tensors(path: Path) -> dict:
    """model.safetensors → {이름: 텐서}. 머리가 가리키는 자리만 읽는다 (파일 안의 코드를 실행하지 않는다)."""
    import torch

    kinds = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16, "F64": torch.float64}
    head = RC.header(path)
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        out = {}
        for k, v in head.items():
            if v["dtype"] not in kinds:
                raise ValueError(f"다루지 않는 수의 형식입니다: {v['dtype']} ({k})")
            a, b = v["data_offsets"]
            f.seek(8 + n + a)
            out[k] = torch.frombuffer(bytearray(f.read(b - a)), dtype=kinds[v["dtype"]]).reshape(v["shape"])
    return out


def checkpoint(path: Path) -> tuple[dict, list | None]:
    """({"dims", "model_state_dict"}, 단어 시각에 쓸 헤드)."""
    import torch

    if path.is_file():
        ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if not isinstance(ck, dict) or not isinstance(ck.get("dims"), dict) or set(NEED) - set(ck["dims"]) or "model_state_dict" not in ck:
            raise ValueError("openai-whisper 형식의 .pt가 아닙니다")
        return {"dims": {k: ck["dims"][k] for k in NEED}, "model_state_dict": ck["model_state_dict"]}, None
    cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
    dims, got = RC.dims_of(cfg), tensors(path / "model.safetensors")
    state = {new: got[old] for old, new in RC.hf_names(dims).items() if old in got}
    if "encoder.positional_embedding" not in state:  # 배우지 않는 사인파라 빠져 있을 수 있다
        from whisper.model import sinusoids

        state["encoder.positional_embedding"] = sinusoids(dims["n_audio_ctx"], dims["n_audio_state"])
    gen = path / "generation_config.json"
    heads = json.loads(gen.read_text(encoding="utf-8")).get("alignment_heads") if gen.is_file() else None
    return {"dims": dims, "model_state_dict": state}, heads


def load(path: str, device: str):
    import torch

    st = RC.check(RC.Choice(RC.WHISPER_LOCAL, path))
    if not st.ok:
        raise AsrError("model_missing" if st.state in (RC.MISSING, RC.NOT_SET) else "model_damaged", f"고른 모델을 쓸 수 없습니다. {st.text}")
    try:
        ck, heads = checkpoint(Path(path))
        if ck["dims"]["n_vocab"] not in (51865, 51866):
            raise ValueError("여러 언어를 다루는 Whisper가 아닙니다")
        model = build_from_checkpoint(ck, LOCAL, device)
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as e:
        if "out of memory" in str(e).lower():
            raise
        raise AsrError("model_damaged", f"고른 모델을 불러오지 못했습니다: {str(e).splitlines()[0][:200]}") from e
    if heads:
        mask = torch.zeros(ck["dims"]["n_text_layer"], ck["dims"]["n_text_head"], dtype=torch.bool)
        for layer, head in heads:
            mask[layer, head] = True
        model.register_buffer("alignment_heads", mask.to_sparse(), persistent=False)
    return model.to(device)
