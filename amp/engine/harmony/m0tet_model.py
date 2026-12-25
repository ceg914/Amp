"""M0TET linear 모델 추론 (v0.7.4.4, 추론 전용, PyTorch만 사용). 작업 프로세스에서만 import한다.

공식 코드 github.com/Junst/m0tet 커밋 f5b415c14178d34937b959e9fd683982c9ce0fb7의 m0tet/network.py·inference.py·decode.py(MIT,
Copyright (c) 2026 Junyoung Koh and Hao-Wen Dong)에서 linear 가중치의 추론에 필요한 계산만 옮기고 고쳤다. 고지 전문은 LICENSE-m0tet.txt.
모듈·파라미터 이름을 원본과 같게 두어 공식 가중치를 그대로 읽는다. 가중치는 이 프로그램에 들어 있지 않다.

바꾼 것과 이유
- torchaudio를 쓰지 않는다. 공식 코드의 linear 경로가 실제로 부르는 것은 리샘플 하나뿐이라 같은 식을 torch로 썼다 (resample).
  torchaudio는 PyTorch와 버전을 맞춰야 해서, 이미 설치된 PyTorch와 어긋날 수 있다
- 쓰지 않는 분기(스트리밍, 다른 위치 인코딩, 다른 위상 입력, 학습용 머리)를 뺐다. 설정 파일의 값이 옮긴 것과 다르면 실행하지 않는다
- 어텐션을 torch의 scaled_dot_product_attention으로 계산한다. 식은 같고 30초 조각에서 쓰는 메모리가 줄어든다
- 마지막 조각이 1024샘플 이하면 공식 코드는 오류로 끝난다. 0을 이어 붙여 계산하고 원래 길이만큼만 남긴다
- 허깅페이스에서 내려받는 경로가 없다. 고른 폴더의 파일만 읽는다

기본값은 공식 코드와 같다: 30초 조각(5168홉), 음색으로 조각 잇기, 유성 문턱 0.5, 비터비 경로.
"""

from __future__ import annotations

import gc
import hashlib
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from amp.engine.harmony import analysis as HA
from amp.engine.harmony.m0tet import (CODE_COMMIT, CONFIG, HOP, PORT_VERSION, RATE, SEGMENT_HOPS, VOICING, WEIGHTS_LICENSE, WEIGHTS_REVISION, WEIGHTS_SHA256, ModelError,
                                      check_config, model_window, read_tensors, to_result)

BINS, CENTS_PER_BIN, F_REF = 360, 20, 32.70  # 0번 칸이 C1
VITERBI_A, VITERBI_B, VITERBI_W = 0.15, 6.0, 25


# --- 신경망 ---------------------------------------------------------------------------------


class _Rope(nn.Module):
    def __init__(self, dim: int, max_len: int) -> None:
        super().__init__()
        self.register_buffer("inv_freq", torch.zeros(dim // 2))
        self.register_buffer("cos_cached", torch.zeros(max_len, dim // 2))
        self.register_buffer("sin_cached", torch.zeros(max_len, dim // 2))


def _rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-b, a), dim=-1) * sin


class _Attention(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.q_proj, self.k_proj, self.v_proj, self.out_proj = (nn.Linear(dim, dim) for _ in range(4))

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        q, k, v = (p(x).view(B, T, self.heads, D // self.heads).transpose(1, 2) for p in (self.q_proj, self.k_proj, self.v_proj))
        out = F.scaled_dot_product_attention(_rotate(q, cos, sin), _rotate(k, cos, sin), v)
        return self.out_proj(out.transpose(1, 2).reshape(B, T, D))


def _ffn(dim: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(dim, hidden), nn.SiLU(), nn.Identity(), nn.Linear(hidden, dim))  # Identity 자리는 원본의 Dropout (이름을 맞춤)


class _Block(nn.Module):
    def __init__(self, dim: int, heads: int, hidden: int, kernel: int) -> None:
        super().__init__()
        self.ffn1_norm, self.ffn1 = nn.LayerNorm(dim), _ffn(dim, hidden)
        self.attn_norm, self.attn = nn.LayerNorm(dim), _Attention(dim, heads)
        self.conv_norm = nn.LayerNorm(dim)
        self.conv = nn.Sequential(nn.Conv1d(dim, 2 * dim, 1), nn.GLU(dim=1), nn.Conv1d(dim, dim, kernel, padding=kernel // 2, groups=dim),
                                  nn.BatchNorm1d(dim), nn.SiLU(), nn.Conv1d(dim, dim, 1))
        self.ffn2_norm, self.ffn2 = nn.LayerNorm(dim), _ffn(dim, hidden)
        self.final_norm = nn.LayerNorm(dim)

    def forward(self, x, cos, sin):
        x = x + 0.5 * self.ffn1(self.ffn1_norm(x))
        x = x + self.attn(self.attn_norm(x), cos, sin)
        x = x + self.conv(self.conv_norm(x).transpose(1, 2)).transpose(1, 2)
        x = x + 0.5 * self.ffn2(self.ffn2_norm(x))
        return self.final_norm(x)


class _Encoder(nn.Module):
    def __init__(self, m: dict) -> None:
        super().__init__()
        self.rope = _Rope(m["conformer_dim"] // m["num_heads"], m["max_seq_len"])
        self.layers = nn.ModuleList(_Block(m["conformer_dim"], m["num_heads"], m["ffn_dim"], m["depthwise_conv_kernel_size"]) for _ in range(m["num_layers"]))

    def forward(self, x):
        T = x.shape[1]
        cos, sin = (torch.cat([t[:T], t[:T]], dim=-1)[None, None] for t in (self.rope.cos_cached, self.rope.sin_cached))
        for layer in self.layers:
            x = layer(x, cos, sin)
        return x


class _PreNet(nn.Module):
    def __init__(self, channels: int, bins: int, dim: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(channels, 32, 3, padding=1), nn.BatchNorm2d(32), nn.GELU(), nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64),
                                  nn.GELU(), nn.Conv2d(64, 1, 1))
        self.proj = nn.Sequential(nn.Linear(bins, dim), nn.LayerNorm(dim))

    def forward(self, x):  # (B, 채널, T, 칸)
        return self.proj(self.conv(x.permute(0, 1, 3, 2)).squeeze(1).permute(0, 2, 1))


class _Head(nn.Module):
    def __init__(self, dim: int, slots: int, bins: int, timbre: int) -> None:
        super().__init__()
        self.slots, self.k = slots, bins + 1  # 마지막 칸은 '소리 없음'
        self.proj = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Identity(), nn.Linear(dim, slots * (self.k + 1 + timbre)))

    def forward(self, x):
        h = self.proj(x).view(*x.shape[:2], self.slots, -1)
        return h[..., : self.k], h[..., self.k], F.normalize(h[..., self.k + 1:], dim=-1, eps=1e-8)


class Network(nn.Module):
    """소리 조각 (L,) 44.1kHz → 높이 점수 (T, 슬롯, 361), 유성 점수 (T, 슬롯), 음색 (T, 슬롯, 64)."""

    def __init__(self) -> None:
        super().__init__()
        m = CONFIG["model"]
        self.input_proj = _PreNet(2, m["num_bins"], m["conformer_dim"])
        self.conformer = _Encoder(m)
        self.head = _Head(m["conformer_dim"], m["v_max"], m["num_bins"], m["timbre_dim"])
        self.register_buffer("window", torch.hann_window(CONFIG["features"]["n_fft"]), persistent=False)

    def features(self, x):
        """STFT 앞쪽 360칸의 로그 크기와, 이웃 프레임 사이의 위상 차이(-1~1)."""
        n = CONFIG["features"]["n_fft"]
        spec = torch.stft(x[None], n, HOP, win_length=n, window=self.window, return_complex=True)[:, :BINS]
        d = F.pad(torch.diff(spec.angle(), dim=-1), (1, 0))
        d = (torch.remainder(d + np.pi, 2 * np.pi) - np.pi) / np.pi
        return torch.stack([torch.log1p(spec.abs()), d], dim=1).transpose(2, 3)  # (1, 2, T, 칸)

    def forward(self, x):
        p, v, t = self.head(self.conformer(self.input_proj(self.features(x))))
        return p[0].float(), v[0].float(), t[0].float()


# --- 앞뒤 계산 -------------------------------------------------------------------------------


def resample(x: torch.Tensor, orig: int, new: int, width: int = 6, rolloff: float = 0.99) -> torch.Tensor:
    """(L,) 소리의 샘플레이트 바꾸기. torchaudio.functional.resample의 기본값(sinc_interp_hann)과 같은 식이다."""
    if orig == new:
        return x
    g = math.gcd(int(orig), int(new))
    o, n = int(orig) // g, int(new) // g
    base = min(o, n) * rolloff
    w = math.ceil(width * o / base)
    idx = torch.arange(-w, w + o, dtype=torch.float32)[None, None] / o  # 공식 경로도 커널을 float32로 만든다
    t = ((torch.arange(0, -n, -1, dtype=torch.float32)[:, None, None] / n + idx) * base).clamp_(-width, width)
    win = torch.cos(t * math.pi / width / 2) ** 2
    t = t * math.pi
    k = (torch.where(t == 0, torch.ones_like(t), t.sin() / t) * (win * (base / o)))
    y = F.conv1d(F.pad(x[None, None], (w, w + o)), k.to(x.device), stride=o)
    return y.transpose(1, 2).reshape(-1)[: math.ceil(n * len(x) / o)]


def viterbi(logits: torch.Tensor, voiced: torch.Tensor) -> torch.Tensor:
    """슬롯마다 높이 칸을 지나는 매끄러운 길 하나. logits (V, T, 361), voiced (V, T) → 칸 번호 (V, T).
    한 칸 움직일 때마다 A를 물리고, 어떤 뜀도 B까지만 물린다. 무성 프레임에는 근거가 없어 쉼표를 자유롭게 건넌다."""
    em = torch.log_softmax(logits[..., :BINS], -1) * voiced[..., None]
    V, T, S = em.shape
    dev, W = em.device, VITERBI_W
    cost = -VITERBI_A * torch.arange(-W, W + 1, device=dev).abs().float()
    base = torch.arange(S, device=dev)
    back = torch.empty((V, T, S), dtype=torch.int16, device=dev)
    pad = torch.full((V, W), -1e9, device=dev)
    d = em[:, 0]
    for t in range(1, T):
        near, i = (torch.cat([pad, d, pad], 1).unfold(1, 2 * W + 1, 1) + cost).max(-1)
        far, j = d.max(-1)
        jump = (far - VITERBI_B)[:, None] > near
        back[:, t] = torch.where(jump, j[:, None].expand_as(i), (base + i - W).clamp(0, S - 1)).to(torch.int16)
        d = torch.where(jump, (far - VITERBI_B)[:, None].expand_as(near), near) + em[:, t]
    path = torch.empty((V, T), dtype=torch.long, device=dev)
    path[:, -1] = d.argmax(-1)
    for t in range(T - 1, 0, -1):
        path[:, t - 1] = back[:, t].gather(1, path[:, t:t + 1]).squeeze(1).long()
    return path


def _hz(logits: torch.Tensor, peak: torch.Tensor) -> torch.Tensor:
    """(T, V, 361)과 길 (T, V) → Hz. 길 둘레 9칸의 확률 가중 평균."""
    p = logits[..., :BINS].softmax(-1)
    idx = (peak[..., None] + torch.arange(-4, 5, device=peak.device)).clamp(0, BINS - 1)
    w = p.gather(-1, idx)
    return F_REF * 2 ** ((idx.float() * CENTS_PER_BIN * w).sum(-1) / w.sum(-1).clamp_min(1e-8) / 1200)


def _slot_means(timbre: torch.Tensor, voicing: torch.Tensor) -> torch.Tensor:
    """유성 확률로 가중한 슬롯별 평균 음색 (V, 64). 한 번도 소리 내지 않은 슬롯은 0."""
    w = voicing[..., None]
    return F.normalize((timbre * w).sum(0) / w.sum(0).clamp_min(1e-6), dim=-1, eps=1e-8) * (voicing.sum(0) >= 0.5)[:, None]


# --- 실행 -----------------------------------------------------------------------------------


def pick_device(want: str = "auto") -> str:
    """auto는 GPU가 있으면 GPU. cuda를 골랐는데 없으면 CPU로 몰래 바꾸지 않고 알린다."""
    if want not in ("auto", "cpu", "cuda"):
        raise ValueError(f"모르는 장치입니다: {want}")
    have = want != "cpu" and torch.cuda.is_available()
    if want == "cuda" and not have:
        raise ModelError("no_cuda", "CUDA GPU를 쓸 수 없습니다. 장치를 '자동'이나 'CPU'로 바꾸세요.")
    return "cuda" if have else "cpu"


def load(folder: str | Path, device: str = "cpu") -> Network:
    """linear 폴더의 공식 가중치. 파일의 SHA-256이 확인해 둔 값과 다르면 읽지 않는다."""
    d = Path(folder)
    check_config((d / "train_config.yaml").read_text(encoding="utf-8"))
    data = (d / "model.safetensors").read_bytes()
    if hashlib.sha256(data).hexdigest() != WEIGHTS_SHA256:
        raise ModelError("m0tet_broken", "model.safetensors의 내용이 확인해 둔 공식 파일과 다릅니다. 받다가 깨졌거나 다른 버전입니다. 다시 받아 주세요.")
    net = Network()
    net.load_state_dict({k: torch.from_numpy(v) for k, v in read_tensors(data).items()})
    return net.eval().requires_grad_(False).to(device)


def _is_oom(e: Exception) -> bool:
    s = str(e).lower()
    return isinstance(e, (MemoryError, torch.cuda.OutOfMemoryError)) or "out of memory" in s or "not enough memory" in s or "can't allocate memory" in s


@torch.inference_mode()
def transcribe(net: Network, audio: np.ndarray, sr: int, progress: Callable[[float, str], None] | None = None) -> dict:
    """모노 소리 (L,) → times (T,), f0 (5, T) Hz(0 = 무성), voicing (5, T), timbre (5, 64), slot_perms (조각 수, 5). 공식 transcribe와 같은 출력."""
    from scipy.optimize import linear_sum_assignment

    report = progress or (lambda f, m: None)
    dev = net.window.device
    x = resample(torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)), sr, RATE)
    span, n_fft = SEGMENT_HOPS * HOP, CONFIG["features"]["n_fft"]
    starts = range(0, max(1, len(x)), span)
    logits, voicing, timbre, perms, prev = [], [], [], [], None
    for i, s in enumerate(starts):
        report(0.85 * i / len(starts), f"M0TET 추론 {i + 1}/{len(starts)}")
        part = x[s: s + span]
        frames = SEGMENT_HOPS if s + span < len(x) else 1 + len(part) // HOP
        if len(part) <= n_fft // 2:
            part = F.pad(part, (0, n_fft - len(part)))
        p, v, z = (o[:frames] for o in net(part.to(dev)))
        v = v.sigmoid()
        cur = _slot_means(z, v)
        perm = np.arange(v.shape[1])
        if prev is not None:
            perm = linear_sum_assignment(-(prev @ cur.T).cpu().numpy())[1]
            at = torch.as_tensor(perm, device=dev)
            p, v, z, cur = p.index_select(1, at), v.index_select(1, at), z.index_select(1, at), cur.index_select(0, at)
        prev = cur
        for box, o in ((logits, p), (voicing, v), (timbre, z), (perms, perm)):
            box.append(o)
    report(0.88, "M0TET 높이 경로 계산")
    p, v, z = torch.cat(logits), torch.cat(voicing), torch.cat(timbre)
    del logits
    on = v > VOICING
    threads = torch.get_num_threads()
    try:
        # 프레임마다 작은 연산을 수천 번 부른다. 여러 스레드로 돌리면 CPU가 바쁠 때 서로 기다리느라 몇십 배 느려졌다. 결과는 같다
        torch.set_num_threads(1)
        path = viterbi(p.transpose(0, 1), on.t()).t()
    finally:
        torch.set_num_threads(threads)
    f0 = _hz(p, path) * on
    report(1.0, "M0TET 추론 완료")
    return {"times": np.arange(len(f0)) * HOP / RATE, "f0": f0.T.cpu().numpy(), "voicing": v.T.cpu().numpy(), "timbre": _slot_means(z, v).cpu().numpy(),
            "slot_perms": np.stack(perms)}


def analyze_array(y: np.ndarray, sr: int, settings: HA.HarmonySettings, start: float | None = None, end: float | None = None, folder: str | Path = "",
                  net: Network | None = None, device: str = "auto", progress: Callable[[float, str], None] | None = None) -> HA.RegionResult:
    """곡 전체 모노 소리에서 [start, end] 구간을 분석한다. analysis.analyze_array와 같은 쓰임새. 앱과 평가 도구가 함께 쓴다.
    net을 주면 불러온 모델을 다시 쓴다 (평가·속도 측정용)."""
    dur = len(y) / sr
    a, b = HA.check_region(0.0 if start is None else start, dur if end is None else end, dur)
    w = model_window(len(y), sr, a, b)
    seg = y[w.read_start:w.read_end]
    out, info = (transcribe(net, seg, sr, progress), {"device": net.window.device.type}) if net is not None else run(folder, seg, sr, device, progress)
    r = to_result(out, w, settings)
    r.meta["model_run"] = {**info, "weights_sha256": WEIGHTS_SHA256, "weights_revision": WEIGHTS_REVISION, "code_commit": CODE_COMMIT, "port": PORT_VERSION,
                           "weights_license": WEIGHTS_LICENSE}
    return r


def run(folder: str | Path, audio: np.ndarray, sr: int, device: str = "auto", progress: Callable[[float, str], None] | None = None) -> tuple[dict, dict]:
    """불러와서 한 번 추론한다. (출력, {device, load_s, infer_s}). GPU 메모리가 모자라면 정리하고 oom_gpu로 알린다 (CPU로 몰래 바꾸지 않는다)."""
    import time

    dev = pick_device(device)
    report = progress or (lambda f, m: None)
    net = None
    try:
        report(0.0, "M0TET 불러오는 중")
        t0 = time.perf_counter()
        net = load(folder, dev)
        t1 = time.perf_counter()
        out = transcribe(net, audio, sr, lambda f, m: report(0.05 + 0.95 * f, m))
        return out, {"device": dev, "load_s": round(t1 - t0, 3), "infer_s": round(time.perf_counter() - t1, 3)}
    except ModelError:
        raise
    except (RuntimeError, MemoryError) as e:
        if _is_oom(e):
            if dev == "cuda":
                raise ModelError("oom_gpu", "GPU 메모리가 부족합니다.") from e
            raise ModelError("oom_model", "메모리가 부족해 M0TET을 실행하지 못했습니다. 구간을 30초 아래로 줄이거나 다른 프로그램을 닫아 보세요.") from e
        if dev == "cuda":
            raise ModelError("device_unsupported", f"이 GPU에서 M0TET을 실행하지 못했습니다. 장치를 'CPU'로 바꿔 보세요. ({str(e).splitlines()[0][:160]})") from e
        raise
    finally:
        del net
        gc.collect()
        if dev == "cuda":
            torch.cuda.empty_cache()
