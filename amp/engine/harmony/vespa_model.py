"""VESPA 성부 분리 추론 (v0.7.5, 추론 전용, PyTorch만 사용). 작업 프로세스에서만 import한다.

공식 코드 github.com/Junst/vespa 커밋 fcde7bfbd0ccf0e1ed90c166fc0736ac98057f35의 vespa/inference.py·frontend.py·separation.py(MIT,
Copyright (c) 2026 Junyoung Koh, Jungwoo Kim, Thomas Sesmat, Zeynel Tok and Carl S. Kim)에서 공개 가중치의 추론에 필요한 계산만 옮기고 고쳤다.
고지 전문은 LICENSE-vespa.txt. 모듈·파라미터 이름을 원본과 같게 두어 공식 가중치를 그대로 읽는다. 가중치는 이 프로그램에 들어 있지 않다.

바꾼 것과 이유
- m0tet·torchaudio 패키지를 쓰지 않는다. 인코더·비터비·리샘플은 m0tet_model.py에 옮겨 둔 같은 계산을 쓴다
- 배음 지도와 마스크를 슬롯마다 따로 계산한다. 값은 같고 쓰는 메모리가 줄어든다
- 마지막이 아닌 조각에서 프레임을 하나 더 남기지 않는다. 공식 코드는 30초마다 f0·times가 파형보다 5.8ms씩 늦어진다
- 마지막 조각이 8192샘플 이하면 공식 코드는 오류로 끝난다. 앞 조각의 끝 1초를 함께 읽고 그만큼 버린다. 소리 전체가 그보다 짧으면 모델 입력에만 0을 붙인다
- 조각을 이을 때 쓴 음색 유사도 표를 함께 돌려준다

그대로 둔 것: 30초 조각을 겹치지 않고 이어 붙인다. 경계의 음색 연결, 유성 문턱 0.5, 비터비 경로, 혼합음의 위상.

v0.7.5.1: separate에 joins.Setting을 주면 조각을 겹쳐 읽고 섞는다 (평가 도구용, 공식 출력과 다르다). 주지 않거나 소리가 조각 하나에 들어가면 위의 방식 그대로다.
"""

from __future__ import annotations

import gc
import hashlib
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from amp.engine.harmony import joins as J
from amp.engine.harmony import vespa as V
from amp.engine.harmony.m0tet import ModelError, read_tensors
from amp.engine.harmony.m0tet_model import BINS, CENTS_PER_BIN, F_REF, _Encoder, _Head, _is_oom, _PreNet, pick_device, resample, viterbi

SPAN = V.SEGMENT_HOPS * V.HOP
EPS = 1e-8
HARMONICS, SIGMA_REL, SIGMA_MIN = 20, 0.03, 30.0


class Transcriber(nn.Module):
    """PQ-STFT 채보기. 소리 조각 (L,) 44.1kHz → 인코더 출력 (T, 256), 높이 점수 (T, 5, 361), 유성 확률 (T, 5), 음색 (T, 5, 64)."""

    def __init__(self) -> None:
        super().__init__()
        m, self.scales = V.CONFIG["model"], V.CONFIG["features"]["scales"]
        self.input_proj = _PreNet(2 * len(self.scales), m["num_bins"], m["conformer_dim"])
        self.conformer = _Encoder(m)
        self.head = _Head(m["conformer_dim"], m["v_max"], m["num_bins"], m["timbre_dim"])
        freqs = F_REF * 2.0 ** (np.arange(BINS) * CENTS_PER_BIN / 1200.0)
        for r, n in enumerate(self.scales):
            self.register_buffer(f"window_{r}", torch.hann_window(n), persistent=False)
            self.register_buffer(f"bins_{r}", torch.tensor(np.clip(np.round(freqs / (V.RATE / n)).astype(np.int64), 0, n // 2)), persistent=False)

    def features(self, x):
        """두 STFT를 20센트 격자에서 읽는다. 채널 순서: 4096의 로그 크기·위상 차이, 16384의 로그 크기·위상 차이."""
        out = []
        for r, n in enumerate(self.scales):
            spec = torch.stft(x[None], n, V.HOP, win_length=n, window=getattr(self, f"window_{r}"), return_complex=True)[:, getattr(self, f"bins_{r}")]
            d = F.pad(torch.diff(spec.angle(), dim=-1), (1, 0))
            out += [torch.log1p(spec.abs()), (torch.remainder(d + np.pi, 2 * np.pi) - np.pi) / np.pi]
        return torch.stack(out, dim=1).transpose(2, 3)

    def forward(self, x):
        enc = self.conformer(self.input_proj(self.features(x)))
        p, v, t = self.head(enc)
        return enc, p[0], v[0].sigmoid(), t[0]


class MaskHead(nn.Module):
    """인코더 출력과 슬롯별 F0 → 슬롯별 크기 마스크."""

    def __init__(self) -> None:
        super().__init__()
        c, h = V.CONFIG["model"]["conformer_dim"], V.HEAD_CONFIG["hidden"]
        self.tnet = nn.LSTM(c, c // 2, V.HEAD_CONFIG["n_temporal"], batch_first=True, bidirectional=True)
        self.tnorm = nn.LayerNorm(c)
        self.proj = nn.Sequential(nn.Linear(c, h), nn.GELU(), nn.Identity(), nn.Linear(h, V.SLOTS * (V.N_FFT // 2 + 1)))  # Identity 자리는 원본의 Dropout
        self.prior_scale = nn.Parameter(torch.ones(1))

    def forward(self, enc):
        """(1, T, 256) → (T, 5, 1025). 배음 지도를 더하기 전 값."""
        z, _ = self.tnet(enc)
        return self.proj(self.tnorm(enc + z))[0].view(enc.shape[1], V.SLOTS, -1)

    def mask(self, g, prior):
        return torch.sigmoid(g + self.prior_scale * torch.log(prior + EPS))


def harmonic_prior(f0: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """한 슬롯의 F0 (T,) Hz(0 = 무성) → 배음 자리의 부드러운 빗 (T, 1025). 무성 프레임은 0."""
    out = f0.new_zeros(len(f0), len(freqs))
    on = torch.nonzero(f0 > 0)[:, 0]
    m = f0.new_zeros(len(on), len(freqs))
    for h in range(1, HARMONICS + 1):
        c = (h * f0[on])[:, None]
        m += torch.exp(-0.5 * ((freqs - c) / torch.clamp(SIGMA_REL * c, min=SIGMA_MIN)) ** 2)
    out[on] = m
    return out


class Separator(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.transcriber, self.head = Transcriber(), MaskHead()
        self.register_buffer("window", torch.hann_window(V.N_FFT), persistent=False)
        self.register_buffer("freqs", torch.linspace(0, V.RATE / 2, V.N_FFT // 2 + 1), persistent=False)
        self.register_buffer("hz", torch.as_tensor(F_REF * 2.0 ** (np.arange(BINS, dtype=np.float64) * CENTS_PER_BIN / 1200.0), dtype=torch.float32), persistent=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """조각 하나 (L,) → 파형 (5, L), F0 (5, T), 유성 확률 (T, 5), 음색 (T, 5, 64)."""
        enc, logits, voicing, timbre = self.transcriber(x)
        voiced = (voicing > V.VOICING) & (logits.argmax(-1) != BINS)
        threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)  # m0tet_model.transcribe와 같은 까닭
            path = viterbi(logits.transpose(0, 1), voiced.t())
        finally:
            torch.set_num_threads(threads)
        f0 = self.hz[path] * voiced.t()
        X = torch.stft(x, V.N_FFT, V.HOP, window=self.window, center=True, return_complex=True)
        g = self.head(enc)
        out = [torch.istft((self.head.mask(g[:, v], harmonic_prior(f0[v], self.freqs))).t() * X, V.N_FFT, V.HOP, window=self.window, center=True, length=len(x))
               for v in range(V.SLOTS)]
        return torch.stack(out), f0, voicing, timbre


def _read(folder: str | Path, part: V.Part, prefix: str = "") -> dict:
    data = (Path(folder) / part.files[0]).read_bytes()
    if hashlib.sha256(data).hexdigest() != part.sha256:
        raise ModelError("vespa_broken", f"{part.name}의 {part.files[0]} 내용이 확인해 둔 공식 파일과 다릅니다. 받다가 깨졌거나 다른 버전입니다. 다시 받아 주세요.")
    return {prefix + k: torch.from_numpy(v) for k, v in read_tensors(data).items()}


def load(transcriber_dir: str | Path, head_dir: str | Path, device: str = "cpu") -> Separator:
    """공식 가중치 두 개. SHA-256이 확인해 둔 값과 다르면 읽지 않는다."""
    V.check_config((Path(transcriber_dir) / V.TRANSCRIBER.files[1]).read_text(encoding="utf-8"))
    V.check_head_config((Path(head_dir) / V.HEAD.files[1]).read_text(encoding="utf-8"))
    net = Separator()
    net.load_state_dict({**_read(transcriber_dir, V.TRANSCRIBER, "transcriber."), **_read(head_dir, V.HEAD, "head.")})
    return net.eval().requires_grad_(False).to(device)


def plan(n: int) -> list[tuple[int, int, int]]:
    """44.1kHz n샘플을 나누는 조각 [(읽기 시작, 내용 시작, 내용 끝)]. 마지막 조각이 짧으면 앞에서부터 읽는다."""
    out = []
    for s in range(0, max(1, n), SPAN):
        e = min(n, s + SPAN)
        out.append((s - V.LEAD_HOPS * V.HOP if s and e - s <= V.SHORT else s, s, e))
    return out


def _timbre(v: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """유성 확률로 가중한 조각 전체의 음색 (5, 64), 길이 1."""
    w = v.clamp_min(1e-3)
    return F.normalize((z * w[..., None]).sum(0) / w.sum(0)[:, None], dim=-1)


def _overlapped(net, x: torch.Tensor, sr: int, setting: J.Setting, report) -> tuple[torch.Tensor, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict], list[dict]]:
    """조각을 겹쳐 읽고 잇는다. (파형 44.1kHz, f0, voicing, 음색, slot_perms, joins, 섞기 전 겹친 구간)."""
    st = J.Stitcher(x.numpy(), setting)
    pieces = J.windows(len(x), setting.overlap)
    for i, (s, e) in enumerate(pieces):
        report(0.95 * i / len(pieces), f"성부 음원 분리 {i + 1}/{len(pieces)}")
        y, f, v, z = net(x[s:e].to(net.window.device))
        st.add(J.Piece(s, y[:, : e - s].cpu().numpy(), f.cpu().numpy(), v.t().cpu().numpy(), _timbre(v, z).cpu().numpy()))
    o = st.finish()
    at = lambda n: int(round(n * sr / V.RATE))  # noqa: E731  입력 샘플레이트의 표본 번호
    joins = [{**j, "sample": at(j["sample"]), "from": at(j["from"]), "to": at(j["to"]), "overlap": [at(k) for k in j["overlap"]]} for j in st.joins]
    return torch.from_numpy(o["y"]), o["f0"], o["voicing"], o["timbre"], o["perms"], joins, st.raw


@torch.inference_mode()
def separate(net: Separator, audio: np.ndarray, sr: int, progress: Callable[[float, str], None] | None = None, setting: J.Setting | None = None) -> dict:
    """모노 소리 (L,) → sources (5, L) 입력 샘플레이트, f0 (5, T) Hz(0 = 무성), voicing (5, T), times (T,), active (5,), timbre (5, 64),
    slot_perms (조각 수, 5), joins [{sample, perm, cosine, short}] (sample은 입력 샘플레이트 기준)."""
    from scipy.optimize import linear_sum_assignment

    report = progress or (lambda f, m: None)
    dev = net.window.device
    x = resample(torch.from_numpy(np.array(audio, dtype=np.float32)), sr, V.RATE)
    if setting is not None and len(x) > SPAN:
        out, f, v, timbre, perms, joins, raw = _overlapped(net, x, sr, setting, report)
        return _result(out, f, v, timbre, perms, joins, len(audio), sr, report) | {"raw_joins": raw}
    pieces = plan(len(x))
    src, f0, voicing, perms, joins, prev = [], [], [], [], [], None
    for i, (r, s, e) in enumerate(pieces):
        report(0.95 * i / len(pieces), f"성부 음원 분리 {i + 1}/{len(pieces)}")
        part = x[r:e]
        if len(part) <= V.SHORT:
            part = F.pad(part, (0, 2 * V.SHORT - len(part)))
        y, f, v, z = net(part.to(dev))
        cur = _timbre(v, z)
        perm = np.arange(V.SLOTS)
        if prev is not None:
            cos = (prev @ cur.T).cpu().numpy()
            perm = linear_sum_assignment(-cos)[1]
            at = torch.as_tensor(perm, device=dev)
            y, f, v, cur = y.index_select(0, at), f.index_select(0, at), v.index_select(1, at), cur.index_select(0, at)
            joins.append({"sample": int(round(s * sr / V.RATE)), "perm": [int(p) for p in perm], "cosine": np.round(cos, 4).tolist(), "short": r != s})
        prev = cur if prev is None else F.normalize(prev + cur, dim=-1)
        a, n = (s - r) // V.HOP, V.SEGMENT_HOPS if i + 1 < len(pieces) else 1 + (e - s) // V.HOP
        src.append(y[:, s - r: e - r].cpu())
        f0.append(f[:, a: a + n].cpu())
        voicing.append(v.t()[:, a: a + n].cpu())
        perms.append(perm)
    return _result(torch.cat(src, 1), torch.cat(f0, 1).numpy(), torch.cat(voicing, 1).numpy(), prev.cpu().numpy(), np.stack(perms), joins, len(audio), sr, report)


def _result(out: torch.Tensor, f: np.ndarray, voicing: np.ndarray, timbre: np.ndarray, perms: np.ndarray, joins: list[dict], n: int, sr: int, report) -> dict:
    """이은 파형을 한 번에 입력 샘플레이트로 바꾸고 입력과 같은 길이로 맞춘다."""
    report(0.95, "성부 파형을 정리하는 중")
    if sr != V.RATE:
        out = torch.stack([resample(o, V.RATE, sr) for o in out])
    report(1.0, "성부 음원 분리 완료")
    return {"sources": out[:, :n].numpy(), "f0": f, "voicing": voicing, "times": np.arange(f.shape[1]) * V.HOP / V.RATE,
            "active": (f > 0).mean(1) >= V.MIN_ACTIVE, "timbre": timbre, "slot_perms": perms, "joins": joins}


def run(transcriber_dir: str | Path, head_dir: str | Path, audio: np.ndarray, sr: int, device: str = "auto",
        progress: Callable[[float, str], None] | None = None, setting: J.Setting | None = None) -> tuple[dict, dict]:
    """불러와서 한 번 분리한다. (출력, {device, load_s, infer_s}). GPU 메모리가 모자라면 정리하고 oom_gpu로 알린다 (CPU로 몰래 바꾸지 않는다)."""
    import time

    dev = pick_device(device)
    report = progress or (lambda f, m: None)
    net = None
    try:
        report(0.0, "성부 분리 모델을 불러오는 중")
        t0 = time.perf_counter()
        net = load(transcriber_dir, head_dir, dev)
        t1 = time.perf_counter()
        out = separate(net, audio, sr, lambda f, m: report(0.05 + 0.95 * f, m), setting)
        return out, {"device": dev, "load_s": round(t1 - t0, 3), "infer_s": round(time.perf_counter() - t1, 3)}
    except ModelError:
        raise
    except (RuntimeError, MemoryError) as e:
        if _is_oom(e):
            if dev == "cuda":
                raise ModelError("oom_gpu", "GPU 메모리가 부족합니다.") from e
            raise ModelError("oom_model", "메모리가 부족해 성부를 분리하지 못했습니다. 구간을 30초 아래로 줄이거나 다른 프로그램을 닫아 보세요.") from e
        if dev == "cuda":
            raise ModelError("device_unsupported", f"이 GPU에서 성부 분리를 실행하지 못했습니다. 장치를 'CPU'로 바꿔 보세요. ({str(e).splitlines()[0][:160]})") from e
        raise
    finally:
        del net
        gc.collect()
        if dev == "cuda":
            torch.cuda.empty_cache()
