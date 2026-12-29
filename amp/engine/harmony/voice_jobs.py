"""여러 성부의 가사 작업을 차례로 돌린다 (v0.7.6). Qt 비의존.

- 성부마다 입력과 결과가 따로다. 앞 성부의 결과를 다음 성부에 넘기지 않고, 어느 것도 작업본에 넣지 않는다
- 하나가 끝날 때마다 초안을 저장한다. 도중에 취소하거나 다른 성부가 실패해도 끝난 초안은 남는다
- 저장하기 직전에 프로젝트·구간·성부·분리 파형이 시작할 때 그대로인지 다시 묻는다. 아니면 그 결과를 버린다
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from amp.core.errors import AmpError, AnalysisCancelled, AnalysisTimeout
from amp.engine.context import CancelToken
from amp.engine.harmony import range_align as RA
from amp.engine.harmony import state as ST
from amp.engine.harmony import voice_input as VI
from amp.engine.harmony import voice_lyrics as VLY
from amp.lyrics import draft as DR
from amp.project import voice_lyrics as VS

log = logging.getLogger(__name__)
DONE, FAILED, CANCELLED, DROPPED, TIMEOUT = "done", "failed", "cancelled", "dropped", "timeout"
LABELS = {DONE: "초안 저장", FAILED: "실패", TIMEOUT: "시간 초과", CANCELLED: "취소", DROPPED: "버림"}


@dataclass(frozen=True, eq=False)
class Job:
    kind: str
    inp: VI.VoiceInput
    region: ST.HarmonyRegion  # 시작할 때의 구간 (불변)
    opt: VLY.Options
    mode: str = "all"  # 시간 맞추기의 대상
    ids: tuple[str, ...] | None = None
    pins: tuple[tuple[str, float], ...] = ()  # 직접 정한 시작점 (음절 id, 원곡 초). mode가 "range"일 때만 (v0.8.1)
    over: DR.Draft | None = None  # 이 초안의 시각 위에서 구간을 고친다

    @property
    def voice(self) -> ST.Voice | None:
        return self.region.voice(self.inp.voice_id) if self.inp.voice_id else None

    @property
    def name(self) -> str:
        return self.inp.voice_name


@dataclass(frozen=True, eq=False)
class Outcome:
    job: Job
    state: str
    draft: DR.Draft | None = None
    error: str = ""
    code: str = ""

    def text(self) -> str:
        return f"{self.job.name}: {LABELS[self.state]}" + (f" ({self.error})" if self.error else "")


def _one(job: Job, progress, token: CancelToken, engine) -> DR.Draft:
    if job.kind == DR.ASR:
        return VLY.recognize(job.inp, job.voice, job.region, job.opt, progress, token, engine)
    if job.kind == DR.ALIGN and job.mode == RA.MODE:
        return RA.run(job.inp, job.voice, job.region, job.opt, job.ids or (), dict(job.pins), job.over, progress, token, engine)
    if job.kind == DR.ALIGN:
        return VLY.align(job.inp, job.voice, job.region, job.opt, job.mode, job.ids, progress, token, engine)
    return VLY.check_bounds(job.inp, job.voice, job.region, job.ids, progress, token)


def run(jobs: list[Job], harmony: Path, out: list[Outcome], progress=None, token: CancelToken | None = None, wanted: Callable[[Job], str] = lambda job: "", engine=None) -> list[Outcome]:
    """out에 성부마다의 결과를 끝나는 대로 넣는다. 취소하면 AnalysisCancelled를 내지만 out에는 그때까지의 결과가 남아 있다.

    wanted: 저장해도 되면 "", 아니면 버리는 까닭."""
    progress, token, n = progress or (lambda f, m="": None), token or CancelToken(), len(jobs)
    for i, job in enumerate(jobs):
        head = f"[{i + 1}/{n}] {job.name}: " if n > 1 else f"{job.name}: "
        try:
            token.raise_if_cancelled()
            d = _one(job, lambda f, m="", i=i, head=head: progress((i + min(1.0, f)) / n, head + m), token, engine)
            token.raise_if_cancelled()
            why = wanted(job) or VI.changed(job.inp)
            out.append(Outcome(job, DROPPED, None, why) if why else Outcome(job, DONE, VS.put(harmony, d)))
        except AnalysisCancelled:
            out.extend(Outcome(j, CANCELLED) for j in jobs[i:])
            raise
        except AnalysisTimeout as e:  # 모델이 돌아오지 않았다. 작업 프로세스는 끝냈다. 다음 성부는 새 프로세스에서 한다
            out.append(Outcome(job, TIMEOUT, None, str(e), "timeout"))
        except (AmpError, OSError) as e:  # 이 성부만 실패다. 다음 성부는 그대로 한다
            out.append(Outcome(job, FAILED, None, str(e), str(getattr(e, "code", "") or "")))
        except MemoryError:
            out.append(Outcome(job, FAILED, None, "메모리가 부족합니다. 범위를 줄이거나 작은 모델을 고르세요.", "oom_ram"))
        except Exception as e:  # noqa: BLE001 - 한 성부의 뜻밖의 오류로 나머지를 잃지 않는다
            log.exception("성부 가사 작업 실패: %s", job.kind)
            out.append(Outcome(job, FAILED, None, f"예상하지 못한 오류가 발생했습니다: {e}", "internal"))
    progress(1.0, "끝났습니다")
    return out


def summary(out: list[Outcome]) -> str:
    n = {s: [o for o in out if o.state == s] for s in LABELS}
    parts = [f"초안 {len(n[DONE])}개를 보관했습니다. 작업본은 바꾸지 않았습니다." if n[DONE] else "보관한 초안이 없습니다. 작업본은 그대로입니다."]
    for s in (TIMEOUT, FAILED, DROPPED):
        parts += [o.text() for o in n[s]]
    for o in n[DONE]:
        cut = o.draft.info.get("unfinished") or ()
        if cut:
            parts.append(f"{o.job.name}: 시간 한도에 걸려 {sum(b - a for a, b in cut):.1f}초를 듣지 못했습니다 ({', '.join(f'{a:.1f}~{b:.1f}초' for a, b in cut[:4])}{' 등' if len(cut) > 4 else ''}).")
    if n[CANCELLED]:
        parts.append("취소해서 만들지 않은 성부: " + ", ".join(o.job.name for o in n[CANCELLED]))
    return "\n".join(parts)
