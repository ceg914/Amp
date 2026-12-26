"""'경계 클릭 고치기' (v0.7.5.2, 실험): 보관한 분리 결과의 30초 경계에서 튄 슬롯만 patches로 고쳐 원본 옆에 보정본으로 둔다. Qt·PyTorch 비의존.

- 보관한 슬롯 파형과 보컬 사본만 읽는다. 모델을 부르지 않고, 곡을 다시 분리하지 않는다. 모델 폴더가 없어도 된다
- 설정은 최종 평가에서 고정한 것 하나다 (docs/eval_v0752/rules.md)
- 고친 자리가 없으면 저장하지 않고 이유를 돌려준다. 취소하면 아무것도 남지 않는다
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from amp.core.errors import AnalysisCancelled, EditError, ProjectFormatError
from amp.engine.harmony import joins as J
from amp.engine.harmony import patches as P
from amp.engine.harmony import separate as SP
from amp.project import separation_fix as SF

log = logging.getLogger(__name__)
SETTING = P.Setting()


@dataclass(frozen=True, eq=False)
class Outcome:
    fixed: SF.Fixed | None  # 고친 자리가 없으면 None
    log: list[dict]  # 튄 자리마다의 처리
    bounds: int
    reused: bool = False

    def count(self, state: str) -> int:
        return sum(x["state"] == state for x in self.log)

    def text(self) -> str:
        if not self.bounds:
            return "이 결과에는 30초 경계가 없어 고칠 것이 없습니다."
        if not self.log:
            return f"30초 경계 {self.bounds}곳에서 튀는 자리를 찾지 못했습니다. 만든 것이 없습니다."
        t = f"튀는 자리 {len(self.log)}개 가운데 {self.count(P.APPLIED)}개를 고쳤습니다."
        left = [x for x in self.log if x["state"] != P.APPLIED]
        if left:
            t += f" {len(left)}개는 원본 그대로입니다 (보류 {self.count(P.HELD)}, 실패 {self.count(P.FAILED)})."
        return t if self.fixed is not None else t + " 고친 것이 없어 보정본을 만들지 않았습니다."


def bounds_of(s) -> list[int]:
    """보관한 파형에서 조각이 바뀌는 표본. 실행할 때 모델이 적은 값을 쓴다."""
    w = s.meta["window"]
    shift = (w.get("read") or w["selection"])[0] - w["selection"][0]
    return [at for at in (int(j["sample"]) + shift for j in s.meta.get("joins") or []) if 0 < at < s.frames]


def can(s) -> str:
    """고칠 수 없는 이유. 고칠 수 있으면 ''."""
    if isinstance(s, SF.Fixed):
        return "이미 고친 보정본입니다."
    if SP.method_of(s) != J.OFFICIAL:
        return "겹쳐 이은 결과는 고치지 않습니다."
    return "" if bounds_of(s) else "30초 경계가 없습니다."


def _doubts(s, done: list[dict]) -> list[dict]:
    """경계 항목의 글을 고친 결과에 맞춘다. 나머지 항목은 원본 그대로다."""
    out = []
    for d in s.meta["doubts"]:
        rows = [x for x in done if d["kind"] == SP.JOIN and abs(s.start + x["at"] / s.sample_rate - (d["start"] + d["end"]) / 2) < 0.02]
        if rows:
            ok, left = ([str(x["slot"] + 1) for x in rows if (x["state"] == P.APPLIED) == want] for want in (True, False))
            t = "30초 경계입니다." + (f" 슬롯 {', '.join(ok)}의 튄 소리를 고쳤습니다." if ok else "") + (f" 슬롯 {', '.join(left)}은 원본 그대로라 딱 소리가 날 수 있습니다." if left else "")
            d = {**d, "text": t + " 앞뒤가 같은 성부인지는 들어 보세요"}
        out.append(d)
    return out


def run(s, progress=None, token=None, wanted: Callable[[], bool] = lambda: True) -> Outcome:
    """원본 s를 고친다. 같은 원본·설정의 보정본이 있으면 그것을 돌려준다. wanted: 쓰기 직전에 묻는다. 그사이 프로젝트를 바꿨으면 False이고, 쓰지 않는다."""
    report = progress or (lambda f, m: None)
    stop = token.raise_if_cancelled if token is not None else (lambda: None)
    why = can(s)
    bounds = bounds_of(s)
    if why and bounds:
        raise EditError(why)
    if not bounds:
        return Outcome(None, [], 0)
    if SF.exists(s):
        try:
            old = SF.load(s)
            if old.fix["setting"] == SETTING.record():
                for i in range(len(s.slots)):
                    old.read(i)
                return Outcome(old, old.fix["log"], len(bounds), True)
        except ProjectFormatError:
            log.info("깨진 보정본을 새로 만듭니다")  # 원본이 깨졌으면 아래에서 알린다
    waves = []
    for i in range(len(s.slots)):
        stop()
        report(0.1 + 0.1 * i, f"슬롯 {i + 1} 읽는 중")
        waves.append(s.read(i))
    s0, mix = np.stack(waves), s.read_mix()
    s0.setflags(write=False)
    stop()
    report(0.65, f"30초 경계 {len(bounds)}곳 확인 중")
    ps, rows = P.repair(s0, mix, bounds, s.sample_rate, SETTING)
    rows = [{**x, "t": round(s.start + x["at"] / s.sample_rate, 4)} for x in rows if x["state"] != P.CLEAN]
    if not ps:
        return Outcome(None, rows, len(bounds))
    y = P.applied(s0, ps)
    level = lambda z: 10 * np.log10(float(np.mean(np.square(z, dtype=np.float64))) + 1e-20)
    stop()
    if not wanted():
        raise AnalysisCancelled("프로젝트가 바뀌어 보정본을 저장하지 않았습니다.")
    report(0.8, "보정본 쓰는 중")
    got = SF.save(s, ps, rows, SETTING.record(), y, _doubts(s, rows), round(float(level(mix - y.sum(0)) - level(mix)), 1))
    report(1.0, f"{len(ps)}개를 고쳤습니다")
    return Outcome(got, rows, len(bounds))
