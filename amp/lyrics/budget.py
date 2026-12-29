"""가사 인식의 시간과 되풀이 한도 (v0.7.6.1). torch·whisper 비의존이라 모델 없이 시험한다.

v0.7.6에서 42초 성부 하나가 10분 넘게 걸린 까닭 (docs/eval_v080/timing.md)
- Whisper는 지어낸 말로 보이는 결과를 버리고 1초만 나아가 30초 창을 처음부터 다시 듣는다. 버릴 때마다 온도를 여섯 번까지 올린다
- 빈 구간을 다시 들을 때도 구간마다 같은 일이 되풀이된다

한도는 세 겹이다. 모두 단조 시계 하나로 재고, 다시 해도 처음으로 돌아가지 않는다.
- 창마다: 온도를 올려 다시 디코딩하는 횟수와 누적 시간. 1초씩만 나아가는 창이 이어지면 앞으로 건너뛴다
- 성부마다: 인식에 쓰는 시간 전체. 다 쓰면 남은 구간을 '처리하지 못함'으로 적고 끝난 데까지만 돌려준다
- 부른 쪽: 모델이 돌아오지 않을 때 작업 프로세스를 끝낸다 (worker_client의 limit)
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field, replace

from amp.lyrics import recheck

VERSION = 2  # 2: 되풀이에 빠진 시도는 횟수에 넣지 않음, 끝에 남은 짧은 조각을 듣지 않음. 결과를 바꾸는 새 항목은 켰을 때만 key에 넣는다
TEMPERATURES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
WINDOW_S = 30.0
LOOP_RATIO = 2.4  # 압축률이 이보다 크면 되풀이로 본다. whisper의 기본값
SLOW_STEP_S = 1.05  # 창이 이만큼도 나아가지 못하면 '제자리'로 센다 (whisper는 의심스러운 결과를 버리고 1초만 간다)
TAIL_S = 0.3  # 성부의 끝에 이보다 짧게 남은 조각은 듣지 않는다. 음절이 들어갈 길이가 아니고, 30초 창을 통째로 계산해 지어낸 말만 얻는다
TOTAL, WINDOW, LOOP = "total", "window", "loop"


@dataclass(frozen=True)
class Budget:
    """0은 '자동'이다. 자동은 첫 디코딩이 이 컴퓨터에서 걸린 시간에 맞춘다."""

    retries: int = 2  # 창 하나에서 온도를 올려 다시 디코딩하는 횟수. 0.7.6은 5. 같은 말을 되풀이하기만 한 시도는 세지 않는다 (모두 합쳐 여섯 번까지)
    slow_steps: int = 2  # 제자리 창이 이만큼 이어지면 건너뛴다. 0이면 건너뛰지 않는다 (0.7.6)
    jump_s: float = 5.0  # 건너뛰는 길이. 건너뛴 데는 '빈 구간 다시 듣기'에서 한 번 더 듣는다
    window_s: float = 0.0  # 창 하나의 누적 시간
    total_s: float = 0.0  # 성부 하나의 시간 (모델 불러오기는 따로)
    load_s: float = 900.0  # 모델을 확인하고 불러오는 시간
    cut_loops: bool = True  # 같은 말을 되풀이하는 디코딩을 일찍 끊고 다음 온도로 간다
    one_encode: bool = True  # 단어 시각을 잴 때 디코딩에 쓴 인코더 출력을 다시 쓴다. 계산 방식(SDPA)이 달라 끝자리만 다르다
    join_gaps: bool = True  # 이어진 빈 구간은 한 창에 모아 다시 듣는다
    thin: bool = False  # 빈 구간 대신, 한 줄로 뭉개진 되풀이와 짧은 줄까지 찾아 짧은 창으로 다시 듣는다 (v0.8.1, amp.lyrics.recheck)

    def __post_init__(self) -> None:
        for k, (lo, hi) in RANGES.items():
            v = getattr(self, k)
            if not (v == 0 and k in AUTO) and not lo <= v <= hi:
                raise ValueError(f"{k}는 {lo}~{hi} 사이여야 합니다: {v}")

    def key(self) -> dict:
        """결과를 바꾸는 값. 시간은 넣지 않는다: 시간에 걸려 끊긴 결과는 보관하지 않으므로 보관된 결과는 시간 한도와 상관없다."""
        return {"v": VERSION, "retries": self.retries, "slow_steps": self.slow_steps, "jump_s": self.jump_s if self.slow_steps else 0, "cut_loops": self.cut_loops, "one_encode": self.one_encode, "join_gaps": self.join_gaps, **({"thin": recheck.VERSION} if self.thin else {})}


RANGES = {"retries": (0, 5), "slow_steps": (0, 60), "jump_s": (1.0, 30.0), "window_s": (10.0, 1800.0), "total_s": (30.0, 7200.0), "load_s": (30.0, 3600.0)}
AUTO = ("window_s", "total_s")
DEFAULT = Budget()
LIKE_076 = Budget(retries=5, slow_steps=0, window_s=1800.0, total_s=7200.0, cut_loops=False, one_encode=False, join_gaps=False)  # 한도에 걸리지 않으면 0.7.6과 같은 결과

# 자동 한도: 첫 디코딩에 걸린 시간의 몇 배인가. 값의 근거는 docs/eval_v080/timing.md
WINDOW_X, WINDOW_MIN, WINDOW_MAX = 4.0, 30.0, 600.0
TOTAL_X, TOTAL_MIN, TOTAL_MAX = 8.0, 90.0, 3600.0
FIRST_S = 600.0  # 첫 디코딩이 돌아오기를 기다리는 시간
GRACE_X, GRACE_MIN = 4.0, 60.0  # 부른 쪽은 이만큼 더 기다린 뒤 프로세스를 끝낸다


class Stop(Exception):
    """디코딩을 도중에 끊는다. why는 TOTAL·WINDOW·LOOP."""

    def __init__(self, why: str) -> None:
        super().__init__(why)
        self.why = why


@dataclass
class Window:
    again: bool  # 빈 구간을 다시 들은 것인가
    start: float
    end: float  # 이 창이 들은 끝
    began: float
    seconds: float = 0.0
    tries: list = field(default_factory=list)  # {"t": 온도, "s": 초, "logprob":, "ratio":, "cut": 까닭}
    skipped: str = ""


class Meter:
    """한 성부의 인식이 쓴 시간과 되풀이를 센다. clock은 시험에서 바꾼다."""

    def __init__(self, budget: Budget, audio_s: float, clock=time.monotonic, tell=lambda seconds: None) -> None:
        self.b, self.clock, self.tell = budget, clock, tell
        self.windows_needed = max(1, math.ceil(audio_s / WINDOW_S))
        self.t0 = clock()
        self.unit: float | None = None
        self.again = False
        self.log: list[Window] = []
        self.unfinished: list[list] = []  # [시작, 끝, 까닭]
        self.skips: list[list[float]] = []  # 제자리라 건너뛴 곳
        self.best = self.last = None  # 이 창에서 가장 나은 결과, 마지막 결과
        self.jump: float | None = None
        self._slow = 0
        self.stopped = ""
        self.timed = False  # 시간 때문에 덜 했는가
        tell(FIRST_S)

    # --- 한도 -----------------------------------------------------------------------------

    @property
    def total(self) -> float:
        if self.b.total_s:
            return self.b.total_s
        return TOTAL_MAX if self.unit is None else min(TOTAL_MAX, max(TOTAL_MIN, TOTAL_X * self.unit * self.windows_needed))

    @property
    def window(self) -> float:
        if self.b.window_s:
            return self.b.window_s
        return WINDOW_MAX if self.unit is None else min(WINDOW_MAX, max(WINDOW_MIN, WINDOW_X * self.unit))

    @property
    def elapsed(self) -> float:
        return self.clock() - self.t0

    @property
    def left(self) -> float:
        return self.total - self.elapsed

    def check(self) -> None:
        """토큰 하나마다 부른다."""
        if self.left <= 0:
            raise Stop(TOTAL)
        if self.log and self.clock() - self.log[-1].began > self.window:
            raise Stop(WINDOW)

    # --- 창 -------------------------------------------------------------------------------

    def begin(self, start: float, end: float) -> None:
        """새 창. start는 이 창이 듣기 시작하는 때, end는 듣는 끝 (초)."""
        prev = self.log[-1] if self.log and self.log[-1].again == self.again else None
        self._close()
        step = start - prev.start if prev is not None else None
        self._slow = self._slow + 1 if step is not None and step <= SLOW_STEP_S else 0
        self.best = self.last = self.jump = None
        w = Window(self.again, round(start, 2), round(end, 2), self.clock())
        self.log.append(w)
        if self.left <= 0:
            self._give_up(w, TOTAL)
            self.jump = 0.0
        elif self.b.cut_loops and 0 < end - start < TAIL_S:
            self.jump = end - start
            w.skipped = "tail"
        elif self.b.slow_steps and self._slow >= self.b.slow_steps or step is not None and step <= 0:  # 전혀 나아가지 못하면 한도와 상관없이 건너뛴다
            self.jump = end - start if self.again else min(self.b.jump_s, end - start)
            w.skipped = "slow"
            self.skips.append([w.start, round(start + self.jump, 2)])
            self._slow = 0

    def _close(self) -> None:
        if self.log and not self.log[-1].seconds:
            self.log[-1].seconds = round(self.clock() - self.log[-1].began, 2)

    def may_retry(self) -> bool:
        w = self.log[-1]
        loops = sum(looped(t) for t in w.tries) if self.b.retries and self.b.cut_loops else 0
        if len(w.tries) - loops > self.b.retries:
            return False
        if self.left <= 0 or self.clock() - w.began > self.window:
            self.timed = True
            return False
        return True

    def last_try(self) -> bool:
        """이 뒤로는 어떤 결과가 나와도 다시 하지 않는가. 되풀이에 빠지면 한 번 더 하므로, 온도를 다 썼을 때만 그렇다."""
        n = len(self.log[-1].tries)
        return n >= len(TEMPERATURES) - 1 or not self.b.retries

    def tried(self, result, temperature: float, seconds: float, cut: str = "") -> None:
        if self.unit is None and not cut:
            self.unit = seconds
            self.tell(max(0.0, self.left) + max(GRACE_MIN, GRACE_X * seconds))
        lp, ratio = (float(result.avg_logprob), float(result.compression_ratio)) if result is not None else (None, None)
        self.log[-1].tries.append({"t": temperature, "s": round(seconds, 2), "logprob": None if lp is None else round(lp, 3), "ratio": None if ratio is None else round(ratio, 2), "cut": cut})
        self.last = result
        if result is not None and (self.best is None or better(result, self.best)):
            self.best = result

    def cut(self, why: str) -> None:
        """창 안에서 시간이 다 됐다. 앞의 시도가 하나도 끝나지 않았으면 이 창은 처리하지 못한 것이다."""
        self.timed = True
        if self.best is None:
            self._give_up(self.log[-1], why)

    def _give_up(self, w: Window, why: str) -> None:
        self.timed = True
        w.skipped = why
        if why == TOTAL:
            self.stopped = TOTAL
        if not self.again:  # 빈 구간을 다시 듣지 못한 것은 처음 결과가 있으므로 따로 센다
            self.unfinished.append([w.start, w.end, why])

    # --- 기록 -----------------------------------------------------------------------------

    def record(self) -> dict:
        self._close()
        rows = [asdict(w) for w in self.log]
        for r in rows:
            r.pop("began")
        n = [len([t for t in w.tries]) for w in self.log]
        return {**asdict(self.b), "unit_s": None if self.unit is None else round(self.unit, 2), "window_limit_s": round(self.window, 1), "total_limit_s": round(self.total, 1), "elapsed_s": round(self.elapsed, 2),
                "stopped": self.stopped, "timed": self.timed, "unfinished": self.unfinished, "skips": self.skips, "retries_done": sum(max(0, x - 1) for x in n), "decodes": sum(n),
                "loops_cut": sum(1 for w in self.log for t in w.tries if t["cut"] == LOOP), "log": rows}


def looped(t: dict) -> bool:
    """이 시도가 같은 말의 되풀이로 끝났는가 (whisper가 결과를 버리는 기준과 같다)."""
    return t["cut"] == LOOP or (t["ratio"] or 0.0) > LOOP_RATIO


def better(a, b) -> bool:
    """되풀이가 적은 쪽, 같으면 로그 확률이 높은 쪽."""
    bad = lambda r: float(r.compression_ratio) > LOOP_RATIO  # noqa: E731
    return (not bad(a), float(a.avg_logprob)) > (not bad(b), float(b.avg_logprob))


class Ladder:
    """whisper.transcribe의 temperature 자리에 넣는다. 창마다 한 번씩 돌고, 한도가 차면 멈춘다.

    멈출 때 마지막 시도가 가장 나은 것이 아니면 가장 나은 것을 한 번 더 내보낸다 (decode 쪽에서 다시 계산하지 않고 그대로 돌려준다)."""

    def __init__(self, meter: Meter, where) -> None:
        self.meter, self.where = meter, where
        self.replay = None

    def __iter__(self):
        m = self.meter
        m.begin(*self.where())
        last = 0.0
        for i, t in enumerate(TEMPERATURES):
            if i and not m.may_retry():
                break
            last = t
            yield t
            if m.log[-1].skipped:
                return
        if m.best is None and m.log[-1].tries:  # 되풀이로 끊긴 시도뿐인데 더 할 시간이 없다
            m.cut(WINDOW)
        elif m.best is not None and m.last is not m.best:
            self.replay = m.best
            yield last


def looping(tokens: list[int], cycles: int = 4, span: int = 32, longest: int = 24) -> bool:
    """끝에서 같은 토큰 묶음이 되풀이되는가. 묶음 cycles번 이상이고 합쳐서 span개 이상일 때만."""
    n = len(tokens)
    for p in range(1, min(longest, n // cycles) + 1):
        need = max(cycles, math.ceil(span / p)) * p
        if n >= need and all(tokens[-i] == tokens[-i - p] for i in range(1, need - p + 1)):
            return True
    return False


def join(gaps: list[tuple[float, float]], longest: float = 28.0, apart: float = 1.0) -> list[tuple[float, float]]:
    """가까운 빈 구간을 한 창(30초) 안에 모은다. 따로 들으면 5초짜리마다 30초 창 하나를 통째로 계산한다."""
    out: list[tuple[float, float]] = []
    for a, b in sorted(gaps):
        if out and a - out[-1][1] <= apart and b - out[-1][0] <= longest:
            out[-1] = (out[-1][0], max(b, out[-1][1]))
        else:
            out.append((a, b))
    return out


def with_total(minutes: float, retries: int | None = None, thin: bool | None = None) -> Budget:
    """화면에서 고른 값. 0분은 자동."""
    b = replace(DEFAULT, total_s=float(minutes) * 60.0, **({} if thin is None else {"thin": bool(thin)}))
    return b if retries is None else replace(b, retries=int(retries))
