"""고른 구간의 음절만 다시 놓는다 (v0.8.1 의심 구간, v0.8.3 직접 정한 시작점). 순수 계산과, 정렬 모델을 부르는 ``run`` 하나.

- 구간 밖의 음절은 움직이지 않는다. 앞 음절의 끝이 새 시작을 넘을 때 그 끝만 당긴다
- 사용자가 정한 시각과 잠근 음절은 지나가지 않는 벽이다. 직접 정한 시작점(pin)도 그렇다: 그 음절은 정확히 그때 시작하고, 앞의 음절은 그 앞에, 뒤의 음절은 그 뒤에 놓인다
- pin과 순서가 맞지 않는 이웃은 함께 다시 놓는다. 벽과 순서가 맞지 않으면 하지 않고 까닭을 알린다
- 글자는 바꾸지 않고 Whisper를 부르지 않는다. 정렬 모델의 출력이 보관되어 있으면 모델도 다시 돌리지 않는다"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace

from amp.core.errors import EditError
from amp.engine.harmony import align_risk as AR
from amp.lyrics import draft as DR
from amp.lyrics.model import SyllableTiming

MODE = "range"
EPS = 0.005
EDGE_S = 0.05  # 시작점이 소리의 시작보다 이만큼까지 앞서면 소리의 시작으로 본다
MIN_S = 0.04  # 음절 하나에 이만큼은 있어야 한다
ORIGINS = {"auto": "자동 정렬", "pinned": "직접 정한 시작점으로 다시 맞춤", "range": "구간만 다시 맞춤", "edited": "직접 고친 시각"}


@dataclass(frozen=True)
class Spot:
    """음절 하나의 지금 자리."""

    id: str
    text: str
    start: float | None
    end: float | None
    held: bool = False  # 사용자가 정했거나 잠갔다


@dataclass(frozen=True)
class Window:
    ids: tuple[str, ...]
    start: float
    end: float


def plan(spots: list[Spot], ids, pins: dict[str, float], lo: float, hi: float) -> tuple[list[Window], tuple[int, int]]:
    """(찾을 창들, (첫 순번, 끝 순번(미포함))). spots는 가사의 순서다. lo·hi: 듣는 범위 (원곡 초)."""
    at = {s.id: k for k, s in enumerate(spots)}
    lost = [i for i in (*ids, *pins) if i not in at]
    if lost:
        raise EditError("고른 음절이 지금 가사에 없습니다. 초안을 다시 고르세요.")
    want = sorted({at[i] for i in (*ids, *pins)})
    if not want:
        raise EditError("다시 맞출 음절을 고르세요.")
    for i, t in pins.items():
        if not lo - EPS <= t < hi:
            raise EditError(f"'{spots[at[i]].text}'의 시작 {t:.2f}초가 이 소리의 범위({lo:.2f}~{hi:.2f}초) 밖입니다.")
        if spots[at[i]].held:
            raise EditError(f"'{spots[at[i]].text}'은(는) 직접 정했거나 잠근 음절입니다. 잠금을 풀거나 가사 줄에서 고치세요.")
    marks = sorted((at[i], t) for i, t in pins.items())
    if any(b[1] <= a[1] + EPS for a, b in zip(marks, marks[1:])):
        raise EditError("시작점의 순서가 가사의 순서와 다릅니다.")
    a, b = want[0], want[-1] + 1
    for k, t in marks:  # 시작점과 순서가 어긋나는 이웃까지 넓힌다
        for j, s in enumerate(spots):
            if s.start is None or j == k or not (j < k and s.start >= t - EPS or j > k and s.start <= t + EPS):
                continue
            if s.held:
                raise EditError(f"'{s.text}'은(는) 직접 정한 시각({s.start:.2f}초)인데 '{spots[k].text}'의 시작 {t:.2f}초와 순서가 맞지 않습니다.")
            a, b = min(a, j), max(b, j + 1)
    walls = {k: t for k, t in marks}
    while True:
        while a > 0 and spots[a - 1].start is None:
            a -= 1
        while b < len(spots) and spots[b].start is None:
            b += 1
        out = _windows(spots, a, b, walls, lo, hi)
        tight = [w for w in out if w.end - w.start < MIN_S * len(w.ids)]
        if not tight:
            return out, (a, b)
        # 시작점 때문에 자리가 모자라면 이웃까지 넓힌다 (v0.8.7). 고정한 이웃과 시작점 사이는 넓히지 않고 까닭을 알린다
        more_left, more_right = bool(marks) and out[0] in tight and a > 0 and not spots[a - 1].held and out[0].ids[0] == spots[a].id, bool(marks) and out[-1] in tight and b < len(spots) and not spots[b].held and out[-1].ids[-1] == spots[b - 1].id
        if not more_left and not more_right:
            w = tight[0]
            raise EditError(f"'{''.join(spots[at[i]].text for i in w.ids)[:12]}' {len(w.ids)}음절이 들어갈 자리가 {max(0.0, w.end - w.start):.2f}초뿐입니다. 시작점이나 앞뒤의 고정한 음절을 확인하세요.")
        a, b = a - more_left, b + more_right


def _windows(spots: list[Spot], a: int, b: int, walls: dict[int, float], lo: float, hi: float) -> list[Window]:
    """순번 a부터 b 앞까지를 시작점과 고정한 음절로 나눈 창들."""
    left = spots[a - 1] if a else None
    right = spots[b] if b < len(spots) else None
    x = lo if left is None else max(lo, left.end if left.held else left.start + MIN_S)
    z = hi if right is None else min(hi, right.start)
    out, now, start = [], [], x
    for k in range(a, b):
        s = spots[k]
        if s.held and s.start is not None:
            if now:
                out.append(Window(tuple(now), start, s.start))
            now, start = [], s.end
        else:
            if k in walls:
                if now:
                    out.append(Window(tuple(now), start, walls[k]))
                now, start = [], walls[k]
            now.append(s.id)
    if now:
        out.append(Window(tuple(now), start, z))
    return out


def widen(rows: list[AR.Syl], reasons, ids, held=frozenset()) -> list[str]:
    """의심 구간에 붙은 의심 음절까지. 바로 이웃한 의심 구간은 함께 놓아야 자리가 난다."""
    risk = {i for r in reasons if r.get("kind") == AR.RISK for i in r.get("ids") or ()}
    order = [s.id for s in rows]
    at = sorted(order.index(i) for i in ids if i in order)
    if not at:
        return list(ids)
    a, b = at[0], at[-1]
    while a > 0 and order[a - 1] in risk and order[a - 1] not in held:
        a -= 1
    while b + 1 < len(order) and order[b + 1] in risk and order[b + 1] not in held:
        b += 1
    return order[a:b + 1]


def settle(spots: list[Spot], windows: list[Window], span: tuple[int, int], pins: dict[str, float], now: dict, found: dict, unread: set, hi: float) -> tuple[dict, tuple, tuple]:
    """모델이 찾은 시각(found)을 자리에 놓는다. (새 시각, 찾지 못한 음절, 끝만 당긴 앞 음절). 일부만 찾은 창은 통째로 앞의 시각을 둔다 (v0.8.7부터 메인 보컬도 쓴다)."""
    a, b = span
    new = {k: v for k, v in found.items() if k not in unread}
    lost = [w for w in windows if any(i not in new and i not in unread for i in w.ids)]
    if lost and (pins or len(lost) == len(windows)):
        raise EditError("이 구간에서 글자를 모두 찾지 못해 바꾸지 않았습니다. 앞뒤를 넓혀 고르거나 시작점을 옮겨 보세요.")
    for w in lost:  # 일부만 놓으면 남은 음절과 순서가 뒤집힌다
        for i in w.ids:
            new.pop(i, None)
    for i, t in pins.items():
        if i in new:
            new[i] = replace(new[i], start=t, end=max(new[i].end, t + MIN_S), start_source="user", confidence=new[i].confidence)
        else:  # 읽을 소리를 모르는 음절. 시작만 안다
            j = next(k for k, s in enumerate(spots) if s.id == i)
            nxt = next((new[s.id].start for s in spots[j + 1:b] if s.id in new), spots[b].start if b < len(spots) else hi)
            new[i] = SyllableTiming(t, max(t + MIN_S, min(nxt, t + 0.4)), None, "user", "estimated")
    failed = tuple(i for w in lost for i in w.ids)
    first, trimmed = next((new[s.id].start for s in spots[a:b] if s.id in new), None), ()
    if a and first is not None and not spots[a - 1].held and spots[a - 1].end > first + 1e-6:
        new[spots[a - 1].id] = replace(now[spots[a - 1].id], end=max(spots[a - 1].start + 0.01, first))
        trimmed = (spots[a - 1].id,)
    return new, failed, trimmed


def run(inp, base, region, opt, ids, pins: dict[str, float] | None = None, over: DR.Draft | None = None, progress=None, token=None, engine=None) -> DR.Draft:
    """고른 음절만 다시 놓은 새 초안. over: 이 초안의 시각 위에서 고친다 (작업본에 아직 넣지 않은 정렬 초안). 앞의 초안은 그대로 남는다."""
    from amp.engine.context import CancelToken
    from amp.engine.harmony import voice_lyrics as VLY
    from amp.lyrics import engine as LE

    VLY._ready(inp)  # noqa: SLF001
    first = max(inp.start, inp.axis.zero)  # 첫 음절은 소리의 시작보다 조금 앞을 찍기 쉽다
    pins = {k: first if first - EDGE_S <= float(v) < first else float(v) for k, v in (pins or {}).items()}
    progress, token, eng, t0 = progress or (lambda f, m: None), token or CancelToken(), engine or LE.LyricsEngine(), time.monotonic()
    st = base.lyrics
    if over is not None and (over.kind != DR.ALIGN or over.voice_id != inp.voice_id or over.region_id != inp.region_id):
        raise EditError("이 성부의 '가사 시간 맞추기' 초안에서만 구간을 고칠 수 있습니다.")
    text = {s.id: s.text for s in st.text.syllables}
    now, moved = dict(st.alignment.timings), {}
    held = {i for i, t in now.items() if t.aligned and not t.stale and (t.user_edited or i in st.guard.locks)}
    for it in over.items if over is not None else ():
        i = it["id"]
        if text.get(i) == it["text"] and i not in held:
            moved[i] = now[i] = over.lyrics.alignment.timing(i)
    spots = [Spot(s.id, s.text, t.start if (t := now.get(s.id, SyllableTiming())).aligned else None, t.end if t.aligned else None, s.id in held) for s in st.text.syllables]
    unread = {s.id for s in VLY.readable(st).text.syllables if not s.reading}
    windows, (a, b) = plan(spots, ids, pins, max(inp.start, inp.axis.zero), min(inp.end, inp.axis.end))
    clips = None if pins else [(windows[0].start, windows[-1].end)]  # 시작점이 없으면 같은 답이 다시 나온다. 그 구간만 짧게 잘라 다시 듣는다
    state = replace(st, alignment=replace(st.alignment, timings=now))
    got = VLY._align(state, inp, opt, eng, "selected", None, lambda f, m: progress(0.95 * f, m), token, windows=[(list(w.ids), w.start, w.end) for w in windows], clips=clips)  # noqa: SLF001
    new, failed, trimmed = settle(spots, windows, (a, b), pins, now, got["times"], unread, inp.end)
    times = {**moved, **new}
    items = []
    for s in st.text.syllables:
        t, o = times.get(s.id), st.alignment.timing(s.id)
        if t is None or not t.aligned or (o.start, o.end) == (t.start, t.end):
            continue
        items.append({"id": s.id, "text": s.text, "old": [o.start, o.end], "new": [t.start, t.end], "raw": got["raw"].get(s.id), "score": t.confidence, "start_source": t.start_source, "end_source": t.end_source,
                      **({"origin": "pinned" if s.id in pins else "range", "before": [spots_t.start, spots_t.end] if (spots_t := now.get(s.id)) is not None else None} if s.id in new else {"origin": "auto"})})
    ev = VLY.evidence(inp)
    fresh = VLY.risky(st, {**got, "times": {k: v for k, v in new.items() if k not in pins and k in got["times"]}}, inp, ev, base.notes)
    changed = set(new)
    old = [r for r in (over.reasons if over is not None else ()) if not changed & set(r.get("ids") or (r.get("id", ""),))]
    said = f"{''.join(s.text for s in spots[a:b])[:16]} {b - a}음절을 다시 놓았습니다" + (f" (직접 정한 시작점 {len(pins)}개)" if pins else " (그 구간만 짧게 잘라 다시 들음)")
    warnings = list(got["warnings"]) + ([f"시각을 찾지 못한 음절 {len(failed)}개는 앞의 시각을 그대로 두었습니다."] if failed else [])
    progress(1.0, "구간을 다시 맞췄습니다")
    lyrics = replace(st, alignment=replace(st.alignment.with_timings(times), model=got["model"], settings=got["settings"]))
    return DR.new(DR.ALIGN, region_id=inp.region_id, voice_id=inp.voice_id, voice_name=inp.voice_name, start=inp.start, end=inp.end, input=inp.record(), axis=inp.axis.to_dict(), base=VLY.fingerprint(base, region),
                  lyrics=lyrics, items=tuple(items), failed=tuple(failed), reasons=tuple(sorted([*old, *fresh], key=lambda r: r["start"])), raw={"times": got["raw"], "check": got["check"], "unit": "s", "zero": "입력 파형의 첫 샘플"},
                  info={"aligner": got["model"].get("name", ""), "aligner_info": got["model"], "mode": MODE, "from": over.draft_id if over is not None else "", "range": [round(windows[0].start, 3), round(windows[-1].end, 3)],
                        "pins": {k: round(v, 3) for k, v in pins.items()}, "changed": [s.id for s in spots if s.id in new], "elapsed_s": round(time.monotonic() - t0, 2), **({"trimmed": list(trimmed)} if trimmed else {})}, warnings=(said, *warnings))
