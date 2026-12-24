"""음절·발성·보호 구간을 보고 음표를 정리한다 (v0.7.4.2, SynthPrep.method = guided). Qt 비의존.

기존 방식(synth_prep.prepare)은 빈틈의 길이만 본다. 여기서는 빈틈마다 근거를 따진다.

- 확정한 호흡·쉼표가 든 빈틈은 메우지 않는다. 음표를 합치거나 격자에 맞출 때도 그 자리에 들어가지 않는다
- 같은 음절이 이어지는 소리면 잇는다. 다른 음절 사이는 짧고 소리가 이어질 때만 잇는다
- 멜리스마의 음(높이가 바뀌는 음)과 다시 발음한 같은 음은 따로 남긴다. 근거가 모자라면 그대로 둔다
- 사용자가 고친 음표는 고른 수준(strict / flexible)까지만 바뀐다. 음절 나누기도 허락을 받아야 한다
- 소리가 이어지는지는 이 프로젝트(화음이면 그 성부)의 피치 곡선으로만 본다. 다른 성부의 소리는 근거로 쓰지 않는다

바꾼 것·지킨 것·확인할 충돌은 모두 ``PrepStats.log`` 에 남긴다. 음소 단위 정렬이 없으므로 자음·모음 경계는 정하지 않는다.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import pairwise

import numpy as np

from amp.core import protect as PT
from amp.export.changes import Change
from amp.export.common import ExportNote
from amp.export.synth_prep import (
    EDITED_STATUS,
    EVIDENCE,
    FLEXIBLE,
    LEGACY,
    LENGTH,
    STRICT,
    PrepStats,
    SynthPrep,
)
from amp.lyrics.split import cuts as syllable_cuts
from amp.lyrics.split import equal_cuts
from amp.lyrics.vocal import REARTIC_ONSET, VOICED_CONF

EPS = 1e-6
TOUCH_S = 0.02  # 피치 프레임 2개. 이보다 짧은 빈틈은 붙은 것으로 본다 (분석 해상도)
VOICED_MIN = 0.5  # 빈틈의 이 비율 이상에 피치가 있으면 소리가 이어진다고 본다
BROKEN_SAME_S = 0.06  # 같은 음절 안에서 피치가 끊겼을 때도 이 길이까지는 검출이 놓친 것으로 보고 잇는다
UNKNOWN_SAME_S = 0.10  # 피치 곡선이 없을 때 같은 음절을 잇는 한도
REARTIC_UNVOICED_S = 0.04  # 두 음 사이가 이만큼 무성이면 다시 발음한 것으로 본다 (멜리스마 판정과 같은 값)
MELISMA_NOTE_S = 0.06  # 이 길이 이상이고 높이가 이웃과 다른 이어 부르는 음은 짧아도 남긴다
MIN_LEFT_S = 0.04  # 겹침을 풀거나 격자에 맞춘 뒤 남아야 하는 최소 길이
FIT_MIN_S, FIT_MAX_S = 0.02, 0.12  # 실험: 음절 시작이 음표 시작보다 이만큼 앞일 때만 맞춘다


@dataclass(frozen=True)
class Evidence:
    """정리할 때 보는 근거. 모두 프로젝트에서 읽는다."""

    syllables: Mapping[str, tuple[str, float | None]]  # 음절 id → (글자, 시작)
    linked: Mapping[str, tuple[str, ...]]  # 음표 id → 연결된 음절 (이어 부르는 것도)
    spans: tuple[PT.Span, ...] = ()  # 지킬 구간
    curve: object | None = None
    onset: np.ndarray | None = None
    melisma: frozenset[str] = frozenset()  # 사용자가 멜리스마로 확정한 음절
    reliable: frozenset[str] = frozenset()  # 시작 시각을 믿을 만한 음절 (사용자가 정했거나 정렬이 찾은 것)

    @classmethod
    def of(cls, project, s: SynthPrep) -> Evidence:
        ly, an = project.lyrics, project.analysis
        syl, linked, mel, good = {}, {}, set(), set()
        if ly is not None and not ly.is_empty:
            al = ly.alignment
            for sy in ly.text.syllables:
                t = al.timing(sy.id)
                syl[sy.id] = (sy.text, t.start)
                if t.aligned and not t.stale and (t.user_edited or t.detected):
                    good.add(sy.id)
                for lk in al.links.get(sy.id, ()):
                    linked.setdefault(lk.note_id, []).append(sy.id)
            mel = {k for k, m in al.melisma.items() if m.kind == "melisma"}
        spans = PT.split_apply(project.protect.spans if project.protect is not None else (), s.protect_confirmed, s.protect_breath, s.protect_phrase)
        curve = an.pitch_curve if an is not None else None
        onset = an.onset_envelope if an is not None else None
        return cls(syl, {k: tuple(v) for k, v in linked.items()}, spans, curve, onset if curve is not None and onset is not None and len(onset) == len(curve) else None,
                   frozenset(mel), frozenset(good))

    def _frames(self, a: float, b: float) -> tuple[int, int]:
        c = self.curve
        i, j = (math.ceil((t - c.start_time) * c.frame_rate - 1e-6) for t in (a, b))
        n = len(c)
        return max(0, min(n, i)), max(0, min(n, j))

    def voiced(self, a: float, b: float) -> float | None:
        """[a, b)에서 피치가 있는 프레임 비율. 곡선이 없거나 범위 밖이면 None."""
        if self.curve is None or len(self.curve) == 0:
            return None
        i, j = self._frames(a, b)
        if j <= i:
            return None
        f, c = np.asarray(self.curve.f0_hz[i:j], dtype=float), np.asarray(self.curve.confidence[i:j], dtype=float)
        return float(np.mean(np.isfinite(f) & (f > 0) & (c >= VOICED_CONF)))

    def rearticulated(self, a_end: float, b_start: float) -> bool | None:
        """b를 다시 발음했는가. 판단할 근거가 없으면 None."""
        if self.curve is None or len(self.curve) == 0:
            return None
        lo, hi = min(a_end, b_start) - 0.02, max(a_end, b_start) + 0.03
        v = self.voiced(lo, hi)
        if v is not None and (1 - v) * (hi - lo) >= REARTIC_UNVOICED_S - EPS:
            return True
        if self.onset is None:
            return None
        i, _ = self._frames(b_start, b_start)
        w = self.onset[max(0, i - 3):i + 4]
        w = w[np.isfinite(w)]
        return None if not len(w) else bool(float(w.max()) >= REARTIC_ONSET)

    def blocking(self, a: float, b: float) -> PT.Span | None:
        """(a, b)와 겹치는 보호 구간. 여럿이면 가장 많이 겹치는 것."""
        hit = max(self.spans, key=lambda s: PT.overlap(a, b, s.start, s.end), default=None)
        return hit if hit is not None and PT.overlap(a, b, hit.start, hit.end) > EPS else None


class _G:
    __slots__ = ("cont", "end", "extend", "keep", "lyric", "pitch", "sids", "src", "start")

    def __init__(self, n: ExportNote, ev: Evidence) -> None:
        self.src, self.start, self.end, self.pitch, self.lyric, self.extend = n, n.start, n.end, n.pitch, n.lyric, n.extend
        self.keep = n.status in EDITED_STATUS
        self.sids = ev.linked.get(n.id, n.syllable_ids)  # 이 음표에서 부르는 음절 (이어 부르는 것 포함)
        self.cont = tuple(i for i in self.sids if i not in n.syllable_ids)  # 앞 음표에서 이어진 음절

    @property
    def dur(self) -> float:
        return self.end - self.start

    @property
    def id(self) -> str:
        return self.src.id


def _span_kept(sp: PT.Span, ids, gap: float) -> Change:
    return Change(f"kept_{sp.kind}", sp.start, sp.end, tuple(ids), f"{sp.label}이(가) 든 빈틈 {gap * 1000:.0f}ms를 메우지 않음", gap)


class _Prep:
    def __init__(self, s: SynthPrep, ev: Evidence, tempo) -> None:
        self.s, self.ev, self.tempo = s, ev, tempo
        self.st = PrepStats()
        self.log = self.st.log
        self.level = s.edit_level if s.edit_level in (STRICT, FLEXIBLE, LEGACY) else STRICT

    def note(self, kind: str, a: float, b: float, ids=(), text: str = "", amount: float = 0.0) -> None:
        self.log.append(Change(kind, a, b, tuple(ids), text, amount))

    def can_extend(self, a: _G, to: float) -> bool:
        """고친 음표의 끝을 to까지 늘여도 되는가."""
        if not a.keep or to <= a.src.end + EPS or self.level == LEGACY:
            return True
        return self.level == FLEXIBLE and to - a.src.end <= self.s.flex_extend_s + EPS

    # --- 빈틈을 이을지 ---------------------------------------------------------------

    def link(self, a: _G, b: _G) -> tuple[bool, Change | None]:
        """a 끝과 b 시작 사이를 이어도 되는가. (된다, 그대로 두는 이유)"""
        x, y = a.end, b.start
        gap = y - x
        if gap <= EPS:
            return True, None
        same = bool(set(a.sids) & set(b.cont))
        limit = max(self.s.legato_gap_s, 0.0) if same or self.s.link == LENGTH else min(self.s.other_gap_s, self.s.legato_gap_s)
        most = max(self.s.legato_gap_s, self.s.other_gap_s)
        if gap > most + EPS:
            return False, None  # 처음부터 이을 대상이 아니다
        if (sp := self.ev.blocking(x, y)) is not None:
            return False, _span_kept(sp, (a.id, b.id), gap)
        if gap > limit + EPS:
            return False, None if self.s.link == LENGTH else Change("kept_unsure", x, y, (a.id, b.id), "다른 음절 사이라 잇지 않음", gap)
        if gap <= TOUCH_S + EPS or self.s.link == LENGTH or (same and self.s.link != EVIDENCE):
            return True, None
        v = self.ev.voiced(x, y)
        if same:
            if v is None:
                ok, why = gap <= UNKNOWN_SAME_S + EPS, "kept_unsure"
            elif v >= VOICED_MIN:
                return True, None
            elif a.pitch == b.pitch and gap >= REARTIC_UNVOICED_S:
                return False, Change("kept_rearticulation", x, y, (a.id, b.id), "같은 음을 다시 발음함", gap)
            else:
                ok, why = gap <= BROKEN_SAME_S + EPS, "kept_broken"
            return ok, None if ok else Change(why, x, y, (a.id, b.id), "같은 음절이지만 피치가 끊김" if why == "kept_broken" else "피치 곡선이 없어 이어지는지 알 수 없음", gap)
        if v is not None and v >= VOICED_MIN:
            return True, None
        return False, Change("kept_unsure" if v is None else "kept_broken", x, y, (a.id, b.id), "다른 음절이고 소리가 이어진다는 근거가 없음", gap)

    # --- 단계 -----------------------------------------------------------------------

    def monophonic(self, ns: list[_G]) -> list[_G]:
        out: list[_G] = []
        for b in ns:
            a = out[-1] if out else None
            if a is None or b.start >= a.end - 1e-9:
                out.append(b)
                continue
            if a.keep and b.keep:
                self.note("conflict_overlap", b.start, min(a.end, b.end), (a.id, b.id), "직접 고친 음표끼리 겹칩니다. 한 트랙에 한 음만 담는 형식에서는 앞 음표가 잘립니다")
                out.append(b)
                continue
            if abs(b.start - a.start) < EPS:  # 같은 때 시작: 고친 음 > 가사 있는 음 > 긴 음 > 높은 음
                win, lose = sorted((a, b), key=lambda x: (x.keep, x.lyric is not None, x.dur, x.pitch), reverse=True)
                self.drop(lose, win)
                out[-1] = win
            elif a.keep:  # 고친 음표는 두고 뒤 음표의 앞을 줄인다
                if b.end - a.end >= MIN_LEFT_S:
                    self.note("shifted", b.start, a.end, (b.id,), "고친 음표와 겹쳐 시작을 늦춤", a.end - b.start)
                    b.start = a.end
                    out.append(b)
                else:
                    self.drop(b, a)
            else:
                self.note("trimmed", b.start, a.end, (a.id,), "다음 음표와 겹친 끝을 줄임", a.end - b.start)
                self.st.overlaps_trimmed += 1
                a.end = b.start
                out.append(b)
        return out

    def drop(self, lose: _G, win: _G) -> None:
        self.st.dropped_same_start += 1
        self.note("dropped", lose.start, lose.end, (lose.id,), "겹친 음표 하나만 남김")
        if lose.lyric and not win.lyric:
            self.note("conflict_lyric", lose.start, lose.end, (lose.id, win.id), f"가사 '{lose.lyric}'가 있는 음표가 다른 음표에 가려 빠짐")

    def absorb(self, ns: list[_G]) -> list[_G]:
        s = self.s
        if s.min_note_s <= 0:
            return ns
        done: set[str] = set()
        while True:
            pick = None
            for i in sorted((i for i, n in enumerate(ns) if n.lyric is None and n.dur < s.min_note_s - EPS and n.id not in done), key=lambda i: ns[i].dur):
                pick = i
                break
            if pick is None:
                return ns
            x = ns[pick]
            done.add(x.id)
            if x.keep:
                self.st.kept += 1
                self.note("kept_edited", x.start, x.end, (x.id,), "짧지만 직접 고친 음표")
                continue
            p, q = ns[pick - 1] if pick else None, ns[pick + 1] if pick + 1 < len(ns) else None
            near_p = p is not None and x.start - p.end <= s.legato_gap_s + EPS
            near_q = q is not None and q.start - x.end <= s.legato_gap_s + EPS
            if x.cont and (set(x.cont) & self.ev.melisma or (x.dur >= MELISMA_NOTE_S - EPS and near_p and p.pitch != x.pitch and not (near_q and q.pitch == x.pitch))):
                self.note("kept_melisma", x.start, x.end, (x.id,), "한 음절을 이어 부르는 다른 높이의 음")
                continue
            why = None
            if near_p:
                ok, why = self.link(p, x)
                near_p = ok and self.can_extend(p, x.end)
                if ok and not near_p:
                    why = Change("kept_edited", x.start, x.end, (p.id, x.id), "앞 음표가 고친 음표라 합치지 않음")
            if near_q:
                near_q = not q.keep and not x.cont and self.link(x, q)[0]
            if not near_p and not near_q:
                if why is not None:
                    self.log.append(why)
                continue
            self.st.absorbed += 1
            if near_p and (not near_q or abs(p.pitch - x.pitch) <= abs(q.pitch - x.pitch)):
                self.note("absorbed", x.start, x.end, (x.id, p.id), "가사 없는 짧은 조각을 앞 음표에 합침", x.dur)
                p.end = max(p.end, x.end)
            else:
                self.note("absorbed", x.start, x.end, (x.id, q.id), "가사 없는 짧은 조각을 뒤 음표에 합침", x.dur)
                q.start = x.start
            del ns[pick]

    def merge(self, ns: list[_G]) -> list[_G]:
        """한 음절이 같은 높이로 이어지고 다시 발음한 흔적이 없을 때만 합친다."""
        out: list[_G] = []
        for b in ns:
            a = out[-1] if out else None
            if a is None or b.lyric is not None or not set(b.cont) & set(a.sids) or a.pitch != b.pitch or b.start - a.end > self.s.legato_gap_s + EPS:
                out.append(b)
                continue
            if a.keep or b.keep:
                self.st.kept += 1
                self.note("kept_edited", b.start, b.end, (a.id, b.id), "이어진 같은 음이지만 고친 음표라 합치지 않음")
            elif set(b.cont) & self.ev.melisma:
                self.note("kept_melisma", b.start, b.end, (b.id,), "사용자가 멜리스마로 확정한 음절")
            elif not self.link(a, b)[0]:
                pass  # 빈틈을 이을 수 없는 이유는 빈틈 단계에서 적는다
            else:
                re = self.ev.rearticulated(a.end, b.start)
                if re is False:
                    self.st.merged += 1
                    self.note("merged", b.start, b.end, (b.id, a.id), "같은 음절·같은 높이로 이어지는 음")
                    a.end = max(a.end, b.end)
                    continue
                self.note("kept_rearticulation" if re else "kept_unsure", b.start, b.end, (b.id,),
                          "같은 음을 다시 발음함" if re else "다시 발음했는지 알 수 없어 따로 둠")
            out.append(b)
        return out

    def fill(self, ns: list[_G]) -> None:
        for a, b in pairwise(ns):
            gap = b.start - a.end
            if gap <= EPS:
                continue
            ok, why = self.link(a, b)
            if ok and not self.can_extend(a, b.start):
                ok, why = False, Change("kept_edited", a.end, b.start, (a.id,), "고친 음표의 끝을 늘이지 않음", gap)
            if ok:
                self.st.gaps_filled += 1
                self.note("gap_filled", a.end, b.start, (a.id, b.id), "앞 음표를 늘여 메움", gap)
                a.end = b.start
            elif why is not None:
                self.log.append(why)

    def split(self, ns: list[_G]) -> list[_G]:
        """음절마다 음표 하나. 앞 음절이 이어지다 새 음절이 시작하는 음표도 그 시각에서 나눈다."""
        out: list[_G] = []
        syl = self.ev.syllables
        for n in ns:
            ids = n.src.syllable_ids
            if n.lyric is None or not ids or any(i not in syl for i in ids) or (len(ids) < 2 and not n.cont):
                out.append(n)
                continue
            starts = [syl[i][1] for i in ids]
            head = bool(n.cont) and starts[0] is not None and starts[0] - n.start >= MIN_LEFT_S and n.end - starts[0] >= MIN_LEFT_S
            if len(ids) < 2 and not head:
                out.append(n)
                continue
            if n.keep and not self.s.split_edited and self.level != LEGACY:
                if len(ids) > 1:
                    self.note("conflict_split", n.start, n.end, (n.id,), f"직접 고친 음표에 음절 {len(ids)}개('{n.lyric}')가 붙어 있어 나누지 않음")
                out.append(n)
                continue
            how = "음절 시작 시각"
            pieces: list[tuple[str | None, float, float]] = []
            at = syllable_cuts(n.start, n.end, starts) if head else syllable_cuts(n.start, n.end, starts[1:])
            if head and at is None:
                head, at = False, (syllable_cuts(n.start, n.end, starts[1:]) if len(ids) > 1 else [])
            if at is None:
                at, how = equal_cuts(n.start, n.end, len(ids)), "음절 시각을 쓸 수 없어 같은 길이"
                self.st.split_equal += 1
            names = ([None] if head else []) + list(ids)
            pieces = list(zip(names, [n.start, *at], [*at, n.end], strict=True))
            if len(pieces) < 2:
                out.append(n)
                continue
            for j, (sid, a, b) in enumerate(pieces):
                src = replace(n.src, id=n.id if j == 0 else f"{n.id}#{j + 1}", lyric=None if sid is None else syl[sid][0], extend=sid is None,
                              syllable_ids=() if sid is None else (sid,))
                g = _G(src, self.ev)
                g.keep, g.sids, g.cont = n.keep, n.cont if sid is None else (sid,), n.cont if sid is None else ()
                g.start, g.end = a, b
                out.append(g)
            self.st.split += 1
            self.st.split_added += len(pieces) - 1
            self.note("split", n.start, n.end, (n.id,), f"'{n.lyric}' → {len(pieces)}조각 ({how})")
        return out

    def fit(self, ns: list[_G]) -> None:
        """실험: 정렬이 찾은 음절 시작이 음표 시작(유성음이 잡힌 때)보다 조금 앞이면 음표를 거기서 시작하게 한다.
        자음이 어디서 끝나고 모음이 어디서 시작하는지는 정하지 않는다."""
        for i, n in enumerate(ns):
            ids = n.src.syllable_ids
            if n.keep or n.lyric is None or n.cont or len(ids) != 1 or ids[0] not in self.ev.reliable:
                continue
            t = self.ev.syllables[ids[0]][1]
            d = n.start - t if t is not None else 0.0
            if not FIT_MIN_S <= d <= FIT_MAX_S or self.ev.blocking(t, n.start) is not None:
                continue
            p = ns[i - 1] if i else None
            if p is not None and p.end > t + EPS:
                if p.keep or t - p.start < max(MIN_LEFT_S, 0.5 * p.dur):
                    continue
                p.end = t
            self.note("fitted", t, n.start, (n.id,), "정렬된 음절 시작까지 앞당김 (실험)", d)
            n.start = t

    def quantize(self, ns: list[_G]) -> None:
        """시작을 가까운 격자로. 고친 음표는 그대로 두고, 보호 구간·고친 음표에 들어가지 않는 격자만 쓴다.

        뒤에 남은 음표가 막힌 자리(고친 음표·보호 구간) 앞에 모두 들어갈 자리를 남기므로 음표가 사라지지 않는다."""
        g, tempo = self.s.grid_beats, self.tempo
        self.st.quantized = True
        n_all = len(ns)
        touching = [abs(b.start - a.end) < EPS for a, b in pairwise(ns)] + [False]
        fixed = [n.keep and self.level != LEGACY for n in ns]
        orig = [(n.start, n.end) for n in ns]
        least = [min(MIN_LEFT_S, b - a) for a, b in orig]
        # i번째 음표가 넘으면 안 되는 끝과, 그 앞에 함께 들어가야 하는 음표들의 최소 길이 합
        ends, starts = [math.inf] * n_all, [math.inf] * n_all
        for i in range(n_all - 1, -1, -1):
            a0, b0 = orig[i]
            end = math.inf
            if i + 1 < n_all and fixed[i + 1]:
                end = orig[i + 1][0]
            for sp in self.ev.spans:
                if sp.start >= b0 - EPS or a0 <= sp.start < b0 < sp.end or (sp.start < a0 and b0 < sp.end):
                    end = min(end, sp.start if sp.start >= b0 - EPS else b0)
            after = starts[i + 1] if i + 1 < n_all and not fixed[i + 1] else math.inf
            ends[i] = end
            starts[i] = min(end, after) - least[i]

        def nearest(t: float, lo: float, hi: float) -> float | None:
            q = round(tempo.beat_at(t) / g)
            for d in (0, 1, -1, 2, -2):
                x = tempo.time_at((q + d) * g)
                if lo - EPS <= x <= hi + EPS:
                    return x
            return None

        for i, n in enumerate(ns):
            if fixed[i]:
                continue
            a0, b0 = orig[i]
            lo = 0.0 if not i else (ns[i - 1].end if fixed[i - 1] else ns[i - 1].start + least[i - 1])
            for sp in self.ev.spans:
                if sp.end <= a0 + EPS:
                    lo = max(lo, sp.end)
                elif sp.start < a0 < sp.end:  # 원래 겹쳐 있던 자리: 더 앞으로 가지 않는다
                    lo = max(lo, a0)
            a = nearest(a0, lo, starts[i])
            if a is None:
                a = max(lo, min(a0, starts[i]))
                self.note("conflict_grid", a0, b0, (n.id,), "가까운 격자가 보호 구간이나 고친 음표에 막혀 맞추지 않음")
            b = nearest(b0, a + max(least[i], 0.5 * (tempo.time_at(tempo.beat_at(a) + g) - a)), ends[i])
            if b is None:
                b = min(max(b0, a + least[i]), ends[i])
            if touching[i] and i + 1 < n_all and fixed[i + 1]:
                b = orig[i + 1][0]
            if i and not fixed[i - 1] and (touching[i - 1] or ns[i - 1].end > a):
                ns[i - 1].end = a
            if abs(a - a0) > 1e-4:
                self.note("quantized", min(a, a0), max(a, a0), (n.id,), f"시작 {(a - a0) * 1000:+.0f}ms", a - a0)
            n.start, n.end = a, b

    def conflicts(self, notes: list[ExportNote]) -> None:
        for sp in self.ev.spans:
            hit = [n for n in notes if PT.overlap(n.start, n.end, sp.start, sp.end) > TOUCH_S]
            if hit:
                self.note("conflict_span", sp.start, sp.end, [n.id for n in hit], f"{sp.label}과(와) 원래 음표 {len(hit)}개가 겹칩니다. 음표는 자르지 않았습니다")


def prepare(notes: list[ExportNote], tempo, s: SynthPrep, ev: Evidence) -> tuple[list[ExportNote], PrepStats]:
    """정리한 새 음표 목록과 통계. notes·프로젝트는 바꾸지 않는다."""
    p = _Prep(s, ev, tempo)
    p.st.before = len(notes)
    p.conflicts(notes)
    ns = p.monophonic([_G(n, ev) for n in sorted(notes, key=lambda n: (n.start, n.pitch))])
    ns = p.absorb(ns)
    ns = p.merge(ns)
    p.fill(ns)
    if s.split_syllables:
        ns = p.split(ns)
    if s.fit_syllables:
        p.fit(ns)
    if s.grid_beats > 0:
        p.quantize(ns)
    out = [replace(n.src, start=n.start, end=n.end, extend=n.extend if n.lyric is None else False) for n in ns if n.end > n.start]
    p.st.after = len(out)
    if notes and all(n.status in EDITED_STATUS for n in notes) and p.level != LEGACY:
        p.st.notes.append("자동 분석 결과와 견줄 수 없는 음표라 모두 직접 고친 음표로 보고 지켰습니다.")
    kept = {k: sum(1 for c in p.log if c.kind == k) for k in ("kept_breath", "kept_rest", "kept_phrase", "kept_custom")}
    if any(kept.values()):
        p.st.notes.append("지킨 빈틈: " + ", ".join(f"{PT.KIND_LABELS[k[5:]]} {v}곳" for k, v in kept.items() if v))
    if (n := sum(1 for c in p.log if c.group == "conflict")):
        p.st.notes.append(f"확인할 충돌 {n}건이 있습니다 (변경 사항 목록).")
    return out, p.st
