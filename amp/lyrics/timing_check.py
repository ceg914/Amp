"""발성 경계와 견준 음절 시간 교정 후보 (v0.7.2 Feature F). Qt 비의존, 가사를 바꾸지 않는다.

자료: 음표별 발성 경계(소리 시작·유성 시작·유성 끝…, engine.acoustics.onsets), 노래가 나는 구간, 숨, 피치 모델 불일치 구간.
후보는 '교정 제안'(음절 시간)으로 만들고 사용자가 적용할 때만 바꾼다. 확정하거나 직접 고친 음절은 대상으로 삼지 않는다.

원칙
- 유성 시작에 맞추지 않는다: 무성 자음(ㅅ·ㅊ·ㅋ 등)이 유성보다 먼저 난다. 시작 후보는 '소리 시작'이고, 지금 시작이
  [소리 시작, 유성 시작] 안이면 그대로 둔다
- 숨이 들어 있다는 이유만으로 음절을 자르지 않는다: 숨 뒤에도 같은 음절의 노래가 이어지면 알리기만 한다
- 이웃 음절의 시간은 넘지 않는다
- 지금 음절 시작부터 이미 노래가 이어지고 있으면 음표 시작 쪽으로 늦추지 않는다 (소리가 이어진 음 안의 경계)
"""

from __future__ import annotations

from dataclasses import dataclass

from amp.compare import suggestions as S

START_TOL_S = 0.08
LONG_TAIL_S = 0.15
LOW_OVERLAP = 0.3
GAP_MIN_S = 0.08
MIN_SYL_S = 0.05
MIN_SHIFT_S = 0.04


@dataclass(frozen=True)
class Notice:
    """시간을 바꾸자고 하지 않고 알리기만 하는 것 (오류 검토 목록으로)."""

    kind: str  # syl_breath_inside · syl_repeat_mismatch
    syllable_id: str
    start: float
    end: float
    reason: str


def _inside(a, b, spans):
    return [(max(a, s), min(b, e)) for s, e in spans if min(b, e) - max(a, s) > 0.0]


def find(project, boundaries, vocal_spans, breaths, disagreements=()) -> tuple[list[S.Suggestion], list[Notice]]:
    """(교정 후보, 알림). vocal_spans: 노래가 나는 (시작, 끝) 목록. breaths: 제외하지 않은 숨. disagreements: pitch_check.Region."""
    st = project.lyrics
    if st is None:
        return [], []
    al = st.alignment
    by_note = {b.note_id: b for b in boundaries}
    from amp.engine.acoustics.onsets import stale as note_changed

    notes = {n.id: n for n in project.score.notes()}
    order = [s for s in st.text.syllables if al.timing(s.id).aligned]
    order.sort(key=lambda s: al.timing(s.id).start)
    out, notices = [], []
    for k, syl in enumerate(order):
        t = al.timing(syl.id)
        if t.user_edited or t.stale:
            continue
        links = al.links.get(syl.id, ())
        linked = [notes[lk.note_id] for lk in links if lk.note_id in notes]
        linked.sort(key=lambda n: n.start)
        shared = any(len(al.note_to_syllables.get(n.id, ())) > 1 for n in linked)  # 한 음표에 여러 음절: 음표 경계로 맞출 수 없다
        bnd = [by_note[n.id] for n in linked if n.id in by_note and not note_changed(by_note[n.id], n)]
        prev_t = al.timing(order[k - 1].id) if k else None
        next_t = al.timing(order[k + 1].id) if k + 1 < len(order) else None
        lo = prev_t.end if prev_t is not None and prev_t.end <= t.start + 1e-6 else (prev_t.start + MIN_SYL_S if prev_t is not None else 0.0)
        hi = next_t.start if next_t is not None else float("inf")
        new_a, new_b, ev, score = t.start, t.end, [], 0.0
        runs = _inside(t.start, t.end, vocal_spans)
        inner = [b for b in breaths if b.start >= t.start - 0.02 and b.end <= t.end + 0.02]
        if linked and not shared:
            ov = max(0.0, min(t.end, linked[-1].end) - max(t.start, linked[0].start))
            ratio = ov / max(1e-6, min(t.end - t.start, linked[-1].end - linked[0].start))
            if ratio < LOW_OVERLAP:
                new_a, new_b = linked[0].start, linked[-1].end
                ev.append(f"연결한 음표와 {100 * ratio:.0f}%만 겹침 (음표 {linked[0].start:.2f}–{linked[-1].end:.2f}s)")
                score = 0.6
            first = by_note.get(linked[0].id) if bnd and bnd[0].note_id == linked[0].id else None
            if first is not None and first.voiced_onset is not None:
                vo = first.voiced_onset
                ao = first.acoustic_onset if first.acoustic_onset is not None else vo
                # 지금 시작과 소리 시작 사이에 이미 노래가 나고 있으면 음표 안의 경계일 뿐이다: 옮기자고 하지 않는다
                sung = sum(e - s for s, e in _inside(new_a, ao, vocal_spans)) if ao > new_a else 0.0
                if (new_a < ao - START_TOL_S and sung < 0.5 * (ao - new_a)) or new_a > vo + START_TOL_S:
                    ev.append(f"소리 시작 {ao:.3f}s, 유성 시작 {vo:.3f}s인데 음절 시작이 {new_a:.3f}s"
                              + (" (소리 시작과 유성 시작 사이는 무성 자음일 수 있어 소리 시작에 맞춤)" if vo - ao > 0.02 else ""))
                    score = max(score, 0.35 + 0.5 * min(1.0, abs(new_a - ao) / 0.4))
                    new_a = ao
            last = bnd[-1] if bnd and bnd[-1].note_id == linked[-1].id else None
            if last is not None and last.voiced_end is not None and new_b - last.voiced_end > LONG_TAIL_S:
                after = [r for r in _inside(last.voiced_end + 0.02, new_b, vocal_spans) if r[1] - r[0] > 0.03]
                if not after:  # 유성 끝 뒤에 같은 음절의 노래가 더 없을 때만
                    br = [b for b in breaths if b.start >= last.voiced_end - 0.03 and min(b.end, new_b) - b.start >= 0.5 * (b.end - b.start)]
                    ev.append(f"유성이 {last.voiced_end:.3f}s에 끝났는데 음절이 {(new_b - last.voiced_end) * 1000:.0f}ms 더 이어짐"
                              + (f" (그 안에 숨 {br[0].start:.2f}–{br[0].end:.2f}s)" if br else ""))
                    score = max(score, 0.3 + 0.4 * min(1.0, (new_b - last.voiced_end) / 0.6))
                    new_b = last.voiced_end
        for b in inner:
            if any(r0 < b.start - 0.03 for r0, _r1 in runs) and any(r1 > b.end + 0.03 for _r0, r1 in runs):
                notices.append(Notice("syl_breath_inside", syl.id, t.start, t.end,
                                      f"'{syl.text}' 안 {b.start:.2f}–{b.end:.2f}s에 숨이 있고 그 뒤에도 노래가 이어짐. 자동으로 자르지 않습니다"))
        pieces = [r for r in runs if r[1] - r[0] >= 0.05]
        gaps = [(p[1], q[0]) for p, q in zip(pieces, pieces[1:]) if q[0] - p[1] >= GAP_MIN_S]
        if gaps and len(linked) <= len(gaps):
            notices.append(Notice("syl_repeat_mismatch", syl.id, t.start, t.end,
                                  f"'{syl.text}' 안에서 노래가 {len(gaps) + 1}번 끊겨 나오는데 연결 음표는 {len(linked)}개"))
        if not ev:
            continue
        new_a, new_b = max(new_a, lo), min(new_b, hi)
        if new_b - new_a < MIN_SYL_S or max(abs(new_a - t.start), abs(new_b - t.end)) < MIN_SHIFT_S:
            continue
        near = [d for d in disagreements if {"only_one", "voicing", "octave"} & set(d.kinds)
                and (d.start - 0.05 <= new_a <= d.end + 0.05 or d.start - 0.05 <= new_b <= d.end + 0.05)]
        if near:
            ev.append(f"이 경계 근처에서 피치 모델끼리 판정이 다름 ({near[0].start:.2f}–{near[0].end:.2f}s): 들어 보고 정하세요")
            score *= 0.6
        ev.insert(0, f"시작 {(new_a - t.start) * 1000:+.0f}ms, 끝 {(new_b - t.end) * 1000:+.0f}ms")
        out.append(S.make_syllable(syl.id, syl.text, t, round(new_a, 3), round(new_b, 3), ev, score))
    return out, notices


def review_items(notices: list[Notice]) -> list:
    from amp.compare import review as R

    return [R._item(n.kind, "lyrics", n.start, n.end, n.reason, "low", syllable_ids=(n.syllable_id,), basis=(round(n.start, 2), round(n.end, 2)))  # noqa: SLF001
            for n in notices]
