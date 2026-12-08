"""SONATLAS가 내보낸 MIDI와, 그 파일을 VOX Factory에 불러온 뒤 다시 내보낸 MIDI를 비교한다.

사용법
    python scripts/compare_vox_midi.py <원본.mid> <VOX에서 내보낸.mid>

필요한 것은 mido뿐이다(SONATLAS requirements.txt에 있음). 두 파일은 읽기만 한다.
위치는 첫 음 기준 상대값을 480틱(4분음표) 단위로 바꿔 비교한다. VOX Factory가 앞에
마디를 끼워 넣거나 해상도를 바꿔도 상대 위치가 같으면 차이 0으로 나온다.
절차와 판정 기준: docs/VOX_FACTORY_CHECK_SPEC.md
"""
from __future__ import annotations

import sys
from collections import Counter
from itertools import pairwise

import mido

PPQ = 480  # 보고용 틱 단위(원본과 같은 해상도)
LA = {"la", "ら", "ラ", "라", "a", "あ"}


def meta_text(text: str) -> str:
    try:
        raw = text.encode("latin-1")
    except UnicodeEncodeError:
        return text
    for enc in ("utf-8", "cp949", "shift_jis"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return text


def is_off(m: mido.Message) -> bool:
    return m.type == "note_off" or m.velocity == 0


def load(path: str) -> dict:
    mid = mido.MidiFile(path)
    tpb = mid.ticks_per_beat
    tempos, sigs, lyrics, events = [], [], {}, []
    bends = 0
    for ti, tr in enumerate(mid.tracks):
        t = 0
        for m in tr:
            t += m.time
            if m.type == "set_tempo":
                tempos.append((t, mido.tempo2bpm(m.tempo)))
            elif m.type == "time_signature":
                sigs.append((t, m.numerator, m.denominator))
            elif m.type == "pitchwheel":
                bends += 1
            elif m.type in ("lyrics", "text") and m.text and not m.text.startswith("@"):
                s = meta_text(m.text).strip()
                if s:
                    lyrics.setdefault((ti, t), s)
            elif m.type in ("note_on", "note_off"):
                events.append((t, ti, m))
    events.sort(key=lambda e: (e[0], 0 if is_off(e[2]) else 1))
    open_, notes = {}, []
    for t, ti, m in events:
        key = (ti, m.channel, m.note)
        if not is_off(m):
            open_.setdefault(key, []).append(t)
        elif open_.get(key):
            on = open_[key].pop(0)
            if t > on:
                notes.append((on, t, m.note, lyrics.get((ti, on))))
    notes.sort()
    tempos.sort()
    if not notes:
        sys.exit(f"{path}: 음표가 없습니다.")
    if not tempos or tempos[0][0] > 0:
        tempos.insert(0, (0, 120.0))  # MIDI 기본 템포
    return {"path": path, "tpb": tpb, "tempos": tempos, "sigs": sigs,
            "notes": notes, "bends": bends, "lyric_events": len(lyrics)}


def seconds(f: dict, tick: int) -> float:
    s, last_t, bpm = 0.0, 0, f["tempos"][0][1]
    for t, b in f["tempos"]:
        if t >= tick:
            break
        s += (t - last_t) / f["tpb"] * 60 / bpm
        last_t, bpm = t, b
    return s + (tick - last_t) / f["tpb"] * 60 / bpm


def summary(f: dict) -> dict:
    n, tpb = f["notes"], f["tpb"]
    gaps = [b[0] - a[1] for a, b in pairwise(n)]
    rests = [seconds(f, b[0]) - seconds(f, a[1]) for a, b in pairwise(n)]
    lyr = [x[3] for x in n]
    first = n[0]
    num = f["sigs"][0][1] if f["sigs"] else 4
    den = f["sigs"][0][2] if f["sigs"] else 4
    bar_beats = num * 4 / den
    beat0 = first[0] / tpb
    return {
        "음표": len(n),
        "가사 붙은 음표": sum(1 for x in lyr if x),
        "가사 'la'류": sum(1 for x in lyr if x and x.lower() in LA),
        "가사 메타 이벤트": f["lyric_events"],
        "ticks_per_beat": tpb,
        "템포": ", ".join(f"{b:.2f}@{t}" for t, b in f["tempos"][:5]) + (" …" if len(f["tempos"]) > 5 else ""),
        "박자표": ", ".join(f"{a}/{b}@{t}" for t, a, b in f["sigs"][:3]) or "없음",
        "첫 음": f"틱 {first[0]} (마디 {int(beat0 // bar_beats) + 1}의 {beat0 % bar_beats + 1:.2f}박), "
                 f"MIDI {first[2]}, 가사 {first[3]!r}",
        "연속 쌍": len(gaps),
        "빈틈 0인 쌍": sum(1 for g in gaps if g == 0),
        "겹치는 쌍(<0)": sum(1 for g in gaps if g < 0),
        "300ms 넘는 쉼": sum(1 for r in rests if r > 0.3),
        "피치 벤드": f["bends"],
    }


def rel(f: dict) -> list[tuple[int, int, int, str | None]]:
    """첫 음 기준 상대 시작·길이를 PPQ 틱으로."""
    k = PPQ / f["tpb"]
    t0 = f["notes"][0][0]
    return [(round((on - t0) * k), round((off - on) * k), p, ly) for on, off, p, ly in f["notes"]]


def match(a: list, b: list, tol: int = PPQ // 8) -> list[tuple[int, int]]:
    """같은 음높이, 시작이 tol 틱 안인 음끼리 순서대로 짝짓는다."""
    pairs, j = [], 0
    for i, (s, _l, p, _y) in enumerate(a):
        while j < len(b) and b[j][0] < s - tol:
            j += 1
        for k in range(j, len(b)):
            if b[k][0] > s + tol:
                break
            if b[k][2] == p:
                pairs.append((i, k))
                j = k + 1
                break
    return pairs


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit("사용법: python scripts/compare_vox_midi.py <원본.mid> <VOX에서 내보낸.mid>")
    A, B = load(sys.argv[1]), load(sys.argv[2])
    sa, sb = summary(A), summary(B)
    print(f"{'항목':<14} | 원본 | VOX")
    for key in sa:
        print(f"{key:<14} | {sa[key]} | {sb[key]}")
    ra, rb = rel(A), rel(B)
    pairs = match(ra, rb)
    print(f"\n짝지은 음표: {len(pairs)} / 원본 {len(ra)} / VOX {len(rb)} "
          f"(같은 음높이, 첫 음 기준 시작 ±{PPQ // 8}틱 안)")
    if not pairs:
        return
    ds = [rb[j][0] - ra[i][0] for i, j in pairs]
    dl = [rb[j][1] - ra[i][1] for i, j in pairs]
    print(f"시작 차이(틱@{PPQ}): 0인 음 {sum(1 for d in ds if d == 0)}, 최대 |{max(map(abs, ds))}|")
    print(f"길이 차이(틱@{PPQ}): 0인 음 {sum(1 for d in dl if d == 0)}, 최대 |{max(map(abs, dl))}|")
    same = sum(1 for i, j in pairs if ra[i][3] == rb[j][3])
    print(f"가사 같음: {same} / {len(pairs)}")
    diff = Counter((ra[i][3], rb[j][3]) for i, j in pairs if ra[i][3] != rb[j][3])
    if diff:
        print("가사 달라진 예(원본 → VOX, 횟수):", ", ".join(f"{a!r}→{b!r}×{c}" for (a, b), c in diff.most_common(8)))
    ia = {i: j for i, j in pairs}

    def covered(i: int, j: int) -> tuple[int, int]:
        """VOX 음 j부터 같은 높이 음표가 빈틈 없이 이어져 원본 음 i의 끝까지 가면 (그 끝, 조각 수). 아니면 (j의 끝, 1)."""
        goal, end, k = ra[i][0] + ra[i][1], rb[j][0] + rb[j][1], j + 1
        while end < goal and k < len(rb) and rb[k][2] == ra[i][2] and rb[k][0] == end:
            end, k = rb[k][0] + rb[k][1], k + 1
        return (end, k - j) if end == goal else (rb[j][0] + rb[j][1], 1)

    end_b = {i: covered(i, j) for i, j in pairs}
    changed = [i for i, j in pairs if rb[j][1] != ra[i][1]]
    split = [i for i in changed if end_b[i][1] > 1]
    if changed:
        print(f"길이가 다른 음 {len(changed)}개 중 같은 높이 음표 여러 개로 원래 구간을 빈틈없이 덮는 음(나눈 음표) "
              f"{len(split)}개, 조각으로 늘어난 음 {sum(end_b[i][1] - 1 for i in split)}개")
    # 원본에서 빈틈 0이던 쌍이 VOX에서도 0인지 (나눈 음표는 마지막 조각의 끝으로 본다)
    kept = broke = 0
    for i in range(len(ra) - 1):
        if ra[i][0] + ra[i][1] == ra[i + 1][0] and i in ia and i + 1 in ia:
            if end_b[i][0] == rb[ia[i + 1]][0]:
                kept += 1
            else:
                broke += 1
    print(f"원본에서 빈틈 0이던 쌍(양쪽 다 짝지어진 것): 유지 {kept}, 깨짐 {broke}")
    miss = [i for i in range(len(ra)) if i not in ia]
    if miss:
        print("VOX에서 짝을 못 찾은 원본 음(처음 10개, 첫 음 기준 틱·MIDI·가사):",
              [(ra[i][0], ra[i][2], ra[i][3]) for i in miss[:10]])


if __name__ == "__main__":
    main()
