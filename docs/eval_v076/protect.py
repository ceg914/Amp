"""실제 모델이 만든 초안을 사용자 편집이 든 성부에 넣어 보고, 승인 없이 바뀐 것을 센다 (v0.7.6, 명세 8장의 '보호 0/0/0').

    python docs/eval_v076/protect.py <작업 폴더> --split final

evaluate.py run이 남긴 초안(Whisper turbo, MMS_FA)을 읽기만 한다. 모델을 다시 부르지 않는다. 넣는 코드는 앱의 것이고, 사용자 편집은 이 스크립트가 만든다.
인식 초안: 정답 가사를 직접 입력하고 시각을 정한 성부. 첫 음절은 잠그고, 둘째 음절은 음표 연결을 확정하고, 마지막 줄은 지운다.
시간 맞추기 초안: 같은 글자에 시각만 없는 성부. 줄마다 첫 음절을 잠그고 둘째 음절의 연결을 확정한다.
두 번 넣는다. '처음 고른 줄'은 화면이 골라 둔 그대로, '고를 수 있는 줄 모두'는 사용자가 전부 승인한 경우다. 뒤의 것에서는 잠근 음절과 음표만 본다."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]


def main() -> int:
    from evaluate import _voices, folder, pick, region_of

    import cases as C
    from amp.engine.harmony import lyric_plan as LP
    from amp.lyrics import draft as DR
    from amp.lyrics import guard as GD
    from amp.lyrics import linking, ops
    from amp.lyrics.model import LyricsState

    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("--split", default="final", choices=["dev", "final"])
    a = p.parse_args()
    a.scene = None
    n, bad, seen = Counter(), Counter(), []

    def edited(region, i, st, seconds):
        """첫 음절 잠금, 둘째 음절 연결 확정. seconds가 있으면 모든 음절의 시각도 직접 정한다."""
        notes = region.voices[i].notes
        for k, ln in enumerate(st.text.lines):
            ids = [s.id for s in ln.syllables]
            if seconds:
                x, y = seconds[k]
                st = ops.set_times(st, {s: (x + (y - x) * q / len(ids), x + (y - x) * (q + 1) / len(ids)) for q, s in enumerate(ids)})
            near = min(notes, key=lambda m, k=k: abs(m.start - lines[k][2]))
            st = linking.confirm_links(linking.set_links(st, ids[1], [near.id]), [ids[1]])
            st = GD.lock(st, ids[:1])
        return st

    def look(kind, plan, region, i, st):
        keys = {"처음 고른 줄": set(plan.defaults), "고를 수 있는 줄 모두": {r.key for r in plan.rows if r.selectable}}
        hand = [s.id for s in st.text.syllables if [x for x in GD.touched(st, s.id) if kind == "인식" or x != "직접 입력한 글"]]
        n[kind, "초안"] += 1
        n[kind, "줄"] += len(plan.rows)
        if kind == "인식":
            gone = [r for r in plan.rows if GD.in_removed(st.guard, r.text, r.start, r.end) is not None and not r.before]
            n[kind, "지운 자리에 다시 나온 줄"] += len(gone)
            bad[kind, "지운 가사를 골라 둠"] += sum(r.default for r in gone)
        for how, ks in keys.items():
            if not ks:
                n[kind, how, "고른 것이 없음"] += 1
                continue
            try:
                new = LP.apply(plan, region, ks)
            except Exception as e:  # noqa: BLE001 - 순서가 뒤집히는 줄은 앱이 통째로 거절한다. 바뀐 것은 없다
                n[kind, how, "앱이 거절함"] += 1
                seen.append(f"{kind} · {how}: {type(e).__name__}: {str(e)[:60]}")
                continue
            got, first = new.voices[i], how == "처음 고른 줄"
            check = hand if first else sorted(st.guard.locks)
            n[kind, how, "넣음"] += 1
            n[kind, how, "살핀 음절"] += len(check)
            bad[kind, how, "사용자가 정한 음절"] += sum(s not in got.lyrics.text.index or GD._held(st, s)[:4] != GD._held(got.lyrics, s)[:4] for s in check)
            if first or kind != "인식":
                letters = [x.text for x in st.text.lines]
                n[kind, how, "살핀 줄"] += len(letters)
                bad[kind, how, "글자가 바뀐 줄"] += sum(x not in [y.text for y in got.lyrics.text.lines] for x in letters)
            n[kind, how, "살핀 음표"] += len(region.voices[i].notes)
            bad[kind, how, "나뉘거나 바뀐 음표"] += got.notes != region.voices[i].notes
            bad[kind, how, "다른 성부"] += any(x is not y for q, (x, y) in enumerate(zip(new.voices, region.voices)) if q != i)

    for k in pick(a):
        d = folder(a.work, a.split, k)
        vs, res = _voices(d), json.loads((d / "result.json").read_text(encoding="utf-8"))
        base = region_of(vs, len(vs[0].wave) / C.SR)
        for key, got in res["drafts"].items():
            i = int(key[1:])
            lines = vs[i].lines
            asr = DR.from_dict(got["asr"])
            if not lines:
                n["인식", "가사 없는 성부라 뺌"] += 1
                continue
            st = edited(base, i, GD.set_text(LyricsState(), "\n".join(x[1] for x in lines)), [(x[2], x[3]) for x in lines])
            last = [s.id for s in st.text.lines[-1].syllables]
            st = GD.lock(st, last[:1], False)
            st = GD.set_text(st, "\n".join(x[1] for x in lines[:-1]))
            region = base.with_voice(replace(base.voices[i], lyrics=st))
            look("인식", LP.make(asr, region), region, i, st)
            al = DR.from_dict(got["align"])
            blank = replace(al.lyrics, alignment=replace(al.lyrics.alignment, timings={}, links={}))
            st = edited(base, i, blank, None)
            region = base.with_voice(replace(base.voices[i], lyrics=st))
            look("시간 맞추기", LP.make(al, region), region, i, st)

    print("# 실제 모델의 초안을 사용자 편집이 든 성부에 넣은 결과. 사용자 편집은 스크립트가 만들었고 노래는 합성이다")
    print(f"# python docs/eval_v076/protect.py <작업 폴더> --split {a.split}\n\n센 것")
    print("\n".join(f"  {' · '.join(q)}: {c:,}" for q, c in sorted(n.items())))
    print("\n승인 없이 바뀐 것")
    print("\n".join(f"  {' · '.join(q)}: {c}" for q, c in sorted(bad.items())))
    if seen:
        print("\n앱이 넣지 않은 까닭 (작업본은 그대로)")
        print("\n".join("  " + x for x in seen))
    print(f"\n{'어긋난 것 없음' if not sum(bad.values()) else '어긋난 것 ' + str(sum(bad.values()))}")
    return int(bool(sum(bad.values())))


if __name__ == "__main__":
    raise SystemExit(main())
