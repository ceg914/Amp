"""평가 결과(JSON)에서 사례별 표(TSV)와 '30초 경계'를 뺀 값을 낸다. 추론은 하지 않는다.

    python docs/eval_v075/summarize.py docs/eval_v075/final.json
"""

import json
import sys
from pathlib import Path

import numpy as np

COLUMNS = {"A": "harmonic_v2", "B": "m0tet", "C": "vespa_f0", "D": "vespa_revoice", "E": "stem_revoice"}


def f1(tp, a, b):
    return 2 * tp / (a + b) if a + b else float("nan")


def total(rows, c):
    s = {k: sum(r["columns"][c][k] for r in rows) for k in ("tp", "fp", "fn", "acc_n", "acc_d", "off_tp", "n_ref", "n_est", "count_ok", "cases")}
    return np.array([f1(s["tp"], s["tp"] + s["fp"], s["tp"] + s["fn"]), s["acc_n"] / s["acc_d"], f1(s["off_tp"], s["n_ref"], s["n_est"]), s["count_ok"] / s["cases"]])


def main() -> int:
    p = Path(sys.argv[1])
    rows = json.loads(p.read_text(encoding="utf-8"))["cases"]
    n = lambda x, d=1: "-" if x is None else f"{x:.{d}f}"  # noqa: E731
    out = ["사례\t정답 성부\t성부별 SI-SDR(혼합음 대비)\t누락\t초과\t앱이 소리 있다고 본 슬롯\t뒤바뀜(초)\t이음매 클릭/이음매\t합산 잔차 dB\t" + "\t".join(f"{k} 피치 F1\t{k} 배정\t{k} 음표 시작·끝 F1\t{k} 성부 수" for k in COLUMNS)]
    for r in rows:
        s = r["sound"]
        cells = [r["case"], str(r["voices"]), ", ".join(f"{n(v['si_sdr'])}({v['gain']:+.1f})" if v["gain"] is not None else n(v["si_sdr"]) for v in s["voices"]) or "-", str(s["missed"]), str(s["extra"]),
                 str(s["flagged"]), ", ".join(f"{x['start']:.1f}~{x['end']:.1f}" for x in s["swaps"]) or "-", f"{len(s['clicks'])}/{s['joints']}", n(s["residual_db"])]
        for c in COLUMNS.values():
            x = r["columns"][c]
            cells += [n(f1(x["tp"], x["tp"] + x["fp"], x["tp"] + x["fn"]), 3), n(x["acc_n"] / x["acc_d"] if x["acc_d"] else None, 3), n(f1(x["off_tp"], x["n_ref"], x["n_est"]), 3), str(x["voices_est"])]
        out.append("\t".join(cells).replace("nan", "-"))
    p.with_name(p.stem + "_cases.tsv").write_text("\n".join(out) + "\n", encoding="utf-8")
    names = ("피치 F1", "성부 배정", "음표 시작·끝 F1", "성부 수 맞음")
    for title, rs in (("전체", rows), ("30초 경계를 뺌", [r for r in rows if r["kind"] != "30초 경계"])):
        print(f"\n{title} ({len(rs)}개)\n\n| 열 | " + " | ".join(names) + " |\n|---|" + "---|" * 4)
        for k, c in COLUMNS.items():
            print(f"| {k} | " + " | ".join(f"{x:.3f}" for x in total(rs, c)) + " |")
        for a, b in (("D", "A"), ("D", "B")):
            rng, got = np.random.default_rng(0), []
            for _ in range(2000):
                s = [rs[i] for i in rng.integers(0, len(rs), len(rs))]
                got.append(total(s, COLUMNS[a]) - total(s, COLUMNS[b]))
            lo, hi = np.percentile(got, [2.5, 97.5], axis=0)
            d = total(rs, COLUMNS[a]) - total(rs, COLUMNS[b])
            print(f"| {a} − {b} | " + " | ".join(f"{x:+.3f} ({y:+.3f} ~ {z:+.3f})" for x, y, z in zip(d, lo, hi)) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
