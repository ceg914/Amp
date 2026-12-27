"""성부 가사의 내보내기 7형식을 다시 읽어 원문, 읽기, 연장, 쉼, 음표 연결, 템포 변경, 시각을 견준다 (T92, v0.7.6.2). 모델을 쓰지 않는다.

    python docs/eval_v080/formats.py make <폴더>                         시험 파일과 정답(expected.json)을 만든다. 글자와 음표는 모두 지어낸 것이다
    python docs/eval_v080/formats.py check <폴더> [--out 표.md]          파일을 이 스크립트가 직접 풀어 읽는다 (앱의 읽기 코드를 쓰지 않는다)
    python docs/eval_v080/formats.py openutau <폴더> <읽은 결과.json>     OpenUtau의 읽기 코드(external/Program.cs)가 읽은 값을 견준다
    python docs/eval_v080/formats.py musescore <폴더> <다시 저장한 폴더>    MuseScore가 열어 MusicXML로 다시 저장한 파일을 견준다

받는 프로그램은 음원의 0초를 모르므로 파일 하나에 공통으로 더해진 이동을 뺀 나머지를 시각 오차로 적는다."""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]
NOTE_FORMATS = ("ustx", "ufdata", "midi", "musicxml")
EXT = {"ustx": "ustx", "ufdata": "ufdata.json", "midi": "mid", "musicxml": "musicxml", "json": "json"}
START, END, DUR = 10.0, 30.0, 40.0
TEMPI = {"일정": ((0.2, 120.0),), "변화": ((0.2, 120.0), (12.45, 93.0), (13.6, 141.5))}  # 두 변화 모두 가사 도중이고 마디 중간이다
# (글, 음절마다의 음표 수, 음절마다의 뒤 쉼 초). 쉼 0.12초는 짧은 쉼, 0.5초는 숨
LINES = {
    "ko": ("국물 같이 끓여요", {1: 2, 6: 3}, {1: 0.12, 3: 0.5}, "ko"),
    "ja": ("きっと ラーメン きょう", {0: 2}, {2: 0.12, 6: 0.5}, "ja"),
    "en": ("morning light above", {2: 2}, {1: 0.12, 2: 0.5}, "en"),
    "mix": ("사랑 love ゆき", {2: 2}, {1: 0.12, 2: 0.5}, ""),
}


def line(name: str, start: float, pitch: int, tag: str):
    """음절마다 음표를 잇고 시각을 준 가사. (가사, 음표, 정답)."""
    from amp.core.model import Note
    from amp.lyrics import guard as GD
    from amp.lyrics import pronunciation as PR
    from amp.lyrics.model import LyricsState, NoteLink, SyllableTiming

    text, many, rests, _lang = LINES[name]
    st = PR.sync(GD.set_text(LyricsState(), text))
    notes, links, times, truth, t = [], {}, {}, [], start
    for i, s in enumerate(st.text.syllables):
        ids = []
        for j in range(many.get(i, 1)):
            L = (0.31, 0.47, 0.263, 0.618)[(i + j) % 4]  # 격자에 맞지 않는 길이
            notes.append(Note(f"{tag}{i}_{j}", round(t, 4), round(t + L, 4), pitch + (i * 2 + j) % 5))
            ids.append(notes[-1].id)
            truth.append({"start": notes[-1].start, "end": notes[-1].end, "pitch": notes[-1].pitch, "syllable": i, "text": s.text if j == 0 else "", "extend": j > 0})
            t = notes[-1].end
        t = round(t + rests.get(i, 0.0), 4)
        links[s.id] = tuple(NoteLink(x) for x in ids)
        times[s.id] = SyllableTiming(notes[-len(ids)].start, notes[-1].end, None, "user", "user", True)
    return replace(st, alignment=st.alignment.with_timings(times).with_links(links)), tuple(notes), truth


def make(folder: Path) -> None:
    from amp.core.tempo import TempoMap, TempoPoint
    from amp.engine.harmony import state as ST
    from amp.engine.harmony.analysis import AutoVoice, HarmonySettings, RegionResult
    from amp.export import harmony_export as X
    from amp.export import sung
    from amp.export.harmony_export import CSV_EXTRA, CSV_TABLES
    from amp.lyrics import pronunciation as PR
    from amp.lyrics.pronunciation import english

    import numpy as np

    if folder.exists() and any(folder.iterdir()):
        raise SystemExit("빈 폴더를 주세요.")
    folder.mkdir(parents=True, exist_ok=True)
    if (path := english.find_installed()) is not None:
        PR.enable_english(path)
    pairs = (("ko", "ja"), ("en", "mix"))
    want = {}
    for pair in pairs:
        for speed, pts in TEMPI.items():
            tempo = TempoMap(tuple(TempoPoint(*x) for x in pts))
            made = [line(n, 10.5 + 0.7 * k, 72 - 7 * k, f"v{k}") for k, n in enumerate(pair)]
            empty = np.zeros(0, np.float32)
            autos = tuple(AutoVoice(f"a{k}", f"Voice {k + 1:02d}", np.full(int((END - START) * 100) + 1, np.nan, np.float32), np.zeros(int((END - START) * 100) + 1, np.float32), np.zeros(int((END - START) * 100) + 1, np.uint8), ns, {}) for k, (_s, ns, _t) in enumerate(made))
            assert empty.size == 0
            r = ST.region_from_result("region_001", RegionResult("r1", START, END, int(START * 100), autos, (), HarmonySettings(), {"model": {"id": "made", "name": "지어낸 음표", "version": "1"}}))
            r = replace(r, voices=tuple(replace(v, name=f"성부 {n}", lyrics=st, notes=ns) for v, n, (st, ns, _t) in zip(r.voices, pair, made)))
            for sing in (sung.TEXT, sung.READING):
                for line_ in (X.ORIGINAL, X.REGION):
                    p = X.prepare(r, tempo, X.HarmonyExportOptions(timeline=line_, sing_as=sing, lrc_words=True, csv_tables=(*CSV_TABLES, *CSV_EXTRA)), DUR, "형식 시험")
                    stem = "_".join(("-".join(pair), speed, {sung.TEXT: "원문", sung.READING: "읽기"}[sing], {X.ORIGINAL: "원곡축", X.REGION: "구간축"}[line_]))
                    files = {}
                    for fmt in (*NOTE_FORMATS, "json", "csv"):
                        for f in X.build(p, fmt):
                            name = f"{stem}.{EXT[fmt]}" if fmt != "csv" else f"{stem}.{f.path.rsplit('_', 1)[-1] if '_' in f.path else f.path}"
                            (folder / name).write_bytes(f.data)
                            files.setdefault(fmt, []).append(name)
                    for v in p.voices:
                        f = X.build(p, "lrc", (v,))[0]
                        name = f"{stem}.{v.voice.name.replace(' ', '')}.lrc"
                        (folder / name).write_bytes(f.data)
                        files.setdefault("lrc", []).append(name)
                    off = START if line_ == X.REGION else 0.0
                    want[stem] = {"files": files, "offset": off, "sing_as": sing, "tempo": [[t, b] for t, b in pts], "voices": [
                        {"name": f"성부 {n}", "lang": LINES[n][3], "text": LINES[n][0], "notes": [{**x, "start": round(x["start"] - off, 4), "end": round(x["end"] - off, 4)} for x in t],
                         "read": [e.text if (e := st.pronunciation.get(s.id)) is not None else "" for s in st.text.syllables]} for n, (st, _ns, t) in zip(pair, made)]}
    (folder / "expected.json").write_text(json.dumps(want, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(want)}가지 × 7형식: 파일 {sum(len(x) for w in want.values() for x in w['files'].values())}개")


# --- 풀어 읽기 (앱의 코드를 쓰지 않는다) -----------------------------------------------------------


def clock(tempos):
    """[(틱 또는 박, bpm)] → 초. 단위는 4분음표 하나를 1로 본다."""
    pts = sorted(tempos)

    def at(q: float) -> float:
        t = 0.0
        for i, (a, b) in enumerate(pts):
            e = pts[i + 1][0] if i + 1 < len(pts) else float("inf")
            if q <= e or i + 1 == len(pts):
                return t + (q - a) * 60.0 / b
            t += (e - a) * 60.0 / b
        return t

    return at


def read(fmt: str, data: bytes) -> tuple[list[list[dict]], list[tuple[float, float]]]:
    """(성부마다의 음표, 템포 [(초, bpm)]). 음표: start, end, pitch, lyric."""
    if fmt == "ustx":
        import yaml

        d = yaml.safe_load(data.decode("utf-8"))
        tempo = [(t["position"] / 480, float(t["bpm"])) for t in d["tempos"]]
        at = clock(tempo)
        return [[{"start": at((p["position"] + n["position"]) / 480), "end": at((p["position"] + n["position"] + n["duration"]) / 480), "pitch": n["tone"], "lyric": n["lyric"]} for n in p["notes"]] for p in d["voice_parts"]], [(at(q), b) for q, b in tempo]
    if fmt == "ufdata":
        d = json.loads(data.decode("utf-8"))["project"]
        tempo = [(t["tickPosition"] / 480, float(t["bpm"])) for t in d["tempos"]]
        at = clock(tempo)
        return [[{"start": at(n["tickOn"] / 480), "end": at(n["tickOff"] / 480), "pitch": n["key"], "lyric": n["lyric"]} for n in t["notes"]] for t in d["tracks"]], [(at(q), b) for q, b in tempo]
    if fmt == "midi":
        import mido

        mid = mido.MidiFile(file=io.BytesIO(data))
        tempo, rows = [], []
        for tr in mid.tracks:
            q, on, words, notes = 0, {}, {}, []
            for m in tr:
                q += m.time
                if m.type == "set_tempo":
                    tempo.append((q / mid.ticks_per_beat, 6e7 / m.tempo))
                elif m.type == "lyrics":
                    words[q] = m.text.encode("latin-1").decode("utf-8")
                elif m.type == "note_on" and m.velocity:
                    on[m.note] = q
                elif m.type in ("note_off", "note_on"):
                    notes.append((on.pop(m.note), q, m.note))
            if notes:
                rows.append([(a, b, k, words.get(a, "")) for a, b, k in sorted(notes)])
        at = clock(tempo)
        return [[{"start": at(a / mid.ticks_per_beat), "end": at(b / mid.ticks_per_beat), "pitch": k, "lyric": w} for a, b, k, w in r] for r in rows], [(at(q), b) for q, b in tempo]
    if fmt == "musicxml":
        root = ET.fromstring(data.decode("utf-8"))
        step = dict(zip("CDEFGAB", (0, 2, 4, 5, 7, 9, 11)))
        tempo, rows = {}, []
        for part in root.iter("part"):
            q, div, notes, tied = 0.0, 1, [], None
            for bar in part.iter("measure"):
                top = q
                for x in bar:
                    if x.tag == "attributes" and x.find("divisions") is not None:
                        div = int(x.findtext("divisions"))
                    elif x.tag in ("direction", "sound"):
                        for s in ([x] if x.tag == "sound" else x.iter("sound")):
                            if s.get("tempo"):
                                tempo[q + float(x.findtext("offset") or 0) / div] = float(s.get("tempo"))
                    elif x.tag in ("backup", "forward"):
                        q += (-1 if x.tag == "backup" else 1) * float(x.findtext("duration")) / div
                    elif x.tag == "note" and x.find("grace") is None:
                        L = float(x.findtext("duration")) / div
                        if (p := x.find("pitch")) is not None:
                            k = 12 * (int(p.findtext("octave")) + 1) + step[p.findtext("step")] + int(float(p.findtext("alter") or 0))
                            ties = {t.get("type") for t in x.iter("tie")}
                            word = "".join(t.text or "" for t in x.iter("text"))
                            if "stop" in ties and tied is not None:
                                tied["b"] = q + L
                                tied["lyric"] = tied["lyric"] or word
                            else:
                                notes.append(tied := {"a": q, "b": q + L, "pitch": k, "lyric": word, "extend": any(True for _ in x.iter("extend"))})
                            tied = notes[-1] if "start" in ties else None
                        q += L
                    top = max(top, q)
                q = top
            rows.append(notes)
        pts = sorted(tempo.items()) or [(0.0, 120.0)]
        if pts[0][0] > 0:
            pts.insert(0, (0.0, 120.0))
        at = clock(pts)
        return [[{"start": at(n["a"]), "end": at(n["b"]), "pitch": n["pitch"], "lyric": n["lyric"]} for n in r] for r in rows], [(at(q), b) for q, b in pts]
    d = json.loads(data.decode("utf-8"))
    return [[{"start": n["start"], "end": n["end"], "pitch": n["pitch"], "lyric": n["lyric"] or "", "extend": n["extend"], "ids": n["syllable_ids"]} for n in v["notes"]] for v in d["voices"]], [(t["time"], t["bpm"]) for t in d["tempo"]]


EXTENDS = {"", "-", "+~", "+", "ー"}


def compare(want: dict, got: list[list[dict]], tempo: list[tuple[float, float]], fmt: str, blank=()) -> dict:
    """정답과 견준 값. 글자는 음절의 첫 음표만, 연장은 나머지 음표에서 본다. blank: 그 프로그램이 빈 가사 대신 적는 글자."""
    W = [n for v in want["voices"] for n in v["notes"]]
    G = [n for v in got for n in v]
    out = {"성부": f"{len(got)}/{len(want['voices'])}", "음표": f"{len(G)}/{len(W)}"}
    if [len(v["notes"]) for v in want["voices"]] != [len(v) for v in got]:
        return {**out, "맞음": False}
    shift = sorted(g["start"] - w["start"] for g, w in zip(G, W))[len(G) // 2]
    err = [1000 * abs(g[k] - w[k] - shift) for g, w in zip(G, W) for k in ("start", "end")]
    text = ok = ext = more = rest = rests = 0
    for v, g in zip(want["voices"], got):
        for i, (w, n) in enumerate(zip(v["notes"], g)):
            if w["extend"]:
                more += 1
                ext += n["lyric"] in EXTENDS or n["lyric"] in blank
            else:
                text += 1
                src, rd = w["text"], v["read"][w["syllable"]]
                ok += n["lyric"] == src if want["sing_as"] == "text" or fmt == "json" else _sung(n["lyric"], src, rd)
            if i and w["start"] - v["notes"][i - 1]["end"] > 0.05:
                rests += 1
                rest += n["start"] - g[i - 1]["end"] > 0.02
    pts, near = [(t, b) for t, b in want["tempo"]], 0.081 if fmt == "musicxml" else 0.005  # 악보는 16분음표 격자다 (93BPM에서 반 칸이 81ms)
    seen = [any(abs(b2 - b) < 0.02 and (i == 0 or abs(t2 - shift - (t - want["offset"])) < near) for t2, b2 in tempo) for i, (t, b) in enumerate(pts)]
    return {**out, "음높이": f"{sum(g['pitch'] == w['pitch'] for g, w in zip(G, W))}/{len(W)}", "글자": f"{ok}/{text}", "연장": f"{ext}/{more}", "쉼": f"{rest}/{rests}",
            "템포": f"{sum(seen)}/{len(pts)}", "시각 최대(ms)": round(max(err), 2), "시각 평균(ms)": round(sum(err) / len(err), 2)}


def _sung(lyric: str, src: str, rd: str) -> bool:
    """'발음대로'에서 받아들일 글자: 앱이 만든 발음(가나는 히라가나로), 영어는 단어나 '+' 또는 조각."""
    kana = lambda s: "".join(chr(ord(c) - 0x60) if 0x30A1 <= ord(c) <= 0x30F6 else c for c in s)  # noqa: E731
    if re.fullmatch("[A-Za-z']+", src):
        return lyric == "+" or bool(re.fullmatch("[A-Za-z']+", lyric)) and src.lower() in lyric.lower()
    return lyric in (src, rd, kana(rd)) or src == "ー" and len(lyric) == 1


def table(rows: list[dict]) -> str:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    return "\n".join(["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys), *("| " + " | ".join(str(r.get(k, "")) for k in keys) + " |" for r in rows)])


def total(rows: list[dict]) -> list[dict]:
    """형식마다 한 줄로 모은다. 분수는 더하고 시각은 가장 큰 값을 적는다."""
    out = {}
    for r in rows:
        o = out.setdefault((r["형식"], r["템포 종류"], r["가사"]), {"형식": r["형식"], "템포 종류": r["템포 종류"], "가사": r["가사"], "파일": 0})
        o["파일"] += 1
        for k, x in r.items():
            if isinstance(x, str) and re.fullmatch(r"\d+/\d+", x):
                a, b = map(int, x.split("/"))
                c, d = map(int, o.get(k, "0/0").split("/"))
                o[k] = f"{a + c}/{b + d}"
            elif isinstance(x, float):
                o[k] = max(o.get(k, 0.0), x)
    return list(out.values())


def _rows(folder: Path, reader, fmts, blank=()) -> list[dict]:
    want, rows = json.loads((folder / "expected.json").read_text(encoding="utf-8")), []
    for stem, w in want.items():
        for fmt in fmts:
            for name in w["files"][fmt]:
                got = reader(fmt, name)
                kind = {"형식": fmt, "템포 종류": stem.split("_")[1], "가사": stem.split("_")[2]}
                rows.append({**kind, **(compare(w, *got, fmt, blank) if got is not None else {"맞음": False})})
    return rows


def check(folder: Path, out: Path | None) -> int:
    want = json.loads((folder / "expected.json").read_text(encoding="utf-8"))
    rows = _rows(folder, lambda fmt, name: read(fmt, (folder / name).read_bytes()), (*NOTE_FORMATS, "json"))
    text = "## 음표가 있는 형식\n\n" + table(total(rows))
    syl = {"글자": [0, 0], "읽기": [0, 0], "연결": [0, 0], "시각 최대(ms)": 0.0}
    note = {"음표": [0, 0], "글자": [0, 0], "연장": [0, 0], "시각 최대(ms)": 0.0}
    lrc = {"줄의 글자": [0, 0], "음절 시각": [0, 0], "시각 최대(ms)": 0.0}
    for w in want.values():
        tables = {n.rsplit(".", 2)[-2]: list(csv.DictReader(io.StringIO((folder / n).read_text(encoding="utf-8-sig")))) for n in w["files"]["csv"]}
        S = next(t for t in tables.values() if t and "pronunciation" in t[0])
        N = next(t for t in tables.values() if t and "pitch_midi" in t[0])
        for v in w["voices"]:
            heads = [n for n in v["notes"] if not n["extend"]]
            got = [r for r in S if r["voice"] == v["name"]]
            syl["글자"][0] += sum(r["text"] == h["text"] for r, h in zip(got, heads)); syl["글자"][1] += len(heads)
            syl["읽기"][0] += sum(r["pronunciation"] == x for r, x in zip(got, v["read"])); syl["읽기"][1] += len(heads)
            many = [sum(n["syllable"] == i for n in v["notes"]) for i in range(len(heads))]
            syl["연결"][0] += sum(len(r["note_ids"].split()) == m for r, m in zip(got, many)); syl["연결"][1] += len(heads)
            syl["시각 최대(ms)"] = max(syl["시각 최대(ms)"], *(1000 * abs(float(r["start_s"]) - h["start"]) for r, h in zip(got, heads)))
            got = sorted((r for r in N if r["voice"] == v["name"]), key=lambda r: float(r["start_s"]))
            note["음표"][0] += len(got); note["음표"][1] += len(v["notes"])
            for r, n in zip(got, v["notes"]):
                k = "연장" if n["extend"] else "글자"
                note[k][1] += 1
                note[k][0] += r["extend"] == "1" if n["extend"] else r["lyric"] == n["text"]
                note["시각 최대(ms)"] = max(note["시각 최대(ms)"], 1000 * abs(float(r["start_s"]) - n["start"]), 1000 * abs(float(r["end_s"]) - n["end"]))
        for v in w["voices"]:
            raw = (folder / next(n for n in w["files"]["lrc"] if v["name"].replace(" ", "") in n)).read_text(encoding="utf-8-sig")
            body = [x for x in raw.splitlines() if re.match(r"\[\d+:\d+\.\d+\]", x)]
            words = re.sub(r"<[^>]*>|\[[^\]]*\]", "", "".join(body))
            lrc["줄의 글자"][1] += 1
            lrc["줄의 글자"][0] += "".join(words.split()) == "".join(v["text"].split())
            heads = [n for n in v["notes"] if not n["extend"]]
            marks = [int(a) * 60 + float(b) for a, b in re.findall(r"<(\d+):(\d+\.\d+)>", "".join(body))]
            lrc["음절 시각"][1] += len(heads)
            near = [min((abs(m - h["start"]) for m in marks), default=9.0) for h in heads]
            lrc["음절 시각"][0] += sum(x <= 0.011 for x in near)
            lrc["시각 최대(ms)"] = max(lrc["시각 최대(ms)"], 1000 * max(near))
    show = lambda d: {k: f"{x[0]}/{x[1]}" if isinstance(x, list) else round(x, 2) for k, x in d.items()}  # noqa: E731
    text += "\n\n## 표와 가사 파일\n\n" + "\n\n".join(f"{n}\n\n{table([show(d)])}" for n, d in (("CSV 음절표", syl), ("CSV 음표표", note), ("LRC (글자마다 시각)", lrc)))
    print(text)
    if out:
        out.write_text(text + "\n", encoding="utf-8")
    return 0


def openutau(folder: Path, result: Path, out: Path | None) -> int:
    seen = json.loads(result.read_text(encoding="utf-8"))

    def reader(fmt, name):
        d = seen.get(name)
        if d is None or "error" in d:
            print(name, (d or {}).get("error", "읽은 결과가 없습니다"))
            return None
        tempo = [(t["position"] / 480, t["bpm"]) for t in d["tempos"]]
        at = clock(tempo)
        return [[{"start": at(n["on"] / 480), "end": at((n["on"] + n["duration"]) / 480), "pitch": n["tone"], "lyric": n["lyric"]} for n in p["notes"]] for p in d["parts"]], [(at(q), b) for q, b in tempo]

    text = table(total(_rows(folder, reader, NOTE_FORMATS, blank=("a",))))
    print(text)
    if out:
        out.write_text(text + "\n", encoding="utf-8")
    return 0


def musescore(folder: Path, again: Path, out: Path | None) -> int:
    def reader(fmt, name):
        f = again / (name + ".musicxml")
        return read("musicxml", f.read_bytes()) if f.exists() else None

    text = table(total(_rows(folder, reader, ("musicxml", "midi"))))
    print(text)
    if out:
        out.write_text(text + "\n", encoding="utf-8")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("make", "check", "openutau", "musescore"))
    ap.add_argument("folder", type=Path)
    ap.add_argument("other", type=Path, nargs="?")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.cmd == "make":
        make(a.folder)
        return 0
    if a.cmd == "check":
        return check(a.folder, a.out)
    return (openutau if a.cmd == "openutau" else musescore)(a.folder, a.other, a.out)


if __name__ == "__main__":
    raise SystemExit(main())
