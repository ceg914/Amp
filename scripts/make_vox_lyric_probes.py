"""VOX Factory가 MIDI·UFData의 가사를 어느 경로로 읽는지 가리는 작은 시험 파일을 만든다.

사용법
    python scripts/make_vox_lyric_probes.py <출력 폴더>

모든 파일은 같은 8음(C4 D4 E4 F4 G4 A4 B4 C5, 4분음표, 빈틈 0, 120 BPM, 4/4)이고
첫 음은 마디 2의 1박(틱 1920)이다. 가사를 싣는 방법만 다르다.
한글 가사는 '가 나 다 마 바 사 자 차'다. 'la'와 헷갈리지 않게 '라'는 넣지 않았다.
P1~P8은 2차 시험(가사 경로), P9~P12는 3차 시험(UFData의 이어 부르는 음표 표기, 피치 곡선)이다.
P13~P15는 5차 시험(피치 곡선을 따라 부르는지)으로, 2마디짜리 '아' 한 음(C4)에 피치 곡선만 다르게 넣었다.
절차와 판정: docs/VOX_FACTORY_LYRICS_PROBE_SPEC.md, docs/VOX_FACTORY_UFDATA_SPEC.md, docs/VOX_FACTORY_PITCH_SPEC.md
"""

from __future__ import annotations

import json
import os
import sys

import mido

TPB = 480
FIRST = 4 * TPB  # 마디 2의 1박
PITCHES = [60, 62, 64, 65, 67, 69, 71, 72]
KO = ["가", "나", "다", "마", "바", "사", "자", "차"]
EN = ["sun", "moon", "star", "sky", "rain", "snow", "wind", "fire"]


def _raw(text: str, enc: str) -> str:
    """mido는 메타 텍스트를 latin-1로 쓴다: 고른 인코딩의 바이트를 그대로 넣는다."""
    return text.encode(enc).decode("latin-1")


def _midi(path: str, *, lyrics=None, enc="utf-8", kind="lyrics", track_name="Vocal", type0=False) -> None:
    mid = mido.MidiFile(type=0 if type0 else 1, ticks_per_beat=TPB)
    head = [mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120)),
            mido.MetaMessage("time_signature", numerator=4, denominator=4)]
    body = [mido.MetaMessage("track_name", name=_raw(track_name, enc)), mido.Message("program_change", program=0)]
    for i, p in enumerate(PITCHES):
        if lyrics:
            body.append(mido.MetaMessage(kind, text=_raw(lyrics[i], enc)))
        body.append(mido.Message("note_on", note=p, velocity=90))
        body.append(mido.Message("note_off", note=p, velocity=0, time=TPB))
    body[2] = body[2].copy(time=FIRST)  # 첫 음(또는 그 가사)까지 1마디
    if type0:
        mid.tracks.append(mido.MidiTrack(head + body))
    else:
        mid.tracks += [mido.MidiTrack(head), mido.MidiTrack(body)]
    mid.save(path)


def _ufdata(path: str, lyrics=KO, pitch=None, notes=None) -> None:
    if notes is None:
        notes = [{"key": p, "tickOn": FIRST + i * TPB, "tickOff": FIRST + (i + 1) * TPB, "lyric": lyrics[i],
                  "phoneme": None} for i, p in enumerate(PITCHES)]
    name = os.path.splitext(os.path.basename(path))[0]
    doc = {"formatVersion": 1, "project": {
        "name": name, "tracks": [{"name": "Vocal", "notes": notes, "pitch": pitch}],
        "timeSignatures": [{"measurePosition": 0, "numerator": 4, "denominator": 4}],
        "tempos": [{"tickPosition": 0, "bpm": 120.0}], "measurePrefix": 0}}
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)


def _pitch_curve() -> dict:
    """절대 반음 곡선(SONATLAS UFData와 같은 꼴). 1번 음은 반음 아래에서 끌어 올리고, 5~8번 음은 ±0.8반음 비브라토."""
    ticks: list[int] = []
    values: list[float | None] = []
    for i, p in enumerate(PITCHES):
        on = FIRST + i * TPB
        if i == 0:
            pts = [(on, p - 1.0), (on + 60, p - 0.5), (on + 120, float(p))]
        elif i >= 4:
            pts = [(on + k * 30, p + (0.8, 0.0, -0.8, 0.0)[k % 4]) for k in range(16)]
        else:
            pts = [(on, float(p))]
        for t, v in pts:
            ticks.append(t)
            values.append(round(v, 2))
    ticks.append(FIRST + len(PITCHES) * TPB)
    values.append(None)  # 마지막 음 뒤는 무성
    return {"ticks": ticks, "values": values, "isAbsolute": True}


LONG = [{"key": 60, "tickOn": FIRST, "tickOff": FIRST + 8 * TPB, "lyric": "아", "phoneme": None}]  # 2마디 C4
MELODY = [0, 4, 7, 12]  # 2박마다 C4 E4 G4 C5 (음표 높이 기준 반음)


def _melody_curve(absolute: bool) -> dict:
    """음표는 C4 하나인데 피치 곡선만 도-미-솔-도로 올라간다. 곡선을 따르면 멜로디, 무시하면 C4 한 음으로 들린다."""
    ticks = [FIRST + k * 2 * TPB for k in range(len(MELODY))] + [FIRST + 8 * TPB]
    base = 60.0 if absolute else 0.0
    return {"ticks": ticks, "values": [base + v for v in MELODY] + [None], "isAbsolute": absolute}


def _ext(mark: str) -> list[str]:
    """가 ~ 나 ~ 다 마 ~ 바: 2·4·7번 음은 앞 음절을 다른 높이로 이어 부르는 음표(멜리스마)."""
    return ["가", mark, "나", mark, "다", "마", mark, "바"]


PROBES = [
    ("P1_lyrics_utf8.mid", "lyrics 메타, UTF-8 (지금 SONATLAS 기본)", {"lyrics": KO}),
    ("P2_lyrics_cp949.mid", "lyrics 메타, CP949", {"lyrics": KO, "enc": "cp949"}),
    ("P3_lyrics_english.mid", "lyrics 메타, 영어 (인코딩 문제 없음)", {"lyrics": EN}),
    ("P4_text_utf8.mid", "text 메타(FF 01), UTF-8", {"lyrics": KO, "kind": "text"}),
    ("P5_trackname_utf8.mid", "가사 이벤트 없음, 트랙 이름 = '가나다마바사자차' UTF-8 (VOX 내보내기 방식)",
     {"track_name": "".join(KO)}),
    ("P6_trackname_cp949.mid", "가사 이벤트 없음, 트랙 이름 = '가나다마바사자차' CP949",
     {"track_name": "".join(KO), "enc": "cp949"}),
    ("P7_type0_lyrics_utf8.mid", "type 0(트랙 1개), lyrics 메타 UTF-8", {"lyrics": KO, "type0": True}),
]

# 3차: UFData에서 이어 부르는 음표 표기와 피치 곡선
UF_PROBES = [
    ("P8_ufdata.ufdata", "UFData(JSON, UTF-8), 음표마다 lyric", {}),
    ("P9_ufdata_ext_dash.ufdata", "UFData, 이어 부르는 음표 3개 가사 '-' (SONATLAS UFData 기본)", {"lyrics": _ext("-")}),
    ("P10_ufdata_ext_plus.ufdata", "UFData, 이어 부르는 음표 3개 가사 '+'", {"lyrics": _ext("+")}),
    ("P11_ufdata_ext_empty.ufdata", "UFData, 이어 부르는 음표 3개 가사 빈칸", {"lyrics": _ext("")}),
    ("P12_ufdata_pitch.ufdata", "UFData, P8 + 피치 곡선(1번 음 끌어올림, 5~8번 음 비브라토)", {"pitch": _pitch_curve()}),
    # 5차: 피치 곡선을 따라 부르는지 (생성해서 들어 봐야 가릴 수 있다)
    ("P13_pitch_abs_melody.ufdata", "UFData, '아' C4 2마디 + 절대 피치 곡선 C4→E4→G4→C5 (SONATLAS 방식)",
     {"notes": LONG, "pitch": _melody_curve(True)}),
    ("P14_pitch_rel_melody.ufdata", "UFData, '아' C4 2마디 + 상대 피치 곡선 0→4→7→12반음",
     {"notes": LONG, "pitch": _melody_curve(False)}),
    ("P15_pitch_none.ufdata", "UFData, '아' C4 2마디, 피치 곡선 없음 (대조군)", {"notes": LONG}),
]


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("사용법: python scripts/make_vox_lyric_probes.py <출력 폴더>")
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    for name, desc, kw in PROBES:
        _midi(os.path.join(out, name), **kw)
        print(f"{name:<26} {desc}")
    for name, desc, kw in UF_PROBES:
        _ufdata(os.path.join(out, name), **kw)
        print(f"{name:<26} {desc}")


if __name__ == "__main__":
    main()
