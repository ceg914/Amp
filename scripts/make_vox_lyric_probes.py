"""VOX Factory가 MIDI·UFData의 가사를 어느 경로로 읽는지 가리는 작은 시험 파일을 만든다.

사용법
    python scripts/make_vox_lyric_probes.py <출력 폴더>

모든 파일은 같은 8음(C4 D4 E4 F4 G4 A4 B4 C5, 4분음표, 빈틈 0, 120 BPM, 4/4)이고
첫 음은 마디 2의 1박(틱 1920)이다. 가사를 싣는 방법만 다르다.
한글 가사는 '가 나 다 마 바 사 자 차'다. 'la'와 헷갈리지 않게 '라'는 넣지 않았다.
절차와 판정: docs/VOX_FACTORY_LYRICS_PROBE_SPEC.md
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


def _ufdata(path: str) -> None:
    notes = [{"key": p, "tickOn": FIRST + i * TPB, "tickOff": FIRST + (i + 1) * TPB, "lyric": KO[i], "phoneme": None}
             for i, p in enumerate(PITCHES)]
    doc = {"formatVersion": 1, "project": {
        "name": "P8 ufdata", "tracks": [{"name": "Vocal", "notes": notes, "pitch": None}],
        "timeSignatures": [{"measurePosition": 0, "numerator": 4, "denominator": 4}],
        "tempos": [{"tickPosition": 0, "bpm": 120.0}], "measurePrefix": 0}}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)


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


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("사용법: python scripts/make_vox_lyric_probes.py <출력 폴더>")
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    for name, desc, kw in PROBES:
        _midi(os.path.join(out, name), **kw)
        print(f"{name:<26} {desc}")
    _ufdata(os.path.join(out, "P8_ufdata.ufdata"))
    print(f"{'P8_ufdata.ufdata':<26} UFData(JSON, UTF-8), 음표마다 lyric")


if __name__ == "__main__":
    main()
