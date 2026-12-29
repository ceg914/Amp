"""MusicXML의 짧은 쉼과 마디 중간의 템포 변화 (T127, v0.8.5).

내보내기에서 잃는 것(16분음표 격자)과 받는 쪽에서 달라지는 것(템포 변화를 마디 처음으로 당겨 읽기)을 따로 재현하고,
'실제 시각 우선'이 둘 다 막는지 본다. 읽는 코드는 앱의 것을 쓰지 않는다. OpenUtau의 읽기 코드로 확인한 값은 docs/eval_v085/scores.md에 있다."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

import pytest

from amp.core.model import AnalysisResult, Note, Project, Score
from amp.core.tempo import TempoMap, TempoPoint
from amp.export import formats as F
from amp.export import presets as P
from amp.export.common import ExportOptions

REST = 0.12
TEMPO = TempoMap((TempoPoint(0.2, 120.0), TempoPoint(12.45, 70.0), TempoPoint(17.6, 141.5)))  # 두 변화 모두 마디 중간. 70BPM에서 격자 한 칸은 214ms다


def made(notes, tempo) -> Project:
    an = AnalysisResult(duration=notes[-1].end + 1, tempo=tempo, notes=tuple(notes), created_at="2026-01-01")
    return Project(analysis=an, score=Score.from_analysis(an))


def project(tempo=TEMPO):
    t, notes = 10.5, []
    for i in range(24):  # 격자에 맞지 않는 길이, 세 음표마다 0.12초 쉼
        L = (0.31, 0.47, 0.263, 0.618)[i % 4]
        notes.append(Note(f"n{i}", round(t, 4), round(t + L, 4), 60 + i % 5))
        t = notes[-1].end + (REST if i % 3 == 2 else 0.0)
    return made(notes, tempo), notes


def read(data: bytes, bar_start_tempo: bool = False):
    """(음표 [(시작, 끝, 높이)], 마디 수). bar_start_tempo: 마디 중간의 템포를 마디 처음부터 적용하는 프로그램처럼 읽는다."""
    root = ET.fromstring(re.sub(rb"<!DOCTYPE[^>]*>", b"", data))
    q, div, tempo, notes, tied = 0.0, 1, {}, [], False
    bars = list(root.iter("measure"))
    for bar in bars:
        top = q
        for x in bar:
            if x.tag == "attributes":
                div = int(x.findtext("divisions"))
            elif x.tag == "direction" and x.find("sound") is not None:
                tempo[top if bar_start_tempo else q] = float(x.find("sound").get("tempo"))
            elif x.tag == "note":
                L = float(x.findtext("duration")) / div
                assert x.findtext("type") and L > 0
                if (p := x.find("pitch")) is not None:
                    k = 12 * (int(p.findtext("octave")) + 1) + dict(zip("CDEFGAB", (0, 2, 4, 5, 7, 9, 11)))[p.findtext("step")] + int(p.findtext("alter") or 0)
                    ties = {t.get("type") for t in x.iter("tie")}
                    if "stop" in ties:
                        assert tied
                        notes[-1][1] = q + L
                    else:
                        notes.append([q, q + L, k])
                    tied = "start" in ties
                q += L
    pts = sorted(tempo.items())

    def at(b):
        t = 0.0
        for i, (a, bpm) in enumerate(pts):
            e = pts[i + 1][0] if i + 1 < len(pts) else float("inf")
            if b <= e:
                return t + (b - a) * 60 / bpm
            t += (e - a) * 60 / bpm

    return [(at(a), at(b), k) for a, b, k in notes], len(bars)


def off(got, want) -> float:
    """공통으로 더해진 이동을 뺀 가장 큰 시작 오차(초). 받는 프로그램은 음원의 0초를 모른다."""
    d = [g[0] - w.start for g, w in zip(got, want, strict=True)]
    mid = sorted(d)[len(d) // 2]
    return max(abs(x - mid) for x in d)


def rests(got) -> int:
    return sum(b[0] - a[1] > 0.02 for a, b in zip(got, got[1:]))


def test_t127_short_rests_and_mid_bar_tempo():
    p, want = project()
    n = sum(b.start - a.end > 0.05 for a, b in zip(want, want[1:]))
    bars = F.build_musicxml(p, ExportOptions()).data
    clock = F.build_musicxml(p, ExportOptions(score_time="clock")).data
    # 기본 악보: 내보내기에서 쉼을 잃고(격자), 읽는 쪽이 템포를 마디 처음으로 당기면 시각도 밀린다. 알려진 한계다
    assert rests(read(bars)[0]) < n and off(read(bars)[0], want) < 60 / 70 / 8 + 0.01  # 반 칸
    assert off(read(bars, bar_start_tempo=True)[0], want) > 0.3
    # 실제 시각 우선: 어느 쪽으로 읽어도 같고 쉼이 모두 남는다
    for early in (False, True):
        got = read(clock, early)[0]
        assert rests(got) == n and off(got, want) < 0.02, early
        assert [x[2] for x in got] == [x.pitch for x in want]
    assert clock.count(b"<sound tempo=") == 1 and bars.count(b"<sound tempo=") == 3


def test_t127_default_is_the_old_score():
    p, _want = project()
    a, b = F.build_musicxml(p, ExportOptions()), F.build_musicxml(p, ExportOptions(score_time="bars"))
    assert a.data == b.data and b"<divisions>4</divisions>" in a.data
    assert P.program_default(P.SINGLE).score_time == "bars" and all("score_time" not in x.values for x in P.builtins(P.SINGLE))
    assert P.values_from_dict({"score_time": "clock"})["score_time"] == "clock" and "score_time" not in P.values_from_dict({"score_time": "x"})


@pytest.mark.parametrize(("bpm", "beats"), [(60.0, 3), (117.345, 4), (240.0, 4)])
def test_t127_clock_on_one_tempo_keeps_the_bars(bpm, beats):
    p, want = project(TempoMap.constant(bpm, 0.3, beats))
    a, b = (F.build_musicxml(p, ExportOptions(score_time=k)) for k in ("bars", "clock"))
    (x, n), (y, m) = read(a.data), read(b.data)
    assert abs(n - m) <= 1 and off(y, want) <= 60 / bpm / 16 + 1e-3 < off(x, want)
    assert any("실제 시각 우선" in line for line in b.report.info) and not any("템포 변화를 적지 않아" in line for line in b.report.info)
    assert max(abs(t[0] - w.start) for t, w in zip(b.tracks[0].notes, want)) <= 60 / bpm / 16 + 0.003  # 앱의 미리보기도 같은 시각


def test_t127_a_note_that_does_not_fit_is_named():
    """64분음표 한 칸에 두 음표가 들어가면 하나가 빠진다는 것을 알린다."""
    notes = [Note("a", 1.0, 1.5, 60), Note("b", 1.004, 1.6, 62)]
    p = made(notes, TempoMap.constant(120.0))
    r = F.build_musicxml(p, ExportOptions(score_time="clock")).report
    assert any("64분음표 격자에서 같은 자리" in w for w in r.warnings)
