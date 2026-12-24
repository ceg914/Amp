"""내보내기 시험용 합성 곡과 화음 구간 (짧은 조각·멜리스마·한 음표 두 음절·고친 음표·연결 안 된 음절이 섞임). 실제 곡 자료가 아니다."""

import re
from dataclasses import replace

import numpy as np

from amp.core.model import AnalysisResult, Note, PitchCurve, Project, Score
from amp.core.tempo import TempoMap, TempoPoint
from amp.engine.harmony import state as ST
from amp.engine.harmony.analysis import AutoVoice, HarmonySettings, NoteInfo, RegionResult
from amp.lyrics import ops
from amp.lyrics.model import LyricsState, NoteLink

SYL = "가나다라마바사아자차카타파하"


def _notes(r, n, t):
    ns = []
    for i in range(n):
        d = float(r.choice([0.05, 0.15, 0.3, 0.6, 0.9]))
        ns.append(Note(f"n{i}", round(t, 3), round(t + d, 3), int(r.integers(55, 75)) if i % 4 or not ns else ns[-1].pitch))
        t += d + float(r.choice([0, 0, 0.06, 0.2, 0.5]))
    return ns, t


def _curve(ns, n, g0=0):
    f = np.full(n, np.nan, np.float32)
    for x in ns:
        a, b = int(x.start * 100) - g0, int(x.end * 100) - g0
        f[a:b] = 440 * 2 ** ((x.pitch - 69 + 0.5 * np.sin(np.arange(b - a) / 100 * 2 * np.pi * 5.6)) / 12)
    return f


def _lyrics(ns, r, prefix):
    text, times, links, sc = [], [], [], [n for n in ns if n.end - n.start > 0.1]
    i = 0
    while i < len(sc) - 1:
        n, kind = sc[i], int(r.integers(0, 5))
        if kind == 0:  # 한 음표에 두 음절
            m = (n.start + n.end) / 2 + 0.02
            text += [SYL[len(text) % 14], SYL[(len(text) + 1) % 14]]
            times += [(n.start, m), (m, n.end)]
            links += [[n.id], [n.id]]
            i += 1
        elif kind == 1:  # 멜리스마
            text.append(SYL[len(text) % 14])
            times.append((n.start, sc[i + 1].end))
            links.append([n.id, sc[i + 1].id])
            i += 2
        else:  # 가끔 연결하지 않은 음절
            text.append(SYL[len(text) % 14])
            times.append((n.start, n.end))
            links.append([n.id] if kind != 4 or i % 3 else [])
            i += 1
    st = ops.apply_text(LyricsState(), " ".join(text))
    old = [s.id for s in st.text.syllables]
    st = ops.set_times(st, dict(zip(old, times)), source="model")
    st = replace(st, alignment=st.alignment.with_links({a: [NoteLink(x, 0.9, "user", True) for x in b] for a, b in zip(old, links)}))
    return st


def song(k, count=50) -> Project:
    r = np.random.default_rng(k)
    ns, t = _notes(r, count, 0.4)
    f = _curve(ns, int(t * 100) + 50)
    tempo = TempoMap((TempoPoint(0.15, 103.0), TempoPoint(8.2, 131.5)), beats_per_bar=3 if k == 2 else 4)
    an = AnalysisResult(duration=t + 1, tempo=tempo, notes=tuple(ns), created_at="2026-01-01",
                        pitch_curve=PitchCurve(0.0, 100.0, f, np.where(np.isfinite(f), 0.9, 0)))
    p = Project(analysis=an, score=Score.from_analysis(an))
    for i in (3, 11, 24):  # 사용자가 고친 음표
        if i < count:
            n = p.score.get(f"n{i}")
            p.score.replace_notes([n.id], [replace(n, end=round(n.end + 0.013, 3))])
    p.score.replace_notes([], [Note("u1", ns[-1].end + 0.1, ns[-1].end + 0.5, 66)])
    p.lyrics = _lyrics(list(p.score.notes()), r, "s")
    return p


def region(k, voices=3):
    """(구간, 템포, 곡 길이)"""
    r = np.random.default_rng(100 + k)
    g0, rows, end = 1000, [], 0
    for j in range(voices):
        ns, t = _notes(r, 14, 10.2 + 0.1 * j)
        rows.append([replace(n, id=f"v{j}{n.id}", pitch=n.pitch + 5 - 5 * j) for n in ns])
        end = max(end, t)
    size = int(end * 100) - g0 + 60
    out = []
    for j, ns in enumerate(rows):
        f = _curve(ns, size, g0)
        out.append(AutoVoice(f"a{j}", f"Voice {j + 1:02d}", f, np.where(np.isfinite(f), 0.7, 0).astype(np.float32), np.zeros(size, np.uint8),
                             tuple(ns), {n.id: NoteInfo(0.7, ()) for n in ns}))
    res = RegionResult("r1", 10.0, 10 + size / 100, g0, tuple(out), (), HarmonySettings(), {"model": {"id": "harmonic_v2", "name": "t", "version": "1"}})
    reg = ST.region_from_result("region_001", res)
    v = list(reg.voices)
    v[0] = replace(v[0], notes=tuple(replace(n, end=n.end + 0.013) if i == 2 else n for i, n in enumerate(v[0].notes)))
    v = [replace(x, lyrics=_lyrics(list(x.notes), r, f"v{i}")) if i < 2 else x for i, x in enumerate(v)]
    return replace(reg, voices=tuple(v)), TempoMap((TempoPoint(0.15, 103.0), TempoPoint(12.2, 131.5))), 10 + size / 100 + 3


def normalized(data: bytes) -> bytes:
    """날짜·프로그램 판·무작위 음절 id를 지운 내용 (같은 내보내기인지 견주려고)."""
    if data[:4] in (b"MThd", b"RIFF"):
        return data
    t = data.decode("utf-8-sig", "replace")
    t = re.sub(r'"(created|app_version)": "[^"]*"', r'"\1": ""', t)
    t = re.sub(r"<encoding-date>[^<]*", "<encoding-date>", t)
    ids: dict[str, str] = {}
    return re.sub(r"(?<![0-9a-f])[0-9a-f]{16}(?![0-9a-f])", lambda m: ids.setdefault(m[0], f"id{len(ids)}"), t).encode()
