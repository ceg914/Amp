"""v0.8.5 합성 자료. 만드는 방법은 v0.7.6·v0.8.0과 같고 문장, 목소리, 씨앗이 다르다. 사람이 부른 노래가 아니다.

지난 자료(eval_v076, eval_v080)와 문장이 겹치지 않는다. dev와 seal끼리도 겹치지 않는다. ``check()`` 가 확인한다.
이번에 더한 것: 같은 가사를 다른 음으로 되풀이하는 30~45초 독창(일본어·한국어), 30초 경계를 지나는 긴 멜리스마, 언어가 다른 두 성부.
seal은 v0.8.5의 코드를 고정한 뒤에만 만든다."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("cases8", HERE.parent / "eval_v080" / "cases8.py")
C8 = sys.modules.get("cases8") or importlib.util.module_from_spec(_spec)
if "cases8" not in sys.modules:
    sys.modules["cases8"] = C8
    _spec.loader.exec_module(C8)
OLD = C8.OLD

SR, Voice, Sound, K, J, E = OLD.SR, OLD.Voice, OLD.Sound, OLD.K, OLD.J, OLD.E
SEED = {"dev": 850_100, "seal": 8_500_900}
SINGER = {"dev": ("+f1", "+m2"), "seal": ("+f5", "+m6")}

LINES = {
    "dev": {
        "ko": [K("새벽 버스에 기대어 간다", "새 벽 뻐 스 에 기 대 어 간 다"), K("접어 둔 우산을 펼치면", "저 버 둔 우 사 늘 펼 치 면"), K("빨간 신호등이 깜빡인다", "빨 간 신 호 등 이 깜 빠 긴 다"), K("늦은 밤 라디오 소리", "느 즌 밤 라 디 오 소 리"),
               K("손끝에 남은 온기를", "손 끄 테 나 믄 온 기 를"), K("첫눈처럼 다가온 너", "천 눈 처 럼 다 가 온 너"), K("영상 편집 도와주신 분", "영 상 편 집 또 와 주 신 분")],
        "ja": [J("川の流れに耳をすます", "川/かわ の 流/なが れ に 耳/みみ を す ま す"), J("白い息が空にとける", "白/しろ い 息/いき が 空/そら に と け る"), J("二人の影が重なって", "二/ふた 人/り の 影/かげ が 重/かさ なっ て"),
               J("忘れたくない夏がある", "忘/わす れ た く な い 夏/なつ が あ る"), J("鍵をかけずに出かけた", "鍵/かぎ を か け ず に 出/で か け た")],
        "en": [E("The kettle sings above the stove"), E("Nobody knows the name of the town"), E("I keep a letter under the clock"), E("Snow is falling over the bridge")],
    },
    "seal": {
        "ko": [K("창고 문을 열어 둔 채로", "창 고 무 늘 여 러 둔 채 로"), K("파란 대문 앞에 서 있다", "파 란 대 문 아 페 서 읻 따"), K("녹슨 자전거를 고친다", "녹 쓴 자 전 거 를 고 친 다"), K("앞집 아이가 손을 흔든다", "압 찝 아 이 가 소 늘 흔 든 다"),
               K("산 너머 구름이 걸리고", "산 너 머 구 르 미 걸 리 고"), K("물잔에 달을 띄워 본다", "물 짜 네 다 를 띄 워 본 다"), K("잃어버린 단추 하나", "이 러 버 린 단 추 하 나"), K("막차가 떠난 뒤의 역", "막 차 가 떠 난 뒤 에 역"),
               K("고마웠어 나의 계절", "고 마 워 써 나 에 계 절"), K("다음 이야기에서 만나요", "다 음 이 야 기 에 서 만 나 요")],
        "ja": [J("屋根の上で猫が鳴いた", "屋/や 根/ね の 上/うえ で 猫/ねこ が 鳴/な い た"), J("春を待つ種のように", "春/はる を 待/ま つ 種/たね の よ う に"), J("傘を忘れて走り出す", "傘/かさ を 忘/わす れ て 走/はし り 出/だ す"),
               J("古い写真を燃やした", "古/ふる い 写/しゃ 真/しん を 燃/も や し た"), J("灯りを消して話そうか", "灯/あか り を 消/け し て 話/はな そ う か"), J("船が港を離れてく", "船/ふね が 港/みなと を 離/はな れ て く"),
               J("右手に残るぬくもりを", "右/みぎ 手/て に 残/のこ る ぬ く も り を"), J("また次の動画で会おう", "ま た 次/つぎ の 動/どう 画/が で 会/あ お う")],
        "en": [E("The baker opens up the shutters"), E("My father hums an older melody"), E("Leave the ladder by the apple tree"), E("Twenty candles on a silver plate"), E("The harbor lights are burning low"), E("Please subscribe and see you soon")],
    },
}

# 첫 성부의 줄. 둘째: cases8의 것(줄 = 다른 가사, same, unison, canon, part, hum, ah, breath, None).
# 첫 성부가 ("turns", 언어, 줄들)이면 같은 가사를 줄마다 다른 높이로 부르는 독창이다. ("melisma", …)는 줄의 가운데 음절 하나를 3초쯤 끈다
SCENES = {
    "dev": [("일본어 되풀이 독창", ("turns", "ja", (0, 1, 0, 1, 2, 0, 1)), None), ("한국어 되풀이 독창", ("turns", "ko", (0, 1, 0, 1, 2, 0, 1)), None), ("일본어 긴 멜리스마", ("melisma", "ja", (2, 3, 4, 2, 3, 4)), None),
            ("한국어 다른 가사", [("ko", (0, 1, 2))], [("ko", (3, 4, 5))]), ("일본어 다른 가사", [("ja", (0, 1))], [("ja", (3, 4))]), ("영어 다른 가사", [("en", (0, 1))], [("en", (2, 3))]), ("한국어와 일본어를 따로", [("ko", (3, 4))], [("ja", (2, 0))]),
            ("한국어 유니즌", [("ko", (4, 5, 1))], "unison"), ("일본어 같은 가사", [("ja", (1, 3))], "same"), ("영어 돌림노래", [("en", (2, 3))], "canon"), ("한국어 한 줄만 부르는 성부", [("ko", (0, 5, 2, 1))], "part"), ("자막 같은 가사와 허밍", [("ko", (5, 6, 0))], "hum")],
    "seal": [("일본어 되풀이 독창 1", ("turns", "ja", (0, 1, 0, 1, 2, 0, 1, 0)), None), ("일본어 되풀이 독창 2", ("turns", "ja", (5, 5, 6, 5, 5, 6, 5)), None), ("한국어 되풀이 독창", ("turns", "ko", (0, 1, 0, 1, 2, 0, 1)), None), ("일본어 긴 멜리스마", ("melisma", "ja", (3, 4, 5, 6, 3, 4)), None),
             ("한국어 다른 가사 1", [("ko", (0, 1, 2))], [("ko", (3, 4, 5))]), ("한국어 다른 가사 2", [("ko", (6, 7))], [("ko", (8, 0))]), ("일본어 다른 가사 1", [("ja", (0, 1))], [("ja", (2, 3))]), ("일본어 다른 가사 2", [("ja", (4, 5))], [("ja", (6, 0))]), ("영어 다른 가사", [("en", (0, 1))], [("en", (2, 3))]),
             ("영어와 한국어를 따로", [("en", (4, 1))], [("ko", (5, 6))]), ("일본어 유니즌", [("ja", (2, 5, 6))], "unison"), ("한국어 같은 가사", [("ko", (3, 6, 7, 8))], "same"), ("영어 같은 가사", [("en", (3, 4, 1))], "same"), ("한국어 돌림노래", [("ko", (4, 7))], "canon"),
             ("일본어 한 줄만 부르는 성부", [("ja", (0, 6, 2, 4))], "part"), ("자막 같은 가사와 모음 코러스", [("ko", (9, 1)), ("ja", (7,)), ("en", (5,))], "ah")],
}
KIND = {"turns", "melisma"}


def join(parts: list, gap: float = 0.0):
    """따로 부른 줄들을 차례로 이은 성부."""
    out, t, waves = Voice(), 0.0, []
    for v in parts:
        n = len(out.lines)
        out.lines += [(a, b, x + t, y + t) for a, b, x, y in v.lines]
        out.sounds += [Sound(s.text, s.line + n, s.start + t, s.end + t, s.voiced_start + t, s.voiced_end + t, [(x + t, y + t, m) for x, y, m in s.midi]) for s in v.sounds]
        out.empty += [(w, x + t, y + t) for w, x, y in v.empty]
        waves.append((t, v.wave))
        t += len(v.wave) / SR + gap
    out.wave = OLD._lay(waves, t)
    return out


def turns(rows, seed, who):
    """같은 가사가 돌아올 때마다 가락과 높이가 다르다."""
    seen: dict = {}
    parts = []
    for q, r in enumerate(rows):
        n = seen[r[1]] = seen.get(r[1], -1) + 1
        parts.append(OLD.perform([r], 0.25, 55 + (0, 3, -2, 5, 1)[n % 5], np.random.default_rng([*seed, q]), who))
    return join(parts)


def melisma(rows, seed, who):
    """줄마다 가운데 소리 하나를 여섯 음에 걸쳐 약 3초 끈다."""
    parts = []
    for q, r in enumerate(rows):
        v = OLD.perform([r], 0.25, 56, np.random.default_rng([*seed, q]), who, melisma=0.0)
        k = len(v.sounds) // 2
        s = v.sounds[k]
        said = r[2][k][1]
        base = s.midi[0][2]
        notes = [(s.start + 0.5 * i, s.start + 0.5 * (i + 1), base + d) for i, d in enumerate((0, 2, 4, 2, 5, 4))]
        w, va, vb = OLD.sing(said, OLD.VOICES[r[0]] + who, notes, 0.0)
        end = notes[-1][1]
        w = w[: round((end - s.start) * SR)]
        w = w * np.clip(np.arange(len(w))[::-1] / (0.01 * SR), 0, 1)
        more = end - s.end if k + 1 == len(v.sounds) else end - v.sounds[k + 1].start
        cut = round((s.end if k + 1 == len(v.sounds) else v.sounds[k + 1].start) * SR)
        y = np.zeros(len(v.wave) + round(more * SR))
        i = round(s.start * SR)
        y[:i] = v.wave[:i]
        y[i: i + len(w)] += w
        tail = v.wave[cut:]
        y[round(end * SR): round(end * SR) + len(tail)] += tail[: len(y) - round(end * SR)]
        move = lambda x: Sound(x.text, x.line, x.start + more, x.end + more, x.voiced_start + more, x.voiced_end + more, [(a + more, b + more, m) for a, b, m in x.midi])  # noqa: E731
        v.sounds = v.sounds[:k] + [Sound(s.text, 0, s.start, end, s.start + va, min(end, s.start + vb), notes)] + [move(x) for x in v.sounds[k + 1:]]
        lang, text, a, b = v.lines[0]
        v.lines, v.wave = [(lang, text, a, b + more)], y
        parts.append(v)
    return join(parts)


def _pick(split: str, spec) -> list[tuple]:
    return [LINES[split][lang][i] for lang, ids in spec for i in ids]


def scene(split: str, k: int):
    """(성부들, 섞은 소리). 둘째 성부와 울림을 만드는 방법은 cases8과 같다."""
    _name, first, second = SCENES[split][k]
    seed, (hi, lo) = [SEED[split], k], SINGER[split]
    if first[0] in KIND:
        rows = [LINES[split][first[1]][i] for i in first[2]]
        vs = [{"turns": turns, "melisma": melisma}[first[0]](rows, seed, hi if k % 2 == 0 else lo)]
    else:
        mine = _pick(split, first)
        again = lambda **kw: OLD.perform(mine, kw.pop("start", 0.6), kw.pop("root", 50), np.random.default_rng(seed), lo, **kw)  # noqa: E731
        a = OLD.perform(mine, 0.6, 57, np.random.default_rng(seed), hi)
        vs = [a]
        if second == "same":
            vs.append(again())
        elif second == "unison":
            vs.append(again(root=45))
        elif second == "canon":
            vs.append(again(start=0.6 + (a.lines[0][3] - a.lines[0][2]) / 2))
        elif second == "part":
            vs.append(C8._part(again(), (1,)))
        elif second in ("hum", "ah"):
            vs.append(OLD.wordless(second, a, 45, np.random.default_rng([*seed, 1]), lo))
        elif second:
            vs.append(OLD.perform(_pick(split, second), 1.05, 45, np.random.default_rng([*seed, 1]), lo))
    n = max(len(v.wave) for v in vs)
    rng = np.random.default_rng([*seed, 9])
    long = second in ("hum", "unison")
    for v in vs:
        y = OLD.room(np.pad(v.wave, (0, n - len(v.wave))), rng, *((1.2, 0.25) if long else ()))
        v.wave = 0.35 * y / np.abs(y).max()
    return vs, sum(v.wave for v in vs)


def check() -> dict:
    """겹치는 것이 없는지. 겹치면 멈춘다."""
    text = {s: {x[1] for rows in d.values() for x in rows} for s, d in LINES.items()}
    old = {x[1] for L in (OLD.LINES, C8.LINES) for d in L.values() for rows in d.values() for x in rows}
    assert not text["dev"] & text["seal"] and not (text["dev"] | text["seal"]) & old, "문장이 겹칩니다"
    who = {"+f2", "+m3"} | {x for v in C8.SINGER.values() for x in v}
    assert not set(SINGER["dev"]) & set(SINGER["seal"]) and not who & {x for v in SINGER.values() for x in v}, "목소리가 겹칩니다"
    seeds = [*SEED.values(), *OLD.SEED.values(), *C8.SEED.values(), 810_100, 8_100_900]
    assert len(set(seeds)) == len(seeds), "씨앗이 겹칩니다"
    return {"문장": {k: len(v) for k, v in text.items()}, "장면": {k: len(v) for k, v in SCENES.items()}, "목소리": SINGER, "지난 자료의 문장": len(old)}


if __name__ == "__main__":
    print(check())
