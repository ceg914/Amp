"""v0.8.0 합성 자료. 만드는 방법은 v0.7.6의 cases.py와 같고 문장, 목소리, 씨앗이 다르다. 사람이 부른 노래가 아니다.

지난 11장면(회귀용)과 문장이 겹치지 않는다. 목소리도 지난 판(+f2, +m3)을 쓰지 않고 dev와 final끼리도 다르다. ``check()`` 가 이것을 확인한다.
성부가 다른 가사를 부르는 장면을 많이 넣었다: 크게 어긋난 정렬이 여기서 나온다."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("cases_v076", Path(__file__).resolve().parents[1] / "eval_v076" / "cases.py")
OLD = importlib.util.module_from_spec(_spec)
sys.modules["cases_v076"] = OLD
_spec.loader.exec_module(OLD)

SR, Voice, Sound, K, J, E = OLD.SR, OLD.Voice, OLD.Sound, OLD.K, OLD.J, OLD.E
SEED = {"dev": 800_100, "final": 8_000_900}
SINGER = {"dev": ("+f3", "+m5"), "final": ("+f4", "+m7")}

LINES = {
    "dev": {
        "ko": [K("버스가 떠난 정류장", "버 스 가 떠 난 정 뉴 장"), K("식은 커피를 마신다", "시 근 커 피 를 마 신 다"), K("네가 웃던 그 골목길", "네 가 욷 떤 그 골 목 낄"), K("낡은 의자에 앉아서", "날 근 의 자 에 안 자 서"),
               K("편지를 다시 접는다", "편 지 를 다 시 점 는 다"), K("달빛이 물에 번진다", "달 삐 치 무 레 번 진 다"), K("구독과 좋아요", "구 독 꽈 조 아 요")],
        "ja": [J("星が一つ流れた", "星/ほし が 一つ/ひとつ 流/なが れ た"), J("冷たい風が吹いている", "冷/つめ た い 風/かぜ が 吹/ふ い て い る"), J("手紙をそっと開いた", "手紙/てがみ を そっ と 開/ひら い た"),
               J("海の底で眠りたい", "海/うみ の 底/そこ で 眠/ねむ り た い"), J("赤い靴を履いて行く", "赤/あか い 靴/くつ を 履/は い て 行/い く")],
        "en": [E("The morning train is running late"), E("We leave our shadows on the wall"), E("A paper bird is in my hand"), E("Keep the candle near the door")],
    },
    "final": {
        "ko": [K("하늘이 천천히 밝아 온다", "하 느 리 천 천 히 발 가 온 다"), K("젖은 신발을 말리면서", "저 즌 신 바 를 말 리 면 서"), K("그날의 약속을 떠올린다", "그 나 레 약 쏘 글 떠 올 린 다"), K("별빛 아래 걷는 사람", "별 삐 다 래 건 는 사 람"),
               K("빈 방에 불을 켜 두고", "빈 방 에 부 를 켜 두 고"), K("꽃밭을 지나 언덕까지", "꼳 빠 틀 지 나 언 덕 까 지"), K("낮은 목소리로 부른다", "나 즌 목 쏘 리 로 부 른 다"), K("겨울이 끝나는 소리", "겨 우 리 끈 나 는 소 리"),
               K("천 원짜리 꿈을 샀다", "천 원 짜 리 꾸 믈 삳 따"), K("정말 감사합니다", "정 말 감 사 함 니 다")],
        "ja": [J("桜の花が落ちてゆく", "桜/さくら の 花/はな が 落/お ち て ゆ く"), J("静かな部屋に戻った", "静/しず か な 部屋/へや に 戻っ/もどっ た"), J("明日はきっと晴れるから", "明日/あした は/わ きっ と 晴/は れ る か ら"),
               J("遠い町まで走ろう", "遠/とお い 町/まち ま で 走/はし ろ う"), J("誰かが窓をたたいた", "誰/だれ か が 窓/まど を た た い た"), J("長い坂道を登って", "長/なが い 坂道/さかみち を 登っ/のぼっ て"),
               J("ご視聴ありがとう", "ご 視聴/しちょう あ り が と う"), J("夕焼けを見つめてた", "夕焼/ゆうや け を 見/み つ め て た")],
        "en": [E("The garden sleeps beneath the snow"), E("I heard your footsteps in the hall"), E("Every window shows a different light"), E("They built a house beside the lake"), E("Thank you for watching over me"), E("Don't you know we can't go back")],
    },
}

# (이름, 첫 성부의 줄, 둘째 성부). 둘째: 줄 = 다른 가사, "same" 화음, "unison" 옥타브 아래 같은 선율, "canon" 같은 가사를 늦게, "part" 가운데 한 줄만, hum/ah/breath = 가사 없음, None = 혼자
SCENES = {
    "dev": [("일본어 다른 가사 1", [("ja", (0, 1))], [("ja", (2, 3))]), ("일본어 다른 가사 2", [("ja", (4, 0))], [("ja", (1, 2))]), ("한국어 다른 가사", [("ko", (0, 1, 2))], [("ko", (3, 4, 5))]), ("한국어 같은 가사", [("ko", (2, 3, 5))], "same"),
            ("한국어 돌림노래", [("ko", (4, 5))], "canon"), ("영어 다른 가사", [("en", (0, 1))], [("en", (2, 3))]), ("한국어 후렴과 한 줄만 부르는 성부", [("ko", (5, 5, 5, 1))], "part"), ("한국어 자막 같은 가사와 허밍", [("ko", (0, 6, 4))], "hum")],
    "final": [("일본어 다른 가사 1", [("ja", (0, 1))], [("ja", (2, 3))]), ("일본어 다른 가사 2", [("ja", (4, 5))], [("ja", (7, 0))]), ("일본어 다른 가사 3", [("ja", (3, 2))], [("ja", (5, 1))]), ("일본어 같은 가사", [("ja", (0, 2, 4))], "same"),
              ("한국어 다른 가사 1", [("ko", (0, 1, 2))], [("ko", (3, 4, 5))]), ("한국어 다른 가사 2", [("ko", (6, 7))], [("ko", (8, 0))]), ("한국어 같은 가사", [("ko", (3, 5, 7, 8))], "same"), ("한국어 유니즌", [("ko", (1, 4, 6))], "unison"),
              ("한국어 돌림노래", [("ko", (2, 7))], "canon"), ("한국어 후렴과 한 줄만 부르는 성부", [("ko", (5, 5, 5, 0))], "part"), ("영어 다른 가사", [("en", (0, 1))], [("en", (2, 3))]), ("영어 같은 가사", [("en", (3, 5, 1))], "same"),
              ("자막 같은 가사와 모음 코러스", [("ja", (6,)), ("en", (4,)), ("ko", (9,))], "ah"), ("섞어 부르기와 숨소리", [("ko", (6,)), ("en", (2,)), ("ko", (8,))], "breath"), ("한국어 30초 경계", [("ko", (0, 1, 2, 3, 4, 5, 6, 7))], [("ko", (4, 5, 6, 7, 8, 0, 1, 2))])],
}


def _pick(split: str, spec) -> list[tuple]:
    return [LINES[split][lang][i] for lang, ids in spec for i in ids]


def _gasps(like, rng):
    """줄 앞마다 0.35초의 들숨. 가사 없는 성부다."""
    out, pieces = Voice(), []
    for _lang, _t, a, _b in like.lines:
        n = int(0.35 * SR)
        w = np.convolve(rng.standard_normal(n), np.ones(5) / 5, mode="same") * np.sin(np.pi * np.arange(n) / n) ** 2
        pieces.append((max(0.0, a - 0.4), 0.05 * w / np.abs(w).max()))
        out.empty.append(("breath", max(0.0, a - 0.4), a - 0.05))
    out.wave = OLD._lay(pieces, len(like.wave) / SR)
    return out


def _part(v, keep: tuple[int, ...]):
    """그 줄만 부르고 나머지는 쉬는 성부."""
    sounds = [s for s in v.sounds if s.line in keep]
    out = Voice([Sound(s.text, keep.index(s.line), s.start, s.end, s.voiced_start, s.voiced_end, s.midi) for s in sounds], [v.lines[k] for k in keep], [("rest", a, b) for k, (_l, _t, a, b) in enumerate(v.lines) if k not in keep])
    wave = np.zeros_like(v.wave)
    for k in keep:
        a, b = int((v.lines[k][2] - 0.05) * SR), int((v.lines[k][3] + 0.15) * SR)
        wave[a:b] = v.wave[a:b]
    out.wave = wave
    return out


def scene(split: str, k: int):
    """(성부들, 섞은 소리). 더하고 울림을 넣으면 섞은 소리다."""
    _name, first, second = SCENES[split][k]
    seed, (hi, lo) = [SEED[split], k], SINGER[split]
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
        vs.append(_part(again(), (1,)))
    elif second in ("hum", "ah"):
        vs.append(OLD.wordless(second, a, 45, np.random.default_rng([*seed, 1]), lo))
    elif second == "breath":
        vs.append(_gasps(a, np.random.default_rng([*seed, 1])))
    elif second:
        vs.append(OLD.perform(_pick(split, second), 1.05, 45, np.random.default_rng([*seed, 1]), lo))
    n = max(len(v.wave) for v in vs)
    rng = np.random.default_rng([*seed, 9])
    long = second in ("hum", "unison")  # 울림이 긴 방
    for v in vs:
        quiet = 0.12 if second == "breath" and v is vs[1] else 0.35
        y = OLD.room(np.pad(v.wave, (0, n - len(v.wave))), rng, *((1.2, 0.25) if long else ()))
        v.wave = quiet * y / np.abs(y).max()
    return vs, sum(v.wave for v in vs)


def check() -> dict:
    """겹치는 것이 없는지. 겹치면 멈춘다."""
    text = {s: {x[1] for rows in d.values() for x in rows} for s, d in LINES.items()}
    old = {x[1] for d in OLD.LINES.values() for rows in d.values() for x in rows}
    assert not text["dev"] & text["final"] and not (text["dev"] | text["final"]) & old, "문장이 겹칩니다"
    assert not set(SINGER["dev"]) & set(SINGER["final"]) and not {"+f2", "+m3"} & {x for v in SINGER.values() for x in v}, "목소리가 겹칩니다"
    assert len({*SEED.values(), *OLD.SEED.values()}) == 4, "씨앗이 겹칩니다"
    return {"문장": {k: len(v) for k, v in text.items()}, "장면": {k: len(v) for k, v in SCENES.items()}, "목소리": SINGER, "지난 자료의 문장": len(old)}


if __name__ == "__main__":
    print(check())
