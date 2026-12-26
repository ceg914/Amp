"""분리한 성부 듣기 (v0.7.5): 원곡과 같은 시간축의 트랙으로 재생기에 넣고, 재생 위치를 그대로 둔 채 무엇을 들을지만 바꾼다.

- 네 가지: 원래 재생 / 분리한 성부 / 분리한 성부의 합 / 분리에 쓴 보컬. 바꿀 때는 음량만 바꿔 소리가 끊기지 않는다
- B (v0.7.5.1): 같은 시간을 담은 다른 분리 결과. 트랙을 함께 올려 두고 A와 B의 음량만 바꾼다. 위치는 그대로다
- 솔로·음소거·레벨과 '듣는 크기 맞추기'는 '분리한 성부'를 들을 때만 쓴다. 저장한 파형과 내보내는 파일에는 닿지 않는다
- 합성 가이드(HarmonyGuide)와 트랙 이름도 상태도 따로다
"""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QObject, Signal

from amp.app.player import PlaybackState
from amp.app.widgets.separation_page import INPUT, OFF, SUM, VOICES
from amp.audio.data import AudioData

PREFIX, MIX, B = "separated:", "mix", "b"
MATCH_MAX_DB = 12.0


def place(y: np.ndarray, sr: int, offset: int, frames: int, out_sr: int) -> np.ndarray:
    """구간 파형을 재생기의 샘플레이트로 바꿔 곡 길이의 배열에 놓는다. 구간 밖은 0."""
    if sr != out_sr:
        from scipy.signal import resample_poly

        g = math.gcd(sr, out_sr)
        y = resample_poly(y, out_sr // g, sr // g)
    a = int(round(offset * out_sr / sr))
    out = np.zeros(frames, np.float32)
    n = min(len(y), frames - a)
    if n > 0:
        out[a:a + n] = y[:n]
    return out


def match_db(slot: dict, input_rms_db: float) -> float:
    """듣는 크기를 분리에 쓴 보컬에 맞추는 양 (dB). 넘치지 않는 데까지만 키운다."""
    if slot["rms_db"] <= -100 or slot["peak"] <= 0:
        return 0.0
    return min(max(input_rms_db - slot["rms_db"], -MATCH_MAX_DB), MATCH_MAX_DB, -20 * math.log10(slot["peak"]) if slot["peak"] < 1 else 0.0)


class SeparationListen(QObject):
    changed = Signal(str)  # 상태 글

    def __init__(self, window) -> None:
        super().__init__(window)
        self.w = window
        self.mode, self.match = OFF, False
        self.sep = self.other = None
        self.pair: dict[int, int] = {}  # A의 슬롯 → B의 슬롯
        self.swap = False  # B를 듣는 중
        self.mix: dict[int, dict] = {}  # 슬롯 → {"solo", "mute", "gain_db"}
        self._tracks: dict = {}  # 슬롯 또는 MIX → 트랙 이름
        self._of = None  # 지금 트랙을 만든 분리 결과
        self._serial = self._seq = 0
        self._waiting = False
        window.player.stateChanged.connect(self._on_state)
        window.session.audioReady.connect(self.update)  # 오디오를 다 읽기 전에 고른 것을 그때 준비한다

    @property
    def player(self):
        return self.w.player

    def track_names(self) -> list[str]:
        return list(self._tracks.values())

    def state(self, slot: int) -> dict:
        return self.mix.setdefault(slot, {"solo": False, "mute": False, "gain_db": 0.0})

    def _slow(self) -> bool:
        return self.player.state is PlaybackState.PLAYING and self.player.speed < 1.0

    def set_source(self, sep) -> None:
        """들을 분리 결과를 바꾼다. 솔로·음소거·레벨은 결과마다 처음부터 시작한다."""
        if (sep.sid if sep else None) == (self.sep.sid if self.sep else None):
            return
        self.sep, self.mix, self.other, self.pair, self.swap = sep, {}, None, {}, False
        self.update()

    def set_other(self, sep, pair: dict[int, int] | None = None) -> None:
        """번갈아 들을 결과. pair: A의 슬롯 → 같은 성부로 본 B의 슬롯."""
        if (sep.sid if sep else None) == (self.other.sid if self.other else None):
            return
        self.other, self.pair, self.swap = sep, dict(pair or {}), self.swap and sep is not None
        self.update()

    def forget(self, sid: str) -> None:
        """이 결과의 소리를 다시 읽게 한다. 같은 이름으로 새로 만들었거나 지웠을 때 부른다."""
        if self.other is not None and self.other.sid == sid:
            self.set_other(None)
        if self.sep is not None and self.sep.sid == sid:
            self.set_source(None)

    def set_swap(self, on: bool) -> None:
        self.swap = bool(on) and self.other is not None
        self.apply()
        if self._tracks and self.mode != OFF:
            self._say()

    def _pairing(self) -> tuple:
        return (self.sep, self.other)

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        self.update()

    def set_mix(self, slot: int, fields: dict) -> None:
        self.state(slot).update(fields)
        self.apply()

    def set_match(self, on: bool) -> None:
        self.match = bool(on)
        self.apply()

    def clear(self) -> None:
        """프로젝트를 닫을 때. 트랙을 바로 뺀다."""
        self._seq += 1
        self.mode, self.sep, self.mix, self._waiting = OFF, None, {}, False
        self.other, self.pair, self.swap = None, {}, False
        self._drop()
        self.changed.emit("")

    def _drop(self) -> None:
        for name in self._tracks.values():
            self.player.set_track(name, None)
        self._tracks, self._of = {}, None

    def _on_state(self, state) -> None:
        if state is PlaybackState.STOPPED and self._waiting:
            self._waiting = False
            self.update()

    def gains(self) -> dict:
        """지금 방식에서 트랙마다의 음량 (배율)."""
        if self.mode == INPUT:
            return {MIX: 1.0}
        slots = range(len(self.sep.slots)) if self.sep is not None else ()
        b = self.swap and self.other is not None
        if self.mode == SUM:
            return dict.fromkeys([(B, i) for i in range(len(self.other.slots))] if b else slots, 1.0)
        if self.mode != VOICES:
            return {}
        solo = any(self.state(i)["solo"] for i in slots)
        if b:
            return self._other_gains(solo)
        out = {}
        for i in slots:
            m, x = self.state(i), self.sep.slots[i]
            if m["mute"] or (solo and not m["solo"]) or (not x["sounding"] and not m["solo"]):
                continue
            out[i] = 10 ** ((m["gain_db"] + (match_db(x, self.sep.meta["input_rms_db"]) if self.match else 0.0)) / 20)
        return out

    def _other_gains(self, solo: bool) -> dict:
        """B의 슬롯마다의 음량. 짝이 있는 슬롯은 A의 솔로·음소거·레벨을 따르고, 짝이 없으면 솔로가 없을 때만 들린다."""
        of, out = {b: a for a, b in self.pair.items()}, {}
        for j, x in enumerate(self.other.slots):
            m = self.state(of[j]) if j in of else {"solo": False, "mute": False, "gain_db": 0.0}
            if m["mute"] or (solo and not m["solo"]) or (not x["sounding"] and not m["solo"]):
                continue
            out[B, j] = 10 ** ((m["gain_db"] + (match_db(x, self.other.meta["input_rms_db"]) if self.match else 0.0)) / 20)
        return out

    def apply(self) -> None:
        if self._tracks:
            ok = self._of == self._pairing()
            g, on = self.gains() if ok else {}, self.mode != OFF and ok
            self.player.set_track_states({name: {"gain": g.get(k, 0.0), "mute": False, "solo": on} for k, name in self._tracks.items()})

    def update(self) -> None:
        """지금 방식에 필요한 트랙을 준비한다. 이미 있으면 음량만 바꾼다."""
        self._seq += 1
        audio, sep = self.player._audio, self.sep
        if self._tracks and not all(n in self.player.tracks for n in self._tracks.values()):  # 재생기가 원본을 다시 읽으면서 트랙을 비웠다
            self._drop()
        self.apply()
        want = self.mode != OFF and sep is not None and audio is not None
        if want and self._of == self._pairing():
            self._say()
            return
        if self._slow():  # 느린 재생 중에 트랙을 바꾸면 늘린 소리를 다시 만들어야 한다. 멈춘 뒤 반영한다
            self._waiting = bool(want or self._tracks)
            self.changed.emit("느린 재생을 멈추면 분리한 소리가 들립니다." if want else "")
            return
        if not want:
            self._drop()
            self.changed.emit("")
            return
        seq, other = self._seq, self.other

        def job(progress, token):
            out = {}
            for k in [*(i for i, x in enumerate(sep.slots) if x["peak"] > 0), MIX]:
                token.raise_if_cancelled()
                y = sep.read_mix() if k == MIX else sep.read(k)
                out[k] = AudioData(place(y, sep.sample_rate, sep.offset, audio.frames, audio.sample_rate), audio.sample_rate)
            for i, x in enumerate(other.slots) if other is not None else ():
                token.raise_if_cancelled()
                if x["peak"] > 0:
                    out[B, i] = AudioData(place(other.read(i), other.sample_rate, other.offset, audio.frames, audio.sample_rate), audio.sample_rate)
            return out

        def done(out: dict) -> None:
            if seq != self._seq or self.player._audio is not audio:
                return
            if self._slow():
                self._waiting = True
                self.changed.emit("느린 재생을 멈추면 분리한 소리가 들립니다.")
                return
            old = list(self._tracks.values())
            self._serial += 1
            self._tracks, self._of = {k: f"{PREFIX}{'b' + str(k[1]) if isinstance(k, tuple) else k}:{self._serial}" for k in out}, (sep, other)
            self.apply()
            for k, a in out.items():
                self.player.set_track(self._tracks[k], a)
            for name in old:
                self.player.set_track(name, None)
            self._say()

        self.changed.emit("분리한 소리를 읽는 중…")
        h = self.w.runner.submit("분리한 성부 읽기", job)
        h.finished.connect(done)
        h.failed.connect(lambda msg, _d: seq == self._seq and self._failed(msg))

    def _failed(self, msg: str) -> None:
        self.mode = OFF  # 원래 재생으로 돌아간다. 합성 가이드로 대신하지 않는다
        self._drop()
        self.changed.emit(f"분리한 소리를 재생하지 못했습니다: {msg}")

    def _say(self) -> None:
        x = self.other if self.swap and self.mode != INPUT else self.sep
        a, b = x.start, x.end
        what = {VOICES: "분리한 성부를", SUM: "분리한 성부의 합을", INPUT: "분리에 쓴 보컬을"}[self.mode]
        side = "" if self.other is None or self.mode == INPUT else "B: " if self.swap else "A: "
        self.changed.emit(f"{side}{what} 재생합니다. {a:.2f}~{b:.2f}초에서만 소리가 납니다.")
