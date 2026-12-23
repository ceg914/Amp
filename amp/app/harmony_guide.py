"""성부별 가이드 소리를 기존 재생기에 트랙으로 얹는다 (v0.7.4).

- 가이드는 음표·피치로 만든 합성음이다. 원래 가수의 성부를 분리한 소리가 아니다
- 켜 둔 동안에만 만들고, 바뀐 성부만 다시 만든다. 곡 길이의 배열이지만 소리가 없는 곳은 0이라 실제 메모리는 거의 쓰지 않는다
- 새 소리는 새 이름의 트랙으로 넣고 옛 트랙을 뺀다. 같은 이름을 바꾸면 재생기가 출력 장치를 다시 열어 소리가 끊긴다
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QObject, QTimer

from amp.app.player import PlaybackState
from amp.audio import voice_guide as VG
from amp.audio.data import AudioData
from amp.core.tempo import TempoMap
from amp.engine.harmony import state as ST

PREFIX = "harmony:"
CLICK = "click"


def render_click(tempo: TempoMap, start: float, end: float, frames: int, sr: int) -> np.ndarray:
    """[start, end)의 박마다 짧은 소리. 마디 첫 박은 높게."""
    out = np.zeros(int(frames), np.float32)
    n = int(0.03 * sr)
    env = np.exp(-np.arange(n) / (0.006 * sr))
    tone = {hz: (0.25 * env * np.sin(2 * np.pi * hz * np.arange(n) / sr)).astype(np.float32) for hz in (1000.0, 1500.0)}
    beat = int(np.ceil(tempo.beat_at(max(0.0, start)) - 1e-6))
    while (t := tempo.time_at(beat)) < end:
        i = int(round(t * sr))
        if 0 <= i < len(out):
            y = tone[1500.0 if beat % max(1, int(tempo.beats_per_bar)) == 0 else 1000.0]
            out[i:i + n] += y[:len(out) - i]
        beat += 1
    return out


class HarmonyGuide(QObject):
    def __init__(self, ctl) -> None:
        super().__init__(ctl)
        self.ctl = ctl
        self.w = ctl.w
        self.on = False
        self._tracks: dict[str, tuple[str, tuple]] = {}  # 성부 id 또는 'click' → (트랙 이름, 만든 내용의 열쇠)
        self._keep: dict[str, tuple] = {}  # 열쇠에 쓴 객체를 붙들어 id가 다시 쓰이지 않게 한다
        self._serial = 0
        self._seq = 0
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(300)
        self._timer.timeout.connect(self._render)
        self.w.player.stateChanged.connect(self._on_state)
        self._waiting = False

    @property
    def player(self):
        return self.w.player

    def track_names(self) -> list[str]:
        return [name for name, _k in self._tracks.values()]

    def set_on(self, on: bool) -> None:
        self.on = bool(on)
        if self.on:
            self.schedule(0)
        else:
            self.clear()

    def clear(self) -> None:
        self._seq += 1
        self._timer.stop()
        for name, _k in self._tracks.values():
            self.player.set_track(name, None)
        self._tracks, self._keep = {}, {}
        self.status("")

    def status(self, text: str) -> None:
        self.ctl.voices_page.guide_status.setText(text)

    def schedule(self, ms: int | None = None) -> None:
        if self.on:
            self._timer.start(self._timer.interval() if ms is None else ms)

    def _on_state(self, state) -> None:
        if state is PlaybackState.STOPPED and self._waiting:
            self._waiting = False
            self.schedule(0)

    # --- 믹서 상태 ------------------------------------------------------------------------

    def apply_mix(self) -> None:
        """성부의 솔로·음소거·음량은 가이드 트랙에만 적용한다. '가이드만'이면 재생기의 솔로로 원곡을 끈다."""
        region = self.ctl.current()
        if region is None or not self._tracks:
            return
        only = self.ctl.voices_page.listen.currentData() == "only"
        solo = any(v.solo for v in region.voices)
        changes = {}
        for v in region.voices:
            if v.voice_id in self._tracks:
                quiet = v.mute or (solo and not v.solo)
                changes[self._tracks[v.voice_id][0]] = {"gain": 0.0 if quiet else 10 ** (v.gain_db / 20), "mute": False, "solo": only}
        if CLICK in self._tracks:
            changes[self._tracks[CLICK][0]] = {"gain": 1.0, "mute": False, "solo": only}
        self.player.set_track_states(changes)

    # --- 만들기 --------------------------------------------------------------------------

    def _wanted(self, region: ST.HarmonyRegion) -> tuple[dict, dict]:
        page = self.ctl.voices_page
        timbre, mode = page.timbre.currentData(), page.mode.currentData()
        keys, inputs = {}, {}
        for v in region.voices:
            notes = region.used_notes(v)
            if notes:
                keys[v.voice_id] = (tuple((n.start, n.end, n.pitch) for n in notes), id(v.curve) if mode == "pitch" else 0, timbre, mode)
                inputs[v.voice_id] = (notes, v.curve)
        if page.click.isChecked():
            keys[CLICK] = (self.w.doc.score.tempo, region.start, region.end)
            inputs[CLICK] = None
        return keys, inputs

    def _render(self) -> None:
        audio, region = self.player._audio, self.ctl.current()
        if not self.on or audio is None:
            return
        if self.player.state is PlaybackState.PLAYING and self.player.speed < 1.0:
            self._waiting = True  # 느린 재생 중에 트랙을 바꾸면 늘린 소리를 다시 만들어야 한다. 멈춘 뒤 반영한다
            self.status("느린 재생을 멈추면 바뀐 가이드가 들립니다.")
            return
        keys, inputs = self._wanted(region) if region is not None else ({}, {})
        for k in [k for k in self._tracks if k not in keys]:
            self.player.set_track(self._tracks.pop(k)[0], None)
            self._keep.pop(k, None)
        todo = [k for k in keys if self._tracks.get(k, ("", None))[1] != keys[k]]
        if not todo:
            self.apply_mix()
            self._say(region)
            return
        frames, sr, tempo = audio.frames, audio.sample_rate, self.w.doc.score.tempo
        page = self.ctl.voices_page
        timbre, mode = page.timbre.currentData(), page.mode.currentData()
        self._seq += 1
        seq = self._seq

        def job(progress, token):
            out = {}
            for k in todo:
                token.raise_if_cancelled()
                if k == CLICK:
                    out[k] = render_click(tempo, region.start, region.end, frames, sr)
                else:
                    notes, curve = inputs[k]
                    out[k] = VG.render_voice(notes, curve, frames, sr, timbre=timbre, mode=mode)
            return out

        def done(out: dict) -> None:
            if seq != self._seq or not self.on or self.player._audio is not audio:
                return
            old = []
            for k, y in out.items():
                self._serial += 1
                name = f"{PREFIX}{k}:{self._serial}"
                if k in self._tracks:
                    old.append(self._tracks[k][0])
                self._tracks[k] = (name, keys[k])
                self._keep[k] = inputs[k] or ()
                self.player.set_track_state(name, gain=0.0)
            self.apply_mix()
            for k, y in out.items():
                self.player.set_track(self._tracks[k][0], AudioData(y, sr))
            for name in old:
                self.player.set_track(name, None)
            self._say(region)

        self.status("가이드 소리를 만드는 중…")
        h = self.w.runner.submit("화음 가이드 만들기", job)
        h.finished.connect(done)
        h.failed.connect(lambda msg, _d: seq == self._seq and self.status(f"가이드를 만들지 못했습니다: {msg}"))

    def _say(self, region) -> None:
        n = sum(1 for k in self._tracks if k != CLICK)
        self.status(f"성부 {n}개의 합성 가이드를 재생에 넣었습니다." if n else "가이드로 낼 음표가 없습니다.")
