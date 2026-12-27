"""화음 성부의 편집 문서와 실행 취소 명령 (v0.7.4).

- 성부 하나가 ProjectDocument 하나다. 음표 이동·길이·분할·병합·가사 편집은 보컬과 같은 코드가 처리한다
- 한 구간의 성부 문서들은 실행 취소 기록 하나를 함께 쓴다. 성부를 넘나드는 일(옮기기·교환·병합·재분석 반영)은 구간 전체를 바꾸는
  RegionCommand 하나로 기록한다. 성부 문서는 성부를 지워도 없애지 않는다 (기록 속 명령이 문서를 가리키고 있다)
- 저장되는 내용은 언제나 project.harmony의 불변 구간이고, 문서는 그것을 화면에 열어 둔 것이다
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from PySide6.QtGui import QUndoCommand, QUndoStack

from amp.app.document import ProjectDocument
from amp.core.errors import EditError
from amp.core.model import Note
from amp.engine.harmony import links as LK
from amp.engine.harmony import state as ST

if TYPE_CHECKING:
    from amp.app.harmony_controller import HarmonyController

# 구간 스냅샷을 되돌려도 지금 값을 지키는 성부 필드 (보기·재생 설정과 잠금·색)
KEEP_FIELDS = (*ST.VIEW_FIELDS, "locked", "color")


class VoiceDocument(ProjectDocument):
    def __init__(self, ctl: "HarmonyController", region_id: str, voice_id: str, stack: QUndoStack) -> None:
        super().__init__(ctl, stack)
        self.ctl = ctl
        self.region_id = region_id
        self.voice_id = voice_id
        self.synced: ST.Voice | None = None  # 이 문서에 마지막으로 연 성부 (같으면 다시 열지 않는다)

    # --- 지금 구간에서 본 정보 -------------------------------------------------------

    def region(self) -> ST.HarmonyRegion | None:
        return self.ctl.region(self.region_id)

    def voice(self) -> ST.Voice | None:
        r = self.region()
        return next((v for v in r.voices if v.voice_id == self.voice_id), None) if r is not None else None

    def note_status(self, note: Note) -> str:
        r, v = self.region(), self.voice()
        return "original" if r is None or v is None else r.note_status(v, note)

    def note_state(self, note: Note) -> str:
        r, v = self.region(), self.voice()
        return ST.AUTO if r is None or v is None else r.note_state(v, note)

    def note_info(self, note: Note):
        r = self.region()
        return None if r is None else r.info(note)

    # --- 편집 제한 --------------------------------------------------------------------

    def _check(self, added=()) -> None:
        r, v = self.region(), self.voice()
        if v is None:
            raise EditError("지운 성부입니다. 실행 취소로 되살린 뒤 고치세요.")
        if v.locked:
            raise EditError(f"'{v.name}' 성부가 잠겨 있습니다. 잠금을 풀고 다시 하세요.")
        if any(n.end <= r.start or n.start >= r.end for n in added):
            raise EditError(f"화음 구간({r.start:.2f}~{r.end:.2f}초) 밖에는 음표를 둘 수 없습니다.")

    def _push(self, removed: list[Note], added: list[Note], text: str, lyrics=None) -> None:
        self._check(added)
        super()._push(removed, added, text, lyrics)

    def push_lyrics(self, new, text: str) -> bool:
        self._check()
        return super().push_lyrics(new, text)

    def shared_dictionary(self) -> tuple:
        return self.ctl.w.doc.lyrics.pron_dictionary

    def paste_notes(self, notes: list[Note]) -> None:
        if notes:
            self._push([], notes, f"음표 {len(notes)}개 붙여넣기")


class RegionCommand(QUndoCommand):
    """구간 전체를 바꾸는 명령 (성부 추가·삭제·이름, 옮기기, 병합, 분할, 교환, 재분석 반영, 검토 표시)."""

    def __init__(self, ctl: "HarmonyController", old: ST.HarmonyRegion, new: ST.HarmonyRegion, text: str, select: tuple[str, ...] = ()) -> None:
        super().__init__(text)
        self._ctl, self._old, self._new, self._select = ctl, old, new, select

    def redo(self) -> None:
        self._ctl.apply_snapshot(self._new, self._select)

    def undo(self) -> None:
        self._ctl.apply_snapshot(self._old, self._select)


def carry_over(current: ST.HarmonyRegion | None, snapshot: ST.HarmonyRegion) -> ST.HarmonyRegion:
    """스냅샷을 되돌릴 때 지금 상태에서 지킬 것: 보기·재생 설정, 잠금, 색, 그 뒤에 더 쌓인 자동 결과, 구간 이름."""
    if current is None:
        return snapshot
    now = {v.voice_id: v for v in current.voices}
    voices = tuple(replace(v, **{k: getattr(now[v.voice_id], k) for k in KEEP_FIELDS}) if v.voice_id in now else v for v in snapshot.voices)
    known = {r.result_id for r in current.results}
    links = {r.result_id: r.links for r in snapshot.results if LK.checked(r)}  # 같은 결과의 연결 검사는 검사한 쪽을 지킨다
    kept = tuple(replace(r, links=links[r.result_id]) if not LK.checked(r) and r.result_id in links else r for r in current.results)
    results = kept + tuple(r for r in snapshot.results if r.result_id not in known)
    have = {r.result_id for r in current.takes}
    takes = current.takes + tuple(r for r in snapshot.takes if r.result_id not in have)
    return replace(snapshot, voices=voices, results=results, missing=current.missing, name=current.name, takes=takes)
