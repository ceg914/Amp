"""성부 가사 작업이 도는 사이에 화면이 바뀌면 늦게 온 결과를 등록하지 않는다 (v0.8.5, T126). 정렬·인식 모델은 가짜다(모의).

작업 셋(받아쓰기, 시간 맞추기, 구간만 다시 맞추기)이 모델의 답을 기다리는 동안 화면에서 여섯 가지를 한다. 그다음 모델이 답하게 하고
두 프로젝트의 초안 파일과 작업본을 본다. 0.8.0은 음표를 맞바꾸거나 소리의 대응을 바꾼 뒤에도 초안을 등록했다."""

import shutil
import threading
from dataclasses import replace

import pytest

from amp.core import editing
from amp.engine.harmony import voice_input as VI
from amp.lyrics import draft as DR
from amp.lyrics import engine as LE
from amp.lyrics import guard as GD
from amp.lyrics import pronunciation
from amp.project import voice_lyrics as VS
from tests.ui.test_harmony_ui import win  # noqa: F401
from tests.ui.test_phone_ui import sung  # noqa: F401
from tests.ui.test_range_align_ui import risky  # noqa: F401
from tests.ui.test_separation_ui import settle
from tests.ui.test_voice_lyrics_page import ears, sure, vl  # noqa: F401

JOBS = ("asr", "align", "refit")
EVENTS = ("project", "region", "voice", "swap", "slot", "cancel")


def drafts(folder) -> list[str]:
    return sorted(p.name for p in (folder.paths.harmony / VS.DRAFTS).glob("*"))


def words(r):
    return None if r is None else [(v.voice_id, v.lyrics) for v in r.voices]


@pytest.fixture
def waiting(qtbot, request, monkeypatch):
    """작업을 시작해 모델의 답을 기다리는 데까지 간다."""
    start, gate = threading.Event(), threading.Event()

    def begin(job):
        if job == "refit":
            c = request.getfixturevalue("risky")[0]
            c.page.risk_next.click()
        else:
            c = request.getfixturevalue("vl")
            h = c.ctl
            if job == "align":
                r = h.current()
                h.push(r.with_voice(replace(r.voices[0], lyrics=pronunciation.sync(GD.set_text(r.voices[0].lyrics, "높은 소리")))), "가사")
                c.page.job.setCurrentIndex(c.page.job.findData(DR.ALIGN))
            sure(c)
            c._picked = {h.current().voices[0].voice_id}
            c.refresh()
        real = LE.run_worker

        def slow(command, args, progress=None, token=None, numba=None):
            start.set()
            assert gate.wait(20)
            token.raise_if_cancelled()
            return real(command, args, progress, token, numba)

        monkeypatch.setattr(LE, "run_worker", slow)
        (c.page.refit.click if job == "refit" else c.run)()
        qtbot.waitUntil(start.is_set, timeout=10_000)
        return c, gate

    yield begin
    gate.set()


def finish(qtbot, c, gate):
    gate.set()
    settle(qtbot, c.w)
    qtbot.waitUntil(lambda: c.handle is None, timeout=10_000)


@pytest.mark.parametrize("event", EVENTS)
@pytest.mark.parametrize("job", JOBS)
def test_t126_nothing_is_registered_late(qtbot, waiting, tmp_path, job, event):
    c, gate = waiting(job)
    h, w, home = c.ctl, c.w, c.w.session.folder
    had, r = drafts(home), h.current()
    a, b = (v.voice_id for v in r.voices[:2])
    if event == "project":
        w.doc.mark_saved(w.doc.file_path or "")
        other = shutil.copytree(home.root, tmp_path / "다른 프로젝트", ignore=shutil.ignore_patterns("*.lock", ".lock*"))
        assert w.open_project(str(other)) and w.session.folder is not home and not gate.is_set()
    elif event == "region":
        h.delete_region()
        assert h.current() is None
    elif event == "voice":
        h.push(replace(r, voices=r.voices[1:]), "성부 지우기")
    elif event == "swap":
        assert h.swap(a, b, r.start, r.end) and VI.traded(r, h.current(), a) and VI.traded(r, h.current(), b)
    elif event == "slot":
        h.sep.set_mapping(c.inputs[a].slot, b)
    else:
        c.page.cancel.click()
    now = words(h.current())
    finish(qtbot, c, gate)
    assert drafts(home) == had and words(h.current()) == now
    if event == "project":
        assert w.session.folder.root != home.root and drafts(w.session.folder) == had
    elif event != "cancel":
        assert "버림" in c.page.status.text()


@pytest.mark.parametrize("job", JOBS)
def test_t126_ordinary_edits_and_an_undone_swap_keep_the_result(qtbot, waiting, job):
    """제 음표를 고치거나 더한 것, 맞바꿨다가 되돌린 것으로는 버리지 않는다."""
    c, gate = waiting(job)
    h, home = c.ctl, c.w.session.folder
    had, r = drafts(home), h.current()
    a, b = (v.voice_id for v in r.voices[:2])
    assert h.swap(a, b, r.start, r.end)
    c.w.undo_group.undo()
    v = h.current().voice(a)
    notes = tuple(replace(n, pitch=n.pitch + 1) for n in v.notes[1:]) + (editing.create_note(3.7, 3.9, 70),)
    h.push(h.current().with_voice(replace(v, notes=notes)), "음표 고치기")
    assert not VI.traded(r, h.current(), a)
    finish(qtbot, c, gate)
    assert len(drafts(home)) == len(had) + 1


def test_t126_phone_times_are_dropped_after_a_swap(qtbot, sung):  # noqa: F811
    h = sung.harmony
    r, said = h.current(), []
    h.message = lambda text, *_a: said.append(text)
    assert h.phones.measure([])
    assert h.swap(r.voices[0].voice_id, r.voices[1].voice_id, r.start, r.end)
    now = words(h.current())
    settle(qtbot, sung)
    assert words(h.current()) == now and any("결과를 버렸습니다" in x for x in said)
