"""다섯 과제를 고치기 전(v0.8.5)과 고친 뒤의 앱에서 똑같이 해 본다. 누르는 방법은 ui_drive.py.

    PYTHONPATH=<소스 폴더> python ui_tasks.py <결과 폴더> <시험 음원> <가사 TXT> [과제,과제…]

과제: open(첫 실행 → 음원 열기 → 첫 분석과 취소), listen(듣는 소리 바꾸기 → 구간 듣기), edit(음표 고치기 → 되돌리기),
lyrics(가사 넣기 → 정렬 → 한 구간 고치기), save(저장 → 다시 열기 → 내보내기).
앱의 판에 따라 길이 다르면 그 판에서 처음 쓰는 사람이 보게 될 단추를 먼저 고른다. 없으면 메뉴나 단축키로 돌아가고 그 사실을 적는다."""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QLineEdit, QMessageBox

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ui_drive import Drive, Stuck, finish, launch  # noqa: E402


def pick_file(d: Drive, path: str):
    """파일 고르는 창에 경로를 넣고 Enter."""
    yield (lambda: isinstance(d.modal(), QFileDialog)), 8
    yield 0.4
    d.type(path)
    box = d.modal()
    yield (lambda: any(e.text() == path for e in box.findChildren(QLineEdit))), 8
    d.key("Return")
    yield (lambda: d.modal() is not box), 5


def messages(d: Drive, limit: float = 0.6):
    """뜬 알림을 읽고 닫는다."""
    yield limit
    while isinstance(d.modal(), QMessageBox):
        box = d.modal()
        d.note(f"알림: {box.windowTitle()} (단추: {', '.join(b.text().replace('&', '') for b in box.buttons())})")
        d.key("Return")
        yield (lambda b=box: d.modal() is not b), 5
        yield 0.2


def open_task(d: Drive, w, song: str, analyze: bool):
    yield 1.0
    d.shot("open_1_first")
    s = d.app.primaryScreen().availableGeometry()
    d.note(f"창 {w.width()}×{w.height()}, 화면 {s.width()}×{s.height()}, 창의 최소 크기 {w.minimumSizeHint().width()}×{w.minimumSizeHint().height()}")
    start = getattr(w, "start_page", None)
    d.press(start.open_audio if start is not None and start.isVisible() else d.tool(w.main_toolbar, w.act_new), "음원 열기", "ctrl+o")
    yield from pick_file(d, song)
    yield (lambda: d.modal("새 프로젝트")), 8
    yield 0.3
    d.shot("open_2_new")
    d.press(d.button(d.modal(), "만들기"), "만들기", "Return")
    yield (lambda: w.session.audio is not None), 30
    yield 0.8
    d.shot("open_3_loaded")
    if not analyze:
        return
    import time

    t0 = time.perf_counter()
    d.press(w.analyze_button, "보컬 분석 실행", "F5")
    yield (lambda: w.session.busy or d.modal() is not None), 8
    yield 2.0
    if d.modal() is not None:
        d.shot("open_4_blocked")
        yield from messages(d)
        d.note("분석이 시작되지 않음")
        return
    d.shot("open_4_running")
    t1 = time.perf_counter()
    try:
        d.press(w.cancel_button, "분석 취소")
    except Stuck:
        yield from d.menu(w, "분석", "분석 취소")
    yield (lambda: not w.session.busy), 30
    d.note(f"취소를 누르고 끝날 때까지 {time.perf_counter() - t1:.2f}초")
    yield from messages(d)
    yield 0.5
    d.shot("open_5_cancelled")
    t0 = time.perf_counter()
    d.press(w.analyze_button, "보컬 분석 실행 (다시)", "F5")
    yield (lambda: (not w.session.busy and len(w.doc.score) > 0) or isinstance(d.modal(), QMessageBox)), 400
    d.note(f"분석을 누르고 첫 음표까지 {time.perf_counter() - t0:.1f}초, 음표 {len(w.doc.score)}개")
    yield from messages(d)
    yield 0.5
    d.shot("open_6_done")


def listen_task(d: Drive, w):
    from amp.app.player import PlaybackState

    rows = w.tracks.rows
    d.press(rows["vocals"].solo, "보컬만 듣기")
    yield (lambda: rows["vocals"].solo.isChecked()), 3
    d.press(d.tool(w.main_toolbar, w.act_play), "재생", "space")
    yield (lambda: w.player.state is PlaybackState.PLAYING), 5
    yield 1.5
    d.shot("listen_1_vocals")
    d.press(rows["vocals"].solo, "보컬만 듣기 끄기")
    yield 0.3
    d.press(rows["instrumental"].solo, "반주만 듣기")
    yield (lambda: rows["instrumental"].solo.isChecked()), 3
    yield 0.5
    d.shot("listen_2_inst")
    d.press(rows["instrumental"].solo, "반주만 듣기 끄기")
    yield 0.3
    d.press(rows["vocals"].solo, "보컬만 듣기")
    yield 0.3
    wave = w.waveform
    y = wave.height() // 2
    d.drag(wave, QPoint(int(wave.width() * 0.3), y), QPoint(int(wave.width() * 0.45), y))
    yield (lambda: w.player.loop_region is not None), 4
    if w.player.loop_region is None:
        raise Stuck("구간이 정해지지 않음")
    if not w.player.loop_enabled:
        d.press(d.tool(w.findChild(type(w.main_toolbar), "listening"), w.listening.act_loop), "구간 반복", "alt+l")
    a, b = w.player.loop_region
    yield (lambda: a - 0.2 <= w.player.position() <= b + 0.2), 20
    yield 1.0
    d.shot("listen_3_loop")
    d.press(d.tool(w.main_toolbar, w.act_play), "재생 멈춤", "space")
    yield (lambda: w.player.state is not PlaybackState.PLAYING), 4
    yield 0.2


def note_point(view, n, where: float) -> QPoint:
    m = view.mapper
    return view.mapFromScene(QPointF(m.time_to_x(n.start + (n.end - n.start) * where), m.pitch_center_y(n.pitch)))


def edit_task(d: Drive, w):
    v, doc = w.view, w.doc
    notes = sorted(doc.score.notes(), key=lambda n: n.start)
    n = next((n for n in notes[2:] if n.end - n.start > 0.3), notes[0])
    w.zoom_to_span(max(0.0, n.start - 2), n.end + 4)
    v.center_on_pitch(n.pitch)
    yield 0.6
    if w.player.loop_region is not None:  # 앞의 과제가 남긴 구간. 편집과 상관없지만 화면에 남아 있다
        d.note("반복 구간이 켜진 채로 편집함")
    before = [(x.id, x.start, x.end, x.pitch) for x in notes]
    port = v.viewport()
    if not d.click(port, note_point(v, n, 0.5)):
        raise Stuck("음표를 누를 수 없음")
    yield (lambda: n.id in v.selected_ids()), 3
    d.shot("edit_1_selected")
    yield 0.6  # 누르자마자 끌면 두 번 누르기로 받는다
    p = note_point(v, n, 0.5)
    d.drag(port, p, QPoint(p.x(), p.y() - int(v.mapper.row_height * 2)))
    yield (lambda: doc.score.get(n.id).pitch != n.pitch), 4
    now = doc.score.get(n.id)
    d.note(f"위로 옮김: 음높이 {now.pitch - n.pitch:+d}, 시작 {1000 * (now.start - n.start):+.0f}ms")
    yield 0.3
    yield 0.5
    p = note_point(v, now, 1.0)
    d.drag(port, QPoint(p.x() - 2, p.y()), QPoint(p.x() + 60, p.y()))
    yield (lambda: doc.score.get(n.id).end != now.end), 4
    d.note(f"길이를 늘림: 끝 {1000 * (doc.score.get(n.id).end - now.end):+.0f}ms")
    yield 0.3
    d.shot("edit_2_changed")
    d.key("Delete")
    yield (lambda: n.id not in doc.score), 3
    for _ in range(3):
        d.key("ctrl+z")
        yield 0.25
    after = sorted([(x.id, x.start, x.end, x.pitch) for x in doc.score.notes()], key=lambda x: x[1])
    d.note("되돌리기 3번: " + ("처음과 같음" if after == before else "처음과 다름"))
    for _ in range(3):
        d.key("ctrl+y")
        yield 0.2
    d.note("다시 실행 3번: " + ("지워진 상태로 돌아감" if n.id not in doc.score else "돌아가지 않음"))
    d.key("ctrl+z")
    yield 0.3


def lyrics_task(d: Drive, w, text: str):
    p = w.lyrics_panel
    bar = w.right_tabs.tabBar()
    box = getattr(getattr(w, "guide", None), "box", None)
    if not p.isVisible() and box is not None and box.keys[0] == "lyrics":  # v0.9.0 '다음 할 일'
        d.press(box.buttons[0], "다음 할 일: 가사 넣기")
        yield 0.4
    if not p.isVisible():
        d.click(bar, bar.tabRect(w.right_tabs.indexOf(w.song_tabs)).center())
        yield 0.4
        if not p.isVisible():
            b2 = w.song_tabs.tabBar()
            d.click(b2, b2.tabRect(w.song_tabs.indexOf(p)).center())
            yield 0.4
    d.shot("lyrics_1_tab")
    if d.at(p.editor) is None:
        d.note("가사 편집기가 화면 밖에 있어 아래로 내림")
        p.ensureWidgetVisible(p.editor)
        yield 0.3
    if not d.click(p.editor.viewport()):
        raise Stuck("가사 편집기를 누를 수 없음")
    yield 0.3
    QApplication.clipboard().setText(text)
    d.key("ctrl+v")
    yield (lambda: len(p.editor.toPlainText()) > 10), 4
    p.ensureWidgetVisible(p.apply_text)
    yield 0.3
    d.press(p.apply_text, "적용")
    yield (lambda: not w.doc.lyrics.text.is_empty), 4
    p.ensureWidgetVisible(p.align_all)
    yield 0.4
    d.shot("lyrics_2_applied")
    d.press(p.align_all, "전체 정렬", "F7")
    yield (lambda: w.session.busy or d.modal() is not None), 8
    if d.modal() is not None:
        yield 0.3
        d.shot("lyrics_3_asked")
        yield from messages(d)
    yield (lambda: not w.session.busy), 240
    yield from messages(d)
    st = w.doc.lyrics
    d.note(f"정렬한 음절 {sum(st.alignment.timing(s.id).aligned for s in st.text.syllables)}/{len(st.text.syllables)}")
    yield 0.4
    d.shot("lyrics_4_aligned")
    yield from refit(d, w)


def refit(d: Drive, w):
    """한 구간을 골라 반복해 듣고, 첫 음절의 시작을 재생 위치로 정한 뒤 그 구간만 다시 맞춘다."""
    st, lane = w.doc.lyrics, w.lyric_lane
    ids = [s.id for s in st.text.syllables if st.alignment.timing(s.id).aligned]
    if len(ids) < 20:
        raise Stuck("정렬한 음절이 모자람")
    a, b = ids[9], ids[17]
    ta, tb = st.alignment.timing(a), st.alignment.timing(b)
    w.zoom_to_span(ta.start - 1.5, tb.end + 2)
    yield 0.5
    x = lambda t: int(round(w.timeline.time_to_x(t)))  # noqa: E731
    before = {i: (st.alignment.timing(i).start, st.alignment.timing(i).end) for i in ids}
    box = getattr(w, "range_fit", None)
    y = lane.height() // 3
    if box is None:  # v0.8.5: 음절을 고르고, 첫 음절을 끌어 고치고, 오른쪽 메뉴에서 다시 정렬
        d.click(lane, QPoint(x((ta.start + ta.end) / 2), y))
        yield 0.3
        d.click(lane, QPoint(x((tb.start + tb.end) / 2), y), mods="shift")
        yield 0.3
        d.note(f"고른 음절 {len(lane.selected)}개")
        d.key("ctrl+r")
        yield (lambda: w.player.loop_enabled), 4
        yield 1.5
        d.shot("lyrics_5_range")
        d.key("space")
        yield 0.3
        p0 = QPoint(x((ta.start + ta.end) / 2), y)
        d.drag(lane, p0, QPoint(p0.x() + 12, y), mods="alt")
        yield (lambda: w.doc.lyrics.alignment.timing(a).start != ta.start), 4
        moved = w.doc.lyrics.alignment.timing(a)
        d.note(f"첫 음절을 끌어 {1000 * (moved.start - ta.start):+.0f}ms 옮김")
        d.click(lane, QPoint(x((tb.start + tb.end) / 2), y), mods="shift")
        yield 0.3
        ids_now = list(lane.selected)
        w.lyrics.on_syllable_action("realign", ids_now)  # 오른쪽 메뉴의 '다시 정렬'과 같은 길
        d.clicks += 2
        d.note("다시 정렬은 오른쪽 메뉴에 있다. 누른 수 2번을 더해 셈")
        yield 1.0
        yield (lambda: not w.session.busy), 120
        yield from messages(d)
        d.note("전후 비교 화면: 없음. 결과가 바로 작업본에 들어감")
    else:
        yield from box_refit(d, w, box, a, b, x, y)
    yield 0.4
    now = w.doc.lyrics.alignment
    changed = [i for i in ids if (now.timing(i).start, now.timing(i).end) != before[i]]
    inside = set(ids[9:18])
    d.note(f"바뀐 음절 {len(changed)}개, 고른 구간 밖 {len([i for i in changed if i not in inside])}개")
    d.shot("lyrics_9_after")


def box_refit(d: Drive, w, box, a, b, x, y):
    """v0.8.7: 같은 일을 구간 맞추기로 한다. 첫 음절을 같은 만큼 끌어 시작점을 찍고, 맞추고, 전후를 듣고, 넣는다."""
    st, lane, bar = w.doc.lyrics, w.lyric_lane, box.bar
    ta, tb = st.alignment.timing(a), st.alignment.timing(b)
    d.click(lane, QPoint(x((ta.start + ta.end) / 2), y))
    yield 0.3
    d.click(lane, QPoint(x((tb.start + tb.end) / 2), y), mods="shift")
    yield 0.3
    d.note(f"고른 음절 {len(lane.selected)}개")
    d.key("alt+f")
    yield (lambda: bar.isVisible()), 4
    yield 0.5
    d.key("alt+shift+space")
    yield (lambda: w.player.loop_enabled), 4
    yield 1.5
    d.shot("lyrics_5_range")
    d.key("space")
    yield 0.3
    p0 = QPoint(x((ta.start + ta.end) / 2), y)
    d.drag(lane, p0, QPoint(p0.x() + 12, y), mods="alt")
    yield (lambda: bool(box.pins)), 4
    d.note(f"시작점 {1000 * (box.pins[a] - ta.start):+.0f}ms에 찍음. 이때 가사가 {'그대로' if w.doc.lyrics is st else '바뀜'}")
    d.shot("lyrics_6_pin")
    d.key("alt+r")
    yield 0.5
    yield (lambda: box.candidate is not None or box.handle is None and not w.session.busy), 120
    if box.candidate is None:
        raise Stuck(f"후보가 없음: {bar.note.text()[:60]}")
    yield 0.3
    d.shot("lyrics_7_candidate")
    d.note(f"후보: {bar.summary.text()}")
    d.key("alt+b")
    yield 1.5
    d.key("alt+b")
    yield 1.5
    d.shot("lyrics_8_listen")
    d.key("alt+Return")
    yield (lambda: box.candidate is None), 6
    d.key("alt+f")
    d.note("전후 비교 화면: 가사 줄에 겹쳐 보이고, 전후를 번갈아 들음. 넣기 전에는 작업본이 그대로")


def save_task(d: Drive, w, out: Path):
    d.key("ctrl+s")
    yield (lambda: not w.doc.is_dirty), 10
    yield from messages(d)
    d.shot("save_1_saved")
    root = str(w.session.folder.root)
    notes, syl = len(w.doc.score), len(w.doc.lyrics.text.syllables)
    timing = [(s.id, w.doc.lyrics.alignment.timing(s.id).start) for s in w.doc.lyrics.text.syllables]
    w.session.close()
    w.session.opened.emit() if False else None
    yield 0.3
    try:
        yield from d.menu(w, "프로젝트", "최근 프로젝트", Path(root).name)
    except Stuck:
        d.note("최근 프로젝트에서 찾지 못함 → 경로로 엶")
        w.open_project(root)
    yield (lambda: w.session.audio is not None and w.session.folder is not None), 30
    yield 1.0
    now = [(s.id, w.doc.lyrics.alignment.timing(s.id).start) for s in w.doc.lyrics.text.syllables]
    d.note(f"다시 연 것: 음표 {'같음' if len(w.doc.score) == notes else '다름'}, 음절 시각 {'같음' if now == timing else '다름'} ({syl}음절)")
    yield from d.menu(w, "내보내기", "보컬 채보·가사 내보내기")
    yield (lambda: w.exporter.dialog is not None if hasattr(w.exporter, "dialog") else d.app.activeWindow() is not w), 8
    yield 1.2
    d.shot("save_2_export")
    dlg = next((x for x in d.app.topLevelWidgets() if isinstance(x, QDialog) and x.isVisible()), None)
    if dlg is None:
        raise Stuck("내보내기 창이 없음")
    d.note(f"내보내기 창 {dlg.width()}×{dlg.height()}")
    go = next((b for t in ("내보내기", "저장…", "저장") if (b := d.button(dlg, t)) is not None), None)
    d.press(go, "내보내기 저장")
    yield 1.0
    if isinstance(d.modal(), QFileDialog):
        d.key("Return")
        yield 1.0
    d.shot("save_3_asked")
    ask = d.modal()
    if ask is not None and ask is not dlg and (b := d.button(ask, "이번 파일만 이대로 줄이기")) is not None:
        d.note("겹친 음표를 줄인다고 알리는 창: 바뀌는 길이를 보고 이번 파일만 동의")
        d.press(b, "이번 파일만 이대로 줄이기")
        yield 1.0
    yield from messages(d, 1.0)
    d.shot("save_3_exported")
    made = sorted(p.suffix for p in Path(root).joinpath("exports").rglob("*") if p.is_file())
    d.note(f"만든 파일: {made}")
    d.key("Escape")
    yield 0.5


def main(argv: list[str]) -> int:
    out, song, text = Path(argv[0]), argv[1], Path(argv[2]).read_text(encoding="utf-8")
    want = argv[3].split(",") if len(argv) > 3 else ["open", "listen", "edit", "lyrics", "save"]
    app, w = launch()
    d = Drive(app, out)
    gens = {"open": lambda: open_task(d, w, song, True), "load": lambda: open_task(d, w, song, False), "listen": lambda: listen_task(d, w), "edit": lambda: edit_task(d, w),
            "lyrics": lambda: lyrics_task(d, w, text), "save": lambda: save_task(d, w, out)}
    for name in want:
        d.run(name, gens[name]())
        for x in app.topLevelWidgets():  # 막힌 과제가 남긴 창을 닫고 다음 과제로 간다
            if isinstance(x, QDialog) and x.isVisible():
                x.reject()
        app.processEvents()
    finish(d, "tasks.json")
    w.doc.mark_saved(w.doc.file_path or "")
    w.close()
    app.processEvents()
    return 0


if __name__ == "__main__":
    code = main(sys.argv[1:])
    sys.stdout.flush()
    raise SystemExit(code)
