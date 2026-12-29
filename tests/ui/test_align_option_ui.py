"""T140 실험 정렬 선택지: 처음에는 꺼져 있고, 켠 사람의 요청에만 실린다 (v0.8.8)."""


def test_t140_the_experimental_alignment_is_opt_in(qtbot, make_window):
    w = make_window()
    p = w.lyrics_panel
    assert not p.align_alike.isChecked() and p.align_alike.text().startswith("실험")
    assert p.settings()["align_alike"] is False
    p.align_alike.setChecked(True)
    assert p.settings()["align_alike"] is True and str(w.settings.value("lyrics/align_alike")) == "true"
    fresh = make_window()
    assert fresh.lyrics_panel.align_alike.isChecked()  # 켠 사람의 선택은 남는다
    fresh.lyrics_panel.align_alike.setChecked(False)
    assert str(fresh.settings.value("lyrics/align_alike")) == "false"
