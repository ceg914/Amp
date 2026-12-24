"""보호 구간 (v0.7.4.2): 데이터, 자동 후보와 결정, 저장·복구, 화음 성부."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from amp.core import protect as PT
from amp.core.errors import EditError
from amp.core.model import AudioRef, Project, Score
from amp.engine.harmony import edits as HE
from amp.engine.harmony.state import HarmonyState
from amp.project import harmony_io
from amp.project.workspace import ProjectFolder, create_project
from amp.storage import project_file as PF
from tests.export_songs import region, song


def acoustic(breaths, phrases=(), status="completed"):
    b = [SimpleNamespace(breath_id=f"b{i}", start=a, end=e, status=s) for i, (a, e, s) in enumerate(breaths)]
    p = [SimpleNamespace(start=a, end=e) for a, e in phrases]
    return SimpleNamespace(breaths=b, phrases=p, breath_version="2", meta={"breath": SimpleNamespace(status=status)})


def test_span_rules():
    s = PT.new_span(2.0, 1.5, PT.REST)
    assert (s.start, s.end, s.status, s.source, s.user_edited) == (1.5, 2.0, PT.CONFIRMED, "user", True)
    for a, b in ((-0.1, 0.5), (1.0, 1.01)):
        with pytest.raises(EditError):
            PT.new_span(a, b)
    st = PT.ProtectState().put(s).put(PT.new_span(0.2, 0.4))
    assert [x.start for x in st.spans] == [0.2, 1.5] and st.get(s.span_id) == s
    assert len(st.drop([s.span_id])) == 1 and len(st) == 2  # 원래 객체는 그대로


def test_auto_candidates_follow_acoustic_decisions_and_user_decisions_win():
    ac = acoustic([(1.0, 1.3, "candidate"), (2.0, 2.3, "confirmed"), (3.0, 3.3, "rejected")], [(0.0, 1.0), (1.3, 2.0), (2.3, 4.0)])
    c = PT.candidates(ac)
    assert [(s.kind, s.start, s.status) for s in c if s.kind == PT.BREATH] == [("breath", 1.0, "candidate"), ("breath", 2.0, "confirmed"), ("breath", 3.0, "excluded")]
    assert [(s.start, s.end) for s in c if s.kind == PT.PHRASE] == [(1.0, 1.3), (2.0, 2.3)]
    assert c[0].source == "breath/2" or c[1].source == "breath/2"
    # 확정하면서 시각을 고쳐도, 다시 분석해 조금 달라진 후보를 같은 자리로 알아본다
    first = next(s for s in c if s.kind == PT.BREATH)
    st = PT.ProtectState().put(PT.decide(first, PT.CONFIRMED, start=0.9))
    again = PT.candidates(acoustic([(1.02, 1.31, "candidate"), (2.0, 2.3, "confirmed")]))
    eff = PT.effective(st, again)
    assert [(s.start, s.status) for s in eff] == [(0.9, "confirmed"), (2.0, "confirmed")] and eff[0].user_edited
    # 유형을 바꿔도 원래 후보가 다시 나오지 않는다
    assert [s.kind for s in PT.effective(PT.ProtectState().put(PT.decide(first, PT.CONFIRMED, kind=PT.REST)), again)] == ["rest", "breath"]
    # 제외가 음향 탭의 확정보다 우선한다 (나중에 피아노 롤에서 정한 것)
    st = PT.ProtectState().put(PT.decide(again[1], PT.EXCLUDED))
    assert [s.status for s in PT.effective(st, again)] == ["candidate", "excluded"]


def test_outdated_analysis_gives_no_candidates_but_keeps_what_the_user_confirmed():
    c = PT.candidates(acoustic([(1.0, 1.3, "candidate"), (2.0, 2.3, "confirmed")], [(0, 1), (2, 3)], status="stale"))
    assert [(s.start, s.status) for s in c] == [(2.0, "confirmed")]


def test_only_chosen_candidates_are_protected():
    spans = PT.candidates(acoustic([(1.0, 1.3, "candidate"), (2.0, 2.3, "confirmed"), (3.0, 3.3, "rejected")], [(0.0, 1.0), (1.3, 2.0)]))
    pick = lambda **k: [(s.kind, s.start) for s in PT.split_apply(spans, **k)]  # noqa: E731
    assert pick() == [("breath", 2.0)] and pick(confirmed=False) == []
    assert pick(auto_breath=True) == [("breath", 1.0), ("breath", 2.0)]
    assert pick(auto_phrase=True) == [("phrase", 1.0), ("breath", 2.0)]


def test_broken_entries_are_skipped_with_a_warning():
    st = PT.ProtectState((PT.new_span(1, 2),))
    d = PT.to_dict(st)
    d["spans"] += [{"id": "x", "start": 3, "end": 2, "kind": "breath", "status": "confirmed"}, {"id": "y"}, d["spans"][0], None]
    w = []
    assert PT.from_dict(json.loads(json.dumps(d)), w) == st and "4개" in w[0]
    assert PT.from_dict([], w) == PT.ProtectState()


@pytest.fixture
def folder(tmp_path):
    import numpy as np
    import soundfile as sf

    src = tmp_path / "곡.wav"
    sf.write(src, np.zeros(8000), 8000)
    return create_project(src, tmp_path / "프로젝트")


def test_saved_with_project_and_recovery_and_old_projects_get_no_file(folder, tmp_path):
    p = song(0)
    p.audio = AudioRef(str(folder.root / "original.wav"))
    folder.save(p)
    assert not folder.paths.protect_json.exists()  # 정한 것이 없으면 파일을 만들지 않는다
    p.protect = PT.ProtectState().put(PT.new_span(1.0, 1.4, PT.REST))
    folder.save(p)
    q, rep = ProjectFolder(folder.root, folder.meta).load_project()
    assert q.protect == p.protect and not rep.warnings
    PF.save_project(p, str(tmp_path / "복구.amp"))
    assert PF.load_project(str(tmp_path / "복구.amp")).protect == p.protect
    # 다 지우면 빈 목록으로 저장한다 (직전 것은 .bak)
    p.protect = PT.ProtectState()
    folder.save(p)
    assert json.loads(folder.paths.protect_json.read_text(encoding="utf-8"))["spans"] == []


def test_unreadable_file_is_left_alone(folder):
    folder.save(song(0))
    folder.paths.protect_json.write_text('{"schema": "sonatlas.protect", "schema_version": 99, "spans": []}', encoding="utf-8")
    f = ProjectFolder(folder.root, folder.meta)
    q, rep = f.load_project()
    assert q.protect is None and any("보호 구간" in w for w in rep.warnings)
    f.save(q)
    assert '"schema_version": 99' in folder.paths.protect_json.read_text(encoding="utf-8")


def test_harmony_region_spans_round_trip_and_old_format_unchanged():
    reg = region(0)[0]
    d0 = harmony_io.region_to_dict(reg)
    assert "protect" not in d0  # 정한 것이 없으면 0.7.4.1이 쓴 것과 같다
    v1, v2 = reg.voices[0].voice_id, reg.voices[1].voice_id
    reg = replace(reg, protect=PT.ProtectState().put(PT.new_span(11, 11.3, voice_ids=[v1])).put(PT.new_span(12, 12.3)).put(PT.new_span(13, 13.3, voice_ids=[v1, v2])))
    st = HarmonyState((reg,), reg.region_id, 2)
    files = dict(harmony_io.to_members(st))
    back = harmony_io.from_reader(lambda n: files[n], [])
    assert back.regions[0].protect == reg.protect
    assert harmony_io.region_to_dict(reg)["schema_version"] == d0["schema_version"]
    # 성부를 지우거나 합칠 때: 그 성부에만 걸린 구간이 모든 성부의 것이 되지 않는다
    gone = HE.delete_voice(reg, v1).protect
    assert [(s.start, s.voice_ids) for s in gone.spans] == [(12, ()), (13, (v2,))]
    merged = HE.merge_voices(reg, v2, v1).protect
    assert [(s.start, s.voice_ids) for s in merged.spans] == [(11, (v2,)), (12, ()), (13, (v2,))]


def test_project_without_spans_is_default():
    assert Project(score=Score()).protect is None
