"""실제 녹음 등록 도구 v2 (docs/eval_v080/register.py, T90). 모델을 부르지 않는다. 짧은 합성음으로 검사와 변환, 표시한 정답을 빼고 세는 것만 본다."""

import copy
import importlib.util
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

HERE = Path(__file__).resolve().parents[1] / "docs" / "eval_v080"
MINE = ("cases", "cases8", "evaluate", "score", "score8", "real_scene")


@pytest.fixture
def R(monkeypatch):
    monkeypatch.setattr(sys, "path", [str(HERE), str(HERE.parent / "eval_v076"), *sys.path])
    for m in MINE:
        monkeypatch.delitem(sys.modules, m, raising=False)
    spec = importlib.util.spec_from_file_location("eval_v080_register", HERE / "register.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    yield m
    for m in MINE:
        sys.modules.pop(m, None)


@pytest.fixture
def reg(tmp_path):
    sr, rng = 44100, np.random.default_rng(1)
    a, b, c = (np.repeat(rng.random(12) > 0.4, sr // 2) * rng.standard_normal(6 * sr) * 0.1 for _ in range(3))
    for name, y in (("mix", a + b), ("위", a), ("아래", b), ("다른", c)):
        sf.write(tmp_path / f"{name}.wav", y.astype(np.float32), sr, subtype="FLOAT")
    (tmp_path / "줄.csv").write_text("시작,끝,가사,읽기,언어,표시\n2.0,3.0,새 노래,,ko,\n3.2,4.0,blue sky,,en,불확실\n", encoding="utf-8-sig")
    (tmp_path / "음절.csv").write_text("시작,끝,글자,음높이,발성 끝,표시\n2.0,2.3,새,60,2.25,\n2.3,2.6,노,62 64,,긴모음\n2.6,3.0,래,65,,끝불확실\n3.2,3.6,blue,60,,\n3.6,4.0,sky,60,,\n", encoding="utf-8-sig")
    (tmp_path / "빈곳.csv").write_text("시작,끝,종류\n4.2,4.8,숨\n", encoding="utf-8-sig")
    return {"version": 2, "songs": [{"song": "곡01", "split": "dev", "original": "녹음01", "permission": "직접 만든 소리", "in_training": "no", "texture": "다른 가사", "mix": "mix.wav", "start": 1.0, "end": 5.0,
                                     "voices": [{"name": "위", "singer": "가수01", "stem": "위.wav", "offset": 0.0, "language": "mix", "lines": "줄.csv", "syllables": "음절.csv", "empty": "빈곳.csv"},
                                                {"name": "아래", "singer": "가수02", "stem": "아래.wav", "offset": 0.0}]}]}


def test_example_files_pass_their_own_reader_and_nothing_is_overwritten(R, tmp_path):
    R.init(tmp_path / "자료")
    d = tmp_path / "자료"
    assert json.loads((d / "songs.json").read_text(encoding="utf-8")) == {"version": 2, "songs": []} and (d / ".gitignore").read_text() == "*\n"
    v = {"language": "ko", "lines": "줄_예시.csv"}
    x, _said, note = R.voice_of(R.base(), v, d, 0.0, 20.0)
    assert len(x.lines) == 2 and note["lines"] == {"1": ["불확실"]}
    with pytest.raises(SystemExit):
        R.init(d)


def test_marks_languages_and_the_end_of_voice_reach_the_truth(R, reg, tmp_path):
    assert [x for x in R.check(reg, tmp_path) if x[0] == "오류"] == []
    name = R.build(reg, tmp_path, tmp_path / "작업", "dev")
    d = tmp_path / "작업" / name / "00"
    a, b = pickle.loads((d / "voices.pkl").read_bytes())  # noqa: S301 - 방금 만든 파일
    assert [(x[0], x[1]) for x in a.lines] == [("ko", "새 노래"), ("en", "blue sky")] and a.empty == [("breath", pytest.approx(3.2), pytest.approx(3.8))] and b.empty[0][0] == "hum"
    assert [round(s.voiced_end, 2) for s in a.sounds[:2]] == [1.25, 1.6]
    m = json.loads((d / "marks.json").read_text(encoding="utf-8"))
    assert m["texture"] == "다른 가사" and m["voices"]["0"]["lines"] == {"1": ["불확실"]}
    assert m["voices"]["0"]["sounds"] == {"1": ["긴모음"], "2": ["끝불확실"], "3": ["불확실"], "4": ["불확실"]}  # 불확실한 줄의 음절도 뺀다


@pytest.mark.parametrize(("change", "word"), [
    (lambda s, d: s.update(texture="합창"), "texture"), (lambda s, d: s.update(permission=""), "permission"), (lambda s, d: s["voices"][0].update(language="fr"), "language"),
    (lambda s, d: (d / "빈곳.csv").write_text("2.5,2.9,숨\n", encoding="utf-8"), "겹칩니다"), (lambda s, d: (d / "빈곳.csv").write_text("4.2,4.8,박수\n", encoding="utf-8"), "종류"),
    (lambda s, d: (d / "줄.csv").write_text("2.0,3.0,새 노래,,ko,몰라\n3.2,4.0,blue sky,,en,\n", encoding="utf-8"), "모르는 표시"),
    (lambda s, d: (d / "줄.csv").write_text("2.0,3.0,새 노래,,,\n3.2,4.0,blue sky,,en,\n", encoding="utf-8"), "언어"),
    (lambda s, d: (d / "음절.csv").write_text("2.0,2.3,새,60,2.9,\n2.3,2.6,노,62,,\n2.6,3.0,래,65,,\n3.2,3.6,blue,60,,\n3.6,4.0,sky,60,,\n", encoding="utf-8"), "발성 끝")])
def test_bad_registration_is_stopped(R, reg, tmp_path, change, word):
    change(reg["songs"][0], tmp_path)
    assert any(level == "오류" and word in why for level, _w, why in R.check(reg, tmp_path)), R.check(reg, tmp_path)


def test_a_singer_or_a_file_in_both_splits_is_stopped(R, reg, tmp_path):
    two = copy.deepcopy(reg["songs"][0]) | {"song": "곡02", "split": "final", "original": "녹음02"}
    reg["songs"].append(two)
    said = " ".join(x[2] for x in R.check(reg, tmp_path) if x[0] == "오류")
    assert "같은 합창 파일이 dev와 final에" in said and "가수 '가수01'의 녹음이 dev와 final에" in said


def test_uncertain_truth_is_left_out_and_counted(R, reg, tmp_path):
    """모델 대신 정답과 같은 결과를 적어 두고 채점한다. 불확실한 줄·음절·끝은 분모에 없다."""
    from amp.lyrics import draft as DR
    from amp.lyrics import ops
    from amp.lyrics.model import Alignment, LyricsState, SyllableTiming

    work = tmp_path / "작업"
    name = R.build(reg, tmp_path, work, "dev")
    import score8

    text = ops.make_text("새 노래\nblue sky", "ko")
    times = [(1.02, 1.3), (1.3, 1.6), (1.6, 2.0), (2.2, 2.6), (2.6, 3.0)]
    al = Alignment(timings={s.id: SyllableTiming(a, b, 0.9, "model") for s, (a, b) in zip(text.syllables, times, strict=True)})
    draft = lambda kind, st: DR.to_dict(DR.new(kind, region_id="region_001", voice_id="voice_0", voice_name="위", start=0.0, end=4.0, input={}, axis={}, lyrics=st))  # noqa: E731
    got = {"asr": draft(DR.ASR, LyricsState()), "asr_s": 1.0, "align": draft(DR.ALIGN, LyricsState(text=text, alignment=al))}
    (work / name / "00" / "result.json").write_text(json.dumps({"map": {}, "drafts": {"T0": got}}, ensure_ascii=False), encoding="utf-8")
    o = score8.score(work, name)
    assert o["uncertain"] == {"lines": 1, "sounds": 2} and {r["way"] for r in o["lines"]} == {"B"} and len(o["lines"]) == 1
    t = score8.summary(o)["time"]
    assert t["B · ko · start"]["n"] == 3 and t["B · ko · end"]["n"] == 2
    assert "긴모음" in R.report(o) and "줄 1개, 음절 2개" in R.report(o)


def test_run_step_uses_the_new_evaluator_after_the_old_reader(R):
    """검사가 v0.7.6의 도구를 부르고 나면 그 폴더가 찾는 길의 맨 앞에 온다. 그 뒤에도 v0.8.0의 채점기를 써야 한다."""
    R.base()
    sys.path.insert(0, str(HERE.parent / "eval_v076"))
    got = R.runner()
    assert Path(got.__file__).parent == HERE and got.OLD.NEW is got


def test_run_step_reaches_the_evaluator_with_every_setting(R, tmp_path, monkeypatch):
    """평가 도구가 읽는 칸이 등록 쪽에서 빠지면 실제 실행 도중에 멈춘다. 모델을 부르는 곳만 막고 끝까지 간다."""
    E = R.runner()  # noqa: N806
    ns, seen = R.options(E, tmp_path, "real_dev", ["C"], tmp_path / "m"), []
    monkeypatch.setattr(E.OLD, "run", lambda a: seen.append((a.split, a.way, a.models, a.tag, a.scene)))
    from amp.engine.harmony import voice_lyrics as VLY
    monkeypatch.setattr(VLY, "risky", VLY.risky)  # run이 바꿔 끼우는 것을 되돌린다
    E.run(ns)
    assert seen == [("real_dev", ["C"], tmp_path / "m", "", None)]
