"""v0.8.6: 기록과 로그에 가사가 새지 않는다 (T130). 시험용 문장은 직접 썼다."""

from __future__ import annotations

import io
import json
import logging
import traceback

import pytest

from amp.core import privacy as P
from amp.devtools import case_record as R

KO = "보라색 우산을 접어 둔 채"
EN = "purple umbrellas never listen twice"
SECRET = (KO, EN)


def leaked(text: str) -> bool:
    """시험용 문장이 남았나. 붙여 쓴 것, 따옴표와 쉼표로 나눈 것, \\uXXXX 로 적은 것, 줄을 나눈 것을 모두 푼다."""
    return bool(P.grams([text]) & P.grams(SECRET))


SHAPES = {
    "그대로": lambda s: s,
    "따옴표": lambda s: f"'{s}' \"{s}\"",
    "repr": repr,
    "음절 목록": lambda s: repr(list(s.replace(" ", "")) if s == KO else s.split()),
    "줄바꿈": lambda s: s.replace(" ", "\n"),
    "이스케이프 줄바꿈": lambda s: repr(s.replace(" ", "\n")),
    "json": lambda s: json.dumps({s: [s]}),
    "json 원문": lambda s: json.dumps({"a": s}, ensure_ascii=False),
    "가운뎃점": lambda s: s.replace(" ", " · "),
}


@pytest.fixture
def song(monkeypatch):
    class Owner:
        pass

    monkeypatch.setattr(P, "_watched", [])
    o = Owner()
    P.watch(o, lambda _o: list(SECRET))
    return o


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("text", SECRET, ids=["ko", "en"])
def test_log_hides_known_lyrics(song, shape, text):
    made = f"잠근 음절이 바뀝니다: {SHAPES[shape](text)}. 잠금을 풀고 다시 하세요."
    assert leaked(made)  # 거르기 전에는 남아 있어야 시험이 뜻이 있다
    out = P.mask(made)
    assert not leaked(out)
    assert "잠근 음절이 바뀝니다" in out and "다시 하세요" in out


def _log(fn, level=logging.DEBUG) -> str:
    buf = io.StringIO()
    h = logging.StreamHandler(buf)
    h.setFormatter(P.LogFormatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    lg = logging.getLogger("amp.test.privacy")
    lg.setLevel(level)
    lg.propagate = False
    lg.addHandler(h)
    try:
        fn(lg)
    finally:
        lg.removeHandler(h)
    return buf.getvalue()


@pytest.mark.parametrize("make", [lambda s: KeyError(s), lambda s: ValueError(f"bad token {s!r}"), lambda s: RuntimeError(f"line 1\n{s!r}\nline 3"), lambda s: TypeError(json.dumps([s]))], ids=["KeyError", "ValueError", "여러 줄", "json"])
@pytest.mark.parametrize("text", SECRET, ids=["ko", "en"])
def test_unexpected_exceptions_hide_text_not_yet_in_project(monkeypatch, make, text):
    """아직 프로젝트에 없는 글(인식 결과를 읽다가 난 오류)은 따옴표로 찾는다."""
    monkeypatch.setattr(P, "_watched", [])

    def run(lg):
        try:
            raise make(text)
        except Exception:  # noqa: BLE001
            lg.exception("작업 실패: %s", "가사 정렬")
            lg.error("%s 실패: %s\n%s", "가사 정렬", "예상하지 못한 오류", traceback.format_exc())

    out = _log(run)
    assert "작업 실패: 가사 정렬" in out and "Error" in out and "test_privacy.py" in out
    assert not leaked(out)


def test_debug_log_and_chained_exceptions(song):
    def run(lg):
        lg.debug("조각 %r 점수 %.2f", KO, 0.5)
        try:
            try:
                raise KeyError(KO)
            except KeyError as e:
                raise ValueError(EN) from e
        except ValueError:
            lg.exception("맞추기 실패")

    out = _log(run)
    assert not leaked(out) and "점수 0.50" in out and "KeyError" in out and "ValueError" in out


def test_file_errors_keep_what_helps(monkeypatch):
    monkeypatch.setattr(P, "_watched", [])
    monkeypatch.setattr(P.os.path, "expanduser", lambda p: "/home/someone")
    text = "Traceback (most recent call last):\nFileNotFoundError: [Errno 2] No such file or directory: '/home/someone/SONATLAS Projects/a/project.json'"
    out = P.mask(text)
    assert "someone" not in out and "~/SONATLAS Projects/a/project.json" in out
    assert P.mask("분석: 음절 38개를 정렬했습니다 (12.3초)") == "분석: 음절 38개를 정렬했습니다 (12.3초)"


def test_formatter_never_prints_when_filter_breaks(monkeypatch):
    monkeypatch.setattr(P, "mask", lambda *_a, **_k: 1 / 0)
    out = _log(lambda lg: lg.error("가사: %s", KO))
    assert not leaked(out) and "거르기 실패 ZeroDivisionError" in out


# --- 평가 기록 -----------------------------------------------------------------------------------

GOOD = {"case": "N-seal/007", "n": 38, "over_1s": 3, "p95": 0.41, "device": "cpu", "missing": None, "ok": True, "sha": "a3f9c2d1", "갈래": {"반복 후렴 이동": 2}}
LABELS = {"갈래", "반복 후렴 이동"}


def test_record_accepts_only_allowed_shapes(tmp_path):
    f = R.save(tmp_path / "a.json", GOOD, LABELS)
    assert json.loads(f.read_text(encoding="utf-8")) == GOOD


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("text", SECRET, ids=["ko", "en"])
@pytest.mark.parametrize("where", ["값", "키", "깊은 목록", "깊은 키"])
def test_record_refuses_lyrics_and_keeps_old_file(tmp_path, shape, text, where):
    f = R.save(tmp_path / "a.json", GOOD, LABELS)
    s = SHAPES[shape](text)
    bad = {"값": {"text": s}, "키": {s: 1}, "깊은 목록": {"rows": [{"n": 1, "x": [1, s]}]}, "깊은 키": {"by": {"a": {s: {"n": 1}}}}}[where]
    with pytest.raises(R.Refused) as e:
        R.save(f, GOOD | bad, LABELS)
    assert not leaked(str(e.value)) and not leaked(repr(e.value)) and "허용하지 않은 글이" in str(e.value)
    assert json.loads(f.read_text(encoding="utf-8")) == GOOD and [p.name for p in tmp_path.iterdir()] == ["a.json"]


@pytest.mark.parametrize("glue", ["_", "-", ",", ".", "/"])
def test_record_refuses_glued_english(glue):
    assert R.problems({"id": EN.replace(" ", glue)})
    assert not R.problems({"id": "whisper-large-v3-turbo", "m": "w2v-bert-2.0-music-lyrics-ctc", "t": "2026-12-29T19:05:29+00:00", "f": "docs/eval_v100/results/pins.json"})


def test_failure_snapshot_has_no_message():
    try:
        raise ValueError(f"{KO} / {EN}")
    except ValueError as e:
        d = R.failure(e)
    R.check(d)
    assert d["failed"] == "ValueError" and d["at"].startswith("test_privacy.py:") and not leaked(json.dumps(d, ensure_ascii=False))


def test_windows_check_scrub_uses_same_filter(song):
    from amp.devtools.m0tet_check import _failure, scrub

    d = scrub({"detail": f"음절 {KO!r}", KO: 1, "rows": [_failure(KeyError(EN))]})
    assert not leaked(json.dumps(d, ensure_ascii=False)) and not leaked(json.dumps(d))
