"""채점기 자체의 시험 (v0.7.6). 답을 손으로 셀 수 있는 짧은 예만 쓴다."""

import pytest

from amp.devtools import voice_lyrics_scores as S


def test_rates_count_numerators_and_denominators():
    r = S.text_rates("ko", "너의 이름을, 본다", "너의 이름은 본다")
    assert (r["CER 정규화"].errors, r["CER 정규화"].total) == (1, 7) and (r["CER 원문"].errors, r["CER 원문"].total) == (2, 10)
    r = S.text_rates("en", "Open the window, now.", "open the widow")
    assert (r["WER 정규화"].errors, r["WER 정규화"].total) == (2, 4) and r["WER 원문"].errors == 3  # Open→open, window,→widow, now. 빠짐
    r = S.text_rates("ja", "窓を開けて", "マドヲアケテ", "まどをあけて", "マドヲアケテ")
    assert r["CER 정규화"].errors > 4 and r["CER 읽기"].errors == 0
    assert S.Rate().text() == "정보 없음" and (S.Rate(1, 0, 0, 4) + S.Rate(0, 1, 0, 4)).text() == "25.0% (2/8)"


def test_edit_kinds_and_kana():
    assert S.edits("abcd", "abxd") == (1, 0, 0) and S.edits("abcd", "abd") == (0, 1, 0) and S.edits("abd", "abcd") == (0, 0, 1) and S.edits("", "ab") == (0, 0, 2)
    assert S.kana("オーイ") == S.kana("おおい") and S.kana("を") == S.kana("お") and S.kana("きゃ") != S.kana("きや")


def test_times_keep_the_missing_ones():
    t = S.Times([0.01, -0.06, 0.2], 1) + S.Times([0.0], 0)
    r = t.row()
    assert r["조각"] == 5 and r["찾지 못함"] == 1 and r["±50ms"] == "2/5" and r["±100ms"] == "3/5" and r["중앙값(ms)"] == 35
    assert S.Times([], 3).row() == {"조각": 3, "찾지 못함": 3}


def test_pieces_follow_the_letters():
    assert S.pieces(["Open", "the"], ["O", "pen", "the"]) == [[0, 1], [2]]
    assert S.pieces(["鳴っ", "て"], ["鳴", "っ", "て"]) == [[0, 1], [2]]
    with pytest.raises(ValueError):
        S.pieces(["가"], ["나"])


def test_links():
    r = S.Links.of({(0, "a"), (1, "b"), (1, "c")}, {(0, "a"), (1, "b"), (2, "c"), (2, "d")}).row()
    assert r == {"정밀도": "0.500 (2/4)", "재현율": "0.667 (2/3)", "F1": "0.571"}
