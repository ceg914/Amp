"""성부 가사의 발음·후보·사전 (v0.7.6: T70~T73). 모델 없이 글자만으로 돈다.

정답은 코드가 낸 값이 아니라 다음에서 옮겼다: 한국어는 표준 발음법(문화체육관광부 고시, 국립국어원) 조항의 예, 영어 강세와 품사별 발음은 일반 영어 사전에 두루 실린 것,
일본어 소리 바뀜(さんびゃく·ろっぴゃく·はっせん)과 조사 は·へ는 일반 일본어 문법서의 규칙."""

import json

import pytest

from amp.core.errors import EditError
from amp.engine.harmony import voice_lyrics as VLY
from amp.lyrics import attention as AT
from amp.lyrics import guard as GD
from amp.lyrics import io as LIO
from amp.lyrics import pronunciation as P
from amp.lyrics import raw as RAW
from amp.lyrics.model import LyricsState, PronDictEntry
from amp.lyrics.pronunciation import candidates as C
from amp.lyrics.pronunciation import common, english, kanji, numbers


def made(text: str) -> LyricsState:
    return P.sync(GD.set_text(LyricsState(), text))


def said(state) -> str:
    return "".join(state.pronunciation[s.id].text for s in state.text.syllables)


def sid(state, text: str) -> str:
    return next(s.id for s in state.text.syllables if s.text == text)


def labels(state, text: str) -> dict[str, str]:
    return {"".join(c.texts): c.why for c in C.of(state, sid(state, text))}


@pytest.fixture
def en(monkeypatch):
    monkeypatch.undo()  # conftest는 설치된 사전을 끈다. 여기서는 실제 CMUdict로 본다
    path = english.find_installed()
    if path is None:
        pytest.skip("cmudict가 없습니다")
    P.enable_english(path)
    yield
    P.disable_english()


@pytest.fixture
def ja(monkeypatch):
    monkeypatch.undo()
    if not kanji.available() or not P.enable_kanji():
        pytest.skip("fugashi·UniDic이 없습니다")
    yield
    P.disable_kanji()


@pytest.fixture
def shared(tmp_path):
    common.use(tmp_path / "conf" / common.FILE)
    yield tmp_path / "conf" / common.FILE
    common.use(None)


# --- T70: 한국어 ------------------------------------------------------------------------------

STANDARD = {  # 표준 발음법의 예. 어절 사이를 이어 발음한 것도 있다
    "꽃이": "꼬치", "국물": "궁물", "같이": "가치",
    "옷이": "오시", "있어": "이써", "꽃을": "꼬츨", "밭에": "바테", "앞으로": "아프로", "덮이다": "더피다",  # 제13항
    "넋이": "넉씨", "앉아": "안자", "닭을": "달글", "젊어": "절머", "핥아": "할타", "값을": "갑쓸", "없어": "업써",  # 제14항
    "밭 아래": "바다래", "늪 앞": "느밥", "꽃 위": "꼬뒤", "맛없다": "마덥따",  # 제15항
    "놓고": "노코", "쌓지": "싸치", "놓는": "논는", "낳은": "나은", "많아": "마나",  # 제12항
    "굳이": "구지", "미닫이": "미다지", "밭이": "바치", "벼훑이": "벼훌치", "굳히다": "구치다", "묻히다": "무치다",  # 제17항
    "먹는": "멍는", "깎는": "깡는", "흙만": "흥만", "닫는": "단는", "꽃망울": "꼰망울", "밥물": "밤물", "앞마당": "암마당", "없는": "엄는", "책 넣는다": "챙넌는다", "밥 먹는다": "밤멍는다",  # 제18항
    "담력": "담녁", "강릉": "강능", "막론": "망논", "협력": "혐녁", "난로": "날로", "신라": "실라", "칼날": "칼랄", "뚫는": "뚤른",  # 제19·20항
    "국밥": "국빱", "옷고름": "옫꼬름", "밭갈이": "받까리", "옆집": "엽찝", "값지다": "갑찌다"}  # 제23항


def test_t70_standard_pronunciation_examples():
    wrong = {k: said(made(k)) for k, v in STANDARD.items() if said(made(k)) != v}
    assert wrong == {}


LEXICAL = {  # 낱말마다 외워야 하는 소리. 자동으로는 알 수 없어 후보로 내야 한다
    "겉옷": "거돋", "담요": "담뇨", "솜이불": "솜니불", "한여름": "한녀름", "서울역": "서울력", "물약": "물략", "의견란": "의견난", "생산량": "생산냥", "등불": "등뿔", "줄넘기": "줄럼끼",
    "갈등": "갈뜽", "신고": "신고"}


def test_t70_words_the_rules_cannot_know_are_offered_not_forced():
    for word, right in LEXICAL.items():
        st = made(word)
        got = labels(st, word[0])
        assert right in got or said(st) == right, (word, got)
        assert RAW.original(st) == word
    st = made("사랑")
    assert C.of(st, sid(st, "사")) == []  # 고를 것이 없으면 후보를 만들지 않는다


def test_t70_choosing_a_candidate_is_manual_and_keeps_the_text():
    st = made("  담요를   덮고\n나의 집")
    c = next(c for c in C.of(st, sid(st, "담")) if "".join(c.texts).startswith("담뇨"))
    new = C.apply(st, c)
    assert said(new).startswith("담뇨") and all(new.pronunciation[i].user_edited for i in c.ids) and new.pronunciation[c.ids[1]].ipa == "njo"
    assert RAW.original(new) == "  담요를   덮고\n나의 집" and new.text is st.text
    again, _n, kept = P.regenerate(new)
    assert said(again).startswith("담뇨") and kept == len(c.ids)
    assert said(P.reset(new, c.ids)) == said(st)
    assert {"나에", "나이"} <= labels(st, "나").keys()  # 조사 '의'
    with pytest.raises(EditError):
        C.apply(GD.lock(st, [sid(st, "요")]), c)


# --- T71: 일본어 ------------------------------------------------------------------------------


def test_t71_morae_are_not_syllables_or_notes():
    parts = lambda t: [s.text for s in made(t).text.syllables]  # noqa: E731
    assert parts("きゃく") == ["きゃ", "く"] and parts("きやく") == ["き", "や", "く"]
    assert parts("がっこう") == ["が", "っ", "こ", "う"] and parts("しんぶん") == ["し", "ん", "ぶ", "ん"] and parts("コーヒー") == ["コ", "ー", "ヒ", "ー"]
    ipa = lambda t: [e.ipa for e in made(t).pronunciation.values()]  # noqa: E731
    assert ipa("きゃく")[0] == "kʲa" and ipa("きやく")[:2] == ["ki", "ja"]
    st = made("さんぽ さんか さんた")
    assert [st.pronunciation[s.id].ipa for s in st.text.syllables if s.text == "ん"] == ["m", "ŋ", "n"]  # 뒤 소리에 따라 바뀌는 ん


def test_t71_particles_and_long_vowels_are_candidates():
    st = made("きみは")
    assert "ワ" in labels(st, "は") and st.pronunciation[sid(st, "は")].status == "uncertain"
    st = made("とうきょう")
    assert labels(st, "う")["オ"].startswith("앞소리를 늘여")
    st = made("うた")
    assert C.of(st, sid(st, "う")) == []


def test_t71_kanji_readings(ja):
    st = made("明日も君へ")
    got = labels(st, "明")
    assert {"アス", "アシタ", "ミョウニチ"} <= got.keys()  # 어느 것이 맞는지는 노래마다 다르다
    c = next(c for c in C.of(st, sid(st, "明")) if "".join(c.texts) == "アシタ")
    new = C.apply(st, c)
    assert [new.pronunciation[i].text for i in c.ids] == ["アシタ", ""] and new.text is st.text
    st = made("名前")
    assert any(c.texts == ("ナ", "マエ") for c in C.of(st, sid(st, "名")))  # 글자마다 나눌 근거가 하나뿐이면 나눈다
    assert "ワタシ" in labels(made("私の声"), "私")


# --- T72: 영어와 섞어 쓴 가사 ----------------------------------------------------------------------


def test_t72_english_syllable_ipa_and_stress(en):
    st = made("the record")
    rec = [c for c in C.of(st, sid(st, "re"))]
    ipas = {".".join(c.ipas) for c in rec}
    assert "ˈɹɛ.kɚd" in ipas and any(i.endswith("ˈkɔɹd") for i in ipas)  # 명사 / 동사
    assert AT.SEVERAL in AT.of(st, [])[sid(st, "re")]
    st = made("read the apple")
    assert {"ɹid", "ɹɛd"} <= labels(st, "read").keys()
    assert "이 문맥" in labels(st, "the")["ði"] and "이 문맥" not in labels(made("the sky"), "the")["ði"]
    st = made("don’t don't")  # 둥근 따옴표로 붙여 넣은 줄임말
    assert [e.text for e in (st.pronunciation[s.id] for s in st.text.syllables)] == ["doʊnt", "doʊnt"]
    st = made("Sonatlas")
    assert all(AT.NO_PRON in w for w in AT.of(st, []).values()) and "사전에 없는" in st.pronunciation[st.text.syllables[0].id].notes[0]


def test_t72_language_of_one_word(en):
    st = made("사랑 sakura love")
    s = sid(st, "sa")
    new = P.set_language(st, [s], "ja")
    assert new.pronunciation[s].status == "unavailable" and new.pronunciation[s].language == "ja"
    assert new.pronunciation[sid(new, "love")] == st.pronunciation[sid(st, "love")] and new.text is st.text  # 다른 말은 그대로
    assert labels(new, "sa") == {"サクラ": "로마자 일본어(헵번식)"}
    back = LIO.state_from_dicts(json.loads(json.dumps(LIO.lyrics_to_dict(new))), LIO.alignment_to_dict(new), [])
    assert back.guard.langs == new.guard.langs and back.pronunciation == new.pronunciation
    assert P.set_language(new, [s], "").pronunciation == st.pronunciation


def test_t72_numbers_and_letters_keep_the_text(en):
    st = made("3번 불러 TV")
    three = sid(st, "3")
    assert st.pronunciation[three].status == "unavailable"  # 자동으로 정하지 않는다
    got = labels(st, "3")
    assert {"삼", "세", "サン", "θɹi"} <= got.keys()
    c = next(c for c in C.of(st, three) if c.texts == ("세",))
    new = C.apply(st, c)
    assert new.text.text == "3번 불러 TV" and new.pronunciation[three].text == "세"
    assert "".join(x.reading for x in VLY.readable(new).text.syllables[:1]) == "se"  # 정렬도 고른 소리로 한다
    assert {"tivi", "티브이"} <= labels(st, "TV").keys()


def test_t72_number_readings():
    get = lambda n, lang: [r for lg, r, _w in numbers.readings(n) if lg == lang]  # noqa: E731
    assert get("300", "ja")[0] == "サンビャク" and get("600", "ja")[0] == "ロッピャク" and get("8000", "ja")[0] == "ハッセン" and get("3000", "ja")[0] == "サンゼン"
    assert get("20", "ko")[:3] == ["이십", "스물", "스무"] and get("11000", "ko")[0] == "만천" and get("21", "en")[0] == "twenty one"
    assert get("010", "ko") == ["공일공"] and numbers.readings("1.5") == []


# --- T73: 사용자 사전 ----------------------------------------------------------------------------


def entry(key: str, text: str, **kw) -> PronDictEntry:
    return PronDictEntry(key, text, **kw)


def test_t73_order_is_hand_then_project_then_common(shared):
    st = made("소나 소나 소나")
    one, two, three = [w.syllables for w in st.text.lines[0].words]
    st = P.set_user(st, one[0].id, "쏘")
    p = P.plan(st, common=[entry("소나", "초나"), entry("소", "조", scope="syllable")])
    assert [p.state.pronunciation[w[0].id].text for w in (one, two, three)] == ["쏘", "초", "초"] and p.kept == 1  # 직접 정한 것은 그대로
    assert [(c.before, c.after, c.why) for c in p.changes] == [("소", "초", "사용자 공통 사전")] * 2
    p = P.plan(st, common=[entry("소", "조", scope="syllable")])
    assert [p.state.pronunciation[w[0].id].text for w in (one, two, three)] == ["쏘", "조", "조"]
    q = P.plan(p.state, project=[entry("소나", "보나")])
    assert [q.state.pronunciation[w[0].id].text for w in (one, two, three)] == ["쏘", "보", "보"]  # 프로젝트의 단어 항목이 공통의 음절 항목을 이긴다
    assert said(P.plan(q.state, project=[], common=[]).state) == "쏘나소나소나"  # 항목을 빼면 원래 발음


def test_t73_common_dictionary_changes_nothing_until_recalculated(shared):
    common.save([entry("소나", "보나", source="직접 입력")])
    old = made("소나 바다")
    new = P.sync(common.adopt(LyricsState(), GD.set_text(LyricsState(), "소나 바다")))
    assert said(new) == "보나바다" and [e.key for e in new.guard.common] == ["소나"]  # 새로 넣은 말에는 지금 사전을 쓴다
    common.save([entry("소나", "도나"), entry("바다", "파다")])
    assert said(P.sync(new)) == "보나바다" and common.outdated(new)  # 공통 사전이 바뀌어도 열려 있는 가사는 그대로다
    more = GD.set_text(new, "소나 바다 소나무")
    assert said(P.sync(common.adopt(new, more))) == "보나바다소나무"  # 새 말을 넣어도 있던 말의 발음은 그대로
    p = P.plan(new, common=common.entries())
    assert said(p.state) == "도나파다" and not common.outdated(p.state)
    back = LIO.state_from_dicts(json.loads(json.dumps(LIO.lyrics_to_dict(p.state))), LIO.alignment_to_dict(p.state), [])
    assert back.guard.common == p.state.guard.common and said(P.sync(back)) == "도나파다"  # 다른 컴퓨터에서 열어도 같다
    assert "common_dictionary" not in LIO.guard_to_dict(old)


def test_t73_only_the_words_concerned_change_and_no_model_is_needed(shared):
    st = made("소나 바다 하늘")
    p = P.plan(st, project=[entry("바다", "파다"), entry("없는말", "없는말")])
    assert {c.word for c in p.changes} == {"바다"} and p.state.text is st.text and p.state.alignment is st.alignment
    unchanged = [s.id for s in st.text.syllables if s.text in "소나하늘"]
    assert all(p.state.pronunciation[i] == st.pronunciation[i] for i in unchanged)
    locked = GD.lock(st, [sid(st, "바")])
    q = P.plan(locked, project=[entry("바다", "파다")])
    assert q.state.pronunciation[sid(st, "바")].text == "바" and q.kept == 1
    assert [s.reading for s in VLY.readable(p.state).text.syllables] == [s.reading for s in st.text.syllables]  # 정렬 입력이 같아 정렬도 다시 하지 않는다


def test_t73_entry_remembers_source_and_previous_reading(tmp_path):
    from amp.lyrics.pronunciation import dictionary as D

    d = D.PronDictionary.of([entry("소나", "보나", source="직접 입력")]).add(entry("소나", "도나", language="ko", source="음절에서 고침"))
    e = d.word("소나")
    assert (e.before, e.source, e.language, e.scope) == ("보나", "음절에서 고침", "ko", "word")
    D.save(tmp_path / "d.json", d)
    assert D.read(tmp_path / "d.json").as_tuple() == d.as_tuple()
    st = P.plan(made("소나"), project=d.as_tuple()).state
    assert LIO.state_from_dicts(LIO.lyrics_to_dict(st), LIO.alignment_to_dict(st), []).pron_dictionary == d.as_tuple()


def test_t73_broken_common_file_is_kept_and_backup_is_used(shared):
    common.save([entry("가", "나")])
    common.save([entry("가", "다")])
    shared.write_bytes(b"{broken")
    assert "읽지 못했습니다" in common.use(shared) and [e.text for e in common.entries()] == ["나"]
    common.save([entry("가", "라")])
    assert [e.text for e in common.entries()] == ["라"] and [p.read_bytes() for p in shared.parent.glob("*.broken-*")] == [b"{broken"]


def test_attention_lists_what_is_missing():
    st = made("3번 나의")
    why = AT.of(st, [])
    assert why[sid(st, "3")] == [AT.NO_TIME, AT.NO_PRON] and AT.UNSURE in why[sid(st, "의")]
    assert sid(st, "3") not in AT.of(GD.lock(st, [sid(st, "3")]), [])
