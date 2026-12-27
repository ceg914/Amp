"""사전을 고쳤을 때 관련된 발음과 거기서 나온 것만 바뀌는지 (v0.7.7: T97). 언어마다 규칙의 예외를 사전으로 고친다.

작업 프로세스 대신 부른 명령을 세는 대역을 쓴다. 정렬의 확률 계산(emissions)은 소리에만 달려 있어 사전이 바뀌어도 보관한 것을 다시 쓴다."""

from dataclasses import replace

import pytest

from amp.engine.harmony import voice_input as VI
from amp.engine.harmony import voice_lyrics as VLY
from amp.lyrics import engine as LE
from amp.lyrics import guard as GD
from amp.lyrics import ops
from amp.lyrics import phones as PH
from amp.lyrics import pronunciation as P
from amp.lyrics.model import LyricsState, PronDictEntry
from tests.test_lyrics import FakeRunner
from tests.test_voice_lyrics import START, mapping, options, readings, region, sep  # noqa: F401 - 고정 자료

# 언어, 가사, 고칠 말, 새 발음, 그 말에 든 글자. 받침·연음, 장음·촉음·요음, 축약
CASES = [("ko", "밭이 넓다 꽃길", "넓다", "넙따", "넓다"), ("ja", "きょう がっこう とおい", "がっこう", "がっこお", "がっこう"), ("en", "don't believe her", "believe", "bilivu", "believe")]


def timed(text):
    st = P.sync(GD.set_text(LyricsState(), text))
    return ops.set_times(st, {s.id: (START + 0.6 * k, START + 0.6 * k + 0.5) for k, s in enumerate(st.text.syllables)})


@pytest.mark.parametrize("lang, text, key, new, letters", CASES, ids=[c[0] for c in CASES])
def test_t97_only_the_edited_word_changes(lang, text, key, new, letters):
    st = timed(text)
    marked = st
    for s in st.text.syllables:  # 음절마다 음소 시각을 하나씩 손으로 넣는다
        n = len(PH.symbols_of(st, s.id)[0])
        if n > 1:
            t = st.alignment.timing(s.id)
            marked = PH.set_edge(marked, s.id, 0, t.start + 0.1)
    p = P.plan(marked, project=[PronDictEntry(key, new, source="직접 입력")])
    word = {s.id for ln in st.text.lines for w in ln.words if "".join(x.text for x in w.syllables) == letters for s in w.syllables}
    changed = {s.id for s in st.text.syllables if p.state.pronunciation[s.id] != marked.pronunciation[s.id]}
    assert word and changed and changed <= word and p.state.text is marked.text and p.state.alignment is marked.alignment
    assert p.state.guard.phones == marked.guard.phones  # 음소 시각은 지우지 않는다
    stale = {s.id for s in st.text.syllables if PH.problem(p.state, s.id)}
    assert not {s.id for s in st.text.syllables if PH.problem(marked, s.id)} and stale <= word  # 맞지 않게 된 것은 고친 말의 것뿐이다
    back = P.plan(p.state, project=[]).state
    assert {k: (e.text, e.ipa) for k, e in back.pronunciation.items()} == {k: (e.text, e.ipa) for k, e in marked.pronunciation.items()} and not [s.id for s in st.text.syllables if PH.problem(back, s.id)]


def test_t97_no_model_runs_again_after_a_dictionary_edit(region, sep, tmp_path):  # noqa: F811
    st = GD.set_text(LyricsState(), "가나 다라")
    r = region.with_voice(replace(region.voices[0], lyrics=st))
    inp = VI.resolve(r, r.voices[0].voice_id, sep, mapping(r))
    run = FakeRunner(readings(st), [1.0, 2.0, 4.0, 5.0], 10.0)
    eng = LE.LyricsEngine(run)
    first = VLY.align(inp, r.voices[0], r, options(tmp_path), engine=eng)
    assert run.calls == ["emissions", "ctc_align"]
    new = P.plan(first.lyrics, project=[PronDictEntry("다라", "타라")]).state
    assert run.calls == ["emissions", "ctc_align"] and new.alignment is first.lyrics.alignment  # 사전만 고쳐서는 아무 작업도 돌지 않는다
    again = VLY.align(inp, replace(r.voices[0], lyrics=new), r, options(tmp_path), engine=eng)
    assert run.calls == ["emissions", "ctc_align", "ctc_align"] and again.raw["times"].keys() == first.raw["times"].keys()  # 다시 맞춰도 소리 계산은 한 번뿐이고 인식과 분리는 없다
