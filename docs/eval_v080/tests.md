# T81~T108: 시험, 실제 실행 여부, 결과 파일

번호는 명세 그대로다. T01~T80과 겹치지 않아 새로 배정한 것이 없다. '실제'는 실제 가중치나 실제 파일로 돌렸다는 뜻이고, '모의'는 흉내 낸 모델이나 작은 무작위 모델이다. 모의 통과를 실제 통과로 세지 않는다.

| 번호 | 항목 | 자동 시험 | 실제 실행 | 결과 | 판정 |
|---|---|---|---|---|---|
| T81 | 재시도 한도 | `tests/test_lyrics_budget.py` | 실제 Whisper, 입력 여섯 가지 | [timing.md](timing.md) | 통과. 낮은 신뢰도 237 → 42초, 같은 줄 9번 195 → 42초, 다시 디코딩 71 → 8번과 48 → 10번 |
| T82 | 멈춘 추론 중단 | `tests/test_lyrics_budget.py::test_a_hung_call_ends_even_while_progress_keeps_coming` | 모의(돌아오지 않는 호출). 실제 Whisper는 도는 도중에 끊음 | [timing.md](timing.md) | 통과 (모의). 실제 모델이 스스로 멈춘 경우는 만들지 못함 |
| T83 | 취소 후 재실행 | `…::test_cancel_timeout_and_failure_are_told_apart_and_the_next_run_works` | 실제 Whisper | [timing.md](timing.md), [device_linux.txt](device_linux.txt) | 통과. 둘째 성부에서 취소하면 첫 성부의 초안은 남고, 다시 실행하면 두 성부가 모두 끝남 |
| T84 | 다중 성부 오류 격리 | `tests/test_voice_lyrics.py::test_t84_a_voice_that_hangs_or_breaks_does_not_touch_the_others` | 모의 | | 통과 (모의) |
| T85 | 무가사 오인식 | `tests/test_line_check.py` | 실제 | [false_lyrics.md](false_lyrics.md) | **부분**. 표시는 되지만 실가창의 쉼에 붙은 말 11개 가운데 8개를 처음에 고름 |
| T86 | 정상 반복 문구 보호 | `tests/test_line_check.py::test_a_phrase_that_was_really_sung_is_picked_and_an_invented_one_is_not`, `…::test_repeated_chorus_is_kept_unless_the_sound_disagrees` | 실제 | [false_lyrics.md](false_lyrics.md) | **부분**. 시험은 통과. 실제 자료의 초안에는 되살릴 문구가 없어 효과를 재지 못함 |
| T87 | 깨진 문자 경고 | `…::test_broken_letters_are_named_and_left_as_they_are` | 모의 초안 | [false_lyrics.md](false_lyrics.md) | 통과 (모의 초안). 실제 자료에는 깨진 글자가 없었음 |
| T88 | 일본어 대형 정렬 오류 | `…::test_two_equally_likely_places_are_warned_and_a_clear_one_is_not` | 실제 MMS_FA | [align_risk.md](align_risk.md) | **부분**. 1초 넘는 음절 가운데 짚은 것: 합성 최종 21/30, 실가창 15/99. v0.7.6 최종 장면의 5개는 모두 경고 안이지만 4개는 성부의 92%를 덮은 경고 |
| T89 | 구버전 사본 보호 | `tests/test_keep_copy.py`, `tests/ui/test_edit_recovery_ui.py` | 구버전 여섯 판의 실제 코드 | [old_version.md](old_version.md) | 통과 |
| T90 | 실가창 등록 검증 | `tests/test_register8.py` | 합성 장면을 녹음처럼 꾸며 끝까지 | [real_vocal.md](real_vocal.md) | **부분**. 도구는 끝까지 돎. 권한 있는 실제 성부별 녹음이 없음 |
| T91 | Windows·CUDA 진단 | `tests/test_install_check.py` | 리눅스 CPU, Wine 10. **실제 Windows와 CUDA는 미실행** | [windows.md](windows.md) | **부분**. 진단은 리눅스 CPU에서 실패 0건. Wine에서는 저장 점검 넷까지(하나는 모의 디스크 부족, 하나는 모의 파일 잠김). 실제 Windows 10/11과 RTX 3070 Ti에서는 미실행 |
| T92 | 외부 앱 가져오기 | `docs/eval_v080/formats.py` | OpenUtau의 읽기 코드, MuseScore 3.2.3. **OpenUtau·VOX Factory 화면은 미실행** | [external_apps.md](external_apps.md) | **부분**. 파일 읽기까지 |
| T93 | 인식 조건별 비교 | `docs/eval_v080/conditions.py` | 실제 Whisper | [conditions.md](conditions.md) | 통과 (비교를 끝냄). 기본값으로 채택한 조건은 없음 |
| T94 | 실제 창 경계 | `docs/eval_v080/borders.py`, `tests/test_voice_lyrics.py`(좌표) | 실제 Whisper | [conditions.md](conditions.md) | **부분**. 두 번 나온 말과 뒤집힌 순서 0/30. 경계에 걸친 줄의 오류는 남음(한 18/52, 일 34/76, 영 12/43) |
| T95 | 음절 종료, 부분 재정렬 | `tests/test_relisten.py`, `tests/test_voice_lyrics.py`의 `t95` | 실제 MMS_FA | [bounds.md](bounds.md), [align_risk.md](align_risk.md) | **부분**. 끝 ±100ms는 모든 자료에서 늘어남. 의심 구간 다시 듣기는 새 자료에서 이득이 없음 |
| T96 | 재발음·멜리스마 | `tests/test_voice_lyrics.py`의 `t96` | 실제 MMS_FA | [bounds.md](bounds.md) | 통과 (회귀 60/67 그대로, 헛짚음 20 → 9). 새 자료에서는 99 → 97/125, 헛짚음 41 → 21 |
| T97 | 언어별 사전·캐시 | `tests/test_dictionary_cache.py` | 모델 없음 | | 통과 |
| T98 | 모델 전환·누락 | `tests/test_recognizers.py`, `tests/ui/test_recognizer_ui.py` | 모의와 실제 폴더 | [recognizers.md](recognizers.md) | 통과 |
| T99 | 노래 특화 실제 추론 | | 실제 Qwen3-ASR-0.6B. 추론부터 초안 저장까지 | [recognizers.md](recognizers.md) | **부분**. 배포처가 노래도 다룬다고 밝힌 일반 모델. 한국어·일본어 노래로 학습한 공개 모델은 찾지 못함 |
| T100 | 모델별 비교 | `docs/eval_v080/score8.py compare` | 실제 Whisper와 Qwen3-ASR | [recognizers.md](recognizers.md) | 통과 (비교를 끝냄). 채택하지 않음 |
| T101 | 음소 대응·미지원 처리 | `tests/test_phones.py` | 모델 없음 | [phonemes.md](phonemes.md) | 통과 |
| T102 | 경계 편집 | `tests/test_phones.py`, `tests/ui/test_phone_ui.py` | 모델 없음 | [phonemes.md](phonemes.md) | 통과 |
| T103 | 프로젝트 왕복 | `tests/ui/test_phone_ui.py::test_saved_reopened_and_brought_back_after_an_older_version` | 구버전 열 판의 실제 코드 | [roundtrip.txt](roundtrip.txt) | 통과. 0.7.4~0.7.6의 열 판에서 저장만, 고치고 저장, 다른 이름으로 저장한 뒤 음소 시각·잠금·원문·초안이 모두 남음 |
| T104 | 음소 시각 정확도 | `docs/eval_v080/phonemes.py` | 주석이 있는 실가창 | [phonemes.md](phonemes.md) | **부분**. 무성 첫 자음 뒤의 경계만 잼 (모든 음소 경계의 23%) |
| T105 | 성부 누설·유니즌 반례 | `tests/test_lyric_leak.py` | 실제 Whisper의 초안과 파형 | [leaks.md](leaks.md) | **부분**. 정상 합창 오경보 0/64. 실제로 분리한 소리의 누설은 0/6 |
| T106 | 성부 변경·늦은 결과 | `tests/test_lyric_leak.py`, `tests/ui/test_lyric_leak_ui.py`, `tests/ui/test_phone_ui.py` | 모의 초안 | [leaks.md](leaks.md) | 통과 |
| T107 | 내보내기 회귀 | `scripts/export_compare.py` | 0.7.6의 코드와 견줌 | [export_compare.txt](export_compare.txt), [same.txt](same.txt), [route_a.txt](route_a.txt) | 통과. 내보내기 8,372건, 분리 파일 20개와 F0가 비트까지 같음. 메인 보컬 경로는 이 컨테이너의 처음 설정(4스레드)에서 네 성부 모두 같음. 스레드 수를 달리 묶으면 한 성부의 확신 값이 소수 여섯째 자리부터 다르고 글자와 시각은 같음 |
| T108 | 최종 설치·복구 | `tests/test_install_check.py` | Wine 10의 설치본, 리눅스의 소스 묶음. **실제 Windows는 미실행** | [device_wine.txt](device_wine.txt), [windows.md](windows.md) | **부분**. Wine에서 0.7.6 위에 덮어 설치, 제거, 새 설치, 다시 제거가 되고 프로젝트 246개·설정·추가 기능·모델 파일이 그대로. 실제 Windows에서는 미실행 |
