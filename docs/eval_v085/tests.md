# T01~T128: 시험, 실제 실행 여부, 결과 파일

번호는 명세 그대로다. '실제'는 실제 가중치나 실제 파일로 돌렸다는 뜻이고, '모의'는 손으로 만든 소리나 흉내 낸 모델이다. 모의 통과를 실제 통과로 세지 않는다. 시험의 통과는 목표 성능에 이르렀다는 뜻이 아니다. 성능은 '결과'의 문서를 본다.

## T01~T108

자동 시험은 전체 시험에 들어 있어 이번에 모두 다시 돌렸다. 판정은 [v0.8.0의 표](../eval_v080/tests.md)와 [v0.8.0 보고서 9절](../../SONATLAS_V0_7_6_1_TO_V0_8_0_IMPLEMENTATION_REPORT.md)에서 이어진다. 이번에 달라진 것만 적는다.

| 번호 | 이번에 달라진 것 | 판정 |
|---|---|---|
| T77·T92 | MusicXML의 쉼 유실과 빠르기 어긋남을 다시 만들고 원인을 나눔 ([scores.md](scores.md)). OpenUtau·VOX Factory의 화면은 여전히 미실행 | **부분** |
| T85 | 처음에 고르는 허위 말 8/11 그대로 ([false_lyrics.md](false_lyrics.md)) | **부분** |
| T88 | 실가창 1초 초과 탐지 15/99, 정상 음절 오경보 33/645로 그대로. 새 경고 규칙은 봉인 자료의 기준에 못 미쳐 되돌림 ([warnings.md](warnings.md)) | **부분** |
| T104 | 자동으로 재는 음소 경계 23% → 54% (주석의 음절), 19% → 52% (앱이 맞춘 음절) ([phonemes.md](phonemes.md)) | 주석의 음절에서는 통과, 앱의 정렬 위에서는 **부분** |
| T105 | 실제로 샌 줄 0/6 → 3/6 (두 성부에 가사를 넣어 두었을 때). 받아쓰기만으로는 0/6 ([leaks.md](leaks.md)) | **부분** |
| T14·T23·T35·T48·T60·T80·T91·T108 | 실제 Windows와 CUDA는 이번에도 없음 | **부분** |
| 그 밖 | 달라진 것 없음 | v0.8.0의 판정 그대로 |

## T109~T128

| 번호 | 항목 | 시험 함수 | 다시 돌리는 명령 (실제 자료) | 실제 실행 | 결과 | 판정 |
|---|---|---|---|---|---|---|
| T109 | 1초 초과 경고, 듣고 고치기 | `tests/ui/test_range_align_ui.py::test_t109_step_listen_refit_compare_apply_and_undo`, `tests/test_line_check.py::test_t109_the_score_needs_a_real_move_and_old_drafts_keep_the_old_rule` | `align_warn.py facts·table`, `rejudge.py` | 실제 MMS_FA | [warnings.md](warnings.md) | 동작 통과. **탐지 목표 70/99 미달** (15/99, 새 규칙은 13/99) |
| T110 | 정상 음절 오경보 | `tests/test_recheck.py::test_t110_well_placed_syllables_are_not_warned` | `rejudge.py` | 실제 MMS_FA | [warnings.md](warnings.md) | 동작 통과. **목표 5% 미달** (33/645, 5.1%). 미채택한 새 규칙은 21/645 (3.3%) |
| T111 | 허위 가사 선택 | `tests/test_line_check.py::test_t111_no_confidence_is_not_high_confidence` | `false_words.py` | 실제 Whisper | [false_lyrics.md](false_lyrics.md) | 동작 통과. **목표 2/11 미달** (8/11) |
| T112 | 일본어 반복과 창 겹침 | `tests/test_recheck.py`의 `t112` 9개, `tests/ui/test_voice_lyrics_page.py::test_t112_where_to_listen_again_is_the_users_choice` | `windows.py run·show` | 실제 Whisper | [repeats.md](repeats.md) | 동작 통과. 누락 목표 30%는 고를 때만 달성 (46% → 6%), 처음 값은 **미달** |
| T113 | 자기 음과 동시에 샌 말 | `tests/test_lyric_leak.py`의 `t113` 2개 | `leaks.py facts·score` | 실제 분리·Whisper | [leaks.md](leaks.md) | 동작 통과. **목표 4/6 미달** (3/6) |
| T114 | 정상 합창·유니즌 | `tests/test_lyric_leak.py`의 `t114` 2개 | `leaks.py score` | 실제 분리·Whisper | [leaks.md](leaks.md) | 통과. 오경보 0/219, 0/64 |
| T115 | 성부 교환 | `tests/test_lyric_leak.py::test_t115_one_voice_in_both_slots_is_held_and_swapping_moves_the_verdict` | | 모의 | [leaks.md](leaks.md) | 통과 (모의) |
| T116 | 판단 보류와 비교 캐시 | `tests/test_lyric_leak.py::test_t116_short_or_uncertain_words_are_held_and_lyrics_do_not_spoil_the_sound_cache`, `tests/ui/test_lyric_leak_ui.py::test_t116_a_leaked_line_moves_only_when_the_user_asks` | | 모의 | [leaks.md](leaks.md) | 통과 (모의) |
| T117 | 자동 부분 정렬 | `tests/test_range_align.py`의 `t117` 3개 | `pins.py` | 실제 MMS_FA | [alignment.md](alignment.md) | 동작 통과. 한국어 목표 **미달** |
| T118 | 수동 앵커와 잠금 | `tests/test_range_align.py`의 `t118` 4개, `tests/ui/test_range_align_ui.py`의 `t118` 2개 | `pins.py` | 실제 MMS_FA. 시작점은 정답에 흔들림을 더해 흉내 냄 | [alignment.md](alignment.md) | 통과 |
| T119 | 원문 보존, Whisper 미호출 | `tests/test_range_align.py::test_t119_no_path_rewrites_the_words_or_calls_recognition` | `pins.py` (구간마다 확인) | 실제 MMS_FA | [alignment.md](alignment.md) | 통과. 원문 변경 0, 호출 0 |
| T120 | 언어별 인식 비교 | `tests/test_recognizers.py::test_t120_every_language_is_compared_under_the_same_conditions` | `conditions.py`, `windows.py`, `free_ctc.py` | 실제 Whisper, 가사 CTC | [recognition.md](recognition.md) | 비교를 끝냄. 채택한 조건 없음 |
| T121 | 음소 유형별 정답 대응 | `tests/test_phone_edges.py`의 `t121` 3개 | `phonemes.py` | 주석이 있는 실가창 | [phonemes.md](phonemes.md) | 통과 |
| T122 | 과다 예측 방지 | `tests/test_phone_edges.py`의 `t122` 6개 | `phonemes.py` (여분·누락) | 주석이 있는 실가창 | [phonemes.md](phonemes.md) | 통과 |
| T123 | 사전·발음 변경 | `tests/test_phone_edges.py::test_t123_changed_reading_only_touches_that_syllable`, `tests/ui/test_phone_ui.py::test_t123_changed_reading_is_measured_again_without_any_model` | | 모의 | [phonemes.md](phonemes.md) | 통과 |
| T124 | 경계 편집 왕복 | `tests/test_phone_edges.py`의 `t124` 2개, `tests/ui/test_phone_ui.py::test_t124_two_edges_of_one_syllable_are_shown_moved_and_undone` | `roundtrip85.py` | 구버전 열한 판의 실제 코드 ([roundtrip.txt](roundtrip.txt)) | [phonemes.md](phonemes.md) | 통과 |
| T125 | 독립 자료의 중복 검사와 셈 | `tests/test_eval_inputs.py`의 `t125` 3개, `tests/test_eval_final.py`의 `t125` 3개 | `inputs.py`, `final.py` | 실제 자료 | [results/sources.json](results/sources.json), [final.md](final.md) | 통과 |
| T126 | 취소와 시간 한도, 늦은 결과 | `tests/ui/test_late_results.py` (22개), `tests/test_recheck.py::test_t126_hearing_again_stays_inside_the_same_limits`, `tests/ui/test_range_align_ui.py::test_t126_cancelling_a_refit_changes_nothing` | `timing.py --cancel 8` | 취소와 시간은 실제 Whisper, 늦은 결과는 모의 | [final.md](final.md) | 통과. 늦게 등록된 초안 0/18 (고치기 전 6/18) |
| T127 | MusicXML과 외부 앱 | `tests/test_score_time.py`의 `t127` 4개, `tests/ui/test_export_preview_ui.py::test_t127_score_time_is_offered_only_for_musicxml` | `scores.py` | OpenUtau의 읽기 코드, MuseScore 3.2.3. **화면은 미실행** | [scores.md](scores.md) | **부분**. 파일 읽기까지 |
| T128 | 최종 설치와 전체 회귀 | 전체 시험 | 아래 | Linux CPU는 실제, Windows는 Wine. **실제 Windows와 CUDA는 미실행** | [final.md](final.md) | 전체 시험 실패 0, 내보내기 8,372/8,372, 분리와 F0, 메인 보컬 경로 같음. 저장 도중 강제 종료 60번에 모두 다시 열림 ([crash_save.txt](crash_save.txt)). 실제 Windows가 남아 **부분** |

T128의 명령:

```bash
python -m pytest -q
```
```bash
python scripts/export_compare.py --old <v0.8.0 폴더> --jobs 1
```
```bash
python scripts/windows_check.py --diagnose --lyrics-models <폴더> --vespa-transcriber <폴더> --vespa-head <폴더>
```
