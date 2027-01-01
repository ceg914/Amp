# SONATLAS 구조

## 디렉터리와 모듈 책임

```
amp/
├── __main__.py                 python -m amp 진입점 (Python·패키지 검사 후 앱 실행)
├── core/                       데이터 모델·편집 규칙·파일 입출력 기초 (Qt 없음)
│   ├── model.py                Note, PitchCurve, AnalysisResult(원본), Score(작업본), Project(+lyrics). Syllable·LyricsTrack은 STEP 1 형식 읽기용
│   ├── tempo.py                TempoMap: 초 ↔ 박, 스냅, 격자
│   ├── editing.py              이동·길이·분할·병합 순수 함수
│   ├── fileio.py               원자적 쓰기(+.bak), 긴 경로, 디스크 부족·권한 오류 메시지
│   ├── errors.py               사용자 메시지를 담는 예외 계층
│   └── result_meta.py          v0.7.0 분석 결과 공통 머리말(원본·실제 입력 해시·모델·설정·구간)과 상태(not_analyzed~unavailable, stale)
├── audio/                      디코딩, 파형 요약, PCM 변환·믹서, Windows 기본 출력 조회 (Qt 없음)
│   ├── pcm.py                  PcmMixer: 트랙별 음량·음소거·솔로. 상태가 바뀌면 12ms 음량 램프(A/B 전환 크로스페이드), 여러 트랙 상태를 한 번에 바꾸기
│   ├── stream.py               STEP 5 PlaybackStream: 장치 프레임 ↔ 원본 시간, 구간 반복(이음매 6ms 페이드), 느린 재생
│   ├── stretch.py              STEP 5 위상 보코더(위상 고정) 시간 늘리기: 음높이 유지, 반복 구간·60초 창만 늘림
│   ├── spectrogram.py          STEP 5 타일(256프레임) 계산, 고정 dB 색, 차이 보기(B − A) 색
│   ├── synth.py                STEP 5 음표 미리 듣기 합성음
│   └── loudness.py             STEP 5 비교 청취용 음량(무음 블록 제외 RMS)·맞춤 배율 (파일은 바꾸지 않음)
├── engine/                     분석 엔진 (Qt 없음)
│   ├── worker.py               분석 작업 프로세스 (separate · pitch · tempo · probe · asr · emissions · ctc_align)
│   ├── worker_client.py        작업 프로세스 실행·진행률·취소·오류 코드 → 한국어 메시지
│   ├── dsp/separation.py       Demucs htdemucs·Mel-Band RoFormer 실행, 시간 정렬, GPU→CPU 재시도
│   ├── dsp/roformer.py         Mel-Band RoFormer 추론(MIT 구현을 torch만으로 옮김), 체크포인트 안전 읽기·구조 추론, 조각 추론
│   ├── dsp/dereverb.py         분리한 보컬의 울림 지우기(실험): 리버브 제거 RoFormer 실행, 모델 종류 검사, 길게 남은 소리 지우기
│   ├── dsp/pitch.py            librosa pYIN (16kHz, 100fps, 30초 청크) + 온셋(32ms 창)·RMS(64ms·20ms)
│   ├── dsp/tempo.py            BPM 추정, 2배·절반 후보, 박 간격 직선 보정
│   ├── pitch_post.py           에너지·틈 게이트, 옥타브·튐 보정, 재발음 지표
│   ├── baselines/              STEP 2 알고리즘 고정본(v1). 변경 전후 비교에만 쓰고 앱은 쓰지 않는다
│   ├── notes.py                피치 곡선 → 음표 (v3: 접근음 흡수)
│   ├── transcription.py        분리 → 피치 → BPM → 음표 파이프라인, 음표만 재검출
│   ├── stems.py                stems/ 목록(stems.json) 쓰기·검증·불러오기. v0.7.0: 같은 키로 다시 분리해도 만들지 않은 악기 파일은 남기고 반주에서 만든 것은 stale
│   ├── model_store.py          STEP 5 모델별 분리 결과 보관소 stems/models/<키>/ (키 = 원본·모델·버전·체크포인트·설정 해시), 이전 평면 결과 옮기기
│   ├── instruments.py          v0.6.4 악기 소리 분리. v0.7.0: (악기, 입력 원본/반주, 만든 모델)별 자리(drums@instrumental-<모델>.wav), 반주 해시 기록
│   ├── bass.py · bass_pipeline.py   v0.6.3 베이스 음 검출·운지·TAB, 베이스 stem 찾기(입력별 캐시 id). v0.7.0: 박당 24눈금 양자화(템포 맵·박자표 변화·못갖춘마디·32분·셋잇단), 같은 칸 음은 잘게 옮기고(64분음표보다 가까우면 같은 소리로 보고 기록), 실제 분석 시간 보관, 사용자 지정 줄
│   ├── stem_compare.py         v0.7.0 악기 결과 비교용 보컬 유사 성분(1초 구간 최소제곱 투영, 근사 지표)
│   ├── model_registry.py       v0.7.0 모델 등록 정보: 설치·파일 위치·크기·해시·장치·의존성·라이선스·상태 (torch를 불러오지 않음), 앱 데이터의 model_registry.json
│   ├── profiles.py             v0.7.0 분석 프로필 Lite·Standard·Advanced → 설치된 모델로 실제 켤 수 있는 기능과 이유
│   ├── validation.py           v0.7.0 검증 자료: 10~30초 구간의 확인한 결과 저장(validation/, 자료 종류 구분)·지금 결과와 비교
│   ├── analysis_plan.py        v0.7.0 분석 선택: 고른 기능 → 앞 단계 더하기·할 수 없는 것 빼기·실행 순서 (실험·미설치 모델은 '전체'에도 넣지 않음)
│   ├── dsp/pitch_models.py     v0.7.0 CREPE(full·tiny)·FCPE 추론을 torch만으로 옮김 (가중치는 install_pitch로 설치한 패키지 파일)
│   ├── pitch_runs.py           v0.7.0 피치 모델별 결과(analysis/pitch_models/): 공통 인터페이스·저장·재사용·구간·stale
│   ├── dsp/multipitch.py       v0.7.0 다중 피치 후보 (평탄화·배음 합·반복 추정 제거·옥타브 고치기)
│   ├── voices.py               v0.7.0 성부 추적·VoiceTrack·편집·저장(voice_tracks.json·multi_pitch.npz)
│   ├── acoustics/              v0.7.0 비브라토·호흡/프레이즈·발성/음향 지표·발성 경계·화음 관계 (독립 모듈)
│   ├── model_compare.py        STEP 5 모델 비교 실행: 모델별 작업 프로세스 순차 실행, GPU 메모리 부족은 묻기(oom_gpu), 취소해도 끝난 결과 보관, 모델별 채보
│   ├── stem_import.py          외부 분리 결과 가져오기: 리샘플·채널·교차 상관 어긋남 보정·원본 일치 검사, model 'external'
│   ├── cache.py                cache/ 키·원자적 기록·정리
│   ├── merge.py                재분석 반영 계획 (사용자 편집 보호)
│   ├── settings.py             분석 설정·민감도 프리셋
│   ├── interfaces.py, pipeline.py, registry.py, backends/sample.py   STEP 1 메모리 기반 단계와 샘플 백엔드
├── lyrics/                     가사 (STEP 3·4, Qt 없음)
│   ├── model.py                LyricsText(줄·단어·음절, 고유 id) · Alignment(음절 시간·출처·연결·사용자 멜리스마 판정) · Recognition(인식 원본) · PronEntry(음절별 발음) · LyricsState
│   ├── text.py                 음절 분리(한글·영어 규칙·가나 박·한자·숫자), 정규화, 정렬용 로마자(uroman 호환 자모 표)
│   ├── ops.py                  텍스트 반영(바뀐 줄만, id 유지), 줄 교체·반복, 음절 나누기·합치기, 시간 수정·검사
│   ├── linking.py              자동 연결(1:1·1:N·N:1, 신뢰도), 순서대로 연결, 사용자 연결, 음표 변경 뒤 재연결(reconcile)
│   ├── asr.py · review.py      Whisper 인식(작업 프로세스 안), 환각 의심 '검토 필요' 규칙
│   ├── mms.py · ctc.py         MMS_FA wav2vec2(PyTorch로 직접 구현) · numpy CTC 강제 정렬(고정점·보컬 활동·끝 추정)
│   ├── engine.py               인식·정렬 실행, 캐시(asr·mms·asr_region), 결과 반영(사용자 수정값 보호). v0.7.0 선택 구간만 다시 인식(merge_region: 인식 원본만 바꿈)
│   ├── io.py                   lyrics.json(v2: 발음, v0.7.0 pron_dictionary 선택 키) · alignment.json(v3: 멜리스마 판정) ↔ 객체, STEP 1 형식 옮기기
│   ├── pronunciation/          발음 엔진 (STEP 4): 언어별 변환기 선택, 생성·동기화(사용자 값 보호·재검토 표시)·확정·되돌리기
│   │   ├── korean.py           표준 발음법 규칙(제5·9~29항)을 줄 단위 문맥으로 적용 → 발음 한글, 간략 IPA
│   │   ├── japanese.py         가나 박 → 가타카나·IPA
│   │   ├── dictionary.py       v0.7.0 사용자 발음 사전 (프로젝트마다 LyricsState.pron_dictionary, 파일 가져오기·내보내기)
│   │   ├── english.py          v0.7.0 영어: CMUdict 자료(설치돼 있을 때만) → 최대 두음 음절 나누기 → IPA
│   │   └── kanji.py            v0.7.0 일본어 한자 읽기: MeCab+UniDic(선택 설치), 줄 문맥, 여러 한자 낱말은 '불확실'
│   └── vocal.py                음절 구간·유성 가창 길이, 멜리스마 판정(종류 + 근거 속성, v0.7.0 측정 비브라토 구간), 사용자 판정 편집·음표 변경 뒤 옮기기
├── compare/                    STEP 5 비교·검토 (Qt 없음, 사용자 데이터 읽기 전용). v0.7.0 pitch_compare.py: 피치 모델 차이
│   ├── review.py               분석 오류 검토 규칙(근거 숫자를 사유에 적음)·검토 상태(지문이 바뀌면 재검토)
│   ├── score_io.py · reference.py   MIDI·MusicXML(MXL) 가져오기, 참조 악보 데이터
│   ├── align.py · intonation.py     악보 ↔ 음원 정렬(상호상관 + DTW + 우연 기준), 음정 비교(센트·도달 시간·비브라토 중심)
│   ├── model_diff.py           두 분리 모델로 만든 채보의 차이(음표 대응·음높이·시각·재발음 분할·유성·옥타브), '모델 비교' 검토 항목. 우열 판정 없음
│   └── source_switch.py        분석 소스 전환 영향 미리 보기 (실제 반영과 같은 plan_reanalysis·linking.reconcile로 계산)
├── export/                     v0.7.0 analysis_export.py: 보컬·음향 분석 결과 JSON·CSV·TXT (새 악보 없음). STEP 5 채보·가사 내보내기: USTX(OpenUtau 0.6), MIDI, MusicXML, JSON, CSV, LRC. v0.6.3 베이스 GP5·텍스트 TAB (v0.7.0: 셋잇단 3:2, 마디마다 박자, 템포 변화 믹스 테이블)
├── project/                    프로젝트 폴더 (Qt 없음)
│   ├── layout.py               폴더 구조, Windows 이름 규칙, 중복 이름 처리
│   ├── schema.py               파일 종류·스키마 버전·마이그레이션
│   ├── workspace.py            생성(복사/연결)·열기·저장·재연결·다른 이름으로 저장
│   ├── analysis_io.py          analysis/pitch·notes·tempo·lyrics·alignment.json
│   ├── lock.py                 운영체제 파일 잠금(.sonatlas.lock) + 같은 프로세스 안 등록부
│   ├── runs.py                 분석 실행 기록(analysis/runs/)·실행 비교 보고서(analysis/reports/)
│   ├── export.py               WAV/MP3 내보내기
│   └── legacy.py               .ampproj → 프로젝트 폴더 변환 (+백업)
├── storage/                    STEP 1 단일 파일(.ampproj) 형식 — 이전 파일 읽기와 자동 복구 스냅샷에 사용
├── devtools/                   검증용 도구 (앱 실행에는 쓰지 않음). windows_check.py: v0.7.0 사용자 PC 점검(모델·GPU·프로필 → 결과 파일). feature_check.py: v0.7.2 기능 점검(windows_check --run, v0.7.4 화음 분석·저장·내보내기, v0.7.4.1 합성 프로그램용 내보내기). harmony_eval.py: v0.7.4 화음 합성 자료와 채점. acoustic_cases.py·acoustic_eval.py·separated_breath_eval.py: v0.7.2 비브라토·호흡 합성 평가. multipitch_eval.py·final_eval_v07.py: v0.7.0 합성 평가 (final_eval은 최종 보고에만 쓴 새 사례)
│   ├── synth.py                합성 노래·반주·숨소리 (시험·벤치마크·검증 도구 자가 점검)
│   ├── evaluation.py           음표 F1·시작/끝 오차, 프레임 피치 cent 오차·옥타브 오류·무성 오경보
│   ├── benchmark.py            v1↔v2 비교 (기본 사례 8개 + 변형 사례 8개)
│   └── validate.py             실제 음원 검증 (scripts/validate_audio.py)
└── app/                        PySide6 UI
    ├── main_window.py          레이아웃·메뉴·도구막대, 세션 시그널 연결
    ├── session.py              ProjectSession: 프로젝트 수명 주기·잠금·분석·내보내기 (컨트롤러)
    ├── document.py             편집 API, QUndoStack, ApplyAnalysisCommand, SetLyricsCommand (음표 교체 명령이 가사 연결도 함께 되돌림)
    ├── lyrics_controller.py    가사 탭·가사 레인·피아노 롤 강조·재생 연동·가사 메뉴
    ├── vocal_controller.py     STEP 4: 발음·길이·멜리스마 판정 캐시, 편집 동작(실행 취소 가능), 가사·발음 표시 방식
    ├── player.py               QAudioSink 재생, 트랙 믹서(솔로·음소거·음량), 반복·속도, 여러 트랙 상태 한 번에 바꾸기
    ├── listening_controller.py STEP 5 반복 구간·느린 재생·음표 미리 듣기·레인(파형·스펙트로그램) 표시
    ├── review_controller.py    STEP 5 검토 탭 (다른 기능이 넣는 extra_items 포함)
    ├── compare_controller.py   STEP 5 '악보 비교' 탭 (참조 악보 가져오기·정렬·음정 비교)
    ├── export_controller.py    STEP 5 채보·가사 내보내기 대화상자
    ├── dereverb_dialog.py      보컬 리버브 제거 창(실험): 모델 파일 고르기, 만들기·취소, 지우기 전과 번갈아 듣기
    ├── vocal_precision_controller.py · voice_controller.py  v0.7.0 노래 분석 → 보컬 정밀 (피치 모델·다중 보컬·음향 분석)
    ├── acoustics_controller.py v0.7.0 음향 분석 탭 (비브라토·호흡·발성·경계), 측정 비브라토 구간을 멜리스마 판정에 넘김
    ├── pron_dictionary_dialog.py  v0.7.0 프로젝트 발음 사전 창 (가져오기·내보내기)
    ├── analysis_dialog.py      v0.7.0 분석 선택 창(의존 관계·뺀 이유) + AnalysisChain(기존 기능을 차례로 부름)
    ├── model_manager_dialog.py v0.7.0 모델 관리 창 (등록 정보·프로필별 기능, 해시는 누를 때만 작업 스레드에서)
    ├── stall_monitor.py        v0.7.0 100ms 이상 화면 멈춤 기록 (마지막 동작·작업 이름, 저장은 사용자가). 500ms 로그(main_window)는 그대로
    ├── widgets/analysis_lane.py  v0.7.0 비브라토·호흡·발성 경계 레인 (읽기 전용, 처음에는 꺼짐)
    ├── analysis_export_dialog.py · analysis_png.py  v0.7.0 분석 결과 내보내기 창, 피치·비브라토·스펙트로그램 PNG·구간 WAV (작업 스레드)
    ├── validation_dialog.py    v0.7.0 검증 자료 창 (저장·비교·묻고 지우기)
    ├── model_compare_controller.py  STEP 5 모델 비교 모드: A/B 패널(왼쪽), '모델 차이' 탭, A/B 청취(cmp_a·cmp_b 솔로 전환), 분석 소스 선택
    ├── workers.py              TaskRunner (QThreadPool)
    ├── autosave.py             자동 저장·비정상 종료 복구
    ├── dialogs.py              새 프로젝트, 내보내기, 재분석 반영 대화상자
    ├── theme/                  Obsidian Violet 토큰·QSS·글꼴(OFL)·아이콘(Lucide, ISC)
    ├── pianoroll/              QGraphicsView 피아노 롤
    └── widgets/                트랙 패널, 속성·분석 설정 패널, 가사 패널, 가사 레인, 파형, 눈금자, 건반, 로그
scripts/install_separation.py   GPU에 맞는 PyTorch + demucs 설치
scripts/install_lyrics.py       openai-whisper 설치 (PyTorch 다음)
scripts/validate_audio.py       실제 음원 검증 보고서
scripts/compare_runs.py         프로젝트의 분석 실행 기록 나열·비교
run.bat, install_separation.bat, install_lyrics.bat   Windows 실행·설치
```

의존 방향: `lyrics.model ← core ← audio ← engine ← lyrics ← project ← app`. `app`만 Qt를 씁니다. 분석 엔진과 저장 계층은 Qt 없이 테스트됩니다.

## 프로세스·스레드 모델

| 작업 | 실행 위치 | 이유 |
|---|---|---|
| 보컬 분리 (torch) | 작업 프로세스 | Windows에서 PySide6와 torch를 한 프로세스에 올리면 DLL 충돌 사례가 있음. 강제 종료로 즉시 취소, 끝나면 메모리 반환 |
| 피치 추출 (pYIN) | 작업 프로세스 | 측정 결과 30초 처리 중 GIL을 잡아 다른 스레드가 최대 0.78초 멈춤 |
| BPM 추정 | 작업 프로세스 | 같은 이유 (numba) |
| 디코딩·파형·음표 검출·내보내기 | QThreadPool 스레드 | numpy 위주라 UI를 막지 않음 (10분 MP3 불러오기 중 최대 25ms) |
| 재생 | Qt 오디오 스레드 | PcmMixer가 블록마다 트랙을 섞음 |

작업 프로세스는 `python -m amp.engine.worker <명령> --args-json …`으로 띄우고, 표준 출력으로 JSON 줄(progress/result/error)만 보냅니다.
클라이언트는 0.1초마다 취소 토큰을 확인하고, 취소되면 프로세스를 끝내고 임시 결과 폴더를 지웁니다.
오류 코드(missing_dependency, model_download, oom, decode, internal)는 설치 안내 등 한국어 메시지로 바뀝니다.

## 분석 파이프라인

1. **분리**: `stems/stems.json`이 있고 원본 해시·파일 크기·프레임 수가 맞으면 재사용합니다. 아니면 작업 프로세스가 `stems/.tmp-*`에
   쓰고, 기존 목록을 먼저 지운 뒤 파일을 옮기고 새 목록을 씁니다. 중간에 실패하면 목록이 없으므로 '분리 전'으로 보입니다.
   **외부 분리 결과**(`model: "external"`, `amp/engine/stem_import.py`)도 같은 방식으로 `stems/`에 쓰고, 분석은 이것을 그대로 재사용합니다
   (Demucs로 덮어쓰지 않음, '다시 분리'를 명시할 때만 교체하고 그 전에 `backup/`에 복사). 가져올 때 원본에 맞추는 순서:
   같은 디코더로 읽기 → 샘플레이트가 다르면 `resample_poly` → 채널 맞춤 → 8kHz 교차 상관(±2초)으로 어긋남을 찾고 원래 샘플레이트에서
   ±8샘플로 다듬기 → 옮기고 원본 프레임 수에 맞춤. 검사: 반주가 있으면 (원본 − 보컬 − 반주)가 원본보다 6dB 넘게 작아야 하고(−20dB 위면 경고),
   보컬만 있으면 원본과 상관 0.08 이상. 반주가 없으면 원본 − 보컬. `stems_id`에 가져온 파일 해시를 넣어 다시 가져오면 피치 캐시가 바뀝니다.
   **Mel-Band RoFormer**(`model: "mel_roformer"`): 작업 프로세스가 사용자가 고른 체크포인트를 `torch.load(weights_only=True)`로 읽고,
   텐서 모양에서 dim·층 수·대역 수·머리 수(게이트가 없으면 회전 주파수 개수로)·마스크 깊이를 읽어 모델을 만든 뒤 모든 이름·모양이 맞는지 검사합니다.
   STFT·샘플레이트는 텐서로 알 수 없어 멜 대역별 입력 크기를 다시 계산해 비교하고, 다르면 .yaml을 요구합니다. 정규화 없이 44.1kHz에서
   조각(기본 8초, 겹침 2)을 반사 패딩·선형 페이드 창으로 이어 붙이고(창 합으로 나눠 항등 모델이면 오차 1e-5 미만), 반주 = 원본 − 보컬.
   재사용 조건: stems.json의 `checkpoint_identity`(경로·크기·수정 시각)와 설정 파일 이름이 지금 설정과 같을 때. 모델 파일 경로는 QSettings
   `separation/roformer`에 두고 `TranscriptionRequest.model_files`로 넘깁니다.
2. **시간 정렬**: 작업 프로세스도 GUI와 같은 디코더로 원본을 읽습니다. 44.1kHz로 바꿀 때와 되돌릴 때 `resample_poly`(지연 없는 필터)를
   쓰고, 원본 프레임 수에 맞춰 자르거나 채웁니다. stems.json에 `offset_frames: 0`을 기록합니다.
   시험: 48kHz 입력의 길이 일치·지연 0 샘플, 실제 htdemucs에서 원래 목소리와 상관 0.998·지연 0 샘플.
3. **피치**: 보컬(또는 분리 안 함이면 원본)을 16kHz·100fps로 pYIN 분석하고 `cache/`에 원시 결과를 둡니다.
   캐시 키 = 원본 해시 + 입력(분리 결과 id) + 파라미터·버전.
4. **후처리**: 에너지 게이트(64ms RMS, 곡 최대 −40dB) + 틈 게이트(20ms RMS가 ±250ms 최대보다 30dB 낮음) → 40ms 미만 유성 조각 제거
   → 옥타브(±12) 보정 → 튐 보정 → 3프레임 중앙값. 무성은 NaN으로 남깁니다. 피치 캐시 버전 2(STEP 2.5)부터 20ms RMS를 함께 저장합니다.
5. **BPM**: 반주(또는 원본)에서 librosa로 추정하고, 박 위치에 직선을 맞춰 템포그램 양자화(512 hop에서 117.45/123.0)를 보정합니다.
6. **음표**: 아래 절. 캐시하지 않습니다. `redetect_notes`는 1~5단계 결과를 그대로 쓰고 음표만 다시 만듭니다.
   피치 버전 1(0.2.0)로 만든 결과를 다시 검출하면 전체 재분석을 권하는 경고를 붙입니다.
8. **실행 기록**: 성공한 전체 분석·음표 재검출마다 `analysis/runs/<run_id>.json`(모델·버전·설정·음표·단계별 시간·작업 프로세스 최대 메모리·
   그 시점 사용자 편집 개수)을 남깁니다. 실패·취소한 실행은 남기지 않습니다. 저장 순번(`seq`)으로 순서를 정합니다.
7. **보컬 존재 판정**: 보컬/전체 에너지 비가 -25dB 아래이거나 보컬이 들리는 구간이 3% 미만이면 경고합니다.

## 음표 검출 (`engine/notes.py`)

- 유성 판정은 pYIN의 HMM 결과를 따르고, 확률은 아주 낮은 잡음만 거릅니다(합성 음성은 확률 중앙값이 0.02여도 유성).
- 중심선 = 220ms 중앙값 필터. 4.5Hz 이상 비브라토가 상쇄되고, 음 경계는 날카롭게, 포르타멘토는 경사로 남습니다.
- 변화점: 중심선이 현재 음에서 (기준 − 0.3)반음 이상 벗어나 hold 동안 안정(폭 0.45반음 미만, 흐름 0.3반음 미만)하면 나눕니다.
  경계는 두 음 중간을 지나는 지점이고, 새 음 높이는 도착 지점부터 잽니다(글라이드 중간에서 두 번 나뉘지 않게).
- 재발음 지표 = 온셋 × 음량 하락 비율. 하락 깊이 = min(직전 150ms 최대, 직후 150ms 최대) − 직전 70ms 최저(20ms RMS, dB).
  3dB 미만이면 0, 12dB 이상이면 온셋 그대로. 온셋은 멜 대역 평균 dB 증가량이라 곡 음량과 무관하므로 절대 임계(`split_strength`:
  표준 4.0, 정밀 3.0, 단순 없음)로 판정합니다. 비브라토·트레몰로(±5dB)만 있는 지속음은 이 지표가 임계에 못 미칩니다(합성 확인).
- 재발음 피크가 음높이 경계 ±60ms 안에 있으면 경계를 그리로 옮기고, 같은 높이 구간 안에서는 나눕니다(양 끝 최소 길이 안은 제외).
  짧은 무성 틈 끝에 재발음이 있으면 틈을 잇지 않고, 그 프레이즈 첫 음은 앞 음과 같은 높이여도 합치지 않습니다.
- 미끄러짐 흡수: 두 음 사이에 낀 짧은 조각(하나 250ms 이하, 묶음 400ms 이하)이 높이가 두 음 사이이고 안에서 0.4반음 이상 같은 방향으로
  움직이면 앞뒤 음에 나눠 붙입니다. 첫 조각이 재발음으로 시작하면 따로 부른 음으로 보고 건드리지 않습니다.
- 짧은 조각은 가까운 높이의 이웃에 합칩니다. 표준·정밀에서는 합칠 쪽 경계가 뚜렷한 재발음이고 높이가 이웃과 기준 이상 다르며
  두 이웃 사이 높이가 아닌 조각을 장식음으로 남깁니다. 중심선 창보다 짧은 이탈은 따로 떼어 최소 길이 미만·고신뢰면 장식음,
  이상이면 일반 음표로 만듭니다. 이웃 음 쪽으로 가는 가장자리 조각은 떼어 내지 않습니다.
- 실제 유성 프레임이 60% 미만인 구간(틈 잇기로 메운 곳)은 음표로 만들지 않습니다. 음표별 비브라토(3.5~9Hz, 20cent 이상)를 추정합니다.
- 보컬 없는 구간(`AnalysisSettings.no_vocal_ranges`, 사용자가 지정)의 프레임은 무성으로 보고, 틈 잇기와 같은 음 병합도 이 구간을
  넘지 않습니다. 구간은 정렬·병합해 project.json의 분석 설정에 저장하고, 프로그램 기본 설정(QSettings)에는 넣지 않습니다.
- 접근음 흡수(STEP 3.5, 검출 v3, `merge_approach`): 프레이즈 첫 음이거나 재발음으로 시작한 0.25초 이하 조각이 바로 뒤의 더 긴
  1~7반음 위 음으로 올라가면 합칩니다. 조건: 뒤 음 시작의 재발음 지표 2.0 미만, 조각 안 기울기 1.5반음/초 이상(끝 1/5 경계 제외),
  0.3반음 폭에 0.12초 이상 머물지 않음, 4반음 이상이면 조각 안에서 1반음 이상 상승, 정렬한 가사가 있으면 뒤 음에서 다른 음절이
  시작하지 않음(`NoteDetectionParams.syllable_starts`, 설정 파일에는 저장하지 않음). 피치 곡선은 바꾸지 않고 높이는 뒤 음 높이입니다.

## 데이터와 저장

- `AnalysisResult`는 분석이 만든 원본이고 바꾸지 않습니다. `Score`는 작업본입니다. 작업본 음표의 `origin_ids`로 원본·수정·추가를 가립니다.
- 프로젝트 폴더에서는 `notes.json`의 `analysis`(원본)와 `edits`(작업본), `tempo.json`의 `analysis`와 `user`를 나눠 저장합니다.
  작업본만 바뀌는 저장에서도 원본 부분은 메모리의 불변 객체를 그대로 다시 쓰므로 손상되지 않고, 원자적 교체와 .bak으로 보호합니다.
  `pitch.json`은 분석 결과가 바뀐 경우에만 다시 씁니다.
- 각 JSON은 `schema`·`schema_version`을 가지고, `project/schema.py`의 `MIGRATIONS`로 버전을 올립니다. 더 새로운 버전은 열지 않습니다.
- `project.json`: ID·이름·생성/수정 시각·스키마 버전·원본(방식, 상대/절대 경로, SHA-256, 크기, 길이)·분리 상태·분석 상태·
  편집 상태(원본/수정/추가 개수)·분석 설정·재생 위치·트랙 상태·작업 공간(확대·스크롤·레이어·스냅·패널 크기).
- 자동 복구 스냅샷은 STEP 1 형식(zip)으로 앱 데이터 폴더에 쓰고, 복구할 때 프로젝트 폴더를 연 뒤 내용을 덮어 변경 상태로 둡니다.
  STEP 3부터 스냅샷에 `lyrics.json`·`alignment.json`도 담습니다.

## 가사 (STEP 3)

- **책임 분리**: 가사 글자의 주인은 `lyrics.json`(줄·단어·음절과 고유 id, 언어, 자동 인식 원본, 편집 이력),
  시간과 연결의 주인은 `alignment.json`(음절 id → 시작·끝·신뢰도·시각 출처·사용자 수정·다시 정렬 필요, 연결 음표 id·연결 신뢰도·출처·확정).
  `notes.json` v2의 음표는 가사를 모릅니다. v1의 `syllable_id`·`edits.lyrics`는 열 때 옮기고 원본은 `backup/`에 남깁니다.
- **불변 상태 + 스냅샷 실행 취소**: `LyricsState`는 불변 객체입니다. 모든 가사 편집은 새 상태를 만들고 `SetLyricsCommand`로 바꿉니다.
  음표 교체 명령(`ReplaceNotesCommand`·`ApplyAnalysisCommand`)은 `linking.reconcile`로 연결을 다시 이은 상태를 함께 보관해,
  실행 취소하면 음표와 연결이 같이 돌아갑니다. 음절 텍스트·시간은 음표 편집으로 바뀌지 않습니다.
- **시각 출처**: model(정렬 모델이 검출한 음절 시작) / asr_word(Whisper 단어 시각) / estimated(단어·줄 안을 나눈 값) /
  inferred(음절 끝: 다음 음절 시작·보컬 끊김) / notes / user / legacy. 화면은 실선·점선·굵은 선으로 구분합니다.
- **정렬**: 보컬 → 16kHz → MMS_FA(작업 프로세스, 결과 `emissions.npz`를 캐시) → numpy CTC 정렬(별도 작업 프로세스).
  사용자가 고친 음절은 고정점이 되고, 고정점 사이만 다시 정렬합니다. 가사를 고친 뒤 '바뀐 부분만'은 미정렬·stale·추정 음절만 정렬합니다.
  정렬하는 동안 사용자가 가사를 고쳤을 수 있어, 결과는 끝난 시점의 가사에 다시 반영합니다(지운 음절·직접 고친 음절은 건너뜀).
- **접근음 연결**(STEP 3.5): 연결에 역할(`NoteLink.role`)이 있습니다. 음절 첫 음표가 음절 시작에서 시작하는 0.25초 이하의
  낮은 음이고 바로 더 긴 위 음으로 이어지면 'approach'로 잇고, 가사 글자는 주 음표(`linking.main_note_id`)에 씁니다.
  음표 편집으로 다시 이은 연결은 역할을 넘기지 않되, 확정하지 않은 자동 연결이고 연결 음표를 모두 알면(음표만 다시 검출 등) 새 음표로 다시 판정합니다.
  확정 연결의 역할은 자동 연결이 바꾸지 않습니다. `alignment.json` v2(v1은 그대로 올리고, 덮어쓰기 전 원본을 `backup/`에 남김).
- **F6 연속 작업**(STEP 3.5, `LyricsChain`): 인식 → (작업 끝 확인 뒤) 정렬 → 음표 연결 → 저장. 단계마다 실제 장치·시간을 기록하고,
  실패·취소한 단계와 다시 시작할 곳(F6/F7/자동 연결)을 가사 탭에 남깁니다. 작업 전부터 저장하지 않은 편집이 있었으면 저장하지 않고
  복구 파일만 씁니다.
- **인식**: Whisper(작업 프로세스). 노래는 '말소리 아님' 판정이 높게 나와 창이 통째로 빠지므로 무음 판정으로 건너뛰지 않고,
  분리 보컬의 구간 음량·활동 비율, '보컬 없는 구간', 흔한 환각 문구, 반복으로 '검토 필요'를 표시합니다. 아무것도 지우지 않습니다.

## 재분석과 사용자 편집 보호

`engine/merge.plan_reanalysis`가 반영 계획을 만들고 `ApplyAnalysisCommand`가 원본 분석·음표·템포를 함께 바꿉니다(실행 취소 가능).
편집이 있으면 대화상자에서 개수를 비교해 고릅니다.

- **수정 유지하며 적용**: 수정·추가 음표는 그대로 두고, 손대지 않은 원본 음표만 교체. 보존 음표와 20% 넘게 겹치는 새 음표는 넣지 않음.
  사용자가 바꾼 템포도 유지.
- **전부 새 분석으로 교체** / **취소**.

## 화면 멈춤 감시

- 메인 창이 100ms 타이머로 이벤트 루프 지연을 재고, 0.5초 넘게 멈추면 그때 진행 중이던 작업과 함께 로그 파일에 경고를 남깁니다(진단용).

## 재생과 시간축

`TimelineState` 하나를 눈금자·파형·피아노 롤이 공유하고, 재생선은 `시작 위치 + sink.processedUSecs()`로 계산합니다.
트랙(원본·보컬·반주)은 같은 길이·샘플레이트여야 플레이어에 올라가므로, 트랙을 바꾸거나 섞어도 위치가 그대로입니다.

## 테스트

| 파일 | 대상 |
|---|---|
| `test_pitch_tracking.py` | 요구 1: 220Hz 사인·배음 톤(±10cent, 시작 시각 ±40ms), 무음 구간 NaN, 옥타브·튐 보정, 재발음 지표 |
| `test_note_detection.py` | 요구 2·3·4: 연속 음 분리·경계, 포르타멘토, 비브라토 1음, 최소 길이, 장식음 신뢰도, 무음·잡음·호흡, 음역 |
| `test_tempo_estimation.py` | 96·120BPM 클릭, 2배·절반 후보, 첫 박, 짧은/무음 기본값 |
| `test_transcription.py` | 단계 재사용·캐시 끄기·강제 재분리·원본 변경 무효화·취소 정리·음표만 재검출, 실제 작업 프로세스, 비브라토 곡 × 민감도 3단계, 실제 htdemucs(`AMP_TEST_DEMUCS=1`) |
| `test_worker_and_stems.py` | 작업 프로세스 길이·지연 0, 취소, 오류 코드, 무음 입력, stems.json 검증(해시·크기·손상) |
| `test_roformer.py` | RoFormer 이식: 출력 길이, 마스크 1이면 입력 복원, 회전 인코딩 = 복소수 회전, 멜 대역 덮기, 파라미터 이름 형태(참조 구현과 같음), 체크포인트 감싸기·접두어, 옛 형식(게이트·출력 정규화 없음), 모노 모델, 코드 객체가 든 파일 거부, 손상·다른 모델 파일, STFT 불일치 → .yaml 요구, 조각 추론 항등성, 분리 결과 합 = 원본, 작업 프로세스 확인 명령, 파이프라인 재사용·모델 파일 변경 시 재분리 |
| `test_dereverb.py` | 보컬 리버브 제거: 남은 소리만 지우고 짧은 꼬리와 마른 보컬은 그대로, 다른 종류의 모델 거부, 길이·노래 안 하는 구간, 취소·실패 때 원래 파일 보존 (무작위 가중치) |
| `test_stem_import.py` | 외부 분리 결과: 같은 파일·앞 무음·앞 잘림 보정(샘플 단위), 48kHz·모노, 원본 − 보컬, 다른 곡·길이 차이 거부, 음량 변경 경고, stems.json 기록, 분석이 분리를 건너뛰고 가져온 보컬 사용 |
| `test_project_folder.py` | SONATLAS 요구 1~12: 생성(복사·연결), 중복 이름, stems 저장, WAV/MP3·일괄 내보내기, 저장·재열기, 폴더 이동, 재연결, 다른 이름으로 저장, 캐시 삭제 후 보존, 저장 실패 시 기존 파일 보존, 손상 파일 .bak 복구, 한글·특수문자 경로, 마이그레이션, .ampproj 변환 |
| `test_cache_settings_merge.py` | 캐시 원자성·한글 경로, 설정 프리셋, 재분석 병합 규칙(요구 7) |
| `test_accuracy.py` | STEP 2.5: 합성 사례 전 과정 허용 오차(F1·시작/끝 오차·cent·옥타브·무성 오경보), v1↔v2 비교(기본·변형 사례), 온셋 정렬, 틈 게이트 |
| `test_project_lock.py` | STEP 2.5: 같은 프로세스 이중 열기, 다른 프로세스 차단·해제, 강제 종료 뒤 잠금 회수, 열린 채 복사한 폴더 독립 열기, 다른 컴퓨터의 잠금 파일, 이동, 해제, 임시 파일 정리 |
| `test_stability.py` | STEP 2.5: 캐시 손상 감지·재계산, 잘못된 새 결과 미확정, 강제 종료된 작업, 디스크 부족·권한 분류, 잘린·깨진 MP3, GPU 메모리 부족 → CPU, CPU 메모리 부족, 모델 다운로드 실패, torch·demucs 없음, 실패한 분석이 프로젝트 파일을 바꾸지 않음 |
| `test_runs.py`, `test_validate_tool.py` | STEP 2.5: 실행 기록·비교 보고서·CLI, 검증 도구(음높이 표기, 정렬 지연 측정, 정답 CSV, 끝까지 실행) |
| `test_lyrics.py` | STEP 3 요구 1~14: 한국어·영어·일본어 음절, 수동 입력 저장(파일 분리·NaN 없음), 인식 결과 수정(id 유지·stale), 줄 교체·반복, 시간 경계 수정·검사, 1:1·1:N·N:1 연결, 음표 나누기·합치기·지우기 뒤 연결, 바뀐 부분 재정렬(사용자 값 보호·캐시), notes.json v1 마이그레이션, 복구 파일, 캐시 재사용·무효화, 취소·실패 뒤 정리, 잘못된 시각, CTC 정렬기, MMS 구조와 공개 체크포인트 대조, 환각 검토 규칙 |
| `ui/test_lyrics_ui.py` | STEP 3 화면: 가사 레인 끌기·경계 조절·실행 취소, 클릭 이동·재생 중 음절, 음표 아래 가사(N:1·멜리스마)·음표 나누기, 선택 연동·재생 강조·표시 끄기, 인식·정렬 결과 반영(한 단계 실행 취소), TXT 인코딩, 시험용 모델로 전체 흐름 → 저장 → 다시 열기 |
| `ui/test_main_window.py` | 프로젝트 생성·샘플 분석, 손상 파일, 저장·재열기(재생 위치·트랙 상태), 이중 열기 잠금, 분할·병합·BPM·첫 박, 비정상 종료 복구, 분석→트랙→솔로·음소거→내보내기→편집 보호, .ampproj 변환, 시간축 동기화(요구 5), 열린 프로젝트 복사본을 두 번째 창에서 열기, 실행 기록·비교 보고서, 실패한 분석 미기록, 저장 충돌 확인 |
| 나머지 | STEP 1 회귀: 모델, 편집, 템포, 오디오·PCM·믹서, 저장 형식, 문서·실행 취소, 피아노 롤 마우스 조작, 작업 실행기, 자동 저장, 재생기, 진입점, 설치 스크립트 |

## 모델별 분리 결과와 모델 비교 (STEP 5)

```text
stems/
├── models/
│   ├── htdemucs-1a2b3c4d5e/        vocals.wav · instrumental.wav · stems.json (이 결과의 목록 + identity)
│   ├── mel_roformer-6f7e8d9c0b/
│   └── external-0123456789/        외부 분리 결과 가져오기
└── stems.json                      지금 분석에 쓰는 결과를 가리킴 (파일 경로가 models/<키>/…, model_info.store_key)
```

- 키 = 모델 이름 + sha1(identity)[:10]. identity: 원본 해시, 모델, Demucs 패키지 버전·shifts·overlap·split·shift seed
  (htdemucs), RoFormer 코드 버전·체크포인트 내용 SHA-256·설정 파일 SHA-256(mel_roformer), 가져온 파일 해시(external).
  장치(CPU/GPU)는 넣지 않는다. 체크포인트를 같은 내용으로 옮기면 같은 키, 내용이 바뀌면 다른 키.
- 위쪽 `stems.json`은 STEP 2 형식 그대로라 재생·가사 인식·내보내기·`workspace.stems_status()`가 바뀌지 않았다. 경로가 모두 상대라
  폴더를 옮기거나 복사해도 열린다. 이전 버전 프로젝트의 평면 결과(`stems/vocals.wav`)는 처음 쓸 때 `os.replace`로 모델 폴더로 옮긴다
  (`created`가 같아 `stems_id`와 피치 캐시가 그대로 이어진다).
- 파이프라인 `_separation`: 지금 결과가 설정 모델과 맞으면 재사용 → 같은 키가 보관소에 있으면 그것을 가리킴 → 없으면 분리해서 새 폴더.
  '다시 분리'는 같은 키 폴더만 바꾼다. 다른 모델·가져온 결과는 남는다.
- 비교 실행(`model_compare.run_compare`)은 모델마다 작업 프로세스를 하나씩 띄운다. 프로세스가 끝나야 다음 모델을 올리므로 GPU에 두 모델이
  함께 있지 않다. `cpu_fallback=False`라 GPU 메모리 부족은 `oom_gpu` 오류로 돌아오고, 화면이 CPU로 다시 할지 묻는다.
  분석 설정의 보통 분석은 예전처럼 GPU 메모리가 부족하면 CPU로 다시 실행한다(이번에 바꾸지 않음).
- 모델별 채보는 `TranscriptionRequest.stems_key`로 보관한 결과를 읽어 같은 피치·음표 설정으로 돌린다. 피치 캐시 키에 분리 결과 id가 들어가
  모델별로 따로 쌓인다. 지금 분석에 쓰는 결과는 바꾸지 않는다.
- A/B 청취: 비교 모드가 재생 트랙 `cmp_a`·`cmp_b`를 올리고 `AudioPlayer.set_track_states`로 솔로를 한 번에 바꾼다. 스트림을 다시 만들지
  않으므로 위치·반복·속도가 그대로고, `PcmMixer`의 음량 램프가 12ms 크로스페이드를 만든다. 장치 버퍼(200ms) 때문에 들리는 시점은 그만큼 늦다.
- 분석 소스 선택: `ModelStore.activate`(위쪽 stems.json만 바꿈) → 재생 트랙 다시 읽기 → `apply_analysis(keep_edits)`. 바뀔 항목은
  `source_switch.preview`가 같은 함수로 미리 계산해 보여 준다. A/B로 고른 키만 `analysis/model_compare.json`에 적는다.

## v0.6 보컬 다듬기

| 모듈 | 책임 |
|---|---|
| `engine/hybrid.py` | Hybrid 구간 계획(샘플 번호 경계, 빈틈·겹침 불가), 편집 연산(나누기·합치기·경계 이동·모델 지정·새 구간·지우기), 소스 상태 검사(결과 없음·다시 만들어짐·체크포인트 변경 → 검증 필요), 결합(직선 교차, 구간 이득, 음량 맞춤 선택, 잘림 방지) → 보관소 항목 `hybrid-<해시>`, 오래된 Hybrid 결과 정리(지금 쓰는 것 + 최근 2개 유지) |
| `engine/dsp/pitch.py` | `track_pitch(reuse=…)`: 30초 청크의 16kHz 입력이 이전 결과와 비트 단위로 같으면 그 청크의 f0·확률을 옮김. 온셋·RMS는 늘 새로 계산 |
| `engine/transcription.py` | 분리 소스가 Hybrid면 그 소스·이전 Hybrid의 피치 캐시를 재사용 후보로 작업 프로세스에 넘김. 활성 Hybrid는 설정의 분리 모델로 덮어쓰지 않음. 음표 검출 v4 |
| `engine/pitch_post.py` | 재발음 지표 v4: 음량 하락 또는 (앞뒤가 유성·같은 높이인 곳의) 유성 확률 하락 |
| `engine/boundaries.py` | 음 끝 잔향 자르기 (실험, 기본 꺼짐) |
| `engine/merge.py` | `carry_note_ids`: 재분석에서 그대로인 자동 음표는 이전 id를 이어받음 (가사 연결·검토 상태 유지) |
| `compare/suggestions.py` | 교정 제안 6종, 근거 문장, 규칙 점수(확률 아님), 지난 제안 판정, 적용 계획(음표만 계산) |
| `compare/quality.py` | 정답 없는 지표, 검토 현황 숫자, 참조 악보 비교(단서), 모델별 지표 |
| `compare/review.py` | 음절 정렬 규칙 추가: 음표 하나에 음절 몰림, 이웃 음절 겹침, 정렬 확신 낮음, 연결 음표가 음절 밖 |
| `app/hybrid_controller.py`, `app/widgets/hybrid_lane.py` | Hybrid 편집 모드(모델 비교 모드의 왼쪽 탭), 레인(끌기 중에는 기록하지 않고 놓을 때 한 번), 만들기·전후 비교·분석 소스 전환 |
| `app/suggestions_controller.py` | 교정 제안 탭, 피아노 롤 미리보기(`scene.set_preview`), 여러 제안 적용을 실행 취소 한 단계로 |
| `app/quality_controller.py` | 품질 탭, 숫자 → 검토 탭 종류 필터 |

저장: `analysis/hybrid.json`(sonatlas.hybrid v1), `analysis/suggestions.json`(sonatlas.suggestions v1). 둘 다 원자적 쓰기 +
`.bak`. 깨진 파일은 프로젝트를 열고 경고만 남기며 지우지 않는다. 더 새로운 버전 파일은 읽지 않는다. 계획을 지우면 파일은
`.removed.bak`으로 돌린다. 문서 필드 `hybrid`·`suggestions`는 `SetFieldCommand`로 바뀌어 실행 취소된다.

### v0.6.1 피치 다시 찾기 구간

`AnalysisSettings.pitch_regions` = [(시작초, 끝초, 최저Hz, 최고Hz)] (프로젝트에만 저장). 파이프라인은 곡 전체 피치(캐시)를 읽은 뒤
구간마다 작업 프로세스 명령 `pitch_region`을 부른다(`dsp/pitch.track_region`: 같은 100fps 격자, 앞뒤 1초 덧붙임, pYIN 문턱 분포 베타(1,4),
좁은 음역). 홀/짝 배음 비가 0.15 미만인 프레임(높은 목소리의 서브하모닉)은 버린다. 다시 찾은 프레임만 바꾸고 나머지는 원래 피치를 둔다.
구간 결과는 `pitch_region` 단계로 따로 캐시한다(구간·음역·입력 결과 id가 키). 음표 재검출은 끼워 넣은 피치 곡선을 그대로 쓴다.

## v0.7.2 목적별 피치 · 비브라토 v2 · 호흡 v2

| 모듈 | 책임 |
|---|---|
| `engine/pitch_policy.py` | 분석 목적(음표·비브라토·발성 경계·피치 이동·음정 비교·성부·멜리스마)마다 쓸 피치 결과. `analysis/pitch_policy.json`. 음표와 성부는 고정(음표 검출 문턱이 pYIN 기준, 성부는 다중 피치). 기본은 모두 pYIN |
| `engine/pitch_runs.py` | 모델별 결과 저장·재사용. 작업 프로세스의 최대 RAM·VRAM(`info["resources"]`)과 CPU로 바뀐 이유(`device_reason`) 기록 |
| `engine/acoustics/refine.py` | 비브라토 구간의 원본 파형에서 배음 순간 주파수를 구해 속도·폭을 다시 잼. 실패하면 모델 곡선 값을 쓰고 `measured_from="curve"`로 적음 |
| `engine/acoustics/breath2.py` | 8개 대역의 비주기 성분 크기, 크기까지 본 노래 판정, 대역별 잡음 바닥, 사건 규칙. 확률이 아니라 규칙 점수 |
| `engine/acoustics/breath.py` | v1(고를 수 있음), 사용자 확정·제외를 번호가 아니라 시간으로 잇는 `user_marks`·`rematch` |
| `engine/acoustics/run.py` | 목적별 곡선으로 분석, 고른 분석만 다시(`only`), 이전 결과 보관(`archive`), 다중 보컬이 겹친 비브라토는 불확실 |
| `compare/pitch_check.py` | 모델끼리 다른 구간(유성 불일치·옥타브·짧은 튐·비브라토 폭)을 묶은 목록, 모델별 비브라토. `analysis/pitch_check.json` |
| `compare/adaptive.py` | 구간별 추천과 근거(홀/짝 배음, 파형에서 다시 잰 값과의 거리), 추천하지 않는 이유, 사용자가 채택한 구간을 이은 복합 곡선(`composite`) |
| `lyrics/timing_check.py` | 음절 시간과 발성 경계·숨·연결 음표를 견줘 교정 제안(`suggestions` 종류 `syllable`)과 검토 항목을 만듦. 직접 고친 음절은 건너뜀 |
| `app/pitch_check_controller.py` | 보컬 정밀 → 목적별 / 교차 검증 화면 |
| `app/widgets/guides.py` | 음절 제안의 바꾸기 전(점선)·뒤(실선)를 가사·파형·스펙트로그램 줄에 같이 그림 |
| `engine/validation.py`, `app/validation_dialog.py` | 검증 자료의 정답 고치기(피치·비브라토·호흡·발성·음절). 고치지 않은 정답은 자동 분석 값이라고 적음 |

- 무성 구간은 어느 단계에서도 이어 붙이지 않는다. 모델 결과를 공통 격자로 옮길 때도 빈 곳은 빈 채로 둔다.
- 복합 곡선은 프로젝트의 분석 곡선을 바꾸지 않는다. 채택한 구간의 해시가 출처에 들어가 구간이 바뀌면 '재분석 필요'가 된다.
- 평가 순서: 생성기 고정(`0b684dc`) → 개발 자료로 규칙 정함 → 규칙 커밋(`e705a70`, `e345c47`, `0a9dc3f`) → 최종 자료를 한 번 측정(`docs/eval_v072/`).
  규칙을 바꾸면 최종 자료를 새로 만들어야 한다.
- 전체 시험(0.7.2, 리눅스·GPU 없음, 재생은 빈 출력 장치): 827 통과, 2 건너뜀. 실제 노래·Windows·CUDA는 미실행.

## v0.8.5 의심 구간 고치기, 다시 듣기, 음소 경계, MusicXML의 시각

v0.8.0 위에 얹었다. 분리, F0, 메인 보컬의 F6·F7, 받아쓰기의 처음 값은 바뀌지 않는다. 새 판정은 모두 초안과 표시로만 남는다.

| 모듈 | 책임 |
|---|---|
| `lyrics/recheck.py` | 한 줄로 뭉개진 되풀이와 덮지 못한 소리를 찾아(`places`) 쉼에서 끊은 짧은 창으로 나누고(`windows`), 다시 들은 것을 고른다(`choose`). 부른 횟수를 짐작해 늘리지 않는다. `Budget.thin`이 켜져 있을 때만 돈다 |
| `lyrics/range_fit.py`, `app/range_fit_controller.py`, `app/widgets/range_fit_bar.py` | 피아노 롤의 구간 맞추기 (v0.8.7). 후보(`Candidate`)는 문서 밖에 있고 `apply`가 고른 음절만 한 번에 넣는다. 그사이 그 음절이 바뀌었거나 순서가 뒤집히면 넣지 않는다. 메인 보컬과 화음 성부가 같은 줄을 쓴다 |
| `app/guide_controller.py`, `app/widgets/{start_page,next_step}.py` | 시작 화면, '다음 할 일'(상태 → 할 일 하나, `next_step.step`은 화면 없는 규칙), 고치는 것·듣는 것 표시, 옆 패널 접기, 창을 화면에 맞추기 (v0.9.0). 문서와 설정을 바꾸지 않고 메뉴의 QAction만 부른다 |
| `app/widgets/{fold,flow}.py` | 접었다 펴는 묶음, 폭이 모자라면 다음 줄로 넘기는 배치, 패널을 스크롤 안에 넣기 (v0.9.0) |
| `app/remedy.py`, `app/qt_korean.py` | 오류 문구 → 지금 할 수 있는 일 하나, Qt 기본 단추의 한국어 (v0.9.0) |
| `engine/harmony/range_align.py` | 의심 구간을 앞뒤의 확실한 음절 사이로 넓히고(`Range`), 직접 정한 시작점(`pins`)을 지나는 경로를 찾아 그 안의 음절만 새로 놓는다. 음절마다 자동 / 앵커를 쓴 것 / 손으로 고친 것을 적는다 |
| `lyrics/ctc.py` · `engine/harmony/align_risk.py` | 확률표를 누그러뜨려 다시 놓기, 가사 밖의 소리를 덜 봐주기를 더해 의심 점수 하나로 합친다. 까닭을 문장으로 남긴다. 고른 시작에는 25ms를 앞당겨 적는다 |
| `engine/harmony/lyric_leak.py` | 두 성부에 넣어 둔 가사(`known`)와 음의 겹침(`apart`)을 더 본다. 소리의 비교는 두 파형의 지문으로 보관하고, 가사를 바꾸면 글자만 다시 견준다 |
| `engine/harmony/phone_edges.py` · `phone_weights.py` | 음소 경계를 유형별로 소리에서 잰다. 5ms마다 뽑은 특징과 유형마다 정한 가중치로 분포를 구하고, 한자리에 모이지 않으면 비운다. 모델 파일이 없다 |
| `export/common.py`의 `score_time` | MusicXML의 시간축. `bars`는 v0.8.0과 바이트까지 같다. `clock`은 첫 빠르기 하나와 64분음표 격자를 쓴다. `fine`(v0.9.2)은 마디와 빠르기 변화를 두고 격자만 64분음표로 한다 |
| `export/score_loss.py`, `app/widgets/score_time.py` | 세 가지 적는 법에서 사라질 쉼, 어긋날 시각, OpenUtau가 읽을 때 밀릴 시각을 저장 전에 계산해 두 내보내기 창에 보인다 (v0.9.2). 파일은 바꾸지 않는다 |

**구간만 다시 맞추기.** 창은 앞뒤의 확실한 음절까지만 자른다. 그 음절과 잠근 음절, 사용자가 정한 시작은 경로가 지나야 하는 점이다. 지날 수 없으면 까닭을 말하고 아무것도 바꾸지 않는다. 결과는 앞의 초안을 가리키는 새 초안이고, 작업본에는 고른 음절만 한 번의 실행 취소 단위로 들어간다.

**다시 듣기의 한도.** v0.8.0의 시계 하나를 같이 쓴다. 다시 들을 창은 두 번까지만 훑고, 첫 창에서 모델이 멈춰도 작업 프로세스를 끝내는 시각은 그대로다. 보관본의 열쇠에는 켰을 때만 `thin`이 들어가므로 끈 때는 v0.8.0의 결과를 다시 쓴다.

평가 규칙과 수치는 [docs/eval_v085/README.md](eval_v085/README.md)에서 이어진다.

## v0.8.0 인식 한도, 정렬 경고, 음소, 성부 간 누설

v0.7.6의 성부별 가사 위에 얹었다. 메인 보컬의 F6·F7, 기본 분리, F0, 내보내기의 처음 값은 바뀌지 않는다. 새로 판정한 것은 모두 초안이나 표시로만 남고, 작업본은 사용자가 고른 것만 바뀐다.

| 모듈 | 책임 |
|---|---|
| `lyrics/budget.py` | 인식의 시간과 되풀이 한도. `Budget`(설정) → `Meter`(성부 하나의 단조 시계) → `Ladder`(창 하나의 온도 올리기). 같은 말에 빠진 디코딩을 일찍 끊는다 |
| `engine/worker_client.py`의 `limit_s` | 모델이 돌아오지 않을 때 작업 프로세스를 끝낸다. 작업 쪽이 `limit` 사건으로 남은 시간을 알린다. 시간 초과(`AnalysisTimeout`), 취소, 실패를 다른 예외로 낸다 |
| `engine/harmony/line_check.py` | 줄마다 근거를 모아 처음에 고를지 정한다. 자막 문구, 되풀이, 깨진 글자, 낮은 점수 |
| `engine/harmony/align_risk.py` · `lyrics/ctc.py` | 고른 시작 자리의 사후 확률, 줄만 따로 맞춘 시각과의 차이로 '크게 어긋났을 수 있음'과 '미확정'을 붙인다. 시각은 고치지 않는다 |
| `lyrics/recognizers.py` · `qwen_asr.py` · `whisper_local.py` | 인식 모델의 공통 어댑터. 능력과 이용 조건(`Spec`), 파일 확인(`check`), 결과 확인(`validate`) |
| `lyrics/phones.py` · `engine/harmony/phone_timing.py` | 음소와 경계, 편집 규칙 · 무성 자음 뒤에 성대가 울리기 시작한 자리만 잼 |
| `engine/harmony/lyric_leak.py` | 두 성부의 초안과 파형을 견줘 줄마다 누설·원래 성부·함께 부름·다른 말·보류로 나눈다 |
| `project/keep_copy.py` | 구버전에서 저장하면 음표를 잃을 프로젝트를 알아보고 원본 보존 사본을 만든다 |
| `app/widgets/phone_lane.py` | 피아노 롤을 확대했을 때 나오는 음소 줄 |
| `devtools/install_check.py` | 한글·공백 경로, 디스크 부족, 손상 모델, 업그레이드 앞뒤의 지문 |
| `devtools/long_run.py` | 실제 메인 창으로 긴 음원, 여닫기, 오래 쓰기를 되풀이하며 메모리·스레드·잡은 파일·화면 지연·취소 시간을 잰다 (v0.9.5) |
| `devtools/windows_all.py` | 진단, 긴 음원, 시험을 차례로 돌리고 비식별한 결과를 묶음 하나로 만든다. 지운 뒤에 이름이나 경로가 남아 있으면 그 파일을 묶지 않는다 (v0.9.5) |

**한도.** 자동 한도는 첫 디코딩이 이 컴퓨터에서 걸린 시간의 배수다(창 4배, 성부는 창 수 × 8배). 시계 하나를 창과 빈 구간 다시 듣기가 함께 쓰므로 다시 해도 처음으로 돌아가지 않는다. 창마다 다시 듣기는 두 번이고, 같은 말만 되풀이한 시도는 세지 않는다(온도는 여섯이 끝이다). 세면 되풀이가 이어질 때 그 가운데 하나를 쓸 수밖에 없다. 시간에 걸려 끊긴 결과는 '처리하지 못한 구간'을 적은 초안으로만 남고 보관본(캐시)으로 쓰지 않는다. 메인 보컬은 한도를 넘기지 않으므로 예전과 같은 길로 돈다.

**취소.** 인식과 정렬은 작업 프로세스에서 돈다. 취소하면 그 프로세스를 끝내므로 모델 호출이 돌아오지 않아도 멈춘다. 다음 성부는 새 프로세스에서 시작한다.

**줄을 고르는 규칙.** 자막 문구라는 까닭 하나로 버리지 않는다. 인식 모델과 상관없는 정렬 모델이 같은 자리에서 그 글자를 찾았고, 단어 확률이 충분하고, 시각이 맞고, 네 음절 이상이고, 앞뒤에 받아쓰지 못한 소리가 없으면 고른다. 되풀이는 하나만으로 빼지 않는다.

**인식 모델.** 기본 Whisper를 고르면 요청에 아무것도 더하지 않아 보관본의 열쇠가 v0.7.6과 같은 길로 정해진다. 다른 모델은 사용자가 폴더를 고른 뒤에만 돌고, 파일의 지문이 열쇠에 들어간다. 파일이 빠지거나 깨지면 멈추고 까닭을 말한다. 다른 모델로 대신하지 않는다. Qwen3-ASR은 요구하는 패키지의 판이 앱과 달라 따로 만든 Python 환경에서 돈다.

**음소.** `LyricGuard.phones`에 음절 id로 든다. `region.json`의 가사 안과 `voice_lyrics/phones.json`에 함께 적는다. 0.7.6까지는 이 칸을 모르고 버리므로 사본에서 되찾는다. 재지 못한 경계는 비우고 까닭을 적는다. 음절을 똑같이 나누지 않는다.

**누설.** 짝마다 글자가 같은 비율, 소리 크기의 차이, 그 성부 자신의 음이 있는 시간, 두 음의 높이가 같은 시간, 두 파형이 닮은 정도를 잰다. 글자가 같고 훨씬 작고 파형이 상대의 사본이어야 '누설'이다. 결과는 짝마다 두 초안과 두 파형의 지문으로 보관해, 한 성부가 바뀌면 그 성부가 든 짝만 다시 계산한다. 가사를 복사하거나 지우지 않는다.

평가 규칙과 수치는 [docs/eval_v080/README.md](eval_v080/README.md)에서 이어진다.

## v0.7.6 성부별 가사

화음 구간의 성부 하나마다 자기 분리 파형을 듣고 가사를 받아쓰거나, 이미 있는 가사의 시간만 맞춘다. 결과는 언제나 초안이고 작업본은 사용자가 고른 것만 바뀐다. 메인 보컬의 F6·F7과 메인 가사는 그대로다.

```
region.json(성부·음표·가사)   separations/<id>/slot_N.wav(분리 보관본)
        └────── voice_input.resolve ──────┘   (구간, 성부, 분리 결과, 대응) → 쓸 파형 하나와 시간축
                      │
          voice_jobs.run (성부마다 차례로)
                      │
   voice_lyrics.recognize / align / check_bounds ── voice_evidence (무음·숨·잔향·허밍·누설, 음절 경계)
                      │
          drafts/<id>.json (고치지 않는 초안)
                      │  lyric_plan.make → 화면의 줄·음절 표 → 사용자가 고른 것
          lyric_plan.apply → RegionCommand (실행 취소 한 번)
```

| 모듈 | 책임 |
|---|---|
| `engine/harmony/voice_input.py` | 성부에 분리 파형을 짝짓는다. 대응이 불확실하면 '듣고 확인'을 요구하고, 없거나 깨졌으면 까닭을 말한다. 나누지 않은 보컬이나 가이드로 대신하지 않는다. 샘플 ↔ 원곡 시각 변환은 `Axis` 한 곳에서 한 번 |
| `engine/harmony/voice_lyrics.py` | 인식(Whisper → 줄마다 자기 시간 안에서 MMS_FA 정렬), 시간 맞추기(Whisper를 부르지 않음), 경계 검토(모델 없음) |
| `engine/harmony/voice_evidence.py` | 10ms마다의 소리 크기·유성·밝기로 의심할 까닭을 따로따로 적는다. 다른 성부와 글자가 같다는 것은 누설의 근거로 쓰지 않는다 |
| `engine/harmony/voice_jobs.py` | 성부를 차례로 돌린다. 끝난 초안은 바로 저장한다. 저장 직전에 프로젝트·성부·파형이 그대로인지 다시 묻는다 |
| `engine/harmony/lyric_plan.py` | 초안과 지금 작업본을 견줘 줄마다 새것·바뀜·충돌·잠금·지운 가사로 나눈다. 계획 뒤에 작업본이 바뀌었으면 넣지 않는다 |
| `lyrics/raw.py` · `guard.py` · `draft.py` · `attention.py` | 입력한 원문과 분석용 글자의 대응 · 잠금과 지운 가사 · 초안 형식 · 확인할 음절 |
| `lyrics/pronunciation/{candidates,common,numbers}.py` | 다르게 읽을 수 있는 후보와 근거 · 사용자 공통 사전 파일 · 숫자 읽기 후보 |
| `project/voice_lyrics.py` | 초안 보관소와 잠금·원문의 사본(`index.json`) |
| `export/sung.py` | 내보내기 복사본의 가사를 발음대로 바꾼다 |
| `app/voice_lyrics_controller.py` · `voice_text_controller.py` | '가사 인식' 쪽과 '성부 가사' 쪽 |

**보호.** 상태(자동·수동·수정·확정)는 새로 저장하지 않고 있던 기록에서 읽는다. 새로 적는 것은 잠금, 지운 가사, 구간 언어, 입력한 그대로의 원문이고 `region.json`의 가사 안 `guard`에 든다. 0.7.4~0.7.5.2는 `guard`를 모르고 저장할 때 버리므로 `voice_lyrics/index.json`에 사본을 둔다. 구버전이 저장한 구간을 열면 사본에서 음절이 그대로 있는 것만 되찾는다. 초안은 어느 구간의 `results`에도 적지 않아 구버전이 구간 전체의 결과로 오인하지 않는다.

**처음에 고르는 줄.** 빈 자리에 들어가는 줄만 골라 두고, 소리가 없거나 허밍·누설로 보이는 줄, 인식 확신이 낮은 줄(로그확률 −1.0 미만, 단어 확률 평균 0.5 미만), 정렬 점수 평균이 0.12보다 낮은 줄은 초안에 남기되 고르지 않는다. 문턱은 합성 노래로 정했다.

**발음 사전.** 개별 음절의 수동 발음 → 프로젝트 사전 → 공통 사전 → 기본 발음기 순서다. 성부의 가사에는 그 가사에 쓰인 항목만 함께 저장하므로 다른 컴퓨터에서 열어도 발음이 같다. 사전을 고치면 바뀔 자동 발음만 보여 주고, 분리·채보·Whisper는 다시 돌지 않는다.

**Whisper 인코더.** 같은 30초 창을 온도만 올려 다시 디코딩할 때 인코더 출력을 다시 쓴다(`asr._encode_once`). 입력과 어텐션 계산 방식이 모두 같을 때만이라 결과는 비트까지 같다. 단어 시각을 잴 때 Whisper가 SDPA를 끄므로 그때는 따로 계산한다.

### 형식마다 담기는 가사

| 형식 | 가사 자리 | 발음 | 한 음절이 여러 음표일 때 | 음절 시각 |
|---|---|---|---|---|
| USTX | 원문 또는 발음대로. 영어는 단어 전체와 `+` | 발음대로를 고르면 가사 자리에 | `+~` | 음표 시각만 |
| UFData | 원문 또는 발음대로 | 발음대로를 고르면 가사 자리에 | 고른 표기(`-`, `+`, 빈칸 등) | 음표 시각만 |
| MIDI | 원문 또는 발음대로, 인코딩 선택 | 발음대로를 고르면 가사 자리에 | 고른 표기 | 음표 시각만 |
| MusicXML | 원문 또는 발음대로 | 발음대로를 고르면 가사 자리에 | 이음줄 | 16분음표 격자 |
| JSON | 원문 | 발음·출처·상태를 따로 | 연결 목록 그대로 | 있음 |
| CSV | 원문 | `음절과 발음` 표를 켜면 따로 (화음은 처음에 꺼짐) | 연결 음표 번호 | 있음 |
| LRC | 원문 | 없음 | 없음 | 줄 시각. 켜면 음절 시각 |

바꾸는 것은 내보내기 복사본뿐이다. 읽는 법을 모르는 음절은 원문을 두고 개수를 알린다. 직접 정한 발음이 파일에 들어가지 않으면 미리 알린다. OpenUtau의 `+` 규칙은 공개 소스에서 확인했고 OpenUtau에 가져와 보지는 않았다.

## v0.7.5.2 저장본에서 되찾는 사용자 편집과 30초 경계 보정본

**구버전이 지운 편집을 저장본에서 되찾는다.** v0.7.5.1의 되돌리기는 자동 음표만 돌려줬다. 사용자가 고친 값은 작업본에 남아 있지 않으므로 저장본(`region.json.bak`, `backup/`)과 견줘야 한다.

| 모듈 | 책임 |
|---|---|
| `project/edit_recovery.py` | 저장본을 찾고(읽기만), 이 구간의 것인지 확인하고, 음표·가사 연결·발음·보호 구간·지운 표시를 하나씩 견준다. 되찾기 직전의 작업본과 쓴 저장본을 `backup/<시각>-before-edit-recovery/`에 남긴다. 남기지 못하면 되돌리지 않는다 |
| `app/take_recovery_dialog.py` | 저장본을 고르고, 항목마다 지금 값과 저장본의 값을 나란히 보고, 고른 것만 되돌린다. 실행 취소 한 단계 |

- 사라졌다고 말하는 것은 저장본 바로 다음의 저장이 재채보 결과를 구간 전체에 반영했고 거기서 편집이 통째로 빠졌을 때만이다. 나머지는 '보류'이고 사용자가 고른다. 시각만 보고 저장본을 고르지 않는다.
- 저장본 뒤에 고치거나 지운 것, 새로 이은 음절, 잠근 성부는 바꾸지 않는다. 편집이 든 저장본이 없으면 '자동 음표만 복원 가능'이라고 적는다.
- 이 버전은 구버전이 저장한 `region.json`을 덮어쓰기 전에 `backup/<시각>-before-harmony-save/`에 남긴다. 그래서 정하지 않고 저장해도 나중에 되찾을 수 있다.
- 구버전의 실제 코드로 왕복한 표는 [recovery.md](eval_v0752/recovery.md).

**30초 경계 보정본 (실험, 사용자가 누를 때만).** 분리는 공식 방식(S0) 그대로 두고, 끝난 결과에서 튄 슬롯의 경계 앞뒤 23.2ms만 다시 쓴다. 조각의 시작과 슬롯 번호를 바꾸지 않으므로 F0·음표·성부 대응이 그대로다.

| 모듈 | 책임 |
|---|---|
| `engine/harmony/patches.py` | 계산. 경계 앞과 뒤에서 'S0 ÷ 혼합음'의 마스크를 재서 경계 너머로 늘리고, 더해서 1이 되는 가중치로 10ms(걸리면 5, 2.5ms)에 걸쳐 잇는다. 새 클릭·상쇄·고음 증가가 하나라도 있으면 그 슬롯을 버리고 S0를 둔다. 보조 조각을 읽는 방식(L2·L3)도 들어 있으나 평가 도구만 부른다 |
| `engine/harmony/repair.py` | 보관한 결과 하나를 고친다. 설정은 평가에서 고정한 것 하나다. 모델을 부르지 않고 모델 폴더가 없어도 된다 |
| `project/separation_fix.py` | `fix.npz`(고친 조각)와 `fix.json`(원본 해시, 설정, 자리마다 적용·보류·실패와 이유). 읽을 때마다 원본에 조각을 끼우고 해시를 확인한다. 다르면 오류를 낸다. **원본을 대신 내주지 않는다** |
| `export/separated_export.py` | 보정본은 `_separated_fixed.wav`, 목록은 `separated_fixed_manifest.json`. 원본과 이름이 달라 서로 덮어쓰지 않는다 |

- 원본의 `slot_N.wav`와 `meta.json`은 읽기만 한다. 고친 자리가 없으면 아무것도 저장하지 않는다.
- 다시 채보하려면 목록에서 보정본을 고르고 [이 성부 다시 채보]를 누른다. 결과는 `fixed_pitch_N`에 따로 둔다.
- 0.7.5와 0.7.5.1은 `fix.*`를 읽지 않아 원본만 보인다. 저장해도 지우지 않고, 분리 결과를 지우면 함께 지운다(`docs/eval_v0752/fixed.py`).
- 판정은 [final.md](eval_v0752/final.md). 경계 60곳 가운데 44곳의 클릭이 2곳으로 줄었고 고친 구간 밖은 비트까지 같다. 뒤바뀐 성부는 고치지 않는다.
## v0.7.5.1 재채보 결과의 자리와, 채택하지 않은 조각 겹쳐 잇기

**재채보 결과를 구간 전체의 결과와 다른 곳에 둔다.** 0.7.4~0.7.4.5는 `region.json`의 `results`를 모두 구간 전체의 결과로 읽는다. 0.7.5가 한 성부짜리 결과를 거기에 넣어서, 구버전이 그것을 구간 전체에 반영하면 다른 성부의 음표가 사라졌다.

| 모듈 | 책임 |
|---|---|
| `project/voice_results.py` | `analysis/harmony/voice_results/`에 한 성부짜리 결과를 둔다. 구버전은 이 폴더를 읽지도 지우지도 않는다. 0.7.5가 쓴 것은 저장할 때 `backup/`에 사본을 남기고 옮긴다. 열기만 하면 파일이 바뀌지 않는다 |
| `project/take_recovery.py` · `app/take_recovery_dialog.py` | 구버전에서 이미 사라진 자동 음표를 '사라짐'과 '보류'로 나눠 보여 주고 고른 것만 되돌린다. 그 음표의 가사 연결은 직전 저장본에서 가져와 다시 잇고, 그 사이 다른 음표에 이은 음절은 건드리지 않는다. 실행 취소 한 단계 |
| `engine/harmony/state.py` | 구간의 `takes`(한 성부)와 `results`(전체)를 나눈다. 분석·비교·내보내기의 결과 목록에는 `results`만 나온다 |

- 결과가 한 성부짜리인지는 이름이나 성부 수로 짐작하지 않고 만든 방식의 기록으로 정한다. 독창을 분석한 정상 결과는 옮기지 않는다. 가릴 수 없는 결과는 그대로 두고 알린다.
- 구버전 일곱 판의 실제 코드로 왕복한 표는 [old_versions.md](eval_v0751/old_versions.md). **0.7.5 프로젝트를 이 버전에서 한 번 저장하지 않으면 위험이 그대로다.**

**30초 조각을 겹쳐 잇는 방식(평가 도구에만 있음)**. 최종 평가에서 새 상쇄 3곳과 뒤바뀜 시간 증가로 기준에 미달해 앱은 쓰지 않는다. 앱의 분리는 언제나 공식 방식이고 30초 경계에서 딱 소리가 날 수 있다(v0.7.5.2부터 따로 고칠 수 있다). 아래는 다시 시도할 사람을 위한 기록이다. 모델의 파형은 혼합음의 STFT에 마스크를 곱한 것이라, 딱 소리는 조각이 바뀔 때 마스크가 튀어서 난다. 같은 자리를 두 조각이 읽으면 위상이 같으므로 합이 1인 가중치로 섞을 수 있다.

- 순서: 0.5초 겹쳐 읽기 → 조각 전체의 음색으로 슬롯 짝짓기 → 음색만으로 가르기 어려운 슬롯은 겹친 구간의 파형·F0로 확인 → 두 조각의 차이가 가장 작은 자리에서 1,024표본에 걸쳐 섞기. 엇갈린 슬롯은 검토할 자리로 남긴다.
- 조각 끝 8,192표본은 섞는 데 쓰지 않는다. STFT가 바깥의 0을 보는 자리다.
- 분리 기록의 열쇠(`key.join`)에 방식·버전·값이 들어가 캐시가 섞이지 않는다. 겹친 구간의 원래 두 조각은 `joins.npz`에 둔다. 공식 방식으로 만든 결과의 열쇠와 파일은 0.7.5와 같다.
- 판정과 기준은 [docs/eval_v0751/final.md](eval_v0751/final.md). 앱은 이렇게 만든 결과가 프로젝트에 있으면 읽고 이은 방식을 적어 보여 줄 뿐이다.

## v0.7.5 성부 음원 분리

화음 분석(`Project.harmony`)과 따로 둔다. 분리 파형은 `analysis/harmony/separations/sep_*/`에만 있고, 음표·가사·메인 보컬 파일은 이 결과를 읽지 않는다. 작업본이 바뀌는 길은 [작업본에 반영…] 하나다.

| 모듈 | 책임 |
|---|---|
| `engine/harmony/vespa.py` | 모델 두 개(PQ-STFT 채보기, 분리 헤드)의 식별값과 폴더 검사. 크기·설정으로 먼저 가르고 실행할 때 SHA-256으로 확정. linear 폴더와 섞이면 이유를 말한다 |
| `engine/harmony/vespa_model.py` | 공식 코드의 이식(torch만 씀). 30.0002초 조각을 겹치지 않고 잇는 공식 동작을 그대로 둔다. 오차는 `docs/eval_v075/parity.json`. v0.7.5.1부터 `setting`을 주면 조각을 겹쳐 읽는다 (평가 도구만 준다) |
| `engine/harmony/joins.py` (v0.7.5.1) | 겹쳐 읽은 두 조각의 슬롯을 음색으로 짝짓고 겹친 구간으로 확인한 뒤, 차이가 가장 작은 자리에서 합이 1인 가중치로 섞는다. 공식 출력과 다르다. 앱은 쓰지 않고 평가·점검 도구만 쓴다 |
| `engine/harmony/suspects.py` (v0.7.5.1) | 누설·배음일 수 있는 슬롯에 이유를 단다. 지우거나 숨기지 않는다 |
| `engine/harmony/separate.py` | 작업 프로세스 안의 분리(`harmony_separate`), 원본 샘플 기준 `[start, end)` 자르기, 의심 자리, 용량 확인, 캐시 재사용, 보관. 슬롯과 성부의 짝 제안 |
| `project/separation_store.py` | 임시 폴더에 쓰고 다시 읽어 확인한 뒤 이름을 바꿔 공개. 미완성 폴더는 목록에 없고 다음에 열 때 지운다. 해시가 다르면 재생하지 않는다 |
| `engine/harmony/revoice.py` | 슬롯 하나를 기존 단일 보컬 피치 분석·음표 검출로 채보. 기존 결과·모델 F0·재분석 비교 |
| `export/separated_export.py` | WAV 내보내기. 구간·원곡 길이, 공통 감쇠, 충돌·용량 확인, 다시 읽어 확인 |
| `app/separation_controller.py` · `separation_listen.py` · `separation_export_dialog.py` · `widgets/separation_page.py` | '음원 분리' 탭. 듣기는 재생기에 트랙을 넣고 크기만 바꾼다. 재생 위치는 건드리지 않는다 |
| `devtools/voice_sep_*.py` · `vespa_parity.py` | 채점기, 합성 자료, A~E 비교, 실기기 점검, 공식 코드와의 차이 |

- 앱은 가중치를 내려받지 않는다. 시작, 프로젝트 열기, 목록 조회에서 네트워크를 쓰지 않는다.
- 다시 채보한 결과를 반영하면 성부가 하나뿐인 자동 결과가 `results`에 남는다. 0.7.5는 이것을 구간 전체에 반영하지 못하게 막지만 0.7.4.5까지는 막지 않는다(`docs/eval_v075/roundtrip.md`). 0.7.5.1에서 자리를 옮겼다(위).
- 평가는 `2ad2b30`에서 고정하고 최종 64개를 한 번 쟀다([docs/eval_v075](eval_v075/README.md)). 분리·채보·채점을 바꾸면 최종 자료를 새로 만들어야 한다.

## v0.7.4.5 성부 연결 경고와 구간 교환

- **검사** `engine/harmony/links.py`: 세 분석 방식의 결과를 같은 규칙으로 본다. 성부별 피치 곡선과 섞인 소리만 받아 `지금 연결의 비용 − 교환의 비용`을 잰다. 규칙 점수이고 확률이 아니다.
  만났다는 사실만으로 '의심'을 달지 않는다. 연결 검사는 분석과 버전·캐시가 따로라서 예전 결과의 캐시 키가 바뀌지 않는다.
- **저장**: 경고는 자동 결과의 `links`(`{"version", "items"}`), 사용자의 결정은 `marks`에 근거 지문과 함께 둔다. 근거가 달라진 경고에는 예전 결정을 쓰지 않는다. 0.7.4~0.7.4.4가 저장하면 `links`만 빠진다.
- **교환** `edits.plan_swap` → `LinkSwapDialog` → `apply_swap`: 옮길 음표·남는 음표·이유를 먼저 계산해 보여 주고, 적용할 때 구간이 그사이 바뀌었으면 멈춘다. 교환과 결정이 실행 취소 한 단계다.
- **화면** `app/widgets/link_box.py`(검토 탭의 확인 상자, '지금 연결'과 '교환하면'), 피아노 롤 위의 '연결' 줄(`app/pianoroll/voices.py`).
- **평가** `devtools/harmony_link_eval.py`(사건 채점, 단계별 누락), `harmony_combine.py`(A~F, 앱에는 없음), `harmony_real_eval.py`(실제 보컬 등록·검사·평가), `m0tet_check.py`(실기기 점검).
- 규칙과 채점기는 `0225a53`에서 고정하고 최종 89개를 한 번 쟀다. 목표에 못 미쳤다([docs/eval_v0745](eval_v0745/README.md)). 규칙을 바꾸면 최종 자료를 새로 만들어야 한다.

## v0.7.4.4 M0TET linear 연결

- **실행부** `engine/harmony/m0tet_model.py`: 공식 코드 `Junst/M0TET` `f5b415c`(MIT)에서 `linear/` 추론에 필요한 부분만 torch로 옮겼다. torchaudio·safetensors·huggingface_hub를 쓰지 않는다.
  바꾼 곳과 이유는 파일 첫머리에, 고지는 `LICENSE-m0tet.txt`에 있다. 원본과 견준 값은 `docs/eval_v0744/m0tet_run.md`.
- **허용하는 가중치** `m0tet.py`: 크기와 SHA-256이 고정값과 같은 `model.safetensors` 하나. 크기는 고를 때, 해시는 작업 프로세스가 읽을 때마다 본다. 다른 파일은 `m0tet_broken`으로 끝난다.
  내려받는 코드는 없다. 폴더 위치는 이 PC의 설정에만 두고 결과·프로젝트에 적지 않는다.
- **흐름**: `run.run_region`(캐시) → `worker_client` → `worker.cmd_harmony_region` → `m0tet_model.run`(적재·추론) → `m0tet.to_result`(슬롯 → 성부·음표, 원시 `times`·`f0`·`voicing`·`timbre` 보존).
  추론은 작업 프로세스에서만 하고 끝나면 메모리를 비운다. 매번 가중치를 다시 읽는다.
- **구간과 여유**: 30초(5,168 × 256샘플)씩 나눠 추론하고 음색으로 슬롯을 잇는다(공식 방식). 고른 구간 앞뒤 1초를 같이 읽되, 그 때문에 조각이 하나 늘면 여유를 줄인다(`model_window`).
- **상태** `backends.NEEDS_MODEL`: 폴더·PyTorch 2.1 이상·파일 크기가 맞을 때만 `ready`가 되어 고를 수 있다. 준비돼도 자동으로 고르지 않는다. 기본은 harmonic_v2.
- **실패 코드**: `m0tet_missing`, `m0tet_broken`, `missing_torch`, `torch_version`, `no_cuda`, `device_unsupported`, `oom_gpu`, `oom_model`. GPU 문제에만 [CPU로 다시 분석]을 보여 주고, 다른 방식으로 몰래 바꾸지 않는다.
- **점수의 뜻** `score_kind`: harmonic은 규칙 점수(''), M0TET은 유성 확률('voicing'). 내보낸 JSON·CSV에서도 열이 다르다. M0TET 결과가 없으면 파일은 0.7.4.3과 같다.
- **캐시 열쇠**: M0TET에는 가중치 해시·코드 커밋·이식 버전·변환 버전이 들어간다. 다른 방식의 열쇠는 바뀌지 않았다.
- 평가와 재현 명령: `docs/eval_v0744/README.md`.

## v0.7.4.3 손실 차단·보호 구간 복구·결과 비교

작성기의 출력과 기본 분석은 0.7.4.2와 같다. 더한 것은 저장 직전 검사, 복구 자료, 실험용 백엔드 하나, 비교 화면이다.

- **저장 전 검사** `export/guard.py`: `files.OutFile`을 만들 때 정리 전 → 정리 뒤 → 파일을 다시 읽은 음표와 틱까지 견줘 `blocks`에 적는다.
  미리보기와 저장이 같은 값을 쓴다. `files.write_single`·`write_file`·`harmony_export.write_package`는 풀리지 않은 `blocks`가 있으면 `ExportBlockedError`를 내고 아무것도 쓰지 않는다.
  동의(`Consent`)는 만든 바이트의 해시와 보여 준 목록에 묶인다. 설정이나 음표가 바뀌면 다시 묻는다. `write_unchecked`는 옛 판과 견주는 도구만 쓴다.
- **여러 파일 쓰기** `files._commit`: 임시 파일에 모두 쓰고 다시 읽어 확인한 뒤 이름을 바꾼다. 도중에 실패하면 먼저 바꾼 파일도 되돌린다.
- **복구 자료** `project/protect_recovery.py`: `analysis/harmony/protect_recovery.json`에 보호 구간 사본, 원본 해시, 성부 ID, 저장 세대, 내용 검증값을 둔다. 구버전은 이 파일을 모른다.
  `protect.json`의 `harmony_generation`으로 사이에 저장한 버전을 가린다(0.7.4.2는 지우고, 0.7.4·0.7.4.1은 그대로 둔다). 열 때는 읽기만 하고, 되돌리는 것은 보호 구간뿐이다.
  사용자가 지운 자동 음표의 표시(`gone:<음표 id>`)는 구버전이 모르는 채로 옮겨 적는 자리에 두어, 구버전에서 저장해도 되살아나지 않는다.
- **harmonic_v3** `engine/harmony/paths.py`: v2의 추적 결과를 받아 두 선이 만난 뒤의 주인만 다시 정한다. 음높이와 프레임은 그대로다. 비용·문턱·동점 처리는 파일 첫머리와 상수에 있다. 동점이면 v2의 연결을 지킨다.
- **결과 비교** `engine/harmony/compare.py`: 성부 짝을 구간 전체에서 한 번 정하고 차이를 여섯 묶음(한쪽만 감지·피치·시작과 끝·교차와 분기·옥타브·경계 연결)으로 시간순으로 낸다. 화면은 `harmony_panel.IntervalPage`와 `pianoroll/voices.SideView`.
- **반영 계산** `edits.ApplyPlan`: 유지·추가·교체·제외·충돌·지움을 따로 센다. 편집을 버리는 전체 교체는 확인란을 켜야 [반영]이 눌린다.
- **M0TET** (0.7.4.3 당시) `engine/harmony/m0tet.py`: 폴더 검사와 출력 변환만 있었다. 실제 추론은 0.7.4.4에서 연결했다 (위 절).
- **결과의 출처**: 결과 `meta`에 `window`(샘플 단위 선택·읽은 범위, 채널, 다운믹스, 패딩)와 `precision`을 더했다. 캐시 열쇠는 바뀌지 않았다. 원시 배열은 `results/<id>.npz`에 `raw_` 이름으로 함께 둔다.
- 평가와 재현 명령: `docs/eval_v0743/README.md`.

## v0.7.4.2 내보내기 다듬기

프로젝트와 분석 결과는 읽기만 하고, 내보낼 복사본에서만 고친다. 처음 값(`SynthPrep.method = "legacy"`)의 출력은 0.7.4.1과 바이트까지 같다(`tests/test_export_legacy.py`의 고정 해시).

- **만들기와 쓰기를 나눔**: `export/single.py`(메인 보컬)와 `harmony_export.build*`(성부)가 `files.OutFile`(바이트 + 다시 읽은 트랙 + 원본과의 `changes.Diff`)을 만든다.
  미리보기는 이 바이트를 다시 읽어 그리고, [내보내기]는 같은 바이트를 쓴다. 설정·음표·가사·보호 구간이 달라지면 미리보기를 버린다.
- **보호 구간** `core/protect.py`: `Span`(호흡·쉼표·프레이즈 경계·사용자 정의 × 확정·후보·제외). 메인은 `notes.json`의 `protect`, 화음은 구간의 `region.json`에 둔다.
  정한 것이 있을 때만 적고 형식 번호는 올리지 않는다. 자동 후보는 저장하지 않고 음향 분석 결과에서 매번 만든다.
- **새 정리 방식** `export/guided.py`: `Evidence`(음절 연결, 발성 경계, 음량, 보호 구간)를 보고 잇는다. 병합·연장·격자·첫 박 맞춤 모두 확정 구간과 고친 음표를 확인하고,
  막히면 이유를 `Change`로 남긴다. `synth_prep.for_export`가 두 방식의 입구이고 단일·성부별이 함께 쓴다.
- **함께 쓰는 것**: `common.midi_events`·`TickMap`, `formats.trim_same_pitch`·`xml_measures`, `synth_prep`·`guided`, `lyric_check`, `files.compared`, `vibrato`, `presets`, 화면은 `widgets/export_preview.py`·`preset_bar.py`·`synth_prep_box.py`·`vibrato_choice.py`.
  **일부러 나눠 둔 것**: 성부별 MIDI 채널과 벤드 범위, 성부별 파일 묶음 쓰기, JSON·CSV의 항목(단일은 가사·발음, 화음은 성부·간격).
- **비브라토** `export/vibrato.py`: 분석값(한쪽 폭 cents, Hz, 시작·끝)을 형식의 단위로 옮긴다. OpenUtau의 `depth`는 한쪽 폭, `period`는 ms, `length`는 음표 끝에서부터의 비율이다.
  피치 곡선과 같이 넣으면 곡선에서 비브라토만큼 빼고 넣는다. 시험 도구는 `python -m amp.devtools.vibrato_export_eval`.
- **설정** `export/presets.py`, `app/export_settings.py`: 프로그램 기본값 → 사용자 기본값(QSettings) → 프로젝트의 `export_settings.json`. 더 새로운 형식의 파일은 덮어쓰지 않는다.
- **호흡 v3 조사** `devtools/breath3_research.py`: 앱에 연결하지 않은 시제품이다. 규칙을 정한 자료에서는 v2보다 나았지만 처음 보는 자료에서는 낫지 않아(−20dB F1 0.517 → 0.478) 채택하지 않았다. 결과는 `docs/eval_v0742/breath3_*.txt`.

## v0.7.4.1 통합·안정화

`dino/zen-bardeen-xl2aii`(VOX Factory용 내보내기)를 `integration/v0.7.4.1`에서 병합했다. 저장 형식은 바꾸지 않았다.

- 합성용 정리는 `export/synth_prep.py` 하나다. 단일 보컬은 `formats.export_midi`·`ufdata`에서, 화음은 `harmony_export`가 성부마다 만든 `Project`로 같은 함수를
  부른다. 성부끼리는 서로의 음표를 모른다. 설정 화면도 `widgets/synth_prep_box.py` 하나를 두 창이 쓴다.
- `keep_edited`(기본 켬): 고치거나 직접 넣은 음표는 이웃에 합치지 않고 시작도 옮기지 않는다. 끄면 병합 전 dino 브랜치와 바이트까지 같다.
- `ustx.build`·`ufdata.build(picked=…)`: 화음 내보내기는 정리한 음표를 그대로 넘긴다. 미리보기가 만든 바이트를 저장하는 규칙은 v0.7.4 그대로다.
- MusicXML은 단일 보컬과 성부별이 `formats.xml_measures` 하나를 쓴다. 템포 변화는 실제 자리에 적고(음표·쉼표 중간이면 나눠 붙임줄로 이음) 첫 파트에만 둔다.
  이어 부르는 음표에는 글자 없는 `<lyric>`을 쓰지 않고 이음줄(start·continue·stop)만 둔다. OpenUtau는 앞의 것을 읽다가 멈추고, MuseScore 3은 `<offset>`을 무시하고 마디 처음에 적용한다.
  OpenUtau는 마디마다 첫 템포 하나만 읽으므로 마디 중간의 변화는 MusicXML로는 넘어가지 않는다(USTX·UFData·MIDI는 넘어간다).
- `engine/harmony/cautions.py`: 결과를 읽을 때 주의할 점(원본으로 분석함, 정한 수보다 적은 성부). 저장하지 않고 결과에서 바로 만들어 화면·검토 목록·내보내기 보고가
  같이 쓴다. 0.7.4가 만든 구간에도 나온다. 추적 계산(`tracking.py`·`dsp/multipitch.py`)은 `909bf2a` 그대로다.
- `worker_client.run_worker`: pYIN·박자 명령이 접근 위반으로 죽으면 numba 캐시 색인(.nbi)만 지우고 한 번 다시 실행한다.
  두 프로세스가 처음 컴파일을 동시에 하면 gufunc 캐시의 짝이 어긋나 계속 죽던 문제다.
- 창을 닫을 때 `project.json`에는 연 직후와 달라진 작업 공간·재생 위치만 적는다. 열어 보기만 한 프로젝트의 파일은 그대로다(잠금 파일 `.sonatlas.owner.json` 제외).

## v0.7.4 화음 구간 (Polyphonic Vocals)

메인 보컬 채보(`Project.analysis`·`Score`)와 완전히 나눠 둔다. 화음 구간은 `Project.harmony`(`HarmonyState`)에만 있고, 메인 음표·가사·내보내기는 이 값을 읽지 않는다.

| 모듈 | 책임 |
|---|---|
| `engine/harmony/backends.py` | 분석 방식 목록과 기능 구분(다중 피치·성부 슬롯·추적·신뢰도), 바꿀 수 없는 설정의 이유, 라이선스. `research` 상태는 실행할 수 없다 |
| `engine/harmony/tracking.py` | 프레임별 배음 후보를 구간 전체에서 이어 성부를 만듦. 성부 수 추정, 교차·유니즌·불확실 표시 |
| `engine/harmony/analysis.py` | 작업 프로세스 안의 구간 분석(`harmony_region`), 성부별 피치 → 음표(기존 음표 검출 재사용), 규칙 점수와 사유 |
| `engine/harmony/links.py` | 연결 검사(v0.7.4.5). 끝난 결과의 음높이에서 두 성부가 만난 자리를 찾고, 그대로 이었을 때와 바꿔 이었을 때를 견줘 `suspect`·`unsure` 항목을 만듦. 음표는 바꾸지 않음. 버전과 캐시가 분석과 따로이고 결과에는 `RegionResult.links`로 붙음. 사용자의 결정은 `marks`에 근거 지문과 함께 둠 |
| `engine/harmony/run.py` | 캐시(입력 해시·구간·설정·코드 버전), 결과 머리말(모델·입력·장치·시간·메모리) |
| `engine/harmony/state.py` | `HarmonyState → HarmonyRegion → Voice`. 불변 객체. 자동 결과(`results`)와 작업본(`voices`)을 따로 둠 |
| `engine/harmony/edits.py` | 병합·분할·교환·옮기기, 재분석 반영 4방식(`apply_result`이 바뀔 내용까지 계산, 넣는 것은 확인 뒤). 고친·확정한 음표와 잠근 성부를 지킴 |
| `engine/harmony/match.py` · `compare.py` · `intervals.py` · `review.py` · `lyrics_move.py` | 성부 짝짓기, 결과 비교, 음정 간격, 검토 항목, 음표를 옮길 때 가사 연결 |
| `project/harmony_io.py` | `analysis/harmony/`. 자동 결과는 한 번 쓰면 고치지 않고, 작업본은 `region.json` 한 파일(.bak) |
| `export/harmony_export.py` | 내보낼 내용 준비 → 바이트 만들기 → 쓰기. 미리보기가 만든 바이트를 그대로 저장한다 |
| `audio/voice_guide.py`, `app/harmony_guide.py` | 음표·피치 곡선의 합성 가이드. 믹서 트랙 `harmony:<성부 id>:<번호>` |
| `app/harmony_controller.py` | 화면 연결. 구간마다 `QUndoStack` 하나, 성부 문서(`VoiceDocument`)들이 그 기록을 같이 씀 |

- 실행 취소: `undo_group`에 메인·베이스·화음 구간 기록이 따로 들어 있고 보이는 쪽만 활성이다. 성부 패널에서 무엇이든 고치면 성부 피아노 롤로 바꿔
  Ctrl+Z가 방금 한 일을 되돌리게 한다.
- 다시 분석하면 결과를 `results`에 더하기만 한다. 작업본은 사용자가 반영 방식을 고른 뒤에만 바뀐다. 취소·실패한 분석은 아무것도 등록하지 않는다.
- 규칙 점수(`score`)는 배음 크기·이어짐으로 만든 값이다. 확률로 쓰지 않고 화면에도 '규칙 점수'라고 적는다.
- 평가 순서: 생성기 고정(`b0ff5b9`) → 개발 자료로 규칙 정함 → 규칙 커밋(`909bf2a`) → 최종 자료 48개를 한 번 측정(`docs/eval_v074/`).
  규칙을 바꾸면 최종 자료를 새로 만들어야 한다.
