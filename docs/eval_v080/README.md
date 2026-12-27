# v0.8.0 평가 자료 (v0.7.6.1 → v0.8.0)

음원, 가중치, 분리 결과, 실가창의 가사는 저장소에 없다. 결과 파일에는 장면·조각의 번호와 수만 있다. 합성 자료와 실가창은 표를 나눈다.

## 문서

| 파일 | 내용 | 시험 번호 |
|---|---|---|
| [rules.md](rules.md) | 자료의 나눔, 채점, 채택 기준. 개선안을 고르기 전에 커밋(`e03f0cd`) | 전체 |
| [timing.md](timing.md) | 처리 시간의 원인, 한도의 근거, 전후 비교 | T81~T83 |
| [false_lyrics.md](false_lyrics.md) | 부르지 않은 말, 깨진 글자, 빼 둔 맞는 줄 | T85~T87 |
| [align_risk.md](align_risk.md) | 크게 어긋난 정렬의 경고, 의심 구간 다시 듣기 | T88, T95 |
| [old_version.md](old_version.md) | 구버전에서 음표를 잃는 프로젝트와 원본 보존 사본 | T89, T103 |
| [real_vocal.md](real_vocal.md) | 내 녹음을 등록하고 재는 법 | T90 |
| [windows.md](windows.md) | Windows·CUDA를 한 명령으로 진단하기 | T91 |
| [external_apps.md](external_apps.md) | 7형식 재검사, OpenUtau·VOX Factory 확인표 | T92 |
| [conditions.md](conditions.md) | 인식 조건 비교, 30초 창 경계 | T93, T94 |
| [bounds.md](bounds.md) | 음절의 시작과 끝, 재발음, 멜리스마 | T95, T96 |
| [recognizers.md](recognizers.md) | 인식 모델 후보, Whisper turbo와의 비교 | T98~T100 |
| [phonemes.md](phonemes.md) | 음소의 표현, 재는 것과 재지 않는 것 | T101~T104 |
| [leaks.md](leaks.md) | 성부 간 누설 판정 | T105, T106 |
| [tests.md](tests.md) | T81~T108의 판정과 시험·결과 파일 | 전체 |
| [results/](results) | 채점 결과의 원자료 | |
| [PROGRESS_STATE.json](PROGRESS_STATE.json) | 단계별 진행 기록 | |

## 도구

| 파일 | 하는 일 |
|---|---|
| `cases8.py` | 새 합성 장면. 문장, 목소리, 씨앗이 v0.7.6의 자료와 겹치지 않는지 스스로 확인 |
| `real_pick.py`, `real_scene.py` | GTSinger 조각을 결과를 보기 전의 규칙으로 고르고 장면으로 바꿈 |
| `leak_cases.py`, `leaks.py` | 누설을 일부러 넣은 장면과 채점 |
| `evaluate.py`, `score8.py`, `notes.py`, `ends.py`, `relisten.py` | 만들기·분리·인식·정렬과 채점 |
| `conditions.py`, `borders.py`, `timing.py` | 인식 조건, 창 경계, 처리 시간 |
| `phonemes.py` | 음소 시각의 채점 |
| `register.py` | 내 녹음의 등록·검사·평가 |
| `formats.py`, `external/` | 7형식 다시 읽기, OpenUtau의 읽기 코드로 확인 |
| `old_version.py`, `roundtrip8.py` | 구버전 왕복 |
| `metrics.py` | `SONATLAS_V0_8_0_METRICS.json`을 만든다 |

## 다시 돌리는 명령

준비물: espeak-ng, pyworld, VESPA 폴더 둘, Whisper turbo와 MMS_FA가 든 폴더(`whisper/`, `lyrics_align/`). 실가창은 GTSinger(CC BY-NC-SA 4.0)를 각자 받아야 한다.

```bash
export SONATLAS_VESPA_TRANSCRIBER_DIR=<PQ-STFT 폴더> SONATLAS_VESPA_HEAD_DIR=<head 폴더>
```

```bash
python docs/eval_v080/evaluate.py build <작업> --split final
```

```bash
python docs/eval_v080/evaluate.py separate <작업> --split final
```

```bash
python docs/eval_v080/evaluate.py run <작업> --split final --models <모델 폴더> --way C T
```

```bash
python docs/eval_v080/score8.py <작업> --split final --out <결과.json>
```

실가창은 `build`에 `--split vfinal --audio <조각 폴더>`를 준다. `v…`는 조각 하나, `m…`은 두 조각을 더해 분리한 것, `x…`는 누설을 넣은 것이다. Whisper 하나가 메모리를 약 5GB 쓴다. 16GB에서는 둘까지만 함께 돌린다.

환경: Linux x86_64, CPU 4개, 메모리 16GB, GPU 없음, Python 3.13, torch 2.16.0+cpu, openai-whisper 20250625, espeak-ng 1.51.
