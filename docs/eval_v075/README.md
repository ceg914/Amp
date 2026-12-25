# v0.7.5 평가 자료

정확도와 음질은 모두 합성 자료에서 잰 값입니다. 사람이 부른 녹음, 실제 Windows, CUDA에서 잰 값은 없습니다. 음원과 가중치는 저장소에 없습니다.

| 파일 | 내용 |
|---|---|
| `models.md` | 모델 조합표, 라이선스, 식별값, 공식 로더가 여는 파일, 공식 동작, 이식본과의 차이 |
| `official_run.py`, `parity.json` | 공식 코드를 격리 환경에서 돌리는 스크립트, 입력 13개의 비교값 (T26) |
| `rules.md` | 이식 허용 오차, 자료 분할, 채점과 판정 규칙. 최종 자료를 보기 전에 고정. 6절은 본 뒤에 고친 것 |
| `final.md`, `final.json`, `final_cases.tsv` | **최종 64개**. 해석과 표, 원자료, 사례별 결과 |
| `dev.md`, `dev.json`, `dev_cases.tsv` | 개발 25개. 도구를 맞출 때 본 자료라 검증이 아님 |
| `summarize.py` | 원자료에서 사례별 표를 만들고, '30초 경계' 사례를 뺀 값을 함께 냄 |
| `real_vocal.md`, `example_songs.json` | 실제 보컬 등록 형식과 실행 명령 |
| `windows.md`, `device_linux.txt`, `device_wine.txt` | Windows·CUDA 점검 절차, 이 환경에서 돌린 결과 |
| `roundtrip.md`, `roundtrip.py` | 분리 결과가 든 프로젝트의 버전 왕복 (T32) |
| `export_compare.txt` | 0.7.4.5와 내보내기 8,372건 비교 (T36) |

## 재현 명령

```bash
export SONATLAS_VESPA_TRANSCRIBER_DIR=<PQ-STFT 폴더> SONATLAS_VESPA_HEAD_DIR=<head 폴더> SONATLAS_M0TET_DIR=<linear 폴더>
python -m amp.devtools.voice_sep_eval dev --out dev.json
python -m amp.devtools.voice_sep_eval final --out final.json
python -m amp.devtools.voice_sep_eval show final.json
python docs/eval_v075/summarize.py docs/eval_v075/final.json
```

`final`은 세 폴더가 모두 있어야 돌고, 결과 파일이 이미 있으면 멈춥니다. 자료의 소리와 정답은 씨앗에서 다시 만듭니다.

공식 코드와 비교 (격리 환경에서 앞 명령, 앱 환경에서 뒤 명령):

```bash
python docs/eval_v075/official_run.py --code <vespa 소스> <m0tet 소스> --transcriber <PQ-STFT 폴더> --head <head 폴더> --out <폴더>
python -m amp.devtools.vespa_parity --transcriber <PQ-STFT 폴더> --head <head 폴더> --ref <폴더> --out parity.json
```

환경: Linux x86_64, CPU 4개, GPU 없음, Python 3.13, 앱 torch 2.16.0+cpu, 공식 코드 torch 2.11.0+cpu.

## 요약

| | 결과 |
|---|---|
| 이식본과 공식 코드 | 견준 11개 입력에서 길이·활성·유성·F0 칸이 같고, 파형 오차는 가장 큰 것이 −129.6dB |
| 분리 (최종 64개, 성부 172개) | SI-SDR 1.1dB, 혼합음 대비 +3.6dB (95% +2.4 ~ +4.9). 49개는 혼합음보다 나쁨, 19개 못 찾음, 30초 이음매 클릭 16/20 |
| 다시 채보 D − 기본 A | 성부 배정·음표 F1 나아짐. 단, 음표 F1은 64초 사례 3개를 빼면 확인되지 않음 |
| 다시 채보 D − linear B | 나아진 지표 없음. 성부 수는 나빠짐 |
| 실가창 | 검증 불가 (자료 없음) |

자세한 해석은 [final.md](final.md)에 있습니다.
