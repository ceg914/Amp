# v0.7.6 평가 자료

정확도는 모두 **합성 노래**에서 잰 값입니다. 사람이 부른 녹음, 실제 Windows, CUDA에서 잰 값은 없습니다. 음원, 가중치, 분리 결과는 저장소에 없습니다.

| 파일 | 내용 | 시험 |
|---|---|---|
| `rules.md` | 자료, 길 A~E, 정규화, 채점, 문턱값. 최종 자료를 만들기 전에 커밋 | T79 |
| `cases.py` | 직접 쓴 문장과 악보. espeak-ng와 pyworld로 노래를 만들고 정답 시각을 냄 | T79 |
| `evaluate.py`, `score.py` | 만들기, 분리, 인식·정렬, 채점 | T79 |
| `dev.md`, `dev.json` | 개발 장면 7개. 문턱값을 여기서 정했으므로 **근거로 쓰지 않음** | - |
| `final.md`, `final.json` | **최종 장면 11개.** 고정한 커밋 `531cd01`에서 한 번 | T63, T64, T69, T74, T79 |
| `route_a.py`, `route_a.txt` | 길 A: 혼자 부른 소리를 0.7.5.2와 견줌 | T79, T80 |
| `roundtrip.py`, `roundtrip.txt` | 구버전 아홉 판에서 저장하고 돌아오기 | T76 |
| `protect.py`, `protect.txt` | 실제 모델의 초안을 사용자 편집이 든 성부에 넣어 승인 없이 바뀐 것을 셈. 평가 뒤에 더함 | T67 |
| `real.py`, `real_vocal.md` | 실제 녹음의 등록 예시와 명령. **미검증** | T79 |
| `windows.md`, `device_linux.txt`, `device_wine.txt` | 실기기 절차, 이 환경에서 돌린 결과 | T80 |
| `same.txt` | 기본 분리의 소리 표본·열쇠·F0를 0.7.5.2와 비교 | T80 |
| `export_compare.txt` | 0.7.5.2와 내보내기 8,372건 비교 | T80 |
| `phoneme_timing.md` | 정밀 음소 시각의 연구 메모. 구현하지 않음 | - |

## 다시 돌리는 명령

espeak-ng와 pyworld가 있어야 합니다. VESPA 폴더 두 개는 환경 변수로, Whisper와 MMS_FA는 `--models`로 줍니다(`whisper/`와 `lyrics_align/`이 든 폴더).

```bash
export SONATLAS_VESPA_TRANSCRIBER_DIR=<PQ-STFT 폴더> SONATLAS_VESPA_HEAD_DIR=<head 폴더>
```

```bash
python docs/eval_v076/evaluate.py build <작업 폴더> --split final
```

```bash
python docs/eval_v076/evaluate.py separate <작업 폴더> --split final
```

```bash
python docs/eval_v076/evaluate.py run <작업 폴더> --split final --models <폴더>
```

```bash
python docs/eval_v076/evaluate.py score <작업 폴더> --split final --out docs/eval_v076/final.json
```

Whisper를 돌리는 프로세스 하나가 메모리를 4~5GB 씁니다. 메모리 16GB에서는 둘까지만 함께 돌리세요. 문장은 직접 썼고 이 평가에만 씁니다.

환경: Linux x86_64, CPU 4개, GPU 없음, Python 3.13, torch 2.16.0+cpu, openai-whisper 20250625, espeak-ng 1.51.
