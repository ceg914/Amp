# v0.7.5.2 평가 자료

음질과 정확도는 모두 **합성 자료**에서 잰 값입니다. 사람이 부른 녹음, 실제 Windows, CUDA, 스피커 청취에서 잰 값은 없습니다. 음원과 가중치는 저장소에 없습니다.

| 파일 | 내용 | 시험 |
|---|---|---|
| `context.md`, `context.json`, `context.py` | 이전 21곡에서 실패를 재현하고 입력 문맥과 잇는 규칙의 영향을 나눔 | T49, T50 |
| `rules.md` | 후보, 판정기, 자료 분할, 채택 기준. 최종 자료를 돌리기 전에 커밋 | T51~T54 |
| `dev.md`, `dev.json`, `settings.py` | 개발 10곡(경계 30곳)에서 방식과 설정 48가지를 견줌 | T51~T53 |
| `final.md`, `final.json` | **최종 20곡, 경계 60곳.** 고정한 커밋에서 한 번 | T54 |
| `fixed.md`, `fixed.py` | 경계 보정본이 든 프로젝트의 구버전 왕복 | T55 |
| `recovery.md`, `roundtrip.py` | 사용자 편집 되찾기의 고치기 전과 뒤, 구버전 여섯 판 | T56~T58 |
| `voice_count.md`, `voice_count.json`, `voice_count.py` | Harmonic v2의 성부 수 0.000 | T59 |
| `real_vocal.md` | 실제 보컬 등록과 명령. **미검증** | T54, T59 |
| `windows.md`, `device_linux.txt`, `device_wine.txt` | 실기기 절차, 이 환경에서 돌린 결과 | T60 |
| `same.txt` | 기본 분리의 파형·열쇠·F0를 0.7.5.1과 비교. 세 구간 모두 같음 | T60 |
| `export_compare.txt` | 0.7.5.1과 내보내기 8,372건 비교 | T60 |

`final.json`에는 경계와 슬롯마다의 클릭 비율, 상쇄, 고음 증가, 적용한 폭, 실패 이유가 있습니다.

## 다시 돌리는 명령

```bash
export SONATLAS_VESPA_TRANSCRIBER_DIR=<PQ-STFT 폴더> SONATLAS_VESPA_HEAD_DIR=<head 폴더> SONATLAS_M0TET_DIR=<linear 폴더>
```

```bash
python -m amp.devtools.voice_patch_eval final --jobs 3 --out final.json
```

```bash
python -m amp.devtools.voice_patch_eval show docs/eval_v0752/final.json
```

`final`은 세 폴더가 모두 있어야 돌고, 결과 파일이 이미 있거나 자료의 식별값이 다르면 시작하지 않습니다. 소리와 정답은 씨앗에서 다시 만듭니다.

환경: Linux x86_64, CPU 4개, GPU 없음, Python 3.13, torch 2.16.0+cpu.
