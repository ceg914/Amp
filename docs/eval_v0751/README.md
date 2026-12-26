# v0.7.5.1 평가 자료

음질과 정확도는 모두 **합성 자료**에서 잰 값입니다. 사람이 부른 녹음, 실제 Windows, CUDA, 스피커 청취에서 잰 값은 없습니다. 음원과 가중치는 저장소에 없습니다.

| 파일 | 내용 | 시험 |
|---|---|---|
| `rules.md` | 방식, 클릭 판정, 자료 분할, 채택 기준. 고친 내력은 맨 아래 | T41, T47 |
| `causes.md`, `causes.json` | 0.7.5 이음매 20곳을 다시 재고 원인을 나눔 | T37 |
| `dev.md`, `dev.json`, `old.json`, `same.json` | 방식을 정할 때 본 자료. 개발 7곡, 이미 공개한 64초 3곡, 30초 이하 61개 | T38~T41 |
| `final.md`, `final.json` | **최종 14곡, 경계 42곳.** 코드와 채점기를 고정한 뒤 한 번 | T41, T47 |
| `old64.md` | 0.7.5의 최종 64개를 길이로 나눠 다시 읽은 표, 분모 168과 172 | T47 |
| `old_versions.md`, `roundtrip.py`, `joined.py` | 구버전 왕복: 유실 재현, 새 프로젝트, 옮긴 프로젝트, 0.7.5로 되돌아간 경우, 되찾기, 겹쳐 이은 결과 | T42~T44 |
| `leak.md`, `leak.json` | 독창의 가짜 성부와 약한 화음을 짝지은 비교 | T46 |
| `size.md`, `size.py` | 보관본의 구성과 무손실 압축 실험 | 명세 7장 |
| `dcs.md`, `dcs.py` | 공개 데모 `dcs take02`를 다시 본 것. 미해결 | 명세 7장 |
| `real_vocal.md` | 실제 보컬 등록 형식, 명령, 공개 자료 후보. **미실행** | T47 |
| `windows.md`, `device_linux.txt`, `device_wine.txt` | 실기기 절차, 이 환경에서 돌린 결과 | T48 |
| `export_compare.txt` | 0.7.5와 내보내기 8,372건 비교 | T48 |

## 다시 돌리는 명령

```bash
export SONATLAS_VESPA_TRANSCRIBER_DIR=<PQ-STFT 폴더> SONATLAS_VESPA_HEAD_DIR=<head 폴더> SONATLAS_M0TET_DIR=<linear 폴더>
```

```bash
python -m amp.devtools.voice_join_eval final --jobs 3 --out final.json
```

```bash
python -m amp.devtools.voice_join_eval show docs/eval_v0751/final.json
```

`final`은 세 폴더가 모두 있어야 돌고, 결과 파일이 이미 있거나 자료의 식별값이 다르면 시작하지 않습니다. 소리와 정답은 씨앗에서 다시 만듭니다.

환경: Linux x86_64, CPU 4개, GPU 없음, Python 3.13, torch 2.16.0+cpu.
