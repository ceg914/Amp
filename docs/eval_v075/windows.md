# 성부 음원 분리의 Windows·RTX 3070 Ti 점검 절차

**실제 Windows와 CUDA에서는 돌리지 못했습니다(미실행).** 이 작업 환경은 GPU 없는 리눅스 컨테이너입니다. 리눅스 CPU와 Wine의 결과는 `device_linux.txt`, `device_wine.txt`에 따로 있습니다. Wine은 실제 Windows가 아닙니다.

| 장치 | 상태 |
|---|---|
| 실제 Windows 10/11 x64, CPU | 미실행 |
| 실제 Windows 10/11 x64, RTX 3070 Ti 8GB (CUDA) | 미실행 |
| 리눅스 CPU | `device_linux.txt` |
| Wine 10, CPU | `device_wine.txt` |

## 한 번에 돌리기

1. SONATLAS를 설치하고 **도움말 > 추가 기능 설치…**에서 PyTorch(보컬 분리)를 설치합니다. 이미 있으면 그대로 씁니다.
2. 모델 두 개를 직접 받아 **모델 관리**에서 폴더를 고릅니다. 둘 다 CC BY-NC 4.0(비상업)입니다. 점검 도구는 내려받지 않습니다.
   - PQ-STFT 성부 채보기: [solbon1212/m0tet](https://huggingface.co/solbon1212/m0tet) 저장소의 **맨 위** `model.safetensors`, `train_config.yaml`, `checkpoint_info.json` (`linear` 폴더의 파일이 아님)
   - 분리 헤드: [solbon1212/vespa](https://huggingface.co/solbon1212/vespa) 저장소의 `head` 폴더
3. **추가 기능 설치** 창에서 `v`(성부 음원 분리 점검)를 고릅니다.

소스 폴더에서는 이 명령과 같습니다.

```bash
python scripts/windows_check.py --separation-check --vespa-transcriber "<PQ-STFT 폴더>" --vespa-head "<head 폴더>"
```

M0TET linear와 RoFormer를 모델 관리에서 골라 두었으면 그 모델 바로 뒤에 분리를 이어 돌리는 항목도 실행합니다. 고르지 않았으면 그 항목은 '미실행'으로 적습니다. 시간이 모자라면 `--seconds 10 --repeat 1`로 줄입니다.

끝나면 `sonatlas_windows_check_날짜.txt`와 `.json`이 생깁니다. 음원, 가사, 절대 경로, 사용자 이름은 쓰기 전에 지웁니다. 보내기 전에 한 번 열어 보세요.

## 재는 것

| 항목 | 방법 |
|---|---|
| 시간 | 10·30·60초. 최초 실행, 보관본을 쓰지 않는 반복 3회, 보관본 다시 쓰기 3회. 반복은 불러오기·추론·파일 쓰기로 나눔. 중앙값과 최소~최대 |
| 메모리 | 작업 프로세스의 최대 RAM, CUDA 최대 할당·예약, 시작 전에 다른 프로그램이 쓰던 양 |
| 출력 | 보관 폴더 크기(32비트 float WAV 5개, 입력 구간, 내부 F0), 다시 읽은 길이·샘플레이트·해시 |
| 경계 | 30초 경계를 지나는 34초, 마지막 조각 1·8,192·8,193샘플, 44.1kHz와 48kHz |
| 연속 실행 | RoFormer 바로 뒤, M0TET linear 바로 뒤 |
| 중단 | 추론 중 취소한 뒤 재실행, 작업 프로세스 강제 종료 뒤 재실행 |
| 오류 | 두 가중치의 손상(복사본의 한 바이트), 헤드 없음, PQ-STFT 대신 linear, CUDA 없이 CUDA 선택 |
| 보존 | 모델 폴더 없이 보관본 읽기와 WAV 내보내기, PyTorch와 RoFormer 체크포인트의 버전·크기·수정 시각 |

일부러 꾸민 오류는 '모의' 표에 따로 적습니다. CUDA 메모리 부족과 디스크 부족이 여기 들어갑니다.

## 종료 코드 3221225477이 나오면

접근 위반(0xC0000005)입니다. 이 코드만으로 원인을 정할 수 없습니다. 도구는 기본 설정의 결과를 먼저 적고, 진단용 프로세스 하나에서만 oneDNN을 끄고 다시 돌려 견줍니다. 앱과 시스템의 설정은 바꾸지 않습니다. Wine에서 나더라도 실제 Windows의 결함으로 보지 않습니다.

## GPU에서 실패하면

CPU로 저절로 다시 돌리지 않습니다. 앱은 CPU로 다시 할지 묻고, 점검 도구는 실패로 적습니다.

## 사람이 직접 볼 것

도구가 대신할 수 없어 '미실행'으로 남습니다.

- 0.7.4.5 위에 덮어 설치한 뒤 기존 프로젝트, M0TET 설정, PyTorch와 RoFormer 파일이 그대로인지
- 분리한 성부를 실제 스피커로 듣기: 솔로, 음소거, 구간 반복, 합산 전환
- 실제 노래의 보컬에서 성부가 섞이거나 뒤바뀐 자리 들어 보기
- 내보낸 WAV를 다른 프로그램에서 열기
