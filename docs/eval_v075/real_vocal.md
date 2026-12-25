# 실제 보컬로 분리 품질 재기: 등록과 실행

**0.7.5에서는 돌리지 못했습니다. 실가창 분리 품질의 판정은 '검증 불가'입니다.** 사용 권한이 확인된 성부별 녹음이 없습니다. 이 저장소, 작업 폴더, 대화에 올라온 파일에 성부별 음원은 없었습니다. 공개 합창 자료는 허가 없이 받지 않았습니다. 합성 결과를 이 자리에 대신 적지 않습니다.

도구가 도는지는 합성 소리 2곡으로 확인했습니다. 등록, 검사, 분리, 다시 채보, 채점까지 갔습니다. 그 점수는 도구 시험이라 기록하지 않습니다.

## 필요한 자료

- 합창 녹음 하나와, **같은 연주에서 성부마다 따로 녹음한 파일**. 성부 파일을 더하면 합창이 되어야 합니다.
- 부른 사람 모두의 동의처럼 써도 되는 근거
- 모델 훈련에 쓰인 녹음인지. M0TET과 VESPA의 저자는 공개 합창 자료집으로 훈련했습니다. 그 자료집의 녹음은 `in_training`을 `yes`로 적습니다.

성부 파일이 없는 노래로는 점수를 낼 수 없습니다. 앱에서 듣고 자리를 적어 두는 것까지만 할 수 있습니다.

## 등록

```bash
python -m amp.devtools.harmony_real_eval init "D:\평가 자료"
```

`songs.json`(비어 있음)과 예시가 생깁니다. `example_songs.json`이 그 예시입니다. 성부마다 `stem`을 적어야 분리 음질이 나옵니다. 다른 항목은 [0.7.4.5의 안내](../eval_v0745/real_vocal.md)와 같습니다. 음원은 컴퓨터 밖으로 나가지 않습니다.

## 검사

```bash
python -m amp.devtools.harmony_real_eval check "D:\평가 자료\songs.json"
```

0.7.5부터 성부 파일과 합창의 어긋남을 샘플 단위로도 봅니다. SI-SDR은 몇 샘플만 밀려도 크게 떨어집니다. 어긋남이 보이면 몇 샘플인지 경고합니다. 저절로 옮기지 않으니 `offset`을 고쳐 다시 검사하세요.

## 실행

모델 폴더는 환경 변수로 알려 줍니다. PowerShell에서는 이렇게 합니다.

```powershell
$env:SONATLAS_VESPA_TRANSCRIBER_DIR = "<PQ-STFT 폴더>"
$env:SONATLAS_VESPA_HEAD_DIR = "<head 폴더>"
$env:SONATLAS_M0TET_DIR = "<linear 폴더>"
```

```bash
python -m amp.devtools.harmony_real_eval run "D:\평가 자료\songs.json" --split dev --separation --out dev.json
```

```bash
python -m amp.devtools.harmony_real_eval run "D:\평가 자료\songs.json" --split final --separation --out final.json
```

`final`은 설정을 정한 뒤 한 번만 돌립니다. A~E와 분리 음질을 함께 냅니다. 규칙은 `rules.md`와 같습니다. 폴더가 없는 열은 '미실행'으로 적습니다.

곡 하나가 표본 하나입니다. 곡을 다시 뽑아 95% 구간을 내고, 5곡보다 적으면 곡별 결과로 읽으라고 적습니다.
