# 실제 보컬로 이음 방식과 다시 채보 재기 (v0.7.5.1)

**돌리지 못했습니다. 실가창의 분리 품질, 성부 뒤바뀜, 다시 채보의 정확도는 '검증 불가'입니다.** 성부별로 따로 녹음한 음원과 사용 권한이 있는 자료가 없습니다. 공개 합창 자료는 내려받지 않았습니다. 합성 결과를 이 자리에 대신 적지 않습니다.

도구가 도는지는 시험으로만 봤습니다(`tests/test_voice_join_eval.py`, 손으로 만든 파형). 점수는 남기지 않았습니다.

## 필요한 자료

- 합창 녹음 하나와 **같은 연주에서 성부마다 따로 녹음한 파일**. 이음 방식을 보려면 **구간이 30초를 넘어야** 합니다.
- 부른 사람의 동의처럼 써도 되는 근거
- 모델 훈련에 쓰인 녹음인지

채택 기준의 경계 40곳을 채우려면 95초짜리 구간으로 14개쯤 필요합니다. 그보다 적으면 도구가 잠정 결과라고 적습니다.

## 공개 자료를 찾아본 것 (2026-12-26)

성부별로 따로 녹음한 공개 합창 자료의 조건을 찾아봤습니다. **아무것도 내려받지 않았습니다.** Zenodo와 jaCappella 누리집은 이 환경에서 열리지 않아, 이용 조건을 원문으로 확인한 자료가 없습니다. 쓰려면 아래 페이지에서 조건을 먼저 읽어야 합니다.

| 자료 | 검색으로 알게 된 것 | 이용 조건 | 두 모델의 훈련과 겹치는지 |
|---|---|---|---|
| [Dagstuhl ChoirSet](https://zenodo.org/records/4608395) | 아마추어 합창단이 부른 두 곡. 사람마다 가까운 마이크. 박자·음표·F0 주석, 일부 F0는 사람이 적음 | [mirdata](https://mirdata.readthedocs.io/en/latest/_modules/mirdata/datasets/dagstuhl_choirset.html)에는 CC BY 4.0으로 적혀 있음. 기록 페이지에서 확인하지 못함 | 훈련 자료 목록에 없음. 다만 VESPA 공개 데모에 쓰였고, 그 가운데 `take02`가 재현되지 않음 ([dcs.md](dcs.md)) |
| [ESMUC Choir Dataset](https://zenodo.org/records/5848990) | 성악 전공생 12명, 세 곡. 사람마다 가까운 마이크, F0와 음표 주석 | 확인하지 못함 | 목록에 없음. 공개 데모에 쓰임 |
| [Choral Singing Dataset](https://zenodo.org/records/2649950) | 검색 결과만으로는 구성을 확인하지 못함 | 확인하지 못함 | 목록에 없음 |
| [Cantoría Dataset](https://zenodo.org/records/5878677) | 전문 사중창 11곡 | 확인하지 못함 | **채보기의 훈련에 쓰임.** 독립 평가에 쓸 수 없음 |
| [jaCappella](https://huggingface.co/datasets/jaCappella/jaCappella) | 50곡, 성부별 스튜디오 녹음, 악보(MusicXML). F0 주석은 카드에 없음 | 별도 이용 조건에 동의하고 정보를 내야 받을 수 있음 | **헤드와 채보기의 훈련에 쓰임.** 훈련에 쓰지 않은 곡의 목록을 확인해야 함 |

훈련 목록에 '한국어 앙상블'처럼 이름이 없는 자료도 있어 겹치지 않는다고 단정할 수 없습니다. 가까운 마이크에는 옆 사람의 소리도 들어갑니다. 그런 녹음을 정답으로 쓰면 누설과 SI-SDR이 실제와 다르게 재집니다.

## 등록

```bash
python -m amp.devtools.harmony_real_eval init "D:\평가 자료"
```

`songs.json`에 곡을 적습니다. 같은 녹음에서 나온 구간과 변형본은 `original`을 같게 적고 같은 `split`에 둡니다. 한 곡의 예입니다.

```json
{"song": "곡01", "split": "dev", "original": "녹음01", "permission": "직접 녹음, 부른 사람 모두 동의", "in_training": "no",
 "excerpts": [{"id": "전체", "mix": "곡01/합창.wav", "start": 0.0, "end": 95.0,
   "voices": [{"name": "소프라노", "stem": "곡01/소프라노.wav", "offset": 0.0, "f0": "", "f0_source": "derived", "notes": "", "notes_source": "manual"},
              {"name": "알토", "stem": "곡01/알토.wav", "offset": 0.0, "f0": "", "f0_source": "derived", "notes": "", "notes_source": "manual"}]}]}
```

음표를 사람이 적은 CSV(`시작,끝,MIDI 음높이`)가 있으면 `notes`에 적습니다. 없으면 음표 시작·끝 점수는 내지 않습니다. `f0`가 없으면 성부 파일을 pYIN으로 분석한 근사값을 쓰고, 표에 `derived`로 적습니다.

## 검사와 실행

```bash
python -m amp.devtools.harmony_real_eval check "D:\평가 자료\songs.json"
```

모델 폴더는 환경 변수로 알려 줍니다(PowerShell).

```powershell
$env:SONATLAS_VESPA_TRANSCRIBER_DIR = "<PQ-STFT 폴더>"
$env:SONATLAS_VESPA_HEAD_DIR = "<head 폴더>"
$env:SONATLAS_M0TET_DIR = "<linear 폴더>"
```

```bash
python -m amp.devtools.harmony_real_eval run "D:\평가 자료\songs.json" --split dev --separation --joins --out dev.json
```

`final`은 설정을 정한 뒤 한 번만 돌립니다.

```bash
python -m amp.devtools.harmony_real_eval run "D:\평가 자료\songs.json" --split final --separation --joins --out final.json
```

`--joins`를 붙이면 더해지는 것:

- 30초를 넘는 구간을 S0~S3 네 방식으로 이어(S1~S3은 앱에 없는 평가용 방식) 클릭, SI-SDR, 누락·초과, 뒤바뀐 시간, 쉬는 동안 누설을 한 표에 냅니다. 채택 기준도 함께 판정합니다.
- 다시 채보 열이 둘이 됩니다. `vespa_revoice`는 공식 방식(D0), `vespa_revoice_joined`는 겹쳐 이은 것(D3)입니다.

분리 음질 표는 30초 이하와 초과를 나눕니다. SI-SDR은 곡 평균과 시간 가중 평균을 함께 냅니다. 성부 대응은 구간마다 한 번만 정하므로, 도중에 뒤바뀌면 뒤쪽이 모두 감점됩니다.

음원, 가사, 경로는 결과 파일에 들어가지 않습니다. 등록 파일의 이름표(`곡01`)만 남습니다.

## 듣고 판단할 것

점수와 따로 적습니다. 한 사람의 의견은 의견으로만 적습니다.

- **음원 분리** 화면에서 30초마다 이은 자리의 딱 소리가 얼마나 거슬리는지. 겹쳐 잇기는 앱에서 고를 수 없어 듣기로 견줄 수 없음
- 검토 목록의 '30초 경계' 자리에서 성부가 바뀌었는지
