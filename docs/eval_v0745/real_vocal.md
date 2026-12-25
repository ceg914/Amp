# 실제 보컬 평가: 자료 등록과 실행

**0.7.4.5에서는 돌리지 못했습니다. 판정은 '검증 불가'입니다.** 실제 보컬 자료가 없었습니다. 찾아본 곳은 이렇습니다.

| 찾아본 곳 | 결과 |
|---|---|
| 저장소 (`git ls-files`의 음원 확장자) | 음원 0개 |
| 이 작업 환경의 프로젝트 폴더와 임시 폴더 | 화면 시험용 합성 듀엣뿐 |
| 대화에 올라온 파일 | 문서와 MIDI뿐, 음원 없음 |

공개 합창 자료를 받는 일은 허가를 받지 않아 하지 않았습니다. 합성 결과를 이 자리에 대신 적지 않습니다.
도구가 도는지는 합성 소리로만 확인했습니다(`tests/test_harmony_real_eval.py` 7개).

## 준비

```bash
python -m amp.devtools.harmony_real_eval init "D:\평가 자료"
```

폴더에 `songs.json`(비어 있음), `songs_예시.json`, `f0_예시.csv`, `음표_예시.csv`, `.gitignore`가 생깁니다. `.gitignore`는 폴더 전체를 git에서 빼므로 저장소 안에 만들어도 음원이 올라가지 않습니다. 이미 `songs.json`이 있으면 덮어쓰지 않습니다.

이 도구는 네트워크를 쓰지 않습니다. 음원과 주석은 컴퓨터 밖으로 나가지 않고, 결과 파일에는 직접 적은 이름표만 들어갑니다.

## 등록 형식

`example_songs.json`이 `init`이 만드는 예시와 같은 파일입니다.

| 항목 | 뜻 |
|---|---|
| `song` | 결과에 적힐 이름표. 노래 제목이 아니어도 됩니다 |
| `split` | `dev`는 규칙을 고칠 때 봐도 되는 자료, `final`은 한 번만 채점할 자료 |
| `original` | 원본 녹음의 이름표. 같은 녹음에서 나온 분리본·변형본·다른 구간은 같은 이름을 씁니다 |
| `permission` | 써도 되는 근거. 비어 있으면 실행하지 않습니다 |
| `in_training` | 모델 훈련에 쓰인 녹음인지: `no`, `yes`, `unknown` |
| `excerpts` | 구간. `mix` 파일, 시작·끝(초), 성부 목록 |
| `voices` | 성부마다 `stem`(혼자 부른 소리), `f0`(CSV), `notes`(CSV), `offset`(초) |
| `f0_source`, `notes_source` | `manual`은 사람이 단 주석, `derived`는 성부 소리에서 뽑은 근사 |

`f0`가 없고 `stem`만 있으면 pYIN으로 뽑아 근사 참조로 씁니다. 표에서 수동 주석과 나눠 적습니다. 음표 주석이 없으면 음표 시작·끝 점수를 내지 않습니다.

## 검사

```bash
python -m amp.devtools.harmony_real_eval check "D:\평가 자료\songs.json"
```

- 파일이 있는지, 열리는지, 샘플레이트와 길이, 구간이 파일 안에 있는지
- 성부 소리와 합창의 시간 차이: 0.02초를 넘으면 경고, 0.05초를 넘으면 실행하지 않음
- 같은 곡이나 같은 원본 녹음이 `dev`와 `final`에 함께 들어 있으면 실행하지 않음
- 훈련에 쓰였거나 모르는 곡은 표시만 합니다. M0TET 점수를 읽을 때 봐야 합니다

## 실행

```bash
python -m amp.devtools.harmony_real_eval run "D:\평가 자료\songs.json" --split final --out auto.json
python -m amp.devtools.harmony_real_eval run "D:\평가 자료\songs.json" --split final --known-count --out known.json
```

A(harmonic_v2)와 B(harmonic_v3)를 같은 입력과 같은 채점기로 잽니다. 정답 성부와 추정 성부는 구간 전체에서 한 번만 짝짓습니다. 중간에 뒤바뀌면 그 뒤가 모두 감점됩니다.
곡 하나가 표본 하나입니다. 곡을 다시 뽑아 B−A의 95% 구간을 내고, 5곡보다 적으면 곡별 결과로 읽으라고 적습니다.

판정은 넷을 따로 합니다: 교차 구간 배정이 올랐는지, 성부 쌍 뒤바뀜이 줄었는지, 피치 F1과 음표 F1을 지켰는지. 등록한 곡이 없으면 종료 코드 2와 함께 '검증 불가'로 끝납니다.

기본 방식을 바꿀지는 이 도구가 정하지 않습니다.
