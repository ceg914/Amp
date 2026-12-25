# v0.7.4.5 평가 자료

정확도는 모두 합성 자료에서 잰 값입니다. 사람이 부른 녹음, 실제 Windows, CUDA에서 잰 값은 없습니다. 음원과 가중치는 저장소에 없습니다.

| 파일 | 내용 |
|---|---|
| `rules.md` | 자료 분할, 정답 사건, 채점 규칙, 목표, 채택 기준. 최종 자료를 분석하기 전에 고정 |
| `overlap.txt` | 묶음 여섯 개가 서로 겹치는지 (모두 0) |
| `link_cause.md` | 경고 0/40의 원인, 단계별 누락, 고치기 전후 |
| `final_auto.md`, `final_known.md` | **새 최종 89개**, A~F 여섯 열. 성부 수 자동 / 알려 줌 |
| `final_auto_cases.tsv`, `final_known_cases.tsv` | 사례별 결과, 놓친 사건과 틀린 경고의 시각 (`?`는 '연결 불확실') |
| `final_provenance.json` | 최종 실행의 커밋, 열마다 출처·설정·가중치 식별값 |
| `dev_auto.md`, `dev_auto_cases.tsv` | 새 개발 45개. 문턱을 정한 자료라 검증이 아님 |
| `old80_before.txt`, `old80_after_*.txt` | 기존 80개를 예전 채점기로 (T05 표) |
| `old80_events.md`, `old80_events_cases.tsv` | 기존 80개를 사건 채점기로 |
| `old48.txt` | 기존 48개를 원래 채점기로 |
| `v3.md`, `old80_after_AB_known.txt` | harmonic_v3 − harmonic_v2, 95% 구간 |
| `octave.md` | 옥타브 오탐의 분모와 원인, 후처리와 판정 |
| `real_vocal.md`, `example_*`, `empty_songs.json` | 실제 보컬 자료 등록 형식과 실행 명령, 빈 입력 |
| `windows.md`, `device_linux.txt`, `device_wine.txt` | Windows·CUDA 점검 절차, 이 환경에서 돌린 결과 |
| `roundtrip.md` | 연결 경고가 든 프로젝트의 버전 왕복 |

## 재현 명령

```bash
export SONATLAS_M0TET_DIR=<linear 폴더>
python -m amp.devtools.harmony_link_eval final --column A --column B --column C --column D --column E --column F --stages --jobs 4 --out final_auto.json
python -m amp.devtools.harmony_link_eval final --column A --column B --column C --column D --column E --column F --known-count --jobs 4 --out final_known.json
python -m amp.devtools.harmony_link_eval dev --column A --column B --column C --column D --column E --column F --stages --jobs 4
python -m amp.devtools.harmony_track_eval check --jobs 4 --backend harmonic_v2 --backend m0tet
python -m amp.devtools.harmony_track_eval check --links --jobs 4 --backend harmonic_v2 --backend m0tet
python -m amp.devtools.harmony_eval final --jobs 4 --backend m0tet
```

환경: Linux x86_64, CPU 4개, GPU 없음, Python 3.13.18, torch 2.16.0+cpu. 최종 실행은 커밋 `0225a53`(고친 파일 없음)에서 두 명령을 차례로 한 번씩 돌렸고 중간에 멈추지 않았습니다.
그 뒤로 분석 규칙, 문턱, 채점기는 고치지 않았습니다.

## A~F (새 최종 89개, 성부 수 자동)

| 열 | 방식 | 피치 F1 | 음표 시작·끝 F1 | 성부 배정 | 교차 구간 배정 | 성부 쌍 뒤바뀜 | 옥타브 오탐 | 옥타브 누락 |
|---|---|---|---|---|---|---|---|---|
| A | harmonic_v2 | 0.857 | 0.489 | 0.573 | 0.428 | 159 | 0.073 (621프레임) | 0.755 (18,253) |
| B | harmonic_v3 | 0.857 | 0.498 | 0.584 | 0.452 | 164 | 0.073 (621) | 0.751 (18,147) |
| C | M0TET | 0.873 | 0.476 | 0.687 | 0.499 | 157 | 0.092 (1,871) | 0.537 (12,976) |
| D | C + 옥타브 후처리 | 0.873 | 0.477 | 0.686 | 0.499 | 157 | 0.078 (1,553) | 0.541 (13,067) |
| E | C + v3 연결 규칙 | 0.873 | 0.482 | 0.701 | 0.567 | 151 | 0.092 (1,871) | 0.527 (12,736) |
| F | E + 옥타브 후처리 | 0.873 | 0.483 | 0.700 | 0.567 | 151 | 0.078 (1,553) | 0.531 (12,827) |

차이와 95% 구간 (사례를 짝지어 2,000번 다시 뽑음):

| 단계 | 교차 구간 배정 | 성부 쌍 뒤바뀜 | 피치 F1 | 음표 시작·끝 F1 | 판정 |
|---|---|---|---|---|---|
| B−A | **+0.024 (+0.006 ~ +0.046)** | +5 (−2 ~ +14) | +0.000 | +0.009 (−0.001 ~ +0.021) | 교차 구간 상승, 뒤바뀜 감소는 확인하지 못함, F1 둘 다 유지 |
| E−C | **+0.068 (+0.036 ~ +0.101)** | −6 (−17 ~ +5) | +0.000 | +0.006 (−0.010 ~ +0.022) | 교차 구간 상승, 뒤바뀜 감소는 확인하지 못함, 음표 F1은 유지한다고 말할 수 없음 |
| D−C | +0.000 | 0 | +0.000 | +0.001 | 옥타브 오탐 −318프레임, 정답 옥타브 91프레임을 더 놓침 → **채택하지 않음** |
| F−E | +0.000 | 0 | +0.000 | +0.001 | D−C와 같음 → **채택하지 않음** |

- E의 이득은 개발 자료에서는 나타나지 않았고(교차 구간 +0.031, 구간이 0을 지남) 최종 자료에서 나왔습니다. 뒤바뀜 수는 줄었다고 말할 수 없습니다. 앱에 넣을 근거로는 모자라 평가 도구에만 둡니다.
- 성부 수를 알려 주면 같은 판정이 나옵니다: E−C +0.053 (+0.023 ~ +0.086), D−C 오탐 −291프레임·누락 +91프레임.
- 성부 배정은 M0TET이 A보다 높습니다(+0.114, 95% +0.073 ~ +0.153). 음표 F1과 옥타브 오탐 비율의 차이는 0을 지납니다. 예전 80개에서 M0TET의 피치·음표 F1이 A보다 낮았던 것과 다릅니다. 자료를 만드는 방법이 달라서(사람마다 다른 목소리와 떨림) 생긴 차이로 보이지만 확인하지 않았습니다.
