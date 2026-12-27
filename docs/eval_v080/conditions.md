# 인식 조건과 창 경계 (T93, T94)

앱의 기본값에서 조건을 하나씩만 바꿔 실제 Whisper turbo로 같은 소리를 인식했다. 시간 한도에 걸리지 않게 창과 성부의 시간 한도는 끄고 쟀다(횟수 한도는 앱과 같음). 가사를 스스로 받아쓰는 인식만 잰 표다. 정답 가사를 주고 시각만 맞추는 정렬은 [align_risk.md](align_risk.md)와 [bounds.md](bounds.md)에 있다.

글자는 v0.7.6과 같은 정규화로 센다. 한국어는 글자, 일본어는 읽기, 영어는 낱말이다. 구간은 줄을 짝지어 1만 번 되뽑은 95% 구간이고, 정답 길이에 대한 비율의 차이다.

## 채택 규칙

결과를 보기 전에 [rules.md](rules.md)에 정했다. S-dev의 C와 V-dev를 합쳐 오류가 5% 넘게 줄고, V-dev에서 나빠지지 않고, 가사 없는 자리의 말이 늘지 않아야 후보다. 최종 자료에서도 줄고 구간이 0을 넘지 않아야 그 언어의 기본값이 된다.

## 개발 자료의 결과

<!-- 개발 -->

## 분리본과 보정본

<!-- 분리 -->

## 30초 창의 경계

<!-- 경계 -->

## 다시 돌리는 명령

```bash
python docs/eval_v080/conditions.py waves <작업> <결과> --split dev vdev
```
```bash
python docs/eval_v080/conditions.py run <결과> --models <모델 폴더> --split dev vdev --cond base greedy level-20
```
```bash
python docs/eval_v080/conditions.py show <결과> --split dev vdev
```
```bash
python docs/eval_v080/borders.py <작업> --models <모델 폴더> --out borders.json
```
