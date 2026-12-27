# 인식 모델 후보와 비교 (T98~T100)

기본은 v0.7.6과 같은 Whisper turbo다. 다른 모델은 **모델 바꾸기…**에서 사용자가 고르고 폴더를 정했을 때만 돈다. 앱은 가중치를 내려받지 않고, 고른 모델이 돌지 않으면 까닭을 말하고 멈춘다. 다른 모델로 대신하지 않는다.

## 앱에서 고를 수 있는 것

| | Whisper (기본) | 내 컴퓨터의 Whisper 계열 모델 | Qwen3-ASR-0.6B (실험) |
|---|---|---|---|
| 언어 | 한·일·영 | 모델에 따라 다름 | 한·일·영 |
| 시각 단위 | 단어 | 단어 | 구절(쉼에서 나눈 덩어리). 단어 시각 없음 |
| 확신 값 | 단어마다 | 단어마다 | 없음 |
| 취소 | 토큰마다 확인. 멈춘 호출은 프로세스를 끝냄 | 같음 | 같음 |
| 노래로 학습 | 아니오 | 모델에 따라 다름 | 배포처가 노래도 다룬다고 밝힌 일반 모델 |
| 코드 · 가중치 조건 | MIT · MIT | MIT · 받은 곳의 조건 | Apache-2.0 · Apache-2.0 |
| 실행 환경 | 앱의 환경 | 앱의 환경 | 따로 만든 Python 환경 |
| 실제 가중치로 돌려 봄 | 예 | 아니오. 작은 무작위 모델로 원래 코드와 출력이 같은지만 확인 | 예 |

어느 모델을 쓰든 음절 시각은 MMS_FA가 따로 찾고, 초안 검토와 저장은 같은 길로 간다. **MMS_FA의 가중치는 비상업용(CC BY-NC 4.0)이다.**

Qwen3-ASR의 공식 패키지(`qwen_asr` 0.0.6)는 요구하는 transformers의 판이 앱과 달라 별도 환경에서 돌린다. 함께 배포되는 시각 모델(Qwen3-ForcedAligner)은 쓰지 않았다. 받는 것을 허락받지 않았고, 음절 시각은 이미 MMS_FA가 찾는다.

## 노래로 학습한 후보 조사

Hugging Face의 모델 카드에서 이름이나 설명에 노래·가사·singing이 있는 것을 찾았다(2026-12-27). **한국어나 일본어 노래로 학습했다고 밝힌 공개 인식 모델은 찾지 못했다.** 찾지 못했다는 뜻이고, 없다는 증명은 아니다.

| 모델 | 언어 | 가중치 조건 | 판단 |
|---|---|---|---|
| Qwen3-ASR-0.6B | 30개 언어. 한·일·영 포함 | Apache-2.0 | 채택(실험). 배포처가 공개한 노래 성적은 중국어와 영어, 그것도 1.7B의 값뿐이다 |
| Qwen3-ASR-1.7B | 같음 | Apache-2.0 | 받지 않음. 허락받은 것은 0.6B |
| kelvinbksoh의 가사용 Whisper (small·medium·large-v2) | 베트남어 | Apache-2.0 | 언어가 다름. 폴더를 고르면 '내 컴퓨터의 Whisper 계열'로 넣을 수 있는 형식이나 돌려 보지 않음 |
| sunbv56/Qwen3-ASR-1.7B-Lyrics-Viet | 베트남어 | 카드 확인만 | 언어가 다름 |
| Hengyuhan/whisper-medium-m4singer-zh-lyrics | 중국어 | CC BY-NC-SA 4.0 | 언어가 다름. 비상업용 |
| wealy-whisper | – | – | 노래를 찾는 모델이고 받아쓰지 않음 |

배포처가 밝힌 Qwen3-ASR-**1.7B**의 노래 WER은 M4Singer 5.98(같은 표의 Whisper-large-v3는 13.58), MIR-1k 6.25(11.71), Opencpop 3.08(9.52), 영어 노래 전체 14.60이다. 이 저장소에서 잰 값이 아니고, 앱에 연결한 0.6B의 값도 아니다.

## 견준 방법

- 같은 조각, 같은 CPU, 같은 정규화. Whisper는 앱의 기본값 그대로다
- Qwen3-ASR은 단어 시각을 내지 않는다. 줄마다 견주면 긴 줄이 여러 정답 줄에 걸쳐 손해를 보므로, 시각을 쓰지 않고 성부 전체를 이어 센 표를 옆에 둔다
- 짝지은 되뽑기는 성부를 단위로 1만 번

<!-- 결과 -->

## 다시 돌리는 명령

```bash
python docs/eval_v080/evaluate.py run <작업> --split vfinal --models <모델 폴더> --tag _qwen --recognizer qwen3-asr-0.6b --rec-path <Qwen3-ASR-0.6B 폴더> --rec-python <따로 만든 환경의 python>
```
```bash
python docs/eval_v080/score8.py compare whisper.json qwen.json
```

Qwen용 환경 만들기. 앱을 돌리는 Python(torch가 깔린 것)으로 아래 셋을 차례로 실행하고, 만든 환경의 python을 **모델 바꾸기…**의 '실행할 Python'에 넣는다. 리눅스에서만 확인했다. Windows에서는 `bin`이 `Scripts`다.

```bash
python -m venv --system-site-packages <폴더>
```
```bash
<폴더>/bin/pip install "transformers==4.57.6" "accelerate==1.12.0"
```
```bash
<폴더>/bin/pip install --no-deps "qwen-asr==0.0.6"
```
