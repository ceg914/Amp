# 이용 조건표

SONATLAS가 쓰는 코드, 가중치, 자료, 글꼴의 출처와 조건이다. v0.8.6에서 처음 한 표로 모았다. 조건은 받은 파일(휠의 메타데이터, 저장소의 LICENSE, 모델 카드)에 적힌 것을 옮겼다. 법률 검토가 아니다.

**가장 먼저 볼 것.** 가사의 시각을 맞추는 MMS_FA 가중치는 **CC BY-NC 4.0, 비상업적 이용만** 허용한다. 성부 분리의 VESPA와 M0TET도 같다. SONATLAS의 소스 묶음과 설치 파일에는 셋 다 들어 있지 않고, 앱은 물어본 뒤에만 MMS_FA를 받는다. VESPA와 M0TET은 앱이 받지 않는다. 이 모델들로 만든 결과를 돈을 받는 작업에 써도 되는지는 이 표가 답할 수 없다.

## 가중치

| 이름 | 하는 일 | 출처 | 조건 | 묶음에 듦 | 없을 때 |
|---|---|---|---|---|---|
| **MMS_FA** (1.2GB) | 가사 시각 맞추기 | torchaudio `MMS_FA` (Meta) | **CC BY-NC 4.0** | 아니오. 물어보고 받음 | 가사를 직접 넣고 음표와 잇기, 가사 레인에서 끌어 맞추기, 인식 모델의 단어 시각 |
| **VESPA 분리 헤드** | 성부 음원 분리 (실험) | `solbon1212/vespa` | **CC BY-NC 4.0** | 아니오. 앱도 받지 않음 | Harmonic 방식 (학습 가중치 없음) |
| **M0TET** linear, PQ-STFT | 화음 구간 채보 (실험) | `solbon1212/m0tet` | **CC BY-NC 4.0** | 아니오. 앱도 받지 않음 | Harmonic v2 (학습 가중치 없음) |
| Demucs htdemucs, htdemucs_6s | 보컬·악기 분리 | `adefossez/HTDemucs` 또는 Meta의 예전 저장소 | 저장소가 MIT. 가중치에 따로 적힌 조건은 찾지 못함 | 아니오. 물어보고 받음 | '분리 안 함', 외부 분리 결과 가져오기 |
| Whisper tiny ~ large-v3 | 가사 받아 적기 | OpenAI | MIT | 아니오. 물어보고 받음 | 가사 직접 입력 |
| Qwen3-ASR-0.6B | 받아 적기 (실험) | `Qwen/Qwen3-ASR-0.6B` | Apache-2.0 | 아니오. 사용자가 폴더를 고름 | Whisper |
| Mel-Band RoFormer 체크포인트 | 보컬 분리 | 사용자가 고른 파일 | 파일마다 다름. 비교에 쓴 `KimberleyJSN/melbandroformer`는 모델 카드에 MIT로 적혀 있음. 나머지는 **확인하지 않음** | 아니오 | Demucs |
| 리버브 제거 `anvuew/dereverb_mel_band_roformer` (913MB) | 분리한 보컬의 울림 지우기 (실험) | 사용자가 고른 파일 | 모델 카드에 **GPL-3.0** | 아니오. 앱도 받지 않음 | 이 기능만 못 씀 |
| CREPE, FCPE | 피치 (실험) | torchcrepe, torchfcpe 패키지 안의 파일 | MIT (`amp/engine/dsp/LICENSE-pitch-models.txt`) | 아니오. 추가 기능으로 설치 | pYIN (librosa, 학습 가중치 없음) |

제한이 있는 세 모델이 하나도 없어도 음원 열기, 분석(분리 안 함 또는 Demucs), 음표와 가사 편집, 저장, 다시 열기, 내보내기 일곱 형식이 된다. `tests/ui/test_no_models.py`가 확인한다.

## 저장소와 두 묶음에 든 것

| 이름 | 조건 | 어디 |
|---|---|---|
| Pretendard | SIL OFL 1.1 | `amp/app/theme/fonts/` |
| JetBrains Mono (WOFF2를 TTF로 바꿈) | SIL OFL 1.1 | `amp/app/theme/fonts/` |
| Lucide 아이콘 일부 | ISC | `amp/app/theme/icons/` |
| Mel-Band RoFormer 계산 코드 (ZFTurbo, lucidrains) | MIT | `amp/engine/dsp/LICENSE-roformer.txt` |
| M0TET 계산 코드 | MIT | `amp/engine/harmony/LICENSE-m0tet.txt` |
| VESPA 계산 코드 | MIT | `amp/engine/harmony/LICENSE-vespa.txt` |

## 설치 파일(Setup.exe)에만 든 것

| 이름 | 판 | 조건 |
|---|---|---|
| Python | 3.13.17 | PSF |
| PySide6, PySide6-Addons, PySide6-Essentials, shiboken6 | 6.12.1 | LGPL-3.0. 고치지 않은 휠에서 쓰는 파일만 넣음. 사용자가 바꿔 끼울 수 있게 폴더째 둠 |
| Qt Multimedia 안의 FFmpeg | 휠에 든 판 | LGPL-2.1 이상 |
| PyGuitarPro | 0.11 | LGPL-3.0 |
| soxr | 1.2.0 | LGPL-2.1 이상 |
| msvc-runtime | 14.51.36231 | Microsoft 재배포 조건. 재배포가 허용된 DLL만 씀 |
| attrs | 26.1.0 | MIT |
| certifi | 2026.11.20 | MPL-2.0 |
| cffi | 2.1.1 | MIT-0 |
| charset-normalizer | 3.5.3 | MIT |
| cloudpickle | 3.1.3 | BSD-3-Clause |
| decorator | 5.3.2 | BSD-2-Clause |
| idna | 3.22 | BSD-3-Clause |
| joblib | 1.6.0 | BSD-3-Clause |
| lazy-loader | 0.6 | BSD-3-Clause |
| librosa | 1.1.0 | ISC |
| llvmlite | 0.50.0 | BSD-2-Clause, Apache-2.0(LLVM 예외) |
| mido | 1.3.3 | MIT |
| msgpack | 1.2.4 | Apache-2.0 |
| narwhals | 2.31.0 | MIT |
| numba | 0.68.1 | BSD-2-Clause |
| numpy | 2.5.5 | BSD-3-Clause 외 |
| packaging | 26.4 | Apache-2.0 또는 BSD-2-Clause |
| platformdirs | 4.16.0 | MIT |
| pooch | 1.9.0 | BSD-3-Clause |
| pycparser | 3.12 | BSD-3-Clause |
| pyyaml | 6.0.5 | MIT |
| requests | 2.34.2 | Apache-2.0 |
| scikit-learn | 1.10.0 | BSD-3-Clause |
| scipy | 1.18.1 | BSD-3-Clause |
| soundfile | 0.14.0 | BSD-3-Clause (안에 든 libsndfile은 LGPL-2.1 이상) |
| threadpoolctl | 3.8.0 | BSD-3-Clause |
| typing-extensions | 4.16.0 | PSF-2.0 |
| urllib3 | 2.8.1 | MIT |

라이선스 본문은 설치 폴더의 `licenses\\`에 있다. 판과 해시는 `installer/windows-lock.txt`에 고정돼 있다.

## 사용자가 더 설치하는 것 (묶음에 없음)

| 이름 | 조건 |
|---|---|
| PyTorch, torchaudio | BSD-3-Clause |
| demucs 4.1 | MIT |
| openai-whisper | MIT |
| torchcrepe, torchfcpe | MIT |
| cmudict 1.1 (영어 발음) | 패키지 코드 GPL-3.0, 자료는 BSD 2절. 앱은 자료 파일만 읽고 패키지 코드를 부르지 않음 |
| fugashi, unidic-lite (일본어 한자 읽기) | MIT, BSD-3-Clause |

## 평가에만 쓴 자료 (저장소에 없음)

| 이름 | 조건 | 저장소에 남긴 것 |
|---|---|---|
| GTSinger | CC BY-NC-SA 4.0 | 조각 번호, 해시, 수 |
| JamendoLyrics 영어 20곡 | 곡마다 다른 CC | 곡 번호, 수 |
| Lem 가창 자료 검증분 | CC BY 4.0 | 수 |
| w2v-bert-2.0-music-lyrics-ctc | MIT | 비교 수치 |
| Echora MMS 300M v8 | 개인·비상업만, 재배포 금지 | 비교 수치 |
| `anvuew/karaoke_bs_roformer` | GPL-3.0 | 비교 수치 (채택하지 않음) |
| Apollo 보컬판 | CC BY-NC-SA 4.0 | 비교 수치 (채택하지 않음) |
| wav2vec2-xlsr-53-espeak-cv-ft, japanese-hubert-base-phoneme-ctc-v6 | Apache-2.0 | 비교 수치 (뒤의 것은 돌리지 않음) |

## 정하지 않은 것

- **SONATLAS 자신의 이용 조건이 없다.** 저장소에 LICENSE 파일이 없어, 공개돼 있어도 다른 사람이 쓰거나 고쳐 나눌 권리는 주어지지 않은 상태다. 저장소 주인이 정할 일이라 비워 둔다.
- Demucs 가중치에 저장소의 MIT가 적용된다는 별도 문구는 찾지 못했다. 그래서 묶음에 넣지 않는다.
- 사용자가 고르는 RoFormer 체크포인트의 조건은 앱이 알 수 없다.
