# v0.8.5 평가

v0.8.0(`a800360`)과 같은 조건에서 견준다. 규칙은 첫 실험 전에 [rules.md](rules.md)에 적고 커밋했다(`3befcfc`). 음원과 가사는 저장소에 없다. 결과 파일에는 수와 시각만 있다.

## 문서

| 문서 | 내용 | 시험 |
|---|---|---|
| [rules.md](rules.md) | 자료 나눔, 지표의 정의, 목표, 채택 조건 | T125 |
| [warnings.md](warnings.md) | 1초 넘게 어긋난 정렬의 경고 | T109·T110 |
| [false_lyrics.md](false_lyrics.md) | 부르지 않은 말 | T111 |
| [repeats.md](repeats.md) | 한 줄로 뭉개진 되풀이와 창 겹침 | T112 |
| [leaks.md](leaks.md) | 성부 사이의 누설 | T113~T116 |
| [alignment.md](alignment.md) | 있는 가사의 정렬, 직접 정한 시작점 | T117~T119 |
| [recognition.md](recognition.md) | 자유 받아쓰기의 조건 비교 | T120 |
| [phonemes.md](phonemes.md) | 음소 경계 | T121~T124 |
| [scores.md](scores.md) | MusicXML의 쉼과 시각, 받는 프로그램 | T127 |
| [final.md](final.md) | 봉인 자료의 최종 비교, 시간, 채택 판정 | T125·T126·T128 |
| [crash_save.txt](crash_save.txt) | 저장하는 도중 강제로 끝냈을 때 ([crash_save.py](crash_save.py)) | T128 |
| [tests.md](tests.md) | T01~T128과 시험 함수·재현 명령 | |
| [PROGRESS_STATE.json](PROGRESS_STATE.json) | 단계마다 파일, 명령, 결과, 채택 여부 | |

## 자료

이름과 쓰임은 [rules.md](rules.md)의 표를 따른다. 스크립트가 쓰는 폴더 이름은 다음과 같다.

| 이름 | 폴더 | 조각 |
|---|---|---|
| S-dev · M-dev · V-dev · X-dev (v0.8.0의 개발 자료) | `dev` · `mdev` · `vdev` · `xdev` | 8 · 12 · 30 · |
| S-final · M-final · V-final · X-final (**공개 회귀**: 이미 본 최종 자료) | `final` · `mfinal` · `vfinal` · `xfinal` | 15 · 12 · 51 · |
| S85-dev · MN-dev · N-dev · J-dev (새 개발·검증 자료) | `sdev` · `mndev` · `vndev` · `vjdev` | 12 · 18 · 42 · 6 |
| S85-seal · MN-seal · N-seal · N-sealJ · J-seal (**봉인**) | `sseal` · `mnseal` · `vnseal` · `vnsealj` · `vjseal` | 16 · 18 · 60 · 14 · 14 |
| MN을 나누지 않고 그대로 들은 것 (같은 구간의 섞은 소리) | `xndev` · `xnseal` | 18 · 18 |

자료의 출처, 해시, 겹침 검사는 [results/sources.json](results/sources.json)에 있다. 검사는 [inputs.py](inputs.py)가 한다.

## 이용 조건

| 것 | 조건 | 저장소와 설치 파일 |
|---|---|---|
| GTSinger | CC BY-NC-SA 4.0 | 넣지 않음. 곡 번호와 해시만 적음 |
| JamendoLyrics | 곡마다 다른 CC 조건 | 넣지 않음 |
| Whisper turbo | MIT | 넣지 않음. 앱에서 받기를 눌러야 받음 |
| MMS_FA (torchaudio) | 가중치 CC BY-NC 4.0 | 넣지 않음. 앱에서 받기를 눌러야 받음 |
| w2v-bert-2.0-music-lyrics-ctc | MIT | 넣지 않음. 비교에만 씀 |
| Echora MMS 300M v8 | 개인·비상업만, 재배포 금지 | 넣지 않음. 비교에만 씀 |
| wav2vec2-xlsr-53-espeak-cv-ft | Apache-2.0 | 넣지 않음. 비교에만 씀 |
| japanese-hubert-base-phoneme-ctc-v6 | Apache-2.0 | 받았지만 돌리지 않음 |

## 바뀐 커밋 번호

올리기 전에 `6f42f2d`와 `71b261e`의 결과 파일 여섯 개에서 평가 노래의 가사 조각 62곳을 지웠다. 바뀐 파일은 그 여섯 개뿐이고, 뒤의 커밋은 파일이 그대로인 채 번호만 바뀌었다. 실행 기록(`device_wine.txt`, `device_linux.txt`, `export_compare.txt`, `crash_save.txt`)과 설치 파일에는 앞의 번호가 적혀 있다.

| 앞의 번호 | 지금 번호 |
|---|---|
| `6f42f2d` | `3025d04` |
| `71b261e` | `93c67fb` |
| `45213cb` | `33233cc` |
| `4525d45` | `4357566` |
| `adc6160` | `0bbc52c` |
| `394da58` | `e92ca79` |
| `57478ad` | `ceebde9` |
| `694d3fa` | `ec3014d` |
| `6f0a693` | `64c27fb` |
| `1b17e39` | `cefb4c5` |
| `1d8bc69` | `58734b1` |
| `cae80b8` | `3a91cc2` |
| `1113b4b` | `99a6ffe` |
| `b2e1ebc` | `8ae4e55` |
| `4ef0860` | `073996a` |
| `b077800` | `fda75cf` |
| `8bf5ff5` | `3a03eab` |
| `7a52a22` | `3344b27` |
| `758365b` | `ba2bf20` |
