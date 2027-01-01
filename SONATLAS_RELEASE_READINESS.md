# SONATLAS 출시 준비 보고서 (0.9.9 RC1)

이름을 RC2로 바꾼 설치 파일의 달라진 점은 [RC2 릴리스 노트](RELEASE_NOTES_v0.9.9-RC2.md)에 있습니다. 아래 근거는 RC1에서 얻은 것이고, 판정은 RC2에서도 같습니다.

| 판정 | 결과 | 까닭 |
|---|---|---|
| 시험용 빌드 | **만든다** | 격리한 Wine과 리눅스에서 설치하고 끝까지 돌아감. 배포물에 사용자 자료 없음 |
| 안정판 후보 | **해당하지 않는다** | 실제 Windows에서 Setup.exe로 설치한 판이 돌아가고 강제 종료 뒤 복구도 확인함. 덮어 설치의 비교 결과와 제거가 남음 |
| v1.0.0 로컬 빌드 | **만들지 않는다** | 안정판 후보가 아니고, htdemucs 가중치의 이용 조건을 확인하지 못함 |
| 저장소 공개 | **공개를 미룬다** | 과거 이력의 폴더 이름과 LICENSE를 주인이 정해야 함 |

저장소는 지금도 공개 상태입니다. '저장소 공개' 판정은 이번 판을 그대로 올려도 되는지를 본 것입니다.

판정은 손으로 쓰지 않았습니다. [evidence.json](docs/eval_v100/results/evidence.json)에 적은 근거에서 [verdict.py](docs/eval_v100/verdict.py)가 계산합니다. 조건마다 받는 환경이 정해져 있어, 실제 Windows를 바라는 조건에 Wine이나 모의 결과를 넣어도 채워지지 않습니다.

```bash
python docs/eval_v100/verdict.py
```

## 1. 조건별 판정

| 판정 | 조건 | 상태 | 근거 |
|---|---|---|---|
| 시험용 빌드 | 격리한 곳에서 설치하고 실행됨 | 충족 | install_fresh: Wine 통과. 새 설치와 덮어 설치 모두 종료 코드 0. 덮어 설치한 뒤 프로젝트 파일 246개, 설정, 추가 기능 파일 16,009개, 모델이 그대로. 실제 Windows가 아님<br>app_flows: Wine 통과. 인터넷 없이 끝까지. PyTorch가 있어야 하는 모델은 Wine에서 돌리지 못함 |
| 시험용 빌드 | 배포물에 사용자 자료, 음원, 가중치, 비밀값이 없음 | 충족 | package_scan: 리눅스 통과. 세 파일에 금지 자료 0건 |
| 시험용 빌드 | 전체 시험 실패 0 | 충족 | full_tests: 리눅스 통과. 2,598 통과 0 실패, 2,638 통과 0 실패 |
| 안정판 후보 | 핵심 작업 다섯 가지를 모두 끝냄 | 충족 | core_tasks: 리눅스 통과. 1366×768에서 5/5. 스크립트가 누름. 처음 쓰는 사람의 관찰은 하지 않음 |
| 안정판 후보 | 데이터 유실 0건 | 충족 | crash_save: 리눅스 통과. 60번 가운데 60번 다시 열림. 직전이나 그다음 저장이 온전히 남음<br>crash_autosave: 리눅스 통과. 60번 모두 저장본이 그대로이고 원래 프로젝트를 찾음<br>disk_full: 리눅스 통과. 확인 10/10. 마지막 저장본이 한 바이트도 달라지지 않음<br>old_versions: 리눅스 통과. 24/24 |
| 안정판 후보 | 승인 없이 바꾼 것 0건 | 충족 | words_unchanged: 리눅스 통과. 0<br>late_results: 리눅스 통과. 0. 앞 판의 코드에서는 시험 3개가 실패 |
| 안정판 후보 | 치명적 회귀 0건 | 충족 | full_tests: 리눅스 통과. 2,598 통과 0 실패, 2,638 통과 0 실패<br>exports_same: 리눅스 통과. 8,372/8,372<br>analysis_same: 리눅스 통과. 곡 3개, 12/12 |
| 안정판 후보 | 실제 지원 Windows에서 설치와 복구 | 미충족 | windows_install: 실제 Windows 부분. Setup.exe(커밋 87d9869)로 설치한 판이 실제 Windows 10에서 돌아감. 덮어 설치의 앞뒤를 견준 결과는 받지 못했고 제거는 하지 않음<br>windows_recovery: 실제 Windows 통과. 설치한 판에서 저장 도중 30번, 자동 저장 도중 30번 강제 종료(TerminateProcess). 모두 다시 열렸고 어긋난 것 0. 커밋 87d9869 |
| 안정판 후보 | 장시간 시험 | 충족 | songs_long: 리눅스 통과. 네 곡 모두 끝까지. 찾아가기 P95 1.3~1.5ms, 분석 취소 140ms 안, 닫은 뒤 잡고 있는 파일 0<br>reopen_30: 리눅스 통과. 메모리 628.9MB → 629.4MB, 스레드 10 → 10, 잡고 있는 파일 0<br>soak_60: 리눅스 통과. 60.0분 완주. 기울기 한 시간에 70.3MB(기준 100), 화면 지연 P95 0.9~1.7ms, 최대 402ms, 취소 10~15ms, 음표 그대로. 커밋 68266a9에서 돌린 첫 시험은 100.3MB와 취소 17초로 미달이었고 원인을 고침 |
| 안정판 후보 | 배포물 검사 | 충족 | package_scan: 리눅스 통과. 세 파일에 금지 자료 0건<br>package_reopen: 리눅스 통과. 세 파일의 판 번호가 0.9.9 RC1. 빠진 필수 파일 없음. 내용이 커밋과 같음 |
| v1.0.0 로컬 빌드 | 안정판 후보 조건을 모두 채움 | 미충족 | 안정판 후보: 해당하지 않는다 |
| v1.0.0 로컬 빌드 | 배포 자원의 이용 조건 확인 | 미충족 | licenses: 검토 부분. 표는 만들었음. htdemucs 가중치에 따로 적힌 조건을 찾지 못함. 법률 검토 아님 |
| 저장소 공개 | 과거 이력에 남은 위험이 없음 | 미충족 | history_clean: 리눅스 실패. 문서 여섯 개의 옛 판에 Windows 사용자 폴더 이름 하나 |
| 저장소 공개 | 지금 파일과 배포물에 금지 자료가 없음 | 충족 | package_scan: 리눅스 통과. 세 파일에 금지 자료 0건<br>tree_scan: 리눅스 통과. 음원, 가중치, 열쇠, 가사 조각, 개인 폴더 없음 |
| 저장소 공개 | 공개 저장소의 이용 조건 확인 | 미충족 | licenses: 검토 부분. 표는 만들었음. htdemucs 가중치에 따로 적힌 조건을 찾지 못함. 법률 검토 아님<br>repo_license: 미실행. LICENSE 파일이 없음. 주인이 정할 일 |

## 2. 어디서 확인했나

'지원'은 그 환경에서 실제로 돌려 본 조합에만 씁니다. 미확인은 되지 않는다는 뜻이 아닙니다. v0.8.5가 지원한다고 한 범위를 줄이지 않았고, 확인하지 못한 것을 그대로 적습니다.

| 환경 | 설치 | 열기·편집·저장·내보내기 | 모델 (분리, 가사) | 긴 음원 | 표시 |
|---|---|---|---|---|---|
| 리눅스 x64, Python 3.13, CPU | 소스 묶음 | 실제 창에서 확인 | 확인 | 60분까지 확인 | **지원** |
| 실제 Windows 10 x64, Python 3.14, CPU | 소스 폴더에서 돌림. Setup.exe는 미실행 | 도구가 확인. 사람이 쓴 것은 아님 | 가사 시간 맞추기만 확인 | 30분까지 확인 | **일부 확인** |
| 실제 Windows 11 x64 | 미실행 | 미실행 | 미실행 | 미실행 | 미확인 |
| 같은 컴퓨터, Python 3.13, RTX 3070 Ti 8GB (CUDA) | **Setup.exe로 설치한 판** (`87d9869`). 덮어 설치의 비교와 제거는 미확인 | 도구가 확인. 사람이 쓴 것은 아님 | 가사 시간 맞추기와 turbo 인식 확인(합성음). htdemucs와 RoFormer는 앱 창이 아니라 스크립트로 180초 1곡의 분리만 확인(결과 파일에 GPU 이름이 없음. [비교](docs/eval_separation/README.md)). M0TET, VESPA, 리버브 제거는 미실행 | 30분까지 확인 | **일부 확인** |
| Wine 10 (실제 Windows 아님) | 새로, 덮어, 제거 확인 | 확인 | PyTorch가 CPU 정보를 읽다 죽어 못 함 | 18초 곡만 | 참고 |
| Chromebook의 리눅스 | 소스 묶음은 확인 | 실제 Chromebook에서는 미실행 | 미실행 | 미실행 | 미확인 |

| 받는 프로그램 | 무엇으로 봤나 | 결과 | 표시 |
|---|---|---|---|
| OpenUtau (소스 `edd6c4a`, 리눅스용으로 직접 지음) | 화면 | USTX, UFData, MIDI의 음표, 쉼, 템포가 맞음. UFData는 빈 트랙이 하나 더 생김. MusicXML은 '실제 시각 우선'만 시각이 맞음 | **이 조합만 확인** |
| OpenUtau의 Windows 배포판 | | | 미확인 |
| VOX Factory | | | **미확인**. 파일이 형식 규칙에 맞는 것까지만 봄 |
| MuseScore 3.2.3 | 명령 줄로 읽어 다시 씀 | MusicXML의 음표와 가사가 남음 | 파일 읽기만 확인 |

2027-01-02에 설치 파일(`d8e7b689`)로 설치한 판을 실제 Windows 10에서 CUDA로 돌렸습니다. 통과 31, 실패 1입니다. 저장과 자동 저장 도중 30번씩 강제로 끝냈고 모두 어긋남 없이 다시 열렸습니다. 프로젝트를 여닫은 30번에 화면이 0.4초 넘게 멈춘 것은 0번, 가장 긴 것은 200ms입니다. 앞의 실행과 달리 소리를 끄고 쟀습니다. 실패 1은 점검 도구의 결함이라 고쳤고, 고친 도구로 다시 돌리지는 않았습니다. 자세한 것은 [windows.md](docs/eval_v100/windows.md#2027-01-02의-결과-setupexe로-설치한-판)에 있습니다.

앞서 2026-12-30에는 소스 폴더로 세 번 돌렸습니다. 둘째는 CPU로 통과 30, 실패 1이고 셋째는 CUDA로 통과 31, 실패 2입니다. 함께 나온 실패 하나는 점검 도구의 결함이라 고쳤습니다. 셋째에만 있는 실패는 GPU 메모리를 모자라게 하는 점검인데, 499MB만 남겨도 메모리 부족이 일어나지 않아 앱이 어떻게 하는지 보지 못했습니다. 세 번 모두 앱 오류 없이 끝났습니다. 다만 프로젝트를 여닫은 30번에 화면이 0.4초 넘게 멈춘 것이 둘째에서 19번, 셋째에서 21번이었습니다. 리눅스에서는 0번입니다. 값은 [stability.md](docs/eval_v100/stability.md#실제-windows에서-잰-값)에 있습니다.

Windows에서 할 일은 명령 하나로 모았습니다. 결과는 zip 하나로 나오고 어디로도 보내지 않습니다. 절차는 [windows.md](docs/eval_v100/windows.md)에 있습니다.

```bash
windows_all.bat
```
```bash
windows_all.bat --device cuda
```

## 3. 과거 이력의 위험

지금 파일과 배포물, 과거 이력을 나눠 봤습니다. 자세한 것은 [history.md](docs/eval_v100/history.md)에 있습니다.

| 어디 | 무엇이 있나 | 판단 |
|---|---|---|
| 지금 파일, 소스 묶음, 설치 파일 | 음원, 가중치, 가사 조각, 개인 폴더, 열쇠 없음 | 내보낼 수 있음 |
| 0.8.5의 설치 파일 | 라이브러리 정보에 빌드용 임시 폴더의 경로. 사용자 이름은 없음 | 낮음. 0.9.9 RC1에서 없앰 |
| 이미 공개된 이력 | 문서 여섯 개의 옛 판에 Windows 사용자 폴더 이름 하나. 열쇠, 메일, 음원, 가중치는 없음 | **미해결**. 저장소 주인이 정할 일 |
| 이 컴퓨터에만 있는 참조 | 지난번에 지운 가사 조각 62곳. 올린 적 없음 | 낮음. 넘겨주는 묶음(bundle)에는 넣지 않음 |
| 다른 사람의 복제본, GitHub의 캐시 | 볼 수 없음 | 미확인 |

지시서가 적은 "커밋 `71b261e`의 39곳"은 지금 공개 이력에 없습니다. 실제로는 두 커밋에 62곳이었고, 올리기 전에 허락을 받아 지웠습니다.

## 4. 이용 조건

전체 표는 [THIRD_PARTY.md](docs/THIRD_PARTY.md)에 있습니다. 법률 검토가 아닙니다.

| 무엇 | 조건 | 배포물에 들었나 |
|---|---|---|
| MMS_FA (가사 시각), VESPA와 M0TET (화음, 실험) | **CC BY-NC 4.0, 비상업용** | 아니오. MMS_FA는 물어본 뒤에만 받고, 뒤의 둘은 앱이 받지 않음 |
| Whisper, htdemucs | MIT. htdemucs 가중치에 따로 적힌 조건은 찾지 못함 | 아니오. 물어본 뒤에 받음 |
| Qt (PySide6), FFmpeg, soxr, PyGuitarPro | LGPL | 설치 파일에. 바꿔 끼울 수 있게 폴더째 둠 |
| 글꼴과 아이콘 | OFL, ISC | 예 |
| **SONATLAS 자신** | **정하지 않음.** LICENSE 파일이 없음 | 다른 사람이 쓰거나 고쳐 나눌 권리가 없는 상태 |

## 5. T01~T156

자동 시험은 모두 고정한 커밋에서 다시 돌렸습니다. '모의'는 흉내 낸 모델이나 오류로 통과한 것이고 실제 통과로 세지 않습니다. 시험의 통과가 목표 성능에 이르렀다는 뜻은 아닙니다.

**번호 충돌은 없습니다.** T129~T156은 이 저장소에서 처음 쓰는 번호라 대응표가 필요하지 않았습니다. T152는 지시서의 '장시간 메모리·응답성'에 자동 저장 실패 시험 세 개를 함께 두었습니다.

### T01~T128

| 번호 | 판정 |
|---|---|
| T01~T04, T06~T13, T15, T17~T19, T21, T24~T34, T36~T38, T40, T42~T45, T49~T59, T61~T63, T65~T68, T70~T73, T75, T76, T78 | 통과. 평가 수치 가운데 다시 재지 않은 것은 지난 판의 보고값 |
| T05, T16, T20, T22, T39, T46, T47 | **부분.** 지난 판정 그대로 |
| T14, T23, T35, T48, T60, T80, T91, T108 | **부분.** 리눅스와 Wine만. 실제 Windows에서 설치하지 않았고, CUDA는 가사 시간 맞추기만 |
| T41 | **미달** 그대로 |
| T64, T69, T74, T77, T79 | **부분.** T77은 MusicXML의 손실을 저장 전에 알리게 됨 |
| T81~T84, T87, T89, T93, T96~T98, T100~T103, T106, T107 | 통과. T82, T84, T87은 모의 |
| T85, T86, T88, T90, T92, T94, T95, T99, T104, T105 | **부분.** T92는 OpenUtau 화면을 리눅스에서 확인. VOX Factory 미실행 |
| T109, T110, T111, T113 | 동작은 통과, **목표 미달**. v0.8.5와 같은 값 |
| T112, T117 | 동작은 통과, **목표 일부 미달**. T117의 한국어는 T137에서 다시 봄 |
| T114, T118~T122, T124~T126 | 통과. T120은 비교를 끝냈고 채택한 조건 없음 |
| T115, T116, T123 | 통과 (모의) |
| T127 | **부분.** OpenUtau는 화면까지, VOX Factory는 미실행 |
| T128 | 통과. 이번 판의 전체 회귀는 T154와 T155로 이어짐 |

번호마다의 시험 함수와 명령은 [v0.8.5의 표](docs/eval_v085/tests.md), [v0.8.0의 표](docs/eval_v080/tests.md), [v0.8.0 보고서 9절](SONATLAS_V0_7_6_1_TO_V0_8_0_IMPLEMENTATION_REPORT.md)에 있습니다.

### T129~T156

| 번호 | 항목 | 시험 함수와 명령 | 실제로 돌린 곳 | 결과 | 판정 |
|---|---|---|---|---|---|
| T129 | 과거 이력 점검 | `tests/test_source_bundle.py`의 이력 검사, `python docs/eval_v100/history.py` | 리눅스. 이 컴퓨터가 받아 둔 모든 참조 | [history.md](docs/eval_v100/history.md) | 점검은 통과. 위험 하나(폴더 이름)는 남음 |
| T130 | 로그 비식별화 | `tests/test_privacy.py` | 리눅스 | 가사, 개인 폴더, 메일을 가림 | 통과 |
| T131 | 압축본 검사 | `tests/test_source_bundle.py`, `tests/test_installer.py::test_build_folder_paths_do_not_ship`, `python scripts/source_bundle.py make` | 리눅스 | 허용 목록으로 묶고 풀어서 다시 검사. 설치 파일도 풀어서 봄 | 통과 |
| T132 | 제한 모델 없는 실행 | `tests/ui/test_no_models.py`, `tests/ui/test_model_consent.py`, `PYTHONPATH=. python docs/eval_v100/no_models.py <빈 폴더>` | 리눅스, Wine 설치본 | 열기부터 내보내기까지 끝남 | 통과 |
| T133 | 시작점 1·2개 | `tests/test_range_fit.py`, `tests/ui/test_range_fit_ui.py`의 `t133` 6개, `docs/eval_v100/pins.py` | 실제 MMS_FA. 시작점은 정답에 흔들림을 더해 흉내 냄 | [range_fit.md](docs/eval_v100/range_fit.md) | 통과. 사람이 해 본 결과는 없음 |
| T134 | 잘못 찍은 점 | 같은 파일의 `t134` 4개, `pins.py` | 실제 MMS_FA, 모의 시작점 | [range_fit.md](docs/eval_v100/range_fit.md) | 통과 |
| T135 | 부분 반영·취소 | 같은 파일의 `t135` 5개 | 모의 모델 | 취소하면 고른 것, 시작점, 재생 위치가 돌아옴 | 통과 (모의) |
| T136 | 원문과 잠금 보존 | 같은 파일의 `t136` 2개, `pins.py` | 실제 MMS_FA | 가사 글자가 바뀐 것 0 | 통과 |
| T137 | 한국어 대형 오차 | `tests/test_ko_align.py`의 `t137` 3개, `ko_errors.py`, `ko_align.py` | 실제 모델의 저장된 출력 | [ko_align.md](docs/eval_v100/ko_align.md) | 분석은 끝남. **목표 미달**, 채택한 후보 없음 |
| T138 | 정답 중복 검사 | `tests/test_ko_align.py::test_t138_the_same_truth_is_not_counted_twice` | 리눅스 | 같은 정답을 두 번 세지 않음 | 통과 |
| T139 | 언어별 회귀 | `tests/test_ko_align.py`의 `t139` 2개 | 저장된 출력 | 세 언어의 처음 값이 v0.8.5와 같음 | 통과 |
| T140 | 실험 경로 격리 | `tests/test_ko_align.py`, `tests/ui/test_align_option_ui.py`의 `t140` 4개 | 리눅스 | 켜기 전에는 결과가 바뀌지 않음 | 통과 |
| T141 | 첫 실행 | `tests/test_guide.py`, `tests/ui/test_guide_ui.py`의 `t141` 5개, `ui_tasks.py` | 리눅스 xcb 창에서 스스로 누름 | [UI/UX 점검](SONATLAS_UI_UX_AUDIT.md) | 통과. **처음 쓰는 사람의 관찰은 미실행** |
| T142 | 듣기·편집 대상 구분 | `tests/ui/test_guide_ui.py`의 `t142` 3개 | 리눅스 | 같은 문서 | 통과 |
| T143 | 고해상도 배율 | `t143` 7개, `ui_fit.py` | 리눅스에서 화면 크기와 배율 12가지 | 11/12가지에 들어감 (v0.8.5는 4가지) | **부분**. 하나 남음. 실제 Windows 배율은 미실행 |
| T144 | 키보드·포커스 | `t144` 4개 | 리눅스 | 같은 문서 | 통과. 화면 낭독기는 미실행 |
| T145 | 반복 편집 왕복 | `tests/ui/test_edit_loop_ui.py`의 `t145` 6개 | 리눅스 | [exports.md](docs/eval_v100/exports.md) | 통과 |
| T146 | 자동 저장 복구 | `tests/ui/test_edit_loop_ui.py::test_t146_…`, `save_faults.py kill` | 리눅스. 실제 SIGKILL | [stability.md](docs/eval_v100/stability.md) | 통과. 전원 차단은 미실행 |
| T147 | MusicXML | `tests/test_score_loss.py`, `tests/ui/test_edit_loop_ui.py`의 `t147` 5개 | 리눅스 | 알린 손실과 파일의 손실이 같음 | 통과 |
| T148 | 외부 앱 가져오기 | `tests/test_score_loss.py::test_t148_…`, `openutau_screen.py` | OpenUtau를 소스에서 지어 리눅스 화면으로 확인 | [exports.md](docs/eval_v100/exports.md) | **부분**. **VOX Factory와 Windows의 OpenUtau는 미실행** |
| T149 | 설치·업그레이드 | `tests/test_windows_all.py`의 `t149` 6개, Setup.exe | Wine 10. 점검 묶음은 실제 Windows 10에서도 돌림 | [final.md](docs/eval_v100/final.md), [windows.md](docs/eval_v100/windows.md) | **부분**. 실제 Windows에서 Setup.exe로 설치한 판이 돌아감. **덮어 설치의 비교와 제거는 미확인** |
| T150 | CUDA 오류 복구 | `tests/test_windows_all.py::test_t150_mock_…` 2개 | **모의**. 장치 전환은 실제 CUDA | [windows.md](docs/eval_v100/windows.md) | **부분**. 메모리 부족은 모의만 통과. 실제 CUDA에서 한도를 낮추면 turbo 인식이 CPU로 넘어가 끝났지만, 알림과 푼 뒤의 실행은 **확인하지 못함** |
| T151 | 긴 음원 | `t151` 7개 (`tests/test_windows_all.py`, `tests/test_long_song_work.py`, `tests/ui/test_listening_ui.py`), `python -m amp.devtools.long_run` | 리눅스 xcb, null 소리 장치. 실제 Windows 10 | [stability.md](docs/eval_v100/stability.md) | 통과. 리눅스에서 18초·5분·30분·60분 곡, 실제 Windows에서 30분 곡까지. **실제 Windows의 60분 곡은 미실행** |
| T152 | 장시간 메모리·응답성 | `t152` 8개, `long_run --soak 60`, `stall_load.py`, `save_faults.py` | 리눅스 | [stability.md](docs/eval_v100/stability.md) | 통과. 리눅스에서 60분 완주. 기울기 한 시간에 70MB(기준 100MB). 실제 Windows에서는 10분만. **CUDA로 오래 돌린 것은 미실행** |
| T153 | 늦은 결과 폐기 | `tests/ui/test_late_everywhere.py`의 `t153` 3종 7개, `tests/ui/test_late_results.py` 22개 | 리눅스. 모의 작업 | v0.8.5의 코드로 돌리면 3개가 실패 | 통과 |
| T154 | 전체 출력 비교 | `python scripts/export_compare.py --old <v0.8.5>`, `same_analysis.py` | 리눅스 | 8,372/8,372, 분석 12/12 같음 | 통과 |
| T155 | 깨끗한 배포본 재설치 | 소스 묶음을 풀어 새 가상 환경에 깔고 `no_models.py`와 시험 전체, Setup.exe 새 설치 | 리눅스, Wine 10 | [final.md](docs/eval_v100/final.md) | 통과. 새 폴더, 새 가상 환경, 인터넷 없이. 전체 시험 2,347 통과, 98 건너뜀, 0 실패. **새 Windows에서의 재설치는 미실행** |
| T156 | 출시 판정 재현 | `tests/test_verdict.py`, `python docs/eval_v100/verdict.py` | 리눅스 | 근거 파일에서 같은 판정이 다시 나옴 | 통과 |

## 6. 배포물

| 파일 | 무엇 | 크기 |
|---|---|---|
| `SONATLAS-0.9.9-RC1-Setup.exe` | Windows 설치 파일. 커밋 `bce75b1`에서 리눅스로 지음. 코드 서명 없음 | 106,428,054바이트 |
| `SONATLAS-0.9.9-RC1-windows.zip` | 소스 묶음, Windows용 | |
| `SONATLAS-0.9.9-RC1-chromebook-linux.tar.gz` | 소스 묶음, 리눅스와 Chromebook용 | |
| `SHA256SUMS.txt` | 세 파일의 해시 | |

이 파일들을 만든 뒤 저장소의 내보내기 코드를 바꿨습니다: 짧은 빈틈 알림과 음절 맞춤·조각 합치기 실험 설정([docs/eval_vox_notes](docs/eval_vox_notes/README.md)). 위 파일에는 들어 있지 않습니다.

설치 파일의 SHA-256은 `83d5033db0ad213dc8a6985a5175ff51f61997d0127e5ff9d57268fa5cb109f3`입니다. 먼저 전한 `17578945…`와 `73979f76…`은 앞의 파일이니 쓰지 않습니다. 소스 묶음은 커밋할 때마다 파일의 시각이 달라져 해시를 여기에 적지 않습니다. `SHA256SUMS.txt`에 있습니다.
