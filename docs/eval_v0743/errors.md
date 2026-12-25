# 오류와 실행하지 못한 것 (v0.7.4.3)

## M0TET

| 시도 | 결과 |
|---|---|
| 모델 카드와 파일 목록 `huggingface.co/solbon1212/m0tet`, `…/tree/main`, `…/tree/main/linear`, API | 실패. `getaddrinfo ENOTFOUND huggingface.co`. 같은 호스트의 다른 요청은 프록시가 `connect_rejected, HTTP 403`으로 거절 |
| 프로젝트 페이지 `junst.github.io/M0TET/` | 실패. `getaddrinfo ENOTFOUND junst.github.io` |
| 논문 `arxiv.org/html/2612.08680v1` | 실패. `getaddrinfo ENOTFOUND arxiv.org` |
| 공식 저장소 `Junst/M0TET`을 작업 세션에 읽기 전용으로 연결 | 권한 확인 단계에서 거절. 다른 경로로 받지 않음 |
| 패키지 설치, 가중치 로드, 추론 | 시도하지 않음. 코드와 가중치가 없음 |

이 환경은 허용한 호스트에만 연결됩니다. 위 세 호스트는 허용 목록에 없습니다. 같은 실패는 이 환경에서 다음 명령으로 다시 볼 수 있습니다.

```bash
curl -I https://huggingface.co/solbon1212/m0tet
```

다시 시도하려면 공식 코드의 커밋과 `LICENSE`, 모델 카드, `linear/`의 `model.safetensors`, `train_config.yaml`, `checkpoint_info.json`이 필요합니다.

## 시험과 점검 중에 나온 것

| 무엇 | 내용 | 처리 |
|---|---|---|
| Wine에서 점검 스크립트를 `os._exit`로 끝낼 때 | `Windows fatal exception: access violation`. 결과를 모두 저장한 뒤에 나오고 종료 코드는 0. 0.7.4.2에서도 나옴 | 그대로 둠. 실제 Windows에서 나는지는 모름 |
| 읽기 전용 폴더 시험 2개 | root 계정에서는 건너뜀 | 일반 사용자 권한으로 따로 돌려 통과 |
| 실제 htdemucs 시험 1개 | 모델을 내려받아야 해서 건너뜀 | 미실행 |
| Wine 기능 점검에서 건너뛴 5개 | PyTorch가 없음 (FCPE, CREPE 둘, 피치 교차 검증, RoFormer) | 미실행 |
