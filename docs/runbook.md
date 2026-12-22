# Qwen4 커스터마이징 재현 안내

요약은 [results/README.md](../results/README.md). 원본 모델의 한글 문제를 확인하고, 교정하고, 도메인을 학습시키고, 사용 데이터로 갱신하는 전 과정을 번호 순서대로 실행한다. 영상 구성도 이 순서를 따른다.

- 장비: Mac Studio M2 Ultra 128GB. 모델 실행에 약 73GB, 학습에 최대 약 83GB가 필요하다.
- 디스크: 약 65GB. 모두 `work/`에 저장되며 `scripts/mac/clean.sh`로 정리한다.
- 결과가 이미 있는 단계는 건너뛴다. 다시 실행하려면 `work/eval/` 또는 `work/adapters/`의 해당 파일을 지운다.

## 실행 순서

| 단계 | 명령 | 결과 파일 | 영상에서 보여줄 것 |
|---|---|---|---|
| 1. 설치 | `steps/01_setup.sh` | - | 장비 사양, 모델 크기 |
| 2. 문제 확인 | `steps/02_baseline.sh` | [baseline.md](baseline.md) | `벤치休息 중간중간` 같은 실제 오류와 혼입률 |
| 3. 교정 어댑터 비교 | `steps/03_fix_adapters.sh` | [adapters.md](../results/adapters.md), [samples.md](../results/samples.md) | 같은 질문의 교정 전후 답변 |
| 4. 최종 후보 확인 | `steps/04_fix_final.sh langleak_lpfchan` | 위와 같음 | 다른 설정과 thinking에서도 유지되는지 |
| 5. 도메인 학습 | `steps/05_domain.sh` (약 1시간 30분) | [domain.md](../results/domain.md) | 자료 없음 → RAG → LoRA의 답변 변화 |
| 6. 지속 갱신 | `steps/06_continuous.sh` (약 2시간 30분) | [realtime.md](../results/realtime.md), [batch_gate.md](../results/batch_gate.md) | 문서 수정이 다음 답변에 바로 반영되는 장면, 나쁜 후보가 거부되는 장면 |

SSH로 실행할 때는 연결이 끊겨도 계속되도록 tmux를 쓴다.

```sh
/opt/homebrew/bin/tmux new -s qwen4 'caffeinate -i steps/03_fix_adapters.sh 2>&1 | tee work/logs/03.log'
```

## 단계별 소요 시간 (Mac Studio M2 Ultra 실측)

| 단계 | 시간 |
|---|---|
| 1. 다운로드 | 네트워크에 따라 다름(모델 59.9GB) |
| 2. 기준선 | 약 40분 |
| 3. 교정 어댑터 5종 | 약 1시간 10분 |
| 4. 최종 후보 | 약 17분 |
| 5. 도메인(학습 336회) | 약 1시간 30분 |
| 6. 지속 갱신(학습 220회 × 2) | 약 2시간 30분 |

## 재현을 위해 고정한 것

| 항목 | 값 |
|---|---|
| MLX / mlx-lm | 0.33.0 / 커밋 `27402086c3bb87b3cdcf0a1a88ea14c33b017854` |
| 모델 | `mlx-community/Qwen4-35B-A3B-8bit` revision `b53e4e4ca4baad8b669c019e3d84f5235bbc3f91`, 파일별 sha256 검사 |
| 어댑터, 시험 문제 | 다운로드 스크립트에 revision 명시(HumanEval만 master, 파일 sha256은 다운로드 시 출력) |
| 가상 도메인, 사용 로그 | 고정 seed로 생성하므로 항상 같다 |
| 생성 조건 | `work/eval/*.meta.json`에 인자, 버전, 날짜 기록 |

같은 seed라도 배치 크기나 MLX 버전이 달라지면 문장은 달라질 수 있다. 비율은 비슷하게 나와야 한다.

## 주의

- 도메인 데이터는 **가상 회사의 설비 매뉴얼**이다. 실제 문서로 바꾸려면 `scripts/domain/build.py`가 만드는 `work/data/domain/`의 파일을 같은 형식으로 교체한다.
- 사용 로그도 가상이다. 실제 로그를 쓸 때는 동의와 개인정보 제거 규칙(`scripts/domain/curate.py`)을 먼저 검토한다.
- 6단계의 v1 → v2 → v3는 실패 원인을 하나씩 고친 순서다. 영상에서는 게이트가 각 후보를 막는 장면이 핵심이다.
- 교정 어댑터는 제3자가 만들었다(Apache-2.0). 영상에서 출처를 밝힌다: [langleak-fix](https://huggingface.co/Baguvics/Qwen4-35B-A3B-langleak-fix-LoRA), [LPFchan](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA), [KoCocoa](https://huggingface.co/darkdarkcocoa/Qwen4-35B-A3B-KoCocoa-rsLoRA).
