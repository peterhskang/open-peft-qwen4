# PEFT 환경: Mac Studio 128GB (MLX)

작성 기준일: 2026-12-20. 전체 계획은 [peft-plan.md](peft-plan.md), NVIDIA 환경은 [env-nvidia-linux.md](env-nvidia-linux.md).

## 0. 장비와 작업 디렉토리

2026-12-20 확인: **M2 Ultra** 128GB, macOS 27.2.1, 디스크 여유 232GB, `iogpu.wired_limit_mb=114688`(이미 적용됨).

모델, 캐시, venv, 데이터, 어댑터, 로그는 모두 **`work/`** 아래에 둔다(git 제외). 모든 명령은 repo 루트에서 실행한다.

```sh
source scripts/mac/env.sh          # 새 셸마다 실행. 경로와 캐시 위치 설정
scripts/mac/clean.sh               # 용량만 표시
scripts/mac/clean.sh --models      # 모델과 캐시 삭제, 어댑터와 데이터는 유지
scripts/mac/clean.sh --all         # work/ 전체 삭제. 필요한 어댑터는 먼저 옮긴다
```

SSH로 긴 작업을 돌릴 때는 `/opt/homebrew/bin/tmux`를 쓴다. `nohup`으로 띄운 작업은 SSH 세션이 끝나면서 시작되지 않은 적이 있다.

## 1. 이 장비의 역할

| 계획 단계 | 가능 여부 | 내용 |
|---|---|---|
| Phase 0 평가셋, 기준선 | 가능 | 전부 수행 |
| Phase 1-A 교정본 비교 | 가능 | GGUF LoRA를 제공하는 후보는 llama.cpp로 평가 |
| Phase 1-B 직접 학습 | 조건부 | 8bit 기반 QLoRA. 메모리는 2,048토큰까지 충분(§4.5). 품질은 §5에서 확인 |
| BF16 LoRA 학습 | 불가 | 가중치만 약 114GB라 학습용 메모리가 남지 않음 |
| ORPO/DPO, 순도 손실 | 추가 개발 필요 | `mlx_lm.lora`는 `lora`, `dora`, `full` SFT만 제공 |
| Phase 2 RAG, 도메인 LoRA | 조건부 | 1-B와 같은 조건 |

같은 계열 장비의 선행 사례로, M1 Ultra 64GB에서 4bit 기반 학습이 최대 48GiB로 동작했다는 보고가 있다([mac-llm-finetune][bostrot]). 상위 층(24층 이상)만, 2,000토큰 이하로 학습한 결과다. 이 장비의 8bit, 전체 층 측정값은 §4.5에 있다.

### 왜 8bit인가

- 4bit(NF4) 학습 결과를 병합할 때 변화량이 크게 사라졌다는 보고가 있다(계획서 §2.3). 128GB면 8bit를 올릴 수 있으므로 이 위험을 줄인다.
- 8bit 모델은 약 60GB로, 나머지를 활성값, gradient, OS에 쓸 수 있다.

## 2. 설치

mlx-lm 정식 버전은 아직 `qwen4_moe`를 지원하지 않는다. 지원 [PR #2140][pr2140]의 커밋을 고정해서 쓴다.

```sh
source scripts/mac/env.sh
uv venv --python 3.12 "$WORK/venv"
uv pip install "mlx==0.33.0" "mlx-lm @ git+https://github.com/ml-explore/mlx-lm.git@27402086c3bb87b3cdcf0a1a88ea14c33b017854" huggingface_hub
```

- **MLX 0.32.4는 쓰지 않는다.** attention gradient가 오류 없이 잘못 계산되는 [버그][mlx4904]가 있었다(2026-11-23 수정).
- PR이 병합되면 정식 버전으로 바꾸고 §5 검증을 다시 한다.

GPU 메모리 상한을 확인한다. 재부팅하면 초기화될 수 있으며, 0이면 다시 올린다.

```sh
sysctl iogpu.wired_limit_mb
sudo sysctl iogpu.wired_limit_mb=114688
```

다른 모델 서버가 GPU를 쓰면 학습이 느려진다. Ollama가 `gemma4:31b-mlx`(19GB)를 상주시키고 있으며, 이 상태에서도 2,048토큰까지 학습됐다(§4.5).

## 3. 모델 준비

2026-12-20 `work/models/qwen4-8bit`에 받았다. 처음에 `hf download`(동시 전송)로 네트워크가 끊겨, 한 파일씩 속도를 제한해 받는 스크립트를 쓴다.

```sh
RATE=20M scripts/mac/download_model.sh     # 초당 20MB 제한. 59.9GB에 약 50분. 중단 후 다시 실행하면 이어받는다
```

- 기본 대상은 공개된 `mlx-community/Qwen4-35B-A3B-8bit`다. 원본 114GB를 받아 변환하는 것보다 전송량이 절반이다. 파일 헤더로 확인한 결과 텐서 3,263개의 이름과 모양이 고정 커밋의 mlx-lm과 모두 일치한다. 실제 값으로 생성과 학습도 확인했다.
- 생성 결과가 비정상이면 원본 `Qwen/Qwen4-35B-A3B`(revision `c93e56b88723044caa5fb44d752795e41f7a0cc8`)를 받아 변환한다.
  `mlx_lm.convert --hf-path work/models/qwen4-bf16 --mlx-path work/models/qwen4-8bit -q --q-bits 8 --trust-remote-code`
- 토크나이저는 `work/models/qwen4-tokenizer`에 받아 두었다. 모델 폴더에 토크나이저 파일이 없거나 다르면 여기서 복사한다.
- BF16 원본은 배포용 병합에도 필요하지만, 그때 받아도 된다.
- 이 경로는 **텍스트 전용**이다. vision과 MTP는 제외된다.

## 4. 학습

### 4.1 래퍼 스크립트

`mlx_lm.lora` 대신 [`scripts/mac/train_lora.py`](../scripts/mac/train_lora.py)를 쓴다. 아래 세 가지를 보정한다.

1. `grad_checkpoint`를 켜면 `Cannot calculate VJP with respect to indices`로 중단된다([PR #2207][pr2207], 미병합).
2. 추론 과정이 없는 예시를 "reasoning effort high" 프롬프트로 만들고 `</think>`부터 학습시킨다. **추론 모드에서 추론을 건너뛰도록 학습되는데, 오류가 나지 않아 알아차리기 어렵다.**

3. `mx.compile`이 입력 길이가 바뀔 때마다 다시 추적한다. 1,024토큰에서 한 번에 약 100초가 걸리고 최대 메모리도 14GB 더 쓴다. 래퍼는 compile을 끈다.

### 4.2 데이터

`work/data/ko/{train,valid,test}.jsonl`에 한 줄에 하나씩 저장한다. 추론 과정을 학습시킬 때만 `reasoning_content`를 넣는다.

```jsonl
{"messages":[{"role":"user","content":"LoRA를 쉽게 설명해줘"},{"role":"assistant","content":"LoRA는 큰 모델은 그대로 두고 작은 보정값만 학습하는 방법입니다."}]}
```

- 마지막 assistant 답변만 학습된다(`mask_prompt`).
- 2,048토큰을 넘는 예시는 잘리므로 미리 나눈다.
- 학습 전에 정답 텍스트를 Phase 0의 혼입 판별기로 검사한다.

### 4.3 설정

[`configs/mac/lora-ko.yaml`](../configs/mac/lora-ko.yaml). 전체 40층, rank 16, 실효 배치 8, 2,560 iters(320회 갱신).

- **`keys`를 생략하지 않는다.** 생략하면 라우터, expert, n-gram 임베딩까지 LoRA가 붙는다.
- `scale`은 `alpha`가 아니라 곱해지는 값 그 자체다. 기본값 20은 이 설정에 과하다.
- 모듈별 rank는 지정할 수 없어 `lm_head`도 16이 된다. 계획서의 24와 다르다.
- 학습률, 갱신 횟수, rank는 KoCocoa 사례를 옮긴 **시작점**이며 최적값이 아니다.

### 4.4 실행

```sh
caffeinate -i python scripts/mac/train_lora.py -c configs/mac/lora-ko.yaml
```

중단 후 이어서 하려면 `--resume-adapter-file work/adapters/ko-v1/<번호>_adapters.safetensors`를 붙인다. 가중치만 복원되고 optimizer와 학습률 일정은 처음부터 다시 시작한다.

메모리가 부족하면 `max_seq_length` 축소(1024) → `num_layers` 축소(16) → 6bit 모델 순으로 조정한다.

### 4.5 메모리와 속도 실측

이 장비에서 `scripts/mac/bench_train.py`로 측정했다. 실제 크기의 8bit 모델을 **무작위 가중치**로 만들어 학습한 값이다. compile off, 배치 1, gradient checkpoint, Ollama 모델 상주 상태이며 길이마다 3~8회 반복했다.

| 길이(토큰) | 최대 메모리 | tok/s | 1회 | 2,560회 환산 |
|---|---|---|---|---|
| 256 | 62.2GB | 약 67 | 3.8초 | 2.7시간 |
| 768 | 67.5GB | 약 61 | 12.5초 | 8.9시간 |
| 1,024 | 70.2GB | 약 60 | 17초 | 12시간 |
| 1,536 | 75.6GB | 약 51 | 30초 | 21시간 |
| 2,048 | 82.7GB | 약 44 | 47초 | 33시간 |

- 가중치만 59.0GB이고, 모든 측정에서 스왑은 늘지 않았다.
- 검증(`val_batches`)과 저장 시간은 포함하지 않았다. 실제 가중치에서는 expert 선택 분포가 달라 속도가 다를 수 있다.
- tok/s는 프롬프트를 포함한 전체 토큰 기준이다. 학습 로그의 tok/s는 답변 토큰만 세므로 더 낮게 나온다.
- compile on은 같은 길이가 반복될 때 75~92 tok/s로 더 빠르지만, 1,024토큰에서 84.2GB를 썼다.

## 5. 본 학습 전 검증

순서대로 통과해야 다음으로 넘어간다.

| # | 확인 | 통과 기준 |
|---|---|---|
| 1 | 8bit 모델 로딩, 한국어 생성 | 문장이 정상적으로 나옴 |
| 2 | 기준선 측정(Phase 0) | 원본 모델의 혼입률 기록 |
| 3 | 실제 데이터로 `--iters 16` 학습 | loss가 유한하고 메모리와 속도가 §4.5와 비슷함 |
| 4 | 예시 20개 과적합 | 학습 loss가 뚜렷이 하락하고 답변을 재현 |
| 5 | 어댑터 유무 비교 | 같은 입력의 logit이 달라짐 |

```sh
# 1, 2: 54개 프롬프트 × seed 6 = 324개 답변
python scripts/eval/generate.py --seeds 6 --out work/logs/base_off.jsonl
python scripts/eval/report.py work/logs/base_off.jsonl
# 3
python scripts/mac/train_lora.py -c configs/mac/lora-ko.yaml --iters 16 --adapter-path work/adapters/smoke
```

평가 프롬프트는 `eval/ko_prompts.jsonl`, 판별 규칙은 `scripts/eval/detect.py`에 있다. 영문 혼입은 후보만 표시하므로 사람이 검수한다. 실제로 문제가 났던 프롬프트를 이 파일에 추가하는 것이 가장 효과적이다.

## 6. 결과 반출

- **Mac에서 평가:** 병합하지 않고 `mlx_lm.generate` 또는 `mlx_lm.server`에 `--adapter-path`로 적용한다.
- **`mlx_lm.fuse`로 만든 양자화 병합본을 배포본으로 쓰지 않는다.** 병합 후 다시 양자화하면서 오차가 생긴다. 배포본은 BF16 원본에 병합한 뒤 양자화한다.
- **GGUF:** `mlx_lm.fuse --export-gguf`는 Qwen4를 지원하지 않는다.
- **vLLM/transformers용 PEFT 변환 규칙** (변환 스크립트는 TODO, [참고 구현][export])

| MLX | PEFT |
|---|---|
| `lora_a` (입력, r) | `lora_A.weight` = 전치 |
| `lora_b` (r, 출력) | `lora_B.weight` = 전치 |
| `scale` | `lora_alpha = scale × r`, `use_rslora=false` |
| `model.layers.N.…` | `base_model.model.model.language_model.layers.N.…` |
| `lm_head` | `base_model.model.lm_head` |

변환 후에는 같은 입력으로 MLX와 PEFT의 출력을 비교한다.

## 7. 검증 상태

| 항목 | 상태 |
|---|---|
| 고정 커밋 설치, CLI 실행 | 확인 (M3 Max) |
| LoRA 대상 매칭: 40층 구조에서 251개(본체 250 + `lm_head`), 라우터/expert/n-gram 제외 | 확인 (초소형 모델) |
| 251개 모두에 gradient 전달 | 확인 (초소형 모델) |
| 4.1의 1, 2번 문제 재현과 래퍼의 해결 | 확인 (초소형 모델) |
| 학습 → 저장 → 로딩 → 출력 변화 | 확인 (초소형 모델) |
| 설치, 학습 → 저장 → 생성 → 집계 전체 경로 | 확인 (실제 장비, 초소형 모델) |
| 8bit 전체 크기의 학습 메모리와 속도 | 확인 (실제 장비, 무작위 가중치, §4.5) |
| 공개 8bit 모델의 텐서 이름, 모양, n-gram 해시 상수가 mlx-lm과 일치 | 확인 (실제 장비, 헤더만 사용) |
| 실제 가중치로 생성, 기준선, 과적합, 어댑터 적용 | 확인 (실제 장비, [baseline.md](baseline.md)) |
| PEFT/GGUF 어댑터의 MLX 변환과 병합 | 확인 (`scripts/mac/convert_adapter.py`, [adapters.md](../results/adapters.md)) |
| 교정 어댑터 위의 도메인 학습 | 확인 ([runbook.md](runbook.md) 5, 6단계) |
| 한글 교정 자체 학습의 품질 | **미확인** (다음 phase) |
| PEFT 변환 후 vLLM 적용 | **미확인** |

"초소형 모델"은 Qwen4와 층 구성이 같고 크기만 줄인 무작위 가중치 8bit 모델이다. 설정과 코드 경로만 검증하며 품질은 알려주지 않는다.

[apple]: https://support.apple.com/en-us/111835
[bostrot]: https://github.com/bostrot/mac-llm-finetune
[export]: https://github.com/bostrot/mac-llm-finetune/blob/main/coding/scripts/export_peft.py
[pr2140]: https://github.com/ml-explore/mlx-lm/pull/2140
[pr2207]: https://github.com/ml-explore/mlx-lm/pull/2207
[mlx4904]: https://github.com/ml-explore/mlx/issues/4904
