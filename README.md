# PEFT for Qwen4

Apple Silicon(MLX)에서 `Qwen4-35B-A3B`의 한글 출력 문제를 LoRA로 교정하고, 도메인 학습, 지속 갱신, 추론 가속까지 실험한 기록과 코드입니다.

## 목적
- 1차 목적은 "한글 출력 이슈 해결": 현재 버전은 한글 출력시, context에 맞지 않는 한자나 영문 출력함
- 2차 목적은 "Domain data training": 특정 도메인의 dataset을 기반으로 답변.
- 3차 목적은 "Continuous customization": 사용 데이터를 기반으로 context 갱신. (realtime, batch processing)

## 요구 사항
- Apple Silicon Mac. 모델 실행에 메모리 약 73GB, 학습에 최대 약 83GB가 필요합니다(M2 Ultra 128GB에서만 확인).
- 디스크 여유 약 65GB, [uv](https://docs.astral.sh/uv/)
- 모델과 어댑터는 이 리포에 들어 있지 않습니다. `steps/01_setup.sh`가 Hugging Face에서 약 60GB를 받습니다. 속도는 `RATE=4M steps/01_setup.sh`처럼 제한합니다.

## 시작하기
- 재현 순서: [docs/runbook.md](docs/runbook.md) (`steps/01_setup.sh` ~ `steps/06_continuous.sh`)
- 결과 요약: [results/README.md](results/README.md)
- 계획과 판정: [docs/peft-plan.md](docs/peft-plan.md)
- 추론 속도 비교(Ollama NVFP4 vs MLX 8bit): [docs/bench-inference.md](docs/bench-inference.md)
- 개선 방안과 적용 결과: [품질](docs/improve-quality.md), [TPS](docs/improve-tps.md)
- 운영 구성과 케이스별 예상 성능, KV cache 동작: [docs/operate-model.md](docs/operate-model.md)
- 한글 교정본 서버 실행(가속 적용, OpenAI 호환): `python scripts/mac/fast_server.py`. 혼자 쓸 때는 `--spec`을 붙이면 더 빠르다. 설명은 [docs/bench-inference.md](docs/bench-inference.md) 5장
- 서버를 백그라운드로 관리: `scripts/mac/server.sh start|stop|load|unload|status|logs`. 설명은 [docs/operate-model.md](docs/operate-model.md) 1장
- CLI 클라이언트(표준 라이브러리만 사용): `python3 scripts/client/chat.py "질문"`, 인자 없이 실행하면 대화 모드. 설명은 [docs/operate-model.md](docs/operate-model.md) 5장

## Structure
- 단계: steps/에 번호순 실행 스크립트가 있습니다. 결과가 있으면 건너뛰므로 중단 후 다시 실행해도 됩니다.
- 도메인: scripts/domain/에 가상 도메인 생성, RAG, 채점, 로그 선별, 배포 게이트, 실시간 반영 시연이 있습니다.
- 학습: scripts/mac/에 학습, 벤치마크, 다운로드, 정리 스크립트가 있고, 설정은 configs/mac/에 있습니다.
- 평가: eval/ko_prompts.jsonl에 프롬프트 54개, scripts/eval/에 답변 생성, 혼입 판별, 집계 스크립트가 있습니다. 영문 혼입은 후보만 표시하므로 사람이 검수해야 합니다.
- 문서: docs/ 아래 환경 문서와 계획서에 실측값을 반영했습니다.

## 디스크 정리

> 모델, 캐시, 가상환경, 어댑터, 생성 결과는 모두 work/(약 65GB, git 제외)에 있습니다. 커밋되는 요약은 results/에 있습니다.

```sh
scripts/mac/clean.sh            # 용량만 표시
scripts/mac/clean.sh --models   # 모델과 캐시만 삭제
scripts/mac/clean.sh --all      # 어댑터와 데이터까지 전부 삭제
```

## 설정

- 모델: `mlx-community/Qwen4-35B-A3B-8bit`(59.9GB), MLX(mlx-lm), Mac Studio M2 Ultra 128GB 한 대.
- 평가: 한국어 프롬프트 54개([eval/ko_prompts.jsonl](eval/ko_prompts.jsonl)), seed 3개, 규칙 기반 혼입 판별. 부작용은 Belebele 한국어·영어, HumanEval로 확인했습니다.
- 1차(한글 출력): 직접 학습하지 않고 공개 교정 어댑터 5종을 비교했습니다. 직접 학습용 설정은 [configs/mac/lora-ko.yaml](configs/mac/lora-ko.yaml)(rank 16, 전체 40층, lr 5e-5)에 있고 다음 phase로 미뤘습니다.
- 2차(도메인): 가상 설비 매뉴얼 60종(평가는 학습에 쓰지 않은 12종). 한글 교정 어댑터 위에 도메인 LoRA를 더 학습했습니다(lr 1e-4, 누적 4, v3는 `lm_head` 고정).
- 3차(지속 갱신): 실시간은 RAG 색인·메모리 갱신, 배치는 사용 로그 선별 → 재학습 → 게이트 → 승격([results/registry.json](results/registry.json)).

## 결과

| 목적 | 결과 |
|---|---|
| 1차. 한글 출력 | `langleak-fix + LPFchan` 조합 채택. 외국 문자 혼입 73.9% → 1.3%(권장 설정), thinking 93.3% → 0%. 한국어·영어 독해와 코드 점수 하락 없음 |
| 2차. 도메인 | 지식은 RAG로 해결(사실 정답 0/72 → 72/72). 명시한 규칙은 상세 프롬프트로 충분. LoRA v3는 문서에 없는 비교 규칙을 23/80 → 62/80으로 올림 |
| 3차. 지속 갱신 | 실시간 반영과 되돌리기 동작. 도메인 LoRA 후보 3개는 모두 게이트에서 거부되어 운영 버전은 한글 교정본 |

세부 수치와 실패 분석은 [results/README.md](results/README.md)에 있습니다.

## 한계

- 혼입·사실·규칙 판정은 모두 규칙 기반 자동 채점이고, 판별 규칙을 결과를 본 뒤 한 번씩 고쳤습니다(모든 모델에 다시 적용).
- 1차 혼입률 1.3%는 목표 1%에 못 미칩니다.
- 도메인과 사용 로그는 가상이고 문항 수가 적습니다(가등급 24문항).
- 8bit 모델, MLX 한 환경에서만 측정했습니다.

## 학습 가능성 측정 (착수 전)

- 학습 가능 여부: 실제 크기의 8bit 모델을 무작위 가중치로 만들어 쟀습니다. 2,048토큰까지 스왑 증가 없이 학습됩니다.

| 길이(토큰) | 최대 메모리 | 2,560회 학습 예상 시간 |
|---|---|---|
| 768 | 67.5GB | 약 9시간 |
| 1,024 | 70.2GB | 약 12시간 |
| 2,048 | 82.7GB | 약 33시간 |

- 학습 속도 문제: MLX의 compile 기능은 입력 길이가 바뀔 때마다 수십 초 이상 다시 준비하고 메모리도 더 씁니다. 학습 스크립트에서 껐습니다.
- 받을 모델: 공개된 8bit 모델(59.9GB)의 텐서 이름과 모양이 설치한 mlx-lm과 모두 맞습니다. 원본 114GB를 받아 변환할 필요가 없어 보입니다.

## 라이선스와 출처

이 리포의 코드와 문서는 [MIT](LICENSE) 라이선스입니다.

모델과 어댑터는 재배포하지 않고 다운로드 스크립트로 원 저장소에서 받습니다. 각각의 라이선스를 따릅니다.

| 대상 | 라이선스 |
|---|---|
| [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), [mlx-community 8bit 변환본](https://huggingface.co/mlx-community/Qwen4-35B-A3B-8bit) | Apache-2.0 |
| 교정 어댑터 [langleak-fix](https://huggingface.co/Baguvics/Qwen4-35B-A3B-langleak-fix-LoRA), [LPFchan](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA), [KoCocoa](https://huggingface.co/darkdarkcocoa/Qwen4-35B-A3B-KoCocoa-rsLoRA) | Apache-2.0 |
| [mlx-lm](https://github.com/ml-explore/mlx-lm) | MIT |
| 평가 데이터 [Belebele](https://huggingface.co/datasets/facebook/belebele) / [HumanEval](https://github.com/openai/human-eval) | CC-BY-SA-4.0 / MIT |
