# PEFT 환경: NVIDIA GPU on Linux

> **상태: TODO.** GPU 기종이 정해지면 작성한다. 전체 계획은 [peft-plan.md](peft-plan.md), Mac 환경은 [env-mac-studio.md](env-mac-studio.md).

## 작성할 내용

- [ ] GPU 기종과 확보 방식(임대 또는 보유), 데이터 반출 가능 여부
- [ ] OS, 드라이버, CUDA, Python, 패키지 버전 고정
- [ ] BF16 LoRA 학습: 라우팅 expert와 n-gram 동결, n-gram 테이블은 CPU RAM에 배치
- [ ] 순도 손실과 선호쌍(ORPO 등) 학습 코드
- [ ] Mac에서 만든 데이터와 어댑터 재사용 (변환 규칙은 Mac 문서 §6)
- [ ] BF16 병합, FP8 양자화, 재평가
- [ ] vLLM 서빙과 LoRA 적용 여부 검증

## 확인된 참고 정보

출처와 근거 등급은 계획서 §2.3에 있다.

- 메모리(rank 16, 1,024토큰, expert 포함): BF16 84GB, FP8 57GB
- vLLM은 LoRA 누락 버그가 수정된 2026-12-16 이후 빌드를 쓴다
- `lm_head` LoRA에는 `--enable-lora-embedding-modules`가 필요하다
