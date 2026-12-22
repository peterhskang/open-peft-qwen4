# 추론 성능 간단 비교: Ollama NVFP4(DFlash2) vs MLX 8bit

측정일 2026-12-21, Mac Studio(M2 Ultra, 메모리 128GB). 다른 모델이 올라가 있지 않은 상태에서 한 번에 하나씩 측정했다.

> 이 문서는 2026-12-21 기준 기록이다. 이후 FP16, BF16에 1회 양자화한 병합본, MTP 추측 디코딩, 한자 뒤섞임 억제를 더했다. 현재 운영 구성과 예상 성능은 [operate-model.md](operate-model.md), 개선 내용은 [improve-tps.md](improve-tps.md)와 [improve-quality.md](improve-quality.md)에 있다.

- **A** `qwen4:35b-a3b-dflash2-nvfp4`: Ollama 서비스 모델
- **B** `mlx-community/Qwen4-35B-A3B-8bit`: 이 repo의 실험 모델(`work/models/qwen4-8bit`)
- 4장에서 B에 한글 교정본 LoRA를 붙이거나 합쳐서 다시 측정했다.
- 참고 **A0** `qwen4:35b-a3b-nvfp4`: A에서 draft 모델만 뺀 버전. DFlash2의 효과를 보려고 함께 측정했다.

## 1. 모델 정보

| | A. Ollama dflash2-nvfp4 | A0. Ollama nvfp4 | B. MLX 8bit |
|---|---|---|---|
| 실행 환경 | Ollama 0.40.25 (`runner: mlx`) | 같음 | mlx 0.33.0, mlx-lm 0.32.3.dev33 |
| 양자화 | NVFP4 (4bit) | NVFP4 (4bit) | 8bit affine, group 64 |
| 디스크 크기 | 36.7GB (manifest 합계) | 35GB (`ollama list`) | 59.9GB (safetensors 합계) |
| 추론 시 메모리 | 25.8 → 27.0GB (`ollama ps`, ctx 8192) | 24.5 → 25.9GB | 최대 59.2~61.0GB (`mx.get_peak_memory`) |
| 디코딩 방식 | DFlash2 draft를 쓰는 speculative decoding | 일반 디코딩 | 일반 디코딩 |
| 콜드 로딩 | 4.8초 | 4.8초 | 10.6초 |

- 구조는 모두 같다: `qwen4_moe` 40층, hidden 2048, expert 256개 중 8개 사용, vocab 248,320, 최대 context 1M. Ollama가 표시하는 전체 파라미터 수는 57.2B다.
- A의 디스크 크기에는 vision 가중치와 DFlash2 draft 모델이 들어 있다. 추론 시 메모리가 디스크 크기보다 작은 것은 텍스트만 처리할 때 vision 가중치를 올리지 않기 때문으로 보인다(확인하지 않음).
- B가 쓰는 메모리는 A의 약 2.3배다. 같은 장비에서 B와 다른 대형 모델을 함께 올리기는 어렵다.

## 2. 측정 방법

스크립트: [`scripts/mac/bench_infer.py`](../scripts/mac/bench_infer.py). 원본 결과(답변 포함): [`results/bench/`](../results/bench/)

```sh
source scripts/mac/env.sh
python scripts/mac/bench_infer.py --backend ollama --out work/bench/ollama.json
python scripts/mac/bench_infer.py --backend mlx --out work/bench/mlx.json
python scripts/mac/bench_infer.py --backend ollama --ollama-model qwen4:35b-a3b-nvfp4 --out work/bench/ollama-nvfp4.json
```

- 프롬프트는 두 가지다. **short**는 한국어 질문 1개(50토큰)이고, **long**은 설비 규정 24개 조항을 요약하라는 요청(1,802토큰)이다.
- 공통 조건: thinking off, greedy(temperature 0), 512토큰 생성, 배치 1, 스트리밍. 세 모델 모두 512토큰을 끝까지 생성했다.
- 프롬프트마다 워밍업 1회 뒤 3회 측정했고, 표에는 중앙값을 적었다. 반복 간 차이는 ±3% 이내였다.
- Ollama는 API가 돌려주는 `prompt_eval_*`와 `eval_*` 값으로 계산했다. 프롬프트 캐시에 걸리지 않도록 실행마다 `[요청 n]`을 앞에 붙였다. B는 `mlx_lm.stream_generate`가 보고하는 값을 썼다.
- TTFT(첫 토큰까지 걸린 시간)와 전체 시간은 클라이언트가 잰 wall-clock 시간이다.
- Ollama 모델은 측정이 끝나면 내렸다(`keep_alive: 0`). B는 별도 프로세스에서 실행했다.

## 3. 결과

| 프롬프트 | 지표 | A. dflash2-nvfp4 | A0. nvfp4 | B. MLX 8bit |
|---|---|---|---|---|
| short (50토큰) | **생성 tok/s** | 54.6 | **76.1** | 47.9 |
| | TTFT | 0.12초 | 0.10초 | 0.14초 |
| | 512토큰 전체 시간 | 9.5초 | 6.8초 | 10.8초 |
| long (1,802토큰) | **생성 tok/s** | 59.6 | **72.2** | 46.1 |
| | 프롬프트 처리 tok/s | 1,378 | 1,317 | 1,310 |
| | TTFT | 1.38초 | 1.41초 | 1.38초 |
| | 512토큰 전체 시간 | 9.9초 | 8.5초 | 12.5초 |

short 프롬프트의 처리 속도(A 759, A0 724, B 349 tok/s)는 50토큰에 고정 비용이 섞인 값이라 비교에서 뺐다.

## 4. 교정본(LoRA) 적용 시 MLX 8bit 속도

3장의 B는 어댑터 없는 원본이다. 이 repo의 운영 버전인 한글 교정본 `langleak_lpfchan`(`langleak-fix + LPFchan`, rank 37, attention·linear attention·`lm_head`, 382개 텐서, 94MB)을 두 가지 방식으로 적용해 같은 조건으로 측정했다. 원본도 같은 시간대에 한 번 더 측정했다(B', `mlx-base2.json`).

```sh
python scripts/mac/bench_infer.py --backend mlx --adapter-path work/adapters/langleak_lpfchan --out work/bench/mlx-lora.json
python -m mlx_lm fuse --model work/models/qwen4-8bit --adapter-path work/adapters/langleak_lpfchan \
  --save-path work/models/qwen4-8bit-langleak_lpfchan     # 41초, 디스크 55GB
python scripts/mac/bench_infer.py --backend mlx --mlx-model work/models/qwen4-8bit-langleak_lpfchan --out work/bench/mlx-fused.json
```

| 프롬프트 | 지표 | B'. 원본(재측정) | B-L. 어댑터 적용 | B-F. 합친 모델 |
|---|---|---|---|---|
| short | **생성 tok/s** | 48.8 | 38.4 (-21%) | 48.2 |
| | TTFT | 0.14초 | 0.17초 | 0.14초 |
| | 512토큰 전체 시간 | 10.6초 | 13.5초 | 10.8초 |
| long | **생성 tok/s** | 46.2 | 35.9 (-22%) | 46.2 |
| | 프롬프트 처리 tok/s | 1,311 | 1,118 (-15%) | 1,316 |
| | TTFT | 1.38초 | 1.61초 | 1.37초 |
| | 512토큰 전체 시간 | 12.5초 | 15.9초 | 12.5초 |
| | 최대 메모리 | 61.0GB | 61.1GB | 61.0GB |
| | 로딩 | 10.4초 | 6.3초 | 9.9초 |

- **어댑터를 붙인 채로 쓰면 생성이 약 22% 느려진다.** 토큰마다 40층 전체와 `lm_head`에서 LoRA 행렬 곱셈이 더 일어나기 때문이다. 메모리는 거의 늘지 않는다.
- **합친 모델은 원본과 속도가 같다.** 속도만 보면 합친 모델이 낫다(혼입은 아래 평가 참고). 다만 디스크를 55GB 더 쓴다.
- B'는 3장의 B와 1~2% 안에서 일치해 재현됐다. 로딩 시간은 파일 캐시 상태에 따라 달라지므로 비교하지 않는다.
- 이렇게 보면 Ollama A0(72~76 tok/s)는 교정본 B-L보다 약 2배, B-F보다 약 1.6배 빠르다. 다만 Ollama 모델에는 교정이 적용되어 있지 않다.

### 합친 모델의 혼입 평가

8bit 모델에 합칠 때 `mlx_lm fuse`는 가중치를 풀어 LoRA를 더한 뒤 다시 8bit로 양자화한다. 이 재양자화 오차 때문에 greedy에서도 B-L과 B-F의 답변이 첫 단락 이후부터 달라졌다. 그래서 교정 효과가 유지되는지 [adapters.md](../results/adapters.md)와 같은 평가를 B-F(`langleak_lpfchan_fused`)로 다시 했다. 프롬프트 54개, seed 3개, temp 0.7, top_p 0.8, 600토큰, 배치 16이다. thinking on 평가는 하지 않았다.

```sh
M=work/models/qwen4-8bit-langleak_lpfchan; N=langleak_lpfchan_fused
python scripts/eval/generate.py --batch 16 --model $M --presence 0 --seeds 3 --out work/eval/${N}_p0.jsonl
python scripts/eval/generate.py --batch 16 --model $M --presence 1.5 --seeds 3 --out work/eval/${N}_p15.jsonl
python scripts/eval/generate.py --batch 16 --model $M --prompts eval/legit_prompts.jsonl --temp 0 --presence 0 --max-tokens 300 --out work/eval/${N}_legit.jsonl
python scripts/eval/capability.py --model $M --out work/eval/${N}_cap.json
python scripts/eval/summarize.py base kococoa langleak lpfchan langleak_lpfchan langleak_head $N
```

전체 약 18분 걸렸다.

| 조건 | 지표 | B-L. 어댑터 적용 | B-F. 합친 모델 | 차이 (B-F − B-L, 95% 구간) |
|---|---|---|---|---|
| presence 0 | 외국 문자 혼입 | 4/153 (2.6%) | 4/153 (2.6%) | +0.0%p [-3.9, +3.3] |
| | 영문 후보 | 5/153 (3.3%) | 2/153 (1.3%) | -2.0%p [-4.6, +0.7] |
| presence 1.5 (권장) | 외국 문자 혼입 | 2/153 (1.3%) | 6/153 (3.9%) | +2.6%p [+0.0, +6.5] |
| | 영문 후보 | 11/153 (7.2%) | 5/153 (3.3%) | -3.9%p [-9.2, +0.7] |
| 부작용 | Belebele 한국어 | 267/300 (89.0%) | 269/300 (89.7%) | |
| | Belebele 영어 | 285/300 (95.0%) | 286/300 (95.3%) | |
| | HumanEval | 152/164 (92.7%) | 148/164 (90.2%) | |
| | 정당한 외국어 출력 | 11/12 | 12/12 | |

- **교정 효과는 대체로 유지된다.** 원본(68.0%, 73.9%)과 비교하면 두 방식 모두 혼입이 65~73%p 줄었고, presence 0에서는 B-L과 B-F의 차이가 없다.
- **권장 설정(presence 1.5)에서는 B-F의 외국 문자가 2건에서 6건으로 늘었다.** 구간의 아래 끝이 0이라 경계선이다. 6건은 모두 `knowledge` 문항에서 나왔다. 문맥을 확인하니 5건은 `열반(涅槃, Nirvāṇa)`, `방어(防衛)`, 한시 원문(`空山新雨後`), 한의학 구절(`氣統血`) 같은 병기나 인용이고, 1건은 `장선지(張萱선지)`, `주방간(周방간)`처럼 한자와 한글이 뒤섞인 실제 오류다. B-L의 2건은 모두 `열반(涅槃, Nirvāṇa)` 형태의 병기였다. 반대로 영문 후보는 B-F가 더 적다.
- HumanEval 4문항 차이(-2.4%p)는 원본(147)과 어댑터(152) 사이 범위 안에 있다. 반복 측정을 하지 않아 의미 있는 하락인지는 알 수 없다.
- 배치 16으로 생성할 때의 처리량도 B-F가 높았다. 평가 로그 기준으로 B-L은 224~234 tok/s(최대 메모리 71.5~72.6GB), B-F는 264~271 tok/s(61.9GB)였다. 배치를 키우면 어댑터 계산이 차지하는 메모리도 늘어난다.
- 결론(가속 적용 전 기준): **운영에서 속도와 메모리를 우선하면 B-F를 쓸 수 있다.** 다만 권장 설정의 혼입률이 1.3%에서 3.9%로 올라 목표(1% 이하)에서 더 멀어진다. 혼입을 가장 낮게 유지해야 하면 B-L을 쓴다.

## 5. MLX 8bit 디코딩 가속 (`fast_qwen4`)

목표는 8bit 모델의 생성 속도를 A0(Ollama nvfp4) 이상으로 올리는 것이다. [`scripts/mac/fast_qwen4.py`](../scripts/mac/fast_qwen4.py)로 달성했다. 파일을 다시 만들거나 가중치를 바꾸지 않는다. 3장, 4장과 같은 스크립트, 조건으로 쟀다. 3장과 마찬가지로 Ollama에 다른 모델이 올라가 있지 않은 상태였다. A0는 다시 재지 않고 3장 값을 썼다.

| 생성 tok/s | short | long | 가중치 |
|---|---|---|---|
| B'. 원본 8bit | 48.8 | 46.2 | 8bit |
| 환경변수 2개만 적용 | 61.8 | 58.8 | 8bit |
| **`--fast`** | **76.9** | **72.6** | 8bit |
| **`--fast`, 교정본을 합친 모델(B-F)** | **76.6** | **72.5** | 8bit |
| B-L. 교정본 LoRA를 붙인 상태 | 38.4 | 35.9 | 8bit + LoRA |
| **`--fast`, LoRA를 붙인 상태** | **69.6** | **66.1** | 8bit + LoRA |
| `--fast --expert-bits 4` | 79.5 | 75.0 | expert만 4bit |
| 목표 A0. Ollama nvfp4 | 76.1 | 72.2 | 4bit/8bit 혼합 |

프롬프트 처리(1,329 tok/s)와 TTFT(1.36초)는 원본과 같다. A0와의 차이는 약 1%로 측정 편차 안이므로 "동급"으로 본다.

```sh
python scripts/mac/bench_infer.py --backend mlx --fast --out work/bench/mlx-fast.json
python scripts/mac/check_fast.py work/models/qwen4-8bit        # 수치 검증. 긴 문맥은 뒤에 long
```

**느렸던 원인은 비트 수가 아니라 GPU 명령 처리 비용이었다.**

- MLX는 참조한 버퍼 크기가 한도를 넘으면 명령 버퍼를 끊는다. expert 텐서가 층마다 수백 MB라 너무 자주 끊겼다. `MLX_MAX_MB_PER_BUFFER=100000`, `MLX_MAX_OPS_PER_BUFFER=100`만으로 약 27% 빨라진다. 코드를 바꾸지 않는 `mlx_lm.server` 등에도 쓸 수 있다(서버에서는 재지 않음).
- 나머지는 작은 연산을 합쳐서 얻었다: 층 구간별 `mx.compile`, 같은 입력을 쓰는 행렬곱 합치기, 라우터 top-k와 정규화용 Metal 커널, 토큰 1개용 conv.
- expert를 4bit로 낮춰도 3%만 더 빨라진다. 메모리는 약 16GB 줄지만 품질을 재평가해야 하므로 속도 목적으로는 권하지 않는다.

**출력 검증:** 계산 순서가 달라져 greedy 출력이 글자까지 같지는 않다. 같은 토큰열 200개에서 원본과 비교했다. 기준 잡음은 원래 코드끼리 디코딩 경로와 전체 입력 경로를 비교한 값이다.

| 문맥 | 원본 vs fast: 평균 KL, 1순위 일치 | 기준 잡음: 평균 KL, 1순위 일치 |
|---|---|---|
| 짧은 문맥, 원본 8bit | 0.024, 98.0% | 0.028, 97.5% |
| 3,238토큰, 합친 모델 | 0.0043, 98.5% | 0.0029, 99.0% |

**한글 혼입 재평가:** 합친 모델(B-F)을 권장 설정(presence 1.5, 54문항 × seed 3, 600토큰)으로 다시 평가했다. 가속은 `generate.py --fast`로 하나씩 생성했고, 기존 B-F는 배치 16이었다. 평균 생성 속도는 71 tok/s였다.

| 지표 | B-F 원래 경로 | B-F `--fast` | 차이 (95% 구간) |
|---|---|---|---|
| 외국 문자 혼입 | 6/153 (3.9%) | 7/153 (4.6%) | +0.7%p [-2.6, +3.9] |
| 영문 후보 | 5/153 (3.3%) | 8/153 (5.2%) | +2.0%p [-2.6, +7.2] |
| 정당한 외국어 출력 | 12/12 | 12/12 | |

- **가속 때문에 혼입이 늘었다는 증거는 없다.** 다만 구간이 넓어 몇 %p 이내의 차이는 배제하지 못한다.
- 이번 7건에는 `위기(衛기)` 3건, `사고(死고)` 1건처럼 한자와 한글이 섞인 실제 오류가 많았다. 원인을 가리려고 혼입이 나온 답변 15개(4,277토큰)를 두 경로에 똑같이 넣었다. 평균 KL은 0.020으로 기준 잡음 0.020과 같았다. `衛` 뒤에 `기`가 나올 확률도 원래 경로 0.03 / 0.59 / 0.15, 가속 0.02 / 0.59 / 0.38로, 원래 경로에서도 나올 수 있는 오류다. 기존 B-F 답변에도 `위기(衛기)`가 있다.
- 따라서 이 오류는 가속이 아니라 합친 모델 자체의 문제로 본다. 어댑터를 붙인 B-L의 같은 문항에서는 `위기(衛氣)`로 바르게 나왔다.

**LoRA를 붙인 채 가속하기:** `load(..., adapter_path=...)` 뒤에 `apply`하면 된다. `W x + B(A x)`를 `[W | B] [x, A x]` 행렬곱 하나로 계산해 추가 연산을 줄인다. 합친 모델과 달리 본체 가중치 W는 재양자화하지 않고, LoRA의 B만 8bit로 양자화한다.

| 문맥 | LoRA 원래 경로 vs fast: 평균 KL, 1순위 일치 | 기준 잡음: 평균 KL, 1순위 일치 |
|---|---|---|
| 짧은 문맥 | 0.009, 99.0% | 0.012, 97.0% |
| 3,238토큰 | 0.0027, 98.5% | 0.0039, 98.0% |

같은 측정에서 속도는 짧은 문맥 48.4 → 70.2, 3,238토큰 40.1 → 53.1 tok/s였다. 비교 대상인 원래 경로에도 환경변수는 적용했다.

같은 조건(presence 1.5, 54문항 × seed 3)의 혼입 평가:

| 지표 | B-L 원래 경로 | B-L `--fast` | 차이 (95% 구간) | 참고: B-F `--fast` |
|---|---|---|---|---|
| 외국 문자 혼입 | 2/153 (1.3%) | 4/153 (2.6%) | +1.3%p [+0.0, +3.3] | 7/153 (4.6%) |
| 영문 후보 | 11/153 (7.2%) | 2/153 (1.3%) | -5.9%p [-11.1, -1.3] | 8/153 (5.2%) |
| 정당한 외국어 출력 | 11/12 | 12/12 | | 12/12 |

- 4건 중 2건은 원래 경로에서도 나온 `열반(涅槃, …)` 병기이고, 1건은 `방어(防衛)`, 1건은 `通勤 시간`이다. 한글이어야 할 자리에 한자가 나온 것은 `通勤` 1건이다. B-F에서 보인 `衛기` 같은 한자·한글 뒤섞임은 없었다.
- 건수가 적어 2건과 4건의 차이가 우연인지는 확정할 수 없다. 원래 경로는 배치 16, 가속은 하나씩 생성했다는 차이도 있다.
- 평가 중 평균 생성 속도는 64 tok/s였다.
- 이 시점의 결론은 LoRA를 붙인 가속이었다. 합친 모델보다 약 9% 느리지만 본체 가중치를 다시 양자화하지 않기 때문이다. 이후 BF16 원본에 한 번만 양자화한 병합본(1.9GB 덧씌우기 파일)이 LoRA 방식과 품질이 같고 더 빨라 운영 기본값이 됐다([improve-tps.md](improve-tps.md) 2.2절).

**제약**

- 빠른 경로는 활성 요청이 1개일 때의 디코딩에만 적용된다. 배치 생성과 프롬프트 처리는 원래 경로를 쓴다.
- LoRA를 붙이면 메모리를 더 쓴다. 상주 61.8GB(LoRA 없이 59.6GB)이고, 시작할 때 최대 75.5GB까지 올라간다.
- 문맥이 2,048토큰을 넘으면 sparse attention이 켜져 느려진다. 3,238토큰에서 49.2 → 57.9 tok/s였다. 같은 길이의 A0는 재지 않았다.
- 빠른 경로로 독해(Belebele), HumanEval, presence 0 혼입은 다시 평가하지 않았다.
- 고정한 mlx-lm 커밋의 내부 구조에 의존하므로 버전을 바꾸면 `check_fast.py`를 다시 실행한다.

### 서버로 쓰기 (`fast_server.py`)

[`scripts/mac/fast_server.py`](../scripts/mac/fast_server.py)는 `mlx_lm.server`에 가속과 한글 교정 LoRA를 적용한 OpenAI 호환 서버다.

```sh
source scripts/mac/env.sh
python scripts/mac/fast_server.py --port 8080     # 127.0.0.1에만 열린다
python scripts/mac/check_batch.py                 # 서버용 배치 캐시에서의 수치 검증
```

서버 API로 300토큰을 생성해 쟀다. 기본 서버에도 같은 LoRA와 샘플링 설정을 썼다. 동시 요청 수치는 1회 측정이다.

아래 표는 2026-12-21 구성(LoRA, BF16)의 측정이다. 현재 서버의 기본값, 옵션, 예상 성능은 [operate-model.md](operate-model.md)에 있다.

| 동시 요청 | 기본 `mlx_lm.server` | `fast_server.py` |
|---|---|---|
| 1개 | 37~38 tok/s | **66 tok/s** |
| 2개 (합계) | 57 tok/s | 71 tok/s |
| 4개 (합계) | 91 tok/s | 113 tok/s |

- 활성 요청이 1개면 빠른 경로를, 겹치면 원래 배치 경로를 자동으로 쓴다. 배치 경로의 향상은 환경변수와 gate·up 합치기에서 나온다.
- 요청에 값이 없으면 혼입 평가에 쓴 권장 설정(thinking off, temp 0.7, top_p 0.8, top_k 20, presence 1.5)을 쓴다. `mlx_lm.server`는 presence를 최근 20토큰에만 적용하는 것이 기본이라 평가 조건과 다르다. 이 서버는 답변 전체에 적용한다.
- 요청의 `model`, `adapters` 값은 무시한다. 인증이 없으므로 외부에 직접 열지 않는다.
- 배치 캐시에서도 원래 경로와의 차이는 기준 잡음과 비슷했다(평균 KL: 단독 0.013 vs 0.015, 왼쪽 패딩이 남은 짧은 문맥 0.021 vs 0.017, 2,359토큰 0.0016 vs 0.0055).

## 6. 해석

- **생성 속도는 A가 B보다 14~29% 빠르다**(54.6 vs 47.9, 59.6 vs 46.1 tok/s). 4bit라 읽을 가중치가 8bit의 절반인데도 차이가 크지 않다. 활성 파라미터가 약 3B인 MoE라 가중치를 읽는 시간보다 다른 비용이 더 크다(5장에서 확인, `--fast`로 해소).
- **프롬프트 처리와 TTFT는 셋이 거의 같다**(1,800토큰에 약 1.4초).
- **이 조건에서는 DFlash2가 오히려 느렸다.** draft 없는 A0가 A보다 21~40% 빨랐다. Ollama 로그의 `speculative decode stats`를 보면 이번 측정의 draft 수락률은 short 0.22~0.26, long 0.32~0.35로 낮았다. draft를 만들고 검증하는 비용이 이득보다 컸다. 같은 날 로그에 남은 다른 작업에서는 수락률이 0.53~0.73이었으므로, 결과는 언어와 작업 종류에 따라 달라질 수 있다. 한국어 서술형 답변에서는 A0가 낫다.
- B의 장점은 속도가 아니다. 이 repo의 LoRA 학습과 어댑터 적용(`langleak-fix + LPFchan`)을 바로 쓸 수 있다는 점이다. 교정본을 붙였을 때의 속도는 4장에 있다. 교정본을 합친 모델의 혼입 평가도 4장에 있다. 원본 B의 short 답변에는 `occasional하게`가 섞였는데, 이는 [baseline.md](baseline.md)의 원본 모델 결함과 같은 증상이다.

## 7. 한계

- 프롬프트 2개, 반복 3회만 쓴 간단 측정이다. 동시 요청, 긴 context(8K 이상), 배치 처리는 재지 않았다.
- Ollama 모델(4bit)의 정확도와 한글 품질은 평가하지 않았다. 4bit와 8bit의 품질 차이는 알 수 없다.
- 교정본은 `langleak_lpfchan`만 측정했다. 도메인 LoRA를 그 위에 더 붙이면 더 느려질 수 있다.
- A를 같은 프롬프트로 다시 측정한 [`ollama-rerun.json`](../results/bench/ollama-rerun.json)에서는 모델을 내렸다 올렸는데도 프롬프트 캐시에 걸렸다(long 프롬프트 처리 68,504 tok/s). 그래서 프롬프트 처리 수치는 무효로 보고, 생성 속도(55.8, 57.5 tok/s)가 재현되는지만 확인했다.
- B의 콜드 로딩 시간은 OS 파일 캐시 상태에 따라 달라진다. 이번 측정 전 파일 캐시가 비어 있었는지는 확인하지 않았다.
