# 운영 구성: `fast_server.py`

작성일 2026-12-22. Mac Studio(M2 Ultra 128GB)에서 [`scripts/mac/fast_server.py`](../scripts/mac/fast_server.py)를 실행했을 때 실제로 적용되는 구성과, 케이스별 예상 속도와 품질을 정리한다. 측정 방법과 근거는 [improve-tps.md](improve-tps.md), [improve-quality.md](improve-quality.md)에 있다.

## 1. 기본 실행 시 적용되는 것

| 항목 | 기본값 | 바꾸는 옵션 |
|---|---|---|
| 가중치 | 8bit + 교정 LoRA 병합 파일 `work/models/qwen4-8bit-fix.safetensors`(BF16에 합친 뒤 1회 양자화, 1.9GB). 파일이 없으면 LoRA를 붙인다 | `--overlay FILE`, `--adapter-path DIR` |
| 정밀도 | FP16 (메모리에서만 변환) | 없음 |
| 가속 | `fast_qwen4` (단독 요청은 빠른 경로, 겹치면 배치 경로) | 없음 |
| 한자 뒤섞임 억제 | 켜짐 ([han_guard.py](../scripts/mac/han_guard.py)) | `--no-guard` |
| MTP 추측 디코딩 | 꺼짐 | `--spec` |
| 샘플링 | thinking off, temp 0.7, top_p 0.8, top_k 20, presence 1.5(답변 전체) | 요청 본문 값이 우선 |
| 안전 문구 삽입 | 서버에는 없음. RAG 코드(`rag.with_safety`)에만 있음 | - |

### 백그라운드 실행 (`server.sh`)

서버를 돌리는 기기에서 [`scripts/mac/server.sh`](../scripts/mac/server.sh)를 실행한다. ssh를 끊어도 서버는 계속 실행되지만, 재부팅하면 다시 시작해야 한다.

```bash
scripts/mac/server.sh start --spec    # 옵션은 fast_server.py에 그대로 넘긴다. 모델이 올라올 때까지 기다린다
scripts/mac/server.sh unload          # 서버는 두고 모델만 내린다
scripts/mac/server.sh load
scripts/mac/server.sh status
scripts/mac/server.sh logs            # work/logs/server.log 이어 보기
scripts/mac/server.sh stop
```

- `unload`는 받아 둔 요청을 끝낸 뒤 모델과 프롬프트 캐시를 비운다. MLX 메모리가 59GB에서 1GB 미만으로 줄고, 다시 올리는 데 약 10초 걸린다(2026-12-22 실측).
- **내려간 상태에서 생성 요청이 오면 자동으로 다시 올린다.** 메모리를 확실히 비워 두려면 `stop`을 쓴다. `start --no-load`는 모델 없이 시작한다.
- `stop`은 단독, `--spec` 요청은 끝까지 처리하고(최대 60초), 배치로 처리 중인 요청은 중간에 끊는다.
- `/admin/status`, `/admin/load`, `/admin/unload`는 서버와 같은 기기에서만 받는다(ssh 터널 포함).

요청마다 로그에 시작과 완료가 한 줄씩 남는다. `grep 요청 work/logs/server.log`로 골라 본다. 질문과 답변 내용은 남기지 않지만, JSON 형식이 잘못된 요청은 mlx_lm이 본문을 오류 로그에 남긴다.

```
요청 완료 id=68d8a303 status=ok mode=spec finish=length prompt=31 cached=0 tokens=60 wait=9.65s ttft=10.02s total=10.79s tps=76.0
```

| 항목 | 뜻 |
|---|---|
| `status` | `ok`, `disconnected`(클라이언트가 끊음), `error` |
| `mode` | `batch`(기본), `spec`(추측 디코딩), `single`(seed 지정 등 배치로 묶지 못한 요청) |
| `prompt`, `cached`, `tokens` | 프롬프트 토큰, 그중 캐시에서 재사용한 토큰, 생성 토큰 |
| `wait`, `ttft`, `total` | 처리를 시작하기까지(앞선 요청, 모델 load 포함), 첫 토큰까지, 전체 시간. 모두 요청을 받은 때부터 잰다 |
| `tps` | 첫 토큰 이후의 생성 속도 |

### 직접(포그라운드) 실행

```bash
source scripts/mac/env.sh
python scripts/mac/fast_server.py              # 기본: 여러 사용자가 겹쳐 쓸 때
python scripts/mac/fast_server.py --spec       # 혼자 쓸 때 가장 빠름
```

## 2. 케이스별 예상 성능

생성 속도는 요청 1개, 운영 샘플링 설정, 200토큰 기준이다. 품질은 한국어 254문항 × seed 2개(답변 502개) 기준이다.

| 구성 | 생성 tok/s | 실제 뒤섞임 | 영문 후보 | 독해 한/영, HumanEval |
|---|---|---|---|---|
| **기본** | **약 75** | **0건** | 4.4% | 89.3 / 94.0 / 91.5%¹ |
| **`--spec`** | **한국어 77~84, 코드 99, 영어 103, RAG 128** | 0건(131개 중) | 4.6% | 기본과 같음² |
| `--no-guard` | 약 75 | 1.8% | 5.6% | 89.3 / 94.0 / 91.5% |
| 병합 파일 없음(LoRA) | 약 68, `--spec` 시 69~81 | 미측정(guard 없이 2.2%) | 6.2%(guard 없음) | 89.0 / 94.3 / 90.2% |
| 참고: 이전 운영(LoRA, BF16) | 약 66 | 2.4% | 6.4% | 89.0 / 95.0 / 92.7% |

¹ guard를 켜고 잰 독해, 코드 점수는 없다. 코드 문제는 영어라 guard가 적용되지 않지만 한국어 독해는 확인하지 않았다.
² 추측은 본체가 고른 토큰과 같을 때만 받아들이므로 출력 분포가 바뀌지 않는다.

- **실제 뒤섞임:** 한자와 한글이 한 단어에 붙은 것(`莊자`, `衛기`)과 본문에 홀로 나온 외국 문자. 정상 병기와 한자 표는 세지 않는다. 기존 지표(외국 문자 전부)로는 기본 구성이 5.8%다. 이 기준은 결과를 보고 정했으므로 새 문항으로 다시 확인해야 한다.
- guard를 켠 조건에서 잡힌 것은 모두 600토큰 제한으로 괄호가 닫히기 전에 끊긴 정상 병기였다. 0건이어도 95% 신뢰 상한은 약 1.2%다.
- 사용자가 한자, 번역, 외국어를 요청하면 guard가 꺼진다. 정당한 외국어 출력 12/12가 유지됐다.
- 프롬프트 처리 속도는 FP16으로 3K~8K토큰에서 약 1,800 tok/s다(LoRA 구성에서 측정).

## 3. 동시 요청

| 구성 | 동작 | 처리량 |
|---|---|---|
| 기본 | 겹치면 mlx-lm 배치 경로로 함께 생성 | 16개 동시 합계 약 310 tok/s(병합본, guard 없음)³ |
| `--spec` | 겹친 요청을 하나씩 차례로 처리 | 합계가 요청 1개와 같음 |

³ 배치 경로에서 guard의 비용은 compile 적용 뒤 다시 재지 않았다. compile 전에는 310 → 242 tok/s였다.

## 4. KV cache 동작

### 모델 안의 캐시

40개 층 중 10개만 일반 attention이고 나머지 30개는 linear attention(GatedDeltaNet)이다.

| 층 | 캐시 | 크기 |
|---|---|---|
| full attention 10개 | KV cache와 indexer key cache (`CacheList(KVCache, KVCache)`) | 토큰마다 커짐 |
| linear attention 30개 | conv 상태와 recurrent 상태 (`ArraysCache`) | 문맥 길이와 무관하게 고정 |
| PLE 층(1번) | 위에 더해 conv 상태와 n-gram 문맥 | 고정 |

FP16 실측:

| 문맥 | 전체 | 고정 상태 | attention KV |
|---|---|---|---|
| 1토큰 | 71 MB | 64.5 MB | 7 MB |
| 8,000토큰 | 274 MB | 64.5 MB | 210 MB |
| 32,000토큰 | 884 MB | 64.5 MB | 819 MB |

**요청 하나당 고정 약 65MB에 토큰당 약 25.6KB**가 든다. 일반 모델보다 작은 것은 KV를 쓰는 층이 10개뿐이기 때문이다. full attention은 QSA라 생성 중에는 indexer가 고른 key만 읽는다.

### 서버의 프롬프트 캐시

서버는 요청이 끝나면 그 캐시를 토큰열과 함께 저장하고(LRU, 기본 10개), 다음 요청에서 앞부분이 같은 캐시를 찾아 남은 토큰만 처리한다.

- **잘라낼 수 없다.** linear attention 상태는 토큰을 되돌릴 수 없어, 저장된 캐시가 새 프롬프트의 **정확히 앞부분**일 때만 쓴다. 더 긴 캐시를 잘라 쓰는 일반 모델의 방식은 쓰지 않는다.
- 그래서 대화 중간 지점의 캐시를 따로 저장한다. 시스템 프롬프트 끝, 질문 끝(답변 시작 직전), 답변 끝이다.
- `--spec`도 같은 지점에 저장한다(2026-12-22 수정. 그 전에는 답변 끝만 저장해 새 질문에서 시스템 프롬프트를 재사용하지 못했다).

시스템 프롬프트 3,200토큰, 150토큰 답변으로 잰 결과(두 모드 같음):

| 요청 | 재사용 토큰 | 응답 시간 |
|---|---|---|
| 첫 질문 | 0 / 3,219 | 14.7초(첫 실행 준비 포함) |
| 같은 대화를 이어서 | 3,276 / 3,292 | 2.3초 |
| 같은 시스템 프롬프트, 새 질문 | 3,204 / 3,217 | 2.3초 |
| 같은 질문을 다시 | 3,217 / 3,219 | 0.9초 |

**운영 원칙:**

- 바뀌지 않는 내용(지침, 고정 문서)은 시스템 프롬프트 앞쪽에 둔다. 날짜나 사용자 이름처럼 바뀌는 값을 앞에 넣으면 그 뒤를 모두 다시 처리한다.
- RAG 문서는 질문마다 달라지므로 사용자 메시지에 넣는다. 시스템 프롬프트는 재사용되고 문서와 질문만 처리된다.
- 대화를 이어갈 때는 이전 답변을 그대로 보낸다. 내용을 고치면 그 지점부터 다시 처리한다.

**메모리:** 저장 개수는 `--prompt-cache-size`(기본 10), 용량은 `--prompt-cache-bytes`로 제한한다. 용량 제한이 기본으로 없으므로 32K 문맥 10개면 약 9GB가 더 든다. 모델과 실행 중 메모리가 최대 약 69~77GB라, 긴 문맥을 많이 쓰면 `--prompt-cache-bytes 16G`처럼 상한을 둔다.

**KV 양자화(`--kv-bits`):** 배치를 끄고, `--spec`을 켜도 원래 경로로 처리한다. 이 모델에서의 품질과 속도는 재지 않았다. 고정 상태가 커서 32K 미만에서는 절약 폭이 작다.

## 5. 클라이언트

서버는 OpenAI 호환 API(`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`)만 제공한다. Ollama API(`/api/chat`, `/api/generate`, `/api/tags`)는 없으므로 `ollama` CLI나 Ollama 연결만 지원하는 앱은 붙지 않는다. OpenAI 호환 연결을 지원하는 앱은 base URL을 `http://<서버>:8080/v1`, API 키는 아무 값으로 둔다.

CLI 클라이언트 [`scripts/client/chat.py`](../scripts/client/chat.py)는 표준 라이브러리만 쓰므로 venv 없이 어느 기기에서나 실행한다.

```bash
export LLM_URL=http://127.0.0.1:8080                  # 다른 기기면 ssh -L 8080:127.0.0.1:8080 <서버> 로 터널
python3 scripts/client/chat.py "질문"                   # 한 번 묻기(스트리밍)
python3 scripts/client/chat.py                          # 대화 모드. /set, /system, /file, /save, /reset, /help
cat 문서.txt | python3 scripts/client/chat.py "요약해줘"  # 표준 입력을 질문 뒤에 붙인다
python3 scripts/client/chat.py --temperature 0 --max-tokens 512 --stats "질문"
```

| 클라이언트에서 바꾸는 것 | 방법 |
|---|---|
| 샘플링(`temperature`, `top_p`, `top_k`, `min_p`, `max_tokens`, `seed`, `stop`, `presence_penalty`, `presence_context_size`, `repetition_penalty`, `frequency_penalty`) | 같은 이름의 옵션(`--top-p`처럼 `-`), 대화 모드는 `/set top_p 0.9`. 지정하지 않은 값은 서버 기본값 |
| thinking | `--think`, `/set think on`. `chat_template_kwargs`로 보내며, 설치된 mlx_lm이 이 필드를 지원하는지는 확인하지 않았다 |
| 그 밖의 본문 필드 | `--extra '{"logprobs": true}'` |

- `--spec`, `--no-guard`, `--overlay`, `--model`, `--host`, `--port`는 서버를 시작할 때만 정한다. 클라이언트에서는 바꿀 수 없다.
- `--spec` 서버에서 `logprobs`, `logit_bias`, 1이 아닌 `repetition_penalty`, `frequency_penalty`를 보내면 그 요청은 추측 없이 처리된다. 클라이언트가 처음 한 번 알려 준다.
- 대화 모드는 이전 답변을 고치지 않고 그대로 보내므로 서버의 프롬프트 캐시를 재사용한다. 생성 중 Ctrl-C로 취소한 질문은 기록에 남기지 않는다.
- 2026-12-22에 가짜 서버로 요청 본문, 스트리밍, 대화 모드를 확인했다. 실제 서버와 thinking 출력은 아직 확인하지 않았다.

## 6. 추후 검토: 메모리 절감

현재 구성을 써 보고 메모리가 부족할 때 검토한다. 아래 수치는 문서의 실측값으로 계산한 추정이며 재지 않았다.

**가중치 비트 낮추기.** 근거: 8bit(group 64, 파라미터당 약 8.5bit) 59.9GB, expert만 4bit로 바꾸면 약 16GB 감소([bench-inference.md](bench-inference.md) 5장 실측). 이로부터 expert 약 34GB, n-gram 표 약 22GB, 나머지 약 4GB로 본다. n-gram 표가 8bit인지는 확인하지 않았다.

| 구성 | 가중치 | 감소 | 요청 1개 최대 | 운영 최대 |
|---|---|---|---|---|
| 현재 q8 | 약 60GB | - | 59~61GB | 69~77GB |
| q6 | 약 46GB | 약 −14GB | 약 46GB | 약 55~63GB |
| q5 | 약 39GB | 약 −21GB | 약 39GB | 약 48~56GB |
| q4 | 약 32GB | 약 −28GB | 약 33GB | 약 42~49GB |
| expert만 q4 (실측) | 약 44GB | −16GB | 약 44GB | 약 53~61GB |

- 속도 이득은 작다(expert 4bit +3%). 균일 4bit는 외부 보고에서 perplexity 8.91 → 11.95다([improve-tps.md](improve-tps.md) 3장).
- 바꾸면 한글 뒤섞임(254문항 × 2), 독해, HumanEval을 다시 잰다. 교정 병합 파일은 `merge_lora.py --model <새 모델>`로 다시 만든다(대상 모델의 비트를 따른다).
- 다운로드 없이 먼저 시험: `fast_qwen4.quantize_experts(model, 5 또는 6)`로 expert만 메모리에서 다시 양자화한다. 8bit에서 다시 양자화하므로 BF16에서 변환한 것보다 조금 나쁘다.
- 정식 q4/q5/q6 모델은 수십 GB 다운로드가 필요하므로 승인을 받고 진행한다.

**KV cache 8bit(`--kv-bits 8`).** 고정 상태(64.5MB)는 그대로이고 토큰당 KV 25.6KB가 약 13.6KB로 준다.

| 문맥 | FP16 | 8bit (추정) | 감소 |
|---|---|---|---|
| 8K | 274MB | 약 176MB | 약 0.1GB |
| 32K | 884MB | 약 500MB | 약 0.4GB |
| 128K | 약 3.3GB | 약 1.8GB | 약 1.5GB |
| 프롬프트 캐시 32K × 10 | 약 8.8GB | 약 5GB | 약 3.8GB |

- 배치 경로와 `--spec` 추측이 꺼진다(4장). full attention의 `CacheList(KVCache, KVCache)`에 실제로 적용되는지는 확인하지 않았다.
- 메모리 상한이 목적이면 `--prompt-cache-bytes`로 저장 용량을 제한하는 편이 속도 손실이 없다.

**그 밖에.** n-gram 표를 SSD에서 읽으면 약 22GB가 줄고 속도 이득은 없다([improve-tps.md](improve-tps.md) 4장).

## 7. 한계

- 속도는 프롬프트마다 1회 측정했다. `--spec`의 이득은 답변 종류에 크게 좌우된다.
- `--spec`에서 캐시를 재사용하면 MTP가 이번에 새로 처리한 토큰만 문맥으로 본다. 이어지는 대화에서 추측 유지율이 떨어지는지는 재지 않았다.
- 서버에는 인증이 없으므로 외부에 직접 열지 않는다(기본 127.0.0.1).
