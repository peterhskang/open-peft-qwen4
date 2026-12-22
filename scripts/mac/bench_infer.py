"""추론 속도 간단 비교: Ollama 모델 vs MLX 8bit 모델. repo 루트에서 실행.

  python scripts/mac/bench_infer.py --backend ollama --out work/bench/ollama.json
  python scripts/mac/bench_infer.py --backend mlx    --out work/bench/mlx.json
  python scripts/mac/bench_infer.py --backend mlx --fast --out work/bench/mlx-fast.json
  python scripts/mac/bench_infer.py --backend mlx --adapter-path work/adapters/langleak_lpfchan --out work/bench/mlx-lora.json

두 백엔드를 같은 프롬프트, thinking off, greedy(temp 0), 같은 최대 생성 길이로 돌린다.
각 프롬프트마다 워밍업 1회 뒤 N회 측정한다. Ollama의 프롬프트 캐시를 피하려고 실행마다 앞에 번호를 붙인다.
"""
import argparse, json, os, platform, statistics, subprocess, time, urllib.request

p = argparse.ArgumentParser()
p.add_argument("--backend", choices=["ollama", "mlx"], required=True)
p.add_argument("--ollama-model", default="qwen4:35b-a3b-dflash2-nvfp4")
p.add_argument("--mlx-model", default="work/models/qwen4-8bit")
p.add_argument("--adapter-path", help="MLX에 붙일 LoRA 어댑터 디렉터리(합치지 않고 적용)")
p.add_argument("--fast", action="store_true", help="fast_qwen4 디코딩 가속 적용(가중치 동일)")
p.add_argument("--fp16", action="store_true", help="BF16 텐서를 FP16으로 바꿔 실행(M1/M2용)")
p.add_argument("--expert-bits", type=int, help="expert만 이 비트로 다시 양자화(메모리에서만)")
p.add_argument("--host", default="http://localhost:11434")
p.add_argument("--max-tokens", type=int, default=512)
p.add_argument("--runs", type=int, default=3)
p.add_argument("--num-ctx", type=int, default=8192)
p.add_argument("--out", required=True)
a = p.parse_args()

SHORT = "한국의 사계절을 계절별 날씨, 대표 음식, 즐길 거리로 나누어 자세히 설명해줘."
PARA = ("제{n}조(점검) 설비 담당자는 매일 작업 시작 전에 압력계, 온도계, 유량계의 지시값을 확인하고 "
        "기준 범위를 벗어나면 즉시 운전을 멈춘 뒤 관리자에게 보고한다. 점검 결과는 점검표에 기록하며, "
        "이상이 반복되면 원인 분석 보고서를 작성해 다음 주 정기 회의에서 공유한다.\n")
LONG = "다음은 설비 운영 규정이다.\n\n" + "".join(PARA.format(n=i) for i in range(1, 25)) + \
       "\n위 규정의 핵심 내용을 항목별로 정리하고, 현장에서 지키기 어려운 점과 개선 방안을 제시해줘."
PROMPTS = {"short": SHORT, "long": LONG}


def msg(text, i):
    return [{"role": "user", "content": f"[요청 {i}] {text}"}]


def ollama_run(messages):
    body = {"model": a.ollama_model, "messages": messages, "stream": True, "think": False,
            "keep_alive": "10m",
            "options": {"temperature": 0, "seed": 0, "num_predict": a.max_tokens, "num_ctx": a.num_ctx}}
    req = urllib.request.Request(a.host + "/api/chat", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.perf_counter(); ttft = None; text = []
    with urllib.request.urlopen(req) as r:
        for line in r:
            d = json.loads(line)
            c = d.get("message", {}).get("content", "")
            if c and ttft is None:
                ttft = time.perf_counter() - t0
            text.append(c)
            if d.get("done"):
                last = d
    wall = time.perf_counter() - t0
    ns = 1e9
    return {"wall_s": wall, "ttft_s": ttft, "load_s": last.get("load_duration", 0) / ns,
            "prompt_tokens": last["prompt_eval_count"], "gen_tokens": last["eval_count"],
            "prompt_tps": last["prompt_eval_count"] / (last["prompt_eval_duration"] / ns),
            "gen_tps": last["eval_count"] / (last["eval_duration"] / ns),
            "done_reason": last.get("done_reason"), "text": "".join(text)}


def ollama_ps():
    with urllib.request.urlopen(a.host + "/api/ps") as r:
        for m in json.load(r)["models"]:
            if m["name"] == a.ollama_model:
                return {"size_gb": m["size"] / 1e9, "size_vram_gb": m["size_vram"] / 1e9,
                        "context": m.get("context_length")}


def mlx_setup():
    if a.fast or a.fp16 or a.expert_bits:
        import fast_qwen4  # mlx보다 먼저: 환경변수를 설정한다
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler
    t = time.perf_counter()
    model, tok = load(a.mlx_model, adapter_path=a.adapter_path)
    mx.eval(model.parameters())
    if a.fp16:
        fast_qwen4.to_fp16(model)
    if a.expert_bits:
        fast_qwen4.quantize_experts(model, a.expert_bits)
    if a.fast:
        fast_qwen4.apply(model)
    load_s = time.perf_counter() - t
    sampler = make_sampler(temp=0.0)

    def run(messages):
        ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_dict=False,
                                      enable_thinking=False)
        mx.reset_peak_memory()
        t0 = time.perf_counter(); ttft = None; text = []
        for r in stream_generate(model, tok, ids, max_tokens=a.max_tokens, sampler=sampler):
            if ttft is None:
                ttft = time.perf_counter() - t0
            text.append(r.text); last = r
        return {"wall_s": time.perf_counter() - t0, "ttft_s": ttft, "prompt_tokens": last.prompt_tokens,
                "gen_tokens": last.generation_tokens, "prompt_tps": last.prompt_tps,
                "gen_tps": last.generation_tps, "peak_mem_gb": last.peak_memory,
                "done_reason": last.finish_reason, "text": "".join(text)}
    return run, load_s, {"mlx": mx.__version__, "mlx_lm": __import__("mlx_lm").__version__}


def summarize(rows):
    keys = ["ttft_s", "prompt_tps", "gen_tps", "gen_tokens", "prompt_tokens", "wall_s", "peak_mem_gb"]
    return {k: statistics.median(r[k] for r in rows) for k in keys if k in rows[0]}


out = {"backend": a.backend, "max_tokens": a.max_tokens, "runs": a.runs,
       "host": f"{platform.system()} {platform.machine()}", "time": time.strftime("%Y-%m-%d %H:%M:%S"), "prompts": {}}

if a.backend == "ollama":
    out["model"] = a.ollama_model
    out["version"] = json.load(urllib.request.urlopen(a.host + "/api/version"))["version"]
    # 콜드 로딩: 모델을 내린 상태에서 첫 요청의 load_duration
    first = ollama_run(msg("안녕", 0))
    out["load_s"] = first["load_s"]
    out["resident"] = ollama_ps()
    run = ollama_run
else:
    out["model"] = a.mlx_model
    out["adapter_path"] = a.adapter_path
    out["fast"], out["fp16"], out["expert_bits"] = a.fast, a.fp16, a.expert_bits
    run, out["load_s"], out["version"] = mlx_setup()

i = 1
for name, text in PROMPTS.items():
    run(msg(text, i)); i += 1  # 워밍업
    rows = []
    for _ in range(a.runs):
        rows.append(run(msg(text, i))); i += 1
    out["prompts"][name] = {"median": summarize(rows), "runs": rows}
    m = out["prompts"][name]["median"]
    print(f"{name}: prompt {m['prompt_tokens']:.0f} tok @ {m['prompt_tps']:.0f} tok/s, "
          f"gen {m['gen_tokens']:.0f} tok @ {m['gen_tps']:.1f} tok/s, ttft {m['ttft_s']:.2f}s", flush=True)

if a.backend == "ollama":
    out["resident_after"] = ollama_ps()
    # 내려서 다음 측정에 메모리를 비워 둔다
    urllib.request.urlopen(urllib.request.Request(a.host + "/api/generate", json.dumps(
        {"model": a.ollama_model, "keep_alive": 0}).encode(), {"Content-Type": "application/json"})).read()

os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=1)
print("load", round(out["load_s"], 1), "s ->", a.out)
