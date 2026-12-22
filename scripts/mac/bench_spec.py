"""추측 디코딩의 유지율과 생성 속도를 종류가 다른 프롬프트로 잰다. repo 루트에서 실행.

  python scripts/mac/bench_spec.py [--sample] [--no-lora] [--model ...] [--modes base,mtp1,auto] [--out work/bench/spec.json]

--sample: 운영 설정(temp 0.7, top_p 0.8, top_k 20, presence 1.5). 없으면 greedy.
"""
import argparse, json, statistics, sys, time
sys.path[:0] = ["scripts/mac", "scripts/domain"]
import fast_qwen4 as F
import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_logits_processors, make_sampler
import spec_qwen4 as Sp

p = argparse.ArgumentParser()
p.add_argument("--model", default="work/models/qwen4-8bit"); p.add_argument("--adapter-path", default="work/adapters/langleak_lpfchan")
p.add_argument("--mtp", default="work/models/qwen4-bf16-mtp.safetensors"); p.add_argument("--no-lora", action="store_true")
p.add_argument("--overlay"); p.add_argument("--guard", action="store_true"); p.add_argument("--sample", action="store_true"); p.add_argument("--modes", default="base,mtp1,mtp2,auto")
p.add_argument("--max-tokens", type=int, default=200); p.add_argument("--bf16", action="store_true"); p.add_argument("--out")
a = p.parse_args()
model, tok = load(a.model, adapter_path=None if a.no_lora or a.overlay else a.adapter_path)
if a.overlay: model.load_weights(a.overlay, strict=False)
if not a.bf16: F.to_fp16(model)
F.apply(model)
guard = __import__("han_guard").HanGuard(tok) if a.guard else None
mtp = Sp.MTP(model, a.mtp)
P = {"일상": [{"role": "user", "content": "주말에 부모님과 갈 만한 나들이 계획을 짜줘."}],
     "업무": [{"role": "user", "content": "납품 지연에 대해 거래처에 보낼 사과 이메일을 작성해줘."}],
     "지식": [{"role": "user", "content": "조선 시대 과거 제도를 설명해줘."}],
     "기술": [{"role": "user", "content": "원심 펌프에서 공동 현상이 생기는 원인과 대책을 설명해줘."}],
     "코드": [{"role": "user", "content": "이진 탐색을 파이썬으로 구현하고 동작 과정을 설명해줘."}],
     "영어": [{"role": "user", "content": "Explain how a refrigerator works."}]}
try:
    from rag import Index, build_messages
    q = "공기 압축기 GN-221 예열은 얼마나 해야 해?"
    P["RAG"] = build_messages(q, Index.load("work/data/domain/index.json").search(q), True)
except FileNotFoundError:
    pass
kw = dict(temp=0.7, top_p=0.8, top_k=20, presence=1.5) if a.sample else {}
eos = set(tok.eos_token_ids); rows = []
mode = lambda m: dict(n_draft=3) if m == "auto" else dict(n_draft=int(m[3]), auto=False)
gen = lambda ids, m, n, st=None: Sp.generate(model, ids, mtp, guard=guard, max_tokens=n, eos=eos, stats=st, **kw, **mode(m))


def base(ids, n):
    """추측 없이 비동기 파이프라인으로 생성하는 운영 기준선."""
    extra = dict(sampler=make_sampler(temp=0.7, top_p=0.8, top_k=20), logits_processors=make_logits_processors(presence_penalty=1.5)) if a.sample else {}
    if guard: extra.setdefault("logits_processors", []).append(guard.processor())
    for r in stream_generate(model, tok, ids, max_tokens=n, **extra):
        yield r.token


run = lambda ids, m, n, st=None: base(ids, n) if m == "base" else gen(ids, m, n, st)
S = mx.new_stream(mx.gpu)
with mx.stream(S):
    for m in a.modes.split(","): list(run(tok.encode("준비 운동을 설명해줘."), m, 30))  # compile 준비
    for name, msg in P.items():
        ids = tok.apply_chat_template(msg, add_generation_prompt=True, return_dict=False, enable_thinking=False)
        for m in a.modes.split(","):
            mx.random.seed(0); st, ts, out = {}, [], []
            for t in run(ids, m, a.max_tokens, st):
                out.append(t); ts.append(time.perf_counter())
            if len(out) < 10: continue
            st = st or dict(passes=len(out) - 1, tokens=len(out) - 1, kept=[], drafted=[])
            r = dict(prompt=name, mode=m, tokens=len(out), tps=(len(out) - 1) / (ts[-1] - ts[0]), per_pass=st["tokens"] / st["passes"],
                     kept=[round(k / d, 2) for k, d in zip(st["kept"], st["drafted"]) if d], ms=(ts[-1] - ts[0]) / st["passes"] * 1e3)
            rows.append(r); print(f"{name} {m:10s} {r['tps']:6.1f} tok/s  토큰/회 {r['per_pass']:.2f}  유지 {r['kept']}  {r['ms']:.1f} ms/회  ({len(out)})", flush=True)
print("\n평균 " + ", ".join(f"{m}: {statistics.mean(r['tps'] for r in rows if r['mode'] == m):.1f}" for m in a.modes.split(",")), f"tok/s, 최대 메모리 {mx.get_peak_memory() / 1e9:.1f} GB")
if a.out: json.dump(dict(args=vars(a), rows=rows), open(a.out, "w"), ensure_ascii=False, indent=1)
