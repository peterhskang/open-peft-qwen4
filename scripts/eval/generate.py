"""고정 프롬프트로 답변을 생성해 JSONL로 저장한다. repo 루트에서 실행."""
import argparse, json, os, sys, time
from types import SimpleNamespace
sys.path.insert(0, "scripts/mac")
if "--fast" in sys.argv or "--fp16" in sys.argv:  # mlx를 쓰기 전에 환경변수를 설정해야 한다
    import fast_qwen4
from importlib.metadata import version
import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.generate import BatchGenerator
from mlx_lm.sample_utils import make_sampler, make_logits_processors

p = argparse.ArgumentParser()
p.add_argument("--model", default="work/models/qwen4-8bit")
p.add_argument("--adapter-path")
p.add_argument("--prompts", default="eval/ko_prompts.jsonl")
p.add_argument("--out", required=True)
p.add_argument("--seeds", type=int, default=1)
p.add_argument("--limit", type=int)
p.add_argument("--max-tokens", type=int, default=600)
p.add_argument("--batch", type=int, default=8)
p.add_argument("--thinking", action="store_true")
p.add_argument("--presence", type=float, default=1.5)
p.add_argument("--temp", type=float, default=0.7)
p.add_argument("--top-p", type=float, default=0.8)
p.add_argument("--system", help="모든 프롬프트 앞에 붙일 시스템 문구")
p.add_argument("--fast", action="store_true", help="fast_qwen4 가속. 배치 없이 하나씩 생성한다(--batch 무시)")
p.add_argument("--fp16", action="store_true", help="BF16 텐서를 FP16으로 바꿔 실행. 배치 생성에도 쓸 수 있다")
p.add_argument("--guard", action="store_true", help="한글 답변 중간의 한자 등 외국 문자를 디코딩에서 막는다(han_guard)")
p.add_argument("--overlay", help="merge_lora.py가 만든 덧씌우기 파일. --adapter-path 없이 쓴다")
p.add_argument("--spec", metavar="MTP", help="MTP 추측 디코딩(spec_qwen4)에 쓸 가중치 파일. --fast와 함께 쓴다")
a = p.parse_args()


def generate_spec(sampler, logits_processors):
    import spec_qwen4
    mtp = spec_qwen4.MTP(model, a.spec)
    out, eos = [], set(tok.eos_token_ids)
    with mx.stream(mx.new_stream(mx.gpu)):
        for r, x in zip(rows, ids):
            g = guard if guard and guard.wanted(r["messages"]) else None
            out.append([t for t in spec_qwen4.generate(model, x, mtp, max_tokens=a.max_tokens, sampler=sampler, presence=a.presence, guard=g, eos=eos) if t not in eos])
    return SimpleNamespace(texts=[tok.decode(x) for x in out], token_ids=out)


def generate_one_by_one(sampler, logits_processors):
    texts, tokens = [], []
    for x, lp in zip(ids, logits_processors):
        out = list(stream_generate(model, tok, x, max_tokens=a.max_tokens, sampler=sampler, logits_processors=lp))
        texts.append("".join(r.text for r in out))
        tokens.append([r.token for r in out])
    return SimpleNamespace(texts=texts, token_ids=tokens)


def generate_batch(sampler, logits_processors):
    g = BatchGenerator(model, stop_tokens=[[t] for t in tok.eos_token_ids], sampler=sampler,
                       completion_batch_size=a.batch, prefill_batch_size=1)
    uids = g.insert(ids, [a.max_tokens] * len(ids), logits_processors=logits_processors)
    out, left = {u: [] for u in uids}, len(uids)
    while left:
        for r in g.next()[1]:
            if r.finish_reason != "stop":
                out[r.uid].append(r.token)
            left -= r.finish_reason is not None
    g.close()
    return SimpleNamespace(texts=[tok.decode(out[u]) for u in uids], token_ids=[out[u] for u in uids])


rows = [json.loads(l) for l in open(a.prompts)][: a.limit]
if a.system:
    for r in rows:
        r["messages"] = [{"role": "system", "content": a.system}] + r["messages"]
model, tok = load(a.model, adapter_path=a.adapter_path)
if a.overlay:
    model.load_weights(a.overlay, strict=False)
if a.fp16:
    fast_qwen4.to_fp16(model)
if a.fast:
    fast_qwen4.apply(model)
guard = __import__("han_guard").HanGuard(tok) if a.guard else None
ids = [tok.apply_chat_template(r["messages"], add_generation_prompt=True, return_dict=False, enable_thinking=a.thinking) for r in rows]
tmp = a.out + ".part"
with open(tmp, "w") as f:
    for seed in range(a.seeds):
        mx.random.seed(seed)
        t = time.time()
        kw = dict(
            sampler=make_sampler(temp=a.temp, top_p=a.top_p, top_k=20),
            logits_processors=[(make_logits_processors(presence_penalty=a.presence, presence_context_size=100000) if a.presence else [])
                               + ([guard.processor()] if guard and guard.wanted(r["messages"]) else []) for r in rows],
        )
        res = (generate_spec if a.spec else generate_one_by_one if a.fast else generate_batch)(**kw)
        n = 0
        for r, text, out in zip(rows, res.texts, res.token_ids):
            n += len(out)
            think, sep, ans = text.rpartition("</think>") if a.thinking else ("", "", text)
            f.write(json.dumps({**r, "seed": seed, "think": think, "answer": ans if (sep or not a.thinking) else "",
                                "truncated": len(out) >= a.max_tokens}, ensure_ascii=False) + "\n")
        f.flush()
        s = time.time() - t
        print(f"seed {seed}: {n} tok, {s:.0f}s, {n/s:.1f} tok/s, peak {mx.get_peak_memory()/1e9:.1f} GB", flush=True)
json.dump({**vars(a), "mlx": version("mlx"), "mlx_lm": version("mlx-lm"), "date": time.strftime("%Y-%m-%d %H:%M")}, open(a.out + ".meta.json", "w"), ensure_ascii=False, indent=1)
os.replace(tmp, a.out)  # 끝까지 생성된 결과만 최종 이름을 갖는다
