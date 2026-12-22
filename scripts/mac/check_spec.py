"""spec_qwen4 검증. 층 구성이 같고 크기만 줄인 무작위 모델로 다토큰 경로, 되돌리기, MTP를 확인한다. 모델 다운로드가 필요 없다."""
import json, os, sys, tempfile
sys.path.insert(0, "scripts/mac")
import fast_qwen4 as F, spec_qwen4 as Sp
import mlx.core as mx, mlx.nn as nn
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.models.qwen4_exp import Model, ModelArgs
from mlx_lm.tuner.lora import LoRALinear

c = json.load(open("configs/mac/qwen4_text_config.json"))
c["text_config"].update(num_hidden_layers=9, layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 2 + ["linear_attention"],
                        vocab_size=2048, num_experts=32, ngram_vocab_size_base=1000, eos_token_id=1, indexer_budget=32)
d, hc = 2048, 4


def build(lora):
    mx.random.seed(0)
    m = Model(ModelArgs.from_dict(c)); nn.quantize(m, 64, 8, class_predicate=lambda k, x: hasattr(x, "to_quantized"))
    m.set_dtype(mx.bfloat16)
    if lora:
        for l in m.layers:
            o, ks = (l.linear_attn, ("in_proj_qkv", "in_proj_z", "out_proj")) if l.layer_type == "linear_attention" else (l.self_attn, ("q_proj", "o_proj"))
            for k in ks:
                x = LoRALinear.from_base(o[k], r=5, scale=1.0); x.lora_b = mx.random.normal(x.lora_b.shape) * 0.01; o[k] = x
    mx.eval(m.parameters())
    return m


kl = lambda a, b: (mx.softmax(a, -1) * (nn.log_softmax(a, -1) - nn.log_softmax(b, -1))).sum(-1).max().item()
f = lambda x: x.astype(mx.float32)
mx.random.seed(1)
toks = mx.random.randint(2, 2048, (90,)).tolist()
for lora in (False, True):
    m = build(lora); F.to_fp16(m); c0 = make_prompt_cache(m); n0 = 20
    m(mx.array(toks[:n0])[None], c0); ref = mx.concatenate([f(m(mx.array([[t]]), c0)) for t in toks[n0:80]], 1)[0]; mx.eval(ref)
    F.apply(m)
    one = make_prompt_cache(m); m(mx.array(toks[:n0])[None], one); a = mx.concatenate([f(m(mx.array([[t]]), one)) for t in toks[n0:80]], 1)[0]; mx.eval(a)
    c1 = make_prompt_cache(m); m(mx.array(toks[:n0])[None], c1); p, out, rng = n0, [], [(3, 1), (3, 2), (2, 1), (3, 3), (4, 2), (1, 1), (2, 2), (4, 4)]; i = 0
    while p < 80:
        s, k = rng[i % len(rng)]; i += 1; k = min(k, 80 - p)
        x = toks[p:p + k] + [7] * (s - k)  # 뒤의 틀린 추측은 버려져야 한다
        lg, h, commit = m.verify(mx.array(x)[None], c1); commit(k); out.append(f(lg[0, :k])); mx.eval(out[-1]); p += k
    b = mx.concatenate(out)
    e = max(kl(ref, a), 1e-5)
    print(f"lora={lora} 최대 KL: 원래 vs 1토큰 {kl(ref, a):.2e}, 원래 vs 다토큰+되돌리기 {kl(ref, b):.2e}, offset {c1[3][0].offset}=={one[3][0].offset}")
    assert kl(ref, b) < 5 * e + 1e-3 and c1[3][0].offset == one[3][0].offset
    # MTP: 무작위 가중치라 추측은 거의 틀리지만 greedy 출력은 같아야 한다
    w = {"fc_embedding.weight": (d, d), "fc_hidden.weight": (d, d), "pre_fc_norm_embedding.weight": (d,), "pre_fc_norm_hidden.weight": (d * hc,)}
    hcs = lambda q, inj: {q + "hc_norm.weight": (d * hc,), q + "input_mix_weight_down.weight": (256, d * hc), q + "input_mix_weight_up.weight": (d * hc, 256), **({q + "block_inject_weight.weight": (4, d * hc)} if inj else {})}
    w |= hcs("hyper_connection_mixer.", 0) | hcs("layers.0.attn_hyper_connection.", 1) | hcs("layers.0.mlp_hyper_connection.", 1)
    q = "layers.0.mlp."; w |= {q + "experts.down_proj": (32, d, 512), q + "experts.gate_up_proj": (32, 1024, d), q + "gate.weight": (32, d), q + "shared_expert.down_proj.weight": (d, 512), q + "shared_expert.gate_proj.weight": (512, d), q + "shared_expert.up_proj.weight": (512, d), q + "shared_expert_gate.weight": (1, d)}
    q = "layers.0.self_attn."; w |= {q + "indexer.index_qk_proj.weight": (640, d), q + "indexer.k_layernorm.weight": (128,), q + "indexer.q_layernorm.weight": (128,), q + "k_norm.weight": (256,), q + "q_norm.weight": (256,), q + "k_proj.weight": (512, d), q + "v_proj.weight": (512, d), q + "q_proj.weight": (8192, d), q + "o_proj.weight": (d, 4096)}
    with tempfile.TemporaryDirectory() as t:
        mx.save_safetensors(t + "/m.safetensors", {"mtp." + k: (mx.random.normal(s) * 0.02).astype(mx.bfloat16) for k, s in w.items()})
        mtp = Sp.MTP(m, t + "/m.safetensors")
    plain = list(Sp.generate(m, toks[:50], max_tokens=60))
    for kw in (dict(n_draft=1), dict(n_draft=2, auto=False), dict(n_draft=3, auto=False), dict()):
        st = {}; g = list(Sp.generate(m, toks[:50], mtp, max_tokens=60, stats=st, **kw))
        print("  ", kw, f"greedy 일치 {next((i for i, (x, y) in enumerate(zip(plain, g)) if x != y), 60)}/60, 토큰/회 {st['tokens'] / st['passes']:.2f}")
        # 연산 묶음이 달라 생기는 오차로 갈릴 수 있으므로, 갈렸다면 그 지점의 1, 2위 차이가 오차 수준인지 본다
        i = next((i for i, (x, y) in enumerate(zip(plain, g)) if x != y), None)
        if i is not None:
            l = f(m(mx.array(toks[:50] + plain[:i])[None], make_prompt_cache(m)))[0, -1]
            gap = abs(l[plain[i]] - l[g[i]]).item(); print(f"   {i}번째에서 갈림, 두 후보의 logit 차이 {gap:.4f}"); assert gap < 0.02
    # 정답을 그대로 추측하는 가짜 MTP: 모두 받아들이는 경로와, 중간에 닫았을 때의 캐시를 확인한다
    class Oracle:
        context = 8
        def __init__(self): self.i = 0
        def __call__(self, h, ids, cache):
            seq = toks[:50] + plain + [0] * 8; n = h.shape[1]
            if n > 1 and self.i == 0: self.i = 50; return None, None
            at = [k for k in range(len(seq)) if seq[k] == ids[0, -1].item()]
            self.i = min((k for k in at if k >= self.i), default=self.i)
            return mx.eye(2048)[seq[self.i + 1]][None, None] * 9, h[:, -1:]
    Oracle.make_cache = mtp.make_cache
    for stop in (1, 2, 3, 5, 6, 7, 60):
        c2 = make_prompt_cache(m); st = {}; it = Sp.generate(m, toks[:50], Oracle(), n_draft=3, auto=False, max_tokens=60, stats=st, cache=c2)
        g = [next(it) for _ in range(stop)]; it.close()
        assert len(g) == stop and g[:7] == plain[:stop][:7]
        c3 = make_prompt_cache(m); m(mx.array(toks[:50])[None], c3)
        for t in g: m(mx.array([[t]]), c3)
        a, b = (f(m(mx.array([[9]]), c))[0, 0] for c in (c2, c3))
        assert c2[3][0].offset == c3[3][0].offset == 51 + stop and kl(a, b) < 1e-3, (stop, c2[3][0].offset, kl(a, b))
    print(f"   모두 맞힌 추측: 토큰/회 {st['tokens'] / st['passes']:.2f}, 중간에 닫은 캐시도 일치")
print("ok")
