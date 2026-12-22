"""Qwen4 추측 디코딩(MLX): MTP 모듈로 다음 토큰을 추측하고 본체가 한 번에 검증한다.

  import fast_qwen4, spec_qwen4            # fast_qwen4를 mlx보다 먼저
  model, tok = mlx_lm.load(...); fast_qwen4.to_fp16(model); fast_qwen4.apply(model)
  mtp = spec_qwen4.MTP(model, "work/models/qwen4-bf16-mtp.safetensors")
  for token in spec_qwen4.generate(model, prompt_ids, mtp, max_tokens=512, temp=0.7, top_p=0.8, top_k=20, presence=1.5): ...

모든 토큰은 본체의 확률분포에서 뽑는다. 추측은 뽑힌 토큰과 같을 때만 받아들이므로 분포가 바뀌지 않는다.
단일 요청 전용이다.
"""
import copy
import dataclasses

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_map
from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.models.cache import CacheList, KVCache, make_prompt_cache
from mlx_lm.models.qwen4_exp.checkpoint import _FOLD_ONE
from mlx_lm.models.qwen4_exp.layers import DecoderLayer, GatedResidual
from mlx_lm.sample_utils import make_sampler

import fast_qwen4 as F


class _Module(nn.Module):
    def __init__(self, args):
        super().__init__()
        d = args.hidden_size
        self.fc_embedding = nn.Linear(d, d, bias=False)
        self.fc_hidden = nn.Linear(d, d, bias=False)
        self.layers = [DecoderLayer(args, layer_idx=0)]
        self.hyper_connection_mixer = GatedResidual(args, use_combine=False)


class MTP:
    """본체의 마지막 잔차 h_p와 토큰 x_{p+1}로 x_{p+2}를 추측하는 1층 모듈. 임베딩은 본체 것, lm_head는 4bit로 줄인 사본을 쓴다."""

    def __init__(self, model, path, bits=4, context=1024):
        args = dataclasses.replace(model.args.text, num_hidden_layers=1, layer_types=["full_attention"], ple_layer_ids=[])
        w = {k.split("mtp.", 1)[1]: v for k, v in mx.load(path).items()}
        w = {k: 1.0 + v if k.endswith(_FOLD_ONE) or k.startswith("pre_fc_norm") else v for k, v in w.items()}
        e = "layers.0.mlp.experts."
        gu = w.pop(e + "gate_up_proj")
        s = "layers.0.mlp.switch_mlp."
        n = gu.shape[1] // 2
        w[s + "gate_proj.weight"], w[s + "up_proj.weight"], w[s + "down_proj.weight"] = gu[:, :n], gu[:, n:], w.pop(e + "down_proj")
        for k in [k for k in w if k.endswith("block_inject_weight.weight")]:
            down = k.replace("block_inject_weight", "input_mix_weight_down")
            w[down] = mx.concatenate([w[down], w.pop(k)])
        self.norm_e, self.norm_h = w.pop("pre_fc_norm_embedding.weight"), w.pop("pre_fc_norm_hidden.weight")
        net = _Module(args)
        nn.quantize(net, group_size=64, bits=bits, class_predicate=lambda k, m: hasattr(m, "to_quantized"))
        q = {}
        for k, v in w.items():
            p = k[:-len(".weight")]
            mod = net
            for x in p.split("."):
                mod = mod[int(x)] if x.isdigit() else mod[x]
            if "scales" in mod:
                q[k], q[p + ".scales"], q[p + ".biases"] = mx.quantize(v.astype(mx.float32), 64, bits)
            else:
                q[k] = v
        net.load_weights(list(q.items()), strict=True)
        dtype = model.model.embed_tokens.scales.dtype
        cast = lambda x: x.astype(dtype) if mx.issubdtype(x.dtype, mx.floating) else x
        net.update(tree_map(cast, net.parameters()))
        self.norm_e, self.norm_h = cast(self.norm_e), cast(self.norm_h)
        mx.eval(net.parameters(), self.norm_e, self.norm_h)
        self.net, self.context, self.eps = net, context, args.rms_norm_eps
        l, inner = net.layers[0], model.model
        amix, attn, mmix, moe = F._mixer(l.attn_hyper_connection), F._attention(l.self_attn), F._mixer(l.mlp_hyper_connection), F._moe(l.mlp)
        final, head = F._mixer(net.hyper_connection_mixer), F._single(self._head(model.lm_head, bits))
        self.attn = attn

        def pre(h, ids):
            e = F._norm(F._norm_elem, inner.embed_tokens(ids), self.norm_e, eps=self.eps)
            r = F._norm(F._norm_elem, h, self.norm_h, eps=self.eps, rows=inner.hc)
            return amix(net.fc_embedding(e)[:, :, None] + net.fc_hidden(r))

        def post(h, x, g):
            h, x, g = mmix(h, x, g)
            h = F._add(h, moe(x), g)[:, -1:]
            return head(final(h)), h
        self.pre, self.post = mx.compile(pre), mx.compile(post)

    @staticmethod
    def _head(head, bits):
        lora = hasattr(head, "linear")
        q = copy.copy(head.linear if lora else head)
        w = mx.dequantize(q.weight, q.scales, q.biases, q.group_size, q.bits)
        q.weight, q.scales, q.biases = mx.quantize(w.astype(mx.float32), q.group_size, bits)
        q.scales, q.biases, q.bits = q.scales.astype(w.dtype), q.biases.astype(w.dtype), bits
        mx.eval(q.parameters())
        if not lora:
            return q
        head = copy.copy(head)
        head.linear = q
        return head

    def make_cache(self):
        return CacheList(KVCache(), KVCache())

    def __call__(self, h, ids, cache):
        """h (1, S, hc, d)와 ids (1, S). 마지막 위치의 logit과 잔차만 돌려준다."""
        h, x, g = self.pre(h, ids)
        return self.post(h, self.attn(x, create_attention_mask(ids[..., None], cache=cache[0]), cache), g)


def prefill(model, prompt, cache, keep=0, step=2048, progress=None, stops=(), on_stop=None):
    """프롬프트를 원래 경로로 처리한다. 마지막 keep개 토큰의 잔차를 돌려준다(MTP 문맥용).

    stops의 각 위치까지 처리한 직후 on_stop(위치)를 부른다(구간별 캐시 저장용).
    """
    inner = model.model
    mixer, kept = inner.hyper_connection_mixer, []

    def capture(h):
        kept.append(h[:, -keep:] if keep else None)
        return mixer(h)
    dict.__setitem__(inner, "hyper_connection_mixer", capture)
    try:
        cuts = sorted({*range(0, len(prompt), step), *(p for p in stops if 0 < p < len(prompt)), len(prompt)})
        for i, j in zip(cuts, cuts[1:]):
            inner(mx.array(prompt[i:j])[None], cache)
            mx.eval([c.state for c in cache], kept)
            mx.clear_cache()
            if progress:
                progress(j, len(prompt) + 1)
            if keep and len(kept) > 1:
                kept[:] = [mx.concatenate(kept, 1)[:, -keep:]]
            if on_stop and j in stops:
                on_stop(j)
    finally:
        dict.__setitem__(inner, "hyper_connection_mixer", mixer)
    return kept[0].reshape(1, -1, inner.hc, mixer.d) if keep and kept else None


def generate(model, prompt, mtp=None, *, n_draft=3, auto=True, max_tokens=512, temp=0.0, top_p=0.0, top_k=0, presence=0.0,
             guard=None, eos=(), cache=None, history=(), sampler=None, stats=None, progress=None, stops=(), on_stop=None):
    """토큰(int)을 차례로 내보낸다.

    n_draft: 한 번에 추측할 최대 개수(3 이하). auto면 최근 유지율에 맞춰 1~n_draft개를 쓴다.
    guard: han_guard.HanGuard. cache, history: 이미 처리한 앞부분과 그 토큰. stops, on_stop: prefill 참고. stats: dict를 주면 통과량을 기록한다.
    generator를 어느 시점에 닫아도 cache에는 history + prompt + 내보낸 토큰이 정확히 들어 있다.
    """
    prompt, history = [int(x) for x in prompt], [int(x) for x in history]
    cache = make_prompt_cache(model) if cache is None else cache
    sampler = sampler or make_sampler(temp=temp, top_p=top_p, top_k=top_k)
    stats = {} if stats is None else stats
    stats.update(passes=0, tokens=0, drafted=[0] * n_draft, kept=[0] * n_draft)
    head = model.lm_head.linear if hasattr(model.lm_head, "linear") else model.lm_head
    V = head.weight.shape[0]
    R = prefill(model, prompt[:-1], cache, mtp.context if mtp else 0, progress=progress, stops=stops, on_stop=on_stop) if len(prompt) > 1 else None
    seen = mx.zeros((V,), mx.bool_)
    if presence:
        seen[mx.array(history + prompt)] = True
    gs = guard.init() if guard else None

    def adjust(lg, seen, gs):
        if presence:
            lg = lg - (seen * presence).astype(lg.dtype)
        if guard:
            lg = guard.apply(gs, lg)
        return lg

    def advance(seen, gs, t):
        if presence:
            seen = mx.put_along_axis(seen, t.reshape(1).astype(mx.int32), mx.array(True), axis=0)
        return seen, guard.step(gs, t.reshape(())) if guard else None

    def pick(lg, seen, gs):
        lg = adjust(lg.astype(mx.float32), seen, gs)  # 반정밀도로 확률을 구하면 1, 2위가 동점으로 반올림될 수 있다
        return sampler((lg - mx.logsumexp(lg, keepdims=True))[None])[0]

    logits, h, commit = model.verify(mx.array([[prompt[-1]]]), cache)
    commit(1)
    y = pick(logits[0, -1], seen, gs)
    mc = mtp.make_cache() if mtp else None
    if mtp and R is not None:
        mtp(R, mx.array(prompt[1:])[None][:, -R.shape[1]:], mc)
    mx.eval(y, h, [c.state for c in cache], mc[0].state if mtp and R is not None else [])
    if progress:
        progress(len(prompt), len(prompt))
    y = y.item()
    n, extra, pairs, rate = 0, 0, (h, [y]), 0.7
    pending, used, out = None, 0, False  # 아직 확정하지 않은 commit, 그중 내보낸 토큰 수, y를 내보냈는지
    try:
        while True:
            out, n = True, n + 1
            yield y
            if n >= max_tokens or y in eos:
                return
            want = min(n_draft, max_tokens - n) if mtp else 0
            while auto and want > 1 and rate ** want < 0.42:  # 추측 하나 더의 비용이 토큰 하나의 약 0.4배
                want -= 1
            d, S = [], [advance(seen, gs, mx.array(y))]
            if extra:
                mc.trim(extra)
                extra = 0
            if want:
                lg, r = mtp(pairs[0], mx.array(pairs[1])[None], mc)
                for i in range(want):
                    d.append(mx.argmax(adjust(lg[0, -1], *S[-1])))
                    S.append(advance(*S[-1], d[-1]))
                    if i + 1 < want:
                        lg, r = mtp(r, d[-1].reshape(1, 1), mc)
                        extra += 1
                mx.async_eval(d, mc[0].state)
            inp = mx.concatenate([mx.array([y])] + [x.reshape(1).astype(mx.int32) for x in d])[None]
            logits, h, pending = model.verify(inp, cache)
            used = 1
            picks = mx.stack([pick(logits[0, i], *S[i]) for i in range(len(d) + 1)])
            mx.eval(picks, inp, h)
            picks, d = picks.tolist(), inp[0, 1:].tolist()
            m = 1
            while m <= len(d) and picks[m - 1] == d[m - 1]:
                m += 1
            stats["passes"] += 1
            stats["tokens"] += m
            for i in range(len(d)):
                stats["drafted"][i] += 1
                stats["kept"][i] += i < m - 1
            if d:
                rate += 0.1 * ((m > 1) - rate)
            for t in picks[:m - 1]:
                used, n = used + 1, n + 1
                yield t
                if n >= max_tokens or t in eos:
                    return
            pending(m)
            pending, out, y = None, False, picks[m - 1]
            (seen, gs), pairs = S[m - 1], (h[:, :m], picks[:m])
            if stats["passes"] % 256 == 0:
                mx.clear_cache()
    finally:
        if pending is None and out:
            pending, used = model.verify(mx.array([[y]]), cache)[2], 1
        if pending:
            pending(used)
        mx.eval([c.state for c in cache])
