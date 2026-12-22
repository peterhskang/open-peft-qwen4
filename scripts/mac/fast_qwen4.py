"""Qwen4 MoE(MLX) 1토큰 디코딩 가속. 가중치 값은 바꾸지 않는다.

  import fast_qwen4                      # mlx 연산을 처음 실행하기 전에 import (환경변수 설정)
  model, tok = mlx_lm.load(...)
  fast_qwen4.apply(model)                # 배치 1, 토큰 1개일 때만 빠른 경로. 그 외는 원래 경로
                                         # BatchGenerator(서버)도 활성 요청이 1개면 빠른 경로를 탄다
  fast_qwen4.to_fp16(model)              # 선택: M1/M2에서 프롬프트 처리 약 +36% (apply보다 먼저 호출)
  fast_qwen4.quantize_experts(model, 4)  # 선택: expert만 4bit로 (apply보다 먼저 호출)

빠른 이유
1. MLX는 연산 수나 참조한 버퍼 크기가 한도를 넘으면 명령 버퍼를 끊는다. expert 텐서가 층마다
   수백 MB라 거의 연산마다 끊긴다. 한도를 올려 토큰당 커밋 횟수를 줄인다.
2. 같은 입력을 쓰는 양자화 행렬곱을 하나로 합치고, reshape로 끊기던 원소별 연산을 mx.compile로 묶는다.
LoRA 어댑터를 붙인 모델도 지원한다(load(..., adapter_path=...) 뒤에 apply). 추론 전용이며 apply 후에는 학습하지 않는다.
"""
import os
import struct

os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "100000")
os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "100")

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_map
from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.layers.moe import SwitchGLU, _gather_sort, _scatter_unsort
from mlx_lm.layers.recurrent import gated_delta_update
from mlx_lm.tuner.lora import LoRALinear

KEYS = ("weight", "scales", "biases")


def to_fp16(model):
    """BF16 텐서를 FP16으로 바꾼다(메모리에서만). M1/M2는 BF16보다 FP16이 빠르다. load 직후, apply 전에 호출한다."""
    model.update(tree_map(lambda x: x.astype(mx.float16) if x.dtype == mx.bfloat16 else x, model.parameters()))
    mx.eval(model.parameters())
    return model


def quantize_experts(model, bits=4, group_size=64):
    """expert만 affine `bits`로 다시 양자화한다(메모리에서만). 품질이 바뀌므로 재평가가 필요하다."""
    for l in model.layers:
        for p in ("gate_proj", "up_proj", "down_proj"):
            q = l.mlp.switch_mlp[p]
            w = mx.dequantize(q.weight, q.scales, q.biases, q.group_size, q.bits, mode=q.mode)
            q.group_size, q.bits, q.mode = group_size, bits, "affine"
            q._quantize(w)
            mx.eval(q.parameters())
            del w
        mx.clear_cache()


class MergedSwitchGLU(nn.Module):
    """gate와 up을 (gate, up) 순으로 이어 붙여 gather_qmm 한 번으로 계산한다."""

    def __init__(self, src):
        super().__init__()
        g, u = src.gate_proj, src.up_proj
        for k in KEYS:
            g[k] = mx.contiguous(mx.concatenate([g[k], u[k]], axis=-2))
        mx.eval(g.parameters())
        self.gate_up_proj, self.down_proj = g, src.down_proj

    def experts(self, x, idx, srt=False):
        g, u = mx.split(self.gate_up_proj(x, idx, sorted_indices=srt), 2, axis=-1)
        return self.down_proj(nn.silu(g) * u, idx, sorted_indices=srt)

    def __call__(self, x, indices):
        x = mx.expand_dims(x, (-2, -3))
        if indices.size < 64:
            return self.experts(x, indices).squeeze(-2)
        x, idx, inv = _gather_sort(x, indices)
        return _scatter_unsort(self.experts(x, idx, True), inv, indices.shape).squeeze(-2)


# [x, x @ A]를 디스패치 한 번으로 만든다. at은 A의 전치(R, D). 토큰마다 R + 1행씩 처리한다.
_extend = mx.fast.metal_kernel(name="qwen4_extend", input_names=["x", "at"], output_names=["out"], source="""
    uint y = threadgroup_position_in_grid.y, row = y % (R + 1), tok = y / (R + 1), t = thread_position_in_threadgroup.x;
    const device T* p = x + tok * D;
    device T* o = out + tok * (D + R);
    if (row == R) {
        for (uint i = t; i < D; i += 256) o[i] = p[i];
        return;
    }
    threadgroup float part[32];
    const device T* a = at + row * D;
    float acc = 0;
    for (uint i = t; i < D; i += 256) acc += float(p[i]) * float(a[i]);
    acc = simd_sum(acc);
    if (simd_is_first()) part[simdgroup_index_in_threadgroup] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        float total = 0;
        for (uint g = 0; g < simdgroups_per_threadgroup; g++) total += part[g];
        o[D + row] = T(total);
    }
""")


def _merge(*mods):
    """입력이 같은 양자화 Linear들을 하나로 합친 함수.

    LoRA가 없으면 원본은 합친 버퍼의 view가 되어 메모리가 늘지 않는다.
    LoRA가 있으면 W x + B (A x)를 [W | B] [x, A x] 행렬곱 하나로 계산한다. W는 원래 양자화 값 그대로이고
    B만 같은 비트로 양자화한다. 프롬프트 처리용 원본을 따로 두므로 메모리를 조금 더 쓴다.
    """
    lin = [m.linear if type(m) is LoRALinear else m for m in mods]
    m0 = lin[0]
    for m in lin:
        if type(m) is not nn.QuantizedLinear or (m.bits, m.group_size, m.mode) != (m0.bits, m0.group_size, m0.mode) \
                or "bias" in m or m.mode != "affine":
            raise ValueError(f"합칠 수 없는 층: {type(m).__name__}")
    rows = [m.weight.shape[0] for m in lin]
    cuts = [sum(rows[:i + 1]) for i in range(len(rows) - 1)]
    big = {k: mx.contiguous(mx.concatenate([m[k] for m in lin])) for k in KEYS}
    mx.eval(big)
    kw = dict(transpose=True, group_size=m0.group_size, bits=m0.bits, mode=m0.mode)

    def mul(x):
        return mx.split(mx.quantized_matmul(x, big["weight"], big["scales"], big["biases"], **kw), cuts, axis=-1)

    if not any(type(m) is LoRALinear for m in mods):
        for k in KEYS:
            for m, part in zip(lin, mx.split(big[k], cuts)):
                m[k] = part
        mx.eval([m.parameters() for m in lin])
        return mul

    A, start, gs, parts = [], 0, m0.group_size, [big]
    for m, n in zip(mods, rows):
        if type(m) is LoRALinear:
            pad = -m.lora_a.shape[1] % gs  # 층마다 양자화 그룹을 따로 써서 0 블록이 정확히 0이 되게 한다
            A.append(mx.pad(m.lora_a.T, [(0, pad), (0, 0)]))
            b = mx.pad((m.scale * m.lora_b).T, [(start, sum(rows) - start - n), (0, pad)])
            parts.append(dict(zip(KEYS, mx.quantize(b, gs, m0.bits))))
        start += n
    big = {k: mx.contiguous(mx.concatenate([p[k].astype(big[k].dtype) for p in parts], axis=-1)) for k in KEYS}
    at = mx.contiguous(mx.concatenate(A))
    mx.eval(big, at)
    r, d = at.shape

    def f(x):
        return mul(_extend(inputs=[x, at.astype(x.dtype)], output_shapes=[(1, x.shape[1], d + r)], output_dtypes=[x.dtype],
                           template=[("T", x.dtype), ("R", r), ("D", d)], grid=(256, (r + 1) * x.shape[1], 1),
                           threadgroup=(256, 1, 1))[0])
    return f


def _single(m):
    """층 하나. LoRA가 없으면 원본 그대로 쓴다."""
    if type(m) is not LoRALinear:
        return m
    f = _merge(m)
    return lambda x: f(x)[0]


def _norm_kernel(name, inputs, expr, pre="", load="p[i]", store="", outputs=("out",)):
    """행마다 RMSNorm과 뒤따르는 곱을 한 번에 계산한다. 중간값은 float32. SR은 토큰 하나의 행 수(scale이 반복되는 주기)."""
    return mx.fast.metal_kernel(name=name, input_names=["x", *inputs], output_names=list(outputs), source=f"""
        uint row = threadgroup_position_in_grid.y, t = thread_position_in_threadgroup.x;
        threadgroup float part[32];
        const device T* p = x + row * D;
        {pre}
        float acc = 0;
        for (uint i = t; i < D; i += N) {{ float v = {load}; acc += v * v; }}
        acc = simd_sum(acc);
        if (simd_is_first()) part[simdgroup_index_in_threadgroup] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = 0;
        for (uint g = 0; g < simdgroups_per_threadgroup; g++) total += part[g];
        float inv = rsqrt(total / D + EPS);
        for (uint i = t; i < D; i += N) {{ uint j = row * D + i; T v = {load}; out[j] = T(float(v) * inv * ({expr})); {store} }}
    """.replace("EPS", "as_type<float>(uint(E))"))


_norm_elem = _norm_kernel("qwen4_norm_elem", ["s"], "float(s[(row % SR) * D + i])")
_norm_row = _norm_kernel("qwen4_norm_row", ["s"], "float(s[row % SR])")
_norm_silu = _norm_kernel("qwen4_norm_silu", ["s", "z"], "float(s[i]) * float(z[j]) / (1 + exp(-float(z[j])))")
_norm_sigmoid = _norm_kernel("qwen4_norm_sigmoid", ["s", "z"], "float(s[i]) / (1 + exp(-float(z[j])))")


# 앞 블록의 잔차 더하기(h += x * 2 * sigmoid(d / HC))와 바로 다음 블록의 정규화를 한 번에 계산한다.
_add_norm = _norm_kernel("qwen4_add_norm", ["y", "g", "s"], "float(s[(row % HC) * D + i])", outputs=("out", "h"),
                         pre="float inj = 2 / (1 + exp(-float(g[row]) / HC));",
                         load="T(float(p[i]) + float(y[(row / HC) * D + i]) * inj)", store="h[j] = v;")


def _norm(kernel, x, *inputs, eps, rows=1):
    d = x.shape[-1]
    n = min(d, 256)
    return kernel(inputs=[x, *inputs], output_shapes=[x.shape], output_dtypes=[x.dtype],
                  template=[("T", x.dtype), ("D", d), ("N", n), ("SR", rows), ("E", struct.unpack("I", struct.pack("f", eps))[0])],
                  grid=(n, x.size // d, 1), threadgroup=(n, 1, 1))[0]


def _norm_after_add(h, x, g, scale, eps):
    d = h.shape[-1]
    n = min(d, 256)
    out, h = _add_norm(inputs=[h, x, g, scale], output_shapes=[h.shape] * 2, output_dtypes=[h.dtype] * 2,
                       template=[("T", h.dtype), ("D", d), ("N", n), ("HC", h.shape[-2]),
                                 ("E", struct.unpack("I", struct.pack("f", eps))[0])],
                       grid=(n, h.size // d, 1), threadgroup=(n, 1, 1))
    return h, out


def _add(h, x, g):
    return h + x[:, :, None] * (2 * mx.sigmoid(g / h.shape[-2]))[..., None]


# 라우터: logit에서 상위 K개를 고르고 그 안에서 softmax. simdgroup 하나(32 스레드)가 나눠 훑는다.
_topk = mx.fast.metal_kernel(name="qwen4_topk", input_names=["x"], output_names=["idx", "w"], source="""
    uint t = thread_position_in_threadgroup.x, row = threadgroup_position_in_grid.y;
    const device float* p = x + row * M;
    uint taken = 0;
    float vals[K]; uint ids[K];
    for (uint k = 0; k < K; k++) {
        float best = -INFINITY; uint at = 0;
        for (uint i = 0; i < M / 32; i++)
            if (!(taken & (1u << i)) && p[i * 32 + t] > best) { best = p[i * 32 + t]; at = i; }
        float top = simd_max(best);
        uint who = simd_min(best == top ? t : 32u);
        if (who == t) taken |= 1u << at;
        vals[k] = top; ids[k] = simd_broadcast_first(simd_max(who == t ? at * 32 + t : 0u));
    }
    if (t < K) {
        float sum = 0;
        for (uint k = 0; k < K; k++) sum += exp(vals[k] - vals[0]);
        idx[row * K + t] = ids[t]; w[row * K + t] = exp(vals[t] - vals[0]) / sum;
    }
""")


def f32(x):
    return x.astype(mx.float32)


def _tree_sum(v):
    while len(v) > 1:
        v = [v[i] + v[i + 1] if i + 1 < len(v) else v[i] for i in range(0, len(v), 2)]
    return v[0]


def _mixer(m):
    """GatedResidual. h는 (1, 토큰 수, hc, d) 모양을 유지해 reshape 없이 fusion되게 한다.

    x, g는 앞 블록의 출력과 주입 계수로, 아직 h에 더하지 않은 상태로 받는다(없으면 None).
    """
    hc, d, r, eps = m.hc, m.d, m.lowrank, m.hc_norm.eps
    scale = m.hc_norm.weight

    def f(h, x=None, g=None):
        if x is None:
            n = _norm(_norm_elem, h, scale, eps=eps, rows=hc)
        else:
            h, n = _norm_after_add(h, x, g, scale, eps)
        down = m.input_mix_weight_down(n.reshape(1, h.shape[1], -1))
        u = m.input_mix_weight_up(nn.silu(down[..., :r] / hc)).reshape(h.shape)
        x = _tree_sum([mx.sigmoid(f32(a)) * f32(b) for a, b in zip(mx.split(u, hc, 2), mx.split(n, hc, 2))]) / hc
        x = x.astype(h.dtype).squeeze(2)
        if not m.use_combine:
            return x
        return h, x, down[..., r:]
    return f


def _moe(m):
    m.switch_mlp = MergedSwitchGLU(m.switch_mlp)
    se = m.shared_expert
    shared_in = _merge(se.gate_proj, se.up_proj, m.shared_expert_gate)
    k, gate = m.top_k, m.gate
    # 라우터는 float32로 계산한다. scale 변환을 토큰마다 하지 않도록 미리 해 둔다.
    gs, gb = f32(gate.scales), f32(gate.biases)
    mx.eval(gs, gb)

    def f(x):
        S = x.shape[1]
        logits = mx.quantized_matmul(f32(x), gate.weight, gs, gb, transpose=True, group_size=gate.group_size,
                                     bits=gate.bits, mode=gate.mode)
        idx, w = _topk(inputs=[logits], output_shapes=[(1, S, k)] * 2, output_dtypes=[mx.uint32, mx.float32],
                       template=[("K", k), ("M", logits.shape[-1])], grid=(32, S, 1), threadgroup=(32, 1, 1))
        g, u, s = shared_in(x)
        shared = se.down_proj(nn.silu(g) * u)
        e = m.switch_mlp.experts(mx.expand_dims(x, (-2, -3)), idx).reshape(1, S, k, -1)
        out = _tree_sum([a.squeeze(2) * b for a, b in zip(mx.split(e, k, 2), mx.split(w, k, -1))])
        return out.astype(x.dtype) + mx.sigmoid(s) * shared
    return f


def _deltanet(m):
    proj, out_proj = _merge(m.in_proj_qkv, m.in_proj_z, m.in_proj_b, m.in_proj_a), _single(m.out_proj)
    n = m.conv_kernel_size
    cw = [mx.contiguous(m.conv1d.weight[:, i, 0]) for i in range(n)]
    mx.eval(cw)
    kd, nk, dk, inv = m.key_dim, m.n_k, m.dk, m.dk ** -0.5
    qk_scale = mx.array([inv ** 2] * nk + [inv] * nk)

    gated = _norm_sigmoid if m.norm.activation == "sigmoid" else _norm_silu

    def f(x, conv, state):
        """토큰이 여러 개면 conv는 (이전 3행 + 새 행) 전체, state는 토큰별 상태 목록을 돌려준다(되돌리기용)."""
        S = x.shape[1]
        qkv, z, b, a = proj(x)
        if S == 1:
            prev = mx.split(conv, n - 1, axis=1)
            rows, conv = [*prev, qkv], mx.concatenate([*prev[1:], qkv], axis=1)
        else:
            conv = mx.concatenate([conv, qkv], axis=1)
            rows = [conv[:, i:i + S] for i in range(n)]
        c = nn.silu(_tree_sum([f32(s) * w for s, w in zip(rows, cw)]).astype(x.dtype))
        qk = _norm(_norm_row, c[..., :2 * kd].reshape(1, S, 2 * nk, dk), qk_scale, eps=1e-6 * inv ** 2, rows=2 * nk)
        q, k = mx.split(qk, 2, axis=2)
        v = c[..., 2 * kd:].reshape(1, S, m.n_v, m.dv)
        up = lambda t, st: gated_delta_update(q[:, t], k[:, t], v[:, t], a=a[:, t], b=b[:, t], A_log=m.A_log, dt_bias=m.dt_bias, state=st)
        if S == 1:
            out, state = up(slice(None), state)
        else:
            outs, states = [], []
            for t in range(S):
                y, state = up(slice(t, t + 1), state)
                outs.append(y)
                states.append(state)
            out, state = mx.concatenate(outs, axis=1), states
        y = _norm(gated, out, m.norm.weight, z, eps=m.norm.eps)
        return out_proj(y.reshape(1, S, -1)), conv, state
    return f


class _Given:
    """미리 계산한 행렬곱 결과를 돌려주는 Linear 자리표시자."""

    def __init__(self, y):
        self.y = y

    def __call__(self, _):
        return self.y


def _attention(m):
    """q, k, v, index 행렬곱을 한 번에 계산하고 나머지는 원래 Attention 코드를 그대로 쓴다."""
    ix = m.indexer
    names = ((m, "q_proj"), (m, "k_proj"), (m, "v_proj"), (ix, "index_qk_proj"))
    mods = [o[k] for o, k in names]
    proj, o_proj, o_fast = _merge(*mods), m.o_proj, _single(m.o_proj)
    full, ratio, nq = ix.__call__, ix.compress_ratio, ix.n_heads * ix.head_dim
    tail = mx.arange(ratio)

    def select(x, cache):
        """QSAIndexer의 토큰 1개 전용판. 모든 완성 블록이 과거이므로 가시성 검사를 생략한다."""
        if x.shape[1] > 1 or not isinstance(cache.offset, int):  # 토큰 여러 개, 또는 왼쪽 패딩이 있을 수 있는 배치 캐시
            return full(x, cache)
        n = cache.offset + 1
        if n <= ix.token_budget:
            return full(x, cache)
        qk = ix.index_qk_proj(x)
        ix._update_cache(qk[..., nq:].reshape(1, 1, ix.head_dim), cache, None)
        blocks = n // ratio
        q = ix.q_layernorm(qk[..., :nq].reshape(1, 1, ix.n_heads, ix.head_dim)).transpose(0, 2, 1, 3)
        q = f32(ix.rope(q, offset=n - 1))[0, :, 0]
        keys = f32(cache.values[0, 0, ratio - 1:blocks * ratio:ratio])
        scores = mx.maximum(q @ keys.T, 0).sum(axis=0)
        k = min(ix.block_topk, blocks)
        top = mx.argpartition(-scores, k - 1)[:k] if k < blocks else mx.arange(blocks)
        ids = mx.concatenate([top.astype(mx.int32), mx.array([blocks], mx.int32)])
        tok = (ids[:, None] * ratio + tail).reshape(1, 1, -1)
        return mx.minimum(tok, n - 1), tok < n

    def f(x, mask, cache):
        try:
            for (o, k), y in zip(names, proj(x)):
                dict.__setitem__(o, k, _Given(y))
            dict.__setitem__(m, "indexer", select)
            dict.__setitem__(m, "o_proj", o_fast)
            return m(x, mask, cache)
        finally:
            dict.__setitem__(m, "indexer", ix)
            dict.__setitem__(m, "o_proj", o_proj)
            for (o, k), mod in zip(names, mods):
                dict.__setitem__(o, k, mod)
    return f


def _ple_conv(m):
    """PLE의 depthwise conv를 토큰 1개일 때 원소별 합으로 바꾼다."""
    orig, n = m._short_conv, m.short_conv_state_len
    taps = m.conv1d.weight.shape[1]
    cw = [mx.contiguous(m.conv1d.weight[:, i, 0]) for i in range(taps)]
    mx.eval(cw)
    step = n // (taps - 1)

    def f(x, cache):
        S = x.shape[1]
        if (S > 1 and not isinstance(cache, _State)) or x.shape[0] != 1 or cache is None or cache[2] is None or cache.lengths is not None:
            return orig(x, cache)
        full = mx.concatenate([cache[2], x], axis=1)
        rows = [full[:, i * step:i * step + S] for i in range(taps - 1)] + [x]
        cache[2] = full[:, 1:] if S == 1 else full  # 여러 개면 전체를 남겨 commit에서 자른다
        return nn.silu(_tree_sum([f32(a) * w for a, w in zip(rows, cw)])).astype(x.dtype)
    m._short_conv = f


class _State:
    """compile 안에서 PLE가 쓰는 캐시 흉내."""
    lengths = None

    def __init__(self, a):
        self.a = list(a)

    def __getitem__(self, i):
        return self.a[i]

    def __setitem__(self, i, v):
        self.a[i] = v


def apply(model):
    inner, layers = model.model, model.layers
    parts = []
    for l in layers:
        lin = l.layer_type == "linear_attention"
        if l.ple is not None:
            _ple_conv(l.ple)
        parts.append((_mixer(l.attn_hyper_connection), _deltanet(l.linear_attn) if lin else None,
                      _mixer(l.mlp_hyper_connection), _moe(l.mlp)))
    attn = {i: _attention(l.self_attn) for i, l in enumerate(layers) if l.layer_type == "full_attention"}
    mx.clear_cache()
    final, lm_head = _mixer(inner.hyper_connection_mixer), _single(model.lm_head)

    def mlp(i, h, x, g):
        h, x, g = parts[i][2](h, x, g)
        return h, parts[i][3](x), g

    def segment(prev, lin, nxt, residual=False):
        """full attention 사이 구간 하나. full attention만 KV cache 길이가 변해 compile에서 뺀다."""
        def f(h, x, g, ids, states):
            if prev is not None:
                h, x, g = mlp(prev, h, x, g)
            new = []
            for i, s in zip(lin, states):
                s = _State(s)
                hist = None
                if layers[i].ple is not None:
                    hist = mx.concatenate([s[3], ids ^ layers[i].ple.ple_embedding.eos_token_id], axis=1)
                    if x is not None:
                        h, x, g = _add(h, x, g), None, None
                    h = h + layers[i].ple(h.reshape(1, ids.shape[1], -1), ids, s).reshape(h.shape)
                h, x, g = parts[i][0](h, x, g)
                x, s[0], s[1] = parts[i][1](x, s[0], s[1])
                h, x, g = mlp(i, h, x, g)
                if hist is not None and ids.shape[1] > 1:
                    s[3] = hist
                new.append(s.a)
            if nxt is None and residual:
                h = _add(h, x, g)
                return lm_head(final(h)), h, None, new
            if nxt is None:
                return lm_head(final(h, x, g)), None, None, new
            return (*parts[nxt][0](h, x, g), new)
        return mx.compile(f)

    segs, start, prev = [], 0, None
    for a in [i for i, l in enumerate(layers) if l.layer_type == "full_attention"] + [None]:
        lin = list(range(start, len(layers) if a is None else a))
        segs.append((segment(prev, lin, a), lin, a))
        if a is not None:
            start, prev = a + 1, a

    tail = segment(prev, segs[-1][1], None, residual=True)

    def forward(inputs, cache, last):
        h = mx.repeat(inner.embed_tokens(inputs)[:, :, None], inner.hc, axis=2)
        x = g = None
        # 단일 캐시면 None(토큰 여러 개면 "causal"), 배치에서 1개만 남은 캐시면 왼쪽 패딩 마스크
        mask = create_attention_mask(inputs[..., None], cache=cache[inner.first_attention][0])
        news = []
        for f, lin, a in segs[:-1] + [(last, *segs[-1][1:])]:
            h, x, g, new = f(h, x, g, inputs, [list(cache[i].cache) for i in lin])
            news += zip(lin, new)
            if a is not None:
                x = attn[a](x, mask, cache[a])
                if last is tail:  # 추측 검증은 매번 결과를 기다리므로, 그래프를 만드는 동안 GPU를 먼저 돌린다
                    mx.async_eval(h, x, g)
        return h, x, news

    cls = type(model)

    class Fast(cls):
        def __call__(self, inputs, cache=None, input_embeddings=None):
            c0 = cache[inner.first_linear] if cache else None
            if (inputs.shape == (1, 1) and c0 is not None and c0.left_padding is not None
                    and c0.left_padding.max().item() <= 0):
                # BatchGenerator는 단독 요청에도 값이 0 이하인 패딩을 남긴다. 가릴 것이 없으므로 지운다.
                for i, l in enumerate(layers):
                    if l.layer_type == "linear_attention":
                        cache[i].left_padding = None
            if (inputs.shape != (1, 1) or c0 is None or c0[0] is None or input_embeddings is not None
                    or c0.lengths is not None or getattr(c0, "left_padding", None) is not None):
                return super().__call__(inputs, cache, input_embeddings)
            h, _, news = forward(inputs, cache, segs[-1][0])
            for i, s in news:
                for j, v in enumerate(s):
                    cache[i][j] = v
                cache[i].advance(1)
            return h

        def verify(self, inputs, cache):
            """추측 디코딩용. 토큰 1~4개를 한 번에 처리해 (logit, 잔차, commit)을 돌려준다. 단일 캐시만 지원한다.

            commit(m)을 불러야 캐시가 확정된다. 앞의 m개 토큰만 처리한 상태가 되고 나머지는 버려진다.
            """
            S = inputs.shape[1]
            logits, h, news = forward(inputs, cache, tail)

            def commit(m):
                for i, s in news:
                    c = cache[i]
                    if S > 1:
                        s = [s[0][:, m:m + c[0].shape[1]], s[1][m - 1]] + [v[:, m:m + c[j + 2].shape[1]] for j, v in enumerate(s[2:])]
                        s = [mx.contiguous(v) for v in s]
                    for j, v in enumerate(s):
                        c[j] = v
                    c.advance(m)
                for a in attn:
                    if S > m:
                        cache[a].trim(S - m)
            return logits, h, commit

    model.__class__ = Fast
    return model
