"""무작위 가중치로 실제 크기의 양자화 Qwen4를 만들어 학습 메모리와 속도를 잰다(다운로드 불필요, 품질은 알 수 없음).

repo 루트에서: python scripts/mac/bench_train.py --seq 512
--tiny DIR 은 같은 구조의 초소형 모델을 DIR에 저장한다(코드 경로 확인용).
"""
import argparse, json, random, shutil, time
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import yaml
from mlx.utils import tree_flatten, tree_unflatten
import train_lora  # noqa: F401  checkpoint 패치 적용
from mlx_lm.models.qwen4_exp.config import ModelArgs
from mlx_lm.models.qwen4_exp.model import Model
from mlx_lm.tuner.trainer import TrainingArgs, TrainingCallback, train
from mlx_lm.tuner.utils import linear_to_lora_layers

p = argparse.ArgumentParser()
p.add_argument("--config", default="configs/mac/qwen4_text_config.json")
p.add_argument("--lora", default="configs/mac/lora-ko.yaml")
p.add_argument("--seq", type=int, default=512)
p.add_argument("--bits", type=int, default=8)
p.add_argument("--iters", type=int, default=6)
p.add_argument("--limit-gb", type=float, default=90)
p.add_argument("--lens", help="쉼표 구분 길이 목록. 길이가 섞인 데이터를 흉내 낸다")
p.add_argument("--tiny")
a = p.parse_args()
mx.set_memory_limit(int(a.limit_gb * 1e9))
mx.random.seed(0)

cfg = json.load(open(a.config))
if a.tiny:
    cfg["text_config"].update(
        hidden_size=128, num_attention_heads=4, num_key_value_heads=2, head_dim=32, num_experts=8, num_experts_per_tok=2,
        moe_intermediate_size=64, shared_expert_intermediate_size=64, linear_num_key_heads=4, linear_num_value_heads=4,
        linear_key_head_dim=32, linear_value_head_dim=32, hc_lowrank=64, indexer_head_dim=32,
        ngram_vocab_size_base=1000, ple_embed_dim=1024)
model = Model(ModelArgs.from_dict(cfg))
if a.tiny:
    model.set_dtype(mx.bfloat16)
    nn.quantize(model, 64, a.bits, class_predicate=lambda k, m: hasattr(m, "to_quantized") and model.quant_predicate(k, m))
    out = Path(a.tiny); out.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out / "model.safetensors"), dict(tree_flatten(model.parameters())), metadata={"format": "mlx"})
    cfg["quantization"] = {"group_size": 64, "bits": a.bits}
    json.dump(cfg, open(out / "config.json", "w"))
    for f in Path("work/models/qwen4-tokenizer").glob("*.*"):
        if f.is_file(): shutil.copy(f, out)
    raise SystemExit(f"saved {out}")

nn.quantize(model, 64, a.bits, class_predicate=lambda k, m: hasattr(m, "to_quantized") and model.quant_predicate(k, m))
# 지연 평가된 BF16 원본을 만들지 않고, 양자화된 모양 그대로 무작위 값을 채운다
flat = dict(tree_flatten(model.parameters()))
new = {}
for k, v in flat.items():
    if v.dtype == mx.uint32:
        new[k] = mx.random.randint(0, 2**31 - 1, v.shape).astype(mx.uint32)
    elif k.endswith(".scales"):
        new[k] = mx.full(v.shape, 0.12 / 2**a.bits, mx.bfloat16)
    elif k.endswith(".biases"):
        new[k] = mx.full(v.shape, -0.06, mx.bfloat16)
    else:
        new[k] = v.astype(mx.bfloat16) if mx.issubdtype(v.dtype, mx.floating) and "A_log" not in k and "dt_bias" not in k else v
del flat
model.update(tree_unflatten(list(new.items())))
for v in new.values():
    mx.eval(v)
new.clear(); mx.clear_cache()
base = mx.get_active_memory() / 1e9
print(f"weights {base:.1f} GB, build peak {mx.get_peak_memory()/1e9:.1f} GB", flush=True)

y = yaml.safe_load(open(a.lora))
model.freeze()
linear_to_lora_layers(model, len(model.layers), y["lora_parameters"])
n = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
print(f"trainable {n/1e6:.1f}M, tensors {len(tree_flatten(model.trainable_parameters()))}", flush=True)

random.seed(0)
lens = [int(x) for x in a.lens.split(",")] if a.lens else [a.seq]
data = [([random.randrange(1000, 240000) for _ in range(n)], 1) for n in lens for _ in range(4)]


class CB(TrainingCallback):
    def on_train_loss_report(self, i):
        print(json.dumps({"seq": a.seq, **{k: round(float(v), 3) for k, v in i.items()}}), flush=True)


mx.reset_peak_memory()
train(model, optim.AdamW(5e-5), data, args=TrainingArgs(
    batch_size=1, iters=a.iters, steps_per_report=1, steps_per_save=10**6, max_seq_length=a.seq,
    adapter_file="work/tmp/bench_adapters.safetensors", grad_checkpoint=True, grad_accumulation_steps=2), training_callback=CB())
print(f"DONE seq={a.seq} train peak {mx.get_peak_memory()/1e9:.1f} GB (weights {base:.1f})")
