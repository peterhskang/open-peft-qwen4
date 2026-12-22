"""LoRA를 BF16 원본 텐서에 합친 뒤 한 번만 8bit로 양자화해, 바뀐 텐서만 덧씌우기 파일로 저장한다. repo 루트에서 실행.

  python scripts/mac/download_tensors.py lora ...            # BF16 원본 중 LoRA가 붙는 191개(3.58GB)
  python scripts/mac/merge_lora.py                           # work/models/qwen4-8bit-fix.safetensors(약 2GB)

쓸 때는 8bit 모델을 어댑터 없이 load한 뒤 model.load_weights(파일, strict=False). mlx_lm fuse와 달리 이미 양자화된
가중치를 다시 양자화하지 않고, 모델 전체(55GB)를 새로 저장하지도 않는다.
"""
import argparse, json
import mlx.core as mx

p = argparse.ArgumentParser()
p.add_argument("--model", default="work/models/qwen4-8bit"); p.add_argument("--bf16", default="work/models/qwen4-bf16-lora.safetensors")
p.add_argument("--adapter-path", default="work/adapters/langleak_lpfchan"); p.add_argument("--out", default="work/models/qwen4-8bit-fix.safetensors")
a = p.parse_args()
scale = json.load(open(a.adapter_path + "/adapter_config.json"))["lora_parameters"]["scale"]
lora, src = mx.load(a.adapter_path + "/adapters.safetensors"), mx.load(a.bf16)
where = json.load(open(a.model + "/model.safetensors.index.json"))["weight_map"]
shards = {f: mx.load(f"{a.model}/{f}") for f in set(where.values())}
old = {k.removeprefix("language_model."): shards[f][k] for k, f in where.items()}
f32 = lambda x: x.astype(mx.float32)
out, same, err, big = {}, 0, [], []
names = sorted(k[:-7] for k in lora if k.endswith(".lora_a"))
for n in names:
    w = src[(n if n in ("lm_head",) else n.replace("model.", "model.language_model.", 1)) + ".weight"]
    q = [old[f"{n}.{k}"] for k in ("weight", "scales", "biases")]
    group = w.shape[1] // q[1].shape[1]; bits = q[0].shape[1] * 32 // w.shape[1]
    # 무결성: 받은 원본을 그대로 양자화하면 기존 8bit와 (거의) 같아야 한다
    base = mx.quantize(w, group, bits)
    same += mx.array_equal(base[0], q[0]).item()
    d = mx.dequantize(*q, group, bits).astype(mx.float32)
    err.append((mx.linalg.norm(d - f32(w)) / mx.linalg.norm(f32(w))).item())
    delta = scale * (f32(lora[n + ".lora_a"]) @ f32(lora[n + ".lora_b"])).T
    m = f32(w) + delta
    new = mx.quantize(m, group, bits)
    big.append((mx.linalg.norm(mx.dequantize(*new, group, bits) - m) / mx.linalg.norm(delta)).item())
    out |= {f"{n}.weight": new[0], f"{n}.scales": new[1].astype(q[1].dtype), f"{n}.biases": new[2].astype(q[2].dtype)}
    mx.eval([out[f"{n}.{k}"] for k in ("weight", "scales", "biases")]); mx.clear_cache()
print(f"텐서 {len(names)}개, 원본 재양자화가 기존 8bit와 완전히 같은 것 {same}개, 기존 8bit의 상대 오차 최대 {max(err):.4f}")
print(f"양자화 오차 / LoRA 변화량: 중앙값 {sorted(big)[len(big) // 2]:.3f}, 최대 {max(big):.3f}")
assert max(err) < 0.02, "받은 원본이 8bit 모델과 맞지 않는다"
mx.save_safetensors(a.out, out, metadata={"format": "mlx", "adapter": a.adapter_path})
print("저장", a.out, f"{sum(x.nbytes for x in out.values()) / 1e9:.2f} GB")
