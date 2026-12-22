"""PEFT/GGUF LoRA를 mlx-lm 어댑터로 변환한다. 여러 개를 주면 하나로 합친다(변화량의 합과 수학적으로 같다).

python scripts/mac/convert_adapter.py --out work/adapters/kococoa work/adapters_src/kococoa [...]
배율은 lora_b에 미리 곱하고 scale=1로 저장한다. rank가 다른 모듈은 0으로 채워 맞춘다.
"""
import argparse, json, math
from pathlib import Path
import mlx.core as mx

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("src", nargs="+")
a = p.parse_args()


def peft(d):
    c = json.load(open(d / "adapter_config.json"))
    w = mx.load(str(d / "adapter_model.safetensors"))
    for k in [k for k in w if k.endswith(".lora_A.weight")]:
        name = k[len("base_model.model."):-len(".lora_A.weight")].replace("model.language_model.", "model.")
        leaf = lambda pat, default: next((v for q, v in (pat or {}).items() if name == q or name.endswith("." + q)), default)
        A, B = w[k], w[k.replace("lora_A", "lora_B")]
        r, alpha = leaf(c.get("rank_pattern"), c["r"]), leaf(c.get("alpha_pattern"), c["lora_alpha"])
        assert A.shape[0] == r == B.shape[1], (name, A.shape, B.shape, r)
        yield name, A, B, alpha / (math.sqrt(r) if c.get("use_rslora") else r)


def gguf(f):
    w, meta = mx.load(str(f), return_metadata=True)
    alpha = float(meta["adapter.lora.alpha"].item())
    for k in [k for k in w if k.endswith(".lora_a")]:
        assert k == "output.weight.lora_a", f"출력층 LoRA만 지원: {k}"
        A, B = w[k], w[k.replace("lora_a", "lora_b")]
        if A.shape[0] > A.shape[1]:
            A, B = A.T, B.T
        yield "lm_head", A, B, alpha / A.shape[0]


mods = {}
for s in map(Path, a.src):
    n = 0
    for name, A, B, scale in (gguf(s) if s.suffix == ".gguf" else peft(s)):
        mods.setdefault(name, []).append((A.astype(mx.float32).T, B.astype(mx.float32).T * scale)); n += 1
    print(f"{s}: {n} modules")
R = max(sum(x.shape[1] for x, _ in v) for v in mods.values())
out, keys = {}, set()
for name, v in mods.items():
    A, B = mx.concatenate([x for x, _ in v], 1), mx.concatenate([y for _, y in v], 0)
    pad = R - A.shape[1]
    out[name + ".lora_a"] = mx.pad(A, [(0, 0), (0, pad)]).astype(mx.bfloat16)
    out[name + ".lora_b"] = mx.pad(B, [(0, pad), (0, 0)]).astype(mx.bfloat16)
    keys.add(name.split(".", 3)[3] if name.startswith("model.layers.") else name)
d = Path(a.out); d.mkdir(parents=True, exist_ok=True)
mx.save_safetensors(str(d / "adapters.safetensors"), out)
json.dump({"fine_tune_type": "lora", "num_layers": -1, "lora_parameters": {"rank": R, "scale": 1.0, "dropout": 0.0, "keys": sorted(keys)},
           "source": a.src}, open(d / "adapter_config.json", "w"), indent=1)
print(f"saved {d}: {len(mods)} modules, rank {R}, keys {sorted(keys)}")
