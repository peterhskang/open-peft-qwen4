"""기존 어댑터에서 이어 학습할 설정을 만든다. 초기값은 float32로 바꿔 저장한다(BF16이면 작은 갱신이 반올림으로 사라진다).

python scripts/mac/stack_config.py --init work/adapters/X --data DIR --out work/adapters/Y --iters 288
"""
import argparse, json
from pathlib import Path
import mlx.core as mx
import yaml

p = argparse.ArgumentParser()
p.add_argument("--init", required=True); p.add_argument("--data", required=True); p.add_argument("--out", required=True)
p.add_argument("--iters", type=int, required=True); p.add_argument("--lr", type=float, default=1e-4); p.add_argument("--accum", type=int, default=4)
a = p.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
w = mx.load(str(Path(a.init) / "adapters.safetensors"))
mx.save_safetensors(str(out / "init.safetensors"), {k: v.astype(mx.float32) for k, v in w.items()})
c = yaml.safe_load(open("configs/mac/lora-ko.yaml")); steps = a.iters // a.accum
c.update(model="work/models/qwen4-8bit", data=a.data, adapter_path=a.out, iters=a.iters, grad_accumulation_steps=a.accum, learning_rate=a.lr,
         lr_schedule=dict(name="cosine_decay", warmup=max(2, steps // 12), arguments=[a.lr, steps - max(2, steps // 12), a.lr / 10]),
         max_seq_length=1024, steps_per_report=16, steps_per_eval=max(48, a.iters // 4), val_batches=24, save_every=a.iters,
         resume_adapter_file=str(out / "init.safetensors"), lora_parameters=json.load(open(Path(a.init) / "adapter_config.json"))["lora_parameters"])
yaml.safe_dump(c, open(out / "train.yaml", "w"), sort_keys=False, allow_unicode=True)
print("saved", out / "train.yaml", "updates", steps)
