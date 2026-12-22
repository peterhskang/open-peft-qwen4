"""어댑터 적용 여부 확인: 같은 입력에서 어댑터 유무에 따른 logit 차이를 출력한다."""
import sys
import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.tuner.utils import load_adapters

model, tok = load("work/models/qwen4-8bit")
ids = mx.array([tok.apply_chat_template([{"role": "user", "content": sys.argv[2] if len(sys.argv) > 2 else "한국의 사계절을 설명해줘."}],
                add_generation_prompt=True, return_dict=False, enable_thinking=False)])
base = model(ids)[0, -1].astype(mx.float32); again = model(ids)[0, -1].astype(mx.float32); mx.eval(base, again)
model = load_adapters(model, sys.argv[1]); model.eval()
new = model(ids)[0, -1].astype(mx.float32)
b = [v for k, v in tree_flatten(model.parameters()) if k.endswith("lora_b")]
print(f"반복 실행 차이 {mx.abs(base-again).max().item():.4f}, 어댑터 차이 평균 {mx.abs(new-base).mean().item():.4f} 최대 {mx.abs(new-base).max().item():.4f}")
print(f"LoRA 모듈 {len(b)}개, lora_b가 0이 아닌 모듈 {sum(bool(mx.any(v != 0).item()) for v in b)}개")
