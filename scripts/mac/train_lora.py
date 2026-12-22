"""mlx_lm.lora 래퍼: Qwen4 gradient checkpoint 오류와 thinking 모드 렌더링을 보정하고, compile 끄기와 모듈 고정(FREEZE)을 추가한다."""
import mlx.core as mx
from mlx_lm import lora
from mlx_lm.models.qwen4_exp.layers import DecoderLayer
from mlx_lm.tuner.datasets import ChatDataset

# 1) 정수 token id를 미분 대상에서 제외 (mlx-lm PR #2207과 같은 수정)
_call = DecoderLayer.__call__


def _layer_call(self, h, *args, ids, **kwargs):
    return _call(self, h, *args, ids=mx.stop_gradient(ids), **kwargs)


DecoderLayer.__call__ = _layer_call


# 2) 추론이 없는 예시는 thinking off, 있는 예시는 on으로 렌더링
def _process(self, d):
    msgs = d[self.chat_key]
    kw = dict(
        tools=d.get("tools"),
        return_dict=False,
        enable_thinking=bool(msgs[-1].get("reasoning_content")),
    )
    tokens = self.tokenizer.apply_chat_template(msgs, **kw)
    if not self.mask_prompt:
        return tokens, 0
    prompt = self.tokenizer.apply_chat_template(
        msgs[:-1], add_generation_prompt=True, **kw
    )
    assert tokens[: len(prompt)] == prompt, "프롬프트 경계 불일치"
    return tokens, len(prompt)


ChatDataset.process = _process

# 4) FREEZE=lm_head 처럼 지정한 모듈은 학습하지 않는다. 시작값(이어받은 어댑터)을 그대로 저장 파일에 넣는다
#    출력층 LoRA는 어휘 24만 개 전체에 걸려 있어, 함께 학습하면 데이터에 없는 토큰까지 흔들린다
import os
from mlx.utils import tree_flatten
from mlx_lm.tuner import trainer as _trainer

_train = lora.train


def _train_frozen(model, optimizer, train_dataset, val_dataset=None, args=None, **kw):
    keys = [k for k in os.environ.get("FREEZE", "").split(",") if k]
    for name, m in model.named_modules():
        if any(name == k or name.endswith("." + k) for k in keys):
            m.freeze()
    kept = {k: v for k, v in tree_flatten(model.parameters()) if any(f"{x}.lora_" in k for x in keys)}
    out = _train(model, optimizer, train_dataset, val_dataset, args=args, **kw)
    if kept:
        f = str(args.adapter_file); w = mx.load(f); w.update(kept); mx.save_safetensors(f, w)
        print(f"고정한 모듈 {len(kept)}개 텐서를 {f}에 포함")
    return out


lora.train = _train_frozen

if __name__ == "__main__":
    # 3) compile은 입력 길이가 바뀔 때마다 수십 초씩 다시 추적하고 메모리도 더 쓴다
    mx.disable_compile()
    lora.main()
