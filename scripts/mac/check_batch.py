"""서버와 같은 BatchGenerator에서 빠른 경로가 맞는지 확인한다. repo 루트에서 실행.

길이가 다른 요청 2개를 함께 돌려 짧은 답변이 먼저 끝나게 한다. 남은 요청은 왼쪽 패딩이 있는 배치 캐시에서
빠른 경로를 탄다. 모든 단계의 logprob을 원래 경로와 비교한다. 문맥이 2,048토큰을 넘는 경우와
단독 요청(solo)도 본다. 속도가 오르지 않으면 빠른 경로를 타지 않은 것이다.
"""
import sys
import time

sys.path.insert(0, "scripts/mac")
import fast_qwen4  # noqa: E402
import mlx.core as mx  # noqa: E402
from mlx_lm import load  # noqa: E402
from mlx_lm.generate import BatchGenerator  # noqa: E402

model, tok = load("work/models/qwen4-8bit", adapter_path="work/adapters/langleak_lpfchan")
enc = lambda t: tok.apply_chat_template([{"role": "user", "content": t}], add_generation_prompt=True,
                                        return_dict=False, enable_thinking=False)
rule = "제{}조 설비 담당자는 작업 전에 압력계와 온도계를 확인하고 이상이 있으면 관리자에게 보고한다.\n"
SHORT = enc("한국의 사계절을 자세히 설명해줘.")
CASES = {"solo": [SHORT],
         "short": [SHORT, enc("".join(rule.format(i) for i in range(12)) + "한 문장으로 요약해줘.")],
         "long": [enc("".join(rule.format(i) for i in range(90)) + "핵심을 정리해줘."),
                  enc("".join(rule.format(i) for i in range(110)) + "한 문장으로 요약해줘.")]}
N = 150


def run(prompts, forced=None):
    """첫 요청은 N토큰, 둘째는 20토큰. forced가 있으면 첫 요청에 그 토큰을 강제로 넣는다."""
    step = [0]

    def force(tokens, logits):
        i, step[0] = step[0], step[0] + 1
        lps.append((logits - mx.logsumexp(logits, -1, keepdims=True)).astype(mx.float32).reshape(-1))
        if forced is None or i >= len(forced):
            return logits
        return mx.where(mx.arange(logits.shape[-1]) == forced[i], 0.0, -mx.inf)[None]
    lps, out, times = [], [], []
    g = BatchGenerator(model, completion_batch_size=8, prefill_batch_size=8)
    uids = g.insert(prompts, [N, 20][:len(prompts)], logits_processors=[[force], []][:len(prompts)])
    while len(out) < N:
        for r in g.next()[1]:
            if r.uid == uids[0]:
                out.append(r.token)
                times.append(time.perf_counter())
    g.close()
    lps = mx.stack(lps[:N])
    mx.eval(lps)
    return out, lps, (N - 26) / (times[-1] - times[25])


def compare(a, b, lo):
    kl = (mx.exp(a) * (a - b)).sum(-1)[lo:]
    return f"KL {kl.mean().item():.4f} (max {kl.max().item():.3f}), 1순위 일치 {(a.argmax(-1) == b.argmax(-1))[lo:].mean().item():.1%}"


ref = {}
for name, p in CASES.items():
    out, _, _ = run(p)
    _, a, speed = run(p, out)
    full = model(mx.array(p[0] + out[:-1])[None])[0, len(p[0]) - 1:].astype(mx.float32)
    ref[name] = (out, a, full - mx.logsumexp(full, -1, keepdims=True), speed)
    mx.eval(ref[name][2])
fast_qwen4.apply(model)
for name, p in CASES.items():
    out, a, full, slow = ref[name]
    _, b, speed = run(p, out)
    print(f"{name} (문맥 {len(p[0])}, 함께 넣은 요청 {[len(x) for x in p[1:]]}): 26토큰 이후 {slow:.1f} -> {speed:.1f} tok/s")
    print("  원래 vs 빠른 경로:", compare(a, b, 25))
    print("  기준 잡음       :", compare(a, full, 25), flush=True)
