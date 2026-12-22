"""부작용 측정: Belebele 한국어/영어 독해(각 300문항)와 HumanEval(164문항). greedy, thinking off.

생성된 코드는 네트워크와 임시 폴더 밖 쓰기를 막은 sandbox-exec 안에서 실행한다.
"""
import sys; sys.path.insert(0, "scripts/mac")
if "--fp16" in sys.argv: import fast_qwen4  # mlx보다 먼저: 환경변수를 설정한다
import argparse, gzip, json, os, re, subprocess, sys, tempfile
from mlx_lm import load, batch_generate

p = argparse.ArgumentParser()
p.add_argument("--model", default="work/models/qwen4-8bit"); p.add_argument("--adapter-path"); p.add_argument("--out", required=True); p.add_argument("--n", type=int, default=300); p.add_argument("--fp16", action="store_true"); p.add_argument("--overlay")
a = p.parse_args()
model, tok = load(a.model, adapter_path=a.adapter_path)
if a.overlay: model.load_weights(a.overlay, strict=False)
if a.fp16: fast_qwen4.to_fp16(model)


def ask(qs, n):
    ids = [tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, return_dict=False, enable_thinking=False) for q in qs]
    return batch_generate(model, tok, ids, max_tokens=n, completion_batch_size=16, prefill_batch_size=1).texts


def run(code):
    with tempfile.TemporaryDirectory() as d:
        d = os.path.realpath(d); f = os.path.join(d, "t.py"); open(f, "w").write(code)
        prof = f'(version 1)(allow default)(deny network*)(deny file-write*)(allow file-write* (subpath "{d}") (literal "/dev/null"))'
        try:
            return subprocess.run(["sandbox-exec", "-p", prof, sys.executable, "-I", f], cwd=d, timeout=15, env={"TMPDIR": d, "PATH": "/usr/bin:/bin"},
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
        except subprocess.TimeoutExpired:
            return False


res, det = {}, {}
T = {"ko": ("kor_Hang", "다음 글을 읽고 질문에 답하세요.\n\n{p}\n\n질문: {q}\n{o}\n\n정답의 번호만 숫자 하나로 답하세요."),
     "en": ("eng_Latn", "Read the passage and answer the question.\n\n{p}\n\nQuestion: {q}\n{o}\n\nAnswer with the number of the correct option only.")}
for lang, (f, t) in T.items():
    R = [json.loads(l) for l in open(f"work/data/bench/{f}.jsonl")]
    R = sorted(R, key=lambda r: (r["link"], r["question_number"]))[:: max(1, len(R) // a.n)][: a.n]
    A = ask([t.format(p=r["flores_passage"], q=r["question"], o="\n".join(f"{i}. {r[f'mc_answer{i}']}" for i in range(1, 5))) for r in R], 12)
    ok = [(m := re.search(r"[1-4]", x)) is not None and m[0] == str(r["correct_answer_num"]) for x, r in zip(A, R)]
    res[f"belebele_{lang}"] = [sum(ok), len(ok)]; det[f"belebele_{lang}"] = ok
R = [json.loads(l) for l in gzip.open("work/data/bench/HumanEval.jsonl.gz", "rt")]
A = ask(["Complete the following Python function. Reply with the full function in one Python code block.\n\n```python\n" + r["prompt"] + "```" for r in R], 800)
ok = []
for r, x in zip(R, A):
    m = re.search(r"```(?:python)?\n(.*?)(?:```|\Z)", x, re.S); body = m[1] if m else x
    head = r["prompt"].split("def ")[0]
    ok.append(run(f"{head}\n{body}\n{r['test']}\ncheck({r['entry_point']})\n"))
res["humaneval"] = [sum(ok), len(ok)]; det["humaneval"] = ok
json.dump({"score": res, "detail": det}, open(a.out, "w")); print(json.dumps(res))
