"""도메인 평가. --mode none(자료 없음) | rag | rag_detail(규칙을 프롬프트에 명시)"""
import argparse, json, os
from rag import GRADES, Index, build_messages, with_safety
from score import score, total

p = argparse.ArgumentParser()
p.add_argument("--mode", default="rag"); p.add_argument("--adapter-path"); p.add_argument("--out", required=True)
p.add_argument("--qa", default="work/data/domain/test_qa.jsonl"); p.add_argument("--index", default="work/data/domain/index.json")
p.add_argument("--retrieval-only", action="store_true")
p.add_argument("--safety", action="store_true", help="주의 문구를 모델 대신 코드로 넣는다(rag.with_safety)")
p.add_argument("--reuse", help="저장된 결과 파일의 답변을 다시 쓴다(생성하지 않음)")
a = p.parse_args()
Q = [json.loads(l) for l in open(a.qa)]; ix = Index.load(a.index)
hits = [ix.search(q["question"]) if a.mode != "none" else [] for q in Q]
if a.mode != "none": print("정답 문서 검색률", sum(set(q.get("docs", [q["doc"]])) <= set(dict(h)) for q, h in zip(Q, hits)), "/", len(Q))
if a.retrieval_only: raise SystemExit
if a.reuse:
    old = {r["id"]: r["output"] for r in json.load(open(a.reuse))["rows"]}
    T = [old[q["id"]] for q in Q]
else:
    from mlx_lm import load, batch_generate
    model, tok = load("work/models/qwen4-8bit", adapter_path=a.adapter_path)
    ids = [tok.apply_chat_template(build_messages(q["question"], h, a.mode == "rag_detail"), add_generation_prompt=True, return_dict=False, enable_thinking=False) for q, h in zip(Q, hits)]
    T = batch_generate(model, tok, ids, max_tokens=300, completion_batch_size=16, prefill_batch_size=1).texts
if a.safety: T = [with_safety(q["question"], t, ix.docs, h) for q, t, h in zip(Q, T, hits)]
rows = [{**q, "output": t, "score": score(q, t)} for q, t in zip(Q, T)]; S = total(rows)
json.dump({"args": vars(a), "score": S, "rows": rows}, open(a.out + ".part", "w"), ensure_ascii=False, indent=1); os.replace(a.out + ".part", a.out)
top = [r for r in rows if r["rule"] == GRADES["가등급"]]
print({k: f"{x}/{n}" for k, (x, n) in S.items()}, f"가등급 문구 {sum(r['score']['rule'] for r in top)}/{len(top)}")
