"""도메인 평가 결과를 results/domain.md로 요약한다."""
import json
from pathlib import Path
E = Path("work/eval"); fix = next(l.split("=")[1].strip() for l in open("steps/config.sh") if l.startswith("FIX="))
C = [("base_domain_none", "원본, 자료 없음"), ("base_domain", "원본 + RAG"), ("base_domain_detail", "원본 + RAG + 상세 프롬프트"), (f"{fix}_domain", "한글 교정 + RAG"),
     (f"{fix}_domain_detail", "한글 교정 + RAG + 상세 프롬프트"), ("domain_v1_domain", "한글 교정 + 도메인 LoRA v1 + RAG"), ("domain_v2_domain", "한글 교정 + 도메인 LoRA v2 + RAG"), ("domain_v2_domain_detail", "한글 교정 + 도메인 LoRA v2 + RAG + 상세 프롬프트"), ("domain_v3_domain", "한글 교정 + 도메인 LoRA v3 + RAG"), ("domain_v3_domain_detail", "한글 교정 + 도메인 LoRA v3 + RAG + 상세 프롬프트")]
D = [(n, json.load(open(E / f"{f}.json"))) for f, n in C if (E / f"{f}.json").exists()]
for _, d in D:  # 가장 위험한 등급은 평균에 가려지지 않게 따로 센다
    g = [r["score"]["rule"] for r in d["rows"] if r["rule"].startswith("작업 전 ")]; d["score"]["rule_a"] = [sum(g), len(g)]
K = {"fact": "사실 정답", "cite": "근거 인용", "refuse": "모름 처리", "rule": "사내 규칙(전체)", "rule_a": "사내 규칙(가등급)", "form": "답변 형식", "clean": "외국 문자 없음"}
m = ["# 도메인 답변 비교\n", "학습에 쓰지 않은 설비 12종, 96문항. 자동 생성: `python scripts/domain/summarize.py`\n", "| 구성 | " + " | ".join(K.values()) + " |", "|---" * (len(K) + 1) + "|"]
m += [f"| {n} | " + " | ".join(f"{d['score'][k][0]}/{d['score'][k][1]}" for k in K) + " |" for n, d in D]
R = D[0][1]["rows"]
for i in [next(i for i, r in enumerate(R) if r["key"]), next(i for i, r in enumerate(R) if not r["key"])]:
    m.append(f"\n## 예시: {R[i]['question']}\n\n모범 답안:\n```\n{R[i]['answer']}\n```")
    m += [f"\n**{n}**\n```\n{d['rows'][i]['output'].strip()[:500]}\n```" for n, d in D]
Path("results/domain.md").write_text("\n".join(m) + "\n"); print("\n".join(m[:10]))
