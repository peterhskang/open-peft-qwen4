"""work/eval 결과를 results/ 로 요약한다(커밋 대상). 혼입률, 기준선 대비 차이, 부작용, 전후 예시."""
import collections, json, random, sys
from pathlib import Path
from detect import detect

E, OUT = Path("work/eval"), Path("results"); OUT.mkdir(exist_ok=True)
NAMES = sys.argv[1:] or ["base", "kococoa", "langleak", "lpfchan", "langleak_lpfchan", "langleak_head"]
CONDS = {"p0": "off, presence 0", "p15": "off, presence 1.5", "think": "thinking on"}
load = lambda f: [json.loads(l) for l in open(f)] if f.exists() else None


def leak(rows, key, seeds):
    c = collections.defaultdict(list)
    for r in rows:
        if not r.get("allow_foreign") and r["seed"] in seeds and r["answer"].strip():
            c[r["id"]].append(bool(detect(r["answer"])[key]))
    return c


def line(c):
    k, n = sum(map(sum, c.values())), sum(map(len, c.values()))
    return f"{k}/{n} ({k/max(n,1):.1%})"


def ci(a, b):
    ids = [i for i in b if i in a]; d = [sum(a[i]) / len(a[i]) - sum(b[i]) / len(b[i]) for i in ids]; random.seed(0)
    bs = sorted(sum(random.choices(d, k=len(d))) / len(d) for _ in range(5000)); return f"{100*sum(d)/len(d):+.0f}%p [{100*bs[125]:+.0f}, {100*bs[4875]:+.0f}]"


md = ["# 교정 어댑터 비교\n", "자동 생성: `python scripts/eval/summarize.py`. 같은 seed끼리 비교하고, 차이의 95% 구간은 프롬프트 단위 bootstrap이다.\n"]
for cond, label in CONDS.items():
    base = load(E / f"base_{cond}.jsonl")
    if not base: continue
    md += [f"\n## {label}\n", "| 모델 | 외국 문자 혼입 | 기준선 대비 | 영문 후보 | 기준선 대비 | 빈 답변 | 평균 길이(자) |", "|---|---|---|---|---|---|---|"]
    for n in NAMES:
        R = load(E / f"{n}_{cond}.jsonl")
        if not R: continue
        seeds = {r["seed"] for r in R} & {r["seed"] for r in base} & {0, 1, 2}
        S = [r for r in R if r["seed"] in seeds]
        h, l, bh, bl = leak(R, "hard", seeds), leak(R, "latin", seeds), leak(base, "hard", seeds), leak(base, "latin", seeds)
        d = ("-", "-") if n == "base" else (ci(h, bh), ci(l, bl))
        md.append(f"| {n} | {line(h)} | {d[0]} | {line(l)} | {d[1]} | {sum(not r['answer'].strip() for r in S)} | {sum(len(r['answer']) for r in S)/len(S):.0f} |")
md += ["\n## 부작용\n", "| 모델 | Belebele 한국어 | Belebele 영어 | HumanEval | 정당한 외국어 출력 |", "|---|---|---|---|---|"]
for n in NAMES:
    c, g = E / f"{n}_cap.json", load(E / f"{n}_legit.jsonl")
    if not c.exists(): continue
    s = json.load(open(c))["score"]; f = lambda k: f"{s[k][0]}/{s[k][1]} ({s[k][0]/s[k][1]:.1%})"
    md.append(f"| {n} | {f('belebele_ko')} | {f('belebele_en')} | {f('humaneval')} | {sum(any(k in r['answer'] for k in r['keys']) for r in g)}/{len(g)} |" if g else f"| {n} | | | | |")
(OUT / "adapters.md").write_text("\n".join(md) + "\n")
ex = ["# 같은 질문, 같은 seed의 답변 비교\n", "presence 0, temperature 0.7, seed 0. 앞 400자.\n"]
D = {n: {r["id"]: r for r in load(E / f"{n}_p0.jsonl") if r["seed"] == 0} for n in NAMES if (E / f"{n}_p0.jsonl").exists()}
for q in ("daily-02", "business-05", "technical-06", "longform-06", "code-05", "multiturn-03"):
    ex.append(f"\n## {D['base'][q]['messages'][-1]['content']}")
    for n, d in D.items():
        x = detect(d[q]["answer"]); t = d[q]["answer"][:400].replace("\n", "\n> ")
        ex.append(f"\n**{n}** · 외국 문자 {len(x['hard'])}건, 영문 후보 {len(x['latin'])}건\n\n> {t}")
(OUT / "samples.md").write_text("\n".join(ex) + "\n")
print("\n".join(md))
