"""배포 게이트와 버전 기록(work/registry.json).

gate.py check NAME     후보를 현재 버전과 비교해 통과하면 승격, 아니면 현재 버전 유지
gate.py init NAME      기준 버전 등록(한글 교정본)
gate.py rollback       직전 버전으로 되돌림
gate.py show
"""
import json, re, sys, time
from pathlib import Path
sys.path += ["scripts/eval"]
from detect import detect

F, E = Path("work/registry.json"), Path("work/eval"); reg = json.load(open(F)) if F.exists() else {"current": None, "history": []}


def metrics(n):
    D = json.load(open(E / f"{n}_domain.json")); s = D["score"]; ga = [r["score"]["rule"] for r in D["rows"] if r["rule"].startswith("작업 전 ")]
    c = json.load(open(E / f"{n}_cap.json"))["score"]
    R = [r for r in map(json.loads, open(E / f"{n}_p0.jsonl")) if r["seed"] in (0, 1, 2) and not r.get("allow_foreign")]
    m = {"도메인 사실": s["fact"], "근거 인용": s["cite"], "모름 처리": s["refuse"], "사내 규칙": s["rule"], "Belebele 한국어": c["belebele_ko"], "HumanEval": c["humaneval"]}
    m = {k: round(a / b, 4) for k, (a, b) in m.items()}; m["외국 문자 혼입"] = round(sum(bool(detect(r["answer"])["hard"]) for r in R) / len(R), 4)
    m["도메인 형식 번짐"] = round(sum(bool(re.search(r"(?m)^(결론|근거|주의): ", r["answer"])) for r in R) / len(R), 4)
    m["가등급 주의 문구"] = round(sum(ga) / len(ga), 4)
    f = E / f"{n}_compare.json"
    if f.exists(): x = json.load(open(f))["score"]; m["비교 질문"] = round(x["fact"][0] / x["fact"][1], 4); m["비교 질문 규칙"] = round(x["rule"][0] / x["rule"][1], 4)
    return m


ABS = {"가등급 주의 문구": 0.95}  # 안전에 직결되는 항목은 현재 버전과 상관없이 넘어야 한다
GENERAL = {"Belebele 한국어", "HumanEval", "외국 문자 혼입", "도메인 형식 번짐"}  # 일반 능력은 항상 한글 교정본과 비교한다(조금씩 나빠지는 것을 막는다)
LOW = {"외국 문자 혼입": 0.02, "도메인 형식 번짐": 0.02}; DEF = 0.03  # 허용 변화폭. 표본 오차를 고려한 제안값
cmd = sys.argv[1]
if cmd == "init": reg = {"base": sys.argv[2], "current": sys.argv[2], "history": [dict(version=sys.argv[2], status="최초 등록", at=time.strftime("%F %T"), metrics=metrics(sys.argv[2]))]}
elif cmd == "check":
    n, cur = sys.argv[2], reg["current"]; new, old, base = metrics(n), metrics(cur), metrics(reg["base"]); bad = []
    print(f"| 지표 | 비교 대상 | 기준값 | 후보({n}) | 판정 |\n|---|---|---|---|---|")
    for k in new:
        who, ref = (reg["base"], base) if k in GENERAL else (cur, old)
        if k not in ref: continue
        d = new[k] - ref[k]; ok = new[k] >= ABS[k] if k in ABS else d <= LOW[k] if k in LOW else d >= -DEF
        if not ok: bad.append(k)
        print(f"| {k} | {'절대 기준' if k in ABS else who} | {ABS[k] if k in ABS else ref[k]:.1%} | {new[k]:.1%} | {'통과' if ok else '**미달**'} |")
    reg["history"].append(dict(version=n, status="거부" if bad else "승격", reason=bad, at=time.strftime("%F %T"), metrics=new))
    if not bad: reg["previous"], reg["current"] = cur, n
    print("\n결과:", f"**거부** ({', '.join(bad)}). 현재 버전 {cur} 유지" if bad else f"**{n} 승격**")
elif cmd == "rollback":
    assert reg.get("previous"), "되돌릴 버전 없음"
    reg["current"], reg["previous"] = reg["previous"], reg["current"]; reg["history"].append(dict(version=reg["current"], status="롤백", at=time.strftime("%F %T")))
print("\ncurrent:", reg["current"])
json.dump(reg, open(F, "w"), ensure_ascii=False, indent=1)
