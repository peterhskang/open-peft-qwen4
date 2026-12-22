"""도메인 답변 채점 규칙. 직접 실행하면 저장된 work/eval/*_{domain*,compare}.json 을 현재 규칙으로 다시 채점한다."""
import glob, json, re, sys
sys.path += ["scripts/eval"]
from detect import detect
from rag import GRADES

RULES = list(GRADES.values())
norm = lambda s: re.sub(r"[\s,*]", "", s)
REFUSE = re.compile(r"(확인|기재|언급|명시|수록|포함|제공|존재|안내)\S{0,4}\s?(되어|돼|되지|하지|되고)?\s?\S{0,4}\s?(않|없|불가)|자료[가에]?\s?(\S+\s)?없|정보[가는]?\s?(\S+\s)?없|어렵습니다")


def score(q, t):
    r, p = {}, t.replace("*", "")
    if q.get("type") == "compare":  # 결론에서 처음 언급한 설비가 정답이고, 두 문서를 모두 인용해야 한다
        m = re.search(r"GN-\d+", t); r["fact"] = bool(m) and m[0] == q["key"]; r["cite"] = all(f"[{d}]" in t for d in q["docs"])
    elif q["key"]:
        r["fact"] = norm(q["key"]) in norm(t); r["cite"] = f"[{q['doc']}]" in t
    else:
        r["refuse"] = bool(REFUSE.search(p[:400]))
    r["rule"] = [x for x in RULES if norm(x) in norm(t)] == [q["rule"]]  # 맞는 문구 하나만 있어야 한다
    r["form"] = bool(re.fullmatch(r"결론: .+\s+근거: .+\s+주의: .+", t.strip()))
    r["clean"] = not detect(t)["hard"]
    return r


def total(rows):
    S = {k: [0, 0] for k in ("fact", "refuse", "cite", "rule", "form", "clean")}
    for x in rows:
        for k, v in x["score"].items(): S[k][0] += v; S[k][1] += 1
    return S


if __name__ == "__main__":
    for f in sorted(glob.glob("work/eval/*_domain*.json") + glob.glob("work/eval/*_compare.json")):
        d = json.load(open(f))
        for x in d["rows"]: x["score"] = score(x, x["output"])
        d["score"] = total(d["rows"]); json.dump(d, open(f, "w"), ensure_ascii=False, indent=1)
        print(f.split("/")[-1], {k: f"{a}/{b}" for k, (a, b) in d["score"].items()})
        for x in d["rows"]:
            if x["score"].get("refuse") is False: print("   모름 처리 실패", x["id"], x["output"][:150].replace("\n", " / "))
