"""가상 사용 로그 생성. 사용자들이 두 설비를 비교하는 새 유형의 질문을 하고, 담당자가 답을 고쳐 준 상황이다."""
import itertools, json, random, re
from pathlib import Path
from build import units, split, RULE, OUT

R = random.Random(23); train = {u["code"] for u in split["train"]}; test = {u["code"] for u in split["test"]}
Q = {"pressure": ("{a}와 {b} 중 정격 압력이 더 높은 설비는 뭐야?", max, "정격 압력이 더 높습니다"), "temp": ("{a}와 {b} 중 더 높은 온도까지 운전할 수 있는 건?", max, "더 높은 온도까지 운전할 수 있습니다"),
     "cycle": ("{a}와 {b} 중 점검을 더 자주 해야 하는 건 어느 쪽이야?", min, "점검 주기가 더 짧습니다"), "warm": ("{a}와 {b} 중 예열이 더 짧은 설비는?", min, "예열 시간이 더 짧습니다")}
num = lambda s: float(re.search(r"[\d.]+", s)[0]); rows = {"train": [], "test": []}
for x, y in itertools.combinations(units, 2):
    if x["n"].rsplit(" ", 1)[0] != y["n"].rsplit(" ", 1)[0]: continue
    for f, (q, pick, say) in Q.items():
        if f in x["missing"] | y["missing"] or num(x["facts"][f]) == num(y["facts"][f]): continue
        w = pick((x, y), key=lambda u: num(u["facts"][f])); l = y if w is x else x; g = min((x["g"], y["g"]))  # 가 < 나 < 다, 더 엄격한 등급
        part = "train" if {x["code"], y["code"]} <= train else "test"
        rows[part].append(dict(id=f"{x['code']}-{y['code']}-{f}", type="compare", category="domain", question=q.format(a=x["n"], b=y["n"]), key=w["code"], doc=x["code"], docs=[x["code"], y["code"]],
            rule=RULE[g], answer=f"결론: {w['code']}의 {say}({w['facts'][f]} 대 {l['facts'][f]}).\n근거: [{x['code']}], [{y['code']}]\n주의: {g}등급. {RULE[g]}".replace("의 더 높은 온도", "이(가) 더 높은 온도")))
for k, n in (("train", 70), ("test", 80)): R.shuffle(rows[k]); rows[k] = rows[k][:n]
(OUT / "compare_test.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows["test"]))
log = []
for i, r in enumerate(rows["train"]):
    e = dict(id=f"log-{i:03d}", question=r["question"], correction=r["answer"], consent=True, reviewed=True)
    m = i % 10  # 실제 로그처럼 쓰면 안 되는 항목을 섞는다
    if m == 3: e["consent"] = False
    if m == 5: e["question"] += " 제 번호는 010-1234-5678이고 메일은 worker@example.com입니다."
    if m == 7: e["correction"] = e["correction"].replace("결론: ", "결론: 该设备 ")
    if m == 9: e["reviewed"] = False
    log.append(e)
(OUT / "usage_log.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in log))
print("로그", len(log), "비교 평가", len(rows["test"]))
