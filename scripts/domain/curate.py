"""사용 로그 선별: 동의, 검수, 개인정보 제거, 혼입 검사 → 새 데이터 + replay(기존 데이터) + 능력 보존 데이터로 학습셋을 만든다."""
import collections, hashlib, json, random, re, sys
from pathlib import Path
sys.path += ["scripts/eval"]
from detect import detect
from rag import Index, build_messages

D, O = Path("work/data/domain"), Path("work/data/batch1"); O.mkdir(parents=True, exist_ok=True)
PII = [(re.compile(r"\d{6}-\d{7}"), "[주민번호]"), (re.compile(r"01\d-?\d{3,4}-?\d{4}"), "[전화번호]"), (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[이메일]")]
ix = Index.load(D / "index.json"); why = collections.Counter(); new = []
for l in open(D / "usage_log.jsonl"):
    e = json.loads(l)
    if not e["consent"]: why["동의 없음"] += 1; continue
    if not e["reviewed"]: why["미검수"] += 1; continue
    if detect(e["correction"])["hard"]: why["외국 문자 혼입"] += 1; continue
    q = e["question"]
    for p, t in PII: q = p.sub(t, q)
    why["개인정보 가림"] += q != e["question"]; why["채택"] += 1
    new.append(dict(messages=build_messages(q, ix.search(q)) + [dict(role="assistant", content=e["correction"])]))
# replay는 위험 등급별로 같은 수를 뽑는다. 가등급이 드물어 평균 지표와 loss에 가려졌기 때문이다
R = random.Random(5); by = collections.defaultdict(list); grade = lambda m: re.search(r"주의: (.)등급", m["messages"][-1]["content"])[1]
for m in map(json.loads, open(D / "train.jsonl")): by[grade(m)].append(m)
hold = re.search(r"근거: \[(.+?)\]", next(m for m in by["가"] if "[" in m["messages"][-1]["content"].split("근거:")[1])["messages"][-1]["content"])[1]
unit = next(json.loads(l)["question"].split(" GN-")[0] for l in open(D / "train_qa.jsonl") if json.loads(l)["doc"] == hold) + " " + hold
is_hold = lambda m: unit in m["messages"][1]["content"].rsplit("질문:", 1)[1]
valid = [m for m in by["가"] if is_hold(m)]; by["가"] = [m for m in by["가"] if not is_hold(m)]  # 가등급 설비 하나는 검증용으로 뺀다
new = [m for m in new if hold not in m["messages"][1]["content"].rsplit("질문:", 1)[1]]
n = min(2 * len(new) // 3, *map(len, by.values()))
dom = new + [m for g in sorted(by) for m in R.sample(by[g], n)]
keep = [json.loads(l) for l in open("work/data/retention.jsonl")]; R.shuffle(keep); vk, keep = keep[:16], keep[16:]  # 능력 보존 데이터
rows = dom + keep; R.shuffle(rows)
text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows); (O / "train.jsonl").write_text(text)
(O / "valid.jsonl").write_text("".join(json.dumps(m, ensure_ascii=False) + "\n" for m in valid + vk) + (D / "valid.jsonl").read_text())
m = dict(counts=dict(why), new=len(new), replay=len(dom) - len(new), retention=len(keep), grades=dict(collections.Counter(map(grade, dom))), valid_hold=unit, sha256=hashlib.sha256(text.encode()).hexdigest())
json.dump(m, open(O / "manifest.json", "w"), ensure_ascii=False, indent=1); print(json.dumps(m, ensure_ascii=False))
