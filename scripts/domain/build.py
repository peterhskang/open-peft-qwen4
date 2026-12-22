"""가상 도메인 생성: '가온누리설비'의 설비 매뉴얼 60종과 질문/모범 답안. 실제 회사나 설비와 무관하다.

학습 42종, 검증 6종, 평가 12종으로 문서 단위로 나눈다. 같은 seed면 항상 같은 결과가 나온다.
사내 규칙(답변 형식, 위험 등급별 주의 문구)은 매뉴얼에 적혀 있지 않다. 프롬프트로 알려주거나 LoRA로 배워야 한다.
"""
import json, random
from pathlib import Path
from rag import Index, build_messages

R = random.Random(2026)
OUT = Path("work/data/domain"); (OUT / "docs").mkdir(parents=True, exist_ok=True)
KINDS = ["유압 프레스", "원심 펌프", "공기 압축기", "컨베이어", "사출 성형기", "냉각기", "집진기", "혼합기", "열처리로", "포장기"]
RULE = {"가": "작업 전 전원을 차단하고 2인 1조로 작업하세요.", "나": "보호 장갑과 보안경을 착용하세요.", "다": "작업 후 점검 일지에 기록하세요."}
DEPT = ["설비보전팀", "생산기술팀", "공정관리팀", "안전환경팀", "동력팀"]
OIL = ["청록 32호유", "청록 46호유", "백운 68호유", "백운 100호유", "한솔 합성유"]
PART = ["흡입 여과망", "밀봉 고리", "구동 벨트", "압력 감지기", "냉각 날개", "제어 기판"]
FIELDS = {  # 이름: (질문, 매뉴얼 문장, 답 문장, 값 생성)
    "pressure": ("{n}의 정격 압력은 얼마야?", "정격 압력은 {v}이며, 이 값을 넘겨 운전하지 않는다.", "정격 압력은 {v}입니다.", lambda: f"{R.randint(4, 95)/10:.1f} MPa"),
    "temp": ("{n}은 몇 도까지 운전할 수 있어?", "허용 운전 온도는 최고 {v}이다. 초과하면 자동으로 정지한다.", "최고 {v}까지 운전할 수 있습니다.", lambda: f"{R.randint(41, 98)}도"),
    "cycle": ("{n} 정기 점검은 얼마마다 해야 해?", "정기 점검은 운전 {v}마다 실시한다.", "정기 점검은 운전 {v}마다 합니다.", lambda: f"{R.randint(3, 48)*50}시간"),
    "oil": ("{n}에는 어떤 윤활유를 써야 해?", "윤활유는 {v}만 사용한다. 다른 제품과 섞지 않는다.", "{v}를 사용합니다.", lambda: R.choice(OIL)),
    "dept": ("{n}에 문제가 생기면 어느 부서에 연락해야 해?", "고장 접수와 수리는 {v}에서 담당한다.", "{v}에 연락하면 됩니다.", lambda: R.choice(DEPT)),
    "part": ("{n}에서 가장 자주 교체하는 부품은 뭐야?", "주요 소모품은 {v}이며, 예비품을 두 개 이상 보관한다.", "가장 자주 교체하는 부품은 {v}입니다.", lambda: R.choice(PART)),
    "alarm": ("{n}에서 경보 {c}가 뜨면 어떻게 해?", "경보 {c}는 {v} 신호이다. 표시되면 즉시 운전을 멈추고 원인을 제거한다.", "경보 {c}는 {v} 신호이므로 즉시 운전을 멈추고 원인을 제거해야 합니다.", lambda: R.choice(["과부하", "냉각수 부족", "압력 이상", "회전 불균형", "온도 초과"])),
    "warm": ("{n} 예열은 얼마나 해야 해?", "가동 전 예열 시간은 {v}이다.", "가동 전에 {v} 동안 예열합니다.", lambda: f"{R.randint(2, 11)*5}분"),
}
SEC = {"제원": ["pressure", "temp"], "점검과 소모품": ["cycle", "oil", "part"], "운전": ["warm", "alarm"], "관리": ["dept"]}

units, ix = [], Index()
for i in range(60):
    k = KINDS[i % 10]; code = f"GN-{200 + 10*(i % 10) + i//10}"; n = f"{k} {code}"
    facts = {f: FIELDS[f][3]() for f in FIELDS}; missing = set(R.sample(sorted(set(FIELDS) - {"pressure"}), 2)); c = f"E{R.randint(10, 99)}"; g = R.choice("가나다")
    txt = [f"# {n} 매뉴얼\n"]
    for s, fs in SEC.items():
        body = " ".join(FIELDS[f][1].format(v=facts[f], c=c) for f in fs if f not in missing)
        if s == "관리": body = (body + f" 이 설비의 위험 등급은 {g}등급이다.").strip()
        if body: txt.append(f"## {s}\n{body}\n")
    (OUT / "docs" / f"{code}.md").write_text("\n".join(txt)); ix.upsert(code, "\n".join(txt))
    units.append(dict(code=code, n=n, facts=facts, missing=missing, c=c, g=g))
ix.save(OUT / "index.json")


def item(u, f):
    q, _, a, _ = FIELDS[f]; miss = f in u["missing"]; v = u["facts"][f]
    concl = "자료에서 확인되지 않습니다." if miss else a.format(v=v, c=u["c"])
    ans = f"결론: {concl}\n근거: {'관련 내용 없음' if miss else '[' + u['code'] + ']'}\n주의: {u['g']}등급. {RULE[u['g']]}"
    return dict(id=f"{u['code']}-{f}", category="domain", question=q.format(n=u["n"], c=u["c"]), key=None if miss else v, doc=u["code"], rule=RULE[u["g"]], answer=ans)


R2 = random.Random(11); order = units[:]; R2.shuffle(order)
split = {"train": order[:42], "valid": order[42:48], "test": order[48:]}
for s, us in split.items():
    rows = [item(u, f) for u in us for f in FIELDS]; R2.shuffle(rows)
    (OUT / f"{s}_qa.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    if s != "test":  # 실제 검색 결과(정답 문서 + 방해 문서)를 그대로 넣어 학습한다
        rows = [dict(messages=build_messages(r["question"], ix.search(r["question"])) + [dict(role="assistant", content=r["answer"])]) for r in rows]
        (OUT / f"{s}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(s, len(us), "설비", len(rows), "문항")
