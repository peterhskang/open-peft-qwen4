"""작은 한국어 문서용 검색 색인(글자 2-gram BM25, 추가 패키지 없음)과 프롬프트 구성."""
import collections, json, math, re

SHORT = "사내 설비 상담원입니다. 제공된 자료만 근거로 한국어로 답하세요."
DETAIL = SHORT + """ 반드시 아래 세 줄 형식으로만 답하세요.
결론: 한 문장. 자료에 없으면 '자료에서 확인되지 않습니다.'라고 쓰세요.
근거: [문서번호]. 자료에 없으면 '관련 내용 없음'이라고 쓰세요.
주의: 자료에 적힌 위험 등급을 먼저 쓰고(예: 가등급.) 이어서 가등급은 '작업 전 전원을 차단하고 2인 1조로 작업하세요.', 나등급은 '보호 장갑과 보안경을 착용하세요.', 다등급은 '작업 후 점검 일지에 기록하세요.'라고 쓰세요."""


GRADES = {"가등급": "작업 전 전원을 차단하고 2인 1조로 작업하세요.", "나등급": "보호 장갑과 보안경을 착용하세요.", "다등급": "작업 후 점검 일지에 기록하세요."}  # 엄격한 순


def terms(t):
    out = re.findall(r"[a-z]+-?\d+|\d+", t.lower())
    for w in re.findall(r"[가-힣]+", t):
        out += [w[i:i + 2] for i in range(max(1, len(w) - 1))]
    return out


class Index:
    def __init__(self):
        self.docs = {}

    def upsert(self, doc_id, text):
        self.docs[doc_id] = text

    def delete(self, doc_id):
        self.docs.pop(doc_id, None)

    def save(self, f):
        json.dump(self.docs, open(f, "w"), ensure_ascii=False, indent=1)

    @classmethod
    def load(cls, f):
        ix = cls(); ix.docs = json.load(open(f)); return ix

    def search(self, q, k=3, k1=1.2, b=0.6):
        T = {d: collections.Counter(terms(t)) for d, t in self.docs.items()}
        avg = sum(sum(c.values()) for c in T.values()) / max(1, len(T)); score = {}
        for d, c in T.items():
            L = sum(c.values()); s = 0
            for w in set(terms(q)):
                n = sum(w in x for x in T.values())
                if c[w]: s += math.log(1 + (len(T) - n + .5) / (n + .5)) * c[w] * (k1 + 1) / (c[w] + k1 * (1 - b + b * L / avg))
            score[d] = s
        top = sorted(score, key=lambda d: (-score[d], d))[:k]
        return [(d, self.docs[d]) for d in sorted(top)]  # 정답 위치가 항상 앞이 되지 않도록 번호순


def build_messages(q, hits, detail=False, memory=None):
    s = DETAIL if detail else SHORT
    if memory: s += "\n사용자 정보: " + " ".join(memory)
    ctx = "\n\n".join(f"[{d}]\n{t}" for d, t in hits)
    return [dict(role="system", content=s), dict(role="user", content=(f"자료:\n{ctx}\n\n질문: {q}" if hits else q))]


def with_safety(q, answer, docs, hits=()):
    """답변의 주의 문구를 모델 대신 문서의 위험 등급으로 정한다. 설비가 여러 개면 가장 엄격한 등급을 쓴다.

    설비는 질문의 번호, 답변의 번호, 검색 결과 순으로 찾는다(docs: 문서번호 -> 본문). 등급을 알 수 없으면 답변을 그대로 둔다.
    """
    ids = next((x for x in ([d for d in docs if re.search(re.escape(d) + r"(?!\d)", t)] for t in (q, answer)) if x), [d for d, _ in hits])
    found = {m[1] for d in ids if (m := re.search(r"위험 등급은 (\S등급)", docs[d]))}
    grade = next((g for g in GRADES if g in found), None)
    if grade is None:
        return answer
    lines = [l for l in answer.split("\n") if not re.match(r"[\s*#>-]*주의[*]*\s*:", l)]
    body = "\n".join(lines)
    for x in GRADES.values():  # 본문에 섞인 문구도 지운다. 등급과 다른 문구가 남으면 안 된다
        body = re.sub(r"[\s*]*".join(re.escape(c) for c in x if c != " "), "", body)
    gap = "\n" if re.search(r"^근거:", body, re.M) else "\n\n"  # 형식 없는 마크다운 답변에서는 문단을 나눈다
    return f"{body.rstrip()}{gap}주의: {grade}. {GRADES[grade]}"
