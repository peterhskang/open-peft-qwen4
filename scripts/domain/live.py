"""실시간 반영 시연: 모델을 다시 학습하거나 재시작하지 않고 문서와 사용자 정보만 바꾼다."""
import argparse, re, time
from mlx_lm import load, generate
from rag import Index, build_messages

p = argparse.ArgumentParser(); p.add_argument("--adapter-path"); p.add_argument("--out", required=True); a = p.parse_args()
model, tok = load("work/models/qwen4-8bit", adapter_path=a.adapter_path); ix = Index.load("work/data/domain/index.json"); mem, log = [], ["# 실시간 반영 시연\n", "모델 재학습과 재시작 없이 검색 색인과 사용자 메모리만 바꾼 결과다.\n"]


def ask(q):
    t = time.time(); hits = ix.search(q + " " + " ".join(mem));  # 사용자 정보도 검색어에 넣는다
    ids = tok.apply_chat_template(build_messages(q, hits, memory=mem), add_generation_prompt=True, return_dict=False, enable_thinking=False)
    x = generate(model, tok, ids, max_tokens=250); log.append(f"\n**질문:** {q}\n\n```\n{x.strip()}\n```\n({time.time()-t:.1f}초, 검색: {', '.join(d for d, _ in hits)})"); return x


def act(title, f):
    t = time.time(); f(); log.append(f"\n## {title}\n\n반영 시간 {1000*(time.time()-t):.2f}ms")


q = "유압 프레스 GN-200의 정격 압력은 얼마야?"; old = ix.docs["GN-200"]; new = re.sub(r"정격 압력은 [\d.]+ MPa", "정격 압력은 6.2 MPa", old)
log.append("\n## 1. 변경 전"); ask(q)
act("2. 매뉴얼 개정(" + re.search(r"정격 압력은 ([\d.]+)", old)[1] + " → 6.2 MPa)", lambda: ix.upsert("GN-200", new)); ask(q)
act("3. 새 설비 등록(GN-299)", lambda: ix.upsert("GN-299", "# 유압 프레스 GN-299 매뉴얼\n\n## 제원\n정격 압력은 8.8 MPa이며, 이 값을 넘겨 운전하지 않는다.\n\n## 관리\n고장 접수와 수리는 동력팀에서 담당한다. 이 설비의 위험 등급은 나등급이다.\n")); ask("유압 프레스 GN-299는 정격 압력이 얼마고 고장 나면 어디에 연락해?")
act("4. 사용자 정보 저장", lambda: mem.append("2공장에서 원심 펌프 GN-210을 담당한다.")); ask("내가 담당하는 설비의 정격 압력을 알려줘. 원심 펌프야.")
act("5. 되돌리기(개정 취소, 설비 삭제)", lambda: (ix.upsert("GN-200", old), ix.delete("GN-299"))); ask(q); ask("유압 프레스 GN-299의 정격 압력은?")
open(a.out, "w").write("\n".join(log) + "\n"); print("\n".join(log))
