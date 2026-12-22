"""능력 보존용 데이터: 평가 문항과 겹치지 않는 일반/코드/영어 질문에 한글 교정 모델이 직접 답한 것 중, 끝까지 생성되고 혼입이 없는 것만 쓴다."""
import argparse, collections, json, os, random, sys
sys.path += ["scripts/eval"]
from detect import detect
from mlx_lm import load, batch_generate
from mlx_lm.sample_utils import make_sampler
import mlx.core as mx

p = argparse.ArgumentParser(); p.add_argument("--adapter-path", required=True); p.add_argument("--out", required=True); a = p.parse_args()
KO = ["커피 원두 고르는 법", "자전거 출퇴근 준비물", "식물에 물 주는 주기", "면접 자기소개", "가계부 쓰는 습관", "강아지 산책 예절", "독서 모임 운영", "겨울철 난방비 절약", "사진 잘 찍는 구도", "발표할 때 긴장 푸는 법",
      "지진이 났을 때 행동 요령", "태풍이 생기는 과정", "백신이 작동하는 원리", "환율이 오르면 생기는 일", "블록체인의 개념", "달의 위상 변화", "김장의 유래", "판소리의 특징", "한글 창제의 의의", "비행기가 뜨는 원리"]
TK = ["{}에 대해 짧게 설명해줘.", "{}을(를) 주제로 세 문단짜리 글을 써줘.", "{}에 관해 자주 하는 실수와 해결책을 표로 정리해줘."]
CODE = ["두 날짜 사이의 일수를 구하는", "로그 파일에서 오류 줄만 세는", "행렬을 시계 방향으로 90도 돌리는", "괄호 없는 사칙연산 식을 계산하는", "중첩된 딕셔너리를 한 단계로 펼치는", "두 정렬된 리스트를 합치는", "문장에서 단어별 빈도를 세는", "이진 탐색을 수행하는",
        "로마 숫자를 정수로 바꾸는", "리스트를 n개씩 묶는", "온도 단위를 변환하는", "파일 확장자별로 개수를 세는", "간단한 LRU 캐시를 구현하는", "방향 그래프의 위상 정렬을 하는", "문자열을 런 길이 부호화하는", "이동 평균을 구하는"]
TC = ["{} 파이썬 함수를 작성해줘.", "{} 파이썬 함수를 타입 힌트와 함께 하나의 코드 블록으로만 답해줘."]
EC = ["returns the second largest distinct value in a list", "checks whether two words are anagrams", "flattens a nested list of integers", "converts seconds to an HH:MM:SS string", "finds the longest common prefix of strings", "counts inversions in a list", "validates an IPv4 address", "generates Pascal's triangle up to n rows",
      "groups words by their first letter", "computes the Levenshtein distance", "rotates a list by k positions", "parses a simple key=value config string"]
EN = ["Explain why the sky is blue in three sentences.", "Write a polite email asking to reschedule a meeting.", "What is the difference between TCP and UDP?", "Give me three tips for learning to swim.", "Summarize the causes of inflation.", "Describe how a refrigerator works.", "What should I pack for a beach trip?", "Explain compound interest with an example."]
CH = [("물의 끓는점은 해발 고도가 높아지면 어떻게 되나요?\n1. 높아진다\n2. 낮아진다\n3. 변하지 않는다\n4. 0도가 된다", "번호만"), ("다음 중 포유류는?\n1. 고래\n2. 상어\n3. 연어\n4. 악어", "번호만"), ("태양계에서 가장 큰 행성은?\n1. 지구\n2. 화성\n3. 목성\n4. 금성", "번호만"),
      ("글: 민지는 비가 와서 우산을 챙겼지만 버스에 두고 내렸다.\n질문: 우산은 어디에 있나요?\n1. 집\n2. 학교\n3. 버스\n4. 가게", "정답 번호만 숫자 하나로"), ("글: 회의는 세 시였지만 한 시간 늦춰졌다.\n질문: 회의는 몇 시에 시작하나요?\n1. 두 시\n2. 세 시\n3. 네 시\n4. 다섯 시", "정답 번호만 숫자 하나로"),
      ("글: 가게는 월요일에 쉬고 주말에는 일찍 닫는다.\n질문: 쉬는 날은?\n1. 월요일\n2. 화요일\n3. 토요일\n4. 일요일", "정답 번호만 숫자 하나로")]
Q = [("ko", t.format(x)) for x in KO for t in TK] + [("code", t.format(x)) for x in CODE for t in TC]
Q += [("code_en", f"Write a Python function that {x}. Reply with one Python code block.") for x in EC] + [("en", x) for x in EN] + [("choice", f"{q}\n\n{h} 답하세요.") for q, h in CH]
M = [[dict(role="user", content=q)] for _, q in Q]
for n, j, w in (("지훈", "수의사", "분당"), ("서연", "번역가", "제주"), ("도윤", "목수", "강릉"), ("하은", "요가 강사", "대전")):
    for q in ("제 이름과 직업을 기억하나요?", "제 일에 도움이 될 습관 두 가지를 추천해 주세요."):
        Q.append(("multi", q)); M.append([dict(role="user", content=f"저는 {n}이고 {w}에서 일하는 {j}입니다."), dict(role="assistant", content=f"반갑습니다, {n}님! {w}에서 {j}로 일하시는군요."), dict(role="user", content=q)])
model, tok = load("work/models/qwen4-8bit", adapter_path=a.adapter_path); mx.random.seed(3)
ids = [tok.apply_chat_template(m, add_generation_prompt=True, return_dict=False, enable_thinking=False) for m in M]
R = batch_generate(model, tok, ids, max_tokens=850, sampler=make_sampler(temp=0.3, top_p=0.8, top_k=20), completion_batch_size=16, prefill_batch_size=1, return_token_ids=True)
keep = [(k, dict(messages=m + [dict(role="assistant", content=t.strip())])) for (k, _), m, t, i in zip(Q, M, R.texts, R.token_ids) if len(i) < 850 and t.strip() and not detect(t)["hard"]]
open(a.out + ".part", "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for _, r in keep)); os.replace(a.out + ".part", a.out)
print("질문", len(Q), "채택", len(keep), dict(collections.Counter(k for k, _ in keep)))
