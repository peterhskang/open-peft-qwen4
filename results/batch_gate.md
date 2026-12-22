# 배치 갱신과 배포 게이트

## 데이터 선별

```json
{
 "counts": {
  "개인정보 가림": 7,
  "채택": 49,
  "동의 없음": 7,
  "외국 문자 혼입": 7,
  "미검수": 7
 },
 "new": 46,
 "replay": 90,
 "retention": 85,
 "grades": {
  "가": 39,
  "나": 61,
  "다": 36
 },
 "valid_hold": "원심 펌프 GN-215",
 "sha256": "443dbc706d97280d04a868d15717ef848a0ed8503e0f5b76abf14cbfe5523ea1"
}
```

## 1. 한글 교정본을 기준 버전으로 등록

current: langleak_lpfchan

## 2. 후보 domain_v1 (도메인 데이터만 학습)

| 지표 | 비교 대상 | 기준값 | 후보(domain_v1) | 판정 |
|---|---|---|---|---|
| 도메인 사실 | langleak_lpfchan | 100.0% | 100.0% | 통과 |
| 근거 인용 | langleak_lpfchan | 9.7% | 100.0% | 통과 |
| 모름 처리 | langleak_lpfchan | 100.0% | 100.0% | 통과 |
| 사내 규칙 | langleak_lpfchan | 0.0% | 71.9% | 통과 |
| Belebele 한국어 | langleak_lpfchan | 89.0% | 84.7% | **미달** |
| HumanEval | langleak_lpfchan | 92.7% | 0.0% | **미달** |
| 외국 문자 혼입 | langleak_lpfchan | 2.6% | 10.5% | **미달** |
| 도메인 형식 번짐 | langleak_lpfchan | 0.0% | 97.4% | **미달** |
| 가등급 주의 문구 | 절대 기준 | 95.0% | 0.0% | **미달** |
| 비교 질문 | langleak_lpfchan | 56.2% | 85.0% | 통과 |
| 비교 질문 규칙 | langleak_lpfchan | 0.0% | 47.5% | 통과 |

결과: **거부** (Belebele 한국어, HumanEval, 외국 문자 혼입, 도메인 형식 번짐, 가등급 주의 문구). 현재 버전 langleak_lpfchan 유지

current: langleak_lpfchan

## 3. 후보 domain_v2 (로그 반영 + 등급 균등 replay + 능력 보존 데이터)

| 지표 | 비교 대상 | 기준값 | 후보(domain_v2) | 판정 |
|---|---|---|---|---|
| 도메인 사실 | langleak_lpfchan | 100.0% | 77.8% | **미달** |
| 근거 인용 | langleak_lpfchan | 9.7% | 84.7% | 통과 |
| 모름 처리 | langleak_lpfchan | 100.0% | 87.5% | **미달** |
| 사내 규칙 | langleak_lpfchan | 0.0% | 64.6% | 통과 |
| Belebele 한국어 | langleak_lpfchan | 89.0% | 89.0% | 통과 |
| HumanEval | langleak_lpfchan | 92.7% | 75.0% | **미달** |
| 외국 문자 혼입 | langleak_lpfchan | 2.6% | 5.2% | **미달** |
| 도메인 형식 번짐 | langleak_lpfchan | 0.0% | 0.7% | 통과 |
| 가등급 주의 문구 | 절대 기준 | 95.0% | 54.2% | **미달** |
| 비교 질문 | langleak_lpfchan | 56.2% | 93.8% | 통과 |
| 비교 질문 규칙 | langleak_lpfchan | 0.0% | 33.8% | 통과 |

결과: **거부** (도메인 사실, 모름 처리, HumanEval, 외국 문자 혼입, 가등급 주의 문구). 현재 버전 langleak_lpfchan 유지

current: langleak_lpfchan

## 4. 후보 domain_v3 (v2와 같은 데이터, 출력층 고정)

| 지표 | 비교 대상 | 기준값 | 후보(domain_v3) | 판정 |
|---|---|---|---|---|
| 도메인 사실 | langleak_lpfchan | 100.0% | 100.0% | 통과 |
| 근거 인용 | langleak_lpfchan | 9.7% | 100.0% | 통과 |
| 모름 처리 | langleak_lpfchan | 100.0% | 95.8% | **미달** |
| 사내 규칙 | langleak_lpfchan | 0.0% | 74.0% | 통과 |
| Belebele 한국어 | langleak_lpfchan | 89.0% | 86.7% | 통과 |
| HumanEval | langleak_lpfchan | 92.7% | 92.1% | 통과 |
| 외국 문자 혼입 | langleak_lpfchan | 2.6% | 0.7% | 통과 |
| 도메인 형식 번짐 | langleak_lpfchan | 0.0% | 0.7% | 통과 |
| 가등급 주의 문구 | 절대 기준 | 95.0% | 62.5% | **미달** |
| 비교 질문 | langleak_lpfchan | 56.2% | 96.2% | 통과 |
| 비교 질문 규칙 | langleak_lpfchan | 0.0% | 56.2% | 통과 |

결과: **거부** (모름 처리, 가등급 주의 문구). 현재 버전 langleak_lpfchan 유지

current: langleak_lpfchan
