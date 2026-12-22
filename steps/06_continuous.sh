#!/bin/bash
# Phase 3. 배치 갱신(로그 선별 → 재학습 → 게이트 → 승격)과 실시간 반영(색인, 메모리) (약 1시간 30분)
source "$(dirname "$0")/lib.sh"; source steps/config.sh
python scripts/domain/usage_log.py
once work/data/retention.jsonl python scripts/domain/retention.py $(ad $FIX) --out work/data/retention.jsonl
python scripts/domain/curate.py
cmp_(){ once "work/eval/$1_compare.json" python scripts/domain/eval.py $(ad "$1") --qa work/data/domain/compare_test.jsonl --out "work/eval/$1_compare.json"; }
cmp_ domain_v1; cmp_ $FIX
if [ ! -e work/adapters/domain_v2/adapters.safetensors ]; then
  python scripts/mac/stack_config.py --init work/adapters/$FIX --data work/data/batch1 --out work/adapters/domain_v2 --iters $(( $(wc -l < work/data/batch1/train.jsonl) / 4 * 4 ))
  echo "## $(date +%T) train domain_v2"; python scripts/mac/train_lora.py -c work/adapters/domain_v2/train.yaml
fi
for v in domain_v2 domain_v3; do
  if [ $v = domain_v3 ] && [ ! -e work/adapters/domain_v3/adapters.safetensors ]; then  # v2에서 찾은 원인(출력층 변화)을 막고 다시 학습
    python scripts/mac/stack_config.py --init work/adapters/$FIX --data work/data/batch1 --out work/adapters/domain_v3 --iters $(( $(wc -l < work/data/batch1/train.jsonl) / 4 * 4 ))
    echo "## $(date +%T) train domain_v3 (lm_head 고정)"; FREEZE=lm_head python scripts/mac/train_lora.py -c work/adapters/domain_v3/train.yaml
  fi
  cmp_ $v; once work/eval/${v}_domain.json python scripts/domain/eval.py $(ad $v) --out work/eval/${v}_domain.json
  once work/eval/${v}_domain_detail.json python scripts/domain/eval.py --mode rag_detail $(ad $v) --out work/eval/${v}_domain_detail.json
  cap $v; gen $v p0 3; gen $v legit
done
G="python scripts/domain/gate.py"
{ echo "# 배치 갱신과 배포 게이트"; echo; echo "## 데이터 선별"; echo; echo '```json'; cat work/data/batch1/manifest.json; echo; echo '```'
  echo; echo "## 1. 한글 교정본을 기준 버전으로 등록"; $G init $FIX
  echo; echo "## 2. 후보 domain_v1 (도메인 데이터만 학습)"; echo; $G check domain_v1
  echo; echo "## 3. 후보 domain_v2 (로그 반영 + 등급 균등 replay + 능력 보존 데이터)"; echo; $G check domain_v2
  echo; echo "## 4. 후보 domain_v3 (v2와 같은 데이터, 출력층 고정)"; echo; $G check domain_v3; } > results/batch_gate.md
cat results/batch_gate.md; cp work/registry.json results/registry.json
CUR=$(python -c 'import json; print(json.load(open("work/registry.json"))["current"])')
once results/realtime.md python scripts/domain/live.py --adapter-path work/adapters/$CUR --out results/realtime.md
# 운영 후보 비교: 상세 프롬프트에서도 LoRA가 더하는 것이 있는가(비교 질문)
for v in $FIX domain_v3; do once work/eval/${v}_compare_detail.json python scripts/domain/eval.py --mode rag_detail $(ad $v) --qa work/data/domain/compare_test.jsonl --out work/eval/${v}_compare_detail.json; done
python scripts/domain/summarize.py
