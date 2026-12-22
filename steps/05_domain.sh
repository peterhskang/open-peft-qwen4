#!/bin/bash
# Phase 2. 도메인: 자료 없음 → RAG → RAG+상세 프롬프트 → RAG+LoRA (학습 포함 약 1시간 30분)
source "$(dirname "$0")/lib.sh"; source steps/config.sh
D=work/data/domain
python scripts/domain/build.py
dom(){ once "work/eval/$1_$3.json" python scripts/domain/eval.py --mode $2 $(ad "$1") --out "work/eval/$1_$3.json"; }
dom base none domain_none; dom base rag domain; dom base rag_detail domain_detail
dom $FIX rag domain; dom $FIX rag_detail domain_detail
if [ ! -e work/adapters/domain_v1/adapters.safetensors ]; then
  python scripts/mac/stack_config.py --init work/adapters/$FIX --data $D --out work/adapters/domain_v1 --iters 336
  echo "## $(date +%T) train domain_v1"; python scripts/mac/train_lora.py -c work/adapters/domain_v1/train.yaml
fi
dom domain_v1 rag domain; cap domain_v1; gen domain_v1 p0 3; gen domain_v1 legit
python scripts/domain/summarize.py
