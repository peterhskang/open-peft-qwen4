#!/bin/bash
# 부작용 측정용 공개 시험 문제(약 2.5MB). Belebele CC-BY-SA-4.0, HumanEval MIT
set -euo pipefail
cd "$(dirname "$0")/../.."; mkdir -p work/data/bench; cd work/data/bench
for l in kor_Hang eng_Latn; do curl -fL -sS -o $l.jsonl "https://huggingface.co/datasets/facebook/belebele/resolve/c8e56b6fb6e58e7000e648ffb8828375ac7c059b/data/$l.jsonl"; done
curl -fL -sS -o HumanEval.jsonl.gz https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz
wc -l *.jsonl; shasum -a 256 *
