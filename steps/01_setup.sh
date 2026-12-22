#!/bin/bash
# 환경 설치와 다운로드(모델 59.9GB, 어댑터 160MB, 시험 문제 2.5MB)
source "$(dirname "$0")/../scripts/mac/env.sh"; cd "$ROOT"
[ -x work/venv/bin/python ] || uv venv --python 3.12 "$WORK/venv"
source steps/lib.sh
uv pip install -q "mlx==0.33.0" "mlx-lm @ git+https://github.com/ml-explore/mlx-lm.git@27402086c3bb87b3cdcf0a1a88ea14c33b017854" huggingface_hub
[ -e work/models/qwen4-8bit/model.safetensors.index.json ] || scripts/mac/download_model.sh
[ -e work/adapters_src/langleak/head.gguf ] || scripts/mac/download_adapters.sh
[ -e work/data/bench/HumanEval.jsonl.gz ] || scripts/eval/download_bench.sh
python scripts/eval/detect.py
