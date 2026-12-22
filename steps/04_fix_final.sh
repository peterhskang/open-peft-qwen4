#!/bin/bash
# 상위 후보를 권장 설정(presence 1.5)과 thinking 모드에서 추가 평가. 사용: steps/04_fix_final.sh 이름 [이름...]
source "$(dirname "$0")/lib.sh"
for n in "$@"; do gen $n p15 3; gen $n think 1; done
python scripts/eval/summarize.py
