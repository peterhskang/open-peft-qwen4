#!/bin/bash
# 공개 교정 어댑터 변환과 1차 선별 (후보당 약 12분)
source "$(dirname "$0")/lib.sh"
A=work/adapters_src; conv(){ once "work/adapters/$1" python scripts/mac/convert_adapter.py --out "work/adapters/$1" "${@:2}"; }
conv kococoa $A/kococoa; conv langleak $A/langleak; conv lpfchan $A/lpfchan
conv langleak_lpfchan $A/langleak $A/lpfchan; conv langleak_head $A/langleak $A/langleak/head.gguf
for n in kococoa langleak lpfchan langleak_lpfchan langleak_head; do gen $n p0 3; gen $n legit; cap $n; done
python scripts/eval/summarize.py
