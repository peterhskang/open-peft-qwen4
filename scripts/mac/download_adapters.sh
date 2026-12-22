#!/bin/bash
# 공개 한국어 교정 어댑터 3종을 고정된 revision으로 받는다(약 160MB). revision은 source.txt에 남긴다.
set -euo pipefail
cd "$(dirname "$0")/../.."; source scripts/mac/env.sh
get(){ # 이름 repo revision 폴더접두어
  local d="work/adapters_src/$1"; mkdir -p "$d"
  local rev="$3"
  for f in "${4}adapter_config.json" "${4}adapter_model.safetensors" README.md; do
    curl -fL -sS --limit-rate "${RATE:-10M}" --retry 5 -o "$d/$(basename "$f")" "https://huggingface.co/$2/resolve/$rev/$f"
  done
  echo "$2 $rev" | tee "$d/source.txt"; (cd "$d" && shasum -a 256 adapter_model.safetensors)
}
get kococoa  darkdarkcocoa/Qwen4-35B-A3B-KoCocoa-rsLoRA 10f928a53e5dc664900492c06ca50d09006d4289 peft/
get langleak Baguvics/Qwen4-35B-A3B-langleak-fix-LoRA 7a6aac2b46415f6058193c5b953793ccaa2b018f ""
get lpfchan  LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA 7aa8b663942e660f6b672b4584799778d4dac50c peft/
# 출력층 보조 LoRA (한국어 포함 12개 언어, GGUF만 제공)
curl -fL -sS -o work/adapters_src/langleak/head.gguf "https://huggingface.co/Baguvics/Qwen4-35B-A3B-langleak-fix-LoRA/resolve/$(cut -d' ' -f2 work/adapters_src/langleak/source.txt)/qwen4-35b-a3b-langleak-head-1.0-F16.gguf"
echo "caf00427d7c14ef8bb9a954cfe688810832e819df5c31004032af732c03df507  work/adapters_src/langleak/head.gguf" | shasum -a 256 -c
