# 모든 단계에서 공통으로 쓰는 함수. 결과 파일이 있으면 건너뛰므로 중단 후 다시 실행해도 된다.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."; source scripts/mac/env.sh; export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p work/{eval,logs,data,adapters}
once(){ local out="$1"; shift; [ -e "$out" ] && { echo "skip $out"; return 0; }; echo "## $(date +%T) $out"; "$@"; }
ad(){ [ "$1" = base ] || echo "--adapter-path work/adapters/$1"; }
gen(){ # 이름 조건 seed수
  local o="work/eval/$1_$2.jsonl" x
  case "$2" in
    p0) x="--presence 0 --seeds $3";;
    p15) x="--presence 1.5 --seeds $3";;
    think) x="--thinking --temp 1.0 --top-p 0.95 --presence 0 --max-tokens 4096 --seeds $3";;
    legit) x="--prompts eval/legit_prompts.jsonl --temp 0 --presence 0 --max-tokens 300";;
  esac
  once "$o" python scripts/eval/generate.py --batch 16 $x $(ad "$1") --out "$o"
}
cap(){ once "work/eval/$1_cap.json" python scripts/eval/capability.py $(ad "$1") --out "work/eval/$1_cap.json"; }
