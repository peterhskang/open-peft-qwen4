#!/bin/bash
# 사용량을 보여주고, 지정한 범위만 지운다. 어댑터와 데이터는 --all 일 때만 지워진다.
#   clean.sh            용량만 표시
#   clean.sh --cache    캐시, 임시 파일
#   clean.sh --models   캐시 + 모델
#   clean.sh --all      work/ 전체 (어댑터, 학습 데이터, venv 포함)
set -euo pipefail
cd "$(dirname "$0")/../.."
[ -d work ] || { echo "work/ 없음"; exit 0; }
du -sh work work/* | sort -h
case "${1:-}" in
  "") ;;
  --cache) rm -rf work/cache/uv work/cache/hf work/tmp/* ;;
  --models) rm -rf work/cache/uv work/cache/hf work/tmp/* work/models ;;
  --all) rm -rf work ;;
  *) echo "알 수 없는 옵션: $1"; exit 1 ;;
esac
df -h . | tail -1
