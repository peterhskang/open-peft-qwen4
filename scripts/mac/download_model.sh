#!/bin/bash
# 속도를 제한해 한 파일씩 받고, 끊기면 이어받는다. 크기와 sha256까지 확인한다.
#   RATE=20M scripts/mac/download_model.sh [--dry-run] [repo] [저장 폴더]
set -euo pipefail
cd "$(dirname "$0")/../.."; source scripts/mac/env.sh
DRY=; [ "${1:-}" = "--dry-run" ] && { DRY=1; shift; }
REPO="${1:-mlx-community/Qwen4-35B-A3B-8bit}"; DEST="${2:-work/models/qwen4-8bit}"; RATE="${RATE:-20M}"
REV="${REV:-b53e4e4ca4baad8b669c019e3d84f5235bbc3f91}"  # 다른 저장소를 받을 때는 REV=main 등으로 지정
LIST="$(curl -fsSL "https://huggingface.co/api/models/$REPO/revision/$REV?blobs=true" | python -I -c '
import json,sys
d=json.load(sys.stdin)
for s in d["siblings"]:
    print(d["sha"], s.get("size") or 0, (s.get("lfs") or {}).get("sha256","-"), s["rfilename"], sep="\t")')"
echo "$LIST" | awk -F'\t' '{n++; s+=$2} END {printf "%d files, %.1f GB\n", n, s/1e9}'
[ -n "$DRY" ] && exit 0
mkdir -p "$DEST"
while IFS=$'\t' read -r rev size sha name; do
  f="$DEST/$name"; mkdir -p "$(dirname "$f")"
  [ -f "$f" ] && [ "$(stat -f%z "$f")" = "$size" ] && { echo "skip $name"; continue; }
  for try in $(seq 30); do
    curl -fL -sS --limit-rate "$RATE" --connect-timeout 20 --speed-limit 1000 --speed-time 60 -C - -o "$f.part" \
      "https://huggingface.co/$REPO/resolve/$rev/$name" && break
    echo "retry $try $name"; sleep 20
  done
  [ "$(stat -f%z "$f.part")" = "$size" ] || { echo "SIZE MISMATCH $name"; exit 1; }
  [ "$sha" = "-" ] || [ "$(shasum -a 256 "$f.part" | cut -d' ' -f1)" = "$sha" ] || { echo "SHA MISMATCH $name"; rm "$f.part"; exit 1; }
  mv "$f.part" "$f"; echo "ok $name"
done <<< "$LIST"
echo "ALL DONE"
