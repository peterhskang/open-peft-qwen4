# source scripts/mac/env.sh : 모든 산출물과 캐시를 work/ 아래로 모은다. 정리는 rm -rf work
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd)"
export WORK="$ROOT/work"
export PATH="$WORK/venv/bin:$HOME/.local/bin:/opt/homebrew/bin:$PATH"
export UV_CACHE_DIR="$WORK/cache/uv" UV_PYTHON_INSTALL_DIR="$WORK/cache/python" UV_PROJECT_ENVIRONMENT="$WORK/venv" VIRTUAL_ENV="$WORK/venv"
export HF_HOME="$WORK/cache/hf" HF_HUB_DISABLE_TELEMETRY=1 TMPDIR="$WORK/tmp"
