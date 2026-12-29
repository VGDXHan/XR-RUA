#!/usr/bin/env bash
set -euo pipefail
export RUA_MODEL="${RUA_MODEL:-gpt-6.3-astra}"
source "$(dirname "$0")/env.sh"
if [[ ! -x "$ROOT/.venv/bin/python" ]]; then
    "$ROOT/setup.sh"
fi
if [[ $# == 0 || ${1:-} == --screenshot || ${1:-} == --scene-demo ]]; then
    # Local DDS only. Keep the workbench home for SSH and desktop settings.
    desktop_home=$HOME
    glm_key=${BIGMODEL_API_KEY:-${ZHIPU_API_KEY:-${GLM_API_KEY:-}}}
    openai_key=${OPENAI_API_KEY:-}
    source "$ROOT/native/moveit_env.sh"
    export HOME=$desktop_home BIGMODEL_API_KEY=$glm_key OPENAI_API_KEY=$openai_key
    export PATH="$ROOT/.venv/bin:$PATH"
fi
exec "$ROOT/.venv/bin/python" -B "$ROOT/main.py" "$@"
