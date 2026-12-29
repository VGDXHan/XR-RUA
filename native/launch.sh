#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source native/moveit_env.sh
exec ros2 launch x1_rua_bringup system.launch.py "$@"
