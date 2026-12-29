#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source native/ros_env.sh
case "${1:-}" in
    map) exec .cache/native/x1_map ;;
    rviz) exec rviz2 -d "$root/native/x1.rviz" ;;
    test) exec /usr/bin/python3 -B native/check_ros.py ;;
    *) echo "使用 ./sim.sh --python native/bridge.py <仿真目录> [--rviz]" >&2; exit 2 ;;
esac
