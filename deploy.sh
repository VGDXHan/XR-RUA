#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
./setup.sh
native/setup_ros.sh
native/setup_dev.sh
native/setup_moveit.sh
native/build.sh
native/build_interfaces.sh
native/build_moveit.sh
native/build_ros.sh
(
    source env.sh
    python -m unittest tests.test_skills tests.test_prompt_editor tests.test_words
    python -c 'import x1_rua.agent.session, x1_rua.station.task, x1_rua.gui'
)
