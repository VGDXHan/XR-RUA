#!/usr/bin/env bash
# Kinematics, collision geometry and array kernels. Needs native/setup_dev.sh once for the headers.
set -euo pipefail
cd "$(dirname "$0")/.."
source native/dev_env.sh
/usr/bin/python3 -IB ros2_ws/src/x1_description/prepare.py
test ! -L .cache/native
mkdir -p .cache/native
export CPLUS_INCLUDE_PATH="$dev/root/usr/include"
# The desktop runs NumPy 2 and the ROS environment NumPy 1. The packaged pybind11 2.11 only supports the latter,
# so take the newer headers that come with torch.
cmake -G Ninja -S ros2_ws/src/x1_core -B "$dev/build/x1_core" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$dev/root/usr" -DCMAKE_LIBRARY_PATH="$dlib" -DCMAKE_INCLUDE_PATH="$dev/root/usr/include" \
  -DPYBIND11_INCLUDE="$root/.venv/lib/python3.12/site-packages/torch/include" \
  -DPython3_EXECUTABLE="$root/.venv/bin/python" -DPython3_INCLUDE_DIR="$dev/root/usr/include/python3.12"
cmake --build "$dev/build/x1_core" -j 8
for file in libx1_core.so x1_core.so; do
    cp "$dev/build/x1_core/$file" ".cache/native/$file.tmp"
    mv ".cache/native/$file.tmp" ".cache/native/$file"
done
