#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source native/moveit_env.sh
export PYTHONPATH="$PYTHONPATH:/usr/lib/python3/dist-packages"
export CPLUS_INCLUDE_PATH="$dev/root/usr/include"
export C_INCLUDE_PATH="$dev/root/usr/include:$dev/root/usr/include/x86_64-linux-gnu"
export CMAKE_PREFIX_PATH="$CMAKE_PREFIX_PATH:$dev/root/usr"
cmake -G Ninja -S ros2_ws/src/x1_rua_interfaces -B "$dev/build/rosidl_moveit" -DBUILD_TESTING=OFF \
  -DCMAKE_INSTALL_PREFIX="$dev/interfaces" -DPython3_EXECUTABLE="$root/.venv/bin/python" \
  -DPython3_INCLUDE_DIR="$dev/root/usr/include/python3.12" -DPython3_LIBRARY="$dlib/libpython3.12.so.1.0"
cmake --build "$dev/build/rosidl_moveit" -j 6
cmake --install "$dev/build/rosidl_moveit"
mkdir -p "$dev/interfaces/share/x1_rua_bringup"
cp ros2_ws/src/x1_rua_bringup/package.xml "$dev/interfaces/share/x1_rua_bringup/"
touch "$dev/interfaces/share/ament_index/resource_index/packages/x1_rua_bringup"
cp ros2_ws/src/x1_rua_bringup/*.launch.py "$dev/interfaces/share/x1_rua_bringup/"
