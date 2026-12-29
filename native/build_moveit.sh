#!/usr/bin/env bash
# Builds and installs the planner, or only builds it into the folder given: native/build_moveit.sh logs/somewhere
set -euo pipefail
out="${1:+$(realpath "$1")}"
cd "$(dirname "$0")/.."
source native/moveit_env.sh
out="${out:-$mi/build}"
mkdir -p "$out"
/usr/bin/python3 -IB ros2_ws/src/x1_description/prepare.py
includes=()
for dir in "$mros"/include/*; do if [[ -d "$dir" ]]; then includes+=("-I$dir"); fi; done
g++ -std=c++17 -O2 -Wall -pthread "${includes[@]}" -I"$mros/include" -I"$dev/interfaces/include/x1_rua_interfaces" -I"$mi/root/usr/include/eigen3" \
  -I"$mi/root/usr/include" -Iros2_ws/src/x1_core/include ros2_ws/src/x1_rua_moveit/src/plan.cpp \
  -L.cache/native -lx1_core -Wl,-rpath,"$root/.cache/native" -L"$dev/interfaces/lib" -lx1_rua_interfaces__rosidl_typesupport_cpp -L"$mros/lib" -L"$mros/lib/x86_64-linux-gnu" -lompl -L"$mlib" -Wl,--copy-dt-needed-entries,-rpath-link,"$mros/lib:$mlib" \
  -lmoveit_exceptions -lmoveit_planning_interface -lmoveit_planning_pipeline -lmoveit_robot_model_loader -lmoveit_robot_model -lmoveit_robot_state \
  -lmoveit_robot_trajectory -lmoveit_trajectory_processing -lmoveit_planning_scene -lmoveit_collision_detection -lmoveit_kinematic_constraints -lgeometric_shapes "$mlib/liboctomap.so" "$mlib/liboctomath.so" \
  -lmoveit_msgs__rosidl_typesupport_cpp -laction_msgs__rosidl_typesupport_cpp -lrcl_interfaces__rosidl_typesupport_cpp -lrclcpp_action -lrclcpp -lrcl_action -lrcl -lrcutils -ltracetools -lrmw \
  -o "$out/x1_plan.tmp"
mv "$out/x1_plan.tmp" "$out/x1_plan"
