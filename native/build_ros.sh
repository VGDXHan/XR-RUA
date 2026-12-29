#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source native/ros_env.sh
test ! -L .cache/native
if ! test -f .cache/native/libx1_core.so; then native/build.sh; fi
includes=()
for dir in "$ros"/include/*; do if [[ -d "$dir" ]]; then includes+=("-I$dir"); fi; done
g++ -std=c++17 -O2 -Wall "${includes[@]}" -I"$ros/include" -I"$prefix/usr/include/eigen3" -I/usr/include/eigen3 native/bridge.cpp \
  -L"$ros/lib" -Wl,-rpath-link,"$ros/lib" -lrclcpp -lrcl -lrcutils -ltracetools -lrmw -lrcl_interfaces__rosidl_typesupport_cpp \
  -ltf2_msgs__rosidl_typesupport_cpp -lsensor_msgs__rosidl_typesupport_cpp -lvisualization_msgs__rosidl_typesupport_cpp \
  -L.cache/native -lx1_core -Wl,-rpath,'$ORIGIN' -o .cache/native/x1_map.tmp
mv .cache/native/x1_map{.tmp,}
