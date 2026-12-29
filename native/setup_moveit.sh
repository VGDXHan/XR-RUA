#!/usr/bin/env bash
# Use the signed package lists and the same non-system prefix policy as setup_ros.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$(pwd -P)
test -f "$root/x1_rua/config.py"
for d in .cache .cache/ros-apt .cache/tmp .cache/moveit .cache/moveit/{packages,root}; do test ! -L "$d"; done
test -x .cache/ros-apt/root/opt/ros/jazzy/bin/rviz2 || native/setup_ros.sh
mkdir -p .cache/moveit/packages
cd .cache/moveit
export APT_CONFIG="$root/.cache/ros-apt/apt.conf" TMPDIR="$root/.cache/tmp" HOME="$PWD"
apt-get -o Acquire::ForceHash=sha256 --print-uris --no-install-recommends -y --download-only install \
  ros-jazzy-moveit-ros-planning ros-jazzy-moveit-planners-ompl ros-jazzy-moveit-kinematics \
  ros-jazzy-robot-state-publisher ros-jazzy-rclcpp-action ros-jazzy-moveit-msgs ros-jazzy-ros2launch ros-jazzy-rosidl-default-generators \
  ninja-build libeigen3-dev libosmesa6 > urls
cp -n --reflink=auto ../ros-apt/packages/*.deb packages/ || true
/usr/bin/python3 -IB "$root/native/get_debs.py"
