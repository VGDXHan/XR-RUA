#!/usr/bin/env bash
# Project-only, relocatable Ubuntu Noble ROS 2 Jazzy. No sudo, system hooks or dpkg writes.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$(pwd -P)
test -f "$root/x1_rua/config.py"
for d in .cache .cache/ros-apt .cache/tmp; do test ! -L "$d"; done
mkdir -p .cache/ros-apt .cache/tmp
export HOME="$root/.cache" TMPDIR="$root/.cache/tmp" PYTHONDONTWRITEBYTECODE=1
cd .cache/ros-apt
mkdir -p lists/partial cache/archives/partial logs parts
curl -fsSL --proto '=https' https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o ros.key
test "$(gpg --show-keys --with-colons ros.key | awk -F: '$1=="fpr"{print $10;exit}')" = C1CF6E31E6BADE8868B172B4F42ED6FBAB17C654
cat > apt.conf <<EOF
Dir::Etc::sourceparts "$PWD/parts";
Dir::Etc::sourcelist "$PWD/sources.list";
Dir::Etc::parts "$PWD/parts";
Dir::Etc::main "$PWD/empty";
Dir::State "$PWD";
Dir::State::status "/var/lib/dpkg/status";
Dir::Cache "$PWD/cache";
Dir::Log "$PWD/logs";
Acquire::Languages "none";
Acquire::Retries "2";
Acquire::https::Timeout "20";
EOF
touch empty
cat > sources.list <<EOF
deb [arch=amd64 signed-by=$PWD/ros.key] https://mirrors.tuna.tsinghua.edu.cn/ros2/ubuntu noble main
deb [arch=amd64 signed-by=/usr/share/keyrings/ubuntu-archive-keyring.gpg] https://mirrors.ustc.edu.cn/ubuntu noble main universe
deb [arch=amd64 signed-by=/usr/share/keyrings/ubuntu-archive-keyring.gpg] https://mirrors.ustc.edu.cn/ubuntu noble-updates main universe
EOF
export APT_CONFIG="$PWD/apt.conf"
apt-get --error-on=any update
apt-get -o Acquire::ForceHash=sha256 --print-uris --no-install-recommends -y --download-only install \
 ros-jazzy-rviz2 ros-jazzy-rclcpp ros-jazzy-ros2topic ros-jazzy-sensor-msgs ros-jazzy-visualization-msgs \
 ros-jazzy-ros2run ros-jazzy-rmw-cyclonedds-cpp libeigen3-dev > urls
/usr/bin/python3 -I -B "$root/native/get_debs.py"
