# Source only in an isolated tool subprocess, never in the operator's shell.
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
test -f "$root/x1_rua/config.py" || return 1
prefix="$root/.cache/ros-apt/root"
ros="$prefix/opt/ros/jazzy"
test -x "$ros/bin/rviz2" || { echo "Run native/setup_ros.sh first" >&2; return 1; }
for d in .cache .cache/ros-home .cache/tmp; do test ! -L "$root/$d" || return 1; done
export HOME="$root/.cache/ros-home" TMPDIR="$root/.cache/tmp" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
mkdir -p "$HOME" "$TMPDIR"
export ROS_HOME="$HOME/.ros" XDG_CONFIG_HOME="$HOME/config" XDG_CACHE_HOME="$HOME/cache" XDG_DATA_HOME="$HOME/share"
export ROS_VERSION=2 ROS_DISTRO=jazzy ROS_PYTHON_VERSION=3 ROS_DOMAIN_ID=83 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
unset ROS_STATIC_PEERS ROS_LOCALHOST_ONLY BIGMODEL_API_KEY GLM_API_KEY ZHIPU_API_KEY OPENAI_API_KEY
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI='<CycloneDDS><Domain><General><Interfaces><NetworkInterface name="lo"/></Interfaces><AllowMulticast>false</AllowMulticast></General></Domain></CycloneDDS>'
export AMENT_PREFIX_PATH="$ros" CMAKE_PREFIX_PATH="$ros" PATH="$ros/bin:/usr/bin:/bin"
export PYTHONPATH="$ros/lib/python3.12/site-packages:$prefix/usr/lib/python3/dist-packages:$root:$root/vendor/src"
lib="$prefix/usr/lib/x86_64-linux-gnu"
export LD_LIBRARY_PATH="$ros/lib:$ros/lib/x86_64-linux-gnu:$ros/opt/rviz_ogre_vendor/lib:$ros/opt/gz_math_vendor/lib:$ros/opt/gz_utils_vendor/lib:$lib:$lib/blas:$lib/lapack:$prefix/usr/lib"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
