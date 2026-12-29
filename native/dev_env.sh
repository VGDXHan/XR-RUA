# Source in a child shell only. DDS stays on loopback, separate from the RViz replay domain.
source "$(dirname "${BASH_SOURCE[0]}")/ros_env.sh"
dev="$root/.cache/ros"
for d in "$dev" "$dev/root" "$dev/build"; do test ! -L "$d" || return 1; done
dros="$dev/root/opt/ros/jazzy"
dlib="$dev/root/usr/lib/x86_64-linux-gnu"
test -e "$dros/lib/librclcpp_action.so" || { echo "Run native/setup_dev.sh first" >&2; return 1; }
export AMENT_PREFIX_PATH="$dros:$ros" CMAKE_PREFIX_PATH="$dros:$ros"
export LD_LIBRARY_PATH="$dros/lib:$dros/lib/x86_64-linux-gnu:$dlib:$dlib/blas:$dlib/lapack:$LD_LIBRARY_PATH"
export PATH="$dros/bin:$dev/root/usr/bin:$PATH"
export PYTHONPATH="$root:$root/vendor/src:$dros/lib/python3.12/site-packages:$dev/root/usr/lib/python3/dist-packages:$PYTHONPATH"
export ROS_DOMAIN_ID=${RUA_ROS_DOMAIN:-87} ROS_LOG_DIR="$HOME/.ros/log" MUJOCO_GL=${MUJOCO_GL:-egl}
if [[ $MUJOCO_GL == osmesa ]]; then
    export PYOPENGL_PLATFORM=osmesa LP_NUM_THREADS=${LP_NUM_THREADS:-8}
fi
export HF_HUB_OFFLINE=1 HF_HOME="$root/.cache/hf" TORCH_HOME="$root/.cache/torch" TRITON_CACHE_DIR="$root/.cache/triton"
export CUDA_CACHE_PATH="$root/.cache/cuda" TORCHINDUCTOR_CACHE_DIR="$root/.cache/torchinductor"
export AMENT_PREFIX_PATH="$dev/interfaces:$AMENT_PREFIX_PATH"
export LD_LIBRARY_PATH="$dev/interfaces/lib:$LD_LIBRARY_PATH"
export PYTHONPATH="$dev/interfaces/lib/python3.12/site-packages:$PYTHONPATH"
export RUA_ROOT="$root"
