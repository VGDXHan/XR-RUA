# The station uses the current RUA interfaces and a private MoveIt installation.
source "$(dirname "${BASH_SOURCE[0]}")/dev_env.sh"
mi="$root/.cache/moveit"
for d in "$mi" "$mi/root" "$mi/build" "$mi/model"; do test ! -L "$d" || return 1; done
mros="$mi/root/opt/ros/jazzy"
mlib="$mi/root/usr/lib/x86_64-linux-gnu"
test -e "$mros/lib/libmoveit_planning_pipeline.so" || { echo "Run native/setup_moveit.sh first" >&2; return 1; }
export AMENT_PREFIX_PATH="$mi/model:$mros:$AMENT_PREFIX_PATH" CMAKE_PREFIX_PATH="$mros:$CMAKE_PREFIX_PATH"
export LD_LIBRARY_PATH="$mros/opt/sdformat_vendor/lib:$mros/lib:$mros/lib/x86_64-linux-gnu:$mlib:$mlib/blas:$mlib/lapack:$LD_LIBRARY_PATH"
export PYTHONPATH="$mros/lib/python3.12/site-packages:$mi/root/usr/lib/python3/dist-packages:$PYTHONPATH"
