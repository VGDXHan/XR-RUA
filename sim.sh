#!/usr/bin/env bash
# Default offline. Only --glm may use the model. Never start the hardware launcher.
set -euo pipefail
cd "$(dirname "$0")"
root=$(pwd -P)
for path in .sim-venv .cache .cache/sim sim-output logs; do
    [[ ! -L "$path" ]] || { echo "拒绝写入软链接 $path" >&2; exit 1; }
done
export HOME="$root/.cache/sim" TMPDIR="$root/.cache/sim" XDG_CACHE_HOME="$root/.cache/sim"
export PYTHONPATH="$root:$root/vendor/src" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
glm=0
for arg in "$@"; do
    case "$arg" in
        --viewer|--live) export MUJOCO_GL=glfw ;;
        --glm) glm=1 ;;
    esac
done
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=${MUJOCO_GL:-egl}
unset PYTHONHOME VIRTUAL_ENV CONDA_PREFIX
case "${1:-}" in --python|--test|--setup) glm=0 ;; esac
if (( ! glm )); then unset BIGMODEL_API_KEY GLM_API_KEY ZHIPU_API_KEY; fi
mkdir -p "$HOME"
if [[ ${1:-} == --setup ]]; then
    # Copy installed wheels into an independent environment. Never source a hardware env.
    s=.sim-venv/lib/python3.12/site-packages
    r=${RUA_SOURCE:-$root}/.venv/lib/python3.12/site-packages
    v=${X1_SOURCE:?set X1_SOURCE}/piper_x1_teleop/.venv/lib/python3.12/site-packages
    test ! -e .sim-venv || { echo "已有 .sim-venv，请保留或改用独立环境" >&2; exit 1; }
    test -d "$v/mujoco" && test -d "$r/numpy" || { echo "缺少本机离线包，请参阅 SIMULATION.md" >&2; exit 1; }
    /usr/bin/python3.12 -I -m venv --without-pip --copies .sim-venv
    cp -rL --reflink=auto "$r"/{numpy*,scipy*,PIL,pillow*,av,av.libs,av-*.dist-info,cv2,opencv_python_headless*,typing_extensions*,websockets*,packaging*,psutil*} "$s/"
    cp -rL --reflink=auto "$r"/{httpx,httpx-*.dist-info,httpcore*,anyio*,h11*,certifi*,idna*,sniffio*} "$s/"
    cp -rL --reflink=auto "$v"/{mujoco*,absl*,OpenGL,pyopengl*,glfw*,etils*,fsspec*,importlib_resources*,zipp*} "$s/"
    exec .sim-venv/bin/python -B -c 'import mujoco, scipy, av, cv2; from x1_rua.runtime import Engines; print("MuJoCo", mujoco.__version__)'
fi
if [[ ! -x .sim-venv/bin/python ]]; then
    echo "缺少仿真环境，请先运行 ./sim.sh --setup" >&2; exit 1
fi
if [[ ${1:-} == --python ]]; then
    shift
    exec .sim-venv/bin/python -B "$@"
fi
if [[ ${1:-} == --test ]]; then
    exec native/rua_ros.sh -m unittest discover -s tests -p 'test_*sim*.py' -v
fi
if [[ " $* " != *" --workbench "* && " $* " != *" --agent-replay "* ]] ||
        [[ " $* " == *" --scripted "* || " $* " == *" --glm "* ]]; then
    # Keep the API key only in the explicitly requested model process.
    request_key=${BIGMODEL_API_KEY:-${GLM_API_KEY:-${ZHIPU_API_KEY:-}}}
    graphics=$MUJOCO_GL
    source native/moveit_env.sh
    export MUJOCO_GL=$graphics
    if (( glm )); then
        umask 077
        if [[ -z $request_key && -f .bigmodel-key && ! -L .bigmodel-key && -O .bigmodel-key ]]; then
            IFS= read -r request_key < .bigmodel-key || true
        fi
        export BIGMODEL_API_KEY=$request_key
    fi
    exec .venv/bin/python -B -c 'import sys,runpy,os
# Initialize Triton before the software renderer loads its LLVM runtime.
if os.environ.get("MUJOCO_GL")=="osmesa": import torch,triton
sys.path.append(".sim-venv/lib/python3.12/site-packages");runpy.run_module("x1_rua.sim",run_name="__main__",alter_sys=True)' "$@"
fi
exec .sim-venv/bin/python -B -m x1_rua.sim "$@"
