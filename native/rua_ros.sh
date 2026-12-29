#!/usr/bin/env bash
# Isolated, offline diagnostics. Do not inherit interpreter paths or user environment hooks.
set -euo pipefail
cd "$(dirname "$0")/.."
unset PYTHONHOME VIRTUAL_ENV CONDA_PREFIX
source native/moveit_env.sh
for d in .venv .sim-venv logs sim-output; do test ! -L "$d"; done
exec .venv/bin/python -B -c 'import runpy,sys,os
if os.environ.get("MUJOCO_GL")=="osmesa": import torch,triton
sys.path.append(".sim-venv/lib/python3.12/site-packages")
sys.argv=sys.argv[1:]
if sys.argv[0]=="-m":
    sys.argv=sys.argv[1:]
    runpy.run_module(sys.argv[0],run_name="__main__",alter_sys=True)
else:
    runpy.run_path(sys.argv[0],run_name="__main__")' "$@"
