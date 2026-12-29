#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
: "${X1_SDK_WHEEL:?Set X1_SDK_WHEEL to the x2robot 1.0.9 wheel}"
: "${SAM3_SOURCE:?Set SAM3_SOURCE to the SAM3 repository root}"
/usr/bin/python3.12 -I -m venv --copies .venv
python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt ||
    python -m pip install -i https://pypi.org/simple -r requirements.txt
# The SDK's full dependency set pins NumPy 1.26. RUA uses its RPC client with NumPy 2.
python -m pip install --no-deps "$X1_SDK_WHEEL"
./setup_vision.sh
python -c 'import x2robot.sdk, ruckig, cv2, scipy, torch; from PyQt5 import QtWidgets; print("CUDA", torch.cuda.is_available())'
