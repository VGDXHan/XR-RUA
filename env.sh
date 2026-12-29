ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
test -f "$ROOT/x1_rua/config.py" || return 1
if [[ -f "$ROOT/robot.local.sh" ]]; then source "$ROOT/robot.local.sh"; fi
cd "$ROOT"
for d in .venv .cache logs; do
    if [[ -L "$d" ]]; then echo "运行目录不能指向其他工作区 $d" >&2; return 1; fi
done
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$ROOT:$ROOT/vendor/src"
unset PYTHONHOME VIRTUAL_ENV CONDA_PREFIX
export PATH="$ROOT/.venv/bin:$PATH"
export XDG_CACHE_HOME="$ROOT/.cache" XDG_CONFIG_HOME="$ROOT/.cache/config" XDG_DATA_HOME="$ROOT/.cache/share"
export TMPDIR="$ROOT/.cache/tmp" HF_HOME="$ROOT/.cache/hf" TORCH_HOME="$ROOT/.cache/torch" TRITON_CACHE_DIR="$ROOT/.cache/triton"
export CUDA_CACHE_PATH="$ROOT/.cache/cuda" TORCHINDUCTOR_CACHE_DIR="$ROOT/.cache/inductor" HF_HUB_OFFLINE=1
export PIP_CACHE_DIR="$ROOT/.cache/pip" PIP_DISABLE_PIP_VERSION_CHECK=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
mkdir -p "$TMPDIR" logs
export C_INCLUDE_PATH="$ROOT/.venv/include/python3.12" CPLUS_INCLUDE_PATH="$ROOT/.venv/include/python3.12"
export HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DISABLE_TELEMETRY=1

if [[ -z ${OPENAI_API_KEY:-} && -f "$ROOT/.openai-key" && ! -L "$ROOT/.openai-key" && -O "$ROOT/.openai-key" ]]; then
    IFS= read -r OPENAI_API_KEY < "$ROOT/.openai-key"
    export OPENAI_API_KEY
fi
if [[ -f "$ROOT/.bigmodel-key" && ! -L "$ROOT/.bigmodel-key" && -O "$ROOT/.bigmodel-key" ]]; then
    IFS= read -r BIGMODEL_API_KEY < "$ROOT/.bigmodel-key"
    export BIGMODEL_API_KEY
fi
