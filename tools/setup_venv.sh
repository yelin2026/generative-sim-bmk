#!/usr/bin/env bash
# Create the bmkgen venv from requirements.txt (default <repo>/.venv), optionally the cuRobo venv, then run the tests.
#   tools/setup_venv.sh                       # .venv + pip install -r requirements.txt
#   tools/setup_venv.sh --venv /tmp/v --test  # another location, then pytest bmkgen/tests with it
#   tools/setup_venv.sh --curobo ~/venvs/curobo_bmk   # optional cuRobo venv (requirements-curobo.txt + cuRobo v0.7.8 build)
# Env: PYTHON (default python3.10), CUDA_HOME (cuRobo build, default /usr/local/cuda-12.6), TORCH_CUDA_ARCH_LIST ("9.0+PTX").
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
PY=${PYTHON:-python3.10}
VENV=$HERE/.venv; CUROBO=""; TEST=0
while [ $# -gt 0 ]; do
  case $1 in
    --venv) VENV=$2; shift 2 ;;
    --curobo) CUROBO=$2; shift 2 ;;
    --test) TEST=1; shift ;;
    -h|--help) sed -n 2,6p "$0"; exit 0 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done
command -v "$PY" >/dev/null || { echo "[setup] $PY not found (PYTHON=...; bmkgen is tested with 3.10)" >&2; exit 2; }
if [ -z "$CUROBO" ]; then
  [ -x "$VENV/bin/python" ] || "$PY" -m venv "$VENV"
  "$VENV/bin/python" -m pip install -q --upgrade pip
  "$VENV/bin/python" -m pip install -r "$HERE/requirements.txt"
  echo "[setup] $VENV ready: $("$VENV/bin/python" -V)"
  if [ "$TEST" = 1 ]; then
    cd "$HERE" && "$VENV/bin/python" -m pytest -q -p no:cacheprovider bmkgen/tests
  fi
  exit 0
fi
# optional cuRobo venv
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.6}
[ -x "$CUDA_HOME/bin/nvcc" ] || { echo "[setup] no nvcc under CUDA_HOME=$CUDA_HOME (cuRobo kernels need CUDA 12.x nvcc)" >&2; exit 2; }
[ -x "$CUROBO/bin/python" ] || "$PY" -m venv "$CUROBO"
"$CUROBO/bin/python" -m pip install -q --upgrade pip
"$CUROBO/bin/python" -m pip install -r "$HERE/requirements-curobo.txt"
[ -d "$CUROBO/src/curobo" ] || git clone --branch v0.7.8 --depth 1 https://github.com/NVlabs/curobo.git "$CUROBO/src/curobo"
CUDA_HOME=$CUDA_HOME PATH="$CUDA_HOME/bin:$PATH" TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-"9.0+PTX"} \
  "$CUROBO/bin/python" -m pip install --no-build-isolation -e "$CUROBO/src/curobo"
"$CUROBO/bin/python" -c "import torch, curobo; print('[setup] cuRobo', curobo.__version__ if hasattr(curobo, '__version__') else 'ok', 'cuda', torch.cuda.is_available())"
echo "[setup] set paths.curobo_python: $CUROBO/bin/python in your site file (sites/example.yaml)"
