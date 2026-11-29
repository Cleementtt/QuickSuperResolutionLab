#!/usr/bin/env bash
# Create .venv and install all dependencies (Linux / macOS / VM).
# Usage: bash setup.sh        then: source .venv/bin/activate
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
$PY -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
if command -v nvidia-smi >/dev/null 2>&1; then
    echo "NVIDIA GPU found: installing CUDA build of PyTorch"
    pip install torch --index-url https://download.pytorch.org/whl/cu128
else
    echo "No NVIDIA GPU: installing CPU build of PyTorch"
    pip install torch --index-url https://download.pytorch.org/whl/cpu
fi
pip install -r requirements.txt
python -m ipykernel install --user --name superres --display-name "Python (superres)"
python -c "import torch; print('torch', torch.__version__, '| CUDA:', torch.cuda.is_available())"
