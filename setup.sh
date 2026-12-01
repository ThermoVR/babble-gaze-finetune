#!/usr/bin/env bash
# One-time setup: creates a Python environment with PyTorch in .venv
set -euo pipefail
cd "$(dirname "$0")"
command -v python3 >/dev/null || { echo "Python 3.10+ is required. Install python3 (and python3-venv on Debian/Ubuntu) and run this again."; exit 1; }
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' || { echo "Python 3.10 or newer is required."; exit 1; }
python3 -m venv .venv || { echo "Could not create the Python environment (on Debian/Ubuntu: sudo apt install python3-venv)."; exit 1; }
.venv/bin/python -m pip install --upgrade pip
if command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; then
  echo "NVIDIA GPU found - installing PyTorch with CUDA (about 3 GB)..."
  .venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
else
  echo "No NVIDIA GPU found - installing CPU PyTorch. Training will work but takes much longer."
  .venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
fi
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -c "import torch; print('PyTorch', torch.__version__, '- GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none (CPU)')"
echo
echo "Setup complete. Next: bash train.sh"
