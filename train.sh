#!/usr/bin/env bash
# Back up current captures, then fine-tune on everything in archive/ and install the result.
set -euo pipefail
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || { echo "Run: bash setup.sh first."; exit 1; }
bash backup_captures.sh || true  # no live captures is fine if archive/ has some; train_gaze.py checks
exec .venv/bin/python train_gaze.py "$@"
