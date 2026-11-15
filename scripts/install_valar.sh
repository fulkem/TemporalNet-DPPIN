#!/usr/bin/env bash
set -euo pipefail
# Run on an internet-enabled VALAR login node, NOT a compute node.
# For CPU runs use: DPPIN_TORCH_VARIANT=cpu bash scripts/install_valar.sh
# For GPU runs use: DPPIN_TORCH_VARIANT=cu128 bash scripts/install_valar.sh
if type module >/dev/null 2>&1; then
  module load anaconda3/2025.06 || true
fi
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
variant="${DPPIN_TORCH_VARIANT:-cpu}"
case "$variant" in
  cpu|cu128) ;;
  *) echo "Set DPPIN_TORCH_VARIANT to cpu or cu128" >&2; exit 2 ;;
esac
python -m pip install torch==2.7.1 --index-url "https://download.pytorch.org/whl/${variant}"
python -m pip install -e '.[test]'
python - <<'PY'
import torch
print('Installed torch:', torch.__version__, 'CUDA runtime:', torch.version.cuda)
PY
