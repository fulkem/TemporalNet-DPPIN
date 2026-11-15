#!/usr/bin/env bash
#SBATCH --job-name=DPPIN_cycle
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repo root}"
# A compatible venv can be reused without mutating its installed packages.
# The src path is pinned to THIS checkout, never to an older installed dppin.
VENV_DIR="${TEMPORALNET_VENV:-$PWD/.venv}"
if [[ ! -f "$VENV_DIR/bin/activate" ]]; then
  echo "Missing virtual environment: $VENV_DIR" >&2
  exit 2
fi
source "$VENV_DIR/bin/activate"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python - <<'PY_IMPORT'
import dppin, dppin.reference_backends
from pathlib import Path
assert Path(dppin.__file__).resolve().parent == Path.cwd() / 'src/dppin', dppin.__file__
print('TemporalNet import:', dppin.__file__)
PY_IMPORT
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONUNBUFFERED=1
: "${DPPIN_MANIFEST:?Submit using scripts/submit.py}"
: "${DPPIN_GROUP_SIZE:?Missing grouped task size}"
if [[ "${DPPIN_DEVICE:-cuda}" == cuda ]]; then
  nvidia-smi -L
  python - <<'PY'
import torch
assert torch.cuda.is_available(), 'CUDA unavailable on the allocated GPU'
print('torch',torch.__version__, 'CUDA',torch.version.cuda,'GPU',torch.cuda.get_device_name(0))
PY
fi
# Every epoch writes an atomic last.pt checkpoint. If VALAR requeues the job,
# this entire group replays: completed runs skip, interrupted runs auto-resume.
srun --unbuffered python -u scripts/run_array.py \
  --manifest "$DPPIN_MANIFEST" \
  --group "${SLURM_ARRAY_TASK_ID:?}" \
  --group-size "$DPPIN_GROUP_SIZE" \
  --device "${DPPIN_DEVICE:-cuda}" \
  --backend "${DPPIN_BACKEND:-independent}" \
  --universe "${DPPIN_UNIVERSE:-static_all}" \
  --processed-root "${DPPIN_PROCESSED_ROOT:-data/processed_cycle_holdout}" \
  --results-root "${DPPIN_RESULTS_ROOT:-results_cycle_holdout}"
