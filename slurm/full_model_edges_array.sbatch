#!/usr/bin/env bash
#SBATCH --job-name=TN_alledges
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --output=logs/%x-%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from TemporalNet root}"
VENV_DIR="${TEMPORALNET_VENV:-$PWD/.venv}"
if [[ ! -f "$VENV_DIR/bin/activate" ]]; then
  echo "Missing virtual environment: $VENV_DIR (set TEMPORALNET_VENV)" >&2
  exit 2
fi
source "$VENV_DIR/bin/activate"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONUNBUFFERED=1
python scripts/publication/export_all_model_edges.py \
 --task-index "${SLURM_ARRAY_TASK_ID:?}" \
 --device cuda --controls all --focus-targets 27,28,31,32,33,34
