#!/usr/bin/env bash
#SBATCH --job-name=TN_edgeReport
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from TemporalNet root}"
VENV_DIR="${TEMPORALNET_VENV:-$PWD/.venv}"
if [[ ! -f "$VENV_DIR/bin/activate" ]]; then
  echo "Missing virtual environment: $VENV_DIR (set TEMPORALNET_VENV)" >&2
  exit 2
fi
source "$VENV_DIR/bin/activate"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2
python scripts/publication/summarize_all_model_edges.py
