#!/usr/bin/env bash
#SBATCH --job-name=TN_GOerror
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
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
GAF="${DPPIN_SGD_GAF:-references/annotations/YEAST-mod.gaf.gz}"
if [[ ! -f "$GAF" ]]; then
  echo "MISSING CURATED SGD GAF: $GAF" >&2
  exit 2
fi
python scripts/publication/functional_error_attribution.py --sgd-gaf "$GAF" --networks causal --target 32 --permutations 1999
