#!/usr/bin/env bash
#SBATCH --job-name=DPPIN_cycle_prep
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%j.log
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
export PYTHONUNBUFFERED=1
for net in original causal hybrid; do
  python -m dppin.cli prepare --network "$net" --processed "data/processed_cycle_holdout_${net}"
  # original: compares the re-implemented DPPIN rule with the published Dynamic_PPIN.txt (must be 0/0)
  # causal:   self-consistency of the stored graphs with the causal rule (must be 0/0)
  for f in data/processed_cycle_holdout_${net}/DPPIN-*.npz; do python -m dppin.cli verify-generator --data "$f" --strict; done
  # Abort before GPU submission if cycle-1 labels do not support supervised training.
  python -m dppin.cli check-split --processed "data/processed_cycle_holdout_${net}" --universe static_all
  # primary candidate set (all static-PPI pairs) and the restricted historical set
  for uni in static_all historical; do
    python -m dppin.cli baseline-batch --processed "data/processed_cycle_holdout_${net}" --results "results_cycle_holdout/${net}" --universe "$uni"
  done
  for f in data/processed_cycle_holdout_${net}/DPPIN-*.npz; do
    python -m dppin.cli inspect --data "$f" --output "results_cycle_holdout/${net}/transitions/$(basename "$f" .npz).csv"
  done
done
# One full source-level audit, independent from GPU model training.
python scripts/construction_audit.py \
  --processed data/processed_cycle_holdout_original \
  --output results_cycle_holdout/construction_audit.csv
