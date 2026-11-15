#!/bin/bash
#SBATCH --job-name=SMTGNN_XFER
#SBATCH --partition=ai
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=logs/smtgnn_xfer_%j.out
#SBATCH --error=logs/smtgnn_xfer_%j.err

set -euo pipefail

cd "${DPPIN_ROOT:-${SLURM_SUBMIT_DIR:-.}}"
[[ -d src/dppin ]] || { echo "DPPIN project root not found"; exit 1; }

if [[ -n "${DPPIN_MODULE:-}" ]]; then module load "$DPPIN_MODULE"; fi
source "${DPPIN_VENV_ACTIVATE:?Set DPPIN_VENV_ACTIVATE}"

export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"

for seed in 42 43 44; do
    source_result="results_smtgnn_matched/causal/static_all/DPPIN-Ito/SMTGNN/seed${seed}/result.json"
    output="results_cross_transfer/causal/Ito_to_Lambert/SMTGNN/seed${seed}/result.json"

    if [[ -s "$output" ]]; then
        echo "Already exists: $output"
        continue
    fi

    python scripts/publication/cross_transfer_smtgnn.py \
      --source-data data/processed_cycle_holdout_causal/DPPIN-Ito.npz \
      --target-data data/processed_cycle_holdout_causal/DPPIN-Lambert.npz \
      --source-result "$source_result" \
      --author-zip "${SMTGNN_AUTHOR_ZIP:?Set SMTGNN_AUTHOR_ZIP}" \
      --output "$output" \
      --device cuda
done

echo "SM-TGNN TRANSFER COMPLETE"
