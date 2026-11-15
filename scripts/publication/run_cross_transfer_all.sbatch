#!/bin/bash
#SBATCH --job-name=DPPIN_ALL_XFER
#SBATCH --partition=ai
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=logs/all_transfer_%A_%a.out
#SBATCH --error=logs/all_transfer_%A_%a.err

set -euo pipefail

cd "${DPPIN_ROOT:-${SLURM_SUBMIT_DIR:-.}}"
[[ -d src/dppin ]] || { echo "DPPIN project root not found"; exit 1; }

if [[ -n "${DPPIN_MODULE:-}" ]]; then module load "$DPPIN_MODULE"; fi
source "${DPPIN_VENV_ACTIVATE:?Set DPPIN_VENV_ACTIVATE}"

export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4

MODELS=(
  GCNGRU
  GATGRU
  GConvGRU
  EvolveGCNH
  EvolveGCNO
  DySAT
  VGRNN
  SMTGNN
)

NETWORKS=(causal original hybrid)

TASK=${SLURM_ARRAY_TASK_ID}

# 8 models x 3 constructions = 24 tasks per direction.
DIRECTION=$((TASK / 24))
REMAINDER=$((TASK % 24))
NET_INDEX=$((REMAINDER / 8))
MODEL_INDEX=$((REMAINDER % 8))

MODEL=${MODELS[$MODEL_INDEX]}
NETWORK=${NETWORKS[$NET_INDEX]}

if (( DIRECTION == 0 )); then
    SOURCE_NAME=DPPIN-Ito
    TARGET_NAME=DPPIN-Lambert
    PAIR=Ito_to_Lambert
else
    SOURCE_NAME=DPPIN-Lambert
    TARGET_NAME=DPPIN-Ito
    PAIR=Lambert_to_Ito
fi

DATA_DIR="data/processed_cycle_holdout_${NETWORK}"

SOURCE="${DATA_DIR}/${SOURCE_NAME}.npz"
TARGET="${DATA_DIR}/${TARGET_NAME}.npz"

case "$MODEL" in
  GCNGRU|GATGRU)
    FAMILY=results_composite_holdout
    ;;
  GConvGRU|EvolveGCNH|EvolveGCNO)
    FAMILY=results_reference_holdout
    ;;
  DySAT|VGRNN)
    FAMILY=results_paper_ports
    ;;
  SMTGNN)
    FAMILY=results_smtgnn_matched
    ;;
esac

echo "========================================"
echo "Transfer: ${PAIR}"
echo "Model: ${MODEL}"
echo "Construction: ${NETWORK}"
echo "SLURM task: ${TASK}"
echo "========================================"

for SEED in 42 43 44; do

  SOURCE_RESULT="${FAMILY}/${NETWORK}/static_all/${SOURCE_NAME}/${MODEL}/seed${SEED}/result.json"

  OUTPUT="results_cross_transfer/${NETWORK}/${PAIR}/${MODEL}/seed${SEED}/result.json"

  # Preserve already completed experiments.
  if [[ -s "$OUTPUT" ]]; then
      echo "Already completed: $OUTPUT"
      continue
  fi

  echo "Running ${PAIR} ${MODEL} ${NETWORK} seed${SEED}"

  if [[ "$MODEL" == "SMTGNN" ]]; then

    python scripts/publication/cross_transfer_smtgnn.py \
      --source-data "$SOURCE" \
      --target-data "$TARGET" \
      --source-result "$SOURCE_RESULT" \
      --author-zip "${SMTGNN_AUTHOR_ZIP:?Set SMTGNN_AUTHOR_ZIP}" \
      --output "$OUTPUT" \
      --device cuda

  else

    python scripts/publication/cross_transfer_all.py \
      --source-data "$SOURCE" \
      --target-data "$TARGET" \
      --source-result "$SOURCE_RESULT" \
      --output "$OUTPUT" \
      --device cuda

  fi

done

echo "COMPLETE: ${PAIR} ${NETWORK} ${MODEL}"
