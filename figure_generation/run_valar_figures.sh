#!/usr/bin/env bash
# Generate the article's quantitative figures from saved result directories, then verify them.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${1:-$HOME/dppin/TemporalNet_DPPIN_research}"
OUT="${2:-$ROOT/results_publication/manuscript_figures_reproducible}"
PYTHON="${PYTHON:-python3}"
TRANSFER_SUMMARY="${TRANSFER_SUMMARY:-$HERE/data_inputs/transfer_summary.csv}"
GO_ENRICHMENT="${GO_ENRICHMENT:-$HERE/data_inputs/go_degree_matched_enrichment.csv}"
TRANSFER_DETAILED="${TRANSFER_DETAILED:-$HERE/data_inputs/transfer_detailed.csv}"
mkdir -p "$OUT/main" "$OUT/optional_supplement"
echo "Project root: $ROOT"
echo "Output: $OUT"
# Record the Python and plotting library versions before computations/verification.
"$PYTHON" "$HERE/code/record_environment.py" --outdir "$OUT"
"$PYTHON" "$HERE/code/main_result_figures.py" \
  --root "$ROOT" --outdir "$OUT/main"
"$PYTHON" "$HERE/code/revised_supplementary_figures.py" \
  --root "$ROOT" --outdir "$OUT/optional_supplement" \
  --transfer-summary "$TRANSFER_SUMMARY" \
  --transfer-detailed "$TRANSFER_DETAILED" \
  --go-enrichment "$GO_ENRICHMENT"


# A verifier failure must propagate to the shell; never silently skip S1/S2/GO or edge-error checks.
PAIRED_ERRORS="${PAIRED_ERRORS:-$HERE/data_inputs/paired_edge_error_contrasts.csv}"
"$PYTHON" "$HERE/code/verify_reproduction.py" \
  --main-dir "$OUT/main" \
  --supp-dir "$OUT/optional_supplement" \
  --paired-errors "$PAIRED_ERRORS"
printf '\nPASS: figures regenerated, verified, and environment versions recorded.\n'
