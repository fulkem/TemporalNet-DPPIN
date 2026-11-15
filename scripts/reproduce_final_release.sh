#!/usr/bin/env bash
# Recompute and verify the article's tables, figures and quoted statistics from stored results.
# Trains nothing and never writes into RESULTS_ROOT or PROCESSED_ROOT.
#
# Usage: scripts/reproduce_final_release.sh RESULTS_ROOT PROCESSED_ROOT OUTDIR
#   RESULTS_ROOT    folder with results_composite_holdout, results_reference_holdout, results_paper_ports,
#                   results_smtgnn_matched, results_matched_controls and results_cycle_holdout
#   PROCESSED_ROOT  folder with processed_cycle_holdout_{original,causal,hybrid}/ (prepared .npz datasets)
#   OUTDIR          new or empty output folder
# Requires: pip install -e '.[plots]'   (PYTHON=... selects the interpreter; default python3)
set -euo pipefail
if [[ $# -ne 3 ]]; then
  sed -n '2,10p' "$0" >&2
  exit 2
fi
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="$(cd "$1" && pwd)"
PROCESSED="$(cd "$2" && pwd)"
OUT="$3"
PYTHON="${PYTHON:-python3}"
export PYTHONDONTWRITEBYTECODE=1
if [[ -e "$OUT" && -n "$(ls -A "$OUT")" ]]; then
  echo "Output folder $OUT is not empty; use a new folder so that no earlier output can pass verification." >&2
  exit 2
fi
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
"$PYTHON" - <<'PY'
import importlib, sys
missing = []
for name in ('numpy', 'scipy', 'sklearn', 'pandas', 'matplotlib'):
    try:
        print(f'{name} {importlib.import_module(name).__version__}')
    except ImportError:
        missing.append(name)
if missing:
    sys.exit(f"Missing Python packages {missing}; install with: pip install -e '.[plots]'")
PY

# The tables read results/summary/; the figure package reads its own copies. They must be identical.
for f in transfer_summary.csv transfer_detailed.csv functional_attribution/go_degree_matched_enrichment.csv; do
  if ! cmp -s "$REPO/results/summary/$f" "$REPO/figure_generation/data_inputs/$(basename "$f")"; then
    echo "results/summary/$f differs from figure_generation/data_inputs/$(basename "$f")" >&2
    exit 1
  fi
done

echo '== 1/3 Values computed from the prepared datasets (tie-break-free soft rule, Table S1, Ito-Lambert overlap)'
"$PYTHON" "$REPO/scripts/publication/reproduce_untied_soft.py" \
  --processed-root "$PROCESSED" --outdir "$OUT/prepared_data_values"

echo '== 2/3 Tables 2, 3, S2-S6 and quoted statistics from the stored run records'
"$PYTHON" "$REPO/scripts/publication/reproduce_final_tables.py" \
  --results-root "$ROOT" --untied-dir "$OUT/prepared_data_values" \
  --summary-dir "$REPO/results/summary" --outdir "$OUT/tables"

echo '== 3/3 Figures 2-4 and Supplementary Figures S1-S2'
PYTHON="$PYTHON" bash "$REPO/figure_generation/run_valar_figures.sh" "$ROOT" "$OUT/figures"

printf '\nPASS: every reproduced table, figure input and quoted statistic matches the article.\n'
printf 'Outputs: %s\n' "$OUT"
