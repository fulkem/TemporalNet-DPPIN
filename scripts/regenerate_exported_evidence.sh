#!/usr/bin/env bash
#SBATCH --job-name=DPPIN_regen_check
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --partition=ai
#SBATCH --mem=12G
#SBATCH --time=03:00:00
#SBATCH --output=DPPIN_regen_check-%j.log
#
# Regenerate the three exported evidence tables from the archived inputs with the released scripts, and
# compare them byte for byte with the stored copies:
#   transfer  results_cross_transfer/ (144 result.json) + stored in-domain runs -> transfer_detailed.csv,
#             transfer_summary.csv
#   edges     results_publication/all_model_edges/ -> all_model_edge_analysis/ (incl. the
#             paired_edge_error_contrasts.csv behind the target-32 edge-error numbers)
#   go        all_model_edges/ + YEAST-mod.gaf.gz + prepared datasets -> functional_attribution/
#             (9,322 GO tests, 1,999 permutations)
# Writes only into $CHECK; never modifies $ROOT or $REL.
#
# Usage, from a shell with the project venv active:
#   export ROOT="$HOME/dppin/TemporalNet_DPPIN_research" REL=/path/to/dppin-temporal-benchmark
#   export CHECK="$HOME/dppin_regen_check_$(date +%Y%m%d)" PYTHON="$(command -v python)"
#   sbatch regenerate_exported_evidence.sh          # or: bash regenerate_exported_evidence.sh
# Optional: STEPS="transfer edges go" (default: all three).
set -euo pipefail
: "${ROOT:?set ROOT to the VALAR project folder}" "${REL:?set REL to the extracted release}"
: "${CHECK:?set CHECK to a new output folder}"
PYTHON="${PYTHON:-python}"
STEPS="${STEPS:-transfer edges go}"
ROOT="$(cd "$ROOT" && pwd)"
REL="$(cd "$REL" && pwd)"
if [[ -e "$CHECK" ]]; then
  echo "$CHECK already exists; use a new folder" >&2
  exit 2
fi
mkdir -p "$CHECK"
CHECK="$(cd "$CHECK" && pwd)"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$REL/src:$REL"
failures=0

compare() {  # compare STORED REGENERATED LABEL [informational]
  if [[ ! -f "$1" || ! -f "$2" ]]; then
    echo "MISSING    $3 (stored: $1, regenerated: $2)"
    [[ "${4:-}" == informational ]] || failures=$((failures + 1))
  elif cmp -s "$1" "$2"; then
    echo "IDENTICAL  $3"
  else
    echo "DIFFERENT  $3"
    [[ "${4:-}" == informational ]] || failures=$((failures + 1))
  fi
}

echo "python: $("$PYTHON" -c 'import sys; print(sys.executable, sys.version.split()[0])')"
echo "release: $REL    project: $ROOT    output: $CHECK"

if [[ " $STEPS " == *" transfer "* ]]; then
  echo "== transfer: 144 cross-transfer runs -> transfer CSVs"
  mkdir -p "$CHECK/transfer/results_cross_transfer"
  for d in results_composite_holdout results_reference_holdout results_paper_ports results_smtgnn_matched; do
    ln -s "$ROOT/$d" "$CHECK/transfer/$d"
  done
  for n in causal original hybrid; do
    cp -r "$ROOT/results_cross_transfer/$n" "$CHECK/transfer/results_cross_transfer/"
  done
  # The script writes into ./results_cross_transfer, so it runs in the scratch copy.
  (cd "$CHECK/transfer" && "$PYTHON" "$REL/scripts/publication/summarize_cross_transfer_all.py")
  for f in transfer_detailed.csv transfer_summary.csv; do
    compare "$REL/results/summary/$f" "$CHECK/transfer/results_cross_transfer/$f" "$f (release copy)"
  done
fi

if [[ " $STEPS " == *" edges "* ]]; then
  echo "== edges: checkpoint-replay edge exports -> all_model_edge_analysis"
  (cd "$ROOT" && "$PYTHON" "$REL/scripts/publication/summarize_all_model_edges.py" \
     --input results_publication/all_model_edges --out "$CHECK/all_model_edge_analysis" > "$CHECK/edges_status.txt")
  compare "$REL/figure_generation/data_inputs/paired_edge_error_contrasts.csv" \
          "$CHECK/all_model_edge_analysis/paired_edge_error_contrasts.csv" "paired_edge_error_contrasts.csv (release figure input)"
  for f in "$CHECK"/all_model_edge_analysis/*; do
    b="$(basename "$f")"
    compare "$ROOT/results_publication/all_model_edge_analysis/$b" "$f" "all_model_edge_analysis/$b (stored copy)" informational
  done
fi

if [[ " $STEPS " == *" go "* ]]; then
  echo "== go: edge replays + GO annotation -> functional_attribution (about 1-2 h)"
  (cd "$ROOT" && sha256sum -c "$REL/provenance/go_annotation.sha256")
  # Relative paths, as in the original run, so provenance.json records the same annotation_source.
  (cd "$ROOT" && "$PYTHON" "$REL/scripts/publication/functional_error_attribution.py" \
     --sgd-gaf references/annotations/YEAST-mod.gaf.gz --networks causal --target 32 \
     --permutations 1999 --out "$CHECK/functional_attribution")
  compare "$REL/results/summary/functional_attribution/go_degree_matched_enrichment.csv" \
          "$CHECK/functional_attribution/go_degree_matched_enrichment.csv" "go_degree_matched_enrichment.csv (release copy)"
  for f in go_degree_matched_enrichment.csv per_protein_error_burden.csv biological_attribution_summary.csv provenance.json; do
    compare "$ROOT/results_publication/functional_attribution/$f" "$CHECK/functional_attribution/$f" \
            "functional_attribution/$f (stored copy)"
  done
fi

if (( failures )); then
  echo "RESULT: $failures required comparison(s) differ or are missing; inspect before publishing."
  exit 1
fi
echo "RESULT: every required regenerated table is byte-identical to the stored copy."
